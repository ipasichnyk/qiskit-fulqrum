"""Ground-state energy of a molecule in a tensor-product subspace on many GPUs,
printed in the same layout as the CUDA reference logs under
`fulqrum_reference/` (`round N  eval ...  resnorm ...`, an `eigensolve ...`
summary line, and the `Electronic energy` / `FCIDUMP constant` / `Total`
block).

This script does not itself print the `### job ...` header or the input
checksums; the launching `.sbatch` script prints those around the srun that
runs this script (see `run_fulqrum_gpu_rounds_rocm.sbatch`), since they
depend on the job id and node list rather than on anything the Python
process computes. It does, however, drop one per-host peak-HBM snapshot
file (see `write_peak_hbm` below) so the `.sbatch` script can print the
`### peak HBM per GPU (MiB)` lines without any smi tool.

Run one rank per GPU, with `srun` (no MPI library needed on ROCm) or `mpirun`.

Determinant files hold one bitstring per line, with orbital 0 the
rightmost character. All strings in a file must have the same length (the
number of spatial orbitals) and the same number of ones (electrons of that
spin).

This is an example; adapt it to your problem and cluster.
"""

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np

import fulqrum as fq
from fulqrum.convert import fcidump_to_fq_fermionic_op
from fulqrum.gpu import DistributedMPIGPUHamiltonian, distributed_primme_eigsh
from fulqrum.gpu.distributed.local_comm import mpi_namespace
from fulqrum.gpu.distributed.rccl_comm import world_comm
from fulqrum.gpu.logging import configure_gpu_logging, write_gpu_profile


def read_strings(path):
    with open(path) as handle:
        strings = [line.strip() for line in handle if line.strip()]
    if not strings:
        raise ValueError(f"{path} has no determinant strings")
    return strings


def parse_grid(text):
    if text is None:
        return None
    p_alpha, p_beta = (int(value) for value in text.lower().split("x"))
    return p_alpha, p_beta


def write_peak_hbm(hamiltonian):
    """Gather each rank's peak HBM use (from Fulqrum's own CuPy-based
    `min_free_hbm_bytes`, no smi tool) and drop one snapshot file per host
    under `$HBM_DIR`, for `run_fulqrum_gpu_rounds_rocm.sbatch` to print.

    Deliberately not named FQ_*: Fulqrum's own GpuConfig.from_environ() warns
    about any FQ_*/FULQRUM_* environment variable it doesn't recognize."""
    hbm_dir = os.environ.get("HBM_DIR")
    min_free = hamiltonian.min_free_hbm_bytes
    if not hbm_dir or min_free is None:
        return

    import cupy

    _free, total = cupy.cuda.runtime.memGetInfo()
    used_mib = (int(total) - int(min_free)) // 2**20
    local_index = int(os.environ.get("SLURM_LOCALID", 0))
    records = hamiltonian.comm.allgather((socket.gethostname(), local_index, used_mib))

    if hamiltonian.comm.Get_rank() != 0:
        return
    by_host = {}
    for host, index, mib in records:
        by_host.setdefault(host, {})[str(index)] = mib
    for host, peak in by_host.items():
        Path(hbm_dir, f"{host}.json").write_text(json.dumps(peak))


def main():
    parser = argparse.ArgumentParser(
        description="Ground-state energy in a tensor-product subspace on many "
        "GPUs, printed in the CUDA-reference round-by-round layout."
    )
    parser.add_argument("--fcidump", required=True, help="FCIDUMP file of the molecule")
    parser.add_argument(
        "--alpha-dets", required=True, help="alpha half strings, one per line"
    )
    parser.add_argument(
        "--beta-dets", help="beta half strings; defaults to the alpha strings"
    )
    parser.add_argument(
        "-r",
        "--residual-norm",
        type=float,
        default=1e-3,
        help="residual norm tolerance",
    )
    parser.add_argument("--nroots", type=int, default=1, help="number of eigenpairs")
    parser.add_argument(
        "--max-matvecs",
        type=int,
        help="stop the eigensolver after this many matvecs; defaults to no limit",
    )
    parser.add_argument(
        "--gpu-eigsh",
        type=int,
        choices=(0, 1),
        default=1,
        help="run the eigensolver's linear algebra on the GPU (1) or the host (0); "
        "matvecs run on the GPU either way",
    )
    parser.add_argument(
        "--grid",
        help="process grid PxQ (alpha x beta); P*Q must equal the number of ranks. "
        "Defaults to an automatic choice.",
    )
    parser.add_argument(
        "--profile",
        help="write per-rank trace logs and JSON snapshots to PREFIX.rankN.{log,json}",
    )
    args = parser.parse_args()

    comm = world_comm()
    rank = comm.Get_rank()
    trace_log = None
    if args.profile:
        trace_log = open(f"{args.profile}.rank{rank}.log", "w", buffering=1)
        configure_gpu_logging("trace", stream=trace_log, rank=rank, ranks="all")

    def report(text):
        if rank == 0:
            print(text, flush=True)

    wall_start = time.perf_counter()

    alpha = read_strings(args.alpha_dets)
    beta = read_strings(args.beta_dets) if args.beta_dets else alpha

    start = time.perf_counter()
    operator = fcidump_to_fq_fermionic_op(args.fcidump).extended_jw_transformation()
    operator, constant = operator.remove_constant_terms()
    operator.set_type(2)
    hsub = fq.SubspaceHamiltonian(operator, fq.Subspace([alpha, beta]))
    hamiltonian = DistributedMPIGPUHamiltonian(
        hsub, comm=comm, process_grid=parse_grid(args.grid)
    )
    build_seconds = time.perf_counter() - start
    report(
        f"build {build_seconds:.1f} s, grid {hamiltonian.process_grid}, "
        f"backend {hamiltonian.backend_name}"
    )
    timing = getattr(hamiltonian, "construction_timing", None) or {}
    if timing.get("exchange"):
        report(f"exchange {timing['exchange']}: {timing.get('exchange_reason', '')}")

    # Start from the lowest diagonal element and precondition with the diagonal.
    prep_start = time.perf_counter()
    diagonal = np.asarray(hamiltonian.diag_local)
    lowest = comm.allreduce(float(diagonal.min()), op=mpi_namespace(comm).MIN)
    start_vector = np.zeros(diagonal.size)
    if diagonal.size and diagonal.min() == lowest:
        start_vector[int(diagonal.argmin())] = 1.0
    report(f"start-vector prep {time.perf_counter() - prep_start:.3f} s")

    rounds = [0]
    solve_start = None
    round_start = None
    last_resnorm = [float("nan")]

    def progress(ritz_value, residual_norm):
        nonlocal round_start
        now = time.perf_counter()
        round_time = now - round_start
        since_solve_start = now - solve_start
        round_start = now
        rounds[0] += 1
        last_resnorm[0] = residual_norm
        report(
            f"round {rounds[0]:3d}  eval {ritz_value:.12f}  "
            f"resnorm {residual_norm:.6e}  round time {round_time:7.3f} s  "
            f"since solve start {since_solve_start:7.3f} s"
        )

    solve_start = time.perf_counter()
    round_start = solve_start
    energies, _, stats = distributed_primme_eigsh(
        hamiltonian,
        k=args.nroots,
        tol=args.residual_norm,
        maxiter=args.max_matvecs,
        which="SA",
        method="PRIMME_GD_Olsen_plusK",
        ncv=4,
        minRestartSize=2,
        maxPrevRetain=1,
        precond_diag_local=diagonal,
        v0_local=start_vector,
        return_stats=True,
        return_unconverged=args.max_matvecs is not None,
        gpu=bool(args.gpu_eigsh),
        monitor=progress,
    )
    solve_seconds = time.perf_counter() - solve_start

    matvecs = stats.get("numMatvecs")
    outer_iterations = stats.get("numOuterIterations")
    report(
        f"eigensolve {solve_seconds:.3f} s, {matvecs} matvecs, "
        f"{outer_iterations} outer iterations"
    )
    report(f"final residual norm: {np.array([last_resnorm[0]])}")

    electronic_energy = float(np.asarray(energies)[0])
    total_energy = electronic_energy + constant
    report(f"Electronic energy: {electronic_energy:.12f}   (FCIDUMP constant removed)")
    report(f"FCIDUMP constant : {constant:.12f}")
    report(f"Total (eig+const): {total_energy:.12f}")
    report(f"Total wallclock: {time.perf_counter() - wall_start:.3f} s")

    write_peak_hbm(hamiltonian)
    if args.profile:
        write_gpu_profile(hamiltonian, f"{args.profile}.rank{rank}.json")
        trace_log.close()


if __name__ == "__main__":
    main()
