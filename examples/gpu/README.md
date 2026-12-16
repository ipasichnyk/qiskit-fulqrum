# GPU example: ground-state energy on one or many nodes

`run_fulqrum_gpu_diagonalization.py` computes the lowest eigenvalues of a
molecular Hamiltonian in a tensor-product subspace, on GPUs with one MPI rank
per GPU. `run_fulqrum_gpu_diagonalization.sbatch` launches it with Slurm.

Both files are examples: adapt them to your problem and your cluster.

## Requirements

- Fulqrum built with the GPU module (see [`GPU_INSTALL.md`](../../GPU_INSTALL.md)).
- One GPU per rank.
- On NVIDIA GPUs: `mpi4py`, built against the MPI library that `srun` uses.
- On AMD GPUs: no MPI library is needed; the ranks use RCCL and rendezvous through a shared-filesystem directory. See the ROCm section below.

## Inputs

- An FCIDUMP file for the molecule.
- A determinant file of alpha half strings, and optionally a separate one
  for beta (by default the alpha strings are used for both spins).

  A determinant file holds one bitstring per line, with orbital 0 the
  rightmost character. Every string in a file must have the same length (the
  number of spatial orbitals) and the same number of ones (the electrons of
  that spin).

## Running

```bash
srun --mpi=pmix -n 8 python3 run_fulqrum_gpu_diagonalization.py \
    --fcidump molecule.fcidump --alpha-dets alpha_dets.txt -r 1e-5
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--fcidump` | required | FCIDUMP file of the molecule |
| `--alpha-dets` | required | alpha half strings, one per line |
| `--beta-dets` | the alpha strings | beta half strings, one per line |
| `-r`, `--residual-norm` | `1e-3` | residual norm tolerance of the eigensolver |
| `--nroots` | `1` | number of eigenpairs |
| `--max-matvecs` | no limit | stop the eigensolver after this many matvecs |
| `--gpu-eigsh` | `0` | run the eigensolver's linear algebra on the GPU (`1`) or the host (`0`); matvecs run on the GPU either way |
| `--grid` | automatic | process grid `PxQ` (alpha × beta ranks), with `P*Q` equal to the number of ranks |
| `--rdm` | `0` | also compute the ground state's 1-RDM (`1`) or 1- and 2-RDMs (`2`) |
| `--out` | none | save the energies (and RDMs) to this `.npz` file |

The printed energies are total energies: the FCIDUMP's constant term is added
back. The eigensolver is PRIMME's `GD_Olsen_plusK` method, preconditioned
with the Hamiltonian's diagonal.

With `--out`, the `.npz` file holds `energies`, and with `--rdm` also
`gamma_a`, `gamma_b` (1-RDMs) and `G_aa`, `G_ab`, `G_bb` (2-RDMs), in PySCF's
`make_rdm12s(reorder=True)` convention.

## Load balance and exchange (optional)

Two environment variables, both off by default, can shorten the matvec on a
2D process grid. Set them identically on every rank.

| Variable | Values | Effect |
| --- | --- | --- |
| `FQ_GRID_ORDER` | `dealt` or `dealt:K` (for example `dealt:2048`) | Deals the half strings to the grid parts by estimated work, in runs of `K` consecutive strings, so every rank gets a similar load. Energies are unchanged. Very short runs lose kernel efficiency and very long ones balance poorly; try a few `K` between 1024 and 8192. |
| `FQ_EXCHANGE` | `auto` (default), `wide`, `node_wide` | `wide` receives from up to B peers at once in grouped RCCL/NCCL waves: B tiles of HBM for about B times the one-link ring bandwidth. `node_wide` is for multi-node runs with equal-size nodes: GPU i of a node pulls tile i of each remote node over the network and the node then shares the tiles with an allgather, so each GPU moves one tile per remote node over the network instead of one per remote GPU (`wide` sends every tile to every GPU, so its network traffic grows with the node count). It needs one landing tile per GPU of a node, and a second set, which lets the next transfer overlap compute, when that also fits. `auto` uses `node_wide` when it can run, else `wide` when at least two tiles fit. |
| `FQ_EXCHANGE_WIDTH` | integer B | Peers per wave for `wide`; `0` (default) picks the largest B up to 8 whose tiles fit in half of the free HBM. |
| `FQ_GRID_ORDER_COEFFS` | `c_a_d,c_b_d,c_ss` | Work-model coefficients for `dealt`. The built-in values were calibrated on one system; override them for a very different one. |

```bash
export FQ_GRID_ORDER=dealt:2048 FQ_EXCHANGE=wide FQ_EXCHANGE_WIDTH=8
```

With `FQ_GRID_ORDER`, the order of the vector entries differs from the sorted
string order, so code that reads the eigenvector by global index needs the
string order of each rank. The example script does not.

## Slurm script

Edit the `#SBATCH` lines and the `FCIDUMP`, `ALPHA_DETS`, `BETA_DETS` and
`GRID` variables at the top of `run_fulqrum_gpu_diagonalization.sbatch`, then
`sbatch run_fulqrum_gpu_diagonalization.sbatch`.

The NCCL and UCX settings in the script performed well on an NVIDIA GB200 NVL72
cluster (4 GPUs per node, multi-node NVLink, InfiniBand adapters `ibp0`..`ibp3`).
On other systems start with only `FQ_DIST_BACKEND` and `CUDA_VISIBLE_DEVICES`,
and add network settings that suit your fabric. If host-side MPI over
InfiniBand does not work on your system, use `UCX_TLS=tcp` with
`UCX_NET_DEVICES=eth0`.

## AMD GPUs (ROCm and RCCL)

On AMD GPUs the same example runs with the `rccl` backend and no MPI library.
Build Fulqrum for ROCm as described in [`GPU_INSTALL.md`](../../GPU_INSTALL.md), then launch with plain `srun`:

```bash
export FQ_DIST_BACKEND=rccl FQ_COMM=rccl
srun -n 8 python3 run_fulqrum_gpu_diagonalization.py \
    --fcidump molecule.fcidump --alpha-dets alpha_dets.txt -r 1e-5
```

`FQ_COMM=rccl` makes the ranks use the RCCL-only communicator even when
`mpi4py` is present. Fulqrum binds each rank to its own GPU by the rank's local index, so **keep all GPUs on the node visible to every rank**; do not restrict a rank to a single GPU. Leaving `ROCR_VISIBLE_DEVICES` unset is enough when the launcher does not bind one GPU per task; otherwise set it to the full list, for example `ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` for 8 GPUs. Masking each rank to a single GPU makes RCCL fail during topology detection
(`TopoPreset ... not found in intra-node graph`) and must be avoided.
