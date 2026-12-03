"""The tile matvec and PRIMME on an RcclComm, without mpi4py; run with `srun -n N`."""

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("cupy.cuda.nccl")

from fulqrum.gpu.distributed import _collective as col  # noqa: E402
from fulqrum.gpu.distributed.rccl_comm import RcclComm  # noqa: E402

from .conftest import make_lih_hsub  # noqa: E402

pytestmark = [pytest.mark.mpi, pytest.mark.gpu]


def _dense(hsub):
    return np.column_stack([hsub @ unit for unit in np.eye(hsub.shape[0])])


@pytest.fixture(scope="module")
def operator():
    from fulqrum.gpu.distributed.dist_matvec_tile_resident import (
        TileGPUResidentHamiltonian,
    )

    comm = RcclComm.world()
    if comm.Get_size() < 2:
        pytest.skip("needs an srun step with 2 or more tasks: srun -n 4 pytest -m mpi")
    col.reset_for_testing()
    hsub, alpha_strs, beta_strs = make_lih_hsub()
    H = TileGPUResidentHamiltonian(hsub, alpha_strs, beta_strs, comm=comm)
    dense = comm.bcast(_dense(hsub) if comm.Get_rank() == 0 else None, root=0)
    return H, dense


def test_the_collective_backend_is_rccl_on_the_shared_communicator(operator):
    H, _ = operator
    assert H._backend_name == "rccl"
    assert H._comm.rccl_communicator is not None


def test_the_matvec_matches_the_dense_product(operator):
    H, dense = operator
    comm = H._comm
    n_a, n_b = H._n_a, H._n_b
    v_global = np.random.default_rng(4321).standard_normal(n_a * n_b)
    v_2d = v_global.reshape(n_b, n_a)
    v_local = np.ascontiguousarray(v_2d[H._b0 : H._b1, H._a0 : H._a1].ravel())
    result = H._matvec(v_local)
    pieces = comm.allgather((H._rank_tiles[comm.Get_rank()], np.asarray(result)))
    full = np.zeros((n_b, n_a))
    for (a0, a1, b0, b1, _ca, _cb), piece in pieces:
        full[b0:b1, a0:a1] = piece.reshape(b1 - b0, a1 - a0)
    np.testing.assert_allclose(full.ravel(), dense @ v_global, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("gpu", [False, True], ids=["host", "gpu"])
def test_primme_finds_the_lowest_energy(operator, gpu):
    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh

    H, dense = operator
    diag = np.asarray(H.diag_local, dtype=np.float64)
    v0 = np.zeros(H.n_local)
    v0[int(diag.argmin())] = 1.0
    evals, _ = distributed_primme_eigsh(
        H, k=1, tol=1e-9, which="SA", conv="abs", v0_local=v0, gpu=gpu
    )
    assert float(evals[0]) == pytest.approx(np.linalg.eigvalsh(dense)[0], abs=1e-8)
