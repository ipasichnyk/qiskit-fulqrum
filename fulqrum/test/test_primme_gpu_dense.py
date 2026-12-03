import numpy as np
import pytest

try:
    import cupy
except ImportError:
    cupy = None


def _gpu_backend_available() -> bool:
    try:
        from fulqrum.gpu.eigensolver.primme_distributed import _load_backend

        return bool(_load_backend().gpu_backend_available())
    except ImportError:
        return False


class _DenseOperator:
    """Dense symmetric matrix on the device, with the interface PRIMME needs."""

    supports_device_matvec = True

    def __init__(self, matrix, comm):
        self._matrix = cupy.asarray(matrix)
        self.n_local = matrix.shape[0]
        self.shape = matrix.shape
        self.diag_local = np.diag(matrix).copy()
        self._comm = comm

    def _matvec(self, x, out=None):
        result = self._matrix @ x
        if out is None:
            return result
        out[...] = result
        return out


@pytest.mark.skipif(cupy is None, reason="cupy required")
@pytest.mark.skipif(
    not _gpu_backend_available(),
    reason="_primme_mpi built without the cuBLAS/hipBLAS backend",
)
def test_gpu_primme_matches_dense_eigensolver():
    pytest.importorskip("mpi4py")
    from mpi4py import MPI

    from fulqrum.gpu.eigensolver.primme_distributed import distributed_primme_eigsh

    rng = np.random.default_rng(7)
    n = 400
    a = rng.standard_normal((n, n))
    matrix = (a + a.T) / 2 + np.diag(np.arange(n, dtype=np.float64))
    expected = np.linalg.eigvalsh(matrix)[0]

    op = _DenseOperator(matrix, MPI.COMM_SELF)
    v0 = np.zeros(n)
    v0[int(np.argmin(op.diag_local))] = 1.0
    results = {}
    for gpu in (False, True):
        evals, _ = distributed_primme_eigsh(
            op,
            k=1,
            tol=1e-9,
            which="SA",
            conv="abs",
            v0_local=v0,
            return_eigenvectors=True,
            gpu=gpu,
        )
        results[gpu] = float(evals[0])

    assert results[False] == pytest.approx(expected, abs=1e-7)
    assert results[True] == pytest.approx(results[False], abs=1e-8)
