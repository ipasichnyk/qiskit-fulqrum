import ctypes

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
primme_mpi = pytest.importorskip("fulqrum.gpu.eigensolver._primme_mpi")


def larnv_library():
    library = ctypes.CDLL(primme_mpi.__file__)
    if not hasattr(library, "fq_primme_larnv_f64"):
        pytest.skip("the PRIMME extension is built without the device larnv")
    fill = library.fq_primme_larnv_f64
    fill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong),
    ]
    fill.restype = ctypes.c_int
    return fill


def draw(fill, n, seed):
    x = cupy.zeros(n, dtype=cupy.float64)
    iseed = (ctypes.c_longlong * 4)(*seed)
    assert fill(None, x.data.ptr, n, iseed) == 0
    cupy.cuda.runtime.deviceSynchronize()
    return cupy.asnumpy(x), list(iseed)


def test_values_are_uniform_on_open_interval():
    x, _ = draw(larnv_library(), 1 << 22, (1, 2, 3, 5))
    assert np.all(x > -1.0) and np.all(x < 1.0)
    assert abs(x.mean()) < 5e-3
    assert abs(x.var() - 1.0 / 3.0) < 5e-3


def test_same_seed_reproduces_and_seed_advances_to_a_valid_lapack_seed():
    fill = larnv_library()
    first, advanced = draw(fill, 1 << 16, (1, 2, 3, 5))
    again, _ = draw(fill, 1 << 16, (1, 2, 3, 5))
    np.testing.assert_array_equal(first, again)
    assert advanced != [1, 2, 3, 5]
    assert all(0 <= s < 4096 for s in advanced) and advanced[3] % 2 == 1


def test_successive_calls_with_the_advanced_seed_differ():
    fill = larnv_library()
    first, advanced = draw(fill, 1 << 16, (1, 2, 3, 5))
    second, _ = draw(fill, 1 << 16, tuple(advanced))
    assert not np.allclose(first, second)
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.05
