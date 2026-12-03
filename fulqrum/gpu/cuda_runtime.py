# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


from __future__ import annotations

import json
from pathlib import Path

RECORD = Path(__file__).with_name("cuda_build.json")

_checked = False


def _major(version):

    return int(str(version).split(".")[0])


def mismatch_error(toolkit, runtime):

    if _major(toolkit) == _major(runtime):
        return None
    return (
        f"Fulqrum's GPU module was built with CUDA {toolkit} but CuPy uses CUDA "
        f"{runtime}. Install the matching CuPy (e.g. cupy-cuda{_major(toolkit)}x) "
        "and reinstall Fulqrum without the [gpu] extra, or use a CUDA "
        f"{_major(runtime)} toolkit. See GPU_INSTALL.md."
    )


def backend_mismatch_error(built, runtime_is_hip):
    """Return a message when CuPy's backend differs from the one Fulqrum was built for."""
    if (built == "hip") == bool(runtime_is_hip):
        return None
    want, have = ("ROCm", "CUDA") if built == "hip" else ("CUDA", "ROCm")
    return (
        f"Fulqrum's GPU module was built for {want} but CuPy is a {have} build. "
        f"Install the {want} CuPy (for ROCm the amd-cupy wheel) or rebuild Fulqrum "
        f"for {have}. See GPU_INSTALL.md."
    )


def built_version(record=None):

    path = RECORD if record is None else Path(record)
    try:
        return str(json.loads(path.read_text())["cuda_toolkit"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def built_backend(record=None):

    path = RECORD if record is None else Path(record)
    try:
        return str(json.loads(path.read_text()).get("backend", "cuda"))
    except (OSError, ValueError, AttributeError):
        return "cuda"


def block_size_multiple(record=None):
    """Threads per block must be a multiple of this: 64 lanes per AMD wavefront, 32 on NVIDIA."""
    return 64 if built_backend(record) == "hip" else 32


def require_cuda_backend(feature, record=None):
    """Raise if the module was built for HIP, where `feature` is not supported."""
    if built_backend(record) == "hip":
        raise RuntimeError(f"{feature} is not supported on the HIP/ROCm build")


def shared_per_block_limit():
    """Largest shared memory one block can use: the opt-in limit on CUDA, the LDS size on HIP."""
    import cupy

    device = cupy.cuda.Device()
    if built_backend() == "hip":
        properties = cupy.cuda.runtime.getDeviceProperties(device.id)
        return int(properties["sharedMemPerBlock"])
    return int(device.attributes["MaxSharedMemoryPerBlockOptin"])


def runtime_version():

    import cupy

    version = int(cupy.cuda.runtime.runtimeGetVersion())
    return f"{version // 1000}.{(version % 1000) // 10}"


def check_cuda_runtime():

    global _checked
    if _checked:
        return
    if RECORD.is_file():
        import cupy

        error = backend_mismatch_error(
            built_backend(), getattr(cupy.cuda.runtime, "is_hip", False)
        )
        if error is not None:
            raise RuntimeError(error)
    toolkit = built_version()
    if toolkit is not None:
        error = mismatch_error(toolkit, runtime_version())
        if error is not None:
            raise RuntimeError(error)
    _checked = True
