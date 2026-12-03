import json

import pytest

from fulqrum.gpu.cuda_runtime import (
    block_size_multiple,
    built_backend,
    require_cuda_backend,
)


def record(tmp_path, content):
    path = tmp_path / "cuda_build.json"
    if content is not None:
        path.write_text(json.dumps(content))
    return path


@pytest.mark.parametrize(
    "content,backend,multiple",
    [
        ({"cuda_toolkit": "13.0"}, "cuda", 32),
        ({"cuda_toolkit": "13.0", "backend": "cuda"}, "cuda", 32),
        ({"backend": "hip"}, "hip", 64),
        (None, "cuda", 32),
    ],
)
def test_block_size_multiple_follows_the_built_backend(
    tmp_path, content, backend, multiple
):
    path = record(tmp_path, content)
    assert built_backend(path) == backend
    assert block_size_multiple(path) == multiple


def test_hip_build_rejects_blocks_that_split_a_wavefront(monkeypatch, tmp_path):
    from types import SimpleNamespace  # noqa: PLC0415

    from fulqrum.gpu import cuda_runtime  # noqa: PLC0415
    from fulqrum.gpu.distributed.dist_matvec_tile_resident import (  # noqa: PLC0415
        TileGPUResidentHamiltonian,
    )

    monkeypatch.setattr(cuda_runtime, "RECORD", record(tmp_path, {"backend": "hip"}))
    hsub = SimpleNamespace(spmv=SimpleNamespace(is_real=True))
    for threads in (32, 96, 160):
        with pytest.raises(ValueError, match="multiple of 64"):
            TileGPUResidentHamiltonian(
                hsub, [], [], threads_per_block=threads, comm_backend="inproc"
            )


def test_unsupported_feature_is_rejected_only_on_hip(tmp_path):
    require_cuda_backend(
        "FQ_PRIMME_MANAGED_BASIS", record(tmp_path, {"cuda_toolkit": "13.0"})
    )
    with pytest.raises(RuntimeError, match="FQ_PRIMME_MANAGED_BASIS.*HIP"):
        require_cuda_backend(
            "FQ_PRIMME_MANAGED_BASIS", record(tmp_path, {"backend": "hip"})
        )
