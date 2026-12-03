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


import os

import pytest

from fulqrum.gpu.distributed import _collective
from fulqrum.gpu.distributed._collective import choose_auto_backend


def test_one_rank_uses_host_mpi():
    assert choose_auto_backend([(True, "node0", "gpu0")])[0] == "host_mpi"


def test_own_gpu_per_rank_uses_nccl(build_record):
    build_record("cuda")
    facts = [(True, "node0", "gpu0"), (True, "node0", "gpu1"), (True, "node1", "gpu0")]
    assert choose_auto_backend(facts)[0] == "nccl"


def test_shared_gpu_uses_host_mpi():
    name, reason = choose_auto_backend(
        [(True, "node0", "gpu0"), (True, "node0", "gpu0")]
    )
    assert name == "host_mpi"
    assert "share" in reason


def test_missing_nccl_on_one_rank_uses_host_mpi():
    assert (
        choose_auto_backend([(True, "node0", "gpu0"), (False, "node1", "")])[0]
        == "host_mpi"
    )


def test_mpi_auto_is_the_same_on_every_rank():
    MPI = pytest.importorskip("mpi4py.MPI")
    pytest.importorskip("cupy")
    comm = MPI.COMM_WORLD
    saved = os.environ.pop("FQ_DIST_BACKEND", None)
    try:
        name = _collective._resolve_backend_name(comm)
    finally:
        if saved is not None:
            os.environ["FQ_DIST_BACKEND"] = saved
    names = comm.allgather(name)
    assert len(set(names)) == 1
    assert name in ("host_mpi", _collective.ccl_backend_name())
    facts = comm.allgather(_collective._auto_backend_facts())
    if len({(host, uuid) for _ok, host, uuid in facts}) < len(facts):
        assert name == "host_mpi"


def test_backend_is_made_once_per_communicator_and_name():
    MPI = pytest.importorskip("mpi4py.MPI")
    pytest.importorskip("cupy")
    _collective.reset_for_testing()
    comm = MPI.COMM_WORLD
    first, _reason = _collective.backend_for(comm, "host_mpi")
    again, _reason = _collective.backend_for(comm, "host_mpi")
    assert again is first
    other_comm = comm.Dup()
    other, _reason = _collective.backend_for(other_comm, "host_mpi")
    assert other is not first
    _collective.reset_for_testing()
    other_comm.Free()


def test_device_identity_uses_the_uuid_or_falls_back_to_the_pci_bus_id(monkeypatch):
    import sys
    import types

    state = {"properties": {"uuid": b"\x01\xab"}}
    runtime = types.SimpleNamespace(
        getDevice=lambda: 0,
        getDeviceProperties=lambda _device: state["properties"],
        deviceGetPCIBusId=lambda _device: "0000:05:00.0",
    )
    cupy = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    assert _collective.device_identity() == "01ab"
    state["properties"] = {"name": b"AMD Instinct MI355X"}
    assert _collective.device_identity() == "0000:05:00.0"


@pytest.fixture
def build_record(monkeypatch, tmp_path):
    from fulqrum.gpu import cuda_runtime

    def write(backend):
        record = tmp_path / "cuda_build.json"
        record.write_text(f'{{"backend": "{backend}"}}')
        monkeypatch.setattr(cuda_runtime, "RECORD", record)

    return write


def _stub_nccl(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "cupy.cuda.nccl", types.ModuleType("nccl"))


def test_the_collective_backend_is_named_after_the_build(build_record):
    build_record("cuda")
    assert _collective.ccl_backend_name() == "nccl"
    build_record("hip")
    assert _collective.ccl_backend_name() == "rccl"


def test_auto_selects_rccl_on_a_hip_build(build_record):
    facts = [(True, "node0", "gpu0"), (True, "node0", "gpu1")]
    build_record("hip")
    name, reason = choose_auto_backend(facts)
    assert name == "rccl"
    assert "RCCL" in reason
    build_record("cuda")
    assert choose_auto_backend(facts)[0] == "nccl"


@pytest.mark.parametrize(
    "build, requested, expected",
    [("hip", "rccl", "rccl"), ("cuda", "nccl", "nccl")],
)
def test_the_named_backend_of_the_build_is_accepted(
    monkeypatch, build_record, build, requested, expected
):
    _stub_nccl(monkeypatch)
    build_record(build)
    assert _collective._resolve_backend_name(None, requested) == expected


@pytest.mark.parametrize(
    "build, requested, use", [("hip", "nccl", "rccl"), ("cuda", "rccl", "nccl")]
)
def test_the_other_builds_backend_name_is_rejected(
    monkeypatch, build_record, build, requested, use
):
    _stub_nccl(monkeypatch)
    build_record(build)
    with pytest.raises(RuntimeError, match=f"use {use}"):
        _collective._resolve_backend_name(None, requested)


def test_the_backend_class_carries_the_name_of_the_build(build_record):
    build_record("hip")
    backend = _collective._make_backend("rccl")
    assert backend.name == "rccl"
