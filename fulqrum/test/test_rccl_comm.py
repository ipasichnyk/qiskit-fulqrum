"""RcclComm collectives; run with `srun -n N python -m pytest -m mpi` (one rank also works)."""

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("cupy.cuda.nccl")

from fulqrum.gpu.distributed.local_comm import LOCAL_MPI, mpi_namespace  # noqa: E402
from fulqrum.gpu.distributed.rccl_comm import RcclComm  # noqa: E402

pytestmark = pytest.mark.mpi


@pytest.fixture(scope="module")
def comm():
    return RcclComm.world()


def test_the_world_has_distinct_ranks(comm):
    assert sorted(comm.allgather(comm.Get_rank())) == list(range(comm.Get_size()))
    assert set(comm.allgather(comm.Get_size())) == {comm.Get_size()}


def test_object_collectives(comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    payload = {"rank": rank, "text": "x" * (rank * 1000 + 1)}
    gathered = comm.allgather(payload)
    assert [item["rank"] for item in gathered] == list(range(size))
    assert [len(item["text"]) for item in gathered] == [r * 1000 + 1 for r in range(size)]
    assert comm.allreduce(rank + 1, op=LOCAL_MPI.SUM) == size * (size + 1) // 2
    assert comm.allreduce(float(rank), op=LOCAL_MPI.MAX) == size - 1
    assert comm.allreduce(rank, op=LOCAL_MPI.MIN) == 0
    assert comm.bcast("root" if rank == size - 1 else None, root=size - 1) == "root"
    gathered_at_root = comm.gather(rank, root=0)
    assert gathered_at_root == (list(range(size)) if rank == 0 else None)


def test_numeric_collectives(comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    local = np.arange(5, dtype=np.float64) + rank
    total = np.zeros(5)
    comm.Allreduce(local, total, op=LOCAL_MPI.SUM)
    np.testing.assert_array_equal(total, np.arange(5) * size + size * (size - 1) / 2)
    in_place = local.copy()
    comm.Allreduce(LOCAL_MPI.IN_PLACE, [in_place, LOCAL_MPI.DOUBLE], op=LOCAL_MPI.MAX)
    np.testing.assert_array_equal(in_place, np.arange(5) + size - 1)
    buffer = np.full(4, float(rank), dtype=np.float64)
    comm.Bcast([buffer, LOCAL_MPI.DOUBLE], root=size - 1)
    np.testing.assert_array_equal(buffer, np.full(4, size - 1.0))
    send = (np.arange(size, dtype=np.int32) + 100 * rank).astype(np.int32)
    received = np.empty_like(send)
    comm.Alltoall(send, received)
    np.testing.assert_array_equal(received, 100 * np.arange(size) + rank)


def test_split_dup_and_split_type(comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    width = 2 if size % 2 == 0 and size > 1 else 1
    rows = comm.Split(color=rank // width, key=rank)
    columns = comm.Split(color=rank % width, key=rank)
    assert rows.Get_size() == width and rows.Get_rank() == rank % width
    assert columns.Get_size() == size // width and columns.Get_rank() == rank // width
    assert rows.allgather(rank) == [r for r in range(size) if r // width == rank // width]
    assert columns.allreduce(1) == size // width
    duplicate = comm.Dup()
    assert duplicate.allreduce(1) == size
    node = comm.Split_type(mpi_namespace(comm).COMM_TYPE_SHARED, key=rank)
    assert node.allreduce(1) == len(node.allgather(rank))
    for child in (rows, columns, duplicate, node):
        child.Free()
