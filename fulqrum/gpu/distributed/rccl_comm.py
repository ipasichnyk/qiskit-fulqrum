"""A communicator built on NCCL/RCCL alone, so a GPU job needs no MPI library.

`RcclComm` implements the subset of the mpi4py communicator interface that the GPU
workflow uses. Host data is staged through the GPU for every collective.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import socket
import sys
import threading
import time
from functools import reduce
from pathlib import Path

import numpy as np

from .local_comm import LOCAL_MPI

BOOTSTRAP_TIMEOUT_S = 600.0
STALE_SLACK_S = 60.0
_NO_COLOR = -1

logger = logging.getLogger(__name__)

_world = None
_world_lock = threading.Lock()


def _nccl():
    import cupy.cuda.nccl as nccl  # noqa: PLC0415

    return nccl


def _cupy():
    import cupy  # noqa: PLC0415

    return cupy


def _datatype(dtype):
    nccl = _nccl()
    table = {
        np.dtype(np.float64): nccl.NCCL_FLOAT64,
        np.dtype(np.float32): nccl.NCCL_FLOAT32,
        np.dtype(np.int32): nccl.NCCL_INT32,
        np.dtype(np.int64): nccl.NCCL_INT64,
        np.dtype(np.uint64): nccl.NCCL_UINT64,
        np.dtype(np.uint8): nccl.NCCL_UINT8,
    }
    try:
        return table[np.dtype(dtype)]
    except KeyError:
        raise NotImplementedError(f"RcclComm does not support dtype {dtype}") from None


def _reduce_op(op):
    nccl = _nccl()
    table = {
        "SUM": nccl.NCCL_SUM,
        "PROD": nccl.NCCL_PROD,
        "MIN": nccl.NCCL_MIN,
        "MAX": nccl.NCCL_MAX,
    }
    try:
        return table[op.name]
    except (KeyError, AttributeError):
        raise NotImplementedError(f"RcclComm does not support reduction {op}") from None


def _buffer(spec):
    return spec[0] if isinstance(spec, (list, tuple)) else spec


def launch_rank_and_size() -> tuple:
    """Rank and size of this process in its `srun` step; (0, 1) outside a step."""
    if "SLURM_PROCID" in os.environ and "SLURM_STEP_NUM_TASKS" in os.environ:
        return int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_STEP_NUM_TASKS"])
    return 0, 1


def _rendezvous_path() -> Path:
    from ..config import read  # noqa: PLC0415

    directory = (
        read("FQ_RCCL_RENDEZVOUS_DIR")
        or os.environ.get("SLURM_SUBMIT_DIR")
        or os.getcwd()
    )
    job = os.environ.get("SLURM_JOB_ID", "0")
    step = os.environ.get("SLURM_STEP_ID", "0")
    return Path(directory) / f"fq_rccl_uid.{job}.{step}"


def _encode(unique_id) -> str:
    # CuPy returns the id as bytes (older versions as a tuple of ints).
    if isinstance(unique_id, bytes):
        return json.dumps({"hex": unique_id.hex()})
    return json.dumps({"ints": list(unique_id)})


def _decode(text: str):
    data = json.loads(text)
    return bytes.fromhex(data["hex"]) if "hex" in data else tuple(data["ints"])


def _share_unique_id(rank: int, size: int) -> tuple:
    """Rank 0 creates the id and publishes it on the shared filesystem; the rest read it."""
    nccl = _nccl()
    if size == 1:
        return nccl.get_unique_id()
    path = _rendezvous_path()
    if rank == 0:
        unique_id = nccl.get_unique_id()
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(_encode(unique_id))
        os.replace(temporary, path)
        return unique_id
    import psutil  # noqa: PLC0415

    # A file older than this process was left by an earlier launch in the same step.
    oldest = psutil.Process().create_time() - STALE_SLACK_S
    deadline = time.monotonic() + BOOTSTRAP_TIMEOUT_S
    while True:
        try:
            if path.stat().st_mtime < oldest:
                raise ValueError("stale rendezvous file")
            return _decode(path.read_text())
        except (OSError, ValueError):
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"rank {rank} waited {BOOTSTRAP_TIMEOUT_S:.0f} s for {path}; set "
                    "FQ_RCCL_RENDEZVOUS_DIR to a directory all ranks can see"
                ) from None
            time.sleep(0.05)


def _select_device() -> int:
    """Bind this rank to the GPU of its local index (device 0 if Slurm already did)."""
    cupy = _cupy()
    count = int(cupy.cuda.runtime.getDeviceCount())
    device = int(os.environ.get("SLURM_LOCALID", "0")) % count
    cupy.cuda.Device(device).use()
    return device


class RcclComm:
    mpi_constants = LOCAL_MPI
    is_rccl = True

    def __init__(self, communicator, rank: int, size: int, owns: bool = True):
        self.device_id = int(_cupy().cuda.runtime.getDevice())
        self.rccl_communicator = communicator
        self._rank = int(rank)
        self._size = int(size)
        self._owns = owns
        self._lock = threading.RLock()

    @classmethod
    def world(cls) -> "RcclComm":
        """The communicator of all Slurm tasks, created once per process."""
        global _world
        with _world_lock:
            if _world is None:
                _world = cls._bootstrap()
            return _world

    @classmethod
    def _bootstrap(cls) -> "RcclComm":
        rank, size = launch_rank_and_size()
        _select_device()
        try:
            unique_id = _share_unique_id(rank, size)
            communicator = _nccl().NcclCommunicator(size, unique_id, rank)
            comm = cls(communicator, rank, size, owns=False)
            comm.Barrier()
        finally:
            if rank == 0 and size > 1:
                try:
                    _rendezvous_path().unlink()
                except OSError:
                    pass
        return comm

    def Get_rank(self) -> int:  # noqa: N802
        return self._rank

    def Get_size(self) -> int:  # noqa: N802
        return self._size

    def _stream(self):
        return _cupy().cuda.get_current_stream()

    def _allgather_array(self, send: np.ndarray) -> np.ndarray:
        """All-gather equal-size 1-D host arrays through the GPU."""
        cupy = _cupy()
        send = np.ascontiguousarray(send)
        count = int(send.size)
        d_send = cupy.asarray(send)
        d_recv = cupy.empty(count * self._size, dtype=send.dtype)
        stream = self._stream()
        with self._lock:
            self.rccl_communicator.allGather(
                int(d_send.data.ptr),
                int(d_recv.data.ptr),
                count,
                _datatype(send.dtype),
                int(stream.ptr),
            )
            stream.synchronize()
        return d_recv.get()

    def allgather(self, value) -> list:
        if self._size == 1:
            return [value]
        payload = np.frombuffer(
            pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL), dtype=np.uint8
        )
        lengths = self._allgather_array(np.array([payload.size], dtype=np.int64))
        longest = int(lengths.max())
        padded = np.zeros(longest, dtype=np.uint8)
        padded[: payload.size] = payload
        gathered = self._allgather_array(padded).reshape(self._size, longest)
        return [
            pickle.loads(gathered[r, : int(lengths[r])].tobytes())
            for r in range(self._size)
        ]

    def allreduce(self, value, op=LOCAL_MPI.SUM):
        return reduce(op.function, self.allgather(value))

    def gather(self, value, root: int = 0):
        values = self.allgather(value)
        return values if self._rank == root else None

    def bcast(self, value, root: int = 0):
        return self.allgather(value if self._rank == root else None)[root]

    def Barrier(self) -> None:  # noqa: N802
        self.Allreduce(
            np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64), LOCAL_MPI.SUM
        )

    def Allreduce(self, sendbuf, recvbuf, op=LOCAL_MPI.SUM) -> None:  # noqa: N802
        recv = _buffer(recvbuf)
        send = recv if sendbuf is LOCAL_MPI.IN_PLACE else _buffer(sendbuf)
        if self._size == 1:
            if send is not recv:
                recv[...] = send
            return
        cupy = _cupy()
        host = np.ascontiguousarray(send)
        device = cupy.asarray(host)
        stream = self._stream()
        with self._lock:
            self.rccl_communicator.allReduce(
                int(device.data.ptr),
                int(device.data.ptr),
                int(device.size),
                _datatype(host.dtype),
                _reduce_op(op),
                int(stream.ptr),
            )
            stream.synchronize()
        recv[...] = device.get().reshape(recv.shape)

    def Bcast(self, buf, root: int = 0) -> None:  # noqa: N802
        array = _buffer(buf)
        if self._size == 1:
            return
        cupy = _cupy()
        host = np.ascontiguousarray(array)
        device = cupy.asarray(host)
        stream = self._stream()
        with self._lock:
            self.rccl_communicator.bcast(
                int(device.data.ptr),
                int(device.size),
                _datatype(host.dtype),
                int(root),
                int(stream.ptr),
            )
            stream.synchronize()
        array[...] = device.get().reshape(array.shape)

    def Alltoall(self, sendbuf, recvbuf) -> None:  # noqa: N802
        send, recv = _buffer(sendbuf), _buffer(recvbuf)
        if self._size == 1:
            recv[...] = send
            return
        nccl, cupy = _nccl(), _cupy()
        host = np.ascontiguousarray(send).reshape(self._size, -1)
        block = int(host.shape[1])
        d_send = cupy.asarray(host)
        d_recv = cupy.empty_like(d_send)
        dtype = _datatype(host.dtype)
        itemsize = host.dtype.itemsize
        stream = self._stream()
        with self._lock:
            nccl.groupStart()
            for peer in range(self._size):
                offset = peer * block * itemsize
                self.rccl_communicator.send(
                    int(d_send.data.ptr) + offset, block, dtype, peer, int(stream.ptr)
                )
                self.rccl_communicator.recv(
                    int(d_recv.data.ptr) + offset, block, dtype, peer, int(stream.ptr)
                )
            nccl.groupEnd()
            stream.synchronize()
        recv[...] = d_recv.get().reshape(recv.shape)

    def Split(self, color: int = 0, key: int = 0):  # noqa: N802
        members = self.allgather((int(color), int(key), self._rank))
        undefined = int(color) == LOCAL_MPI.UNDEFINED
        with self._lock:
            child = self.rccl_communicator.commSplit(
                _NO_COLOR if undefined else int(color), int(key)
            )
        if undefined:
            return None
        same = sorted((k, r) for c, k, r in members if c == int(color))
        index = [r for _, r in same].index(self._rank)
        return RcclComm(child, index, len(same))

    def Split_type(self, split_type=None, key: int = 0):  # noqa: N802
        hosts = self.allgather(socket.gethostname())
        return self.Split(sorted(set(hosts)).index(hosts[self._rank]), key)

    def Dup(self):  # noqa: N802
        return self.Split(0, self._rank)

    def Free(self) -> None:  # noqa: N802
        if self._owns and self.rccl_communicator is not None:
            self.rccl_communicator.destroy()
        self.rccl_communicator = None

    def Abort(self, errorcode: int = 1) -> None:  # noqa: N802
        """Stop this process at once; `srun --kill-on-bad-exit=1` ends the other ranks."""
        sys.stderr.write(f"RcclComm: rank {self._rank} aborting (code {errorcode})\n")
        sys.stderr.flush()
        try:
            self.rccl_communicator.abort()
        except Exception:  # noqa: BLE001
            pass
        os._exit(int(errorcode) or 1)


def world_comm():
    """The default communicator: mpi4py's `COMM_WORLD` or `RcclComm.world()`, per `FQ_COMM`."""
    from ..config import read  # noqa: PLC0415

    choice = str(read("FQ_COMM"))
    if choice != "rccl":
        try:
            from mpi4py import MPI  # noqa: PLC0415
        except ImportError:
            if choice == "mpi":
                raise
        else:
            _rank, tasks = launch_rank_and_size()
            if tasks == 1 or MPI.COMM_WORLD.Get_size() > 1:
                return MPI.COMM_WORLD
            # Plain `srun` without PMI gives every task a one-rank COMM_WORLD.
            if choice == "mpi":
                raise RuntimeError(
                    f"mpi4py's COMM_WORLD has one rank but the srun step has {tasks} "
                    "tasks; launch with `srun --mpi=pmix` or set FQ_COMM=rccl"
                )
            logger.warning(
                "mpi4py's COMM_WORLD has one rank but the srun step has %d tasks; "
                "using RcclComm",
                tasks,
            )
    return RcclComm.world()
