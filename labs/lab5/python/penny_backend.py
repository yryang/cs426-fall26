"""PENNY as a backend of PyTorch Distributed.

    import penny_backend  # registers the backend "penny"
    dist.init_process_group("penny")

The all-reduce goes to PENNY. All other collectives, and the all-reduces that
PENNY cannot do (an operation other than SUM, a type that PENNY does not have,
a tensor that is not contiguous or not on the GPU), go to an NCCL backend that
this process group holds. DDP needs only all-reduce, broadcast and all-gather.

PENNY runs its kernel on a stream of its own, after the work that is on the
current stream. The all-reduce here waits for the result (pennyStreamWait), with
PENNY's time limit, before it returns. Thus it is synchronous: DDP cannot overlap
it with the backward pass, as it does with NCCL. NCCL starts its operations after
the work on the current stream, and DDP waits for each NCCL operation before it
continues. Thus the PENNY and NCCL kernels do not run at the same time.

Start the program through scripts/penny_run.sh. The rank of PyTorch must be
the rank of MPI.
"""

import atexit
import os

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _create_work_from_future

import penny

_SUM = dist.ReduceOp.SUM


class PennyProcessGroup(dist.ProcessGroup):
    def __init__(self, store, rank, size, timeout):
        super().__init__(rank, size)
        self._rank, self._size = rank, size
        self._timeout_seconds = timeout.total_seconds()

        # The fallback for everything that PENNY does not do.
        self._nccl = dist.ProcessGroupNCCL(dist.PrefixStore("nccl/", store), rank, size, timeout)
        self._register_backend(torch.device("cuda"), dist.ProcessGroup.BackendType.NCCL, self._nccl)
        self._set_default_backend(dist.ProcessGroup.BackendType.NCCL)

        # PENNY needs 2 ranks or more. pennyInit starts MPI with MPI_THREAD_MULTIPLE.
        self._penny = None
        if size >= 2:
            penny.init()
            self._penny = penny.Comm(n_channels=int(os.environ.get("PENNY_CHANNELS", "2")))
            if (self._penny.rank, self._penny.size) != (rank, size):
                raise penny.PennyError(
                    f"MPI rank {self._penny.rank} of {self._penny.size} is not "
                    f"PyTorch rank {rank} of {size}: start through scripts/penny_run.sh")
            atexit.register(self._close)

    def getBackendName(self):
        return "penny"

    def getRank(self):
        return self._rank

    def getSize(self):
        return self._size

    def _penny_can_do(self, tensor, opts):
        return (self._penny is not None and opts.reduceOp == _SUM and tensor.is_cuda
                and tensor.is_contiguous() and str(tensor.dtype) in penny._TYPES)

    def allreduce(self, tensors, opts=None):
        opts = opts if opts is not None else dist.AllreduceOptions()
        if not all(self._penny_can_do(t, opts) for t in tensors):
            return self._nccl.allreduce(tensors, opts)
        for t in tensors:
            self._penny.all_reduce(t)  # in place
        # PENNY's stream is not the current stream: wait here, so that the result
        # is complete for all later work. This also applies PENNY's time limit.
        self._penny.wait(self._timeout_seconds)
        future = torch.futures.Future()
        future.set_result(tensors)
        return _create_work_from_future(future)

    def _close(self):
        if self._penny is not None:
            torch.cuda.synchronize()
            self._penny.close()
            self._penny = None
            penny.finalize()


def _create(store, rank, size, timeout):
    return PennyProcessGroup(store, rank, size, timeout)


dist.Backend.register_backend("penny", _create, devices=["cuda"])
