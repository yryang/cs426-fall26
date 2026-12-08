"""The communication hooks for the gradient all-reduce of DDP: one for PENNY, one for NCCL."""

import time

import torch
import torch.distributed as dist


class HookState:
    def __init__(self, comm=None):
        self.comm = comm  # the PENNY communicator; None for the NCCL hook
        self.seconds = 0.0  # time in the all-reduce, for the measurements
        self.calls = 0


def penny_allreduce_hook(state, bucket):
    """DDP calls this for each bucket of gradients. Returns the mean over all ranks."""
    # Your code here (3B). Return a completed torch.futures.Future with the result.
    raise NotImplementedError


def nccl_allreduce_hook(state, bucket):
    """The same hook with the NCCL all-reduce of PyTorch. It also waits for the result,
    so that its time is comparable with the time of the PENNY hook."""
    # Your code here (3B). Wait for the result before you stop the clock.
    raise NotImplementedError
