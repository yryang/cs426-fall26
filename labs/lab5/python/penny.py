"""Python binding for PENNY (ctypes).

Start the program through scripts/penny_run.sh, so that each rank has one
GPU before MPI starts. Set PENNY_LIB to the path of libpenny.so if it is
not in ./build.
"""

import ctypes
import os

_FLOAT32, _FLOAT64, _INT32, _INT64 = 0, 1, 2, 3
_TYPES = {"torch.float32": _FLOAT32, "torch.float64": _FLOAT64,
          "torch.int32": _INT32, "torch.int64": _INT64}

_lib = None


class PennyError(RuntimeError):
    pass


def _load():
    global _lib
    if _lib is not None:
        return _lib
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.environ.get("PENNY_LIB", os.path.join(here, "..", "build", "libpenny.so"))
    # RTLD_GLOBAL: Open MPI loads its components later, and they need the MPI symbols.
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)

    p, i, n, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_double
    signatures = {
        "pennyInit": [],
        "pennyFinalize": [],
        "pennyCommCreateWorld": [i, ctypes.POINTER(p)],
        "pennyCommRank": [p, ctypes.POINTER(i)],
        "pennyCommSize": [p, ctypes.POINTER(i)],
        "pennyCommDestroy": [p],
        "pennyAllReduce": [p, p, p, n, i, p],
        "pennyCommSetAlgorithm": [p, i],
        "pennyStreamWait": [p, p, d],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = i
    lib.pennyResultString.argtypes = [i]
    lib.pennyResultString.restype = ctypes.c_char_p
    _lib = lib
    return lib


def _check(result, what):
    if result != 0:
        text = _load().pennyResultString(result).decode()
        raise PennyError(f"{what}: {text}")


def init():
    """Starts MPI, if it is not started. Call it one time, before Comm()."""
    _check(_load().pennyInit(), "pennyInit")


def finalize():
    """Stops MPI, if init() started it. Close all communicators first."""
    _check(_load().pennyFinalize(), "pennyFinalize")


def _tensor_args(tensor):
    """The pointer, element count, type and stream that PENNY needs for a tensor."""
    import torch

    if not tensor.is_cuda:
        raise PennyError("the tensor must be on the GPU")
    if not tensor.is_contiguous():
        raise PennyError("the tensor must be contiguous")
    dtype = _TYPES.get(str(tensor.dtype))
    if dtype is None:
        raise PennyError(f"data type {tensor.dtype} is not supported")
    stream = torch.cuda.current_stream(tensor.device).cuda_stream
    return tensor.data_ptr(), tensor.numel(), dtype, stream


class Comm:
    """A PENNY communicator on all ranks of the job. All ranks must make it."""

    def __init__(self, n_channels=2):
        self._lib = _load()
        handle = ctypes.c_void_p()
        _check(self._lib.pennyCommCreateWorld(n_channels, ctypes.byref(handle)),
               "pennyCommCreateWorld")
        self._handle = handle
        self._stream = None
        rank, size = ctypes.c_int(), ctypes.c_int()
        _check(self._lib.pennyCommRank(handle, ctypes.byref(rank)), "pennyCommRank")
        _check(self._lib.pennyCommSize(handle, ctypes.byref(size)), "pennyCommSize")
        self.rank, self.size = rank.value, size.value

    def all_reduce(self, tensor):
        """Starts the sum of `tensor` over all ranks, in place. Call wait() for the result."""
        ptr, count, dtype, stream = _tensor_args(tensor)
        self.all_reduce_ptr(ptr, count, dtype, stream)

    def set_algorithm(self, algorithm):
        """Selects the all-reduce algorithm (0: ring). All ranks must select the same one."""
        _check(self._lib.pennyCommSetAlgorithm(self._handle, algorithm), "pennyCommSetAlgorithm")

    def all_reduce_ptr(self, ptr, count, dtype, stream):
        _check(self._lib.pennyAllReduce(self._handle, ptr, ptr, count, dtype, stream),
               "pennyAllReduce")
        self._stream = stream

    def wait(self, timeout_seconds=60.0):
        """Waits for the operations that this communicator started."""
        if self._stream is None:
            return
        # ctypes releases the Python lock during the call.
        _check(self._lib.pennyStreamWait(self._handle, self._stream, timeout_seconds),
               "pennyStreamWait")

    def close(self):
        """Releases the communicator. All ranks must call it."""
        if self._handle is not None:
            handle, self._handle = self._handle, None
            _check(self._lib.pennyCommDestroy(handle), "pennyCommDestroy")
