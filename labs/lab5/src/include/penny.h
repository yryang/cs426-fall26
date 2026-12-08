#pragma once

// The public interface of PENNY.

#include "device.h"
#include "pennyResult.h"
#include <cuda_runtime.h>
#include <mpi.h>
#include <cstddef>

struct PennyComm;

extern "C" {

// Starts MPI with MPI_THREAD_MULTIPLE, if it is not started. For a program that does not
// start MPI itself (Python). Select the GPU first.
PennyResult pennyInit(void);

// Stops MPI, if pennyInit started it. Destroy all communicators first.
PennyResult pennyFinalize(void);

const char* pennyResultString(PennyResult result);

// Optional. Selects one GPU for this rank: its rank in the node, or device 0 if only one
// GPU is visible.
PennyResult pennySelectDevice(MPI_Comm comm);

// Makes a communicator on the ranks of userComm. All ranks call it, with the same nChannels.
// If ranks are on different nodes, MPI must have MPI_THREAD_MULTIPLE.
PennyResult pennyCommCreate(MPI_Comm userComm, int nChannels, PennyComm** comm);

// pennyCommCreate on all ranks of the job (MPI_COMM_WORLD).
PennyResult pennyCommCreateWorld(int nChannels, PennyComm** comm);

PennyResult pennyCommRank(const PennyComm* comm, int* rank);
PennyResult pennyCommSize(const PennyComm* comm, int* size);

// All ranks must call it. Accepts null, and a communicator that is not complete.
PennyResult pennyCommDestroy(PennyComm* comm);

// Selects the algorithm of the all-reduce. All ranks must select the same one.
PennyResult pennyCommSetAlgorithm(PennyComm* comm, PennyAlgorithm algorithm);

// recvBuf[i] = sum over all ranks of sendBuf[i]. sendBuf can be recvBuf.
// Starts a kernel and returns. The kernel starts after the work that is in `stream` at
// the time of the call, but it runs on a stream of the communicator. Thus the result is
// ready only after pennyStreamWait returns: work that you add to `stream` later does not
// wait for it. All ranks must make the same calls in the same sequence.
PennyResult pennyAllReduce(PennyComm* comm, const void* sendBuf, void* recvBuf, size_t count,
                           PennyDataType type, cudaStream_t stream);

// Waits for the all-reduce operations of the communicator. `stream` is not used. After
// the timeout it aborts the communicator, which can then only be destroyed.
PennyResult pennyStreamWait(PennyComm* comm, cudaStream_t stream, double timeoutSeconds);

}  // extern "C"
