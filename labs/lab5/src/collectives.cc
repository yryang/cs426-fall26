#include "penny.h"
#include "comm.h"
#include "device.h"
#include "kernel.h"
#include "pennyResult.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <thread>

static PennyResult checkComm(const PennyComm* comm) {
    if (comm == nullptr || comm->devComm == nullptr) {
        return pennyInvalidArgument;
    }
    if (comm->abortFlag[0] != 0) {
        fprintf(stderr, "PENNY: the communicator was aborted. Destroy it and make a new one.\n");
        return pennyInternalError;
    }
    return pennySuccess;
}

PennyResult pennyCommSetAlgorithm(PennyComm* comm, PennyAlgorithm algorithm) {
    if (comm == nullptr || algorithm != pennyAlgoRing) {
        return pennyInvalidArgument;
    }
    comm->algorithm = algorithm;
    return pennySuccess;
}

PennyResult pennyAllReduce(PennyComm* comm, const void* sendBuf, void* recvBuf, size_t count,
                           PennyDataType type, cudaStream_t stream) {
    PENNY_CHECK(checkComm(comm));
    if (count > 0 && (sendBuf == nullptr || recvBuf == nullptr)) {
        return pennyInvalidArgument;
    }
    PennyDevWork work = {};
    work.algorithm = comm->algorithm;
    work.input = sendBuf;
    work.output = recvBuf;
    work.count = count;
    // The kernel starts after the work that is now in the stream of the caller.
    PENNY_CUDA_CHECK(cudaEventRecord(comm->callerEvent, stream));
    PENNY_CUDA_CHECK(cudaStreamWaitEvent(comm->kernelStream, comm->callerEvent, 0));
    PENNY_CHECK(pennyKernelLaunch(comm->devComm, comm->nChannels, &work, type,
                                  comm->kernelStream));
    return pennySuccess;
}

PennyResult pennyStreamWait(PennyComm* comm, cudaStream_t, double timeoutSeconds) {
    if (comm == nullptr || comm->abortFlag == nullptr) {
        return pennyInvalidArgument;
    }
    cudaStream_t stream = comm->kernelStream;
    auto start = std::chrono::steady_clock::now();
    while (true) {
        cudaError_t state = cudaStreamQuery(stream);
        if (state == cudaSuccess) break;
        if (state != cudaErrorNotReady) {
            fprintf(stderr, "CUDA error in pennyStreamWait: %s\n", cudaGetErrorString(state));
            return pennyCudaError;
        }

        std::chrono::duration<double> waited = std::chrono::steady_clock::now() - start;
        if (waited.count() > timeoutSeconds) {
            // The kernels see the flag in their wait loops and return
            fprintf(stderr, "PENNY: no result after %.1f s. Abort.\n", timeoutSeconds);
            comm->abortFlag[0] = 1;
            PENNY_CUDA_CHECK(cudaStreamSynchronize(stream));
            return pennyInternalError;
        }
        // Poll with no sleep at first: a sleep adds up to 0.1 ms to the measured time.
        if (waited.count() > 5e-3) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else {
            std::this_thread::yield();
        }
    }

    // The proxy sets the flag if a transfer fails
    if (comm->abortFlag[0] != 0) {
        return pennyInternalError;
    }
    return pennySuccess;
}
