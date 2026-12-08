#include "comm.h"
#include "channel.h"
#include "conn.h"
#include "pennyResult.h"
#include "proxy.h"
#include "transport.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <sched.h>

// Note: NCCL employs a service thread that feeds the proxy thread with jobs
// We have ommitted that here for simplicity

static void proxyThread(PennyComm* comm) {
    // The CUDA device is a setting of each thread. A GPU-aware MPI makes
    // CUDA calls in the thread that calls it, which is this thread.
    if (cudaSetDevice(comm->cluster.self.device) != cudaSuccess) {
        fprintf(stderr, "PENNY proxy: cudaSetDevice(%d) failed\n", comm->cluster.self.device);
        comm->abortFlag[0] = 1;
        return;
    }

    while (!comm->proxyStop.load()) {
        for (PennyConn* conn : comm->proxyConns) {
            PennyResult result = conn->transportComm->proxyProgress(comm, conn);
            if (result != pennySuccess) {
                fprintf(stderr, "PENNY proxy: progress failed with result %d\n", (int)result);
                comm->abortFlag[0] = 1;
                return;
            }
        }
        sched_yield();
    }
}

PennyResult pennyProxyStart(PennyComm* comm) {
    comm->proxyStop.store(false);
    comm->proxyThread = std::thread(proxyThread, comm);
    return pennySuccess;
}

PennyResult pennyProxyStop(PennyComm* comm) {
    comm->proxyStop.store(true);
    if (comm->proxyThread.joinable()) {
        comm->proxyThread.join();
    }
    return pennySuccess;
}
