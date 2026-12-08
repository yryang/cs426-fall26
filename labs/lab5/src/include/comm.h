#pragma once

#include "pennyResult.h"
#include "clusterInfo.h"
#include "device.h"
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>

struct PennyChannel;
struct PennyConn;

struct PennyComm {
    PennyClusterInfo cluster;
    MPI_Comm setupComm, dataComm;

    int nSlots;
    int slotBytes;

    int nChannels;
    PennyChannel* channels;
    PennyAlgorithm algorithm;

    PennyDevComm* devComm;
    PennyDevChannel* devChannels;
    volatile uint32_t* abortFlag;

    // The kernels run on this stream, not on the stream of the caller. It is a
    // non-blocking stream: a CUDA copy on the default stream (for example in an MPI
    // library) does not wait for a kernel that is still in progress.
    cudaStream_t kernelStream;
    cudaEvent_t callerEvent;  // the position of the caller's stream at the last call

    bool ready;  // pennyCommCreate completed on this rank

    std::thread proxyThread;
    std::atomic<bool> proxyStop;
    std::vector<PennyConn*> proxyConns;  // Connections with proxy function; created at setup
};
