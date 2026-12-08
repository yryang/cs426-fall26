#pragma once

// Flow control and primitives
// Ifdefs allow for compiling for the host for testing

#include "device.h"
#include <cstdint>

#ifdef __CUDACC__
#define PENNY_DEVICE __device__ __forceinline__
#else
#include <atomic>
#include <thread>
#define PENNY_DEVICE inline
#endif

#ifndef __CUDACC__
// Host only: the simulation test supplies the barrier of the block for each thread
inline thread_local void (*pennyHostBarrier)(void*) = nullptr;
inline thread_local void* pennyHostBarrierArg = nullptr;
#endif

// Synchronize threads
PENNY_DEVICE void pennyBarrier() {
#ifdef __CUDACC__
    __syncthreads();
#else
    if (pennyHostBarrier != nullptr) pennyHostBarrier(pennyHostBarrierArg);
#endif
}

// Memory operations before the fence are ordered before memory operations after it,
// for all observers of the node
PENNY_DEVICE void pennyFence() {
#ifdef __CUDACC__
    __threadfence_system();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Yield the thread so that CPU can operate for many gpu cores when testing
PENNY_DEVICE void pennyPause() {
#ifndef __CUDACC__
    std::this_thread::yield();
#endif
}

// Working state of a thread for a single operation
template <typename T>
struct PennyPrims {
    int tid;
    int nThreads;
    int nSlots;
    int slotBytes;

    PennyDevConn* recvConn;
    PennyDevConn* sendConn;
    uint64_t recvStep;       // slots read
    uint64_t sendStep;       // slots written

    volatile uint32_t* abortFlag;
    int* aborted;                  // set by thread 0, read by all threads of the block

    const T* input;
    T* output;

    PENNY_DEVICE void init(PennyDevComm* comm, int channelId, int threadId, int threadCount,
                           int* abortedShared, const T* in, T* out) {
        tid = threadId;
        nThreads = threadCount;
        nSlots = comm->nSlots;
        slotBytes = comm->slotBytes;
        abortFlag = comm->abortFlag;
        aborted = abortedShared;
        input = in;
        output = out;

        PennyDevChannel* channel = &comm->channels[channelId];
        PennyDevPeer* prev = channel->peers[channel->ring.prev];
        PennyDevPeer* next = channel->peers[channel->ring.next];
        recvConn = (prev != nullptr) ? &prev->recv : nullptr;
        sendConn = (next != nullptr) ? &next->send : nullptr;

        bool ok = recvConn != nullptr && sendConn != nullptr && recvConn->slots != nullptr &&
                  sendConn->slots != nullptr;
        if (!ok) {
            if (tid == 0) *aborted = 1;
            recvStep = 0;
            sendStep = 0;
        } else {
            recvStep = recvConn->step;
            sendStep = sendConn->step;
        }
        pennyBarrier();
    }

    PENNY_DEVICE void finish() {
        pennyBarrier();
        if (tid == 0 && *aborted == 0) {
            recvConn->step = recvStep;
            sendConn->step = sendStep;
        }
    }

    PENNY_DEVICE int slotElems() const { return slotBytes / (int)sizeof(T); }

    PENNY_DEVICE T* recvSlot() const {
        return (T*)(recvConn->slots + (recvStep % (uint64_t)nSlots) * (uint64_t)slotBytes);
    }

    PENNY_DEVICE T* sendSlot() const {
        return (T*)(sendConn->slots + (sendStep % (uint64_t)nSlots) * (uint64_t)slotBytes);
    }

    // Waits until the peers are ready for this step: data to receive, space to send
    PENNY_DEVICE void waitPeer(bool useRecv, bool useSend) {
        // Your code here (1A).
    }

    // Publishes this step to the peers. Call it when all threads have completed the step
    PENNY_DEVICE void postPeer(bool useRecv, bool useSend, int64_t count) {
        // Your code here (1A).
    }

    // One step. A step with count 0 does the flow control only: all ranks must do the
    // same number of steps
    PENNY_DEVICE void genericOp(bool useRecv, bool useSend, bool useInput, bool useOutput,
                                int64_t inOffset, int64_t outOffset, int64_t count) {
        // Your code here (1B).
    }

    PENNY_DEVICE void send(int64_t inOffset, int64_t count) {
        // Your code here (1B).
    }

    PENNY_DEVICE void recv(int64_t outOffset, int64_t count) {
        // Your code here (1B).
    }

    PENNY_DEVICE void recvReduceSend(int64_t inOffset, int64_t count) {
        // Your code here (1B).
    }

    PENNY_DEVICE void recvReduceCopySend(int64_t inOffset, int64_t outOffset, int64_t count) {
        // Your code here (1B).
    }

    PENNY_DEVICE void recvCopySend(int64_t outOffset, int64_t count) {
        // Your code here (1B).
    }
};
