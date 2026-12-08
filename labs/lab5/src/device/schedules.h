#pragma once

// The schedules of the all-reduce, for one channel
// In the ring, rank at index receives from index - 1 and sends to index + 1

#include "device.h"
#include "primitives.h"
#include <cstdint>

PENNY_DEVICE int64_t pennyMin(int64_t a, int64_t b) {
    return a < b ? a : b;
}

PENNY_DEVICE int64_t pennyMax(int64_t a, int64_t b) {
    return a > b ? a : b;
}

// The part of `count` elements that channel `channelId` handles.
PENNY_DEVICE void pennyChannelPart(int64_t count, int nChannels, int channelId, int64_t* offset,
                                   int64_t* partCount) {
    int64_t base = count / nChannels;
    int64_t extra = count % nChannels;
    *offset = channelId * base + pennyMin(channelId, extra);
    *partCount = base + (channelId < extra ? 1 : 0);
}

// Ring all-reduce (sum)
// The sum of each chunk accumulates around the ring one time and is then copied around the ring
template <typename T>
PENNY_DEVICE void pennyRingAllReduce(PennyPrims<T>* prims, int index, int nRanks, int64_t offset,
                                     int64_t count) {
    // Your code here (1C).
}

template <typename T>
PENNY_DEVICE void pennyRunAllReduce(PennyDevComm* comm, const PennyDevWork* work, int channelId,
                                    int threadId, int threadCount, int* abortedShared) {
    PennyPrims<T> prims;
    prims.init(comm, channelId, threadId, threadCount, abortedShared, (const T*)work->input,
               (T*)work->output);

    int64_t offset = 0;
    int64_t count = 0;
    pennyChannelPart((int64_t)work->count, comm->nChannels, channelId, &offset, &count);

    const PennyDevRing* ring = &comm->channels[channelId].ring;
    if (*abortedShared == 0) {
        if (work->algorithm == pennyAlgoRing) {
            pennyRingAllReduce(&prims, ring->index, comm->nRanks, offset, count);
        }
    }
    prims.finish();
}
