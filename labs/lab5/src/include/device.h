#pragma once

// All the structures that a kernel can see

#include <cstdint>

struct PennyDevConn {
    char* slots;
    volatile uint64_t* head;
    volatile uint64_t* tail;
    volatile uint32_t* sizes;  // bytes of data in each slot. Null: the transport does not use it
    uint64_t step;
};

struct PennyDevPeer {
    PennyDevConn send;
    PennyDevConn recv;
};

struct PennyDevRing {
    int prev;
    int next;
    int index;  // position of this rank in the ring
};

struct PennyDevChannel {
    PennyDevPeer** peers;  // one entry for each rank. Null: no connection.
    PennyDevRing ring;
};

enum PennyDataType { pennyFloat32 = 0, pennyFloat64, pennyInt32, pennyInt64 };

enum PennyAlgorithm { pennyAlgoRing = 0 };

struct PennyDevWork {
    int algorithm;  // a PennyAlgorithm
    const void* input;
    void* output;
    uint64_t count;  // elements from each rank
};

struct PennyDevComm {
    int rank;
    int nRanks;

    int nSlots;
    int slotBytes;

    int nChannels;
    PennyDevChannel* channels;

    volatile uint32_t* abortFlag;
};
