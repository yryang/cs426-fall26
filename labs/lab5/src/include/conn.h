#pragma once

#include "pennyResult.h"
#include "device.h"
#include <cstdint>
#include <cstdlib>

struct PennyTransportComm;

#define PENNY_CACHE_LINE_BYTES 128

// Note on the buffer:
// Tail always >= head
// The region from head to tail is filled slots (ready to be read or sent)
// The region from tail to head is free slots

// Owned (and polled) by sender, written by receiver
struct PennySendMem {
    volatile uint64_t head;
    char pad[PENNY_CACHE_LINE_BYTES - sizeof(uint64_t)];
};

// Owned (and polled) by receiver, written by sender
struct PennyRecvMem {
    volatile uint64_t tail;
    char pad[PENNY_CACHE_LINE_BYTES - sizeof(uint64_t)];
};

struct PennyConn {
    const PennyTransportComm* transportComm;  // null: this connection is not in use
    void* transportResources;  // state of the transport, for example P2P handles
    PennyDevConn dev;          // the record that goes to the GPU
};
