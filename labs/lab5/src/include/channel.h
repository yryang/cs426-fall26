#pragma once

#include "pennyResult.h"
#include "device.h"
#include "peer.h"
#include "comm.h"
#include <cstdlib>

struct PennyRing {
    PennyPeerInfo* prev;
    PennyPeerInfo* next;
    int index;  // position of this rank in the ring
};

struct PennyChannel {
    int id;  // index in communicator
    PennyRing ring;

    // Each array has one entry for each rank.
    // A null entry: no connection to that rank.
    PennyChannelPeer** peers;        // host array of host pointers
    PennyDevPeer** devPeers;         // GPU array of GPU pointers, for the kernel
    PennyDevPeer** devPeersHostPtr;  // host array of the same GPU pointers, for setup
};

PennyResult pennyChannelInit(PennyComm* comm, int channelId);

PennyResult pennyChannelConnect(PennyComm* comm, int channelId);

// Releases what the connections of the channel got from their peers.
// All ranks call it before a rank calls pennyChannelFree.
PennyResult pennyChannelClose(PennyComm* comm, int channelId);

PennyResult pennyChannelFree(PennyComm* comm, int channelId);
