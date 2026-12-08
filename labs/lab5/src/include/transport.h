#pragma once

#include "pennyResult.h"
#include <cstdlib>

struct PennyComm;
struct PennyConn;
struct PennyPeerInfo;

#define PENNY_CONNECT_EXCHANGE_BYTES 128
struct PennyConnectExchange {
    // Common part: the general code fills it and checks it.
    int fromRank;
    int channelId;
    int fromSendEnd;  // 1: written by the send end of the connection
    int transport;    // index of the selected transport
    int nSlots;
    int slotBytes;
    // Transport part: only the transport reads and writes it.
    char data[PENNY_CONNECT_EXCHANGE_BYTES];
};

struct PennyTransportComm {
    PennyResult (*setup)(PennyComm* comm, int channelId, int peerRank, PennyConn* conn,
                         PennyConnectExchange* out);
    PennyResult (*connect)(PennyComm* comm, const PennyConnectExchange* fromPeer,
                           PennyConn* conn);
    // Releases what this end got from the peer. Can be null.
    // All ranks call it before a rank calls free.
    PennyResult (*close)(PennyConn* conn);
    PennyResult (*free)(PennyConn* conn);
    PennyResult (*proxyProgress)(PennyComm* comm, PennyConn* conn);
};

struct PennyTransport {
    const char* name;
    bool (*canConnect)(const PennyPeerInfo* a, const PennyPeerInfo* b);
    PennyTransportComm send;
    PennyTransportComm recv;
};

extern PennyTransport pennyP2pTransport;
extern PennyTransport pennyNetTransport;

// Exchanges the connect messages of all connections of a channel in one step, and checks
// that the common parts agree.
PennyResult pennyExchangeConnect(PennyComm* comm, int count, const int* peerRanks,
                                 const PennyConnectExchange* ours,
                                 PennyConnectExchange* theirs);

// Returns the first transport that can connect the two ranks, and its index.
PennyResult pennySelectTransport(const PennyPeerInfo* a, const PennyPeerInfo* b,
                                 const PennyTransport** transport, int* index);
