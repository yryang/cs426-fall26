#include "channel.h"
#include "pennyMem.h"
#include "peer.h"
#include "ring.h"
#include "transport.h"

#include <vector>

static PennyResult setupRing(PennyComm* comm, PennyChannel* channel) {
    int nRanks = comm->cluster.rankCount;
    int rank = comm->cluster.self.identity.rank;

    std::vector<int> order;
    PENNY_CHECK(pennyRingOrder(comm->cluster.peers, channel->id, &order));
    if ((int)order.size() != nRanks) return pennyInternalError;

    PennyRing* ring = &channel->ring;
    ring->index = -1;
    for (int i = 0; i < nRanks; ++i) {
        if (order[i] == rank) ring->index = i;
    }
    if (ring->index < 0) return pennyInternalError;
    ring->prev = &comm->cluster.peers[order[(ring->index + nRanks - 1) % nRanks]];
    ring->next = &comm->cluster.peers[order[(ring->index + 1) % nRanks]];
    return pennySuccess;
}

PennyResult pennyChannelInit(PennyComm* comm, int channelId) {
    PennyChannel* channel = &comm->channels[channelId];
    channel->id = channelId;
    PENNY_CHECK(setupRing(comm, channel));
    PENNY_CHECK(pennyCalloc<PennyChannelPeer*>(&channel->peers, comm->cluster.rankCount));
    PENNY_CHECK(pennyCudaCalloc<PennyDevPeer*>(&channel->devPeers, comm->cluster.rankCount));
    PENNY_CHECK(
        pennyCalloc<PennyDevPeer*>(&channel->devPeersHostPtr, comm->cluster.rankCount));
    return pennySuccess;
}

PennyResult pennyChannelConnect(PennyComm* comm, int channelId) {
    PennyChannel* channel = &comm->channels[channelId];
    const PennyPeerInfo* self = &comm->cluster.self.identity;

    // Receive from previous rank, send to next rank
    const int count = 2;
    int peerRanks[count] = {channel->ring.prev->rank, channel->ring.next->rank};
    bool isSend[count] = {false, true};
    PennyConn* conns[count] = {};
    PennyConnectExchange ours[count] = {};
    PennyConnectExchange theirs[count] = {};

    // Setup
    for (int i = 0; i < count; ++i) {
        int peerRank = peerRanks[i];

        // A ring of 2 ranks has the same peer for both connections
        if (channel->peers[peerRank] == nullptr) {
            PENNY_CHECK(pennyCalloc<PennyChannelPeer>(&channel->peers[peerRank], 1));
            PENNY_CHECK(pennyCudaCalloc<PennyDevPeer>(&channel->devPeersHostPtr[peerRank], 1));
        }
        PennyChannelPeer* peer = channel->peers[peerRank];
        PennyConn* conn = isSend[i] ? &peer->send : &peer->recv;
        conns[i] = conn;

        const PennyTransport* transport = nullptr;
        int transportIndex = 0;
        PENNY_CHECK(pennySelectTransport(self, &comm->cluster.peers[peerRank], &transport,
                                         &transportIndex));
        conn->transportComm = isSend[i] ? &transport->send : &transport->recv;

        ours[i].fromRank = self->rank;
        ours[i].channelId = channelId;
        ours[i].fromSendEnd = isSend[i] ? 1 : 0;
        ours[i].transport = transportIndex;
        ours[i].nSlots = comm->nSlots;
        ours[i].slotBytes = comm->slotBytes;
        PENNY_CHECK(conn->transportComm->setup(comm, channelId, peerRank, conn, &ours[i]));
    }

    // Exchange
    PENNY_CHECK(pennyExchangeConnect(comm, count, peerRanks, ours, theirs));

    // Connect, then copy each connection record to the GPU
    for (int i = 0; i < count; ++i) {
        PennyConn* conn = conns[i];
        PENNY_CHECK(conn->transportComm->connect(comm, &theirs[i], conn));

        // devPeer is a GPU address
        PennyDevPeer* devPeer = channel->devPeersHostPtr[peerRanks[i]];
        PennyDevConn* devConn = isSend[i] ? &devPeer->send : &devPeer->recv;
        PENNY_CHECK(pennyCudaMemcpy<PennyDevConn>(devConn, &conn->dev, 1));

        if (conn->transportComm->proxyProgress != nullptr) {
            comm->proxyConns.push_back(conn);
        }
    }

    PENNY_CHECK(pennyCudaMemcpy<PennyDevPeer*>(channel->devPeers, channel->devPeersHostPtr,
                                               comm->cluster.rankCount));
    return pennySuccess;
}

PennyResult pennyChannelClose(PennyComm* comm, int channelId) {
    PennyChannel* channel = &comm->channels[channelId];
    if (channel->peers == nullptr) return pennySuccess;

    for (int i = 0; i < comm->cluster.rankCount; ++i) {
        PennyChannelPeer* peer = channel->peers[i];
        if (peer == nullptr) continue;

        PennyConn* conns[2] = {&peer->send, &peer->recv};
        for (PennyConn* conn : conns) {
            if (conn->transportComm == nullptr || conn->transportComm->close == nullptr) continue;
            PENNY_CHECK(conn->transportComm->close(conn));
        }
    }
    return pennySuccess;
}

PennyResult pennyChannelFree(PennyComm* comm, int channelId) {
    PennyChannel* channel = &comm->channels[channelId];
    int nRanks = comm->cluster.rankCount;

    if (channel->peers != nullptr) {
        for (int i = 0; i < nRanks; ++i) {
            PennyChannelPeer* peer = channel->peers[i];
            if (peer == nullptr) continue;

            PennyConn* conns[2] = {&peer->send, &peer->recv};
            for (PennyConn* conn : conns) {
                if (conn->transportComm == nullptr) continue;
                PENNY_CHECK(conn->transportComm->free(conn));
                conn->transportComm = nullptr;
            }
            PENNY_CHECK(pennyFree(peer));
            channel->peers[i] = nullptr;
        }
        PENNY_CHECK(pennyFree(channel->peers));
        channel->peers = nullptr;
    }

    if (channel->devPeersHostPtr != nullptr) {
        for (int i = 0; i < nRanks; ++i) {
            if (channel->devPeersHostPtr[i] == nullptr) continue;
            PENNY_CHECK(pennyCudaFree(channel->devPeersHostPtr[i]));
            channel->devPeersHostPtr[i] = nullptr;
        }
        PENNY_CHECK(pennyFree(channel->devPeersHostPtr));
        channel->devPeersHostPtr = nullptr;
    }

    if (channel->devPeers != nullptr) {
        PENNY_CHECK(pennyCudaFree(channel->devPeers));
        channel->devPeers = nullptr;
    }

    return pennySuccess;
}
