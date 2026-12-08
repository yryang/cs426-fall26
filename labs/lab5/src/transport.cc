#include "clusterInfo.h"
#include "pennyResult.h"
#include "transport.h"
#include "comm.h"
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int connectTag(int channelId, bool fromSendEnd) {
    return 2 * channelId + (fromSendEnd ? 0 : 1);
}

static PennyResult checkConnect(const PennyConnectExchange* ours,
                                const PennyConnectExchange* theirs, int peerRank) {
    bool ok = theirs->fromRank == peerRank && theirs->channelId == ours->channelId &&
              theirs->fromSendEnd != ours->fromSendEnd &&
              theirs->transport == ours->transport && theirs->nSlots == ours->nSlots &&
              theirs->slotBytes == ours->slotBytes;
    if (!ok) {
        fprintf(stderr,
                "[rank %d] connect mismatch with rank %d on channel %d: "
                "from rank %d, channel %d, send end %d/%d, "
                "transport %d/%d, slots %d/%d, slot bytes %d/%d\n",
                ours->fromRank, peerRank, ours->channelId, theirs->fromRank, theirs->channelId,
                ours->fromSendEnd, theirs->fromSendEnd, ours->transport, theirs->transport,
                ours->nSlots, theirs->nSlots, ours->slotBytes, theirs->slotBytes);
        return pennyInvalidArgument;
    }
    return pennySuccess;
}

PennyResult pennyExchangeConnect(PennyComm* comm, int count, const int* peerRanks,
                                 const PennyConnectExchange* ours,
                                 PennyConnectExchange* theirs) {
    std::vector<MPI_Request> requests(2 * count, MPI_REQUEST_NULL);

    for (int i = 0; i < count; ++i) {
        // Send with the tag of our end. Receive with the tag of the other end.
        bool oursIsSendEnd = ours[i].fromSendEnd != 0;
        int sendTag = connectTag(ours[i].channelId, oursIsSendEnd);
        int recvTag = connectTag(ours[i].channelId, !oursIsSendEnd);

        PENNY_MPI_CHECK(MPI_Irecv(&theirs[i], sizeof(PennyConnectExchange), MPI_BYTE,
                                  peerRanks[i], recvTag, comm->setupComm, &requests[2 * i]));
        PENNY_MPI_CHECK(MPI_Isend(&ours[i], sizeof(PennyConnectExchange), MPI_BYTE,
                                  peerRanks[i], sendTag, comm->setupComm,
                                  &requests[2 * i + 1]));
    }

    PENNY_MPI_CHECK(MPI_Waitall(2 * count, requests.data(), MPI_STATUSES_IGNORE));

    for (int i = 0; i < count; ++i) {
        PENNY_CHECK(checkConnect(&ours[i], &theirs[i], peerRanks[i]));
    }
    return pennySuccess;
}

PennyResult pennySelectTransport(const PennyPeerInfo* a, const PennyPeerInfo* b,
                                 const PennyTransport** transport, int* index) {
    std::vector<PennyTransport*> transports = {&pennyP2pTransport, &pennyNetTransport};

    // For tests: PENNY_P2P_DISABLE=1 skips the P2P transport. Set it for all ranks.
    const char* p2pDisable = getenv("PENNY_P2P_DISABLE");
    bool skipP2p = p2pDisable != nullptr && strcmp(p2pDisable, "1") == 0;

    for (int tIndex = 0; tIndex < (int)transports.size(); ++tIndex) {
        const PennyTransport* t = transports[tIndex];
        if (skipP2p && t == &pennyP2pTransport) continue;
        if (t->canConnect(a, b)) {
            *transport = t;
            *index = tIndex;
            return pennySuccess;
        }
    }
    fprintf(stderr, "No transport can connect rank %d (node %d) and rank %d (node %d)\n",
            a->rank, a->node, b->rank, b->node);
    return pennyInvalidArgument;
}
