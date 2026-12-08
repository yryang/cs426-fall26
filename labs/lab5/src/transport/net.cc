#include "net.h"
#include "pennyResult.h"
#include "clusterInfo.h"
#include "comm.h"
#include "conn.h"
#include "transport.h"
#include "pennyMem.h"
#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>  // MPIX_Query_cuda_support
#endif

struct NetResources {
    PennyNetBuff local;
    // The names sendMem and recvMem don't make much sense for net, but this is how nccl uses
    // them
    PennySendMem* sendMem;  // Head
    PennyRecvMem* recvMem;  // Tail
    volatile uint32_t* sizes;  // Bytes of data in each slot, written by the kernel
    char* slots;
    char* gpuSlots;  // GPU allocation for the slots. Null: the slots are in `local`

    // Persist peer info for MPI to use sending in the proxy
    int peerRank;
    int channelId;  // Using channel id as MPI tag (no connectTag generation), because transfer
                    // is one way

    MPI_Request request;  // Handle for async MPI send/recv in the proxy
};

bool pennyNetGpuSlots() {
    static int mode = -1;  // -1: not decided yet
    if (mode < 0) {
        const char* env = getenv("PENNY_NET_GPU_SLOTS");
        if (env != nullptr && (env[0] == '0' || env[0] == '1')) {
            mode = env[0] - '0';
        } else {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
            mode = MPIX_Query_cuda_support() ? 1 : 0;
#else
            mode = 0;
#endif
        }
    }
    return mode == 1;
}

static bool netCanConnect(const PennyPeerInfo*, const PennyPeerInfo*) {
    return true;
}

PennyResult pennyCallocNetBuff(PennyNetBuff* b, size_t size) {
    char* bytes = nullptr;
    PENNY_CHECK(pennyCudaHostCalloc(&bytes, size));
    b->ptr = bytes;
    b->size = size;
    return pennySuccess;
}

PennyResult pennyReleaseNetBuff(PennyNetBuff* b) {
    PENNY_CHECK(pennyCudaHostFree(b->ptr));
    b->ptr = nullptr;
    return pennySuccess;
}

static PennyResult netSetup(PennyComm* comm, int channelId, int peerRank, PennyConn* conn,
                            PennyConnectExchange* out) {
    NetResources* res = new NetResources();
    res->request = MPI_REQUEST_NULL;
    conn->transportResources = res;

    // Send and recv sides have head, tail, and slots (tail advanced by kernel, head advanced
    // by proxy)
    // The counters mapped in host memory
    // Slots in GPU mem if MPI allows
    bool gpuSlots = pennyNetGpuSlots();
    if (!gpuSlots && getenv("PENNY_NET_GPU_SLOTS") == nullptr &&
        comm->cluster.self.identity.rank == 0) {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr,
                    "PENNY: warning: this MPI library does not report support for GPU memory (contact teaching staff if you cannot resolve). "
                    "The net transport moves each slot through host memory. "
                    "Set PENNY_NET_GPU_SLOTS=1 to give MPI GPU addresses anyway.\n");
            warned = true;
        }
    }
    size_t slotsBytes = (size_t)comm->nSlots * comm->slotBytes;
    size_t sizesBytes = (size_t)comm->nSlots * sizeof(uint32_t);
    size_t hostBytes = sizeof(PennySendMem) + sizeof(PennyRecvMem) + sizesBytes +
                       (gpuSlots ? 0 : slotsBytes);
    PENNY_CHECK(pennyCallocNetBuff(&res->local, hostBytes));
    res->sendMem = (PennySendMem*)res->local.ptr;
    res->recvMem = (PennyRecvMem*)(res->sendMem + 1);
    res->sizes = (volatile uint32_t*)(res->recvMem + 1);
    if (gpuSlots) {
        PENNY_CHECK(pennyCudaCalloc<char>(&res->gpuSlots, slotsBytes));
        res->slots = res->gpuSlots;
    } else {
        res->slots = (char*)res->sizes + sizesBytes;
    }
    res->peerRank = peerRank;
    res->channelId = channelId;
    // No net specific info to exchange

    return pennySuccess;
}

static PennyResult netConnect(PennyComm* comm, const PennyConnectExchange* fromPeer,
                              PennyConn* conn) {
    NetResources* res = (NetResources*)conn->transportResources;

    conn->dev.head = &res->sendMem->head;
    conn->dev.tail = &res->recvMem->tail;
    conn->dev.slots = res->slots;
    conn->dev.sizes = res->sizes;
    conn->dev.step = 0;
    return pennySuccess;
}

static PennyResult netSendProgress(PennyComm* comm, PennyConn* conn) {
    NetResources* res = (NetResources*)conn->transportResources;
    uint64_t head = res->sendMem->head;

    if (res->request != MPI_REQUEST_NULL) {
        // Send must finish before slot is free
        int done = 0;
        PENNY_MPI_CHECK(MPI_Test(&res->request, &done, MPI_STATUS_IGNORE));
        if (done) {
            res->sendMem->head = head + 1;
        }
    } else if (res->recvMem->tail > head) {
        uint64_t index = head % comm->nSlots;
        char* slot = res->slots + index * comm->slotBytes;
        PENNY_MPI_CHECK(MPI_Issend(slot, (int)res->sizes[index], MPI_BYTE, res->peerRank,
                                   res->channelId, comm->dataComm, &res->request));
    }
    return pennySuccess;
}

static PennyResult netRecvProgress(PennyComm* comm, PennyConn* conn) {
    NetResources* res = (NetResources*)conn->transportResources;
    uint64_t tail = res->recvMem->tail;

    if (res->request != MPI_REQUEST_NULL) {
        // Receive must finish before slot has data
        int done = 0;
        PENNY_MPI_CHECK(MPI_Test(&res->request, &done, MPI_STATUS_IGNORE));
        if (done) {
            res->recvMem->tail = tail + 1;
        }
    } else if (res->sendMem->head + comm->nSlots > tail) {
        char* slot = res->slots + (tail % comm->nSlots) * comm->slotBytes;
        PENNY_MPI_CHECK(MPI_Irecv(slot, comm->slotBytes, MPI_BYTE, res->peerRank,
                                  res->channelId, comm->dataComm, &res->request));
    }
    return pennySuccess;
}

static PennyResult netFree(PennyConn* conn) {
    NetResources* res = (NetResources*)conn->transportResources;
    if (res == nullptr) {
        return pennySuccess;
    }

    // Stop an actively running transfer that is using slots
    if (res->request != MPI_REQUEST_NULL) {
        MPI_Cancel(&res->request);
        MPI_Request_free(&res->request);
    }

    if (res->gpuSlots != nullptr) {
        PENNY_CHECK(pennyCudaFree(res->gpuSlots));
        res->gpuSlots = nullptr;
    }
    if (res->local.ptr != nullptr) {
        PENNY_CHECK(pennyReleaseNetBuff(&res->local));
    }
    delete res;
    conn->transportResources = nullptr;

    return pennySuccess;
}

PennyTransport pennyNetTransport = {
    "net",
    netCanConnect,
    {netSetup, netConnect, nullptr, netFree, netSendProgress},
    {netSetup, netConnect, nullptr, netFree, netRecvProgress},
};
