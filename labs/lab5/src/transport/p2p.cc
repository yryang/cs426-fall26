#include "p2p.h"
#include "pennyResult.h"
#include "clusterInfo.h"
#include "comm.h"
#include "conn.h"
#include "transport.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct P2pResources {
    PennyP2pBuff local;
    union {
        PennySendMem* sendMem;
        PennyRecvMem* recvMem;
    };
    void* remoteMapping;
};

static bool p2pCanConnect(const PennyPeerInfo* a, const PennyPeerInfo* b) {
    return a->node == b->node;
}

PennyResult pennyCallocP2pBuffLocal(PennyP2pBuff* b, size_t size) {
    PENNY_CUDA_CHECK(cudaMalloc(&(b->ptr), size));
    PENNY_CUDA_CHECK(cudaMemset(b->ptr, 0, size));
    // cudaMemset can return before the memory is set. A different process
    // reads this region, so make sure that the zeros are there first.
    PENNY_CUDA_CHECK(cudaDeviceSynchronize());
    PENNY_CUDA_CHECK(cudaIpcGetMemHandle(&(b->handle), b->ptr));
    b->size = size;
    return pennySuccess;
}

PennyResult pennyReleaseP2pBuffLocal(PennyP2pBuff* b) {
    PENNY_CUDA_CHECK(cudaFree(b->ptr));
    return pennySuccess;
}

PennyResult pennyImportP2pBuffRemote(void** ptr,
                                     cudaIpcMemHandle_t handle) {
    PENNY_CUDA_CHECK(
        cudaIpcOpenMemHandle(ptr, handle, cudaIpcMemLazyEnablePeerAccess));
    return pennySuccess;
}

PennyResult pennyCloseP2pBuffRemote(void* ptr) {
    PENNY_CUDA_CHECK(cudaIpcCloseMemHandle(ptr));
    return pennySuccess;
}

static PennyResult p2pSendSetup(PennyComm* comm, int channelId,
                                int peerRank, PennyConn* conn,
                                PennyConnectExchange* out) {
    P2pResources* res = new P2pResources();
    conn->transportResources = res;

    // Head lives on send side (flow of data for head is recv -> send)
    PENNY_CHECK(
        pennyCallocP2pBuffLocal(&res->local, sizeof(PennySendMem)));
    res->sendMem = (PennySendMem*)res->local.ptr;

    memcpy(out->data, &res->local.handle,
           sizeof(res->local.handle));  // ipc handle
    return pennySuccess;
}

static PennyResult p2pRecvSetup(PennyComm* comm, int channelId,
                                int peerRank, PennyConn* conn,
                                PennyConnectExchange* out) {
    P2pResources* res = new P2pResources();
    conn->transportResources = res;

    // Tail and slots live on recv
    size_t bytes =
        sizeof(PennyRecvMem) + (size_t)comm->nSlots * comm->slotBytes;
    PENNY_CHECK(pennyCallocP2pBuffLocal(&res->local, bytes));
    res->recvMem = (PennyRecvMem*)res->local.ptr;

    memcpy(out->data, &res->local.handle,
           sizeof(res->local.handle));  // ipc handle
    return pennySuccess;
}

static PennyResult p2pSendConnect(PennyComm* comm,
                                  const PennyConnectExchange* fromPeer,
                                  PennyConn* conn) {
    P2pResources* res = (P2pResources*)conn->transportResources;

    cudaIpcMemHandle_t handle;
    memcpy(&handle, fromPeer->data, sizeof(handle));
    PENNY_CHECK(pennyImportP2pBuffRemote(&res->remoteMapping, handle));

    PennyRecvMem* remote = (PennyRecvMem*)res->remoteMapping;
    conn->dev.head = &res->sendMem->head;
    conn->dev.tail = &remote->tail;
    conn->dev.slots = (char*)(remote + 1);
    conn->dev.sizes = nullptr;
    conn->dev.step = 0;
    return pennySuccess;
}

static PennyResult p2pRecvConnect(PennyComm* comm,
                                  const PennyConnectExchange* fromPeer,
                                  PennyConn* conn) {
    P2pResources* res = (P2pResources*)conn->transportResources;

    cudaIpcMemHandle_t handle;
    memcpy(&handle, fromPeer->data, sizeof(handle));
    PENNY_CHECK(pennyImportP2pBuffRemote(&res->remoteMapping, handle));

    PennySendMem* remote = (PennySendMem*)res->remoteMapping;
    conn->dev.head = &remote->head;
    conn->dev.tail = &res->recvMem->tail;
    conn->dev.slots = (char*)(res->recvMem + 1);
    conn->dev.sizes = nullptr;
    conn->dev.step = 0;
    return pennySuccess;
}

static PennyResult p2pClose(PennyConn* conn) {
    P2pResources* res = (P2pResources*)conn->transportResources;
    if (res == nullptr || res->remoteMapping == nullptr) return pennySuccess;
    PENNY_CHECK(pennyCloseP2pBuffRemote(res->remoteMapping));
    res->remoteMapping = nullptr;
    return pennySuccess;
}

static PennyResult p2pFree(PennyConn* conn) {
    P2pResources* res = (P2pResources*)conn->transportResources;
    if (res == nullptr) return pennySuccess;

    if (res->remoteMapping != nullptr) {
        PENNY_CHECK(pennyCloseP2pBuffRemote(res->remoteMapping));
        res->remoteMapping = nullptr;
    }
    if (res->local.ptr != nullptr) {
        PENNY_CHECK(pennyReleaseP2pBuffLocal(&res->local));
        res->local.ptr = nullptr;
    }
    delete res;
    conn->transportResources = nullptr;
    return pennySuccess;
}

PennyTransport pennyP2pTransport = {
    "p2p",
    p2pCanConnect,
    {p2pSendSetup, p2pSendConnect, p2pClose, p2pFree, nullptr},
    {p2pRecvSetup, p2pRecvConnect, p2pClose, p2pFree, nullptr},
};
