#include "penny.h"
#include "channel.h"
#include "clusterInfo.h"
#include "comm.h"
#include "device.h"
#include "pennyMem.h"
#include "pennyResult.h"
#include "proxy.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <vector>

static const int kSlots = 8;
static const int kSlotBytes = 512 * 1024;

PennyResult pennySelectDevice(MPI_Comm comm) {
    MPI_Comm nodeComm = MPI_COMM_NULL;
    PENNY_MPI_CHECK(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm));
    int localRank = 0;
    int localSize = 0;
    int rankErr = MPI_Comm_rank(nodeComm, &localRank);
    int sizeErr = MPI_Comm_size(nodeComm, &localSize);
    MPI_Comm_free(&nodeComm);
    PENNY_MPI_CHECK(rankErr);
    PENNY_MPI_CHECK(sizeErr);

    int deviceCount = 0;
    PENNY_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    int device = 0;
    if (deviceCount >= localSize) {
        device = localRank;
    } else if (deviceCount == 1) {
        device = 0;
    } else {
        fprintf(stderr, "PENNY: %d ranks on this node, but %d visible GPUs\n", localSize,
                deviceCount);
        return pennyInvalidArgument;
    }
    PENNY_CUDA_CHECK(cudaSetDevice(device));
    return pennySuccess;
}

static PennyResult setupDevComm(PennyComm* comm) {
    std::vector<PennyDevChannel> devChannels(comm->nChannels);
    for (int c = 0; c < comm->nChannels; ++c) {
        const PennyRing* ring = &comm->channels[c].ring;
        devChannels[c].peers = comm->channels[c].devPeers;
        devChannels[c].ring.prev = ring->prev->rank;
        devChannels[c].ring.next = ring->next->rank;
        devChannels[c].ring.index = ring->index;
    }
    PENNY_CHECK(pennyCudaCalloc<PennyDevChannel>(&comm->devChannels, comm->nChannels));
    PENNY_CHECK(pennyCudaMemcpy<PennyDevChannel>(comm->devChannels, devChannels.data(),
                                                 comm->nChannels));

    PennyDevComm devComm = {};
    devComm.rank = comm->cluster.self.identity.rank;
    devComm.nRanks = comm->cluster.rankCount;
    devComm.nSlots = comm->nSlots;
    devComm.slotBytes = comm->slotBytes;
    devComm.nChannels = comm->nChannels;
    devComm.channels = comm->devChannels;
    devComm.abortFlag = comm->abortFlag;
    PENNY_CHECK(pennyCudaCalloc<PennyDevComm>(&comm->devComm, 1));
    PENNY_CHECK(pennyCudaMemcpy<PennyDevComm>(comm->devComm, &devComm, 1));
    return pennySuccess;
}

// All steps that can fail. On a failure, the caller destroys the communicator.
static PennyResult commInit(PennyComm* comm, MPI_Comm userComm, int nChannels) {
    PENNY_MPI_CHECK(MPI_Comm_dup(userComm, &comm->setupComm));
    PENNY_MPI_CHECK(MPI_Comm_dup(userComm, &comm->dataComm));

    PENNY_CHECK(pennyGetClusterInfo(comm->setupComm, &comm->cluster));
    if (comm->cluster.rankCount < 2) {
        fprintf(stderr, "PENNY: a communicator needs a minimum of 2 ranks\n");
        return pennyInvalidArgument;
    }

    comm->nSlots = kSlots;
    comm->slotBytes = kSlotBytes;

    // The kernel and the host read the abort flag at the same address.
    uint32_t* abortFlag = nullptr;
    PENNY_CHECK(pennyCudaHostCalloc<uint32_t>(&abortFlag, 1));
    comm->abortFlag = abortFlag;

    PENNY_CUDA_CHECK(cudaStreamCreateWithFlags(&comm->kernelStream, cudaStreamNonBlocking));
    PENNY_CUDA_CHECK(cudaEventCreateWithFlags(&comm->callerEvent, cudaEventDisableTiming));

    PENNY_CHECK(pennyCalloc<PennyChannel>(&comm->channels, nChannels));
    comm->nChannels = nChannels;
    for (int c = 0; c < nChannels; ++c) {
        PENNY_CHECK(pennyChannelInit(comm, c));
        PENNY_CHECK(pennyChannelConnect(comm, c));
    }

    // With net connections, the proxy thread and the main thread call MPI
    // at the same time. With P2P only, the proxy makes no MPI call.
    if (!comm->proxyConns.empty()) {
        int threadLevel = 0;
        PENNY_MPI_CHECK(MPI_Query_thread(&threadLevel));
        if (threadLevel < MPI_THREAD_MULTIPLE) {
            fprintf(stderr, "PENNY: connections between nodes need MPI_Init_thread with "
                            "MPI_THREAD_MULTIPLE\n");
            return pennyInvalidArgument;
        }
    }

    PENNY_CHECK(setupDevComm(comm));
    PENNY_CHECK(pennyProxyStart(comm));
    comm->ready = true;
    return pennySuccess;
}

PennyResult pennyCommCreate(MPI_Comm userComm, int nChannels, PennyComm** comm) {
    if (comm == nullptr || nChannels < 1) {
        return pennyInvalidArgument;
    }
    *comm = nullptr;

    PennyComm* newComm = new PennyComm();
    newComm->setupComm = MPI_COMM_NULL;
    newComm->dataComm = MPI_COMM_NULL;

    PennyResult result = commInit(newComm, userComm, nChannels);
    if (result != pennySuccess) {
        pennyCommDestroy(newComm);
        return result;
    }
    *comm = newComm;
    return pennySuccess;
}

// Keeps the first error, so that destroy can continue after a failure
static void keepFirst(PennyResult* first, PennyResult result) {
    if (*first == pennySuccess) *first = result;
}

PennyResult pennyCommDestroy(PennyComm* comm) {
    if (comm == nullptr) {
        return pennySuccess;
    }
    PennyResult first = pennySuccess;

    // The proxy uses the connections, so stop it before they are freed
    keepFirst(&first, pennyProxyStop(comm));
    comm->proxyConns.clear();

    // A rank must not release a region while a peer still has it open
    // So: all ranks close, then all ranks free
    if (comm->channels != nullptr) {
        for (int c = 0; c < comm->nChannels; ++c) {
            keepFirst(&first, pennyChannelClose(comm, c));
        }
    }
    // No barrier after a create that failed: the other ranks are possibly
    // not in destroy, and the barrier would wait for them
    if (comm->ready && MPI_Barrier(comm->setupComm) != MPI_SUCCESS) {
        keepFirst(&first, pennyMpiError);
    }
    if (comm->channels != nullptr) {
        for (int c = 0; c < comm->nChannels; ++c) {
            keepFirst(&first, pennyChannelFree(comm, c));
        }
        keepFirst(&first, pennyFree(comm->channels));
    }
    if (comm->devChannels != nullptr) {
        keepFirst(&first, pennyCudaFree(comm->devChannels));
    }
    if (comm->devComm != nullptr) {
        keepFirst(&first, pennyCudaFree(comm->devComm));
    }
    if (comm->abortFlag != nullptr) {
        keepFirst(&first, pennyCudaHostFree(const_cast<uint32_t*>(comm->abortFlag)));
    }
    if (comm->callerEvent != nullptr && cudaEventDestroy(comm->callerEvent) != cudaSuccess) {
        keepFirst(&first, pennyCudaError);
    }
    if (comm->kernelStream != nullptr && cudaStreamDestroy(comm->kernelStream) != cudaSuccess) {
        keepFirst(&first, pennyCudaError);
    }

    if (comm->dataComm != MPI_COMM_NULL && MPI_Comm_free(&comm->dataComm) != MPI_SUCCESS) {
        keepFirst(&first, pennyMpiError);
    }
    if (comm->setupComm != MPI_COMM_NULL && MPI_Comm_free(&comm->setupComm) != MPI_SUCCESS) {
        keepFirst(&first, pennyMpiError);
    }

    delete comm;
    return first;
}

PennyResult pennyCommCreateWorld(int nChannels, PennyComm** comm) {
    return pennyCommCreate(MPI_COMM_WORLD, nChannels, comm);
}

PennyResult pennyCommRank(const PennyComm* comm, int* rank) {
    if (comm == nullptr || rank == nullptr) return pennyInvalidArgument;
    *rank = comm->cluster.self.identity.rank;
    return pennySuccess;
}

PennyResult pennyCommSize(const PennyComm* comm, int* size) {
    if (comm == nullptr || size == nullptr) return pennyInvalidArgument;
    *size = comm->cluster.rankCount;
    return pennySuccess;
}

static bool startedMpi = false;

PennyResult pennyInit(void) {
    int started = 0;
    PENNY_MPI_CHECK(MPI_Initialized(&started));
    if (started) return pennySuccess;

    int threadLevel = 0;
    PENNY_MPI_CHECK(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &threadLevel));
    startedMpi = true;
    return pennySuccess;
}

PennyResult pennyFinalize(void) {
    if (!startedMpi) return pennySuccess;
    startedMpi = false;
    PENNY_MPI_CHECK(MPI_Finalize());
    return pennySuccess;
}

const char* pennyResultString(PennyResult result) {
    switch (result) {
        case pennySuccess: return "success";
        case pennyCudaError: return "CUDA error";
        case pennyMpiError: return "MPI error";
        case pennyInvalidArgument: return "invalid argument";
        case pennyInternalError: return "internal error";
    }
    return "unknown result";
}
