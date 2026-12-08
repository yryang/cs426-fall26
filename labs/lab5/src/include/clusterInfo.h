#pragma once
#include "pennyResult.h"
#include <mpi.h>
#include <vector>

struct PennyPeerInfo {
    int rank;  // world rank
    int node;  // node index
};

struct PennySelfInfo {
    PennyPeerInfo identity;  // rank and node
    int localRank;  // rank within node
    int localSize;  // number of ranks within node
    int device;     // device id
    // Debug info
    char host[MPI_MAX_PROCESSOR_NAME];  // hostname
    char busId[16];                     // PCI bus ID
};

struct PennyClusterInfo {
    PennySelfInfo self;                // self info
    std::vector<PennyPeerInfo> peers;  // peer info
    int rankCount;                     // number of ranks in the cluster
    int nodeCount;                     // number of nodes in the cluster
};

PennyResult pennyGetClusterInfo(MPI_Comm clusterComm, PennyClusterInfo* info);
