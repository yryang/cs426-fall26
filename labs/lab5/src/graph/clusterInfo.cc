#include "clusterInfo.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <vector>
#include <algorithm>

// Frees an MPI communicator at the end of the scope.
struct PennyCommGuard {
    MPI_Comm comm = MPI_COMM_NULL;
    ~PennyCommGuard() {
        if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
    }
};

PennyResult pennyGetClusterInfo(MPI_Comm clusterComm,
                                PennyClusterInfo* info) {
    PENNY_MPI_CHECK(MPI_Comm_rank(clusterComm, &info->self.identity.rank));
    PENNY_MPI_CHECK(MPI_Comm_size(clusterComm, &info->rankCount));

    // Node info
    PennyCommGuard nodeComm;
    PENNY_MPI_CHECK(
        MPI_Comm_split_type(clusterComm, MPI_COMM_TYPE_SHARED,
                            info->self.identity.rank, MPI_INFO_NULL, &nodeComm.comm));
    PENNY_MPI_CHECK(MPI_Comm_rank(nodeComm.comm, &info->self.localRank));
    PENNY_MPI_CHECK(MPI_Comm_size(nodeComm.comm, &info->self.localSize));

    // Node leader
    int nodeLeaderRank;
    PENNY_MPI_CHECK(MPI_Allreduce(&info->self.identity.rank, &nodeLeaderRank, 1,
                                  MPI_INT, MPI_MIN, nodeComm.comm));

    // Align device with local rank
    PENNY_CUDA_CHECK(cudaGetDevice(&info->self.device));

    // Debug info
    PENNY_CUDA_CHECK(cudaDeviceGetPCIBusId(
        info->self.busId, sizeof(info->self.busId), info->self.device));
    int len;
    PENNY_MPI_CHECK(MPI_Get_processor_name(info->self.host, &len));

    // Derive dense node ids and node count
    std::vector<int> nodeLeaderRanks(info->rankCount);
    PENNY_MPI_CHECK(MPI_Allgather(&nodeLeaderRank, 1, MPI_INT,
                                  nodeLeaderRanks.data(), 1, MPI_INT,
                                  clusterComm));
    std::sort(nodeLeaderRanks.begin(), nodeLeaderRanks.end());
    nodeLeaderRanks.erase(
        std::unique(nodeLeaderRanks.begin(), nodeLeaderRanks.end()),
        nodeLeaderRanks.end());
    auto nodeIdIt = std::find(nodeLeaderRanks.begin(),
                              nodeLeaderRanks.end(), nodeLeaderRank);
    info->self.identity.node =
        (int)std::distance(nodeLeaderRanks.begin(), nodeIdIt);
    info->nodeCount = (int)nodeLeaderRanks.size();

    // Gather peer info
    info->peers.resize(info->rankCount);
    PennyPeerInfo peerInfo = {info->self.identity.rank, info->self.identity.node};
    PENNY_MPI_CHECK(MPI_Allgather(
        &peerInfo, sizeof(PennyPeerInfo), MPI_BYTE, info->peers.data(),
        sizeof(PennyPeerInfo), MPI_BYTE, clusterComm));

    return pennySuccess;
}
