// Environment check. It uses only the given code, so it must pass before you write any
// code of your own. If it fails, the problem is in the machine or in the launch.
//
//   mpirun -np 2 ./scripts/penny_run.sh ./build/penny_check

#include "channel.h"
#include "clusterInfo.h"
#include "comm.h"
#include "net.h"
#include "p2p.h"
#include "penny.h"
#include "transport.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int rank = 0;
static int size = 0;
static int failures = 0;

// One result for all ranks, so that they stay in step after a failure on one of them.
static bool allRanksOk(bool ok, const char* what) {
    int mine = ok ? 1 : 0;
    int all = 0;
    MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok) fprintf(stderr, "[rank %d] FAIL: %s\n", rank, what);
    if (rank == 0) printf("  %-44s %s\n", what, all ? "ok" : "FAIL");
    if (!all) failures += 1;
    return all == 1;
}

// CUDA IPC between the ranks of one node: each rank shares a region with the next one.
static bool checkIpc(const PennyClusterInfo& info) {
    MPI_Comm node;
    MPI_Comm_split(MPI_COMM_WORLD, info.self.identity.node, rank, &node);
    int local = info.self.localRank;
    int count = info.self.localSize;
    if (count < 2) {
        MPI_Comm_free(&node);
        return true;
    }
    int next = (local + 1) % count;
    int prev = (local + count - 1) % count;
    const size_t words = 1024;

    PennyP2pBuff mine = {};
    bool ok = pennyCallocP2pBuffLocal(&mine, words * sizeof(int)) == pennySuccess;
    cudaIpcMemHandle_t handle = {};
    cudaIpcMemHandle_t nextHandle = {};
    if (ok) handle = mine.handle;
    MPI_Sendrecv(&handle, (int)sizeof(handle), MPI_BYTE, prev, 0, &nextHandle,
                 (int)sizeof(nextHandle), MPI_BYTE, next, 0, node, MPI_STATUS_IGNORE);

    void* remote = nullptr;
    ok = ok && pennyImportP2pBuffRemote(&remote, nextHandle) == pennySuccess;

    // This rank writes into the region of the next rank. The owner then reads it.
    std::vector<int> data(words, 1000 + info.self.identity.rank);
    if (ok) {
        ok = cudaMemcpy(remote, data.data(), words * sizeof(int), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
    }
    int writer = info.self.identity.rank;
    int prevWriter = -1;
    MPI_Sendrecv(&writer, 1, MPI_INT, next, 1, &prevWriter, 1, MPI_INT, prev, 1, node,
                 MPI_STATUS_IGNORE);
    if (ok) {
        std::vector<int> back(words, 0);
        ok = cudaMemcpy(back.data(), mine.ptr, words * sizeof(int), cudaMemcpyDeviceToHost) ==
             cudaSuccess;
        for (size_t i = 0; ok && i < words; ++i) ok = back[i] == 1000 + prevWriter;
    }

    if (remote != nullptr) pennyCloseP2pBuffRemote(remote);
    MPI_Barrier(node);
    if (mine.ptr != nullptr) pennyReleaseP2pBuffLocal(&mine);
    MPI_Comm_free(&node);
    return ok;
}

static const char* transportName(const PennyComm* comm) {
    const PennyChannel* channel = &comm->channels[0];
    const PennyConn* send = &channel->peers[channel->ring.next->rank]->send;
    if (send->transportComm == &pennyP2pTransport.send) return "p2p";
    if (send->transportComm == &pennyNetTransport.send) {
        return pennyNetGpuSlots() ? "net (slots in GPU memory)" : "net (slots in host memory)";
    }
    return "unknown";
}

// Makes and destroys a communicator two times. The second time finds resources that the
// first destroy did not release.
static bool checkComm(const char* label) {
    for (int round = 0; round < 2; ++round) {
        PennyComm* comm = nullptr;
        if (pennyCommCreateWorld(2, &comm) != pennySuccess) {
            fprintf(stderr, "[rank %d] FAIL: %s: create\n", rank, label);
            MPI_Abort(MPI_COMM_WORLD, 1);  // the other ranks wait in the setup
        }
        if (round == 0) {
            printf("[rank %d] %s: channel 0 sends to rank %d through %s, %zu proxy connections\n",
                   rank, label, comm->channels[0].ring.next->rank, transportName(comm),
                   comm->proxyConns.size());
        }
        if (pennyCommDestroy(comm) != pennySuccess) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    int threadLevel = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &threadLevel);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 1) {
        if (rank == 0) printf("CHECK SKIP: no GPU is visible\n");
        MPI_Finalize();
        return 0;
    }
    if (size < 2) {
        printf("CHECK SKIP: start a minimum of 2 ranks\n");
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) printf("PENNY environment check, %d ranks\n", size);
    allRanksOk(threadLevel >= MPI_THREAD_MULTIPLE, "MPI thread level is MPI_THREAD_MULTIPLE");
    if (rank == 0) {
        printf("  %-44s %s\n", "MPI takes GPU addresses",
               pennyNetGpuSlots() ? "yes" : "no (slots in host memory)");
    }

    bool ok = allRanksOk(pennySelectDevice(MPI_COMM_WORLD) == pennySuccess, "one GPU for each rank");

    PennyClusterInfo info;
    ok = ok && allRanksOk(pennyGetClusterInfo(MPI_COMM_WORLD, &info) == pennySuccess,
                          "rank and node table");
    if (ok) {
        printf("[rank %d] host %s, node %d, local rank %d of %d, device %d, bus %s\n", rank,
               info.self.host, info.self.identity.node, info.self.localRank, info.self.localSize,
               info.self.device, info.self.busId);

        // Two ranks of one node with the same bus ID share a GPU. This works, but all
        // measurements are then wrong.
        std::vector<char> ids((size_t)size * sizeof(info.self.busId));
        MPI_Allgather(info.self.busId, (int)sizeof(info.self.busId), MPI_CHAR, ids.data(),
                      (int)sizeof(info.self.busId), MPI_CHAR, MPI_COMM_WORLD);
        if (rank == 0) {
            for (int a = 0; a < size; ++a) {
                for (int b = a + 1; b < size; ++b) {
                    if (info.peers[a].node != info.peers[b].node) continue;
                    if (strncmp(&ids[a * sizeof(info.self.busId)], &ids[b * sizeof(info.self.busId)],
                                sizeof(info.self.busId)) == 0) {
                        printf("  WARNING: ranks %d and %d share one GPU\n", a, b);
                    }
                }
            }
        }

        allRanksOk(checkIpc(info), "CUDA IPC between the ranks of a node");
        allRanksOk(checkComm("default"), "communicator: create and destroy");

        setenv("PENNY_P2P_DISABLE", "1", 1);
        allRanksOk(checkComm("net only"), "communicator with net connections only");
    }

    if (rank == 0) printf(failures == 0 ? "CHECK PASS\n" : "CHECK FAIL\n");
    MPI_Finalize();
    return failures == 0 ? 0 : 1;
}
