// Checks of the ring calculation. The test needs no GPU and no MPI launch.

#include "ring.h"
#include "testUtil.h"

#include <cstdio>
#include <vector>

// With `interleave`, the ranks go to the nodes in turn.
static std::vector<PennyPeerInfo> makePeers(const std::vector<int>& nodeSizes, bool interleave) {
    std::vector<PennyPeerInfo> peers;
    std::vector<int> left = nodeSizes;
    int total = 0;
    for (int size : nodeSizes) total += size;
    int node = 0;
    for (int rank = 0; rank < total; ++rank) {
        while (left[node] == 0) node = (node + 1) % (int)left.size();
        peers.push_back({rank, node});
        left[node] -= 1;
        if (interleave) node = (node + 1) % (int)left.size();
    }
    return peers;
}

static void checkRing(const std::vector<int>& nodeSizes, bool interleave, int channelId) {
    std::vector<PennyPeerInfo> peers = makePeers(nodeSizes, interleave);
    int nRanks = (int)peers.size();
    int nodeCount = (int)nodeSizes.size();

    std::vector<int> order;
    EXPECT(pennyRingOrder(peers, channelId, &order) == pennySuccess);
    EXPECT((int)order.size() == nRanks);
    if ((int)order.size() != nRanks) return;

    std::vector<int> seen(nRanks, 0);
    for (int rank : order) {
        EXPECT(rank >= 0 && rank < nRanks);
        if (rank >= 0 && rank < nRanks) seen[rank] += 1;
    }
    for (int count : seen) EXPECT(count == 1);

    // The local rank of each rank: its position among the ranks of its node.
    std::vector<int> localRank(nRanks, 0);
    std::vector<int> nextLocal(nodeCount, 0);
    for (int rank = 0; rank < nRanks; ++rank) localRank[rank] = nextLocal[peers[rank].node]++;

    // The ring crosses between nodes one time for each node (no time with one node).
    // It enters a node at local rank c and leaves it at local rank c - 1.
    int crossings = 0;
    for (int i = 0; i < nRanks; ++i) {
        int from = order[i];
        int to = order[(i + 1) % nRanks];
        if (peers[from].node == peers[to].node) continue;
        crossings += 1;
        int fromSize = nodeSizes[peers[from].node];
        int toSize = nodeSizes[peers[to].node];
        EXPECT(localRank[to] == channelId % toSize);
        EXPECT(localRank[from] == (channelId + fromSize - 1) % fromSize);
    }
    EXPECT(crossings == (nodeCount > 1 ? nodeCount : 0));
}

int main() {
    const std::vector<std::vector<int>> shapes = {
        {2}, {8}, {1, 1}, {2, 2}, {4, 4}, {8, 8}, {4, 4, 4}, {4, 2, 3}, {1, 8}, {8, 8, 8, 8}};
    for (const std::vector<int>& shape : shapes) {
        for (int channel = 0; channel < 9; ++channel) {
            checkRing(shape, false, channel);
            checkRing(shape, true, channel);
        }
    }

    std::vector<PennyPeerInfo> peers = makePeers({4, 4}, false);
    std::vector<int> a, b;
    EXPECT(pennyRingOrder(peers, 1, &a) == pennySuccess);
    EXPECT(pennyRingOrder(peers, 1, &b) == pennySuccess);
    EXPECT(a == b);
    const std::vector<int> want = {1, 2, 3, 0, 5, 6, 7, 4};
    EXPECT(a == want);

    EXPECT(pennyRingOrder(peers, 0, nullptr) == pennyInvalidArgument);
    EXPECT(pennyRingOrder(peers, -1, &a) == pennyInvalidArgument);
    EXPECT(pennyRingOrder({}, 0, &a) == pennyInvalidArgument);

    if (testFailures == 0) {
        printf(TEST_PASS_TEXT " test_ring\n");
        return 0;
    }
    printf(TEST_FAIL_TEXT " test_ring: %d failed checks\n", testFailures);
    return 1;
}
