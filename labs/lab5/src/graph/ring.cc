#include "ring.h"

#include <algorithm>

PennyResult pennyRingOrder(const std::vector<PennyPeerInfo>& peers, int channelId,
                           std::vector<int>* order) {
    if (order == nullptr || channelId < 0 || peers.empty()) return pennyInvalidArgument;

    // Your code here (1D). This version gives all channels the ring in rank order.
    order->clear();
    for (const PennyPeerInfo& peer : peers) order->push_back(peer.rank);
    std::sort(order->begin(), order->end());
    return pennySuccess;
}
