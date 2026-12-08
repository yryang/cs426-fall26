#pragma once

#include "clusterInfo.h"
#include "pennyResult.h"
#include <vector>

// The ring of one channel: `order` gets the rank at each position.
// The ranks of a node stay together. Channel c enters each node at local rank c, so each
// channel crosses between nodes at a different GPU.
PennyResult pennyRingOrder(const std::vector<PennyPeerInfo>& peers, int channelId,
                           std::vector<int>* order);
