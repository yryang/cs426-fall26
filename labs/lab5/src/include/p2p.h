#pragma once

#include "pennyResult.h"
#include <cuda_runtime.h>

// P2p Buff Notes
// The shared memory exists on one of the two devices
//      We denote this end local and the other remote
// We locate the shared memory on the reader side because the reader polls
// Operates between devices within a node, not between nodes
// (i.e. NVLink or PCIe, not InfiniBand or RoCE)

struct PennyP2pBuff {
    void* ptr;                  // ptr within owner process
    size_t size;                // bytes
    cudaIpcMemHandle_t handle;  // plain bytes, can go through MPI
    // Legacy CUDA IPC, not cuMem because its handle can go through MPI
};

// Create reader end of a P2p buff
PennyResult pennyCallocP2pBuffLocal(PennyP2pBuff* b, size_t size);

// Free the reader end of a P2p buff
PennyResult pennyReleaseP2pBuffLocal(PennyP2pBuff* b);

// Create writer end of a P2p buff
PennyResult pennyImportP2pBuffRemote(void** ptr, cudaIpcMemHandle_t handle);

// Close (and free) writer end of P2p buff
PennyResult pennyCloseP2pBuffRemote(void* ptr);
