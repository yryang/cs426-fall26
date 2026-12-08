#pragma once

#include "pennyResult.h"
#include <cuda_runtime.h>

// Net Buff Notes
// The counters exist in cuda mapped host memory (the proxy thread reads and writes them)
// The slots exist in GPU memory if the MPI library is GPU-aware, else in the same host memory
// Net transfers are handled manually by the proxy so we don't need IPC handle logic
// This means we can use the same alloc and release logic on both ends
// Generally operates between devices across nodes
// (i.e. InfiniBand or RoCE, generally not NVLink or PCIe)

struct PennyNetBuff {
    void* ptr;                  // ptr within owner process
    size_t size;                // bytes
};

// Create a Net buff
PennyResult pennyCallocNetBuff(PennyNetBuff* b, size_t size);

// Free a Net buff
PennyResult pennyReleaseNetBuff(PennyNetBuff* b);

// True if the slots are in GPU memory. PENNY_NET_GPU_SLOTS=1 or 0 overrides the MPI default.
bool pennyNetGpuSlots();
