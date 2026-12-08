#pragma once

#include "device.h"
#include "pennyResult.h"
#include <cuda_runtime.h>

// Starts the kernel on the stream with one block per channel
PennyResult pennyKernelLaunch(PennyDevComm* devComm, int nChannels, const PennyDevWork* work,
                              PennyDataType dataType, cudaStream_t stream);
