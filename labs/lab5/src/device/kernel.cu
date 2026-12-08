#include "kernel.h"
#include "schedules.h"
#include "device.h"
#include "pennyResult.h"

#include <cuda_runtime.h>

#define PENNY_KERNEL_THREADS 512

template <typename T>
__global__ void pennyKernel(PennyDevComm* comm, PennyDevWork work) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    pennyRunAllReduce<T>(comm, &work, (int)blockIdx.x, (int)threadIdx.x, (int)blockDim.x,
                          &aborted);
}

PennyResult pennyKernelLaunch(PennyDevComm* devComm, int nChannels, const PennyDevWork* work,
                              PennyDataType dataType, cudaStream_t stream) {
    switch (dataType) {
        case pennyFloat32:
            pennyKernel<float><<<nChannels, PENNY_KERNEL_THREADS, 0, stream>>>(devComm, *work);
            break;
        case pennyFloat64:
            pennyKernel<double><<<nChannels, PENNY_KERNEL_THREADS, 0, stream>>>(devComm, *work);
            break;
        case pennyInt32:
            pennyKernel<int32_t><<<nChannels, PENNY_KERNEL_THREADS, 0, stream>>>(devComm, *work);
            break;
        case pennyInt64:
            pennyKernel<int64_t><<<nChannels, PENNY_KERNEL_THREADS, 0, stream>>>(devComm, *work);
            break;
        default:
            return pennyInvalidArgument;
    }
    PENNY_CUDA_CHECK(cudaGetLastError());
    return pennySuccess;
}
