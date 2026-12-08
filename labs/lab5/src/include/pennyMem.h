#pragma once

#include "pennyResult.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Standard calloc in host mem
template <typename T>
PennyResult pennyCalloc(T** ptr, size_t count) {
    *ptr = (T*)calloc(count, sizeof(T));
    return *ptr ? pennySuccess : pennyInternalError;
}

// Calloc on host accessible to device
template <typename T>
PennyResult pennyCudaHostCalloc(T** ptr, size_t count) {
    PENNY_CUDA_CHECK(cudaHostAlloc((void**)ptr, count * sizeof(T), cudaHostAllocMapped));
    memset(*ptr, 0, count * sizeof(T));
    return pennySuccess;
}

// Calloc on device
template <typename T>
PennyResult pennyCudaCalloc(T** ptr, size_t count) {
    PENNY_CUDA_CHECK(cudaMalloc((void**)ptr, count * sizeof(T)));
    PENNY_CUDA_CHECK(cudaMemset(*ptr, 0, count * sizeof(T)));
    return pennySuccess;
}

// Free from pennyCalloc
template <typename T>
PennyResult pennyFree(T* ptr) {
    free(ptr);
    return pennySuccess;
}

// Free from pennyCudaHostCalloc
template <typename T>
PennyResult pennyCudaHostFree(T* ptr) {
    PENNY_CUDA_CHECK(cudaFreeHost(ptr));
    return pennySuccess;
}

// Free from pennyCudaCalloc
template <typename T>
PennyResult pennyCudaFree(T* ptr) {
    PENNY_CUDA_CHECK(cudaFree(ptr));
    return pennySuccess;
}

// Memcpy within owner process
// Can be internal to or between host and device
template <typename T>
PennyResult pennyCudaMemcpy(T* dst, const T* src, size_t count) {
    PENNY_CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDefault));
    return pennySuccess;
}
