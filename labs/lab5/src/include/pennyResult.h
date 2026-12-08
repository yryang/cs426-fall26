#pragma once

#include <cuda_runtime.h>
#include <cstdio>

enum PennyResult {
    pennySuccess = 0,
    pennyCudaError,
    pennyMpiError,
    pennyInvalidArgument,
    pennyInternalError,
};

// A CUDA call failed: print the CUDA text, return the Penny code.
#define PENNY_CUDA_CHECK(call) \
    do { \
        cudaError_t pennyErr_ = (call); \
        if (pennyErr_ != cudaSuccess) { \
            fprintf(stderr, "CUDA error in %s (%s:%d): %s\n", #call, __FILE__, __LINE__, \
                    cudaGetErrorString(pennyErr_)); \
            return pennyCudaError; \
        } \
    } while (0)

// An MPI call failed.
#define PENNY_MPI_CHECK(call) \
    do { \
        int pennyErr_ = (call); \
        if (pennyErr_ != MPI_SUCCESS) { \
            fprintf(stderr, "MPI error %d in %s (%s:%d)\n", pennyErr_, #call, __FILE__, __LINE__); \
            return pennyMpiError; \
        } \
    } while (0)

// A Penny function failed: add one line to the trace and pass the code up.
#define PENNY_CHECK(call) \
    do { \
        PennyResult pennyErr_ = (call); \
        if (pennyErr_ != pennySuccess) { \
            fprintf(stderr, "  from %s (%s:%d)\n", #call, __FILE__, __LINE__); \
            return pennyErr_; \
        } \
    } while (0)
