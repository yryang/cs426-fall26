#pragma once

#include <cuda_runtime.h>
#include <cstdio>

static int testFailures = 0;

// On a failure, prints the location and continues.
#define EXPECT(cond)                                                          \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            ++testFailures;                                                   \
        }                                                                     \
    } while (0)

// The dev container has no GPU, so tests that need one must skip there.
inline bool testHasGpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// The first words of the last line that a test prints. run_tests.sh reads them.
#define TEST_PASS_TEXT "TEST PASS"
#define TEST_FAIL_TEXT "TEST FAIL"
#define TEST_SKIP_TEXT "TEST SKIP"
