// common.cuh — shared helpers for the mastery-plan kernels.
// Include with:  #include "../common.cuh"
#pragma once
#include <cstdio>
#include <cstdlib>

// ---- Error checking: wrap EVERY cuda* runtime call ----
#define CUDA_CHECK(call)                                                        \
    do {                                                                       \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---- GPU timing with CUDA events (measures device time, not wall clock) ----
// Usage:
//   GpuTimer t; t.start();
//   myKernel<<<g,b>>>(...);
//   t.stop();
//   printf("%.3f ms\n", t.ms());
struct GpuTimer {
    cudaEvent_t a, b;
    GpuTimer()  { cudaEventCreate(&a); cudaEventCreate(&b); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { cudaEventRecord(a); }
    void stop()  { cudaEventRecord(b); cudaEventSynchronize(b); }
    float ms()   { float m = 0.f; cudaEventElapsedTime(&m, a, b); return m; }
};

// Effective memory bandwidth in GB/s, given bytes moved and time in ms.
static inline double gbps(size_t bytes, float ms) {
    return (double)bytes / (ms * 1.0e6);  // bytes / (ms * 1e6) = GB/s
}
