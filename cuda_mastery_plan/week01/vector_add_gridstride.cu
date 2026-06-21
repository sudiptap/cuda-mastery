// vector_add_gridstride.cu — vector add using a GRID-STRIDE LOOP.
//
// In 01_vector_add.cu we launched ~one thread per element. That works, but it
// couples your launch size to the data size. The grid-stride loop decouples them:
// you launch a FIXED, hardware-friendly number of threads, and each thread walks
// across the array in steps of (total number of threads in the grid).
//
// Why this pattern is the one pros default to:
//   * Works for ANY n with ANY launch config (no "did I launch enough blocks?").
//   * Lets you size the grid to the GPU (occupancy) instead of to the data.
//   * Each thread does multiple elements -> better instruction/memory overlap.
//   * Trivially handles n much larger than max grid size.
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CUDA_CHECK(call)                                                        \
    do {                                                                       \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

__global__ void vecAddGridStride(const float* A, const float* B, float* C, int n) {
    int start  = blockIdx.x * blockDim.x + threadIdx.x;  // this thread's first index
    int stride = gridDim.x * blockDim.x;                 // total threads in the grid
    // Note: NO `if (i < n)` guard needed — the loop condition `i < n` IS the guard.
    for (int i = start; i < n; i += stride) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    const int N = 1 << 20;
    const size_t bytes = N * sizeof(float);

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) { h_A[i] = 1.0f * i; h_B[i] = 2.0f * i; }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // Key difference: we DON'T size the grid to N. We pick a grid sized to the GPU.
    // A common heuristic: enough blocks to fill the device a few times over.
    int threads = 256;
    int blocks  = 256;   // fixed, modest grid — the loop covers all N regardless
    vecAddGridStride<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    double maxErr = 0.0;
    for (int i = 0; i < N; ++i) maxErr = fmax(maxErr, fabs((double)h_C[i] - 3.0 * i));
    printf("grid-stride vecadd: N=%d grid=%d block=%d (threads=%d, %.1fx fewer than N)\n",
           N, blocks, threads, blocks * threads, (double)N / (blocks * threads));
    printf("  C[1000]=%.1f (expect 3000.0)  maxErr=%g -> %s\n",
           h_C[1000], maxErr, maxErr == 0.0 ? "PASS" : "FAIL");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
