// 01_vector_add.cu — the "hello world" of CUDA: C = A + B on the GPU.
#include <cstdio>
#include <cstdlib>
#include <cmath>

// ---- Error-checking helper -------------------------------------------------
// Every CUDA runtime call returns a status. Checking it is the difference
// between "my kernel is wrong" and "I forgot to allocate memory". Always check.
#define CUDA_CHECK(call)                                                        \
    do {                                                                       \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---- The kernel ------------------------------------------------------------
// __global__ = runs on the GPU, launched from the CPU. Runs once PER THREAD.
// There is no loop here: instead, thousands of threads each handle one index.
__global__ void vecAdd(const float* A, const float* B, float* C, int n) {
    // Compute THIS thread's unique global index.
    //   blockIdx.x  = which block am I in   (0 .. gridDim.x-1)
    //   blockDim.x  = how many threads per block
    //   threadIdx.x = my position within the block (0 .. blockDim.x-1)
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // We usually launch MORE threads than elements (we round up the grid).
    // This guard stops the extra threads from writing out of bounds.
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    const int N = 1 << 20;                 // ~1M elements
    const size_t bytes = N * sizeof(float);

    // ---- 1. Allocate + init host (CPU) memory ----
    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) {
        h_A[i] = 1.0f * i;
        h_B[i] = 2.0f * i;
    }

    // ---- 2. Allocate device (GPU) memory ----
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // ---- 3. Copy inputs CPU -> GPU ----
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // ---- 4. Launch the kernel ----
    // Pick a block size (256 is a common, safe default — a multiple of 32).
    // Then compute how many blocks we need to cover all N elements (round up).
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    vecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // Kernel launches are ASYNC and don't return errors directly.
    // cudaGetLastError() catches launch-config errors; cudaDeviceSynchronize()
    // waits for the kernel and surfaces runtime errors (e.g. bad memory access).
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- 5. Copy result GPU -> CPU ----
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    // ---- 6. Verify on the CPU ----
    double maxErr = 0.0;
    for (int i = 0; i < N; ++i) {
        double expected = 3.0 * i;          // 1*i + 2*i
        maxErr = fmax(maxErr, fabs((double)h_C[i] - expected));
    }
    printf("N = %d\n", N);
    printf("Sample: C[1000] = %.1f (expected %.1f)\n", h_C[1000], 3.0 * 1000);
    printf("Max error = %g  ->  %s\n", maxErr, maxErr == 0.0 ? "PASS" : "FAIL");

    // ---- 7. Clean up ----
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
