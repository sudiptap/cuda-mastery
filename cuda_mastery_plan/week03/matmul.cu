// matmul.cu — Week 3: C = A * B (square, NxN). Naive vs shared-memory tiled vs cuBLAS.
// Host harness, cuBLAS reference, correctness check, timing, and GFLOP/s are done.
// YOUR JOB: fill in the two kernel bodies marked TODO.
//
// Build:   nvcc -arch=sm_121 -O3 matmul.cu -o matmul -lcublas && ./matmul
// Profile: ncu --set full -o matmul_report ./matmul
#include "../common.cuh"
#include <cublas_v2.h>

#define TILE 32

// ---- Naive: one thread -> one output element, all reads from global memory ----
// TODO: row = blockIdx.y*blockDim.y + threadIdx.y; col = blockIdx.x*blockDim.x + threadIdx.x
//       if (row<N && col<N) { float acc=0; for k: acc += A[row*N+k]*B[k*N+col]; C[row*N+col]=acc; }
__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    // TODO: implement
}

// ---- Tiled: stage TILE x TILE blocks of A and B in shared memory, reuse them ----
// TODO:
//   __shared__ float As[TILE][TILE], Bs[TILE][TILE];
//   loop over tiles t = 0 .. N/TILE-1:
//     load As[ty][tx] = A[row*N + (t*TILE+tx)];   // coalesced
//     load Bs[ty][tx] = B[(t*TILE+ty)*N + col];   // coalesced
//     __syncthreads();
//     for k in 0..TILE: acc += As[ty][k]*Bs[k][tx];
//     __syncthreads();
//   C[row*N+col] = acc;   (mind bounds for non-multiple-of-TILE N)
__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    // TODO: implement
}

static bool close(const float* a, const float* b, int n, float tol = 1e-2f) {
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > tol * (1.f + fabsf(b[i]))) { printf("  mismatch @%d: %f vs %f\n", i, a[i], b[i]); return false; }
    }
    return true;
}

int main() {
    const int N = 1024;
    const size_t bytes = (size_t)N * N * sizeof(float);
    const double flops = 2.0 * N * N * N;  // 2*N^3 for an NxN matmul

    float *h_A = (float*)malloc(bytes), *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes), *h_ref = (float*)malloc(bytes);
    for (int i = 0; i < N * N; ++i) { h_A[i] = (float)(i % 13) * 0.1f; h_B[i] = (float)(i % 7) * 0.1f; }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes)); CUDA_CHECK(cudaMalloc(&d_B, bytes)); CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    GpuTimer t;

    // ---- cuBLAS reference (note: cuBLAS is column-major; we compute B*A to get row-major C) ----
    cublasHandle_t h; cublasCreate(&h);
    float alpha = 1.f, beta = 0.f;
    t.start();
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N);
    t.stop();
    CUDA_CHECK(cudaMemcpy(h_ref, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("cublas: %8.3f ms  %8.1f GFLOP/s\n", t.ms(), flops / (t.ms() * 1e6));

    // ---- naive ----
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));
    t.start(); matmul_naive<<<grid, block>>>(d_A, d_B, d_C, N); t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("naive : %8.3f ms  %8.1f GFLOP/s  %s\n", t.ms(), flops / (t.ms() * 1e6), close(h_C, h_ref, N * N) ? "PASS" : "FAIL");

    // ---- tiled ----
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));
    t.start(); matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, N); t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("tiled : %8.3f ms  %8.1f GFLOP/s  %s\n", t.ms(), flops / (t.ms() * 1e6), close(h_C, h_ref, N * N) ? "PASS" : "FAIL");

    cublasDestroy(h);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C); free(h_ref);
    return 0;
}
