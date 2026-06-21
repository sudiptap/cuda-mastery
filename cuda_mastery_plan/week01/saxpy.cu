// saxpy.cu — Single-precision A*X Plus Y:  y = a*x + y
// The "hello world" after vector_add. Same 6-step pattern; the kernel is the point.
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

// One thread per element. `a` is a scalar passed by value (lives in a register).
__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const int N = 1 << 20;
    const size_t bytes = N * sizeof(float);
    const float a = 2.0f;

    float *h_x = (float*)malloc(bytes);
    float *h_y = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) { h_x[i] = 1.0f; h_y[i] = 2.0f; }  // expect 2*1+2 = 4

    float *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(N, a, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    double maxErr = 0.0;
    for (int i = 0; i < N; ++i) maxErr = fmax(maxErr, fabs((double)h_y[i] - 4.0));
    printf("saxpy: N=%d a=%.1f  y[0]=%.1f (expect 4.0)  maxErr=%g -> %s\n",
           N, a, h_y[0], maxErr, maxErr == 0.0 ? "PASS" : "FAIL");

    cudaFree(d_x); cudaFree(d_y); free(h_x); free(h_y);
    return 0;
}
