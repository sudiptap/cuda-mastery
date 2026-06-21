// softmax.cu — Week 7: numerically-stable row-wise softmax, fused into one kernel.
// One block per row; the block cooperatively finds max, sum(exp), then writes normalized output.
// YOUR JOB: fill in the kernel (it ties together reduction + fusion from prior weeks).
//
// Build: nvcc -arch=sm_121 -O3 softmax.cu -o softmax && ./softmax
#include "../common.cuh"
#include <cmath>
#define BLOCK 256

// One block handles one row of length `cols`.
// TODO (numerically stable, fused — no intermediate global writes):
//   1) each thread scans its slice of the row -> thread-local max; block-reduce -> rowMax
//   2) each thread accumulates sum( exp(x - rowMax) ) over its slice; block-reduce -> rowSum
//   3) each thread writes out[i] = exp(x[i]-rowMax)/rowSum
//   Use a __shared__ float scratch[BLOCK] for the two block reductions (reuse Week 5 pattern).
__global__ void softmax_rows(const float* in, float* out, int rows, int cols) {
    // TODO: implement
}

static void softmax_cpu(const float* in, float* out, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* x = in + (size_t)r * cols; float* y = out + (size_t)r * cols;
        float m = -1e30f; for (int c = 0; c < cols; ++c) m = fmaxf(m, x[c]);
        double s = 0; for (int c = 0; c < cols; ++c) s += exp(x[c] - m);
        for (int c = 0; c < cols; ++c) y[c] = (float)(exp(x[c] - m) / s);
    }
}

int main() {
    const int rows = 8192, cols = 1024;
    const size_t bytes = (size_t)rows * cols * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    for (int i = 0; i < rows * cols; ++i) h_in[i] = (float)((i * 1103515245 + 12345) % 1000) / 100.0f;
    softmax_cpu(h_in, h_ref, rows, cols);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes)); CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    GpuTimer t; t.start();
    softmax_rows<<<rows, BLOCK>>>(d_in, d_out, rows, cols);
    t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    double maxErr = 0; for (int i = 0; i < rows * cols; ++i) maxErr = fmax(maxErr, fabs(h_out[i] - h_ref[i]));
    // softmax reads input once, writes output once -> 2*bytes HBM traffic (the fusion payoff)
    printf("fused softmax: %.3f ms  %.1f GB/s  maxErr=%g %s\n",
           t.ms(), gbps(2 * bytes, t.ms()), maxErr, maxErr < 1e-4 ? "PASS" : "FAIL");

    cudaFree(d_in); cudaFree(d_out); free(h_in); free(h_out); free(h_ref);
    return 0;
}
