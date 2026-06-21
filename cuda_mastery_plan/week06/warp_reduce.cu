// warp_reduce.cu — Week 6: reduction using warp-shuffle primitives.
// YOUR JOB: implement warpReduceSum (shuffle) and blockReduceSum (uses it), fill the kernel.
//
// Build: nvcc -arch=sm_121 -O3 warp_reduce.cu -o warp_reduce && ./warp_reduce
#include "../common.cuh"
#define BLOCK 256

// Reduce within a single warp using __shfl_down_sync — no shared memory needed.
// TODO: for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
__device__ float warpReduceSum(float val) {
    // TODO: implement
    return val;
}

// Reduce within a block: warp-reduce each warp, write 32 partials to shared, warp-reduce those.
// TODO:
//   __shared__ float warp[32];
//   int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
//   val = warpReduceSum(val);
//   if (lane==0) warp[wid] = val; __syncthreads();
//   val = (threadIdx.x < blockDim.x/32) ? warp[lane] : 0;
//   if (wid==0) val = warpReduceSum(val);
//   return val;  // valid on thread 0
__device__ float blockReduceSum(float val) {
    // TODO: implement
    return val;
}

__global__ void reduce(const float* in, float* out, int n) {
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += in[i];
    v = blockReduceSum(v);
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

int main() {
    const int N = 1 << 24;
    const size_t bytes = (size_t)N * sizeof(float);
    const int blocks = 1024;

    float* h_in = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) h_in[i] = 1.0f;

    float *d_in, *d_part; float* h_part = (float*)malloc(blocks * sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_part, blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    GpuTimer t; t.start();
    reduce<<<blocks, BLOCK>>>(d_in, d_part, N);
    t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_part, d_part, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    float total = 0; for (int i = 0; i < blocks; ++i) total += h_part[i];
    printf("shuffle reduce: %.3f ms  %.1f GB/s  sum=%.0f (expect %d) %s\n",
           t.ms(), gbps(bytes, t.ms()), total, N, total == (float)N ? "PASS" : "FAIL");

    cudaFree(d_in); cudaFree(d_part); free(h_in); free(h_part);
    return 0;
}
