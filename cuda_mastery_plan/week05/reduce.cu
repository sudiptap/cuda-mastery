// reduce.cu — Week 5: sum reduction, optimization ladder v1 -> v2 -> v3.
// Host harness sums per-block partials on the CPU so you can focus on the kernels.
// YOUR JOB: fill in the three kernels. Each writes ONE partial sum per block to `out`.
//
// Build: nvcc -arch=sm_121 -O3 reduce.cu -o reduce && ./reduce
#include "../common.cuh"

#define BLOCK 256

// v1: interleaved addressing — stride doubles; uses (tid % (2*s)) test => DIVERGENT.
// TODO:
//   __shared__ float s[BLOCK]; load s[tid] = (global element or 0); __syncthreads();
//   for (s=1; s<blockDim; s*=2) { if (tid % (2*s)==0) sdata[tid]+=sdata[tid+s]; __syncthreads(); }
//   if (tid==0) out[blockIdx.x]=sdata[0];
__global__ void reduce_v1(const float* in, float* out, int n) {
    // TODO: implement
}

// v2: sequential addressing — active threads stay contiguous => less divergence, no bank conflicts.
// TODO: same skeleton, but loop: for (s=blockDim/2; s>0; s>>=1) { if (tid<s) sdata[tid]+=sdata[tid+s]; __syncthreads(); }
__global__ void reduce_v2(const float* in, float* out, int n) {
    // TODO: implement
}

// v3: v2 + each thread adds 2+ elements on load (grid-stride), + unroll the last warp.
// TODO: load with a grid-stride accumulate; reduce in shared mem; for the last 32 lanes
//       unroll without __syncthreads (use volatile or __syncwarp()).
__global__ void reduce_v3(const float* in, float* out, int n) {
    // TODO: implement
}

static float cpu_sum(const float* a, int n) { double s = 0; for (int i = 0; i < n; ++i) s += a[i]; return (float)s; }

template <class K>
static void run(const char* name, K kernel, const float* d_in, float* d_part, float* h_part,
                int n, int blocks, float expected, size_t bytes) {
    CUDA_CHECK(cudaMemset(d_part, 0, blocks * sizeof(float)));
    GpuTimer t; t.start();
    kernel<<<blocks, BLOCK>>>(d_in, d_part, n);
    t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_part, d_part, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    float total = 0; for (int i = 0; i < blocks; ++i) total += h_part[i];
    float rel = fabsf(total - expected) / (fabsf(expected) + 1e-6f);
    printf("%-10s %7.3f ms  %7.1f GB/s  sum=%.0f %s\n",
           name, t.ms(), gbps(bytes, t.ms()), total, rel < 1e-3f ? "PASS" : "FAIL");
}

int main() {
    const int N = 1 << 24;  // ~16M
    const size_t bytes = (size_t)N * sizeof(float);
    const int blocks = (N + BLOCK - 1) / BLOCK;

    float* h_in = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) h_in[i] = 1.0f;  // sum should equal N
    float expected = cpu_sum(h_in, N);

    float *d_in, *d_part; float* h_part = (float*)malloc(blocks * sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_part, blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    run("v1", reduce_v1, d_in, d_part, h_part, N, blocks, expected, bytes);
    run("v2", reduce_v2, d_in, d_part, h_part, N, blocks, expected, bytes);
    run("v3", reduce_v3, d_in, d_part, h_part, N, blocks, expected, bytes);

    cudaFree(d_in); cudaFree(d_part); free(h_in); free(h_part);
    return 0;
}
