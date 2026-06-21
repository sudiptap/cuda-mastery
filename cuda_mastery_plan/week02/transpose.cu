// transpose.cu — Week 2: matrix transpose, naive (uncoalesced) vs tiled (coalesced).
// Host harness + correctness check + timing are done for you.
// YOUR JOB: fill in the two kernel bodies marked TODO.
//
// Build:   nvcc -arch=sm_121 -O3 transpose.cu -o transpose && ./transpose
// Profile: ncu --set full -o transpose_report ./transpose
#include "../common.cuh"

#define TILE 32  // 32x32 tile == one warp's width; good default for transpose

// ---- Kernel 1: NAIVE ----
// Map (x,y) -> out[x][y] = in[y][x]. One of read/write will be strided.
// TODO: compute row = blockIdx.y*blockDim.y + threadIdx.y
//             col = blockIdx.x*blockDim.x + threadIdx.x
//       then (with bounds check) out[col*height + row] = in[row*width + col];
// Observe: the WRITE to out[col*height + row] is strided across threads -> uncoalesced.
__global__ void transpose_naive(const float* in, float* out, int width, int height) {
    // TODO: implement
}

// ---- Kernel 2: TILED (coalesced) ----
// Stage a TILE x TILE block into shared memory with a coalesced read, __syncthreads(),
// then write it out transposed with a coalesced write.
// TODO:
//   __shared__ float tile[TILE][TILE+1];   // +1 padding avoids bank conflicts
//   1) coalesced load:  tile[threadIdx.y][threadIdx.x] = in[ (y)*width + x ]
//   2) __syncthreads();
//   3) compute transposed output coords (swap block x/y origins)
//   4) coalesced store: out[ (ty)*height + tx ] = tile[threadIdx.x][threadIdx.y]
__global__ void transpose_tiled(const float* in, float* out, int width, int height) {
    // TODO: implement
}

// ---- CPU reference for correctness ----
static void transpose_cpu(const float* in, float* out, int w, int h) {
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c)
            out[c * h + r] = in[r * w + c];
}

static bool check(const float* a, const float* b, int n) {
    for (int i = 0; i < n; ++i) if (a[i] != b[i]) { printf("  mismatch at %d: %f vs %f\n", i, a[i], b[i]); return false; }
    return true;
}

int main() {
    const int W = 4096, H = 4096;
    const int N = W * H;
    const size_t bytes = (size_t)N * sizeof(float);

    float *h_in  = (float*)malloc(bytes);
    float *h_out = (float*)malloc(bytes);
    float *h_ref = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) h_in[i] = (float)i;
    transpose_cpu(h_in, h_ref, W, H);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((W + TILE - 1) / TILE, (H + TILE - 1) / TILE);

    // transpose moves the whole matrix once in + once out = 2*bytes of DRAM traffic
    const size_t traffic = 2 * bytes;

    GpuTimer t;

    // ---- naive ----
    t.start(); transpose_naive<<<grid, block>>>(d_in, d_out, W, H); t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    printf("naive : %7.3f ms  %7.1f GB/s  %s\n",
           t.ms(), gbps(traffic, t.ms()), check(h_out, h_ref, N) ? "PASS" : "FAIL");

    // ---- tiled ----
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    t.start(); transpose_tiled<<<grid, block>>>(d_in, d_out, W, H); t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    printf("tiled : %7.3f ms  %7.1f GB/s  %s\n",
           t.ms(), gbps(traffic, t.ms()), check(h_out, h_ref, N) ? "PASS" : "FAIL");

    cudaFree(d_in); cudaFree(d_out); free(h_in); free(h_out); free(h_ref);
    return 0;
}
