# Week 3 — Shared memory + tiling (matrix multiply)

The canonical CUDA exercise. Naive matmul re-reads the same data from slow global
memory thousands of times. Tiling stages sub-blocks in fast `__shared__` memory so
each loaded value is REUSED by many threads. This is where "the memory hierarchy"
stops being abstract.

## Concepts
- `__shared__` memory (per-block scratchpad, ~100x faster than global)
- `__syncthreads()` — barrier so all threads finish loading a tile before using it
- **Tiling for reuse**: load a TILE once, reuse it TILE times -> fewer global reads
- Arithmetic intensity: tiling raises FLOPs-per-byte, moving you toward compute-bound
- Comparing against the gold standard: cuBLAS `cublasSgemm`

## Kernels to write (`matmul.cu`)
1. `matmul_naive` — each thread computes one C[i][j] by looping over k in global memory
2. `matmul_tiled` — load TILE x TILE blocks of A and B into shared memory, accumulate
3. Benchmark BOTH against cuBLAS (link with `-lcublas`)

## Build / profile
    nvcc -arch=sm_121 -O3 matmul.cu -o matmul -lcublas && ./matmul
    ncu --set full -o matmul_report ./matmul

## Done when
- [ ] Tiled is clearly faster than naive (expect several×)
- [ ] You can explain the reuse factor (each tile element used TILE times)
- [ ] You can state how far you are from cuBLAS and roughly why
      (cuBLAS uses Tensor Cores, register tiling, async copies — Level 3/4 stuff)

## Read
PMPP ch.5 · GPU MODE matmul lecture.
