# Week 5 — Reductions (parallel patterns I)

Reducing N values to 1 (sum, max, ...) is the "hello world" of *cooperative* parallelism:
threads must combine results, not just work independently. The classic optimization
ladder (Mark Harris's "7 versions") is a perfect lesson in divergence and bandwidth.

## Concepts
- Tree-based reduction: O(log n) steps instead of O(n)
- **Thread divergence**: threads in a warp taking different branches -> serialized
- Interleaved addressing (divergent, bad) vs sequential addressing (good)
- Shared memory for intra-block partial sums; __syncthreads between steps
- Unrolling the last warp (no __syncthreads needed within a warp)
- Two-pass reduction: block partials -> second kernel (or atomics) for the final sum

## Kernels to write (`reduce.cu`)
1. `reduce_v1` — interleaved addressing with `%` (divergent, the slow baseline)
2. `reduce_v2` — sequential addressing (contiguous active threads, less divergence)
3. `reduce_v3` — add loop unrolling / warp-unroll for the tail
- Benchmark each; chart the speedups. Compare bandwidth to GB10 peak (it's memory-bound).

## Done when
- [ ] All versions produce the correct sum (vs CPU)
- [ ] v2 beats v1; you can explain the divergence difference
- [ ] v3 beats v2; you can explain the warp-unroll win
- [ ] You recognize reduction is memory-bound and how close to peak you got

## Read
NVIDIA "Optimizing Parallel Reduction in CUDA" (Mark Harris slides) · GPU MODE reduction lecture.
