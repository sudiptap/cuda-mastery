# Week 1 — notes

## What I built
- `../../01_vector_add.cu` — baseline one-thread-per-element vector add (PASS)
- `saxpy.cu` — y = a*x + y (PASS)
- `vector_add_gridstride.cu` — grid-stride loop; covered 1M elems with only 65,536 threads (16x fewer than N) (PASS, sanitizer clean)

## Key concept: grid-stride loop
Launch a FIXED grid sized to the GPU, each thread strides across the array by
`gridDim.x * blockDim.x`. Decouples launch size from data size. The loop
condition `i < n` doubles as the bounds guard (no separate `if` needed).

## Profiling result (nsys, saxpy, N=1<<20)
| Op | Time | Share |
|---|---|---|
| saxpy kernel | 51.2 us | ~19% |
| H2D copies (x, y) | 150.0 us | ~40% |
| D2H copy (result) | 73.2 us | ~20% |
| **memcpy total** | **223.2 us** | **~81%** |

**Lesson: data movement was ~4.4x the compute time.** For trivial element-wise
kernels, transfers dominate. => keep data resident on device, fuse ops to avoid
repeated round-trips. (Foreshadows the inference-infra reason kernels matter.)

## Roofline foreshadow (Week 4)
saxpy = 12 bytes moved / 2 FLOPs per element => arithmetic intensity ~0.17 flop/byte
=> **memory-bound**. Can never be compute-limited; only bandwidth-limited.

## Open questions / to revisit
- What DRAM bandwidth did the kernel actually achieve vs the GB10 peak? (compute in Week 4 with ncu)
- Try block sizes 128/512/1024 — does saxpy time change? (probably bandwidth-capped already)
