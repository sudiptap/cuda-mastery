# CUDA Mastery Plan — Level 0 → Level 2 (Competent)

**Goal:** Reach **Level 2 (Competent)** — write correct, reasonably fast kernels;
profile with `ncu`/`nsys`; reason about compute- vs memory-bound; fix occupancy.
This is the foundation for the Level 2–3 sweet spot needed for inference/serving infra.

**Owner:** sudipto · **GPU:** NVIDIA GB10 (Blackwell, `sm_121`) · **CUDA:** 13.0
**Pace assumption:** ~10–15 hrs/week · **Target:** ~8 weeks to solid Level 2

---

## Golden rules (read every week)

1. **Profile from day one.** Never optimize blind. The profiler builds intuition 3× faster than reading.
2. **Reimplement, then compare.** Always benchmark your kernel against a reference (cuBLAS / PyTorch / CPU).
3. **The gap is the lesson.** When your kernel is slower than the reference, the *reason why* is the actual learning.
4. **One question per kernel:** "Is this compute-bound or memory-bound?" Answer it with numbers, not vibes.
5. **Always `compute-sanitizer ./your_binary`** before trusting a result. Silent OOB writes lie.

## Build & profile cheatsheet

```bash
# Compile for this GPU (Blackwell)
nvcc -arch=sm_121 -O3 file.cu -o file

# Correctness: catch out-of-bounds / races (run this often!)
compute-sanitizer ./file

# Timeline-level profile (where is time spent: kernels vs memcpy?)
nsys profile -o report ./file

# Kernel-level profile (occupancy, bandwidth, bottleneck) — the big one
ncu --set full -o report ./file        # full report
ncu ./file                             # quick inline summary
```

## How to use this plan

- Each week has: **concepts**, **kernel(s) to write**, **profiling task**, **done-when** checklist.
- Do the kernels in `weekNN/` subfolders. Keep a one-paragraph `notes.md` per week:
  *what I expected, what I measured, why they differed.* That log IS the skill forming.
- Pair with **PMPP** (Programming Massively Parallel Processors) chapters + matching **GPU MODE** lectures.

---

## Week 1 — Mental model + the launch pattern
**Concepts:** host vs device memory, the 6-step pattern, grid/block/thread indexing,
the bounds guard, async errors (`cudaGetLastError` + `cudaDeviceSynchronize`), warps (32).
**Write:**
- `vector_add` (✅ already done in `../01_vector_add.cu` — move/copy it here)
- `saxpy` (`y = a*x + y`)
- `vector_add` but with a **grid-stride loop** (each thread handles multiple elements)
**Profile:** `nsys` the vector_add — notice memcpy time vs kernel time. Lesson: PCIe/copy is real.
**Done when:** you can explain `i = blockIdx.x*blockDim.x + threadIdx.x` to a rubber duck,
and you've seen that the H2D/D2H copies dominate this trivial kernel.
**Read:** PMPP ch.2–3 · GPU MODE lecture 1.

## Week 2 — 2D indexing + memory coalescing
**Concepts:** 2D grids/blocks, row-major layout, **memory coalescing** (the #1 perf concept),
warp-level access patterns, `nvidia-smi`/bandwidth ceiling of your card.
**Write:**
- `rgb_to_grayscale` or `image_blur` (2D grid over an image/matrix)
- `matrix_transpose` — **naive** version first
- `matrix_transpose` — **coalesced** version using shared memory tiles
**Profile:** `ncu` both transpose versions. Compare achieved DRAM throughput.
**Done when:** you can show with numbers why the naive transpose is slow (uncoalesced writes)
and the tiled one is fast. This is THE coalescing aha-moment.
**Read:** PMPP ch.3–4 · GPU MODE coalescing/memory lecture.

## Week 3 — Shared memory + tiling
**Concepts:** `__shared__` memory, `__syncthreads()`, tiling for data reuse,
shared-memory bank conflicts, the memory hierarchy (registers → shared → L2 → HBM).
**Write:**
- `matmul_naive` — global-memory only
- `matmul_tiled` — shared-memory tiled (the canonical CUDA exercise)
- benchmark BOTH against **cuBLAS** `cublasSgemm`
**Profile:** `ncu` — look at arithmetic intensity, compute vs memory throughput.
**Done when:** tiled matmul is clearly faster than naive, you can explain the reuse factor,
and you can state how far you are from cuBLAS (and roughly why).
**Read:** PMPP ch.5 · GPU MODE matmul lecture.

## Week 4 — Profiling deep-dive + roofline thinking
**Concepts:** the **roofline model**, arithmetic intensity, compute-bound vs memory-bound,
occupancy (warps/SM, register & shared-mem pressure), reading an `ncu` report properly.
**Write:** no new algorithm — instead, take your Week 2–3 kernels and *optimize them
using profiler guidance*. Try: changing block size, increasing work per thread, reducing
register usage. Record before/after numbers.
**Profile:** `ncu --set full` — learn to read the "Speed of Light", "Occupancy", and
"Memory Workload" sections.
**Done when:** for any kernel you write, you can classify it compute- vs memory-bound from
the profile and name the top bottleneck. **This is the core Level 2 skill.**
**Read:** roofline model article · GPU MODE performance/profiling lecture.

## Week 5 — Reductions (parallel patterns I)
**Concepts:** parallel reduction, thread divergence, tree-based reduction, sequential
addressing vs interleaved, the classic "7 versions of reduction" optimization ladder.
**Write:**
- `reduce_sum` v1 (interleaved, divergent) → v2 (sequential addressing) → v3 (warp-unrolled)
- benchmark each version; chart the speedups
**Profile:** watch divergence and bandwidth improve across versions.
**Done when:** you understand warp divergence and can explain why each reduction version is
faster than the last. (Mark Harris's reduction slides are the gold standard here.)
**Read:** NVIDIA "Optimizing Parallel Reduction" · GPU MODE reduction lecture.

## Week 6 — Warp-level primitives + scan (parallel patterns II)
**Concepts:** warp shuffle (`__shfl_down_sync` etc.), warp-synchronous programming,
atomics, prefix sum (scan), `__ballot_sync`/`__activemask`.
**Write:**
- `reduce_sum` using warp shuffles (no shared memory for the final warp)
- `prefix_sum` (scan) — block-level
- a histogram using atomics, then an optimized privatized version
**Profile:** compare atomic contention in naive vs privatized histogram.
**Done when:** you're comfortable thinking at the warp level and can use shuffles/atomics
deliberately. Scan + reduction are the building blocks of almost everything.
**Read:** PMPP ch.8 (scan), ch.9 (histogram) · GPU MODE warp-primitives lecture.

## Week 7 — Fusion + a real mini-project
**Concepts:** kernel fusion (why launching fewer kernels = faster), memory-bound op fusion,
this is the bridge to inference-serving relevance.
**Write — pick one:**
- a **fused** `softmax` (the attention building block) and benchmark vs PyTorch
- a fused `layernorm` or `bias + GELU`
- compare: 3 separate kernels vs 1 fused kernel (measure the launch + memory savings)
**Profile:** show the memory-traffic reduction from fusion.
**Done when:** you can articulate why fusion matters for LLM inference (decode is
memory-bandwidth bound — fewer trips to HBM = faster). Direct line to your infra goal.
**Read:** FlashAttention paper (skim, as a *user*) · GPU MODE fused-kernels / Triton lecture.

## Week 8 — Triton + consolidation
**Concepts:** Triton (Python DSL for kernels), where it fits vs raw CUDA, `torch.compile`,
when to reach for which tool.
**Write:**
- reimplement your Week 7 fused kernel in **Triton**; compare effort + speed to your CUDA version
- write a short `WRAPUP.md`: what you can now do, what's still fuzzy, what's next (Level 3)
**Done when:** you've felt the CUDA-vs-Triton tradeoff firsthand and have a clear-eyed map of
your current level. You are now solidly **Level 2**, entering Level 3.
**Read:** Triton tutorials · GPU MODE Triton lecture.

---

## After Level 2 (Level 2→3 preview, for the infra goal)
- FlashAttention internals (read the kernel, understand the tiling of attention)
- Tensor Cores (WMMA / `mma` PTX) and mixed precision
- CUTLASS basics
- **Pivot toward serving:** vLLM internals, PagedAttention, continuous batching, KV-cache layout
- Quantization kernels (INT8/FP8) — increasingly the hot area

## Progress tracker
- [ ] Week 1 — launch pattern
- [ ] Week 2 — coalescing
- [ ] Week 3 — shared memory / tiling
- [ ] Week 4 — profiling / roofline
- [ ] Week 5 — reductions
- [ ] Week 6 — warp primitives / scan
- [ ] Week 7 — fusion + mini-project
- [ ] Week 8 — Triton + consolidation
