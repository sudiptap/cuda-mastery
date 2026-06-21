# Week 6 — Warp-level primitives + scan (parallel patterns II)

Drop below the block level to the **warp** (32 threads that execute together).
Warp-shuffle lets threads exchange registers directly — no shared memory, no
__syncthreads. Plus scan (prefix sum) and atomics: the building blocks under
almost every real GPU algorithm.

## Concepts
- Warp = 32 lanes executing in lockstep (SIMT)
- `__shfl_down_sync`, `__shfl_xor_sync` — exchange values between lanes
- `__ballot_sync`, `__activemask`, `__syncwarp`
- Atomics (`atomicAdd`) and contention; privatization to reduce it
- **Scan / prefix sum**: out[i] = sum of all inputs before i (inclusive/exclusive)

## Kernels to write
- `warp_reduce.cu` — block reduction using shuffles for the final warp (compare to Week 5 v3)
- `scan.cu` — block-level inclusive scan (Hillis-Steele or Blelloch)
- `histogram.cu` — naive global atomics, then privatized (per-block shared-mem) version

## Done when
- [ ] Warp-shuffle reduction works and you understand why it needs no shared mem for the last warp
- [ ] Block-level scan produces correct prefix sums
- [ ] Privatized histogram beats the naive atomic one; you can explain the contention difference
- [ ] You're comfortable thinking "what is each lane doing?"

## Read
PMPP ch.8 (scan), ch.9 (histogram) · GPU MODE warp-primitives lecture · NVIDIA "Faster Parallel Reductions with Kepler" (shuffle).
