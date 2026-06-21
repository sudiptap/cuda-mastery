# Wrap-up — Level 2 self-assessment

Fill this in at the end of Week 8.

## What I can now do (check honestly)
- [ ] Write correct kernels with the 6-step pattern + grid-stride loops
- [ ] Use 2D indexing and reason about memory coalescing
- [ ] Use shared memory + tiling for data reuse (transpose, matmul)
- [ ] Profile with nsys/ncu and classify a kernel compute- vs memory-bound
- [ ] Reason about occupancy and the roofline
- [ ] Implement reductions, scan, warp-shuffle primitives, atomics
- [ ] Fuse ops and explain why fusion matters for inference
- [ ] Write a Triton kernel and judge CUDA-vs-Triton tradeoffs

## CUDA vs Triton — my firsthand take
-

## Still fuzzy / want to revisit
-

## Next: Level 2 -> 3 (toward inference infra)
- FlashAttention internals (read the kernel)
- Tensor Cores (WMMA / mma PTX), mixed precision (fp16/bf16/fp8)
- CUTLASS basics
- Serving pivot: vLLM internals, PagedAttention, continuous batching, KV-cache layout
- Quantization kernels (INT8/FP8)
