# Week 7 — Kernel fusion + a real mini-project

The bridge to your inference-infra goal. Fusion = doing multiple ops in ONE kernel
so intermediate results never leave the GPU's registers/shared memory for HBM.
Since LLM decode is memory-bandwidth bound, fewer trips to HBM = directly faster.
Softmax is THE building block of attention — perfect target.

## Concepts
- Why launching N kernels costs N× launch overhead + N× HBM round-trips
- Memory-bound op fusion: read once, compute many things, write once
- Numerically-stable softmax (subtract the max) — and why naive softmax overflows
- The online/streaming trick (max + sum in one pass) — the seed of FlashAttention

## Mini-project — pick one (`softmax.cu` provided as the default)
- **Fused softmax** over rows of a matrix; benchmark vs PyTorch `torch.softmax`
- or fused `layernorm`, or fused `bias + GELU`
- Compare: 3 separate kernels (max, exp/sum, divide) vs 1 fused kernel — measure HBM traffic saved

## Done when
- [ ] Fused kernel matches a reference (CPU or PyTorch) within tolerance
- [ ] You measured the win of fusion vs the unfused multi-kernel version
- [ ] You can explain, in infra terms, WHY fusion matters for LLM decode (bandwidth bound)

## Read
FlashAttention paper (skim as a USER — focus on the tiling/online-softmax idea) ·
GPU MODE fused-kernels / Triton lecture.
