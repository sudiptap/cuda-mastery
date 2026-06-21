# Week 8 — Triton + consolidation

Now write kernels in Python at the *tile* level and let the compiler handle the
thread-level details you've been doing by hand (coalescing, shared memory, scheduling).
You'll FEEL what Triton automates because you did it manually in Weeks 2–7.
Triton is how most modern LLM/inference kernels are actually written.

## Concepts
- Triton = `@triton.jit` kernels in Python; compiles via LLVM -> PTX -> your GPU
- You program a BLOCK/tile (`tl.arange`, `tl.load/tl.store` with masks), not single threads
- `tl.program_id` ~ blockIdx; masking ~ the bounds guard; coalescing handled for you
- When Triton ~matches CUDA (memory-bound: norms, softmax, activations) vs when CUDA/CUTLASS wins (peak GEMM)
- Where Triton shows up: torch.compile, FlashAttention, vLLM, SGLang, Liger-Kernel

## Setup
    pip install triton    # needs a recent PyTorch + CUDA; verify it sees the GPU

## Tasks
1. Run `add.py` (provided, complete) — the Triton "hello world"; confirm it matches torch.
2. `softmax_triton.py` (stub) — port your Week 7 fused softmax to Triton.
3. Compare: Triton softmax vs your CUDA softmax vs `torch.softmax` (time + lines of code).
4. Write `WRAPUP.md`: what you can now do, what's fuzzy, what's next (Level 3).

## Done when
- [ ] Triton add + softmax match references
- [ ] You can articulate the CUDA-vs-Triton tradeoff from firsthand experience
- [ ] WRAPUP.md written — you're now solidly Level 2, entering Level 3

## Read
Triton tutorials (official) · GPU MODE Triton lecture.
