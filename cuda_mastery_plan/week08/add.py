"""add.py — Week 8: Triton 'hello world'. COMPLETE (no TODO) — run and compare to torch.

    pip install triton
    python add.py

Compare this to ../01_vector_add.cu: same operation, ~1/3 the code, no manual
thread indexing, no explicit memory management — you operate on a TILE at a time.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)               # which block am I (~ blockIdx.x)
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # a whole tile of indices at once
    mask = offs < n                           # vectorized bounds guard
    x = tl.load(x_ptr + offs, mask=mask)      # coalescing handled by the compiler
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)  # how many blocks (round up)
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    return out


if __name__ == "__main__":
    assert torch.cuda.is_available(), "Triton needs a CUDA GPU"
    torch.manual_seed(0)
    x = torch.rand(1_000_000, device="cuda")
    y = torch.rand(1_000_000, device="cuda")
    out_triton = add(x, y)
    out_torch = x + y
    print("max diff:", (out_triton - out_torch).abs().max().item())
    print("match:", torch.allclose(out_triton, out_torch))
