"""softmax_triton.py — Week 8: port your Week 7 fused softmax to Triton.

YOUR JOB: fill in the kernel body (marked TODO). One program instance per row.

Compare this to ../week07/softmax.cu — notice you DON'T write the block reduction
by hand; tl.max / tl.sum over the tile do it for you.

    python softmax_triton.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(in_ptr, out_ptr, in_row_stride, out_row_stride,
                   n_cols, BLOCK: tl.constexpr):
    # TODO:
    #   row = tl.program_id(0)
    #   offs = tl.arange(0, BLOCK); mask = offs < n_cols
    #   x = tl.load(in_ptr + row*in_row_stride + offs, mask=mask, other=-float('inf'))
    #   x = x - tl.max(x, axis=0)              # numerical stability
    #   num = tl.exp(x); denom = tl.sum(num, axis=0)
    #   tl.store(out_ptr + row*out_row_stride + offs, num/denom, mask=mask)
    pass


def softmax(x):
    rows, cols = x.shape
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(cols)
    softmax_kernel[(rows,)](x, out, x.stride(0), out.stride(0), cols, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    x = torch.randn(8192, 1024, device="cuda")
    out_triton = softmax(x)
    out_torch = torch.softmax(x, dim=1)
    print("max diff:", (out_triton - out_torch).abs().max().item())
    print("match:", torch.allclose(out_triton, out_torch, atol=1e-5))

    # quick timing vs torch
    import time
    for name, fn in [("triton", softmax), ("torch", lambda a: torch.softmax(a, dim=1))]:
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(100):
            fn(x)
        torch.cuda.synchronize()
        print(f"{name}: {(time.time()-t0)/100*1e3:.3f} ms")
