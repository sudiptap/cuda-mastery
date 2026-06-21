# Week 7 — notes

## Fused vs unfused
| Approach | Kernels | HBM traffic | Time (ms) |
|---|---|---|---|
| unfused (max, exp/sum, div) | 3 | ~4-6x bytes |  |
| fused | 1 | 2x bytes |  |

## vs PyTorch torch.softmax
- PyTorch time: ____ ms   mine: ____ ms

## The infra connection (write it in my own words)
- Why does fusion matter for LLM decode? (hint: decode is bandwidth-bound, KV + weights stream from HBM)

## FlashAttention link
- The online-softmax (running max + running sum) idea and why it enables tiling attention without materializing the full scores matrix:
