# Week 5 — notes

## Measurements
| Version | Time (ms) | GB/s | speedup vs v1 |
|---|---|---|---|
| v1 interleaved (divergent) |  |  | 1.0x |
| v2 sequential |  |  |  |
| v3 unrolled |  |  |  |

## Why each step is faster
- v1 -> v2 (divergence):
- v2 -> v3 (warp unroll + load-time add):

## Memory-bound check
- Reduction reads N floats once -> ideal time = bytes / peak_BW = ____ ms. How close did v3 get?
