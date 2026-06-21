# Week 4 — notes

## GB10 peaks (from device_query + spec sheet)
- Peak FP32: ____ TFLOP/s
- Peak HBM bandwidth: ____ GB/s
- SMs: ____   Max threads/SM: ____

## Roofline analysis
| Kernel | AI (flop/byte) | Predicted bound | Measured (ncu) | Match? |
|---|---|---|---|---|
| saxpy (wk1) | ~0.17 | memory | | |
| transpose (wk2) | | memory | | |
| matmul naive (wk3) | | | | |
| matmul tiled (wk3) | | | | |

## Optimization log (before -> after)
-

## The one skill: for any kernel, is it compute- or memory-bound?
- How I tell from the ncu Speed-of-Light section:
