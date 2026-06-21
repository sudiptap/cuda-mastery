# Week 6 — notes

## warp_reduce vs Week 5 v3
| Kernel | Time (ms) | GB/s |
|---|---|---|
| wk5 reduce_v3 |  |  |
| wk6 shuffle reduce |  |  |

## Scan
- Algorithm used (Hillis-Steele / Blelloch):
- Work complexity vs step complexity:

## Histogram: naive atomics vs privatized
| Version | Time (ms) | notes |
|---|---|---|
| global atomics |  | contention on few bins |
| privatized (shared) |  |  |

## Mental model check
- "What is each lane doing?" — can I reason at warp granularity now?
