# Week 4 — Profiling deep-dive + roofline thinking

No new algorithm this week. Instead: learn to *read* the profiler and optimize your
existing Week 2–3 kernels with data, not guesswork. This is the core Level 2 skill —
for any kernel, classify it compute- vs memory-bound and name the top bottleneck.

## Concepts
- **Roofline model**: performance = min(peak FLOPs, bandwidth × arithmetic intensity)
- **Arithmetic intensity** = FLOPs / bytes moved. Low AI -> memory-bound, high AI -> compute-bound.
- **Occupancy**: active warps per SM vs max; limited by registers, shared mem, block size
- Reading `ncu`: "GPU Speed of Light", "Memory Workload Analysis", "Occupancy" sections

## Tasks
1. Find your GB10's peak numbers (see `device_query.cu`): peak FP32 GFLOP/s and peak HBM GB/s.
2. Profile Week 2 transpose and Week 3 matmul with `ncu --set full`.
3. For each: compute arithmetic intensity by hand, predict bound, confirm against the profile.
4. Optimize: try different block sizes, more work per thread, fewer registers. Record before/after.

## ncu sections to actually look at
- **GPU Speed of Light**: the headline "% of peak compute" and "% of peak memory" — tells you the bound immediately
- **Occupancy**: achieved vs theoretical; if low, why (registers? shared mem? block size?)
- **Memory Workload Analysis**: DRAM throughput, L2 hit rate, coalescing efficiency

## Done when
- [ ] You know GB10's peak FP32 and peak HBM bandwidth
- [ ] For transpose AND matmul you can state compute- vs memory-bound from the profile
- [ ] You improved at least one kernel and explained the win with profiler numbers

## Read
NVIDIA roofline / "Speed of Light" docs · GPU MODE profiling lecture · ncu user guide (skim).
