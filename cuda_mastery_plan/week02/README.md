# Week 2 — 2D indexing + memory coalescing

**The most important performance concept in the whole plan.** A GPU reads memory
in big chunks (a warp of 32 threads issues one combined transaction *if* they
touch consecutive addresses). "Coalesced" = consecutive threads touch consecutive
memory = full bandwidth. "Uncoalesced" = strided/scattered = many wasted
transactions = several× slower. Same math, wildly different speed.

## Concepts
- 2D grids/blocks: `blockIdx.{x,y}`, `threadIdx.{x,y}`, mapping to (row, col)
- Row-major layout: element (r,c) lives at `r * width + c`
- **Coalescing**: consecutive `threadIdx.x` should map to consecutive memory
- Why `threadIdx.x` is the "fast" dimension (it varies within a warp)
- Shared-memory tiles to turn an uncoalesced access into a coalesced one
- Bank conflicts (and the classic `+1` padding trick)

## Kernels to write (`transpose.cu`)
1. `transpose_naive` — read coalesced, **write strided** (uncoalesced). The slow baseline.
2. `transpose_tiled` — stage a tile in `__shared__`, so BOTH read and write are coalesced.
3. (stretch) add `+1` padding to the shared tile to kill bank conflicts; measure the gain.

## Profile
`ncu ./transpose` — compare achieved DRAM throughput (GB/s) of naive vs tiled.
The naive version will show low % of peak bandwidth; tiled should be much higher.

## Done when
- [ ] Both versions produce a correct transpose (checked vs CPU reference)
- [ ] You can show, with numbers, that naive is slow because of **uncoalesced writes**
- [ ] Tiled is clearly faster; you can explain why shared memory fixes the access pattern
- [ ] (stretch) You measured the bank-conflict padding improvement

## Read
PMPP ch.3–4 · GPU MODE memory-coalescing lecture · NVIDIA "An Efficient Matrix Transpose" blog.
