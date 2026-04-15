# simd-transformer-kernels

Hand-vectorized SIMD kernels for the compute core of a neural-network linear
layer (`y = x @ W.T + b`), written from scratch in C++ using ARM NEON
intrinsics on Apple Silicon.

**Status:** in progress. Results table below will be populated at the end of
the implementation session.

## Goals

- Build architectural intuition for low-level numerical code: register
  blocking, arithmetic intensity, FMA pipeline utilization.
- Beat a non-auto-vectorized scalar baseline by ≥5× on a 512×512×512 GEMM.
- Match numpy FP32 output to 1e-5 relative error.

See `docs/superpowers/specs/2026-04-18-simd-linear-layer-design.md` for the
full design.

## Build

```bash
cmake -B build
cmake --build build
ctest --test-dir build
./build/bench_main
```

## Results

*(populated by Task 13)*
