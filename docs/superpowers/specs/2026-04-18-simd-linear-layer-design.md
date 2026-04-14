# SIMD-Accelerated Linear Layer on Apple Silicon — Design

**Date:** 2026-04-18
**Author:** Evan Takahashi (with teaching collaboration)
**Status:** Approved, ready for implementation plan

---

## 1. Project overview

Build a hand-written, SIMD-optimized matrix-multiplication kernel that implements the compute core of a neural-network linear layer (`y = x @ W.T + b`) on a single CPU core. Compare against a non-vectorized scalar reference across several transformer-relevant problem shapes.

This is a **learning project**. The artifact (GitHub repo `simd-transformer-kernels`) is secondary; the primary goal is building architectural intuition for low-level numerical code — register blocking, cache-aware data flow, FMA pipeline utilization, measurement discipline — through hands-on implementation and benchmark-driven iteration.

### Learning goals (what "done" means conceptually)

By the end of implementation, the author should be able to:

1. Explain, without notes, why register blocking transforms a memory-bandwidth-bound GEMM into a compute-bound one, including the arithmetic-intensity arithmetic.
2. Read and write NEON intrinsics (`vld1q_f32`, `vfmaq_n_f32`, `vaddvq_f32`) fluently enough to sketch a GEMV kernel on a whiteboard.
3. Calculate theoretical peak FLOPs for a given CPU core and reason about achieved efficiency.
4. Articulate the CPU analogues of GPU concepts they already know (e.g., register blocking ↔ shared-memory tiling, FMA unrolling ↔ ILP/warp-level parallelism).
5. Design a benchmark harness that doesn't lie — warmup, statistical stability, anti-auto-vectorization of baselines, frequency-scaling awareness.

---

## 2. Hardware target and constraints

**Target platform:** Apple M3 Pro (AArch64 / ARMv8.6-A).

**SIMD ISA:** ARM NEON, 128-bit (4 × FP32 lanes per vector register, 32 architectural vector registers).

**Explicitly not targeted:**
- AVX-512 or any x86 SIMD (not present on this hardware).
- SVE / SVE2 (Neoverse/Graviton extensions, not on Apple Silicon).
- Apple's AMX matrix coprocessor (undocumented; accessible only via Accelerate).

**Why single-ISA:** the conceptual payoff (register blocking, arithmetic intensity, pipeline utilization) is ISA-independent. A follow-up session can port to AVX2/AVX-512 on x86 hardware using the same kernel structure.

**Theoretical single-core peak:**
```
4 lanes × 2 FMA pipes × 2 FLOPs/FMA × ~3.8 GHz ≈ 61 GFLOPs (FP32)
```

**Target efficiency:** 40-60% of peak on the register-blocked kernel for a 512×512×512 GEMM (i.e., 25-37 GFLOPs). Below that indicates a correctness or tuning issue; above that likely indicates accidental AMX routing or a shape fitting entirely in L1.

---

## 3. Scope

### In scope for this session

- **GEMV** (matrix × vector) kernel: scalar reference + NEON implementation.
- **GEMM** (matrix × matrix) kernel: scalar reference, naive NEON, register-blocked NEON (4×16 tile), K-unrolled register-blocked NEON.
- FP32 only.
- Single-threaded, single-core.
- Edge handling for non-multiple-of-tile problem dimensions.
- Benchmarks across four problem regimes (tiny, MLP-ish, square, long-K).
- Correctness verification against numpy-generated fixtures.
- Recruiter-facing README with peak analysis and results table.

### Explicitly out of scope (intentional deferrals)

| Deferred | Reason |
|----------|--------|
| Cache blocking / packing | Another half-day of work; register blocking gets us most of the speedup for tested shapes. |
| FP16 path | Dtype axis adds complexity disproportionate to learning value for a first session. |
| Fused bias + activation (GELU/ReLU) | Elementwise, trivial once GEMM is tight; save for follow-up. |
| Multi-threading | Separate problem (load balancing, false sharing, OpenMP integration). Single-core must be tight first. |
| x86/AVX port | Follow-up session on x86 hardware. |
| Python bindings (ctypes / PyBind) | Pure C++ bench + tests are sufficient for the learning goal. |
| Fuzz / property testing | Overkill for a single-function API. |

### Success criteria

1. Register-blocked kernel beats scalar reference by ≥5× on the 512×512×512 benchmark.
2. All kernels match numpy reference to relative error ≤ 1e-5 across all test shapes.
3. Edge-shape tests pass (non-multiple-of-tile dimensions).
4. README contains a results table with GFLOPs, speedup, and % of peak for each kernel × shape pair.
5. Commit history is clean, atomic, and builds at every commit.

---

## 4. Repository architecture

```
simd-transformer-kernels/
├── CMakeLists.txt
├── README.md
├── include/skt/
│   ├── gemv.hpp
│   ├── gemm.hpp
│   └── common.hpp           # aligned_alloc helpers, f32 typedef, QoS pinning helper
├── src/
│   ├── gemv_scalar.cpp       # -O2 -fno-tree-vectorize (baseline)
│   ├── gemv_neon.cpp         # NEON with horizontal reduction
│   ├── gemm_scalar.cpp       # -O2 -fno-tree-vectorize (baseline)
│   ├── gemm_neon_naive.cpp   # vectorize-K-only
│   ├── gemm_neon_4x16.cpp    # register-blocked, 4×16 tile
│   └── gemm_neon_4x16_unrolled.cpp  # +K-unrolled
├── bench/
│   └── bench_main.cpp        # google-benchmark entry point
├── tests/
│   ├── test_correctness.cpp
│   └── fixtures/             # binary blobs from gen_fixtures.py
├── scripts/
│   └── gen_fixtures.py       # numpy + fixed seed → *.bin
└── docs/superpowers/specs/
    └── 2026-04-18-simd-linear-layer-design.md   # this file
```

### Architectural rationale

- **One file per kernel variant.** Enables direct diffing between variants (e.g., register-blocked vs K-unrolled) and cleanly separates translation units for per-file compiler flags. Avoids `#ifdef` soup.
- **Separate translation units for scalar baselines** so they can be compiled with `-O2 -fno-tree-vectorize` without affecting SIMD kernels. Without this, the "× vs scalar" speedup number is dishonest — it would be "× vs whatever clang auto-vectorized," not "× vs scalar."
- **Fixtures checked into git as binary blobs.** Reproducible across machines; no Python dependency at test time.
- **No Python runtime dependencies** for building or testing. Python (numpy) used only once, offline, to generate fixtures.

### Build configuration

- **Language:** C++17.
- **Compiler:** clang++ (Apple default).
- **Flags (release/bench):** `-O3 -march=native -ffast-math -funroll-loops`.
- **Flags (scalar baselines):** `-O2 -fno-tree-vectorize` (set per-target via CMake).
- **Flags (debug):** `-O0 -g -fsanitize=address,undefined`.
- **Build system:** CMake ≥ 3.20, using `FetchContent` for google-benchmark and GoogleTest.

---

## 5. Kernel design

### 5.1 NEON primitives used

```c
float32x4_t vld1q_f32(const float* p);             // load 4 floats
void        vst1q_f32(float* p, float32x4_t v);    // store 4 floats
float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b);  // acc += a*b (lanewise)
float32x4_t vfmaq_n_f32(float32x4_t acc, float32x4_t b, float s);      // acc += b*s (scalar broadcast)
float       vaddvq_f32(float32x4_t v);             // horizontal sum of 4 lanes
```

### 5.2 GEMV design

For `y = A @ x`, A of shape (M, K), x of shape (K):

Process one output element at a time. For each row `i`:
- Initialize an accumulator `float32x4_t acc = {0,0,0,0}`.
- Inner loop over K in steps of 4: load 4 floats of `A[i, k:k+4]` and 4 floats of `x[k:k+4]`, FMA into `acc`.
- After the loop: horizontal-sum `acc` with `vaddvq_f32` to produce the scalar `y[i]`.
- Handle K-tail (K % 4 ≠ 0) with a scalar epilogue.

**Expected speedup:** ~3-4× over scalar reference.

### 5.3 GEMM design — the 4×16 register-blocked kernel

For `C = A @ B`, A of shape (M, K), B of shape (K, N), all row-major.

#### Register allocation

Hold a 4-row × 16-column tile of C in 16 NEON registers simultaneously. Layout within registers:

```
Tile of C, 4 rows × 16 cols (64 floats):

              cols 0..3       cols 4..7       cols 8..11     cols 12..15
  row 0:     ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
             │   C0_0   │ │   C0_1   │ │   C0_2   │ │   C0_3   │   (row 0: 4 regs)
             └──────────┘ └──────────┘ └──────────┘ └──────────┘
  row 1:     ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
             │   C1_0   │ │   C1_1   │ │   C1_2   │ │   C1_3   │   (row 1: 4 regs)
             └──────────┘ └──────────┘ └──────────┘ └──────────┘
  row 2:     ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
             │   C2_0   │ │   C2_1   │ │   C2_2   │ │   C2_3   │   (row 2: 4 regs)
             └──────────┘ └──────────┘ └──────────┘ └──────────┘
  row 3:     ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
             │   C3_0   │ │   C3_1   │ │   C3_2   │ │   C3_3   │   (row 3: 4 regs)
             └──────────┘ └──────────┘ └──────────┘ └──────────┘

Each Ci_j is one 128-bit NEON register holding 4 FP32 values.
Total: 16 C-registers + ~5 working registers = ~21 / 32 — comfortable.
```

#### Inner K-loop (one iteration)

```c
// Load 16 floats of B row k, cols [j_base .. j_base+15]:
float32x4_t b0 = vld1q_f32(&B[k*N + j_base + 0]);
float32x4_t b1 = vld1q_f32(&B[k*N + j_base + 4]);
float32x4_t b2 = vld1q_f32(&B[k*N + j_base + 8]);
float32x4_t b3 = vld1q_f32(&B[k*N + j_base + 12]);

// Row 0: broadcast A[i_base+0, k], 4 FMAs into C row 0:
float a0 = A[(i_base + 0)*K + k];
C0_0 = vfmaq_n_f32(C0_0, b0, a0);
C0_1 = vfmaq_n_f32(C0_1, b1, a0);
C0_2 = vfmaq_n_f32(C0_2, b2, a0);
C0_3 = vfmaq_n_f32(C0_3, b3, a0);

// Rows 1, 2, 3: same pattern with a1, a2, a3.
// (16 vector FMAs total per K-iteration = 64 scalar FMAs = 128 FLOPs.)
```

After the K loop completes: store the 16 accumulators back to `C[i_base..i_base+3, j_base..j_base+15]`.

#### Arithmetic intensity analysis

| Kernel | FLOPs per tile | Bytes loaded per tile | AI (FLOP/byte) |
|--------|----------------|----------------------|----------------|
| Naïve NEON GEMM | 128·K | 512·K | 0.25 |
| Register-blocked 4×16 | 128·K | 80·K | 1.60 |

Register blocking amplifies AI by 6.4×, which is the source of the speedup: a bandwidth-bound computation becomes compute-bound.

#### Edge handling

The tile kernel assumes `M % 4 == 0` and `N % 16 == 0`. Outer wrapper handles the non-conforming remainder:
- Full 4×16 tiles across the "main body" of C.
- Trailing rows (M % 4 leftover) handled by a scalar fallback.
- Trailing columns (N % 16 leftover) handled by a narrower tile or scalar fallback.

### 5.4 GEMM kernel 4 — K-unrolled variant

Same 4×16 tile. The 16 C-accumulators in the tile already provide instruction-level parallelism (they are mutually independent FMA targets). The K-unrolling doesn't create additional accumulators — it expands the scheduler's visible instruction window by inlining 4 consecutive K-iterations' worth of FMAs between loop back-edges. This lets the out-of-order core keep more of those already-independent FMAs simultaneously in flight, mitigating FMA latency stalls (M3 Pro FMA: ~4 cycles latency, 1/cycle throughput per pipe).

Implementation: unroll K by 4 manually (not via `#pragma unroll`), preload 4 consecutive B-rows' worth of data at the top of each unrolled group, then emit the 4×(4 rows × 4 B-regs) = 64 vector FMAs as a straight-line block.

**Expected marginal gain:** +15-25% over kernel 3.

### 5.5 Memory alignment and pointer hygiene

- All buffers allocated via `aligned_alloc(64, size)` (cache-line aligned).
- Kernel function parameters marked `__restrict__` to signal non-aliasing to clang.
- No dynamic allocation inside any kernel.
- No function calls inside any kernel's inner loop.

---

## 6. Benchmark methodology

### 6.1 Metrics reported

Per kernel × shape combination:
1. **GFLOPs/sec** — `2·M·N·K / elapsed_seconds / 1e9`.
2. **Speedup vs scalar** — `scalar_time / kernel_time`.
3. **% of theoretical peak** — `GFLOPs / 61`.

Both absolute (GFLOPs, %-of-peak) and relative (speedup) metrics are required. Speedup without a peak comparison can mask a pathologically slow baseline; %-of-peak without speedup hides the staircase shape of the optimizations.

### 6.2 Problem-shape sweep

| Nickname | (M, N, K) | Regime | What it exercises |
|----------|-----------|--------|-------------------|
| Tiny | 1 × 64 × 64 | Fits in L1 | FMA throughput + loop overhead |
| MLP-ish | 32 × 3072 × 768 | GPT-2 small MLP up-projection | Realistic transformer shape; spills out of L2 |
| Square | 512 × 512 × 512 | Compute-bound reference | Clean "is my kernel tight" benchmark |
| Long-K | 64 × 64 × 4096 | Tall-skinny | Stresses K loop, exposes FMA-latency stalls |

### 6.3 Harness

**Tool:** google-benchmark (via CMake `FetchContent`).

**Handles automatically:** warmup (first iteration discarded), auto-tuned iteration count (target 100ms-1s runtime per benchmark), statistical stability (median across N repetitions), per-iteration timing.

**Per-run setup (outside the timed region):** aligned allocation of A, B, C buffers; fill with `std::mt19937` at fixed seed; zero C between repetitions.

### 6.4 Platform-specific pitfalls and mitigations

| Pitfall | Mitigation |
|---------|-----------|
| macOS scheduler may migrate thread to E-core mid-run | Set `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)` as hint toward P-core |
| Thermal throttling on sustained load | Run benchmarks in short bursts; report median not max |
| `-ffast-math` reassociation changes output bits | Use relative-error tolerance ≤ 1e-5, not bit-exact comparison |
| Auto-vectorized scalar baseline invalidates speedup | Compile scalar TUs with `-O2 -fno-tree-vectorize` |
| Benchmark memory footprint fitting in L1 by accident | Include at least one shape (MLP-ish) whose total data exceeds L2 |

### 6.5 Results reporting

Single markdown table per shape in README. Example target:

```
Shape: 512 × 512 × 512 (Square)
                    GFLOPs/s    vs scalar    % of peak
scalar               1.2         1.0x          2%
neon_naive           3.8         3.2x          6%
neon_4x16           28.5        23.8x         47%
neon_4x16_unrolled  34.2        28.5x         56%
```

---

## 7. Correctness testing

### 7.1 Strategy

**Layer 1 — fixture-based comparison (primary):**
A Python script `scripts/gen_fixtures.py` pre-generates four `(A, B, C_reference)` tuples (one per benchmark shape) using numpy with a fixed seed. Outputs are written as binary blobs under `tests/fixtures/` and committed to the repo. `test_correctness.cpp` loads the fixtures, runs each kernel, and verifies `max(|C - C_reference|) / max(|C_reference|) ≤ 1e-5`.

**Layer 2 — edge-shape tests:**
Non-multiple-of-tile dimensions (`M=5, N=17, K=7` and similar) to exercise the edge handler in register-blocked kernels.

**Layer 3 — sanity tests:**
Zero inputs → zero output. Identity matrix → passthrough. Cheap, catches gross pointer bugs.

### 7.2 Why numpy fixtures, not just scalar reference

The scalar reference and NEON kernel may share a pointer-arithmetic or loop-bounds bug. Comparing only the two produces false confidence. Numpy is an independent authority.

### 7.3 Tolerance rationale

`1e-5` relative error accommodates:
- FMA fusion (`a*b + c` as single instruction) producing higher precision than the scalar `(a*b) + c`.
- Summation-order differences due to `-ffast-math` reassociation.
- Lane-parallel accumulation changing roundoff pattern.

Typical observed error on well-formed kernels: 1e-6 to 1e-7.

---

## 8. Milestones and commit plan

~13 commits, ~5-6 hours total, each commit producing a green build.

### Phase 1 — Scaffold (30 min, 3 commits)

1. `chore: init CMake project + .gitignore + README stub`
2. `build: wire in google-benchmark and gtest via FetchContent`
3. `feat: aligned_alloc helper + common types in include/skt/common.hpp`

### Phase 2 — Correctness infrastructure (45 min, 2 commits)

4. `feat: scalar GEMV and GEMM reference kernels`
5. `test: add numpy fixture generator + fixture-based correctness tests`

### Phase 3 — GEMV (60 min, 2 commits)

6. `feat: NEON GEMV with 4-lane dot product and horizontal reduction`
7. `bench: add GEMV benchmarks (scalar vs NEON, multiple shapes)`

### Phase 4 — GEMM progression (2.5-3 hr, 5 commits)

8. `feat: naive NEON GEMM (vectorize K only)`
9. `bench: add GEMM benchmarks across all shapes`
10. `feat: register-blocked NEON GEMM 4×16 tile (main body only)`
11. `feat: edge handler for non-multiple-of-tile dimensions`
12. `perf: explicit K-unrolling to expose FMA pipeline parallelism`

### Phase 5 — Polish (30-45 min, 2-3 commits)

13. `docs: README with results table, peak analysis, what I learned`
14. `docs: design + methodology spec` (this document)
15. *(optional)* `ci: GitHub Actions workflow running tests on macos-latest`

### Commit-message convention

Conventional Commits (`<type>: <imperative description>`), ≤72 chars header. Body (optional) explains rationale and measured performance outcome, e.g.:

```
perf: explicit K-unrolling to expose FMA pipeline parallelism

Unroll inner K loop by 4 with independent accumulator sets. M3 Pro FMA
latency is ~4 cycles, throughput 1/cycle; single-accumulator loops stall
on latency. Unrolling exposes enough ILP for the OoO scheduler to keep
the pipes full.

512x512x512 GEMM: 28.5 → 34.2 GFLOPs (+20%).
```

---

## 9. Pedagogy notes (for implementation phase)

**Mode:** Annotated walkthrough. The implementer (teacher) writes each kernel with inline comments explaining every intrinsic choice, loop-bound decision, and blocking rationale. The learner reads, runs, tweaks parameters (tile size, unroll factor, problem shape), and observes performance consequences firsthand.

**Required checkpoints:**
- After Phase 2: learner runs `./bench_main` and `./tests_main`, sees all-green.
- After Phase 3 (GEMV): learner predicts speedup on MLP shape *before* running; compares to measured.
- After commit #10 (register-blocked GEMM): learner inspects compiler output (`clang++ -S`) for register spills in the inner loop; confirms none.
- After Phase 4 (all GEMM kernels): learner fills in the README results table from their own bench run.

---

## 10. Open questions / future work

- **x86 port** — AVX2 and AVX-512 variants using the same tile structure. Good follow-up session on Zen 4 / AVX-512 hardware.
- **Fused activations** — bias-add + GELU as epilogue in the register-blocked kernel. Direct extension.
- **Cache blocking** — outer-loop tiling over M/N/K blocks sized to L1/L2. Necessary for shapes where K >> cache.
- **FP16 path** — ARMv8.2-A FP16 native FMA (`vfmaq_f16`), ~2× throughput. Separate session due to dtype complexity.
- **Integration with PyTorch** — expose via `torch.utils.cpp_extension` or a custom op. Enables benchmarking against `torch.nn.Linear` directly and using the kernel in an actual model (ARENA-style interpretability experiments are a natural target — many small forward passes dominate by Python overhead).
