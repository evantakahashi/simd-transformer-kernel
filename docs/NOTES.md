# Learning Notes — SIMD Transformer Kernels

Topic-organized reference for concepts covered while building this project.
Re-read between sessions. Updated as we go.

---

## 1. Vocabulary (the words that matter)

| Term | Meaning |
|------|---------|
| **Kernel** | In HPC: just a tight, optimized inner-loop function. Not OS kernel. |
| **SIMD** | Single Instruction, Multiple Data. One instruction operates on N values in parallel. |
| **NEON** | ARM's SIMD instruction set. 128-bit wide on Apple Silicon. |
| **Lane** | One slot inside a vector register. A NEON register has 4 FP32 lanes. |
| **Register** | On-chip storage. A scalar float register holds 1 float; a NEON register holds 4. |
| **Execution unit** | Specialized silicon inside a core (integer ALU, FMA unit, load/store unit, etc.). |
| **FMA** | Fused Multiply-Add. `acc + a * b` as one instruction with one rounding step. |
| **Intrinsic** | A C function that maps 1:1 to a CPU instruction. `vfmaq_f32` → one `fmla` instruction. |
| **Horizontal reduction** | Collapsing N vector lanes into 1 scalar (sum, max, etc.). |
| **Arithmetic intensity (AI)** | FLOPs ÷ bytes loaded. Higher = more compute-bound, less memory-bound. |

---

## 2. CPU hierarchy — know these four levels

```
Chip  >  Core  >  Execution unit  >  Lane
```

- **Chip**: the whole silicon package (e.g., Apple M3 Pro).
- **Core**: one independent thread-runner. M3 Pro has 12 (6 P + 6 E).
- **Execution unit**: specialized silicon inside one core. A core has many (integer ALUs, FMA units, load/store units, branch units…). Multiple can fire per cycle (superscalar).
- **Lane**: one of 4 parallel slots inside a 128-bit vector execution unit.

### Three types of parallelism (often confused)

| Kind | Granularity | Controlled by |
|------|-------------|---------------|
| Multi-core | Whole cores, different threads | You, via `pthread` / `std::thread` |
| Superscalar | Multiple instructions per cycle, one core | CPU's out-of-order scheduler (invisible) |
| **SIMD / vector** | Multiple lanes within one instruction | **You, via intrinsics** |

This project is pure SIMD — single thread, single core, activating vector lanes.

---

## 3. NEON register file

- **32 architectural vector registers**: `v0..v31` (aliased as `q0..q31` when viewed as 128-bit quads).
- Each register is **128 bits wide**.
- When treated as FP32: **4 lanes × 32 bits = 128 bits**. The type is `float32x4_t`.
- When treated as FP16: 8 lanes × 16 bits. When int8: 16 lanes × 8 bits. **Lane count = 128 / element size**.

---

## 4. Intrinsic naming convention

```
  v   <op>   q    [_n | _lane]   _<type>
  │    │    │           │            │
  │    │    │           │            └── element type: f32, f16, s32, u8, ...
  │    │    │           └── optional: _n = scalar broadcast arg
  │    │    │                          _lane = indexed lane arg
  │    │    └── q = quad register (128-bit). Without q = 64-bit (half-width).
  │    └── the operation: dup, ld1, fma, add, addv, mul, st1, ...
  └── every NEON intrinsic starts with v (for "vector")
```

Decode example: `vfmaq_f32` = vector + fma + quad-register + FP32.

---

## 5. The 4 intrinsics used in GEMV (quick reference)

```c
// Broadcast: fill all 4 lanes with the same scalar.
float32x4_t vdupq_n_f32(float v);
// Use: init accumulator to zero — `float32x4_t acc = vdupq_n_f32(0.0f);`

// Load: 4 contiguous FP32s from memory.
float32x4_t vld1q_f32(const float* ptr);
// Requires contiguous memory. Strided access needs a manual gather.

// Fused multiply-add, lanewise: acc[i] = acc[i] + a[i] * b[i]  for i=0..3
float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b);
// Returns NEW value. Must be assigned back: `acc = vfmaq_f32(acc, a, b);`

// Horizontal sum: v[0] + v[1] + v[2] + v[3] → one scalar.
float vaddvq_f32(float32x4_t v);
// Use ONCE at end of reduction, not inside the hot loop.
```

---

## 6. Why SIMD is fast — the real mental model

> **SIMD isn't about issuing fewer instructions. It's about each instruction doing more actual arithmetic, using physical hardware that would otherwise sit unused.**

- Scalar FMA: activates 1 lane worth of the FMA unit (3 others idle).
- Vector FMA: activates all 4 lanes simultaneously.
- Fewer instructions is a *consequence* of packing 4 operations into one, not the cause of speedup.

This also explains: why AVX-512 (16 lanes) beats AVX2 (8 lanes), why GPUs beat CPUs for big matmul (thousands of lanes), why `-O3 auto-vectorize` doesn't give 4× on chips that lack vector units.

---

## 7. GEMV kernel pattern (the reusable template)

This pattern works for any SIMD reduction (dot product, norm, variance, softmax denominator, etc.):

```
for each output element:
    acc = <4-lane zero register>              # one accumulator per output
    
    for k in 0..K step 4:                      # vector inner loop
        a_vec = vld1q_f32(A pointer at k)
        b_vec = vld1q_f32(other pointer at k)
        acc = vfmaq_f32(acc, a_vec, b_vec)    # 4 FMAs in one instruction
    
    sum = vaddvq_f32(acc)                     # collapse 4 lanes to 1 scalar
    
    for k in K4..K:                           # K % 4 tail, scalar
        sum += A[k] * B[k]
    
    write sum to output
```

**Key idea:** the 4-lane accumulator holds **4 independent partial sums** during the inner loop. You only collapse them to a scalar **once**, after the inner loop. Collapsing inside the loop destroys the parallelism.

### The `K & ~3` idiom

`~3` in binary is `...11111100`. AND with K clears the bottom 2 bits → rounds K *down* to the nearest multiple of 4. So `int K4 = K & ~3;` gives the largest multiple of 4 ≤ K. Vector loop goes `k < K4`; scalar tail picks up `K4..K`.

---

## 8. GEMM vs GEMV — what changes

| | GEMV | GEMM |
|---|------|------|
| Shape | `y = A·x` | `C = A·B` |
| Outputs | M scalars (vector) | M × N scalars (matrix) |
| Outer loops | 1 (over rows i) | 2 (over rows i, cols j) |
| Per-output work | K-length dot product | K-length dot product |
| Inner atom | lanewise FMA | lanewise FMA — **same** |

### The mental shortcut

> **GEMM is just GEMV repeated N times, once per column of B.**
> Column j of C = A · B[:, j]. If you stacked N GEMVs side by side you'd get GEMM.

The GEMM kernel fuses them into one loop nest instead of calling GEMV N times, but the math is identical.

### What carries over from GEMV (unchanged)

- 4-lane accumulator init
- `vld1q_f32` on A row (contiguous)
- `vfmaq_f32` lanewise
- `vaddvq_f32` horizontal sum once per output
- Scalar K%4 tail

### What's new in GEMM

- An outer `for j` loop over columns of B (= columns of C)
- **The gather** (see below): column j of B is strided in memory, so we can't vector-load it directly

### The B-layout problem (naive NEON GEMM)

A is row-major → `A[i, k..k+3]` is **4 contiguous floats** → `vld1q_f32` works directly.

B is row-major → `B[k..k+3, j]` is **strided by N floats** → NOT contiguous → `vld1q_f32` cannot load it directly.

**Fix (the "gather" trick):** manually copy the 4 strided values into a stack array, then vector-load from the stack:
```c
f32 b_scratch[4] = { B[k*N+j], B[(k+1)*N+j], B[(k+2)*N+j], B[(k+3)*N+j] };
float32x4_t b_vec = vld1q_f32(b_scratch);
```
This is **wasteful** — 4 scalar loads + 1 vector load just to get 4 values into a register. It's why the naive kernel only gets ~2-3× speedup. Register blocking (Task 10) eliminates this by picking a layout where B accesses ARE contiguous.

---

## 9. Arithmetic intensity — why register blocking matters

AI = FLOPs ÷ bytes loaded from memory.

| Kernel | AI |
|--------|-----|
| Naive NEON GEMM (one output at a time) | ~0.25 FLOP/byte |
| Register-blocked 4×16 GEMM | ~1.6 FLOP/byte |

The 6.4× AI improvement is why register blocking wins: a memory-bound computation becomes compute-bound. Similar to CUDA shared-memory tiling — same idea, different hardware.

---

## 10. M3 Pro peak FLOPs (for % of peak calculations)

```
Peak = lanes/reg × FMA units × FLOPs/FMA × clock
     ≈ 4 × 2 × 2 × 3.8 GHz
     ≈ 61 GFLOPs/sec        (single P-core, FP32)
```

Realistic GEMM kernels hit 40-60% of peak. GEMV is memory-bound and tops out much lower (~20-40%). If you measure way above peak, you're likely accidentally routing through Apple AMX or fitting in L1.

---

## 11. Gotchas (easy to forget, painful to debug)

### Top 3 first-kernel bugs

1. **Loop-counter mix-up**: writing `++i` instead of `k += 4` in the inner loop. Outer and inner counter names blur when you're focused on intrinsics.
2. **Discarded FMA result**: writing `vfmaq_f32(acc, a, b);` instead of `acc = vfmaq_f32(acc, a, b);`. Intrinsics return new values; they do not mutate arguments. Missing the assignment = zero output, no compile error.
3. **Wrong intrinsic variant**: `vfmaq_f32` takes 3 vectors; `vfmaq_n_f32` takes 2 vectors + 1 scalar. Different shapes, same prefix. Read the signature.

### Other pitfalls

- **Horizontal sum inside the loop** instead of once after → destroys lane parallelism, kernel becomes no better than scalar.
- **`char lanes of 4`** vocabulary — it's a *register with 4 lanes*, not "a lane of 4." Lanes are slots; you don't store "into a lane" as a unit.
- **Forgetting the K-tail** scalar epilogue. With test fixtures at K=64 and K=768 (both multiples of 4) you can accidentally pass tests without it — until a caller uses K=7.
- **Auto-vectorized scalar baseline** makes speedup numbers dishonest. Scalar reference kernels must be compiled with `-O2 -fno-tree-vectorize -fno-slp-vectorize`.

### Verifying the baseline really is scalar

```bash
clang++ -O2 -fno-tree-vectorize -fno-slp-vectorize -std=c++17 \
    -Iinclude -S -o - src/gemm_scalar.cpp | grep -E "fmadd|fmla" | head -5
```

- `fmadd s1, s0, s1, s2` ← scalar (s registers) ✓
- `fmla v0.4s, v1.4s, v2.4s` ← vector — baseline got auto-vectorized, fix flags

---

## 12. Measurement discipline (why google-benchmark matters)

- **Auto-tuned iterations**: each benchmark runs enough times to make timer noise irrelevant (~100ms-1s).
- **Warmup discarded**: first iteration is always cold-cache, cold-branch-predictor; it's excluded.
- **Statistical stability**: median of N repetitions, not the fastest or slowest.
- **QoS hint**: `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)` biases macOS scheduler toward a P-core (no hard affinity on macOS).
- **`-ffast-math`** lets the compiler reorder FMAs, which changes output bits — hence 1e-5 relative-error tolerance in correctness tests, not bit-exact comparison.

---

## 13. Current GEMV benchmark results (as of Task 7)

Measured on M3 Pro, single P-core:

| Shape | Scalar GFLOPs | NEON GFLOPs | Speedup | % of ~61 GF peak |
|-------|---------------|-------------|---------|------------------|
| 1 × 64 | 4.3 | 22.6 | **5.3×** | 37% |
| 32 × 768 (MLP) | 2.4 | 13.7 | **5.8×** | 22% |
| 1 × 4096 | 2.2 | 9.3 | **4.3×** | 15% |

Speedup is slightly better than "theoretical 4×" on some shapes because scalar code has overhead SIMD bypasses (extra loads, branch overhead). MLP-row shape wins because horizontal-sum cost amortizes across 32 rows.

---

## 14. Connection to CUDA / GPU (since it comes up)

| CPU SIMD concept | CUDA analog |
|------------------|-------------|
| Lane | Thread within a warp |
| 4-lane SIMD instruction | 32-thread warp instruction (SIMT) |
| Register blocking | Shared-memory tiling |
| Horizontal reduction (`vaddvq_f32`) | Warp shuffle reduction |
| Multiple FMA units per core | Multiple warp schedulers per SM |
| Arithmetic intensity | Arithmetic intensity (same concept) |
| Single cache hierarchy, hand-tuned | Multi-level memory (global → shared → register), hand-tuned |

The *intuitions* transfer. The *hardware expression* differs. A fast CPU kernel author and a fast GPU kernel author think about the same problems (reuse, parallelism, latency hiding), just against different silicon.
