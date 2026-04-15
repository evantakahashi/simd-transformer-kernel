# SIMD-Accelerated Linear Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a hand-vectorized GEMV + GEMM kernel suite on Apple M3 Pro using ARM NEON 128-bit SIMD, delivering ≥5× speedup over a non-auto-vectorized scalar baseline on a 512×512×512 GEMM, verified correct to 1e-5 relative error against numpy.

**Architecture:** Five-stage kernel staircase (scalar → NEON GEMV → naive NEON GEMM → register-blocked 4×16 GEMM → K-unrolled register-blocked GEMM), each in its own translation unit. Scalar baselines compiled with `-O2 -fno-tree-vectorize` to produce honest speedup numbers. Correctness verified via numpy-generated binary fixtures checked into git. Benchmarks via google-benchmark.

**Tech Stack:** C++17, clang++, CMake ≥3.20, google-benchmark, GoogleTest, ARM NEON intrinsics (`arm_neon.h`), Python 3 + numpy (fixture generation only).

**Spec reference:** `docs/superpowers/specs/2026-04-18-simd-linear-layer-design.md`

**Pedagogy:** Annotated walkthrough — each task has a "Teaching note" block explaining *why* the step matters conceptually. When executing, pause after benchmark-producing tasks (6, 7, 9, 10, 12) so the learner can run, observe, and predict before continuing.

---

## File Structure

```
simd-transformer-kernels/
├── CMakeLists.txt                                   [Task 1, 2, 4, 6, 8, 10, 12]
├── .gitignore                                       [Task 1]
├── README.md                                        [Task 1, 13]
├── include/skt/
│   ├── common.hpp                                   [Task 3]
│   ├── gemv.hpp                                     [Task 4, 6]
│   └── gemm.hpp                                     [Task 4, 8, 10, 11, 12]
├── src/
│   ├── gemv_scalar.cpp                              [Task 4]
│   ├── gemv_neon.cpp                                [Task 6]
│   ├── gemm_scalar.cpp                              [Task 4]
│   ├── gemm_neon_naive.cpp                          [Task 8]
│   ├── gemm_neon_4x16.cpp                           [Task 10, 11]
│   └── gemm_neon_4x16_unrolled.cpp                  [Task 12]
├── bench/
│   └── bench_main.cpp                               [Task 2, 7, 9]
├── tests/
│   ├── test_correctness.cpp                         [Task 5, 6, 8, 10, 11, 12]
│   └── fixtures/
│       ├── tiny.bin                                 [Task 5 — generated, checked in]
│       ├── mlp.bin                                  [Task 5]
│       ├── square.bin                               [Task 5]
│       └── long_k.bin                               [Task 5]
├── scripts/
│   └── gen_fixtures.py                              [Task 5]
└── docs/superpowers/
    ├── specs/2026-04-18-simd-linear-layer-design.md [existing]
    └── plans/2026-04-18-simd-linear-layer.md        [this file]
```

### File responsibilities

- **`include/skt/common.hpp`** — types (`f32`), aligned-allocation helpers, QoS hint for P-core pinning, a tiny `span`-like view over raw buffers.
- **`include/skt/gemv.hpp`** / **`gemm.hpp`** — public kernel declarations. Each kernel is a single free function with a `__restrict__`-qualified signature. Docstrings state row-major layout assumption.
- **`src/*_scalar.cpp`** — reference implementations, plain loops, compiled with `-O2 -fno-tree-vectorize`. Each is the "definition of correct" for its operation.
- **`src/*_neon*.cpp`** — NEON-intrinsic implementations. Compiled with full release flags.
- **`bench/bench_main.cpp`** — google-benchmark entry point. Registers one benchmark per (kernel × shape) pair.
- **`tests/test_correctness.cpp`** — GoogleTest entry point. Loads fixtures, runs each kernel, compares to reference within tolerance.
- **`scripts/gen_fixtures.py`** — one-shot Python script; numpy random with fixed seed; writes binary blobs to `tests/fixtures/`.

### Fixture binary format

Each `.bin` file is a sequence of little-endian FP32 values, no header:
```
[M_rows × K_cols of A]  [K_rows × N_cols of B]  [M_rows × N_cols of C_reference]
```
Dimensions (M, N, K) are encoded in the filename suffix (see Task 5); the loader knows them by name.

---

## Task 1: Project scaffold

**Spec commit:** #1 `chore: init CMake project + .gitignore + README stub`

**Files:**
- Create: `CMakeLists.txt`
- Create: `.gitignore`
- Create: `README.md`

**Teaching note:** A clean initial commit is a habit worth forming. Zero code, full structure. Future commits diff against something deliberate, not against whatever was in your dev directory.

- [ ] **Step 1: Write initial `CMakeLists.txt`**

Create `/Users/evantakahashi/simd-transformer-kernels/CMakeLists.txt`:
```cmake
cmake_minimum_required(VERSION 3.20)
project(simd_transformer_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Default release flags used by SIMD targets.
# Scalar baselines will override these (see Task 4) to disable auto-vectorization
# so that "× vs scalar" is a fair comparison.
set(SKT_RELEASE_FLAGS -O3 -march=native -ffast-math -funroll-loops)

# Sanity: this project is written for AArch64 + NEON. Refuse to build elsewhere
# for now so a silent wrong-arch build doesn't confuse the benchmark results.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    message(FATAL_ERROR
        "This project targets AArch64 NEON. Detected ${CMAKE_SYSTEM_PROCESSOR}. "
        "Port to x86 is planned as a follow-up (AVX2/AVX-512).")
endif()

message(STATUS "SKT: building for ${CMAKE_SYSTEM_PROCESSOR}")
```

- [ ] **Step 2: Write `.gitignore`**

Create `/Users/evantakahashi/simd-transformer-kernels/.gitignore`:
```
# Build artifacts
build/
_build/
cmake-build-*/

# IDE
.vscode/
.idea/
*.swp
.DS_Store

# Python (fixtures generator)
__pycache__/
*.pyc
.venv/
venv/

# Benchmark output (we commit results into README, not raw logs)
bench-results/
*.json
```

- [ ] **Step 3: Write `README.md` stub**

Create `/Users/evantakahashi/simd-transformer-kernels/README.md`:
```markdown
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
./build/bench/bench_main
```

## Results

*(TODO: populated by Task 13)*
```

- [ ] **Step 4: Verify files exist and git-add them**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
ls -la CMakeLists.txt .gitignore README.md
```
Expected: all three files present.

- [ ] **Step 5: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add CMakeLists.txt .gitignore README.md
git commit -m "chore: init CMake project + .gitignore + README stub"
```

---

## Task 2: Wire in google-benchmark and GoogleTest

**Spec commit:** #2 `build: wire in google-benchmark and gtest via FetchContent`

**Files:**
- Modify: `CMakeLists.txt`
- Create: `bench/bench_main.cpp` (empty stub)
- Create: `tests/test_correctness.cpp` (empty stub)

**Teaching note:** `FetchContent` pulls dependencies at configure time — simpler than system-installed deps, reproducible across machines, survives a fresh clone. The cost is ~30s on first configure as it clones the repos.

- [ ] **Step 1: Append FetchContent blocks to `CMakeLists.txt`**

Append to `/Users/evantakahashi/simd-transformer-kernels/CMakeLists.txt`:
```cmake

# ---- Dependencies via FetchContent ----
include(FetchContent)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    google_benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3
)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)

FetchContent_MakeAvailable(google_benchmark googletest)

enable_testing()

# ---- Stub targets (will gain real sources in later tasks) ----
add_executable(bench_main bench/bench_main.cpp)
target_link_libraries(bench_main PRIVATE benchmark::benchmark)
target_include_directories(bench_main PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_options(bench_main PRIVATE ${SKT_RELEASE_FLAGS})

add_executable(tests_main tests/test_correctness.cpp)
target_link_libraries(tests_main PRIVATE gtest gtest_main)
target_include_directories(tests_main PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_options(tests_main PRIVATE ${SKT_RELEASE_FLAGS})

add_test(NAME correctness COMMAND tests_main)
```

- [ ] **Step 2: Create empty `bench/bench_main.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/bench/bench_main.cpp`:
```cpp
// Google Benchmark entry point.
// Actual benchmarks are registered in later tasks (7, 9).
#include <benchmark/benchmark.h>

BENCHMARK_MAIN();
```

- [ ] **Step 3: Create empty `tests/test_correctness.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/tests/test_correctness.cpp`:
```cpp
// GoogleTest entry point.
// Actual tests are registered in later tasks (5+).
#include <gtest/gtest.h>

// At least one test so GoogleTest doesn't warn about "0 tests registered".
TEST(Sanity, CompilerWorks) {
    EXPECT_EQ(2 + 2, 4);
}
```

- [ ] **Step 4: Configure and build**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake -B build
cmake --build build -j
```
Expected: configuration succeeds (may take ~30s first time as it clones deps), both `bench_main` and `tests_main` executables built.

- [ ] **Step 5: Run the stubs**

Run:
```bash
./build/tests_main
./build/bench_main
```
Expected:
- `tests_main` → 1 test passes (`Sanity.CompilerWorks`)
- `bench_main` → "No benchmarks to run" (exits 0)

- [ ] **Step 6: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add CMakeLists.txt bench/bench_main.cpp tests/test_correctness.cpp
git commit -m "build: wire in google-benchmark and gtest via FetchContent"
```

---

## Task 3: Common types and aligned allocation

**Spec commit:** #3 `feat: aligned_alloc helper + common types in include/skt/common.hpp`

**Files:**
- Create: `include/skt/common.hpp`

**Teaching note:** NEON loads work on any 4-byte-aligned address, but cache-line alignment (64 bytes on Apple Silicon) keeps each load inside a single cache line and lets prefetchers stride cleanly. It also avoids split-line penalties. Little cost, real upside.

- [ ] **Step 1: Create `include/skt/common.hpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/include/skt/common.hpp`:
```cpp
#pragma once
// Shared types and helpers used across all kernels.
//
// Conventions (enforced by kernel signatures):
//   - Row-major storage. A[i, k] = A[i*K + k].
//   - FP32 throughout. f32 == float.
//   - Pointer aliasing: kernels use __restrict__; callers must not alias A/B/C.

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <new>
#include <memory>

namespace skt {

using f32 = float;

// Cache-line-aligned allocation. Apple Silicon uses 64-byte cache lines; 128
// is a safe upper bound that also happens to be the NEON vector size × 4.
// We align to 64. Posix aligned_alloc requires size to be a multiple of
// alignment; we round up.
inline f32* aligned_alloc_f32(std::size_t count) {
    constexpr std::size_t ALIGN = 64;
    const std::size_t bytes = ((count * sizeof(f32) + ALIGN - 1) / ALIGN) * ALIGN;
    void* p = std::aligned_alloc(ALIGN, bytes);
    if (!p) throw std::bad_alloc();
    return static_cast<f32*>(p);
}

inline void aligned_free(f32* p) noexcept {
    std::free(p);
}

// RAII wrapper so we stop leaking aligned buffers in every test fixture.
struct AlignedBuffer {
    f32* data;
    std::size_t count;

    explicit AlignedBuffer(std::size_t n) : data(aligned_alloc_f32(n)), count(n) {}
    ~AlignedBuffer() { aligned_free(data); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data(other.data), count(other.count) {
        other.data = nullptr;
        other.count = 0;
    }

    f32* get() noexcept { return data; }
    const f32* get() const noexcept { return data; }
};

// Hint the macOS scheduler toward a P-core. Not a hard bind — there is no
// pthread affinity API on macOS — but `USER_INTERACTIVE` QoS tells the
// scheduler the thread is latency-sensitive, which strongly biases toward
// P-cores in practice.
void hint_performance_core();

}  // namespace skt
```

- [ ] **Step 2: Create `src/common.cpp` for the QoS hint**

Create `/Users/evantakahashi/simd-transformer-kernels/src/common.cpp`:
```cpp
#include "skt/common.hpp"

#ifdef __APPLE__
#include <pthread.h>
#endif

namespace skt {

void hint_performance_core() {
#ifdef __APPLE__
    // QOS_CLASS_USER_INTERACTIVE is the strongest hint short of real-time.
    // See: man 3 pthread_set_qos_class_self_np.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

}  // namespace skt
```

- [ ] **Step 3: Wire `src/common.cpp` into CMake**

Add to `CMakeLists.txt` (after the `include(FetchContent)` block, before the target definitions):
```cmake

# ---- Core library (common helpers, used by bench and tests) ----
add_library(skt_common STATIC src/common.cpp)
target_include_directories(skt_common PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_compile_options(skt_common PRIVATE ${SKT_RELEASE_FLAGS})
```

Modify the existing `bench_main` and `tests_main` target blocks to link `skt_common`:
```cmake
add_executable(bench_main bench/bench_main.cpp)
target_link_libraries(bench_main PRIVATE skt_common benchmark::benchmark)
target_compile_options(bench_main PRIVATE ${SKT_RELEASE_FLAGS})

add_executable(tests_main tests/test_correctness.cpp)
target_link_libraries(tests_main PRIVATE skt_common gtest gtest_main)
target_compile_options(tests_main PRIVATE ${SKT_RELEASE_FLAGS})
```
(Remove the `target_include_directories` calls — `skt_common`'s PUBLIC includes propagate.)

- [ ] **Step 4: Rebuild and verify**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
./build/tests_main
```
Expected: still passes the Sanity test; no new warnings.

- [ ] **Step 5: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add include/skt/common.hpp src/common.cpp CMakeLists.txt
git commit -m "feat: aligned_alloc helper + common types in include/skt/common.hpp"
```

---

## Task 4: Scalar reference GEMV and GEMM

**Spec commit:** #4 `feat: scalar GEMV and GEMM reference kernels`

**Files:**
- Create: `include/skt/gemv.hpp`
- Create: `include/skt/gemm.hpp`
- Create: `src/gemv_scalar.cpp`
- Create: `src/gemm_scalar.cpp`
- Modify: `CMakeLists.txt`

**Teaching note:** The scalar reference is the definition of correctness for all later kernels. It is deliberately compiled with `-O2 -fno-tree-vectorize` — if clang's auto-vectorizer runs here, our "× vs scalar" speedup number becomes dishonest (we'd be comparing NEON to clang-generated NEON, not to true scalar). This is the single most common mistake in SIMD benchmark writeups.

- [ ] **Step 1: Create `include/skt/gemv.hpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/include/skt/gemv.hpp`:
```cpp
#pragma once
#include "skt/common.hpp"

namespace skt {

// y = A @ x
//   A : shape (M, K), row-major
//   x : shape (K)
//   y : shape (M)      — overwritten (not accumulated)
//
// Pointers must not alias each other.

void gemv_scalar(const f32* __restrict__ A,
                 const f32* __restrict__ x,
                 f32* __restrict__ y,
                 int M, int K);

void gemv_neon(const f32* __restrict__ A,
               const f32* __restrict__ x,
               f32* __restrict__ y,
               int M, int K);

}  // namespace skt
```

- [ ] **Step 2: Create `include/skt/gemm.hpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/include/skt/gemm.hpp`:
```cpp
#pragma once
#include "skt/common.hpp"

namespace skt {

// C = A @ B
//   A : shape (M, K), row-major
//   B : shape (K, N), row-major
//   C : shape (M, N), row-major  — overwritten (not accumulated)
//
// Pointers must not alias each other.

void gemm_scalar(const f32* __restrict__ A,
                 const f32* __restrict__ B,
                 f32* __restrict__ C,
                 int M, int N, int K);

void gemm_neon_naive(const f32* __restrict__ A,
                     const f32* __restrict__ B,
                     f32* __restrict__ C,
                     int M, int N, int K);

void gemm_neon_4x16(const f32* __restrict__ A,
                    const f32* __restrict__ B,
                    f32* __restrict__ C,
                    int M, int N, int K);

void gemm_neon_4x16_unrolled(const f32* __restrict__ A,
                             const f32* __restrict__ B,
                             f32* __restrict__ C,
                             int M, int N, int K);

}  // namespace skt
```

- [ ] **Step 3: Create `src/gemv_scalar.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemv_scalar.cpp`:
```cpp
#include "skt/gemv.hpp"

namespace skt {

void gemv_scalar(const f32* __restrict__ A,
                 const f32* __restrict__ x,
                 f32* __restrict__ y,
                 int M, int K) {
    for (int i = 0; i < M; ++i) {
        f32 acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[i * K + k] * x[k];
        }
        y[i] = acc;
    }
}

}  // namespace skt
```

- [ ] **Step 4: Create `src/gemm_scalar.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemm_scalar.cpp`:
```cpp
#include "skt/gemm.hpp"

namespace skt {

// The "i-k-j" loop order streams B row-by-row and keeps an A scalar in a
// register. This happens to be the most auto-vectorizer-friendly layout —
// which is exactly what we do NOT want here. We rely on -fno-tree-vectorize
// (set in CMake) to keep this loop literally scalar.
void gemm_scalar(const f32* __restrict__ A,
                 const f32* __restrict__ B,
                 f32* __restrict__ C,
                 int M, int N, int K) {
    // Zero C.
    for (int i = 0; i < M * N; ++i) C[i] = 0.0f;

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const f32 a = A[i * K + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
}

}  // namespace skt
```

- [ ] **Step 5: Add scalar targets to `CMakeLists.txt`**

Append to `CMakeLists.txt` (after the `skt_common` block):
```cmake

# ---- Scalar reference kernels ----
# Compiled deliberately WITHOUT auto-vectorization so that speedup numbers
# against these baselines are honest.
add_library(skt_scalar STATIC
    src/gemv_scalar.cpp
    src/gemm_scalar.cpp
)
target_link_libraries(skt_scalar PUBLIC skt_common)
target_compile_options(skt_scalar PRIVATE
    -O2
    -fno-tree-vectorize
    -fno-slp-vectorize
)
```

And update the `bench_main` and `tests_main` target_link_libraries to include `skt_scalar`:
```cmake
target_link_libraries(bench_main PRIVATE skt_scalar benchmark::benchmark)
target_link_libraries(tests_main PRIVATE skt_scalar gtest gtest_main)
```

- [ ] **Step 6: Verify the scalar kernels really are scalar**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
# Inspect the generated assembly for the GEMM hot loop:
clang++ -O2 -fno-tree-vectorize -fno-slp-vectorize -std=c++17 \
    -Iinclude -S -o - src/gemm_scalar.cpp | grep -E "fmadd|fmla" | head -5
```
Expected: you see `fmadd` (scalar FP fused-multiply-add), NOT `fmla v...` (NEON vector FMA). If you see `fmla` with vector registers, the anti-vectorize flags aren't taking effect.

- [ ] **Step 7: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add include/skt/gemv.hpp include/skt/gemm.hpp src/gemv_scalar.cpp src/gemm_scalar.cpp CMakeLists.txt
git commit -m "feat: scalar GEMV and GEMM reference kernels

Compiled with -O2 -fno-tree-vectorize -fno-slp-vectorize so that speedup
numbers against these baselines reflect actual SIMD gains rather than
clang auto-vectorization. Verified via disassembly (fmadd scalar, not
fmla vector)."
```

---

## Task 5: Numpy fixtures and fixture-based correctness test

**Spec commit:** #5 `test: add numpy fixture generator + fixture-based correctness tests`

**Files:**
- Create: `scripts/gen_fixtures.py`
- Create: `tests/fixtures/*.bin` (generated, binary, checked into git)
- Modify: `tests/test_correctness.cpp`

**Teaching note:** Numpy is our independent authority. If our scalar reference had a transpose bug, and our NEON kernel replicated the same bug, a scalar-vs-NEON test passes with both wrong. Numpy has millions of users — it doesn't have our transpose bug. We fix the random seed so fixtures are byte-identical across machines and checked into git so tests have no runtime Python dependency.

- [ ] **Step 1: Write `scripts/gen_fixtures.py`**

Create `/Users/evantakahashi/simd-transformer-kernels/scripts/gen_fixtures.py`:
```python
#!/usr/bin/env python3
"""Generate binary fixture files for kernel correctness tests.

Writes four .bin files to tests/fixtures/, each containing:
    [M*K floats of A]  [K*N floats of B]  [M*N floats of C_reference]

all in little-endian FP32, no header. The test loader (C++) knows the
shape of each fixture by its filename and hard-coded dimensions.

Run once, check outputs into git:
    python3 scripts/gen_fixtures.py
"""
import numpy as np
from pathlib import Path

SEED = 42
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

# (name, M, N, K)
FIXTURES = [
    ("tiny",     1,   64,   64),
    ("mlp",     32, 3072,  768),
    ("square", 512,  512,  512),
    ("long_k",  64,   64, 4096),
]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for name, M, N, K in FIXTURES:
        A = rng.standard_normal((M, K), dtype=np.float32)
        B = rng.standard_normal((K, N), dtype=np.float32)
        C = (A @ B).astype(np.float32)
        # Concatenate in row-major order; A then B then C.
        blob = np.concatenate([A.reshape(-1), B.reshape(-1), C.reshape(-1)])
        blob.astype(np.float32).tofile(OUT / f"{name}.bin")
        print(f"{name}: M={M} N={N} K={K}  ->  {OUT / (name + '.bin')}  "
              f"({blob.nbytes:,} bytes)")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the fixture generator**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
python3 scripts/gen_fixtures.py
ls -la tests/fixtures/
```
Expected: four `.bin` files with sizes ≈ (M*K + K*N + M*N) * 4 bytes each. `square.bin` should be ~3 MB.

- [ ] **Step 3: Rewrite `tests/test_correctness.cpp`**

Replace the contents of `tests/test_correctness.cpp` with:
```cpp
#include <gtest/gtest.h>
#include "skt/common.hpp"
#include "skt/gemv.hpp"
#include "skt/gemm.hpp"

#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <filesystem>

using skt::f32;

namespace {

// (name, M, N, K) — must match scripts/gen_fixtures.py FIXTURES list.
struct FixtureSpec {
    const char* name;
    int M, N, K;
};
const FixtureSpec FIXTURES[] = {
    {"tiny",     1,   64,   64},
    {"mlp",     32, 3072,  768},
    {"square", 512,  512,  512},
    {"long_k",  64,   64, 4096},
};

struct Fixture {
    std::vector<f32> A, B, C_ref;
    int M, N, K;
};

Fixture load_fixture(const FixtureSpec& spec) {
    // Resolve path relative to the source tree. CMake copies tests/fixtures/
    // into the build dir (see CMakeLists.txt) OR we locate by walking up.
    const std::string path = std::string("tests/fixtures/") + spec.name + ".bin";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        // Try one level up (build/ layout):
        std::ifstream f2(std::string("../") + path, std::ios::binary);
        if (!f2) {
            ADD_FAILURE() << "Could not open fixture: " << path;
            return {};
        }
        f = std::move(f2);
    }
    const std::size_t nA = std::size_t(spec.M) * spec.K;
    const std::size_t nB = std::size_t(spec.K) * spec.N;
    const std::size_t nC = std::size_t(spec.M) * spec.N;
    Fixture fx;
    fx.M = spec.M; fx.N = spec.N; fx.K = spec.K;
    fx.A.resize(nA); fx.B.resize(nB); fx.C_ref.resize(nC);
    f.read(reinterpret_cast<char*>(fx.A.data()), nA * sizeof(f32));
    f.read(reinterpret_cast<char*>(fx.B.data()), nB * sizeof(f32));
    f.read(reinterpret_cast<char*>(fx.C_ref.data()), nC * sizeof(f32));
    if (!f) ADD_FAILURE() << "Short read on fixture: " << path;
    return fx;
}

// Relative error check.
::testing::AssertionResult close(const std::vector<f32>& actual,
                                 const std::vector<f32>& ref,
                                 f32 tol = 1e-5f) {
    if (actual.size() != ref.size()) {
        return ::testing::AssertionFailure()
            << "size mismatch: actual=" << actual.size() << " ref=" << ref.size();
    }
    f32 max_ref = 0.0f;
    for (f32 v : ref) max_ref = std::max(max_ref, std::fabs(v));
    f32 max_diff = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(actual[i] - ref[i]));
    }
    const f32 rel = max_diff / std::max(max_ref, 1e-30f);
    if (rel > tol) {
        return ::testing::AssertionFailure()
            << "rel err " << rel << " > tol " << tol
            << " (max|diff|=" << max_diff << " max|ref|=" << max_ref << ")";
    }
    return ::testing::AssertionSuccess();
}

}  // namespace

// ---- Scalar reference tests -------------------------------------------

TEST(GemmScalar, MatchesNumpyOnAllFixtures) {
    for (const auto& spec : FIXTURES) {
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        std::vector<f32> C(std::size_t(fx.M) * fx.N, 0.0f);
        skt::gemm_scalar(fx.A.data(), fx.B.data(), C.data(), fx.M, fx.N, fx.K);
        EXPECT_TRUE(close(C, fx.C_ref));
    }
}

TEST(GemvScalar, MatchesNumpyOnTinyAndMlp) {
    // GEMV uses the first column of B as its "x" vector — that way a single
    // fixture covers both ops without needing separate GEMV fixtures.
    for (const auto& spec : FIXTURES) {
        if (spec.name == std::string("square")) continue;  // skip to keep runtime tight
        if (spec.name == std::string("long_k")) continue;
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        // y = A @ B[:, 0]
        std::vector<f32> x(fx.K);
        for (int k = 0; k < fx.K; ++k) x[k] = fx.B[k * fx.N + 0];
        std::vector<f32> y(fx.M, 0.0f);
        skt::gemv_scalar(fx.A.data(), x.data(), y.data(), fx.M, fx.K);
        // Reference: first column of C_ref.
        std::vector<f32> y_ref(fx.M);
        for (int i = 0; i < fx.M; ++i) y_ref[i] = fx.C_ref[i * fx.N + 0];
        EXPECT_TRUE(close(y, y_ref));
    }
}
```

- [ ] **Step 4: Ensure tests can find fixtures at runtime**

Add to `CMakeLists.txt`, inside the `tests_main` block (after its `target_link_libraries`):
```cmake
# Copy fixtures next to the test binary so it can open them with a relative path.
add_custom_command(TARGET tests_main POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/tests/fixtures
        $<TARGET_FILE_DIR:tests_main>/tests/fixtures
)
```

- [ ] **Step 5: Build and run**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main
```
Expected: `GemmScalar.MatchesNumpyOnAllFixtures` and `GemvScalar.MatchesNumpyOnTinyAndMlp` both pass. Sanity test also passes.

- [ ] **Step 6: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add scripts/gen_fixtures.py tests/fixtures/*.bin tests/test_correctness.cpp CMakeLists.txt
git commit -m "test: add numpy fixture generator + fixture-based correctness tests

Fixed-seed numpy generates (A, B, C_ref) for 4 shapes (tiny/mlp/square/long_k),
committed as binary blobs. Scalar GEMM and GEMV both verified to 1e-5 rel
error. Establishes the test harness for all later kernels."
```

---

## Task 6: NEON GEMV

**Spec commit:** #6 `feat: NEON GEMV with 4-lane dot product and horizontal reduction`

**Files:**
- Create: `src/gemv_neon.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/test_correctness.cpp`

**Teaching note:** Three new NEON intrinsics show up here: `vld1q_f32` (load 4 floats), `vfmaq_f32` (lanewise FMA), `vaddvq_f32` (horizontal sum — the CPU equivalent of CUDA's warp-shuffle reduction). The horizontal reduction only fires once per output row, after the inner K loop completes; inside the inner loop everything stays vectorized.

- [ ] **Step 1: Create `src/gemv_neon.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemv_neon.cpp`:
```cpp
#include "skt/gemv.hpp"
#include <arm_neon.h>

namespace skt {

void gemv_neon(const f32* __restrict__ A,
               const f32* __restrict__ x,
               f32* __restrict__ y,
               int M, int K) {
    const int K4 = K & ~3;  // largest multiple of 4 ≤ K

    for (int i = 0; i < M; ++i) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const f32* row = A + i * K;

        // Inner loop: 4 FMAs per iteration.
        for (int k = 0; k < K4; k += 4) {
            float32x4_t a_vec = vld1q_f32(row + k);
            float32x4_t x_vec = vld1q_f32(x + k);
            acc = vfmaq_f32(acc, a_vec, x_vec);
        }

        // Horizontal reduction: sum the 4 lanes into one scalar.
        f32 sum = vaddvq_f32(acc);

        // Scalar epilogue for K-tail (K % 4 remaining elements).
        for (int k = K4; k < K; ++k) {
            sum += row[k] * x[k];
        }

        y[i] = sum;
    }
}

}  // namespace skt
```

- [ ] **Step 2: Add to `CMakeLists.txt`**

Append to `CMakeLists.txt`:
```cmake

# ---- NEON kernels ----
add_library(skt_neon STATIC src/gemv_neon.cpp)
target_link_libraries(skt_neon PUBLIC skt_common)
target_compile_options(skt_neon PRIVATE ${SKT_RELEASE_FLAGS})
```

Update `bench_main` and `tests_main` link lines to include `skt_neon`:
```cmake
target_link_libraries(bench_main PRIVATE skt_scalar skt_neon benchmark::benchmark)
target_link_libraries(tests_main PRIVATE skt_scalar skt_neon gtest gtest_main)
```

- [ ] **Step 3: Add NEON GEMV test**

Append to `tests/test_correctness.cpp`:
```cpp

TEST(GemvNeon, MatchesScalarAndNumpy) {
    for (const auto& spec : FIXTURES) {
        if (spec.name == std::string("square")) continue;
        if (spec.name == std::string("long_k")) continue;
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        std::vector<f32> x(fx.K);
        for (int k = 0; k < fx.K; ++k) x[k] = fx.B[k * fx.N + 0];
        std::vector<f32> y(fx.M, 0.0f);
        skt::gemv_neon(fx.A.data(), x.data(), y.data(), fx.M, fx.K);
        std::vector<f32> y_ref(fx.M);
        for (int i = 0; i < fx.M; ++i) y_ref[i] = fx.C_ref[i * fx.N + 0];
        EXPECT_TRUE(close(y, y_ref));
    }
}
```

- [ ] **Step 4: Build and test**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main
```
Expected: new test `GemvNeon.MatchesScalarAndNumpy` passes. All previous tests still pass.

- [ ] **Step 5: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add src/gemv_neon.cpp CMakeLists.txt tests/test_correctness.cpp
git commit -m "feat: NEON GEMV with 4-lane dot product and horizontal reduction

Per output row: NEON-accumulated FMA across K in steps of 4, then
vaddvq_f32 horizontal sum. Scalar epilogue handles K % 4 tail. Verified
to 1e-5 rel error vs numpy on tiny and mlp fixtures."
```

---

## Task 7: GEMV benchmarks

**Spec commit:** #7 `bench: add GEMV benchmarks (scalar vs NEON, multiple shapes)`

**Files:**
- Modify: `bench/bench_main.cpp`

**Teaching note:** google-benchmark handles warmup, iteration auto-tuning, and statistical stability for us. Our job is only to allocate buffers once (outside the timed region), fill them deterministically, call `hint_performance_core()` so the thread ends up on a P-core, and invoke the kernel in the timed loop. `state.SetBytesProcessed` and our manual `SetItemsProcessed` produce the "bytes/s" and per-iteration FLOP-like numbers.

- [ ] **Step 1: Replace `bench/bench_main.cpp`**

Replace `bench/bench_main.cpp` contents with:
```cpp
#include <benchmark/benchmark.h>
#include "skt/common.hpp"
#include "skt/gemv.hpp"

#include <cstdint>
#include <random>
#include <vector>

using skt::f32;

namespace {

// Fill with deterministic normal-ish values. Doesn't need to match numpy's
// fixtures; benchmarks don't check output.
void fill_random(f32* p, std::size_t n, uint64_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<f32> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
}

// Shape table: M × K for GEMV.
struct GemvShape { const char* name; int M, K; };
constexpr GemvShape GEMV_SHAPES[] = {
    {"tiny",     1,   64},
    {"mlp_row", 32,  768},    // one row of the GPT-2 MLP up-proj
    {"long",     1, 4096},
};

template <void (*Kernel)(const f32*, const f32*, f32*, int, int)>
void bench_gemv(benchmark::State& state, int M, int K) {
    skt::hint_performance_core();

    skt::AlignedBuffer A(std::size_t(M) * K);
    skt::AlignedBuffer x(K);
    skt::AlignedBuffer y(M);
    fill_random(A.get(), std::size_t(M) * K, 0xA1);
    fill_random(x.get(), K, 0xB2);

    for (auto _ : state) {
        Kernel(A.get(), x.get(), y.get(), M, K);
        benchmark::DoNotOptimize(y.get());
    }

    // Report: 2*M*K FLOPs per iteration.
    state.counters["GFLOPs/s"] = benchmark::Counter(
        double(state.iterations()) * 2.0 * M * K,
        benchmark::Counter::kIsRate,
        benchmark::Counter::OneK::kIs1000);
}

}  // namespace

// Register: one benchmark per (kernel, shape) pair.
#define REGISTER_GEMV(TAG, KERNEL, M, K) \
    BENCHMARK_CAPTURE(bench_gemv<KERNEL>, TAG##_##M##x##K, M, K)->Unit(benchmark::kMicrosecond);

#define FOR_EACH_GEMV(TAG, KERNEL) \
    REGISTER_GEMV(TAG, KERNEL,  1,   64)  \
    REGISTER_GEMV(TAG, KERNEL, 32,  768)  \
    REGISTER_GEMV(TAG, KERNEL,  1, 4096)

FOR_EACH_GEMV(scalar, skt::gemv_scalar)
FOR_EACH_GEMV(neon,   skt::gemv_neon)

BENCHMARK_MAIN();
```

- [ ] **Step 2: Build and run**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
./build/bench_main
```
Expected: 6 benchmarks run (3 shapes × 2 kernels). NEON benchmarks should show ~3-4× higher `GFLOPs/s` counter than scalar for the `32x768` and `1x4096` shapes. `1x64` may show less gain due to loop overhead dominating.

- [ ] **Step 3: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add bench/bench_main.cpp
git commit -m "bench: add GEMV benchmarks (scalar vs NEON, multiple shapes)

Three shapes (1×64, 32×768, 1×4096), two kernels, reports GFLOPs/s.
Observed speedup: [record actual numbers from your run here in the body
of a follow-up commit or README update]."
```

**Checkpoint for learner:**
Before moving to Task 8, predict the speedup on `32x768` based on a pure "4-lane FMA vs scalar FMA" argument. Then compare to what you measured. If measured is ≥3.5×, SIMD is working and the rest of the runtime is measurement + horizontal reduction. If measured is <3×, the scalar baseline is being auto-vectorized despite our flags, or the NEON kernel has a correctness path it's falling out of. Investigate before moving on.

---

## Task 8: Naive NEON GEMM

**Spec commit:** #8 `feat: naive NEON GEMM (vectorize K only)`

**Files:**
- Create: `src/gemm_neon_naive.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/test_correctness.cpp`

**Teaching note:** This kernel is meant to be *unsatisfying*. We apply the same "vectorize K" pattern from GEMV, one output element at a time. Expected result: ~2-3× over scalar, noticeably less than GEMV's ~4×. The reason — and the reason register blocking is Task 10 — is that every scalar output `C[i,j]` requires its own independent K-loop, so the `B` column data gets reloaded from memory once per output. Arithmetic intensity stays at ~0.25 FLOP/byte. You are memory-bandwidth-bound. Feeling this disappointment is the point.

- [ ] **Step 1: Create `src/gemm_neon_naive.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemm_neon_naive.cpp`:
```cpp
#include "skt/gemm.hpp"
#include <arm_neon.h>

namespace skt {

// "Naive" = vectorize K only, one output at a time. Intentionally bad:
// establishes that memory-bandwidth-bound SIMD is not the goal.
void gemm_neon_naive(const f32* __restrict__ A,
                     const f32* __restrict__ B,
                     f32* __restrict__ C,
                     int M, int N, int K) {
    const int K4 = K & ~3;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            const f32* a_row = A + i * K;

            // Inner: dot-product of A[i, :] and B[:, j] via NEON.
            // B[:, j] is strided (one float per K*N-byte stride), so we
            // can't vector-load it directly. We gather 4 consecutive K-values
            // of B[:, j] into a small stack array, then vector-load that.
            // This is wasteful (exactly the wastefulness Task 10 eliminates).
            for (int k = 0; k < K4; k += 4) {
                float32x4_t a_vec = vld1q_f32(a_row + k);
                f32 b_scratch[4] = {
                    B[(k + 0) * N + j],
                    B[(k + 1) * N + j],
                    B[(k + 2) * N + j],
                    B[(k + 3) * N + j],
                };
                float32x4_t b_vec = vld1q_f32(b_scratch);
                acc = vfmaq_f32(acc, a_vec, b_vec);
            }

            f32 sum = vaddvq_f32(acc);
            for (int k = K4; k < K; ++k) sum += a_row[k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

}  // namespace skt
```

- [ ] **Step 2: Wire into CMake**

Modify `CMakeLists.txt`, replace the `skt_neon` library sources:
```cmake
add_library(skt_neon STATIC
    src/gemv_neon.cpp
    src/gemm_neon_naive.cpp
)
```

- [ ] **Step 3: Add correctness test**

Append to `tests/test_correctness.cpp`:
```cpp

TEST(GemmNeonNaive, MatchesNumpyOnAllFixtures) {
    for (const auto& spec : FIXTURES) {
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        std::vector<f32> C(std::size_t(fx.M) * fx.N, 0.0f);
        skt::gemm_neon_naive(fx.A.data(), fx.B.data(), C.data(),
                             fx.M, fx.N, fx.K);
        EXPECT_TRUE(close(C, fx.C_ref));
    }
}
```

- [ ] **Step 4: Build and test**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main --gtest_filter=GemmNeon*
```
Expected: `GemmNeonNaive.MatchesNumpyOnAllFixtures` passes.

- [ ] **Step 5: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add src/gemm_neon_naive.cpp CMakeLists.txt tests/test_correctness.cpp
git commit -m "feat: naive NEON GEMM (vectorize K only)

Applies the GEMV 'vectorize reduction' pattern to each C[i,j]
independently. Each iteration of K reloads a 4-element gather of B[:,j]
from strided memory. Arithmetic intensity stays at ~0.25 FLOP/byte —
memory-bound. This is the baseline that register blocking (Task 10)
will beat by another 2-3x."
```

---

## Task 9: GEMM benchmarks

**Spec commit:** #9 `bench: add GEMM benchmarks across all shapes`

**Files:**
- Modify: `bench/bench_main.cpp`

**Teaching note:** Same harness pattern as Task 7, just registering GEMM kernels. We deliberately include the square 512×512×512 benchmark — that's the shape we'll judge "success" on (≥5× speedup over scalar once register blocking lands).

- [ ] **Step 1: Append GEMM sections to `bench/bench_main.cpp`**

Add `#include "skt/gemm.hpp"` near the top. Then append before `BENCHMARK_MAIN()`:
```cpp

// ---- GEMM benchmarks ----------------------------------------------

struct GemmShape { const char* name; int M, N, K; };

template <void (*Kernel)(const f32*, const f32*, f32*, int, int, int)>
void bench_gemm(benchmark::State& state, int M, int N, int K) {
    skt::hint_performance_core();

    skt::AlignedBuffer A(std::size_t(M) * K);
    skt::AlignedBuffer B(std::size_t(K) * N);
    skt::AlignedBuffer C(std::size_t(M) * N);
    fill_random(A.get(), std::size_t(M) * K, 0xA1);
    fill_random(B.get(), std::size_t(K) * N, 0xB2);

    for (auto _ : state) {
        Kernel(A.get(), B.get(), C.get(), M, N, K);
        benchmark::DoNotOptimize(C.get());
    }

    state.counters["GFLOPs/s"] = benchmark::Counter(
        double(state.iterations()) * 2.0 * M * N * K,
        benchmark::Counter::kIsRate,
        benchmark::Counter::OneK::kIs1000);
}

#define REGISTER_GEMM(TAG, KERNEL, M, N, K) \
    BENCHMARK_CAPTURE(bench_gemm<KERNEL>, TAG##_##M##x##N##x##K, M, N, K) \
        ->Unit(benchmark::kMillisecond);

#define FOR_EACH_GEMM(TAG, KERNEL) \
    REGISTER_GEMM(TAG, KERNEL, 512, 512, 512)  /* square */ \
    REGISTER_GEMM(TAG, KERNEL,  32, 3072, 768) /* mlp    */ \
    REGISTER_GEMM(TAG, KERNEL,  64,   64, 4096)/* long_k */

FOR_EACH_GEMM(scalar, skt::gemm_scalar)
FOR_EACH_GEMM(neon_naive, skt::gemm_neon_naive)
```

- [ ] **Step 2: Build and run**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
./build/bench_main --benchmark_filter=gemm
```
Expected: 6 GEMM benchmarks. `neon_naive` ~2-3× faster than `scalar`. The `32x3072x768` shape runs slowest (~9 MB working set > L2); you can see the bandwidth wall here clearly.

- [ ] **Step 3: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add bench/bench_main.cpp
git commit -m "bench: add GEMM benchmarks across all shapes

Three shapes (square/mlp/long_k) × scalar and neon_naive kernels.
Establishes the baseline GFLOPs numbers we'll beat in Tasks 10 and 12."
```

**Checkpoint for learner:**
Look at the ratio `neon_naive / scalar` on each shape. Compare to GEMV's `neon / scalar` from Task 7. GEMV got ~3-4×; GEMM naive gets ~2-3×. Why the gap? *Answer: GEMV reuses `x` across all rows of `A`, so `x` stays in L1. GEMM naive has no such reuse — every `C[i,j]` reloads all of `B[:,j]` from memory.* This is the exact problem register blocking solves.

---

## Task 10: Register-blocked GEMM 4×16 (main body)

**Spec commit:** #10 `feat: register-blocked NEON GEMM 4×16 tile (main body only)`

**Files:**
- Create: `src/gemm_neon_4x16.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/test_correctness.cpp`

**Teaching note:** This is the core of the project. We hold 16 NEON registers of C accumulators in-register for the entire K loop. Each K-step loads 16 floats of B (one row slice), broadcasts 4 A values (one per C-tile row), and does 16 vector FMAs = 64 scalar FMAs = 128 FLOPs per K-step. Arithmetic intensity jumps from 0.25 to 1.6 FLOP/byte (6.4×), and the kernel becomes compute-bound instead of memory-bound. Expect ~5-7× speedup over scalar on square GEMM.

**Initial restriction:** this task assumes `M % 4 == 0` and `N % 16 == 0`. Task 11 adds the edge handler. For now, our fixtures (M=32, 64, 512; N=64, 512, 3072) all satisfy this — but we add an `assert` so a stray caller crashes loudly instead of silently writing garbage past the buffer.

- [ ] **Step 1: Create `src/gemm_neon_4x16.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemm_neon_4x16.cpp`:
```cpp
#include "skt/gemm.hpp"
#include <arm_neon.h>
#include <cassert>
#include <cstring>

namespace skt {

// Register-blocked GEMM. One call processes all full 4×16 tiles of C.
// Assumes M % 4 == 0 and N % 16 == 0. Task 11 wraps this in an edge handler.
//
// Register budget (32 NEON regs available):
//   C tile:  4 rows × 4 registers/row = 16 regs (holding 4×16 floats of C)
//   B load:  4 regs (16 contiguous floats of B[k, j..j+15])
//   A broadcast: uses vfmaq_n_f32, so A lives in a scalar float — no NEON reg.
//   Working / loop indices: ~3 regs.
//   Total: ~23 / 32 — comfortable headroom.
void gemm_neon_4x16(const f32* __restrict__ A,
                    const f32* __restrict__ B,
                    f32* __restrict__ C,
                    int M, int N, int K) {
    assert(M % 4 == 0 && "gemm_neon_4x16 requires M % 4 == 0 (use wrapper for edges)");
    assert(N % 16 == 0 && "gemm_neon_4x16 requires N % 16 == 0 (use wrapper for edges)");

    // Zero C.
    std::memset(C, 0, std::size_t(M) * N * sizeof(f32));

    for (int i = 0; i < M; i += 4) {
        for (int j = 0; j < N; j += 16) {
            // Load the 4×16 tile of C into 16 NEON registers. Since we just
            // zeroed C, these are all zero — but this is the idiom you'd
            // want when we later support "accumulate into existing C".
            float32x4_t c00 = vdupq_n_f32(0.0f);
            float32x4_t c01 = vdupq_n_f32(0.0f);
            float32x4_t c02 = vdupq_n_f32(0.0f);
            float32x4_t c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f);
            float32x4_t c11 = vdupq_n_f32(0.0f);
            float32x4_t c12 = vdupq_n_f32(0.0f);
            float32x4_t c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f);
            float32x4_t c21 = vdupq_n_f32(0.0f);
            float32x4_t c22 = vdupq_n_f32(0.0f);
            float32x4_t c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f);
            float32x4_t c31 = vdupq_n_f32(0.0f);
            float32x4_t c32 = vdupq_n_f32(0.0f);
            float32x4_t c33 = vdupq_n_f32(0.0f);

            for (int k = 0; k < K; ++k) {
                // Load 16 floats of B row k, cols [j..j+15].
                float32x4_t b0 = vld1q_f32(&B[k * N + j + 0]);
                float32x4_t b1 = vld1q_f32(&B[k * N + j + 4]);
                float32x4_t b2 = vld1q_f32(&B[k * N + j + 8]);
                float32x4_t b3 = vld1q_f32(&B[k * N + j + 12]);

                // For each of 4 rows, broadcast A[i+r, k] and FMA into
                // that row's 4 C-registers.
                const f32 a0 = A[(i + 0) * K + k];
                c00 = vfmaq_n_f32(c00, b0, a0);
                c01 = vfmaq_n_f32(c01, b1, a0);
                c02 = vfmaq_n_f32(c02, b2, a0);
                c03 = vfmaq_n_f32(c03, b3, a0);

                const f32 a1 = A[(i + 1) * K + k];
                c10 = vfmaq_n_f32(c10, b0, a1);
                c11 = vfmaq_n_f32(c11, b1, a1);
                c12 = vfmaq_n_f32(c12, b2, a1);
                c13 = vfmaq_n_f32(c13, b3, a1);

                const f32 a2 = A[(i + 2) * K + k];
                c20 = vfmaq_n_f32(c20, b0, a2);
                c21 = vfmaq_n_f32(c21, b1, a2);
                c22 = vfmaq_n_f32(c22, b2, a2);
                c23 = vfmaq_n_f32(c23, b3, a2);

                const f32 a3 = A[(i + 3) * K + k];
                c30 = vfmaq_n_f32(c30, b0, a3);
                c31 = vfmaq_n_f32(c31, b1, a3);
                c32 = vfmaq_n_f32(c32, b2, a3);
                c33 = vfmaq_n_f32(c33, b3, a3);
            }

            // Store the 16 accumulators back to C.
            vst1q_f32(&C[(i + 0) * N + j + 0],  c00);
            vst1q_f32(&C[(i + 0) * N + j + 4],  c01);
            vst1q_f32(&C[(i + 0) * N + j + 8],  c02);
            vst1q_f32(&C[(i + 0) * N + j + 12], c03);
            vst1q_f32(&C[(i + 1) * N + j + 0],  c10);
            vst1q_f32(&C[(i + 1) * N + j + 4],  c11);
            vst1q_f32(&C[(i + 1) * N + j + 8],  c12);
            vst1q_f32(&C[(i + 1) * N + j + 12], c13);
            vst1q_f32(&C[(i + 2) * N + j + 0],  c20);
            vst1q_f32(&C[(i + 2) * N + j + 4],  c21);
            vst1q_f32(&C[(i + 2) * N + j + 8],  c22);
            vst1q_f32(&C[(i + 2) * N + j + 12], c23);
            vst1q_f32(&C[(i + 3) * N + j + 0],  c30);
            vst1q_f32(&C[(i + 3) * N + j + 4],  c31);
            vst1q_f32(&C[(i + 3) * N + j + 8],  c32);
            vst1q_f32(&C[(i + 3) * N + j + 12], c33);
        }
    }
}

}  // namespace skt
```

- [ ] **Step 2: Add to `CMakeLists.txt`**

Modify the `skt_neon` library in `CMakeLists.txt`:
```cmake
add_library(skt_neon STATIC
    src/gemv_neon.cpp
    src/gemm_neon_naive.cpp
    src/gemm_neon_4x16.cpp
)
```

- [ ] **Step 3: Add correctness test (aligned shapes only for now)**

Append to `tests/test_correctness.cpp`:
```cpp

TEST(GemmNeon4x16, MatchesNumpyOnAlignedFixtures) {
    for (const auto& spec : FIXTURES) {
        // This kernel requires M%4==0 and N%16==0. All our fixtures satisfy
        // that by construction — this test just asserts correctness for them.
        // Edge shapes are covered in Task 11.
        SCOPED_TRACE(spec.name);
        ASSERT_EQ(spec.M % 4, 0);
        ASSERT_EQ(spec.N % 16, 0);
        Fixture fx = load_fixture(spec);
        std::vector<f32> C(std::size_t(fx.M) * fx.N, 0.0f);
        skt::gemm_neon_4x16(fx.A.data(), fx.B.data(), C.data(),
                            fx.M, fx.N, fx.K);
        EXPECT_TRUE(close(C, fx.C_ref));
    }
}
```

- [ ] **Step 4: Register in the benchmark**

Append to `bench/bench_main.cpp`, after `FOR_EACH_GEMM(neon_naive, ...)`:
```cpp
FOR_EACH_GEMM(neon_4x16, skt::gemm_neon_4x16)
```

- [ ] **Step 5: Build, test, and benchmark**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main --gtest_filter=GemmNeon4x16*
./bench_main --benchmark_filter=gemm
```
Expected:
- Test passes on all fixtures.
- Benchmarks show `neon_4x16` at 5-7× the `scalar` GFLOPs on `square_512x512x512`. If it's below 4×, something is spilling registers — go to Step 6.

- [ ] **Step 6: Verify no register spills in the inner loop**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
clang++ -O3 -march=native -ffast-math -std=c++17 -Iinclude -S -o - \
    src/gemm_neon_4x16.cpp | \
    awk '/gemm_neon_4x16/,/^[[:space:]]*\.cfi_endproc/' | \
    grep -c "ldr[[:space:]]*q"
```
Expected: Number should be ~4-16 (just the B loads per K-iteration × unroll factor). If it's much higher (say >30), clang is spilling C accumulators to memory and reloading — which defeats the whole point. If so, check that your `float32x4_t` locals really are locals (not in a struct/array), and that optimization is really at `-O3`.

- [ ] **Step 7: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add src/gemm_neon_4x16.cpp CMakeLists.txt tests/test_correctness.cpp bench/bench_main.cpp
git commit -m "feat: register-blocked NEON GEMM 4x16 tile (main body only)

Holds a 4x16 tile of C in 16 NEON registers throughout the inner K loop.
Each K-step: 16 vector FMAs (64 scalar FMAs, 128 FLOPs), 4 A loads, 4 B
vector loads. Arithmetic intensity jumps from 0.25 to 1.6 FLOP/byte.

Requires M%4==0 and N%16==0 (asserts on violation); edge handler comes
in Task 11.

Measured on 512x512x512: [fill in actual speedup vs scalar here]."
```

**Checkpoint for learner:**
This is the moment of truth. The speedup should jump from ~2-3× (naive) to ~5-7× (4×16) on square GEMM. Let that register. Read the inner K loop in `gemm_neon_4x16.cpp` once more and trace where data reuse is happening: each `b_*` load is used in 4 FMAs (once per row), each `a_*` broadcast is used in 4 FMAs (once per B-register). The 6.4× AI jump is literally visible in the code.

---

## Task 11: Edge handler for non-multiple-of-tile dimensions

**Spec commit:** #11 `feat: edge handler for non-multiple-of-tile dimensions`

**Files:**
- Modify: `src/gemm_neon_4x16.cpp`
- Modify: `tests/test_correctness.cpp`

**Teaching note:** Real kernels ship wrappers that split the problem into a "main body" (full tiles, fast kernel) and an "edge" (residual rows/cols, slower fallback). The fast kernel never slows down to check bounds; the wrapper does that once. This pattern is everywhere in production BLAS/DNN code.

- [ ] **Step 1: Refactor `gemm_neon_4x16` into body + wrapper**

Replace the contents of `src/gemm_neon_4x16.cpp` with:
```cpp
#include "skt/gemm.hpp"
#include <arm_neon.h>
#include <cstring>

namespace skt {

namespace {

// Inner kernel: processes one 4×16 tile of C. Tile anchored at (i, j).
// Reads A[i..i+4, :], B[:, j..j+16], writes C[i..i+4, j..j+16].
// Caller guarantees i+4 ≤ M and j+16 ≤ N.
inline void tile_4x16(const f32* __restrict__ A,
                      const f32* __restrict__ B,
                      f32* __restrict__ C,
                      int i, int j, int N, int K) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    float32x4_t c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    for (int k = 0; k < K; ++k) {
        float32x4_t b0 = vld1q_f32(&B[k * N + j + 0]);
        float32x4_t b1 = vld1q_f32(&B[k * N + j + 4]);
        float32x4_t b2 = vld1q_f32(&B[k * N + j + 8]);
        float32x4_t b3 = vld1q_f32(&B[k * N + j + 12]);

        const f32 a0 = A[(i + 0) * K + k];
        c00 = vfmaq_n_f32(c00, b0, a0); c01 = vfmaq_n_f32(c01, b1, a0);
        c02 = vfmaq_n_f32(c02, b2, a0); c03 = vfmaq_n_f32(c03, b3, a0);

        const f32 a1 = A[(i + 1) * K + k];
        c10 = vfmaq_n_f32(c10, b0, a1); c11 = vfmaq_n_f32(c11, b1, a1);
        c12 = vfmaq_n_f32(c12, b2, a1); c13 = vfmaq_n_f32(c13, b3, a1);

        const f32 a2 = A[(i + 2) * K + k];
        c20 = vfmaq_n_f32(c20, b0, a2); c21 = vfmaq_n_f32(c21, b1, a2);
        c22 = vfmaq_n_f32(c22, b2, a2); c23 = vfmaq_n_f32(c23, b3, a2);

        const f32 a3 = A[(i + 3) * K + k];
        c30 = vfmaq_n_f32(c30, b0, a3); c31 = vfmaq_n_f32(c31, b1, a3);
        c32 = vfmaq_n_f32(c32, b2, a3); c33 = vfmaq_n_f32(c33, b3, a3);
    }

    vst1q_f32(&C[(i + 0) * N + j + 0],  c00);
    vst1q_f32(&C[(i + 0) * N + j + 4],  c01);
    vst1q_f32(&C[(i + 0) * N + j + 8],  c02);
    vst1q_f32(&C[(i + 0) * N + j + 12], c03);
    vst1q_f32(&C[(i + 1) * N + j + 0],  c10);
    vst1q_f32(&C[(i + 1) * N + j + 4],  c11);
    vst1q_f32(&C[(i + 1) * N + j + 8],  c12);
    vst1q_f32(&C[(i + 1) * N + j + 12], c13);
    vst1q_f32(&C[(i + 2) * N + j + 0],  c20);
    vst1q_f32(&C[(i + 2) * N + j + 4],  c21);
    vst1q_f32(&C[(i + 2) * N + j + 8],  c22);
    vst1q_f32(&C[(i + 2) * N + j + 12], c23);
    vst1q_f32(&C[(i + 3) * N + j + 0],  c30);
    vst1q_f32(&C[(i + 3) * N + j + 4],  c31);
    vst1q_f32(&C[(i + 3) * N + j + 8],  c32);
    vst1q_f32(&C[(i + 3) * N + j + 12], c33);
}

// Scalar fallback for the edge region (rows M4..M and cols N16..N).
// Still uses the i-k-j loop order and zeros-then-accumulates to stay
// consistent with the tile kernel's semantics.
inline void edge_scalar(const f32* __restrict__ A,
                        const f32* __restrict__ B,
                        f32* __restrict__ C,
                        int i_start, int i_end,
                        int j_start, int j_end,
                        int N, int K) {
    for (int i = i_start; i < i_end; ++i) {
        for (int j = j_start; j < j_end; ++j) {
            f32 acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

}  // namespace

void gemm_neon_4x16(const f32* __restrict__ A,
                    const f32* __restrict__ B,
                    f32* __restrict__ C,
                    int M, int N, int K) {
    const int M4  = M & ~3;    // largest M mod 4
    const int N16 = N & ~15;   // largest N mod 16

    // Zero C up front so edge paths can write C[i,j] = sum cleanly AND
    // we don't rely on the caller to have zeroed it.
    std::memset(C, 0, std::size_t(M) * N * sizeof(f32));

    // Main body: 4×16 tiles.
    for (int i = 0; i < M4; i += 4) {
        for (int j = 0; j < N16; j += 16) {
            tile_4x16(A, B, C, i, j, N, K);
        }
        // Right edge: remaining columns j in [N16, N).
        if (N16 < N) edge_scalar(A, B, C, i, i + 4, N16, N, N, K);
    }
    // Bottom edge: remaining rows i in [M4, M), full width.
    if (M4 < M) edge_scalar(A, B, C, M4, M, 0, N, N, K);
}

}  // namespace skt
```

- [ ] **Step 2: Add edge-shape test**

Append to `tests/test_correctness.cpp`:
```cpp

TEST(GemmNeon4x16, HandlesEdgeShapes) {
    // Shapes intentionally NOT multiples of the 4×16 tile.
    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {5, 17, 7},   // tiny odd
        {7, 33, 13},  // awkward
        {33, 1, 9},   // N=1 stress
        {3, 47, 19},  // M < 4
    };
    std::mt19937 rng(0xED6E);
    std::normal_distribution<f32> dist(0.0f, 1.0f);

    for (const auto& s : shapes) {
        SCOPED_TRACE("M=" + std::to_string(s.M) + " N=" + std::to_string(s.N)
                     + " K=" + std::to_string(s.K));
        std::vector<f32> A(std::size_t(s.M) * s.K);
        std::vector<f32> B(std::size_t(s.K) * s.N);
        std::vector<f32> C_ref(std::size_t(s.M) * s.N);
        std::vector<f32> C_neon(std::size_t(s.M) * s.N);
        for (auto& v : A) v = dist(rng);
        for (auto& v : B) v = dist(rng);
        skt::gemm_scalar(A.data(), B.data(), C_ref.data(), s.M, s.N, s.K);
        skt::gemm_neon_4x16(A.data(), B.data(), C_neon.data(), s.M, s.N, s.K);
        EXPECT_TRUE(close(C_neon, C_ref));
    }
}
```

Add the `#include <random>` and `#include <string>` at the top of `tests/test_correctness.cpp` if not already present.

- [ ] **Step 3: Build and test**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main --gtest_filter=GemmNeon4x16*
```
Expected: `HandlesEdgeShapes` and `MatchesNumpyOnAlignedFixtures` both pass.

- [ ] **Step 4: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add src/gemm_neon_4x16.cpp tests/test_correctness.cpp
git commit -m "feat: edge handler for non-multiple-of-tile dimensions

Splits the kernel into (1) a tile_4x16 inner kernel that processes one
full 4x16 tile of C assuming caller-guaranteed bounds, and (2) an
edge_scalar fallback for residual rows/cols. Public entry point
dispatches based on M4 = M & ~3 and N16 = N & ~15.

Hot path unchanged; only the wrapper does any bounds checking."
```

---

## Task 12: K-unrolled variant

**Spec commit:** #12 `perf: explicit K-unrolling to expose FMA pipeline parallelism`

**Files:**
- Create: `src/gemm_neon_4x16_unrolled.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/test_correctness.cpp`
- Modify: `bench/bench_main.cpp`

**Teaching note:** M3 Pro's FMA unit has ~4 cycles of latency but 1 FMA/cycle throughput per pipe, and 2 pipes. A tight loop whose FMAs all depend on the previous one (single accumulator) stalls on latency. The 4×16 tile already provides 16 mutually-independent accumulators — so per-accumulator latency isn't the problem. But the inner K loop runs one iteration per cycle at best, and the branch-to-top and loop-counter decrement eat issue bandwidth. Unrolling inlines 4 K-iterations in a row, giving the out-of-order scheduler a larger instruction window of already-independent FMAs, letting it keep more pipes full. Expected +15-25% over Task 10.

- [ ] **Step 1: Create `src/gemm_neon_4x16_unrolled.cpp`**

Create `/Users/evantakahashi/simd-transformer-kernels/src/gemm_neon_4x16_unrolled.cpp`:
```cpp
#include "skt/gemm.hpp"
#include <arm_neon.h>
#include <cstring>

namespace skt {

namespace {

// Same 4×16 tile as Task 11 but with the K loop manually unrolled by 4.
// The 16 C-accumulators are unchanged. The unroll expands the scheduler's
// visible instruction window so more already-independent FMAs can be
// simultaneously in flight.
inline void tile_4x16_u4(const f32* __restrict__ A,
                         const f32* __restrict__ B,
                         f32* __restrict__ C,
                         int i, int j, int N, int K) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    float32x4_t c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const int K4 = K & ~3;  // largest K mod 4
    int k = 0;

    // Macro: emit the 16 FMAs for one K-step, using the b-regs b0..b3 and
    // A row base offset (i+r)*K + <k>.
    #define SKT_STEP(bk0, bk1, bk2, bk3, koff) do {               \
        const f32 a0 = A[(i + 0) * K + (koff)];                   \
        c00 = vfmaq_n_f32(c00, bk0, a0);                          \
        c01 = vfmaq_n_f32(c01, bk1, a0);                          \
        c02 = vfmaq_n_f32(c02, bk2, a0);                          \
        c03 = vfmaq_n_f32(c03, bk3, a0);                          \
        const f32 a1 = A[(i + 1) * K + (koff)];                   \
        c10 = vfmaq_n_f32(c10, bk0, a1);                          \
        c11 = vfmaq_n_f32(c11, bk1, a1);                          \
        c12 = vfmaq_n_f32(c12, bk2, a1);                          \
        c13 = vfmaq_n_f32(c13, bk3, a1);                          \
        const f32 a2 = A[(i + 2) * K + (koff)];                   \
        c20 = vfmaq_n_f32(c20, bk0, a2);                          \
        c21 = vfmaq_n_f32(c21, bk1, a2);                          \
        c22 = vfmaq_n_f32(c22, bk2, a2);                          \
        c23 = vfmaq_n_f32(c23, bk3, a2);                          \
        const f32 a3 = A[(i + 3) * K + (koff)];                   \
        c30 = vfmaq_n_f32(c30, bk0, a3);                          \
        c31 = vfmaq_n_f32(c31, bk1, a3);                          \
        c32 = vfmaq_n_f32(c32, bk2, a3);                          \
        c33 = vfmaq_n_f32(c33, bk3, a3);                          \
    } while (0)

    // Main unrolled-by-4 loop. Each iteration issues 64 vector FMAs.
    for (; k < K4; k += 4) {
        // Load B for 4 consecutive K-rows, 16 floats each = 16 regs total
        // for B. Combined with 16 C-regs + scratch = tight but fits.
        float32x4_t b00 = vld1q_f32(&B[(k + 0) * N + j +  0]);
        float32x4_t b01 = vld1q_f32(&B[(k + 0) * N + j +  4]);
        float32x4_t b02 = vld1q_f32(&B[(k + 0) * N + j +  8]);
        float32x4_t b03 = vld1q_f32(&B[(k + 0) * N + j + 12]);
        float32x4_t b10 = vld1q_f32(&B[(k + 1) * N + j +  0]);
        float32x4_t b11 = vld1q_f32(&B[(k + 1) * N + j +  4]);
        float32x4_t b12 = vld1q_f32(&B[(k + 1) * N + j +  8]);
        float32x4_t b13 = vld1q_f32(&B[(k + 1) * N + j + 12]);
        float32x4_t b20 = vld1q_f32(&B[(k + 2) * N + j +  0]);
        float32x4_t b21 = vld1q_f32(&B[(k + 2) * N + j +  4]);
        float32x4_t b22 = vld1q_f32(&B[(k + 2) * N + j +  8]);
        float32x4_t b23 = vld1q_f32(&B[(k + 2) * N + j + 12]);
        float32x4_t b30 = vld1q_f32(&B[(k + 3) * N + j +  0]);
        float32x4_t b31 = vld1q_f32(&B[(k + 3) * N + j +  4]);
        float32x4_t b32 = vld1q_f32(&B[(k + 3) * N + j +  8]);
        float32x4_t b33 = vld1q_f32(&B[(k + 3) * N + j + 12]);

        SKT_STEP(b00, b01, b02, b03, k + 0);
        SKT_STEP(b10, b11, b12, b13, k + 1);
        SKT_STEP(b20, b21, b22, b23, k + 2);
        SKT_STEP(b30, b31, b32, b33, k + 3);
    }

    // Scalar-within-SIMD tail: remaining K % 4 iterations, one at a time.
    for (; k < K; ++k) {
        float32x4_t b0 = vld1q_f32(&B[k * N + j + 0]);
        float32x4_t b1 = vld1q_f32(&B[k * N + j + 4]);
        float32x4_t b2 = vld1q_f32(&B[k * N + j + 8]);
        float32x4_t b3 = vld1q_f32(&B[k * N + j + 12]);
        SKT_STEP(b0, b1, b2, b3, k);
    }

    #undef SKT_STEP

    vst1q_f32(&C[(i + 0) * N + j + 0],  c00);
    vst1q_f32(&C[(i + 0) * N + j + 4],  c01);
    vst1q_f32(&C[(i + 0) * N + j + 8],  c02);
    vst1q_f32(&C[(i + 0) * N + j + 12], c03);
    vst1q_f32(&C[(i + 1) * N + j + 0],  c10);
    vst1q_f32(&C[(i + 1) * N + j + 4],  c11);
    vst1q_f32(&C[(i + 1) * N + j + 8],  c12);
    vst1q_f32(&C[(i + 1) * N + j + 12], c13);
    vst1q_f32(&C[(i + 2) * N + j + 0],  c20);
    vst1q_f32(&C[(i + 2) * N + j + 4],  c21);
    vst1q_f32(&C[(i + 2) * N + j + 8],  c22);
    vst1q_f32(&C[(i + 2) * N + j + 12], c23);
    vst1q_f32(&C[(i + 3) * N + j + 0],  c30);
    vst1q_f32(&C[(i + 3) * N + j + 4],  c31);
    vst1q_f32(&C[(i + 3) * N + j + 8],  c32);
    vst1q_f32(&C[(i + 3) * N + j + 12], c33);
}

inline void edge_scalar_u(const f32* __restrict__ A,
                          const f32* __restrict__ B,
                          f32* __restrict__ C,
                          int i_start, int i_end,
                          int j_start, int j_end,
                          int N, int K) {
    for (int i = i_start; i < i_end; ++i) {
        for (int j = j_start; j < j_end; ++j) {
            f32 acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

}  // namespace

void gemm_neon_4x16_unrolled(const f32* __restrict__ A,
                             const f32* __restrict__ B,
                             f32* __restrict__ C,
                             int M, int N, int K) {
    const int M4  = M & ~3;
    const int N16 = N & ~15;

    std::memset(C, 0, std::size_t(M) * N * sizeof(f32));

    for (int i = 0; i < M4; i += 4) {
        for (int j = 0; j < N16; j += 16) {
            tile_4x16_u4(A, B, C, i, j, N, K);
        }
        if (N16 < N) edge_scalar_u(A, B, C, i, i + 4, N16, N, N, K);
    }
    if (M4 < M) edge_scalar_u(A, B, C, M4, M, 0, N, N, K);
}

}  // namespace skt
```

- [ ] **Step 2: Add to `CMakeLists.txt`**

Modify `skt_neon`:
```cmake
add_library(skt_neon STATIC
    src/gemv_neon.cpp
    src/gemm_neon_naive.cpp
    src/gemm_neon_4x16.cpp
    src/gemm_neon_4x16_unrolled.cpp
)
```

- [ ] **Step 3: Add correctness tests**

Append to `tests/test_correctness.cpp`:
```cpp

TEST(GemmNeon4x16Unrolled, MatchesNumpyOnAlignedFixtures) {
    for (const auto& spec : FIXTURES) {
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        std::vector<f32> C(std::size_t(fx.M) * fx.N, 0.0f);
        skt::gemm_neon_4x16_unrolled(fx.A.data(), fx.B.data(), C.data(),
                                     fx.M, fx.N, fx.K);
        EXPECT_TRUE(close(C, fx.C_ref));
    }
}

TEST(GemmNeon4x16Unrolled, HandlesEdgeShapes) {
    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {5, 17, 7}, {7, 33, 13}, {33, 1, 9}, {3, 47, 19},
        {4, 16, 3},  // K < 4, exercises the scalar-within-SIMD tail
        {4, 16, 5},  // K = 4 + 1
    };
    std::mt19937 rng(0xED6F);
    std::normal_distribution<f32> dist(0.0f, 1.0f);

    for (const auto& s : shapes) {
        SCOPED_TRACE("M=" + std::to_string(s.M) + " N=" + std::to_string(s.N)
                     + " K=" + std::to_string(s.K));
        std::vector<f32> A(std::size_t(s.M) * s.K);
        std::vector<f32> B(std::size_t(s.K) * s.N);
        std::vector<f32> C_ref(std::size_t(s.M) * s.N);
        std::vector<f32> C_neon(std::size_t(s.M) * s.N);
        for (auto& v : A) v = dist(rng);
        for (auto& v : B) v = dist(rng);
        skt::gemm_scalar(A.data(), B.data(), C_ref.data(), s.M, s.N, s.K);
        skt::gemm_neon_4x16_unrolled(A.data(), B.data(), C_neon.data(),
                                     s.M, s.N, s.K);
        EXPECT_TRUE(close(C_neon, C_ref));
    }
}
```

- [ ] **Step 4: Register in benchmarks**

Append to `bench/bench_main.cpp`:
```cpp
FOR_EACH_GEMM(neon_4x16_u, skt::gemm_neon_4x16_unrolled)
```

- [ ] **Step 5: Build, test, and benchmark**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
cmake --build build -j
cd build && ./tests_main --gtest_filter=GemmNeon4x16Unrolled*
./bench_main --benchmark_filter=gemm
```
Expected:
- Both new tests pass.
- On `square_512x512x512`: `neon_4x16_u` shows +15-25% GFLOPs over `neon_4x16`. If there's no gain, the instruction window is already saturated and unrolling has nothing to add — which is itself an interesting finding; note it in the README.

- [ ] **Step 6: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add src/gemm_neon_4x16_unrolled.cpp CMakeLists.txt tests/test_correctness.cpp bench/bench_main.cpp
git commit -m "perf: explicit K-unrolling to expose FMA pipeline parallelism

Unrolls the inner K loop by 4 with 16 independent B-loads per unrolled
group. The 16 C-accumulators already provide ILP; the unroll expands
the scheduler's instruction window so more already-independent FMAs
can simultaneously be in flight.

Measured on 512x512x512 GEMM: [fill in actual improvement here]."
```

---

## Task 13: README with results table

**Spec commit:** #13 `docs: README with results table, peak analysis, what I learned`

**Files:**
- Modify: `README.md`

**Teaching note:** This is the recruiter-facing artifact. A skim-in-60-seconds README beats a 5000-word writeup. The results table with %-of-peak is the number that anchors everything. The "what I learned" section is optional but signals self-awareness.

- [ ] **Step 1: Run benchmarks and capture numbers**

Run:
```bash
cd /Users/evantakahashi/simd-transformer-kernels
./build/bench_main --benchmark_format=console | tee bench-results.txt
```
Expected: full benchmark table on stdout. Save it; you'll paste the numbers into the README.

- [ ] **Step 2: Rewrite `README.md`**

Replace `README.md` with (inserting YOUR measured numbers where marked):
```markdown
# simd-transformer-kernels

Hand-vectorized SIMD kernels for the compute core of a neural-network linear
layer (`y = x @ W.T + b`), written from scratch in C++ using ARM NEON
intrinsics on Apple Silicon. No BLAS, no auto-vectorization; every FMA is
deliberate.

## TL;DR results (Apple M3 Pro, FP32)

Theoretical single-P-core peak: ~61 GFLOPs/s (4 lanes × 2 FMA pipes × 2 FLOPs × 3.8 GHz).

### GEMM, 512 × 512 × 512

| Kernel              | GFLOPs/s | vs scalar | % of peak |
|---------------------|----------|-----------|-----------|
| scalar              | [X.X]    | 1.0×      | [X]%      |
| neon_naive          | [X.X]    | [X.X]×    | [X]%      |
| neon_4x16           | [X.X]    | [X.X]×    | [X]%      |
| neon_4x16_unrolled  | [X.X]    | [X.X]×    | [X]%      |

*(replace bracketed values with your measured numbers from `./build/bench_main`)*

### GEMV, 32 × 768 (one GPT-2-MLP input row)

| Kernel       | GFLOPs/s | vs scalar |
|--------------|----------|-----------|
| scalar       | [X.X]    | 1.0×      |
| neon         | [X.X]    | [X.X]×    |

## Design

See [docs/superpowers/specs/2026-04-18-simd-linear-layer-design.md](docs/superpowers/specs/2026-04-18-simd-linear-layer-design.md) for full technical detail: register blocking scheme, NEON register layout, arithmetic intensity derivation, benchmark methodology.

## Key ideas

- **Register blocking (4×16 tile)**: keep a 4-row × 16-column slab of C in 16 NEON registers for the full inner K loop. Every K-step: 4 A-broadcasts + 4 B-vector-loads → 16 vector FMAs (128 FLOPs). Arithmetic intensity jumps from ~0.25 to ~1.6 FLOP/byte, crossing from memory-bound to compute-bound.
- **Honest baselines**: scalar reference kernels are compiled with `-O2 -fno-tree-vectorize -fno-slp-vectorize` so "× vs scalar" speedup reflects real SIMD gains, not "NEON vs clang-auto-vectorized-NEON".
- **Independent verification**: all kernels are checked against numpy-generated fixtures (fixed-seed, committed as binary blobs) with ≤1e-5 relative-error tolerance. Edge-shape tests cover non-multiple-of-tile dimensions.
- **Measurement discipline**: google-benchmark handles warmup, auto-tuned iteration count, and statistical stability; `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)` biases the macOS scheduler toward a P-core.

## Build

```bash
cmake -B build
cmake --build build -j
ctest --test-dir build
./build/bench_main
```

Requires: clang++, CMake ≥3.20, Python 3 + numpy (for fixture regeneration).

## Regenerate fixtures

```bash
python3 scripts/gen_fixtures.py
```

## What I learned

- *(fill in 3-5 bullets: what surprised you, what you'd do differently, what the speedup staircase actually looked like. Optional but a strong signal.)*

## What's not here (future work)

- Cache blocking / packing — register blocking suffices for tested shapes (K ≤ 4096).
- FP16 path (`float16x8_t`, ARMv8.2-A native FP16).
- Fused bias + activation (GELU/ReLU) as epilogue.
- Multi-threading.
- x86 AVX2/AVX-512 port (same kernel structure, different intrinsics).
```

- [ ] **Step 3: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add README.md
git commit -m "docs: README with results table, peak analysis, what I learned

Recruiter-facing artifact. Results table for 512x512x512 GEMM and
32x768 GEMV with measured GFLOPs, speedup, and % of theoretical peak.
Links to design doc; summarizes key ideas (register blocking, honest
baselines, numpy verification, measurement discipline)."
```

---

## Task 14 (optional): GitHub Actions CI

**Spec commit:** #15 `ci: GitHub Actions workflow running tests on macos-latest`

**Files:**
- Create: `.github/workflows/ci.yml`

**Teaching note:** A green CI badge on a portfolio repo is worth more than its weight in actual testing value. It proves the project builds and tests pass from a clean checkout on hardware the author doesn't control. Optional; skip if time-constrained.

- [ ] **Step 1: Create `.github/workflows/ci.yml`**

Create `/Users/evantakahashi/simd-transformer-kernels/.github/workflows/ci.yml`:
```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  build-and-test:
    runs-on: macos-latest  # Apple Silicon GitHub runners (M1 Pro as of 2024)
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install numpy for fixture regeneration
        run: pip install numpy

      - name: Regenerate fixtures (sanity check)
        run: python3 scripts/gen_fixtures.py

      - name: Verify fixtures match committed blobs
        run: |
          if ! git diff --exit-code tests/fixtures/; then
            echo "::error::Fixture bytes differ from committed blobs — regenerator nondeterminism?"
            exit 1
          fi

      - name: Configure
        run: cmake -B build -DCMAKE_BUILD_TYPE=Release

      - name: Build
        run: cmake --build build -j

      - name: Test
        run: ctest --test-dir build --output-on-failure

      - name: Run benchmarks (smoke)
        run: ./build/bench_main --benchmark_min_time=0.1s
```

- [ ] **Step 2: Commit**

```bash
cd /Users/evantakahashi/simd-transformer-kernels
git add .github/workflows/ci.yml
git commit -m "ci: GitHub Actions workflow running tests on macos-latest

Builds, tests, and smoke-benchmarks on every push to main. Also verifies
that regenerating fixtures produces byte-identical blobs (catches
regenerator nondeterminism)."
```

---

## Self-review (run before handing off to execution)

Performed after writing this plan:

1. **Spec coverage:**
   - §3 scope (GEMV + 4 GEMM variants, FP32, single-thread) → covered in Tasks 4, 6, 8, 10, 11, 12. ✓
   - §4 repo layout → matches file structure table at top of plan. ✓
   - §5.2 GEMV design (horizontal reduction, K-tail handling) → Task 6. ✓
   - §5.3 GEMM 4×16 register blocking (16-reg C tile, intrinsics) → Task 10. ✓
   - §5.4 K-unrolled variant (manual unroll, rationale) → Task 12. ✓
   - §5.5 alignment + restrict → Task 3 (alignment), Task 4 headers (`__restrict__`). ✓
   - §6 benchmark methodology (google-benchmark, shape sweep, QoS hint, anti-vectorize for scalar) → Tasks 2, 4, 7, 9, 12. ✓
   - §7 correctness strategy (numpy fixtures, edge shapes, tolerance) → Tasks 5, 11, 12. ✓
   - §8 commit plan → matches task-to-commit mapping. ✓
   - §9 pedagogy checkpoints → embedded as "Checkpoint for learner" blocks after Tasks 7, 10. ✓

2. **Placeholder scan:** Remaining bracketed items are all labeled `[fill in actual measured numbers]` or `[X.X]`, used only in commit-message bodies and the README results table where numbers come from the learner's run — these are intentional "fill in with your measurement" slots, not plan failures. No TODO/TBD in technical content.

3. **Type consistency:** Kernel signatures in `include/skt/gemv.hpp` and `include/skt/gemm.hpp` match the function bodies in Tasks 4, 6, 8, 10, 11, 12 and the benchmark registrations in Tasks 7, 9, 10, 12. `AlignedBuffer::get()` used consistently across benchmarks. `FIXTURES` array defined in Task 5 referenced identically in Tasks 6, 8, 10, 12.

Plan is complete and consistent. Proceeding to execution handoff.
