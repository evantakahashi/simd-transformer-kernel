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
