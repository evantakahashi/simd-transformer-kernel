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
