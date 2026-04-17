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
