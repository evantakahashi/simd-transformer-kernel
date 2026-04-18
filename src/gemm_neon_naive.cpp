#include "skt/gemm.hpp"
#include <arm_neon.h>

namespace skt {

// Naive NEON GEMM: vectorize the K dimension only, one output at a time.
// Applies the gemv_neon dot-product pattern independently to every C[i, j].
//
// Intentionally suboptimal — it establishes a baseline that the register-
// blocked kernel (Task 10) will beat by another ~2x. The weakness is that
// every iteration of the inner loop pays a "gather" tax to collect 4
// column-strided values of B into a contiguous buffer before vector-loading.
// Arithmetic intensity stays at ~0.25 FLOP/byte — memory-bandwidth bound.

void gemm_neon_naive(const f32* __restrict__ A,
                     const f32* __restrict__ B,
                     f32* __restrict__ C,
                     int M, int N, int K) {
    // Largest multiple of 4 ≤ K (clears the bottom 2 bits via bitwise AND).
    // Vector loop runs over [0, K4); scalar epilogue handles [K4, K).
    const int K4 = K & ~3;

    // Outer loop: one row of A at a time (= one row of output C).
    for (int i = 0; i < M; ++i) {

        // Inner-outer loop: one column of B at a time (= one element of C).
        // The pair (i, j) picks which output cell we're producing.
        for (int j = 0; j < N; ++j) {

            // Fresh 4-lane accumulator for THIS (i, j) output. Each of the
            // 4 lanes will hold an independent partial sum while we stream
            // through K; we collapse them to one scalar after the K loop.
            float32x4_t acc = vdupq_n_f32(0.0f);

            // Pointer to the start of row i of A. Row-major means row i
            // begins at offset i*K. Lets us write a_row[k] (clean) instead
            // of A[i*K + k] (noisy). Same address either way.
            const f32* a_row = A + i * K;

            // ---- Vector inner K loop: process 4 K-values per iteration. ----
            for (int k = 0; k < K4; k += 4) {

                // Load 4 contiguous A values: A[i, k..k+3].
                // Easy — A is row-major, so these 4 floats sit back-to-back
                // in memory. vld1q_f32 reads them in one instruction.
                float32x4_t a_vec = vld1q_f32(a_row + k);

                // Gather the 4 B values we need: B[k..k+3, j].
                // Memory layout: B[k,j] is at offset k*N + j. Each next
                // k-value is N floats further along — these 4 values are
                // NOT contiguous in memory; they're strided by stride N.
                // vld1q_f32 only works on contiguous memory, so we can't
                // grab them directly. Workaround: copy them into a tiny
                // contiguous stack array first. 4 scalar loads + 4 stores
                // just to pack them — this is the "gather tax."
                f32 b_scratch[4] = {
                    B[(k + 0) * N + j],   // value at row k+0, column j
                    B[(k + 1) * N + j],   // value at row k+1, column j
                    B[(k + 2) * N + j],   // value at row k+2, column j
                    B[(k + 3) * N + j],   // value at row k+3, column j
                };

                // Now b_scratch IS contiguous (it's a plain 4-float array
                // on the stack), so vector-load it into a NEON register.
                // b_vec ends up holding (B[k,j], B[k+1,j], B[k+2,j], B[k+3,j]).
                float32x4_t b_vec = vld1q_f32(b_scratch);

                // Lanewise fused multiply-add: for each lane l in 0..3,
                //     acc[l] = acc[l] + a_vec[l] * b_vec[l]
                // That's 4 multiplies + 4 adds = 8 FLOPs in ONE instruction.
                // vfmaq_f32 returns a new value; it does NOT mutate acc —
                // we MUST assign the result back. Dropping the assignment
                // is the #1 SIMD bug and produces all-zero output.
                acc = vfmaq_f32(acc, a_vec, b_vec);
            }

            // ---- Horizontal reduction: 4 lanes → 1 scalar. ----
            // Done ONCE, after the K loop is complete. Putting this inside
            // the K loop would collapse the 4 independent partial sums into
            // one scalar every iteration — destroying the lane parallelism
            // and making the kernel no faster than scalar code.
            f32 sum = vaddvq_f32(acc);

            // ---- Scalar tail: handle the 0-3 leftover K-values. ----
            // Runs zero iterations when K is a multiple of 4 (all our test
            // fixtures: K = 64, 768, 512, 4096). Still correct for odd K —
            // production habit to always include the tail.
            for (int k = K4; k < K; ++k) {
                sum += a_row[k] * B[k * N + j];
            }

            // ---- Store the finished dot product to C[i, j]. ----
            // Row-major indexing: row i is at offset i*N, column j adds j more.
            C[i * N + j] = sum;
        }
    }
}

}  // namespace skt
