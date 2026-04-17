#include "skt/gemv.hpp"
#include <arm_neon.h>

namespace skt {

void gemv_neon(const f32* __restrict__ A,
               const f32* __restrict__ x,
               f32* __restrict__ y,
               int M, int K) {
    // TODO(you): implement using NEON intrinsics.
    //
    // For each row i in 0..M:
    //   - accumulate a 4-lane FMA of A[i, k..k+3] * x[k..k+3] across k
    //   - horizontally sum the 4-lane accumulator into a single scalar
    //   - handle the K % 4 tail with a scalar epilogue
    //   - write the scalar to y[i]
    //
    // For now: zero out y so the file compiles and we can see the test fail.
    const int K4 = K & ~3; // largest multiple of 4 ≤ K (clears the bottom 2 bits)

    for (int i = 0; i < M; ++i) {
        const f32* row = A + i * K;
        float32x4_t acc = vdupq_n_f32(0.0f);  // acc = (0, 0, 0, 0); the 4-lane accumulator
        for (int k = 0; k < K4; k+=4) {
            float32x4_t a_vec = vld1q_f32(row + k);   // a_vec = (row[k], row[k+1], row[k+2], row[k+3])                                                                                      
            float32x4_t x_vec = vld1q_f32(x + k);   // x_vec = (x[k],   x[k+1],   x[k+2], x[k+3])                                                                                        
            acc = vfmaq_f32(acc, a_vec, x_vec);       // acc += a_vec * x_vec, lanewise (one instruction, 4 FMAs)

        }
        f32 sum = vaddvq_f32(acc);
        for (int k = K4; k < K; ++k) {
            sum += row[k] * x[k];                                                                  
        }                                                                                          
   
        y[i] = sum;
    }

}

}  // namespace skt
