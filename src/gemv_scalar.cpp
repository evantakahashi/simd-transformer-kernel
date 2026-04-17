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
