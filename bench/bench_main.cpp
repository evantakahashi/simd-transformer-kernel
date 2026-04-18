#include <benchmark/benchmark.h>
#include "skt/common.hpp"
#include "skt/gemv.hpp"
#include "skt/gemm.hpp"

#include <cstdint>
#include <random>

using skt::f32;

namespace {

using GemvFn = void (*)(const f32*, const f32*, f32*, int, int);

void fill_random(f32* p, std::size_t n, uint64_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<f32> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
}

void bench_gemv(benchmark::State& state, GemvFn kernel, int M, int K) {
    skt::hint_performance_core();

    skt::AlignedBuffer A(std::size_t(M) * K);
    skt::AlignedBuffer x(K);
    skt::AlignedBuffer y(M);
    fill_random(A.get(), std::size_t(M) * K, 0xA1);
    fill_random(x.get(), K, 0xB2);

    for (auto _ : state) {
        kernel(A.get(), x.get(), y.get(), M, K);
        benchmark::DoNotOptimize(y.get());
    }
    state.counters["GFLOPs/s"] = benchmark::Counter(
        double(state.iterations()) * 2.0 * M * K,
        benchmark::Counter::kIsRate,
        benchmark::Counter::OneK::kIs1000);
}

}  // namespace

#define REGISTER_GEMV(TAG, KERNEL, M, K)                                      \
    BENCHMARK_CAPTURE(bench_gemv, TAG##_##M##x##K, &KERNEL, M, K)             \
        ->Unit(benchmark::kMicrosecond);

#define FOR_EACH_GEMV(TAG, KERNEL) \
    REGISTER_GEMV(TAG, KERNEL,  1,   64)  \
    REGISTER_GEMV(TAG, KERNEL, 32,  768)  \
    REGISTER_GEMV(TAG, KERNEL,  1, 4096)

FOR_EACH_GEMV(scalar, skt::gemv_scalar)
FOR_EACH_GEMV(neon,   skt::gemv_neon)

// ---- GEMM benchmarks --------------------------------------------------

namespace {

using GemmFn = void (*)(const f32*, const f32*, f32*, int, int, int);

void bench_gemm(benchmark::State& state, GemmFn kernel, int M, int N, int K) {
    skt::hint_performance_core();

    skt::AlignedBuffer A(std::size_t(M) * K);
    skt::AlignedBuffer B(std::size_t(K) * N);
    skt::AlignedBuffer C(std::size_t(M) * N);
    fill_random(A.get(), std::size_t(M) * K, 0xA1);
    fill_random(B.get(), std::size_t(K) * N, 0xB2);

    for (auto _ : state) {
        kernel(A.get(), B.get(), C.get(), M, N, K);
        benchmark::DoNotOptimize(C.get());
    }
    state.counters["GFLOPs/s"] = benchmark::Counter(
        double(state.iterations()) * 2.0 * M * N * K,
        benchmark::Counter::kIsRate,
        benchmark::Counter::OneK::kIs1000);
}

}  // namespace

#define REGISTER_GEMM(TAG, KERNEL, M, N, K)                                    \
    BENCHMARK_CAPTURE(bench_gemm, TAG##_##M##x##N##x##K, &KERNEL, M, N, K)     \
        ->Unit(benchmark::kMillisecond);

#define FOR_EACH_GEMM(TAG, KERNEL)                    \
    REGISTER_GEMM(TAG, KERNEL, 512,  512,  512)       \
    REGISTER_GEMM(TAG, KERNEL,  32, 3072,  768)       \
    REGISTER_GEMM(TAG, KERNEL,  64,   64, 4096)

FOR_EACH_GEMM(scalar,     skt::gemm_scalar)
FOR_EACH_GEMM(neon_naive, skt::gemm_neon_naive)

BENCHMARK_MAIN();
