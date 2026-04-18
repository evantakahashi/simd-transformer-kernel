#include <gtest/gtest.h>
#include "skt/common.hpp"
#include "skt/gemv.hpp"
#include "skt/gemm.hpp"

#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <random>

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
    const std::string path = std::string("tests/fixtures/") + spec.name + ".bin";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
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
        if (spec.name == std::string("square")) continue;
        if (spec.name == std::string("long_k")) continue;
        SCOPED_TRACE(spec.name);
        Fixture fx = load_fixture(spec);
        std::vector<f32> x(fx.K);
        for (int k = 0; k < fx.K; ++k) x[k] = fx.B[k * fx.N + 0];
        std::vector<f32> y(fx.M, 0.0f);
        skt::gemv_scalar(fx.A.data(), x.data(), y.data(), fx.M, fx.K);
        std::vector<f32> y_ref(fx.M);
        for (int i = 0; i < fx.M; ++i) y_ref[i] = fx.C_ref[i * fx.N + 0];
        EXPECT_TRUE(close(y, y_ref));
    }
}

TEST(GemvNeon, MatchesNumpyOnTinyAndMlp) {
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
