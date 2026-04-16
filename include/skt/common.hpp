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

namespace skt {

using f32 = float;

// Cache-line-aligned allocation. Apple Silicon uses 64-byte cache lines.
// Posix aligned_alloc requires size to be a multiple of alignment; we round up.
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
// pthread affinity API on macOS — but USER_INTERACTIVE QoS tells the
// scheduler the thread is latency-sensitive, which strongly biases toward
// P-cores in practice.
void hint_performance_core();

}  // namespace skt
