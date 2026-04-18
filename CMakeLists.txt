cmake_minimum_required(VERSION 3.20)
project(simd_transformer_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(SKT_RELEASE_FLAGS -O3 -march=native -ffast-math -funroll-loops)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    message(FATAL_ERROR
        "This project targets AArch64 NEON. Detected ${CMAKE_SYSTEM_PROCESSOR}. "
        "Port to x86 is planned as a follow-up (AVX2/AVX-512).")
endif()

message(STATUS "SKT: building for ${CMAKE_SYSTEM_PROCESSOR}")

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

# ---- Core library (common helpers, used by bench and tests) ----
add_library(skt_common STATIC src/common.cpp)
target_include_directories(skt_common PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_compile_options(skt_common PRIVATE ${SKT_RELEASE_FLAGS})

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

# ---- NEON kernels ----
add_library(skt_neon STATIC
    src/gemv_neon.cpp
    src/gemm_neon_naive.cpp
)
target_link_libraries(skt_neon PUBLIC skt_common)
target_compile_options(skt_neon PRIVATE ${SKT_RELEASE_FLAGS})

# ---- Stub targets (will gain real sources in later tasks) ----
add_executable(bench_main bench/bench_main.cpp)
target_link_libraries(bench_main PRIVATE skt_scalar skt_neon benchmark::benchmark)
target_compile_options(bench_main PRIVATE ${SKT_RELEASE_FLAGS})

add_executable(tests_main tests/test_correctness.cpp)
target_link_libraries(tests_main PRIVATE skt_scalar skt_neon gtest gtest_main)
target_compile_options(tests_main PRIVATE ${SKT_RELEASE_FLAGS})

# Copy fixtures next to the test binary so it can open them with a relative path.
add_custom_command(TARGET tests_main POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/tests/fixtures
        $<TARGET_FILE_DIR:tests_main>/tests/fixtures
)

add_test(NAME correctness COMMAND tests_main)
