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
