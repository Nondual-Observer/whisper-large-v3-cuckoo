cmake_minimum_required(VERSION 3.18)
project(whisper_large_v3_cuckoo VERSION 1.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(CUCKOO_ENABLE_AVX2 "Enable x86_64 AVX2+FMA+F16C optimizations" ON)
option(CUCKOO_ENABLE_ARM_DOTPROD "Enable ARMv8.2-A+dotprod+fp16 / Apple M-series SDOT optimizations" ON)
option(CUCKOO_NATIVE_ARCH "Enable -march=native for server AVX-512/VNNI/CPU-specific instructions" OFF)
option(CUCKOO_USE_ACCELERATE "Use Apple Accelerate BLAS (AMX) for large-M encoder GEMM on macOS" ON)
option(CUCKOO_ENABLE_CUDA "Build native C++17 / CUDA GPU engine when CUDA Toolkit is present" ON)
option(CUCKOO_BUILD_TESTS "Build standalone C++17 SIMD & SPH3V30 self-test executable(s)" ON)

add_executable(cuckoo_whisper engine/cpu_cpp/main_whisper.cpp)
target_include_directories(cuckoo_whisper PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/cpu_cpp)

if(MSVC)
    target_compile_options(cuckoo_whisper PRIVATE /O2 /W3)
    if(CUCKOO_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "(AMD64|x86_64|X64)")
        target_compile_options(cuckoo_whisper PRIVATE /arch:AVX2)
    endif()
    set_property(TARGET cuckoo_whisper PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    target_compile_options(cuckoo_whisper PRIVATE -O3 -Wall -Wextra -Wno-unused-function)
    if(CUCKOO_NATIVE_ARCH)
        target_compile_options(cuckoo_whisper PRIVATE -march=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|amd64)" AND CUCKOO_ENABLE_AVX2)
        target_compile_options(cuckoo_whisper PRIVATE -mavx2 -mfma -mf16c)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64|ARM64)" AND APPLE AND CUCKOO_ENABLE_ARM_DOTPROD)
        target_compile_options(cuckoo_whisper PRIVATE -mcpu=apple-m1)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64|ARM64)" AND NOT APPLE AND CUCKOO_ENABLE_ARM_DOTPROD)
        target_compile_options(cuckoo_whisper PRIVATE -march=armv8.2-a+dotprod+fp16)
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(cuckoo_whisper PRIVATE Threads::Threads)

if(APPLE AND CUCKOO_USE_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(ACCELERATE_FRAMEWORK)
        target_compile_definitions(cuckoo_whisper PRIVATE CUCKOO_USE_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
        target_link_libraries(cuckoo_whisper PRIVATE ${ACCELERATE_FRAMEWORK})
    endif()
endif()

if(CUCKOO_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)

        add_library(cuckoo_cuda_core OBJECT engine/cuda_cpp/cuckoo_whisper_cuda.cu)
        target_include_directories(cuckoo_cuda_core PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/cuda_cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/cpu_cpp)
        target_compile_options(cuckoo_cuda_core PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

        add_executable(cuckoo_whisper_cuda
            engine/cuda_cpp/main_whisper_cuda.cpp
            $<TARGET_OBJECTS:cuckoo_cuda_core>)
        target_include_directories(cuckoo_whisper_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/cuda_cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/cpu_cpp)
        target_link_libraries(cuckoo_whisper_cuda PRIVATE
            CUDA::cudart
            CUDA::cublas
            Threads::Threads)

        add_library(cuckoo_whisper_cuda_shared SHARED $<TARGET_OBJECTS:cuckoo_cuda_core>)
        set_target_properties(cuckoo_whisper_cuda_shared PROPERTIES OUTPUT_NAME cuckoo_whisper_cuda)
        target_link_libraries(cuckoo_whisper_cuda_shared PRIVATE
            CUDA::cudart
            CUDA::cublas
            Threads::Threads)
    else()
        message(STATUS "CUDA compiler not found; building CPU engine only")
    endif()
endif()

if(CUCKOO_BUILD_TESTS)
    enable_testing()
    add_test(NAME whisper_cpu_self_test COMMAND cuckoo_whisper --self-test)
    if(CMAKE_CUDA_COMPILER)
        add_test(NAME whisper_cuda_self_test COMMAND cuckoo_whisper_cuda --self-test)
    endif()
endif()
