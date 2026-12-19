cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0091 NEW)

if(CMAKE_HOST_APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum supported macOS")
endif()
project(desklemur_bge VERSION 1.0.0 LANGUAGES C CXX)

set(DESK_BGE_LLAMA_SOURCE "" CACHE PATH "Prepared and verified, private llama.cpp source")
option(DESK_BGE_PORTABLE_CPU "Use no system Accelerate on Apple" OFF)

if(NOT EXISTS "${DESK_BGE_LLAMA_SOURCE}/.desklemur-bge-prepared")
    message(FATAL_ERROR "Use scripts/build_native_bge.py to prepare the pinned llama.cpp snapshot")
endif()
if(NOT APPLE AND NOT WIN32 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The private encoder build supports macOS, Windows and Linux only")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS OFF)

if(WIN32)
    if(NOT MSVC)
        message(FATAL_ERROR "Use the MSVC or clang-cl toolchain, not MinGW")
    endif()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_definitions(WINVER=0x0A00 _WIN32_WINNT=0x0A00)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "Use Clang with LLVM libc++, compiler-rt and LLVM libunwind")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-stdlib=libc++>")
    add_link_options(-stdlib=libc++ -rtlib=compiler-rt -unwindlib=libunwind)
elseif(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET STREQUAL "14.0")
    message(FATAL_ERROR "The private encoder has a pinned macOS 14.0 deployment target")
endif()

function(desk_bge_off)
    foreach(var IN LISTS ARGN)
        set(${var} OFF CACHE BOOL "Disabled in the private embedding library" FORCE)
    endforeach()
endfunction()

desk_bge_off(
    BUILD_SHARED_LIBS LLAMA_USE_SYSTEM_GGML
    LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES
    LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI LLAMA_USE_PREBUILT_UI
    LLAMA_BUILD_MTMD LLAMA_OPENSSL LLAMA_SUBPROCESS LLAMA_LLGUIDANCE
    GGML_BUILD_TESTS GGML_BUILD_EXAMPLES GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS
    GGML_NATIVE GGML_OPENMP GGML_OPENMP_FETCH GGML_CPU_KLEIDIAI GGML_CPU_HBM
    GGML_METAL GGML_CUDA GGML_HIP GGML_MUSA GGML_VULKAN GGML_WEBGPU GGML_SYCL
    GGML_RPC GGML_OPENCL GGML_CANN GGML_ZDNN GGML_VIRTGPU GGML_HEXAGON GGML_ZENDNN
    GGML_SSE42 GGML_AVX GGML_AVX2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI
    GGML_AVX512_VNNI GGML_AVX512_BF16 GGML_BMI2 GGML_FMA GGML_F16C
    GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16
)
set(GGML_CPU ON CACHE BOOL "Use the private GGML CPU backend" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "Use the MIT CPU SGEMM kernel covered by our notice" FORCE)

if(APPLE AND NOT DESK_BGE_PORTABLE_CPU)
    set(GGML_ACCELERATE ON CACHE BOOL "Use Apple system Accelerate" FORCE)
    set(GGML_BLAS ON CACHE BOOL "Use Apple system BLAS" FORCE)
    set(GGML_BLAS_VENDOR Apple CACHE STRING "Require system BLAS" FORCE)
    add_compile_definitions(DESK_BGE_ACCELERATE_CONTIG_KQ)
else()
    desk_bge_off(GGML_ACCELERATE GGML_BLAS)
endif()

add_subdirectory("${DESK_BGE_LLAMA_SOURCE}" private_llama EXCLUDE_FROM_ALL)
add_library(desklemur_bge SHARED bge_bridge.cpp)
target_link_libraries(desklemur_bge PRIVATE llama)
target_compile_definitions(desklemur_bge PRIVATE DESK_BGE_BUILD_DLL)

if(APPLE AND NOT DESK_BGE_PORTABLE_CPU)
    if(NOT TARGET ggml-blas)
        message(FATAL_ERROR "Apple system Accelerate BLAS was not configured")
    endif()
    target_compile_definitions(desklemur_bge PRIVATE DESK_BGE_APPLE_ACCELERATE)
endif()

if(WIN32)
    target_compile_options(desklemur_bge PRIVATE /W4 /utf-8)
elseif(APPLE)
    target_compile_options(desklemur_bge PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(desklemur_bge PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.apple")
else()
    target_compile_options(desklemur_bge PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(desklemur_bge PRIVATE
        "LINKER:--exclude-libs,ALL"
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.elf"
        "LINKER:-z,defs"
    )
endif()

# Keep the only shipped binary in a deterministic location across generators.
set_target_properties(desklemur_bge PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/artifact/$<0:>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/artifact/$<0:>"
    SKIP_BUILD_RPATH ON
    INSTALL_RPATH ""
)
