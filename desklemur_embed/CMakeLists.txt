# SPDX-License-Identifier: MIT
# Copyright (c) 2026 desklemur-dev

# Generic GGUF embedding, reranking, multimodal (libmtmd), and quantization library:
# desklemur_embed.cpp linked statically against an unmodified llama.cpp checkout.
# Configure with -DLLAMA_CPP_DIR=/path/to/llama.cpp [-DDESK_EMBED_LLAMA_COMMIT=<sha>].
cmake_minimum_required(VERSION 3.19)
project(desklemur_embed VERSION 2.0.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    # Keep std::mutex runtime-compatible with machines carrying an older msvcp140.dll (< 14.40)
    # when compiled with VS 2022 17.10+ (MSVC 19.40+).
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "LLAMA_CPP_DIR is required (path to an unmodified llama.cpp checkout)")
endif()
if(NOT DESK_EMBED_LLAMA_COMMIT)
    set(DESK_EMBED_LLAMA_COMMIT "unknown")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
# libmtmd alone (not the tools tree), without video (it would run ffmpeg) or subprocess support.
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_library(desklemur_embed SHARED desklemur_embed.cpp)
target_link_libraries(desklemur_embed PRIVATE mtmd llama)
target_compile_definitions(desklemur_embed PRIVATE DESK_EMBED_LLAMA_COMMIT="${DESK_EMBED_LLAMA_COMMIT}")
set_target_properties(desklemur_embed PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(WIN32)
    # Keep desklemur_embed.dll (no "lib" prefix) under MinGW/Clang-GNU as well as MSVC.
    set_target_properties(desklemur_embed PROPERTIES PREFIX "")
endif()
# Export only desk_embed_*: static llama_* / ggml_* symbols stay hidden so they never clash
# with another llama.cpp instance loaded in the same process.
if(APPLE)
    target_link_options(desklemur_embed PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.txt")
elseif(UNIX)
    target_link_options(desklemur_embed PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endif()
