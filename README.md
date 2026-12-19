# DeskLemurOS_BGE_Native

Standalone, MIT-licensed C/C++ native embedding, reranking, multimodal, and
quantization cores built on **`llama.cpp` + `GGML`** for **DeskLemurOS** (and
for direct standalone use in any C, C++, Rust, Python, or Node.js project).

This repository ships two independent CMake targets with strict symbol
isolation (so internal `llama.cpp` / `GGML` symbols never collide with another
`llama.cpp` runtime loaded in the same host process):

| Target | Directory | C ABI | `llama.cpp` requirement | Best for |
| --- | --- | --- | --- | --- |
| **`desklemur_embed`** *(recommended, new in v2.0.0)* | [`desklemur_embed/`](desklemur_embed/) | `desk_embed_*` (ABI v4) | **Unmodified** `llama.cpp` (e.g. `v1.2+` with `llama_batch_ext` & `libmtmd`) — **no patches** | Any GGUF embedding model (`BGE-M3`, `Qwen3-Embedding`, `EmbeddingGemma 2`, Llama/Mistral embedders), cross-encoder rerankers (`bge-reranker-v2-m3`, `Qwen3-Reranker`), image/audio `mmproj` embeddings, and GGUF quantization (`q8_0`, `f16`, `q4_k_m`). |
| **`desklemur_bge`** *(pinned FP32 BGE-M3)* | [`.`](./) | `desk_bge_*` (ABI v1) | Pinned `llama.cpp 0.7.0-dev` + 2 hash-pinned patches | Exact byte-deterministic FP32 `BAAI/bge-m3` with all 8,194 XLM-RoBERTa position rows (`desklemur.xlm_roberta.full_positions`) and strict fail-closed GGUF verification. |

This repository contains the pure C/C++ core sources, CMake files, symbol
export scripts, patches, and third-party license notices only. The DeskLemurOS
desktop application, app release scripts, upstream `llama.cpp` source trees,
compiled binaries, and GGUF model weights are not included here.

See [CHANGELOG.md](CHANGELOG.md) for release history.

---

## 1. Generic Core: `desklemur_embed` (Recommended)

[`desklemur_embed/`](desklemur_embed/) wraps unmodified `llama.cpp` and
`libmtmd` behind a small, self-contained C ABI ([desklemur_embed.h](desklemur_embed/desklemur_embed.h)):

- **Any GGUF embedding model**: Supports `mean` (`1`), `CLS` (`2`), `last`-token
  (`3`), or model-default (`-1`) sentence pooling — works out of the box with
  `BGE-M3`, `Qwen3-Embedding`, `EmbeddingGemma 2`, `E5`, `Nomic`, and other
  encoder or decoder-only embedding GGUFs loaded by `llama.cpp`.
- **Packed multi-sequence batching**: `desk_embed_encode_batch()` packs up to
  32 sequences per forward pass (`kv_unified = true`) and outputs L2-normalized
  vectors contiguously.
- **Cross-encoder reranking**: `desk_embed_reranker_open()` +
  `desk_embed_rerank()` runs `LLAMA_POOLING_TYPE_RANK` models such as
  `bge-reranker-v2-m3` and `Qwen3-Reranker` (preserving embedded `"rerank"`
  chat templates and trailing prompt tokens when truncating long documents).
- **Multimodal image & audio embeddings**: `desk_embed_media_open()` loads a
  model's `mmproj` projector via `libmtmd` (`DESK_EMBED_MEDIA_IMAGE`,
  `DESK_EMBED_MEDIA_AUDIO`) and embeds RGB buffers (`desk_embed_encode_image`),
  mono float PCM audio (`desk_embed_encode_audio`), or media files
  (`desk_embed_encode_file` for JPEG/PNG/BMP/GIF/WAV/MP3/FLAC).
- **Built-in GGUF quantization**: `desk_embed_quantize()` converts GGUFs to
  `q8_0`, `f16`, or `q4_k_m`.
- **GPU & CPU backends**: Uses standard `llama.cpp` / `GGML` CMake flags
  (`GGML_METAL`, `GGML_CUDA`, `GGML_VULKAN`, or CPU) with static linking
  (`BUILD_SHARED_LIBS=OFF`) and `gpu_layers` passed at runtime.

### Build `desklemur_embed` (standalone CMake)

Point `-DLLAMA_CPP_DIR` to an unmodified `llama.cpp` checkout (compatible with
`llama_batch_ext` and `libmtmd`, such as `llama.cpp` `v1.2+`):

```bash
# macOS (Metal GPU + CPU)
cmake -S desklemur_embed -B build-embed \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DGGML_METAL=ON
cmake --build build-embed --config Release --target desklemur_embed --parallel

# Linux / Windows (CPU or pass -DGGML_CUDA=ON / -DGGML_VULKAN=ON)
cmake -S desklemur_embed -B build-embed \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build-embed --config Release --target desklemur_embed --parallel
```

> **Note on Vulkan binaries**: macOS Metal and CPU builds carry only permissive
> licenses. If you distribute a binary built with `-DGGML_VULKAN=ON`, review the
> Vulkan section in [desklemur_embed/THIRD_PARTY_NOTICES.txt](desklemur_embed/THIRD_PARTY_NOTICES.txt)
> and include the Shaderc/glslang/SPIRV notices alongside your binary.

### Use `desklemur_embed` from Python (`ctypes`, stdlib only)

```python
import ctypes

lib = ctypes.CDLL("./build-embed/libdesklemur_embed.dylib")  # .so on Linux, desklemur_embed.dll on Windows
lib.desk_embed_abi_version.restype = ctypes.c_uint32
lib.desk_embed_error.restype = ctypes.c_char_p
lib.desk_embed_open.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
lib.desk_embed_open.restype = ctypes.c_void_p
lib.desk_embed_dimension.argtypes = [ctypes.c_void_p]
lib.desk_embed_dimension.restype = ctypes.c_int32
lib.desk_embed_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
lib.desk_embed_encode.restype = ctypes.c_int32
lib.desk_embed_reranker_open.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
lib.desk_embed_reranker_open.restype = ctypes.c_void_p
lib.desk_embed_rerank.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
lib.desk_embed_rerank.restype = ctypes.c_int32
lib.desk_embed_close.argtypes = [ctypes.c_void_p]

# 1) Text embeddings (works with BGE-M3, Qwen3-Embedding, EmbeddingGemma 2, etc.)
# pooling=-1 uses model default (or 1=mean, 2=CLS, 3=last); gpu_layers=-1 offloads all layers.
emb = lib.desk_embed_open(b"/path/to/embedding-model.gguf", 4, -1, -1, 0)
if not emb:
    raise RuntimeError(lib.desk_embed_error().decode("utf-8"))
try:
    dim = lib.desk_embed_dimension(emb)
    text = "DeskLemurOS generic GGUF embedding".encode("utf-8")
    out = (ctypes.c_float * dim)()
    if lib.desk_embed_encode(emb, text, len(text), out, dim) != 0:
        raise RuntimeError(lib.desk_embed_error().decode("utf-8"))
    print(f"{dim}-d L2-normalized embedding[:4]:", list(out[:4]))
finally:
    lib.desk_embed_close(emb)

# 2) Cross-encoder reranking (e.g. bge-reranker-v2-m3 or Qwen3-Reranker)
rr = lib.desk_embed_reranker_open(b"/path/to/reranker-model.gguf", 4, -1, 0)
if not rr:
    raise RuntimeError(lib.desk_embed_error().decode("utf-8"))
try:
    q = "What is Direct Plasticity?".encode("utf-8")
    d = "Direct Plasticity modifies internal computational state directly.".encode("utf-8")
    score = ctypes.c_float()
    if lib.desk_embed_rerank(rr, q, len(q), d, len(d), ctypes.byref(score)) != 0:
        raise RuntimeError(lib.desk_embed_error().decode("utf-8"))
    print("rerank score:", score.value)
finally:
    lib.desk_embed_close(rr)
```

For batch encoding (`desk_embed_encode_batch`), multimodal image/audio
(`desk_embed_media_open`, `desk_embed_encode_image`, `desk_embed_encode_audio`,
`desk_embed_encode_file`), and GGUF quantization (`desk_embed_quantize`), see
the documented signatures in [desklemur_embed/desklemur_embed.h](desklemur_embed/desklemur_embed.h).

---

## 2. Pinned FP32 Full-Position BGE-M3 Bridge: `desklemur_bge` (Root)

The root directory keeps the original strict `desklemur_bge` bridge (C ABI v1)
for reproducible FP32 `BAAI/bge-m3` encoding with all 8,194 XLM-RoBERTa
position rows preserved (`desklemur.xlm_roberta.full_positions`), exact ERF
GELU, lazy mmap token embeddings, and Apple Accelerate contiguous K/Q support.

### Build `desklemur_bge` (standalone CMake against `llama.cpp 0.7.0-dev`)

```bash
cp -R /path/to/llama.cpp-0.7.0 /tmp/llama-prepared
git -C /tmp/llama-prepared apply \
  /path/to/bge_native/llama-cpp-bge-xlmr-exact.patch \
  /path/to/bge_native/llama-cpp-bge-apple-contiguous-kq.patch
touch /tmp/llama-prepared/.desklemur-bge-prepared

# macOS (AppleClang + Accelerate BLAS; add -DDESK_BGE_PORTABLE_CPU=ON for pure CPU)
cmake -S . -B build-bge \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DDESK_BGE_LLAMA_SOURCE=/tmp/llama-prepared
cmake --build build-bge --config Release --target desklemur_bge --parallel
```

- See [bge_bridge.h](bge_bridge.h) for the 8 exported `desk_bge_*` functions.
- See [MODEL-STAGING.md](MODEL-STAGING.md) for reproducing the 8,194-row FP32
  GGUF via [convert_bge_m3_full_positions.py](convert_bge_m3_full_positions.py).
- See [PORTABILITY-QA.txt](PORTABILITY-QA.txt) for platform ABI and dependency
  audit gates.

### Adapting for generative / causal LLMs

Because both CMake recipes statically link `llama.cpp` (`llama`) with hidden
internal symbols (`CXX_VISIBILITY_PRESET hidden` + linker export scripts), the
same standalone wrapper pattern can also wrap any `llama.cpp`-supported causal
LLM (Llama, Qwen, Gemma, Mistral, Phi, etc.) for text generation by setting
`context_params.embeddings = false`, driving `llama_decode()` +
`llama_sampler_*`, and exporting your C entry points in the linker export file.

---

## Files

| Path | Purpose |
| --- | --- |
| `desklemur_embed/desklemur_embed.h` | Generic embedder, reranker, multimodal, and quantizer C ABI header (`DESK_EMBED_ABI_VERSION = 4`). |
| `desklemur_embed/desklemur_embed.cpp` | Generic C++ implementation on unmodified `llama.cpp` public API and `libmtmd`. |
| `desklemur_embed/CMakeLists.txt` | Standalone CMake 3.19+ build for `desklemur_embed`. |
| `desklemur_embed/exports.txt`, `exports.map` | macOS / Linux linker export scripts (`desk_embed_*` only). |
| `desklemur_embed/THIRD_PARTY_NOTICES.txt` | Upstream notices for `llama.cpp`, `GGML`, `libmtmd`, `llamafile`, `stb_image`, `miniaudio`, `rotate-bits`, `xxHash`, and optional Vulkan components. |
| `bge_bridge.h`, `bge_bridge.cpp` | Pinned FP32 full-position BGE-M3 bridge (`DESK_BGE_ABI_VERSION = 1`). |
| `CMakeLists.txt` | Standalone CMake 3.22+ build for `desklemur_bge`. |
| `convert_bge_m3_full_positions.py` | Build-time overlay for `llama.cpp`'s `convert_hf_to_gguf.py` retaining all 8,194 XLM-R position rows. |
| `exports.apple`, `exports.elf` | macOS / Linux linker export scripts (`desk_bge_*` only). |
| `llama-cpp-bge-xlmr-exact.patch` | Hash-pinned patch for exact BGE-M3 XLM-RoBERTa positions, ERF GELU, lazy embeddings, and CLS pooling. |
| `llama-cpp-bge-apple-contiguous-kq.patch` | Hash-pinned patch ensuring contiguous K/Q operands for Apple Accelerate BLAS. |
| `MODEL-STAGING.md`, `PORTABILITY-QA.txt` | Pinned FP32 BGE-M3 conversion and portability audit notes. |
| `THIRD_PARTY_NOTICES.bge.txt`, `BGE-M3-MODEL-NOTICE.txt` | Upstream MIT notices for the pinned `desklemur_bge` runtime and `BAAI/bge-m3` / `XLM-RoBERTa` models. |
| `CHANGELOG.md`, `CONTRIBUTION.md`, `LICENSE` | Release history, attribution record, and MIT License. |

## Acknowledgments

Design & approval: **desklemur-dev**.

Development support (coding, review, publishing, and verification):
**OpenAI Codex**, **Anthropic Claude**, and **Google Antigravity (Gemini)**.

See [CONTRIBUTION.md](CONTRIBUTION.md) for detailed contribution records and
guidelines.

## License

This repository is licensed under the [MIT License](LICENSE).

Upstream runtime and model components referenced or linked by these bridges
remain under their respective permissive licenses; see
[desklemur_embed/THIRD_PARTY_NOTICES.txt](desklemur_embed/THIRD_PARTY_NOTICES.txt),
[THIRD_PARTY_NOTICES.bge.txt](THIRD_PARTY_NOTICES.bge.txt), and
[BGE-M3-MODEL-NOTICE.txt](BGE-M3-MODEL-NOTICE.txt). The separately
distributed DeskLemurOS desktop application has its own license.
