# DeskLemurOS_BGE_Native

Standalone C/C++ native bridge (`desklemur_bge`), CMake build recipe, symbol
export maps, full-position converter overlay, and hash-pinned `llama.cpp`
0.7.0-dev patches for **DeskLemurOS**.

Although the default configuration is strictly pinned to the FP32
`BAAI/bge-m3` text encoder for deterministic memory embeddings, the bridge
compiles and links the full **`llama.cpp` + `GGML`** runtime privately behind
a clean, zero-dependency C ABI shared library. The same build, symbol-hiding,
and wrapper architecture can be adapted for **other BERT/XLM-RoBERTa
embedding models, decoder-only LLM embedding models (Llama, Qwen, Gemma,
Mistral, etc.), and general causal LLMs** supported by `llama.cpp`.

This repository contains the native bridge source, CMake definition, symbol
export maps, converter overlay, hash-pinned patches, and upstream license
notices only. The DeskLemurOS desktop application, the pinned `llama.cpp`
source snapshot, compiled native libraries, build scripts, and GGUF model
weights are not included here.

## What works out of the box vs. other models & LLMs

| Target model class | Out-of-the-box status | What to change when adapting |
| --- | --- | --- |
| **Pinned `BAAI/bge-m3` FP32 full-position GGUF** | Supported directly (strict fail-closed validation) | None. Built and verified as-is. |
| **Other BERT / XLM-RoBERTa / RoBERTa encoders** (including quantized F16 / Q8_0 / Q4_* GGUFs, e.g. `bge-large`, `multilingual-e5`) | Supported by `llama.cpp` engine; blocked by strict `expected_gguf()` pin | Relax/parameterize `expected_gguf()` and constants (`width`, `max_context`, `vocab_size`, `pad_token`, `GGML_TYPE_F32`) in `bge_bridge.cpp`; read dimensions via `llama_model_n_embd_out()`, `llama_model_n_ctx_train()`, and `llama_vocab_n_tokens()`; set `pooling_type` (`CLS` / `MEAN`) as needed. |
| **Decoder-only LLM embedding models** (e.g. `Qwen3-Embedding`, `E5-Mistral`, `Llama` / `Gemma`-based GGUFs) | Supported by `llama.cpp` engine; patches do not affect non-BERT models | Relax `expected_gguf()` in `bge_bridge.cpp`, use `LLAMA_ATTENTION_TYPE_CAUSAL` (or `UNSPECIFIED`) and `LLAMA_POOLING_TYPE_LAST` (or `MEAN`), and call `llama_decode()` instead of `llama_encode()` when `!llama_model_has_encoder(model)`. Convert models with stock `llama.cpp`'s `convert_hf_to_gguf.py`. |
| **Generative / causal LLMs** (Llama, Qwen, Gemma, Mistral, Phi, etc. for text generation) | Supported by the embedded `llama.cpp` runtime & standalone CMake wrapper | Set `args.embeddings = false` in `reserve_context()`, drive `llama_decode()` + `llama_sampler_*` / `llama_get_logits_ith()`, add your generation entry points to `bge_bridge.h`, `exports.apple`, and `exports.elf`, and optionally enable GPU backends (`GGML_METAL`, `GGML_CUDA`, `GGML_VULKAN`) and `n_gpu_layers` in `CMakeLists.txt`. |

> **Why is the default binary strict?**  
> In `bge_bridge.cpp`, `expected_gguf()` intentionally fails closed unless the
> GGUF matches the exact DeskLemurOS FP32 BGE-M3 contract (architecture `bert`,
> revision `5617a9f61b028005a4858fdac845db406aefb181`, 389 FP32 tensors, 8,194
> position rows, and `desklemur.xlm_roberta.full_positions = true`). This
> prevents accidental silent vector drift against an existing embedding index.
> When repurposing the library for other models or LLMs, replace those checks
> with the validation rules appropriate for your target model family.

## Architecture highlights

- **Clean C ABI (`DESK_BGE_ABI_VERSION = 1`)**: Exports exactly 8 C symbols
  (`desk_bge_abi_version`, `desk_bge_error`, `desk_bge_open_ex`,
  `desk_bge_open`, `desk_bge_get_status`, `desk_bge_tokenize`,
  `desk_bge_encode`, `desk_bge_close`) with hidden default visibility and
  linker export scripts (`exports.apple`, `exports.elf`). Internal `llama.cpp`
  and `GGML` symbols never collide with another copy of `llama.cpp` loaded in
  the same host process.
- **Exact XLM-RoBERTa / BGE-M3 FP32 positions**: Preserves all 8,194 learned
  position rows at context length 8,192 (`desklemur.xlm_roberta.full_positions`),
  uses exact ERF GELU (`ggml_gelu_erf`), first-row CLS pooling, lazy mmap
  token-embedding loading, and Apple Accelerate contiguous K/Q support on macOS.
  The XLM-R full-position hooks are gated on `hparams.xlm_roberta_full_positions`
  so non-BERT LLM architectures in `llama.cpp` remain untouched.
- **Zero-copyleft, self-contained native build**: Links privately against the
  MIT-licensed `llama.cpp` / `GGML` CPU backend (including `llamafile`'s MIT
  SGEMM kernel), forbidding MinGW and GNU runtime libraries (`libstdc++`,
  `libgcc_s`, `libgomp`, `libgfortran`).

## Quick start: Build

### Option A — Release-audited build (from the full DeskLemurOS app checkout)

The offline build, SHA-256 verification, and binary-audit driver lives in the
full DeskLemurOS app checkout at `scripts/build_native_bge.py`. See
[PORTABILITY-QA.txt](PORTABILITY-QA.txt) for full macOS, Windows, and Linux
commands and ABI/runtime audit gates:

```bash
python3 scripts/build_native_bge.py \
  --llama-source /path/to/llama.cpp-0.7.0 \
  --build-dir /path/to/new-scratch \
  --output-dir /path/to/output \
  --expect-arch arm64
```

### Option B — Standalone CMake build (for independent use or custom LLMs)

1. Obtain a local copy of `llama.cpp` (pinned to `0.7.0-dev` if applying the
   two `.patch` files as-is; newer `llama.cpp` revisions can be used directly
   when adapting `bge_bridge.cpp` for other LLMs without the BGE-M3 patches).
2. Copy the `llama.cpp` source into a working directory, optionally apply the
   two patches, and create the marker file expected by `CMakeLists.txt`:

   ```bash
   cp -R /path/to/llama.cpp /tmp/llama-prepared
   # Optional: apply the BGE-M3 XLM-R patches (for llama.cpp 0.7.0-dev)
   git -C /tmp/llama-prepared apply \
     /path/to/bge_native/llama-cpp-bge-xlmr-exact.patch \
     /path/to/bge_native/llama-cpp-bge-apple-contiguous-kq.patch
   touch /tmp/llama-prepared/.desklemur-bge-prepared
   ```

3. Configure and build the shared library (`libdesklemur_bge.dylib` on macOS,
   `libdesklemur_bge.so` on Linux, `desklemur_bge.dll` on Windows):

   ```bash
   # macOS (AppleClang, with Apple Accelerate BLAS; add -DDESK_BGE_PORTABLE_CPU=ON for pure CPU)
   cmake -S /path/to/bge_native -B /tmp/bge-build \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
     -DDESK_BGE_LLAMA_SOURCE=/tmp/llama-prepared
   cmake --build /tmp/bge-build --config Release --target desklemur_bge --parallel

   # Linux (Clang + LLVM libc++/compiler-rt/libunwind)
   cmake -S /path/to/bge_native -B /tmp/bge-build \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
     -DDESK_BGE_LLAMA_SOURCE=/tmp/llama-prepared
   cmake --build /tmp/bge-build --config Release --target desklemur_bge --parallel
   ```

   The built shared library is written to `/tmp/bge-build/artifact/`.

> **Enabling GPU backends or host SIMD for custom LLM builds**:  
> `CMakeLists.txt` disables `GGML_METAL`, `GGML_CUDA`, `GGML_VULKAN`, and
> host-specific AVX flags by default (`desk_bge_off(...)`) for deterministic
> portable CPU builds. Remove the desired flags from `desk_bge_off(...)`, set
> them `ON`, and set `args.n_gpu_layers` in `bge_bridge.cpp` when building for
> GPU-accelerated LLMs.

## Quick start: Use the C ABI

### From C / C++

Include [bge_bridge.h](bge_bridge.h) and link against `desklemur_bge` (or load
it dynamically with `dlopen` / `LoadLibrary`). Calls on the same handle must
not overlap; error messages from `desk_bge_error()` are thread-local.

```c
#include "bge_bridge.h"
#include <stdio.h>

int main(void) {
    if (desk_bge_abi_version() != DESK_BGE_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }

    // Open with 4 threads, up to 8192 tokens, lazy mmap token rows enabled (1).
    void *handle = desk_bge_open_ex("/path/to/bge-m3-5617a9f-full-pos-f32.gguf", 4, 8192, 1);
    if (!handle) {
        fprintf(stderr, "open failed: %s\n", desk_bge_error());
        return 1;
    }

    struct desk_bge_status_v1 status = {0};
    if (desk_bge_get_status(handle, &status, sizeof(status)) == 0) {
        printf("dims=%u max_tokens=%u flags=0x%x\n",
               status.dimensions, status.max_tokens, status.flags);
    }

    const char *text = "DeskLemurOS native embedding example";
    int32_t tokens[256];
    int32_t n = desk_bge_tokenize(handle, text, (int32_t)sizeof("DeskLemurOS native embedding example") - 1,
                                  tokens, 256);
    if (n <= 0) {
        fprintf(stderr, "tokenize failed: %s\n", desk_bge_error());
        desk_bge_close(handle);
        return 1;
    }

    float embedding[1024];
    if (desk_bge_encode(handle, tokens, n, embedding, 1024) != 0) {
        fprintf(stderr, "encode failed: %s\n", desk_bge_error());
        desk_bge_close(handle);
        return 1;
    }

    printf("embedding[0..2] = %.6f %.6f %.6f\n", embedding[0], embedding[1], embedding[2]);
    desk_bge_close(handle);
    return 0;
}
```

### From Python (`ctypes`, standard library only)

No PyTorch, NumPy, or third-party Python packages are required:

```python
import ctypes

lib = ctypes.CDLL("/tmp/bge-build/artifact/libdesklemur_bge.dylib")  # .so on Linux, .dll on Windows
lib.desk_bge_abi_version.restype = ctypes.c_uint32
lib.desk_bge_error.restype = ctypes.c_char_p
lib.desk_bge_open.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_uint32]
lib.desk_bge_open.restype = ctypes.c_void_p
lib.desk_bge_tokenize.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
]
lib.desk_bge_tokenize.restype = ctypes.c_int32
lib.desk_bge_encode.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
]
lib.desk_bge_encode.restype = ctypes.c_int32
lib.desk_bge_close.argtypes = [ctypes.c_void_p]

handle = lib.desk_bge_open(b"/path/to/bge-m3-5617a9f-full-pos-f32.gguf", 4, 8192)
if not handle:
    raise RuntimeError(lib.desk_bge_error().decode("utf-8"))

try:
    raw = "Hello from DeskLemurOS".encode("utf-8")
    tokens = (ctypes.c_int32 * 512)()
    count = lib.desk_bge_tokenize(handle, raw, len(raw), tokens, 512)
    if count <= 0:
        raise RuntimeError(lib.desk_bge_error().decode("utf-8"))

    vector = (ctypes.c_float * 1024)()
    if lib.desk_bge_encode(handle, tokens, count, vector, 1024) != 0:
        raise RuntimeError(lib.desk_bge_error().decode("utf-8"))

    print("L2-normalized 1024-d vector[:4]:", list(vector[:4]))
finally:
    lib.desk_bge_close(handle)
```

## Adapting `bge_bridge.cpp` for other models & LLM families

All model-specific constraints are isolated in [bge_bridge.cpp](bge_bridge.cpp)
so they are straightforward to customize:

1. **Dynamic model dimensions and metadata (`expected_gguf`, `desk_bge_open_ex`)**:
   - Currently lines 15–22 and `expected_gguf()` pin `width = 1024`,
     `max_context = 8192`, `vocab_size = 250002`, `pad_token = 1`,
     `general.architecture = "bert"`, and `GGML_TYPE_F32`.
   - To accept other GGUF models (including quantized models), replace the
     fixed checks with dynamic queries:
     - `llama_model_n_embd_out(model)` for embedding output width
     - `llama_model_n_ctx_train(model)` for context length
     - `llama_vocab_n_tokens(vocab)` for vocabulary size
     - `std::vector<llama_token>` instead of fixed `std::array<..., 8192>` if
       supporting longer LLM context windows.
2. **Encoder vs. decoder-only embedding models (`reserve_context`, `desk_bge_encode`)**:
   - Encoder models (`BERT` / `XLM-RoBERTa` / `BGE`): keep
     `LLAMA_ATTENTION_TYPE_NON_CAUSAL`, `LLAMA_POOLING_TYPE_CLS` (or `MEAN`),
     and `llama_encode()`.
   - Decoder-only LLM embedders (`Llama`, `Qwen`, `Mistral`, `Gemma`, etc.):
     use `LLAMA_ATTENTION_TYPE_CAUSAL` (or `UNSPECIFIED`),
     `LLAMA_POOLING_TYPE_LAST` (or `MEAN`), and call `llama_decode()` when
     `!llama_model_has_encoder(state->model.get())`.
3. **Generative LLM inference**:
   - Set `args.embeddings = false` in `reserve_context()`, add C ABI functions
     for `llama_decode()` + `llama_sampler_*` / detokenization (`llama_token_to_piece()`),
     and export the new function names in `bge_bridge.h`, `exports.apple`, and
     `exports.elf`.
4. **Model conversion**:
   - For pinned `BAAI/bge-m3` FP32 full-position GGUFs, use
     [convert_bge_m3_full_positions.py](convert_bge_m3_full_positions.py) (see
     [MODEL-STAGING.md](MODEL-STAGING.md)).
   - For other Hugging Face LLMs or embedding models, convert directly with
     `llama.cpp`'s stock `convert_hf_to_gguf.py` or download standard GGUFs.

## Files

| File | Purpose |
| --- | --- |
| `bge_bridge.h` | Public C ABI header (`DESK_BGE_ABI_VERSION = 1`). |
| `bge_bridge.cpp` | C++ bridge verifying GGUF metadata and calling `llama.cpp` / `gguf`. |
| `CMakeLists.txt` | CMake 3.22+ build definition for `desklemur_bge` (macOS, Windows, Linux). |
| `convert_bge_m3_full_positions.py` | Build-time overlay for `llama.cpp`'s `convert_hf_to_gguf.py` to retain all 8,194 XLM-R position rows. |
| `exports.apple` | macOS exported-symbol allowlist for the linker. |
| `exports.elf` | Linux ELF linker version script (`DESK_BGE_1`). |
| `llama-cpp-bge-xlmr-exact.patch` | Hash-pinned patch for exact BGE-M3 XLM-RoBERTa positions, ERF GELU, lazy token embeddings, and CLS pooling. |
| `llama-cpp-bge-apple-contiguous-kq.patch` | Hash-pinned patch ensuring contiguous K/Q operands for Apple Accelerate BLAS. |
| `MODEL-STAGING.md` | Instructions for staging and verifying the pinned BGE-M3 FP32 GGUF package. |
| `PORTABILITY-QA.txt` | Per-platform offline build, ABI, and runtime portability audit checklist. |
| `THIRD_PARTY_NOTICES.bge.txt` | Upstream MIT notices for `llama.cpp`, `GGML`, and `llamafile`'s SGEMM kernel. |
| `BGE-M3-MODEL-NOTICE.txt` | Upstream MIT provenance and notices for `BAAI/bge-m3` (`FlagEmbedding`) and `XLM-RoBERTa` (`fairseq`). |
| `CONTRIBUTION.md` | Contribution record and maintenance guidelines. |
| `LICENSE` | MIT License for this repository. |

## Acknowledgments

Design & approval: **desklemur-dev**.

Development support (coding, review, publishing, and verification):
**OpenAI Codex**, **Anthropic Claude**, and **Google Antigravity (Gemini)**.

See [CONTRIBUTION.md](CONTRIBUTION.md) for detailed contribution records and
guidelines.

## License

This repository is licensed under the [MIT License](LICENSE).

Upstream runtime and model components referenced or patched by this bridge
remain under their respective MIT licenses; see
[THIRD_PARTY_NOTICES.bge.txt](THIRD_PARTY_NOTICES.bge.txt) and
[BGE-M3-MODEL-NOTICE.txt](BGE-M3-MODEL-NOTICE.txt). The separately
distributed DeskLemurOS desktop application has its own license.
