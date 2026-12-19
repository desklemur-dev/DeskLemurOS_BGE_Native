# Changelog

## 2.0.0 — 2026-12-20

### Added

- **`desklemur_embed/` generic native core (C ABI v4)**:
  - Standalone C/C++ shared library (`desklemur_embed.h`, `desklemur_embed.cpp`, `CMakeLists.txt`, `exports.txt`, `exports.map`, `THIRD_PARTY_NOTICES.txt`) built directly on unmodified `llama.cpp`'s public API and `libmtmd` (zero patches required).
  - Supports any `llama.cpp`-compatible GGUF embedding model (`mean`, `CLS`, or `last`-token pooling — including `BGE-M3`, `Qwen3-Embedding`, `EmbeddingGemma 2`, and `Llama`/`Mistral`-based embedders) with packed multi-sequence batch encoding (`desk_embed_encode_batch`).
  - Supports GGUF cross-encoder rerankers (`desk_embed_reranker_open`, `desk_embed_rerank`) using `LLAMA_POOLING_TYPE_RANK` (e.g. `bge-reranker-v2-m3`, `Qwen3-Reranker` with embedded chat-template handling).
  - Supports multimodal image and audio embeddings via `mmproj` projectors (`desk_embed_media_open`, `desk_embed_encode_image`, `desk_embed_encode_audio`, `desk_embed_encode_file`).
  - Supports in-library GGUF quantization (`desk_embed_quantize` for `q8_0`, `f16`, `q4_k_m`).
  - Strict symbol isolation exporting only `desk_embed_*` so internal `llama.cpp` / `GGML` symbols never collide with other runtimes in the same host process.

### Changed

- Updated `CMakeLists.txt` and `desklemur_embed/CMakeLists.txt` to version `2.0.0`.
- Updated `README.md`, `CONTRIBUTION.md`, and `.gitignore` to document both the new generic `desklemur_embed` core and the pinned FP32 full-position `desklemur_bge` bridge.

## 1.0.0 — 2026-12-20

### Added

- Initial standalone release of the pinned FP32 full-position BGE-M3 native bridge (`desklemur_bge`, C ABI v1), CMake build recipe, symbol export lists, converter overlay, hash-pinned `llama.cpp` 0.7.0-dev patches, MIT license, and upstream notices.
