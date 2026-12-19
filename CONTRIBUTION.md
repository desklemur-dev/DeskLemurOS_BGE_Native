# Contributions and Attribution

This repository contains two standalone native C/C++ bridges for
**DeskLemurOS** built on `llama.cpp` / `GGML`:

1. **`desklemur_embed/` (v2.0.0+, C ABI v4)**: Generic GGUF text/multimodal
   embedder, cross-encoder reranker, and quantizer using unmodified
   `llama.cpp` public APIs and `libmtmd`.
2. **`./` (`desklemur_bge`, C ABI v1)**: Legacy pinned FP32 full-position
   `BAAI/bge-m3` bridge, converter overlay, and hash-pinned `llama.cpp`
   0.7.0-dev patches.

## Human and AI contributions

| Participant | Contributions |
| --- | --- |
| Project Owner (`desklemur-dev`) | Product direction, architecture decisions, verification oversight, licensing decisions, and final approval. |
| OpenAI Codex | Native C/C++ bridge implementations (`desklemur_embed`, `bge_bridge`), CMake build constraints, packed multi-sequence batching, reranker and `libmtmd` integration, full-position XLM-RoBERTa patches and converter overlay, and portability audit design. |
| Anthropic Claude | Integration reviews, supporting engineering refinements, and documentation checks. |
| Google Antigravity (Gemini) | Standalone repository licensing and attribution setup, `desklemur_embed` standalone extraction and documentation, open-source license audits, and dedicated publishing automation (`scripts/bge_native_publisher/` in the app source). |

## Contribution guidelines

- **Keep both C ABI surfaces clean and isolated**:
  - `desklemur_embed/`: export only `desk_embed_*` (`exports.txt`, `exports.map`),
    use only public `llama.cpp` / `libmtmd` APIs, and keep zero patches required.
  - `desklemur_bge` (root): keep the 8 `desk_bge_*` symbols aligned across
    `bge_bridge.h`, `bge_bridge.cpp`, `exports.apple`, and `exports.elf`, and
    preserve byte-exact SHA-256 pins for `llama-cpp-bge-xlmr-exact.patch` and
    `llama-cpp-bge-apple-contiguous-kq.patch`.
- **Keep this repository MIT-clean (no proprietary headers or copyleft)**:
  Do not add proprietary `"All rights reserved"` headers or GPL/AGPL/LGPL
  dependencies.
- **Do not commit binaries or model weights**: Never commit `.gguf` weights,
  compiled libraries (`.dylib`, `.so`, `.dll`), build directories, or upstream
  `llama.cpp` source checkouts.
- **Keep third-party notices accurate**: Maintain
  `desklemur_embed/THIRD_PARTY_NOTICES.txt`, `THIRD_PARTY_NOTICES.bge.txt`,
  and `BGE-M3-MODEL-NOTICE.txt` whenever upstream components change.
