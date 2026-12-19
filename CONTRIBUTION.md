# Contributions and Attribution

This repository contains the standalone native BGE-M3 FP32 encoder bridge,
build definitions, symbol export lists, upstream notices, and pinned
`llama.cpp` patches for **DeskLemurOS**.

## Human and AI contributions

| Participant | Contributions |
| --- | --- |
| Project Owner (`desklemur-dev`) | Product direction, architecture decisions, verification oversight, licensing decisions, and final approval. |
| OpenAI Codex | Native C/C++ bridge implementation (`bge_bridge.h`, `bge_bridge.cpp`), CMake build constraints, full-position XLM-RoBERTa patches and converter overlay, and portability audit design. |
| Anthropic Claude | Integration reviews, supporting engineering refinements, and documentation checks. |
| Google Antigravity (Gemini) | Standalone repository licensing and attribution setup, open-source license audit, and dedicated publishing automation (`scripts/bge_native_publisher/` in the app source). |

## Contribution guidelines

- **Preserve patch byte pins**: `llama-cpp-bge-xlmr-exact.patch` and
  `llama-cpp-bge-apple-contiguous-kq.patch` are SHA-256 pinned in the app
  repository's `scripts/build_native_bge.py` and publisher checks. Any change
  to either patch must be coordinated with the corresponding pin updates and
  offline portability audits.
- **Keep the C ABI export list aligned**: Every exported symbol must match
  across `bge_bridge.h`, `bge_bridge.cpp`, `exports.apple`, and `exports.elf`.
- **Keep dependencies permissive (no copyleft)**: All code and upstream
  components used by this bridge are MIT-licensed. Do not introduce GPL,
  AGPL, LGPL, or GNU runtime dependencies (`libstdc++`, `libgcc_s`,
  `libgomp`, `libgfortran`, or MinGW toolchains).
- **Do not commit large binaries or model weights**: Never commit `.gguf`
  weights, compiled libraries (`.dylib`, `.so`, `.dll`), build directories,
  or upstream `llama.cpp` source snapshots to this repository.
- **Keep third-party notices accurate**: Update `THIRD_PARTY_NOTICES.bge.txt`
  and `BGE-M3-MODEL-NOTICE.txt` whenever upstream components, revisions, or
  notices change.
