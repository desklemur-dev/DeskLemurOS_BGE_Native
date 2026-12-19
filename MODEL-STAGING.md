# Stage the pinned BGE-M3 text encoder

The Rust+SQLite FP32 BGE-M3 path is an explicit release choice. The model is
not stored in source control and isn't a replacement for the original Hugging
Face cache. Staging does not write to that cache or touch SQLite checkpoints.
The prepared package is about 2.29 GB including the tokenizer files.

## Use the verified conversion

With a local copy of the approved GGUF and the original revision snapshot:

```sh
python scripts/stage_bge_m3_gguf.py \
  --snapshot /path/to/snapshots/5617a9f61b028005a4858fdac845db406aefb181 \
  --gguf /path/to/bge-m3-5617a9f-full-pos-f32.gguf \
  --output /path/to/new-model-package
python scripts/stage_bge_m3_gguf.py --verify /path/to/new-model-package
```

The output directory must not exist yet and its parent must exist. These steps
need only Python's standard library. Every file accepted by the distributable
model allowlist is independently checked, including the upstream card and MIT
notices. A native library in the same directory is not checked or taken as
trusted by this verifier. Leave that library's build/audit to the release step.

## Recreate the exact FP32 GGUF

Set up a **developer-only** converter environment for the local llama.cpp
0.7.0 conversion source. Use the converter's requirements as a starting point;
its Torch/NumPy dependencies are never copied into the application. Supply
that environment's executable (e.g. `bin/python` or `Scripts/python.exe`) and
locally available source:

```sh
python scripts/stage_bge_m3_gguf.py \
  --snapshot /path/to/snapshots/5617a9f61b028005a4858fdac845db406aefb181 \
  --llama-source /path/to/llama.cpp-0.7.0 \
  --converter-python /path/to/converter-env/bin/python \
  --output /path/to/new-model-package
```

Staging checks the original weights/configs before running the converter in
an isolated temporary directory with Hugging Face offline flags. The overlay
keeps the 8,194 original XLM-R position rows at context 8,192; the matching
app bridge consumes the `desklemur.xlm_roberta.full_positions` GGUF marker.
The expected result is 2,273,663,456 bytes and SHA-256
`6071cb9daea8e10a7a03d9dd8f0edff697b2671899528cb3794c03fd78ac26fd`.
An environment or source tree that produces a different GGUF is rejected; the
script does not silently assign the existing model identity to new bytes.

Keep `bge_gguf_manifest.json`, `bge_gguf_provenance.json`,
`BGE-M3-MODEL-CARD.md` and `BGE-M3-MODEL-NOTICE.txt` with the package. The
[pinned model card](https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/README.md)
declares MIT. The model's licensing is separate from the native runtime and
the application's licensing. Converted weights are an optional, explicit
binary release input, never an implicit download during staging.
