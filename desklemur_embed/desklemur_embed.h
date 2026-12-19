// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

// Sentence embeddings from any GGUF embedding model that llama.cpp loads with a pooling type (mean, CLS or last), and
// for a model with a projector GGUF (mmproj), embeddings of pictures and audio in the same space, through llama.cpp's
// libmtmd. Built only on llama.cpp's public APIs, so updating the pinned llama.cpp needs a rebuild, not a port.
#pragma once

#include <stdint.h>

#if defined(_WIN32)
#  define DESK_EMBED_API __declspec(dllexport)
#else
#  define DESK_EMBED_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DESK_EMBED_ABI_VERSION 4u

// What a projector accepts (desk_embed_media_open's result), a bit mask.
#define DESK_EMBED_MEDIA_IMAGE 1
#define DESK_EMBED_MEDIA_AUDIO 2

DESK_EMBED_API uint32_t desk_embed_abi_version(void);
// The llama.cpp commit this library was built from (the pin at build time).
DESK_EMBED_API const char * desk_embed_llama_commit(void);
// The last error of the calling thread, or "".
DESK_EMBED_API const char * desk_embed_error(void);

// pooling: -1 uses the model's own pooling type; 1 mean, 2 CLS, 3 last token.
// gpu_layers: 0 runs on the CPU, a negative value offloads every layer.
// max_tokens: the longest input; 0 uses the model's training context. Longer inputs are truncated.
DESK_EMBED_API void * desk_embed_open(const char * model_path, int32_t threads, int32_t gpu_layers, int32_t pooling,
                       int32_t max_tokens);
DESK_EMBED_API int32_t desk_embed_dimension(void * handle);
DESK_EMBED_API int32_t desk_embed_max_tokens(void * handle);
// Tokenizes UTF-8 text with the model's own special tokens (BOS/EOS as the model asks; special tokens written in the
// text are parsed), and writes the L2-normalized pooled embedding to out[0..dimension). Returns 0, or -1 on error.
DESK_EMBED_API int32_t desk_embed_encode(void * handle, const char * text, int32_t text_bytes, float * out, int32_t out_dimension);
// Encodes `count` UTF-8 texts in packed multi-sequence micro-batches and writes L2-normalized pooled embeddings
// contiguously to out[0..count * dimension). Matches desk_embed_encode's tokenization and truncation rules.
// Returns 0, or -1 on error.
DESK_EMBED_API int32_t desk_embed_encode_batch(void * handle, const char * const * texts, const int32_t * text_bytes,
                       int32_t count, float * out, int32_t out_dimension);
// Loads the model's projector GGUF (its picture and audio parts) for an open model. It runs on the GPU when `use_gpu`
// is non-zero and the build has one (Metal on macOS), else on the CPU with `threads`. image_min_tokens and
// image_max_tokens bound the tokens of a picture (its size after resizing); 0 keeps the projector's own bounds.
// Returns the kinds it accepts (DESK_EMBED_MEDIA_*), or -1 on error. Once per handle.
DESK_EMBED_API int32_t desk_embed_media_open(void * handle, const char * projector_path, int32_t threads,
                       int32_t use_gpu, int32_t image_min_tokens, int32_t image_max_tokens);
// A picture as RGB bytes, row by row (width * height * 3), embedded as the model's processor lays it out: the picture's
// own tokens between the model's picture markers, with BOS/EOS as the model asks, no text. A picture whose size
// already fits the token bounds (sides a multiple of the projector's patch area) is used as it is; others are resized
// by libmtmd. Writes the L2-normalized pooled embedding to out[0..dimension). Returns 0, or -1 on error (also when it
// needs more than max_tokens).
DESK_EMBED_API int32_t desk_embed_encode_image(void * handle, uint32_t width, uint32_t height, const unsigned char * rgb,
                       float * out, int32_t out_dimension);
// Mono PCM float samples at the projector's sample rate (desk_embed_media_sample_rate), embedded as a picture is.
DESK_EMBED_API int32_t desk_embed_encode_audio(void * handle, const float * samples, int64_t n_samples, float * out,
                       int32_t out_dimension);
// A media file libmtmd's helper reads (pictures: JPEG, PNG, BMP, GIF; audio: WAV, MP3, FLAC, resampled to the
// projector's rate), embedded as above. Pictures are not turned by their EXIF orientation here.
DESK_EMBED_API int32_t desk_embed_encode_file(void * handle, const char * path, float * out, int32_t out_dimension);
// The audio sample rate the projector takes, or -1 when it takes no audio.
DESK_EMBED_API int32_t desk_embed_media_sample_rate(void * handle);
// Opens a GGUF cross-encoder reranker model with LLAMA_POOLING_TYPE_RANK (e.g. bge-reranker-v2-m3 or Qwen3-Reranker).
// gpu_layers: 0 runs on the CPU, a negative value offloads every layer.
// max_tokens: the longest (query, document) input; 0 uses the model's training context.
DESK_EMBED_API void * desk_embed_reranker_open(const char * model_path, int32_t threads, int32_t gpu_layers,
                       int32_t max_tokens);
// Scores a UTF-8 (query, document) pair. Uses the model's embedded "rerank" chat template when present, otherwise
// joins query and document with the vocabulary's BOS/EOS/SEP markers. Writes the rank score to *out_score (raw logit
// for BERT/XLM-R, softmax probability for Qwen3-Reranker). Returns 0, or -1 on error.
DESK_EMBED_API int32_t desk_embed_rerank(void * handle, const char * query, int32_t query_bytes,
                       const char * doc, int32_t doc_bytes, float * out_score);
// Quantizes a GGUF file (e.g. FP32 -> "q8_0" or "f16") using llama.cpp's llama_model_quantize.
// threads <= 0 uses llama.cpp's default thread count. Returns 0, or -1 on error.
DESK_EMBED_API int32_t desk_embed_quantize(const char * input_path, const char * output_path,
                       const char * quant_type, int32_t threads);
DESK_EMBED_API void desk_embed_close(void * handle);

#ifdef __cplusplus
}
#endif
