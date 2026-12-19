// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

// Generic GGUF sentence embeddings on llama.cpp's public API, and pictures and audio through libmtmd (see
// desklemur_embed.h). Every llama.cpp call is in this one file; when an update changes the API, this is the only place
// to adapt.
#include "desklemur_embed.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef DESK_EMBED_LLAMA_COMMIT
#define DESK_EMBED_LLAMA_COMMIT "unknown"
#endif

namespace {

thread_local std::string last_error;
std::once_flag backend_once;

void log_errors_only(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct embedder {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    llama_batch_ext * batch = nullptr;
    mtmd_context * media = nullptr;       // the projector, once desk_embed_media_open loaded it
    const llama_vocab * vocab = nullptr;
    int32_t dimension = 0;
    int32_t max_tokens = 0;
    int32_t batch_tokens = 0;             // context n_batch / n_ubatch capacity
    int32_t pack_budget = 0;              // multi-sequence token budget per forward pass (keeps O(N^2) attn small)
    int32_t max_batch_seqs = 1;           // context n_seq_max
    bool is_reranker = false;
    std::string rerank_template;
    std::vector<llama_token> tokens;

    ~embedder() {
        if (media) mtmd_free(media);
        if (batch) llama_batch_ext_free(batch);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

static constexpr int32_t kMaxEmbedBatchSeqs = 32;
static constexpr int32_t kMinEmbedBatchTokens = 2048;
static constexpr int32_t kDefaultPackTokenBudget = 2048;

int32_t fail(const char * message) {
    last_error = message;
    return -1;
}

int32_t normalize_embedding(const float * pooled, int32_t dimension, float * out) {
    if (!pooled) {
        return fail("llama.cpp returned no sentence embedding");
    }
    double norm = 0.0;
    for (int32_t i = 0; i < dimension; ++i) {
        if (!std::isfinite(pooled[i])) {
            return fail("the embedding is not finite");
        }
        norm += static_cast<double>(pooled[i]) * pooled[i];
    }
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) {
        return fail("the embedding is zero");
    }
    for (int32_t i = 0; i < dimension; ++i) {
        out[i] = static_cast<float>(pooled[i] / norm);
    }
    return 0;
}

// Runs the filled batch and writes its L2-normalized pooled embedding to out.
int32_t pooled_output(embedder * state, float * out) {
    if (llama_process(state->context, LLAMA_PROCESS_TYPE_DECODE, state->batch) != 0) {
        return fail("llama.cpp could not process the input");
    }
    return normalize_embedding(llama_get_embeddings_seq(state->context, 0), state->dimension, out);
}

void clear_input(embedder * state) {
    llama_memory_t memory = llama_get_memory(state->context);
    if (memory) {
        llama_memory_clear(memory, true);
    }
    llama_batch_ext_clear(state->batch);
}

// One entry at position `position`, with every entry's output on (sentence pooling reads them all).
bool place(embedder * state, int32_t index, llama_pos position) {
    return index >= 0 && llama_batch_ext_set_pos(state->batch, index, &position)
        && llama_batch_ext_set_output_embd(state->batch, index, true);
}

// A picture or a sound as the model's processor lays it out: BOS, the media's begin marker, its rows from the
// projector, its end marker, EOS (mtmd_tokenize adds the markers, and BOS/EOS as the vocabulary asks). The whole
// sequence goes in one batch with text tokens and projector rows side by side, so a non-causal model sees all of it.
int32_t encode_bitmap(embedder * state, const mtmd_bitmap * bitmap, float * out) {
    if (!state->media) {
        return fail("no projector is loaded for this model");
    }
    const char * marker = mtmd_default_marker();
    mtmd_input_text text{marker, std::char_traits<char>::length(marker), true, true};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),
                                                                                 &mtmd_input_chunks_free);
    const mtmd_bitmap * bitmaps[] = {bitmap};
    if (!chunks || mtmd_tokenize(state->media, chunks.get(), &text, bitmaps, 1) != 0) {
        return fail("the projector could not prepare the media");
    }
    const size_t n_chunks = mtmd_input_chunks_size(chunks.get());
    size_t total = 0;
    for (size_t c = 0; c < n_chunks; ++c) {
        total += mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks.get(), c));
    }
    if (total == 0) {
        return fail("the media produced no tokens");
    }
    if (total > static_cast<size_t>(state->max_tokens)) {
        last_error = "the media needs " + std::to_string(total) + " tokens; this model takes at most "
            + std::to_string(state->max_tokens);
        return -1;
    }
    clear_input(state);
    const int32_t n_embd = llama_model_n_embd_inp(state->model);
    llama_pos position = 0;
    for (size_t c = 0; c < n_chunks; ++c) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), c);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tokens = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
            for (size_t i = 0; i < n_tokens; ++i) {
                if (!place(state, llama_batch_ext_add_token(state->batch, 0, tokens[i]), position++)) {
                    return fail("cannot fill the embedding batch");
                }
            }
            continue;
        }
        if (mtmd_input_chunk_get_n_pos(chunk) != static_cast<llama_pos>(mtmd_input_chunk_get_n_tokens(chunk))) {
            return fail("this projector needs multi-axis positions, which the embedder does not support");
        }
        if (mtmd_encode_chunk(state->media, chunk) != 0) {
            return fail("the projector could not encode the media");
        }
        const float * rows = mtmd_get_output_embd(state->media);
        const size_t n_rows = mtmd_input_chunk_get_n_tokens(chunk);
        for (size_t r = 0; r < n_rows; ++r) {
            llama_embd row{rows + r * static_cast<size_t>(n_embd), 1, static_cast<size_t>(n_embd)};
            if (!place(state, llama_batch_ext_add_embd(state->batch, 0, row), position++)) {
                return fail("cannot fill the embedding batch with the media rows");
            }
        }
    }
    return pooled_output(state, out);
}

bool valid_request(embedder * state, float * out, int32_t out_dimension) {
    return state && !state->is_reranker && out && out_dimension == state->dimension;
}

bool tokenize_text(const llama_vocab * vocab, const char * text, int32_t text_bytes, bool add_special,
                   bool parse_special, std::vector<llama_token> & out) {
    out.clear();
    if (!text || text_bytes < 0) {
        return false;
    }
    if (text_bytes == 0 && !add_special) {
        return true;
    }
    int32_t count = llama_tokenize(vocab, text, text_bytes, nullptr, 0, add_special, parse_special);
    if (count < 0) {
        out.resize(static_cast<size_t>(-count));
        count = llama_tokenize(vocab, text, text_bytes, out.data(), -count, add_special, parse_special);
    } else {
        out.resize(static_cast<size_t>(count));
        if (count > 0) {
            count = llama_tokenize(vocab, text, text_bytes, out.data(), count, add_special, parse_special);
        }
    }
    if (count < 0) {
        out.clear();
        return false;
    }
    out.resize(static_cast<size_t>(count));
    return true;
}

std::string replace_all(const std::string & input, const std::string & needle, const std::string & replacement) {
    std::string out;
    out.reserve(input.size() + replacement.size());
    size_t pos = 0;
    while (pos < input.size()) {
        size_t found = input.find(needle, pos);
        if (found == std::string::npos) {
            out.append(input, pos, std::string::npos);
            break;
        }
        out.append(input, pos, found - pos);
        out.append(replacement);
        pos = found + needle.size();
    }
    return out;
}

}  // namespace

extern "C" {

uint32_t desk_embed_abi_version(void) { return DESK_EMBED_ABI_VERSION; }

const char * desk_embed_llama_commit(void) { return DESK_EMBED_LLAMA_COMMIT; }

const char * desk_embed_error(void) { return last_error.c_str(); }

void * desk_embed_open(const char * model_path, int32_t threads, int32_t gpu_layers, int32_t pooling,
                       int32_t max_tokens) {
    last_error.clear();
    if (!model_path || threads < 1 || max_tokens < 0 || pooling < -1 || pooling > LLAMA_POOLING_TYPE_LAST
            || pooling == LLAMA_POOLING_TYPE_NONE) {
        last_error = "invalid embedding model options";
        return nullptr;
    }
    std::call_once(backend_once, [] {
        llama_log_set(log_errors_only, nullptr);
        llama_backend_init();
    });
    auto state = std::make_unique<embedder>();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu_layers;
    state->model = llama_model_load_from_file(model_path, model_params);
    if (!state->model) {
        last_error = "cannot load the GGUF embedding model";
        return nullptr;
    }
    state->vocab = llama_model_get_vocab(state->model);
    const int32_t trained = llama_model_n_ctx_train(state->model);
    int32_t limit = trained > 0 ? trained : 512;
    if (max_tokens > 0) limit = std::min(limit, max_tokens);
    // Keep one sequence up to `limit` tokens while allowing multiple short texts to share
    // one micro-batch (`kv_unified=true`, `n_seq_max=32`) with no extra per-slot KV split.
    const int32_t batch_cap = std::max(limit, kMinEmbedBatchTokens);
    auto context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(batch_cap);
    context_params.n_batch = static_cast<uint32_t>(batch_cap);
    context_params.n_ubatch = static_cast<uint32_t>(batch_cap);
    context_params.n_seq_max = static_cast<uint32_t>(kMaxEmbedBatchSeqs);
    context_params.kv_unified = true;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.embeddings = true;
    context_params.pooling_type = static_cast<enum llama_pooling_type>(pooling);
    state->context = llama_init_from_model(state->model, context_params);
    if (!state->context) {
        last_error = "cannot create the embedding context";
        return nullptr;
    }
    const auto pooled = llama_pooling_type(state->context);
    if (pooled == LLAMA_POOLING_TYPE_NONE || pooled == LLAMA_POOLING_TYPE_RANK) {
        last_error = "the model has no sentence pooling; choose mean, CLS or last-token pooling";
        return nullptr;
    }
    state->dimension = llama_model_n_embd_out(state->model);
    state->batch = llama_batch_ext_init(state->context);
    if (state->dimension < 1 || !state->batch) {
        last_error = "cannot prepare the embedding batch";
        return nullptr;
    }
    state->max_tokens = limit;
    state->batch_tokens = batch_cap;
    state->pack_budget = std::min(batch_cap, kDefaultPackTokenBudget);
    state->max_batch_seqs = kMaxEmbedBatchSeqs;
    return state.release();
}

int32_t desk_embed_dimension(void * handle) {
    return handle ? static_cast<embedder *>(handle)->dimension : -1;
}

int32_t desk_embed_max_tokens(void * handle) {
    return handle ? static_cast<embedder *>(handle)->max_tokens : -1;
}

int32_t desk_embed_encode(void * handle, const char * text, int32_t text_bytes, float * out, int32_t out_dimension) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!state || state->is_reranker || !text || text_bytes < 0 || !out || out_dimension != state->dimension) {
        return fail("invalid embedding request");
    }
    int32_t count = llama_tokenize(state->vocab, text, text_bytes, nullptr, 0, true, true);
    if (count < 0) {
        state->tokens.resize(static_cast<size_t>(-count));
        count = llama_tokenize(state->vocab, text, text_bytes, state->tokens.data(), -count, true, true);
    } else {
        state->tokens.resize(static_cast<size_t>(count));
    }
    if (count <= 0) {
        return fail("the text produced no tokens");
    }
    if (count > state->max_tokens) {
        // Keep the beginning, and the final token the model added (EOS for last-token pooling).
        state->tokens[state->max_tokens - 1] = state->tokens[count - 1];
        count = state->max_tokens;
    }
    clear_input(state);
    for (int32_t i = 0; i < count; ++i) {
        if (!place(state, llama_batch_ext_add_token(state->batch, 0, state->tokens[i]), i)) {
            return fail("cannot fill the embedding batch");
        }
    }
    return pooled_output(state, out);
}

int32_t desk_embed_encode_batch(void * handle, const char * const * texts, const int32_t * text_bytes,
                                int32_t count, float * out, int32_t out_dimension) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!state || state->is_reranker || count < 0 || !out || out_dimension != state->dimension) {
        return fail("invalid batch embedding request");
    }
    if (count == 0) {
        return 0;
    }
    if (!texts || !text_bytes) {
        return fail("invalid batch embedding inputs");
    }
    if (count == 1) {
        return desk_embed_encode(handle, texts[0], text_bytes[0], out, out_dimension);
    }

    std::vector<std::vector<llama_token>> sequences(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        if (!texts[i] || text_bytes[i] < 0) {
            return fail("invalid text entry in embedding batch");
        }
        auto & seq = sequences[static_cast<size_t>(i)];
        if (!tokenize_text(state->vocab, texts[i], text_bytes[i], true, true, seq) || seq.empty()) {
            return fail("the text produced no tokens");
        }
        if (static_cast<int32_t>(seq.size()) > state->max_tokens) {
            // Keep the beginning, and the final token the model added (EOS for last-token pooling).
            seq[static_cast<size_t>(state->max_tokens - 1)] = seq.back();
            seq.resize(static_cast<size_t>(state->max_tokens));
        }
    }

    const int32_t max_seqs = std::max(1, state->max_batch_seqs);
    const int32_t token_budget = std::max(1, state->pack_budget);
    int32_t cursor = 0;
    while (cursor < count) {
        int32_t group_n = 0;
        int32_t group_tokens = 0;
        while (cursor + group_n < count && group_n < max_seqs) {
            const int32_t seq_len = static_cast<int32_t>(sequences[static_cast<size_t>(cursor + group_n)].size());
            if (group_n > 0 && group_tokens + seq_len > token_budget) {
                break;
            }
            group_tokens += seq_len;
            group_n += 1;
            if (group_tokens >= token_budget) {
                break;
            }
        }

        clear_input(state);
        for (int32_t s = 0; s < group_n; ++s) {
            const auto & seq = sequences[static_cast<size_t>(cursor + s)];
            for (size_t pos = 0; pos < seq.size(); ++pos) {
                const int32_t token_idx = llama_batch_ext_add_token(
                    state->batch, static_cast<llama_seq_id>(s), seq[pos]);
                if (!place(state, token_idx, static_cast<llama_pos>(pos))) {
                    return fail("cannot fill the multi-sequence embedding batch");
                }
            }
        }

        if (llama_process(state->context, LLAMA_PROCESS_TYPE_DECODE, state->batch) != 0) {
            return fail("llama.cpp could not process the embedding batch");
        }

        for (int32_t s = 0; s < group_n; ++s) {
            float * row_out = out + static_cast<size_t>(cursor + s) * static_cast<size_t>(state->dimension);
            if (normalize_embedding(
                    llama_get_embeddings_seq(state->context, static_cast<llama_seq_id>(s)),
                    state->dimension,
                    row_out) != 0) {
                return -1;
            }
        }
        cursor += group_n;
    }
    return 0;
}

int32_t desk_embed_media_open(void * handle, const char * projector_path, int32_t threads, int32_t use_gpu,
                              int32_t image_min_tokens, int32_t image_max_tokens) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!state || !projector_path || threads < 1 || image_min_tokens < 0 || image_max_tokens < 0
            || (image_max_tokens > 0 && image_min_tokens > image_max_tokens)) {
        return fail("invalid projector options");
    }
    if (state->media) {
        return fail("a projector is already loaded for this model");
    }
    mtmd_helper_log_set(log_errors_only, nullptr);
    auto params = mtmd_context_params_default();
    params.use_gpu = use_gpu != 0;
    params.print_timings = false;
    params.n_threads = threads;
    params.warmup = false;
    params.image_min_tokens = image_min_tokens > 0 ? image_min_tokens : -1;
    params.image_max_tokens = image_max_tokens > 0 ? image_max_tokens : -1;
    state->media = mtmd_init_from_file(projector_path, state->model, params);
    if (!state->media) {
        return fail("cannot load the projector GGUF for this model");
    }
    int32_t kinds = 0;
    if (mtmd_support_vision(state->media)) kinds |= DESK_EMBED_MEDIA_IMAGE;
    if (mtmd_support_audio(state->media)) kinds |= DESK_EMBED_MEDIA_AUDIO;
    if (kinds == 0) {
        mtmd_free(state->media);
        state->media = nullptr;
        return fail("the projector takes neither pictures nor audio");
    }
    return kinds;
}

int32_t desk_embed_media_sample_rate(void * handle) {
    auto * state = static_cast<embedder *>(handle);
    return state && state->media ? mtmd_get_audio_sample_rate(state->media) : -1;
}

int32_t desk_embed_encode_image(void * handle, uint32_t width, uint32_t height, const unsigned char * rgb,
                                float * out, int32_t out_dimension) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!valid_request(state, out, out_dimension) || !rgb || width == 0 || height == 0) {
        return fail("invalid picture request");
    }
    if (!state->media || !mtmd_support_vision(state->media)) {
        return fail("the loaded projector takes no pictures");
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(mtmd_bitmap_init(width, height, rgb),
                                                                      &mtmd_bitmap_free);
    if (!bitmap) {
        return fail("cannot hold the picture");
    }
    return encode_bitmap(state, bitmap.get(), out);
}

int32_t desk_embed_encode_audio(void * handle, const float * samples, int64_t n_samples, float * out,
                                int32_t out_dimension) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!valid_request(state, out, out_dimension) || !samples || n_samples <= 0) {
        return fail("invalid audio request");
    }
    if (!state->media || !mtmd_support_audio(state->media)) {
        return fail("the loaded projector takes no audio");
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
        mtmd_bitmap_init_from_audio(static_cast<size_t>(n_samples), samples), &mtmd_bitmap_free);
    if (!bitmap) {
        return fail("cannot hold the audio");
    }
    return encode_bitmap(state, bitmap.get(), out);
}

int32_t desk_embed_encode_file(void * handle, const char * path, float * out, int32_t out_dimension) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!valid_request(state, out, out_dimension) || !path) {
        return fail("invalid media request");
    }
    if (!state->media) {
        return fail("no projector is loaded for this model");
    }
    auto loaded = mtmd_helper_bitmap_init_from_file(state->media, path, false, mtmd_helper_init_opt_default());
    if (loaded.video_ctx) {
        mtmd_helper_video_free(loaded.video_ctx);
        if (loaded.bitmap) mtmd_bitmap_free(loaded.bitmap);
        return fail("video is not supported");
    }
    if (!loaded.bitmap) {
        return fail("cannot read the media file (pictures: JPEG, PNG, BMP, GIF; audio: WAV, MP3, FLAC)");
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(loaded.bitmap, &mtmd_bitmap_free);
    const bool audio = mtmd_bitmap_is_audio(bitmap.get());
    if (audio ? !mtmd_support_audio(state->media) : !mtmd_support_vision(state->media)) {
        return fail(audio ? "the loaded projector takes no audio" : "the loaded projector takes no pictures");
    }
    return encode_bitmap(state, bitmap.get(), out);
}

void * desk_embed_reranker_open(const char * model_path, int32_t threads, int32_t gpu_layers, int32_t max_tokens) {
    last_error.clear();
    if (!model_path || threads < 1 || max_tokens < 0) {
        last_error = "invalid reranker model options";
        return nullptr;
    }
    std::call_once(backend_once, [] {
        llama_log_set(log_errors_only, nullptr);
        llama_backend_init();
    });
    auto state = std::make_unique<embedder>();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu_layers;
    state->model = llama_model_load_from_file(model_path, model_params);
    if (!state->model) {
        last_error = "cannot load the GGUF reranker model";
        return nullptr;
    }
    state->vocab = llama_model_get_vocab(state->model);
    const int32_t trained = llama_model_n_ctx_train(state->model);
    int32_t limit = trained > 0 ? trained : 512;
    if (max_tokens > 0) limit = std::min(limit, max_tokens);
    auto context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(limit);
    context_params.n_batch = static_cast<uint32_t>(limit);
    context_params.n_ubatch = static_cast<uint32_t>(limit);
    context_params.n_seq_max = 1;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.embeddings = true;
    context_params.pooling_type = LLAMA_POOLING_TYPE_RANK;
    state->context = llama_init_from_model(state->model, context_params);
    if (!state->context) {
        last_error = "cannot create the reranker context";
        return nullptr;
    }
    if (llama_pooling_type(state->context) != LLAMA_POOLING_TYPE_RANK) {
        last_error = "the model does not support rank pooling";
        return nullptr;
    }
    const char * tmpl = llama_model_chat_template(state->model, "rerank");
    if (tmpl && tmpl[0] != '\0') {
        state->rerank_template = tmpl;
    }
    const uint32_t n_cls = llama_model_n_cls_out(state->model);
    state->dimension = n_cls > 0 ? static_cast<int32_t>(n_cls) : 1;
    state->is_reranker = true;
    state->batch = llama_batch_ext_init(state->context);
    if (!state->batch) {
        last_error = "cannot prepare the reranker batch";
        return nullptr;
    }
    state->max_tokens = limit;
    return state.release();
}

int32_t desk_embed_rerank(void * handle, const char * query, int32_t query_bytes,
                          const char * doc, int32_t doc_bytes, float * out_score) {
    last_error.clear();
    auto * state = static_cast<embedder *>(handle);
    if (!state || !state->is_reranker || !query || query_bytes < 0 || !doc || doc_bytes < 0 || !out_score) {
        return fail("invalid rerank request");
    }
    state->tokens.clear();
    const std::string query_str(query, static_cast<size_t>(query_bytes));
    const std::string doc_str(doc, static_cast<size_t>(doc_bytes));

    if (!state->rerank_template.empty()) {
        // Keep the template's trailing prompt (e.g. Qwen3-Reranker assistant/think suffix) intact when truncating doc.
        const std::string doc_marker = "{document}";
        const size_t doc_pos = state->rerank_template.find(doc_marker);
        if (doc_pos != std::string::npos) {
            const std::string prefix_tmpl = replace_all(state->rerank_template.substr(0, doc_pos), "{query}", query_str);
            const std::string suffix_tmpl = replace_all(state->rerank_template.substr(doc_pos + doc_marker.size()), "{query}", query_str);
            std::vector<llama_token> prefix_toks, doc_toks, suffix_toks;
            if (!tokenize_text(state->vocab, prefix_tmpl.data(), static_cast<int32_t>(prefix_tmpl.size()), false, true, prefix_toks)
                    || !tokenize_text(state->vocab, doc_str.data(), static_cast<int32_t>(doc_str.size()), false, false, doc_toks)
                    || !tokenize_text(state->vocab, suffix_tmpl.data(), static_cast<int32_t>(suffix_tmpl.size()), false, true, suffix_toks)) {
                return fail("cannot tokenize rerank input");
            }
            const size_t limit = static_cast<size_t>(state->max_tokens);
            if (prefix_toks.size() + suffix_toks.size() >= limit) {
                const size_t keep_prefix = suffix_toks.size() < limit ? (limit - suffix_toks.size()) : 0;
                prefix_toks.resize(std::min(prefix_toks.size(), keep_prefix));
                doc_toks.clear();
                if (prefix_toks.size() + suffix_toks.size() > limit) {
                    suffix_toks.resize(limit - prefix_toks.size());
                }
            } else {
                const size_t doc_budget = limit - prefix_toks.size() - suffix_toks.size();
                if (doc_toks.size() > doc_budget) {
                    doc_toks.resize(doc_budget);
                }
            }
            state->tokens.reserve(prefix_toks.size() + doc_toks.size() + suffix_toks.size());
            state->tokens.insert(state->tokens.end(), prefix_toks.begin(), prefix_toks.end());
            state->tokens.insert(state->tokens.end(), doc_toks.begin(), doc_toks.end());
            state->tokens.insert(state->tokens.end(), suffix_toks.begin(), suffix_toks.end());
        } else {
            const std::string rendered = replace_all(state->rerank_template, "{query}", query_str);
            if (!tokenize_text(state->vocab, rendered.data(), static_cast<int32_t>(rendered.size()), false, true, state->tokens)) {
                return fail("cannot tokenize rerank template");
            }
            if (static_cast<int32_t>(state->tokens.size()) > state->max_tokens) {
                state->tokens[state->max_tokens - 1] = state->tokens.back();
                state->tokens.resize(static_cast<size_t>(state->max_tokens));
            }
        }
    } else {
        // Matches llama.cpp server-common.cpp format_prompt_rerank (e.g. XLM-RoBERTa: <s> query </s></s> doc </s>).
        std::vector<llama_token> query_toks, doc_toks;
        if (!tokenize_text(state->vocab, query_str.data(), static_cast<int32_t>(query_str.size()), false, false, query_toks)
                || !tokenize_text(state->vocab, doc_str.data(), static_cast<int32_t>(doc_str.size()), false, false, doc_toks)) {
            return fail("cannot tokenize rerank pair");
        }
        const bool add_bos = llama_vocab_get_add_bos(state->vocab);
        const bool add_eos = llama_vocab_get_add_eos(state->vocab);
        const bool add_sep = llama_vocab_get_add_sep(state->vocab);
        llama_token eos_token = llama_vocab_eos(state->vocab);
        if (eos_token == LLAMA_TOKEN_NULL) {
            eos_token = llama_vocab_sep(state->vocab);
        }
        const llama_token bos_token = llama_vocab_bos(state->vocab);
        const llama_token sep_token = llama_vocab_sep(state->vocab);
        const size_t overhead = (add_bos && bos_token != LLAMA_TOKEN_NULL ? 1u : 0u)
            + (add_eos && eos_token != LLAMA_TOKEN_NULL ? 2u : 0u)
            + (add_sep && sep_token != LLAMA_TOKEN_NULL ? 1u : 0u);
        const size_t limit = static_cast<size_t>(state->max_tokens);
        const size_t payload_budget = limit > overhead ? (limit - overhead) : 0u;
        const size_t max_query = std::max<size_t>(1, payload_budget / 2);
        if (query_toks.size() > max_query) {
            query_toks.resize(max_query);
        }
        const size_t doc_budget = payload_budget > query_toks.size() ? (payload_budget - query_toks.size()) : 0u;
        if (doc_toks.size() > doc_budget) {
            doc_toks.resize(doc_budget);
        }
        state->tokens.reserve(overhead + query_toks.size() + doc_toks.size());
        if (add_bos && bos_token != LLAMA_TOKEN_NULL) state->tokens.push_back(bos_token);
        state->tokens.insert(state->tokens.end(), query_toks.begin(), query_toks.end());
        if (add_eos && eos_token != LLAMA_TOKEN_NULL) state->tokens.push_back(eos_token);
        if (add_sep && sep_token != LLAMA_TOKEN_NULL) state->tokens.push_back(sep_token);
        state->tokens.insert(state->tokens.end(), doc_toks.begin(), doc_toks.end());
        if (add_eos && eos_token != LLAMA_TOKEN_NULL) state->tokens.push_back(eos_token);
    }

    const int32_t count = static_cast<int32_t>(state->tokens.size());
    if (count <= 0) {
        return fail("the rerank pair produced no tokens");
    }
    clear_input(state);
    for (int32_t i = 0; i < count; ++i) {
        if (!place(state, llama_batch_ext_add_token(state->batch, 0, state->tokens[i]), i)) {
            return fail("cannot fill the reranker batch");
        }
    }
    if (llama_process(state->context, LLAMA_PROCESS_TYPE_DECODE, state->batch) != 0) {
        return fail("llama.cpp could not process the rerank input");
    }
    const float * scores = llama_get_embeddings_seq(state->context, 0);
    if (!scores) {
        scores = llama_get_embeddings_ith(state->context, count - 1);
    }
    if (!scores) {
        return fail("llama.cpp returned no rerank score");
    }
    if (!std::isfinite(scores[0])) {
        return fail("the rerank score is not finite");
    }
    *out_score = scores[0];
    return 0;
}

int32_t desk_embed_quantize(const char * input_path, const char * output_path,
                            const char * quant_type, int32_t threads) {
    last_error.clear();
    if (!input_path || !input_path[0] || !output_path || !output_path[0] || !quant_type || !quant_type[0]) {
        return fail("invalid quantization arguments");
    }
    std::string mode(quant_type);
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    enum llama_ftype ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    if (mode == "q8_0") {
        ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    } else if (mode == "f16" || mode == "fp16") {
        ftype = LLAMA_FTYPE_MOSTLY_F16;
    } else if (mode == "q4_k_m") {
        ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    } else {
        return fail("unsupported GGUF quantization type (expected q8_0, f16, or q4_k_m)");
    }
    std::call_once(backend_once, [] {
        llama_log_set(log_errors_only, nullptr);
        llama_backend_init();
    });
    auto params = llama_model_quantize_default_params();
    params.ftype = ftype;
    params.nthread = threads > 0 ? threads : 0;
    if (llama_model_quantize(input_path, output_path, &params) != 0) {
        return fail("llama.cpp could not quantize the GGUF model");
    }
    return 0;
}

void desk_embed_close(void * handle) {
    delete static_cast<embedder *>(handle);
}

}  // extern "C"
