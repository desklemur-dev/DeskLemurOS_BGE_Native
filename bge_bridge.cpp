#include "bge_bridge.h"

#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

namespace {
constexpr int32_t width = 1024;
constexpr uint32_t max_context = 8192;
constexpr uint32_t first_context = 64;
constexpr int32_t max_text_bytes = 1048576;
constexpr int32_t vocab_size = 250002;
constexpr int32_t pad_token = 1;
constexpr const char * full_positions = "desklemur.xlm_roberta.full_positions";
constexpr const char * model_revision = "5617a9f61b028005a4858fdac845db406aefb181";

thread_local const char * last_error = "";
std::once_flag backend_init;

struct encoder {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::array<llama_token, max_context> tokens{};
    std::array<llama_pos, max_context> positions{};
    std::array<int32_t, max_context> sequence_counts{};
    std::array<llama_seq_id *, max_context> sequences{};
    std::array<int8_t, max_context> output_flags{};
    llama_seq_id sequence = 0;
    const llama_vocab * vocab = nullptr;
    uint32_t token_limit = 0;
    uint32_t context_capacity = 0;
    int32_t threads = 0;
    bool lazy_rows = false;

    encoder() {
        sequence_counts.fill(1);
        sequences.fill(&sequence);
        output_flags.fill(1);
    }

    llama_batch batch(int32_t count) {
        return {count, tokens.data(), nullptr, positions.data(),
                sequence_counts.data(), sequences.data(), output_flags.data()};
    }
};

bool str_meta(const gguf_context * data, const char * key, const char * expected) {
    const auto index = gguf_find_key(data, key);
    return index >= 0 && gguf_get_kv_type(data, index) == GGUF_TYPE_STRING &&
           std::strcmp(gguf_get_val_str(data, index), expected) == 0;
}

bool u32_meta(const gguf_context * data, const char * key, uint32_t expected) {
    const auto index = gguf_find_key(data, key);
    return index >= 0 && gguf_get_kv_type(data, index) == GGUF_TYPE_UINT32 &&
           gguf_get_val_u32(data, index) == expected;
}

bool expected_tensor(const gguf_context * data, const char * name, int64_t rows) {
    const auto index = gguf_find_tensor(data, name);
    if (index < 0) {
        return false;
    }
    const auto * dims = gguf_get_tensor_ne(data, index);
    return dims[0] == width && dims[1] == rows && dims[2] == 1 && dims[3] == 1;
}

bool expected_gguf(const char * path) {
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> meta{
        gguf_init_from_file(path, {true, nullptr}), gguf_free};
    if (!meta) {
        last_error = "cannot read GGUF metadata";
        return false;
    }
    const auto * data = meta.get();
    const auto marker = gguf_find_key(data, full_positions);
    if (gguf_get_version(data) != 3 ||
            !str_meta(data, "general.architecture", "bert") ||
            !str_meta(data, "general.finetune", model_revision) ||
            marker < 0 || gguf_get_kv_type(data, marker) != GGUF_TYPE_BOOL || !gguf_get_val_bool(data, marker) ||
            !u32_meta(data, "general.file_type", LLAMA_FTYPE_ALL_F32) ||
            !u32_meta(data, "bert.context_length", max_context) ||
            !u32_meta(data, "bert.embedding_length", width) ||
            !u32_meta(data, "bert.block_count", 24) ||
            !u32_meta(data, "bert.attention.head_count", 16) ||
            !u32_meta(data, "tokenizer.ggml.padding_token_id", pad_token) ||
            !expected_tensor(data, "position_embd.weight", max_context + 2) ||
            !expected_tensor(data, "token_embd.weight", vocab_size)) {
        last_error = "expected the full-position FP32 DeskLemur BGE-M3 GGUF";
        return false;
    }
    const auto count = gguf_get_n_tensors(data);
    if (count != 389) {
        last_error = "invalid BGE-M3 tensor count";
        return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        if (gguf_get_tensor_type(data, i) != GGML_TYPE_F32) {
            last_error = "BGE-M3 contains a non-FP32 weight tensor";
            return false;
        }
    }
    return true;
}

bool reserve_context(encoder & state, uint32_t count) {
    if (state.context && count <= state.context_capacity) {
        return true;
    }
    uint32_t capacity = std::max(first_context, state.context_capacity);
    while (capacity < count) {
        capacity *= 2;
    }
    capacity = std::min(capacity, state.token_limit);
    // Avoid retaining both large scratch allocations while growing the context.
    state.context.reset();
    state.context_capacity = 0;
    auto args = llama_context_default_params();
    args.n_ctx = capacity;
    args.n_batch = capacity;
    args.n_ubatch = capacity;
    args.n_threads = state.threads;
    args.n_threads_batch = state.threads;
    args.embeddings = true;
    args.pooling_type = LLAMA_POOLING_TYPE_CLS;
    args.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    args.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    args.offload_kqv = false;
    args.op_offload = false;
    state.context.reset(llama_init_from_model(state.model.get(), args));
    if (!state.context || llama_pooling_type(state.context.get()) != LLAMA_POOLING_TYPE_CLS) {
        state.context.reset();
        last_error = "cannot allocate the BGE-M3 encoder context";
        return false;
    }
    state.context_capacity = capacity;
    return true;
}
}

uint32_t desk_bge_abi_version(void) {
    return DESK_BGE_ABI_VERSION;
}

const char * desk_bge_error(void) {
    return last_error;
}

void * desk_bge_open_ex(const char * path, int32_t threads, uint32_t max_tokens, int32_t lazy_rows) {
    last_error = "";
    if (!path || !*path || threads <= 0 || threads > 256 || max_tokens < 2 ||
            max_tokens > max_context || (lazy_rows != 0 && lazy_rows != 1)) {
        last_error = "invalid GGUF path, threads, context, or mmap mode";
        return nullptr;
    }
    try {
        std::call_once(backend_init, [] {
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
                    std::fputs(text, stderr);
                }
            }, nullptr);
            llama_backend_init();
        });
        if (!expected_gguf(path)) {
            return nullptr;
        }
        if (lazy_rows && !llama_supports_mmap()) {
            last_error = "lazy BGE-M3 token rows require mmap support";
            return nullptr;
        }
        auto state = std::make_unique<encoder>();
        auto args = llama_model_default_params();
        args.n_gpu_layers = 0;
        args.load_mode = lazy_rows ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_AUTO;
        args.lazy_mode = lazy_rows ? LLAMA_LAZY_MODE_ON : LLAMA_LAZY_MODE_OFF;
        args.progress_callback = [](float, void *) { return true; };
        state->model.reset(llama_model_load_from_file(path, args));
        if (!state->model) {
            last_error = "cannot load BGE-M3 GGUF";
            return nullptr;
        }
        state->vocab = llama_model_get_vocab(state->model.get());
        if (!state->vocab || llama_vocab_n_tokens(state->vocab) != vocab_size ||
                llama_vocab_pad(state->vocab) != pad_token ||
                llama_model_n_embd_out(state->model.get()) != width ||
                llama_model_n_ctx_train(state->model.get()) != static_cast<int32_t>(max_context)) {
            last_error = "incompatible BGE-M3 vocabulary or dimensions";
            return nullptr;
        }
        state->threads = threads;
        state->token_limit = max_tokens;
        state->lazy_rows = lazy_rows != 0;
        return state.release();
    } catch (...) {
        last_error = "BGE-M3 model initialization failed";
        return nullptr;
    }
}

void * desk_bge_open(const char * path, int32_t threads, uint32_t max_tokens) {
    return desk_bge_open_ex(path, threads, max_tokens, 1);
}

int32_t desk_bge_get_status(void * handle, struct desk_bge_status_v1 * out, size_t out_bytes) {
    last_error = "";
    if (!handle || !out || out_bytes < sizeof(*out)) {
        last_error = "invalid BGE-M3 status buffer";
        return -1;
    }
    const auto & state = *static_cast<encoder *>(handle);
    uint32_t flags = DESK_BGE_STATUS_FULL_POSITIONS;
    if (state.lazy_rows) {
        flags |= DESK_BGE_STATUS_LAZY_ROWS;
    }
#if defined(DESK_BGE_APPLE_ACCELERATE)
    flags |= DESK_BGE_STATUS_APPLE_BLAS;
#endif
    *out = {DESK_BGE_ABI_VERSION, static_cast<uint32_t>(sizeof(*out)), width,
            state.token_limit, state.context_capacity, static_cast<uint32_t>(state.threads), flags, 0};
    return 0;
}

int32_t desk_bge_tokenize(void * handle, const char * text, int32_t len, int32_t * output, int32_t capacity) {
    last_error = "";
    if (!handle || !text || len < 0 || len > max_text_bytes || !output || capacity <= 0 || capacity > max_text_bytes) {
        last_error = "invalid native tokenizer input or capacity";
        return -1;
    }
    try {
        const auto & state = *static_cast<encoder *>(handle);
        const int32_t count = llama_tokenize(state.vocab, text, len, output, capacity, true, true);
        if (count < 0 || count > capacity) {
            last_error = "tokenization failed or capacity was exceeded";
            return -1;
        }
        return count;
    } catch (...) {
        last_error = "native tokenizer failed";
        return -1;
    }
}

int32_t desk_bge_encode(void * handle, const int32_t * ids, int32_t count, float * output, int32_t out_width) {
    last_error = "";
    auto * state = static_cast<encoder *>(handle);
    if (!state || !ids || !output || out_width != width || count <= 0 ||
            static_cast<uint32_t>(count) > state->token_limit) {
        last_error = "invalid encoder input or output dimensions";
        return -1;
    }
    try {
        for (int32_t i = 0; i < count; ++i) {
            if (ids[i] < 0 || ids[i] >= vocab_size) {
                last_error = "token id outside the BGE-M3 vocabulary";
                return -1;
            }
            state->tokens[i] = ids[i];
            state->positions[i] = i;
        }
        if (!reserve_context(*state, static_cast<uint32_t>(count))) {
            return -1;
        }
        auto * context = state->context.get();
        if (llama_encode(context, state->batch(count)) != 0) {
            last_error = "native BGE-M3 encode failed";
            return -1;
        }
        llama_synchronize(context);
        const float * cls = llama_get_embeddings_seq(context, 0);
        if (!cls) {
            last_error = "BGE-M3 output is missing its CLS embedding";
            return -1;
        }
        double sum = 0;
        for (int32_t i = 0; i < width; ++i) {
            const double value = cls[i];
            sum += value * value;
        }
        if (!std::isfinite(sum) || sum <= 0) {
            last_error = "BGE-M3 produced a non-finite or zero embedding";
            return -1;
        }
        const double norm = std::sqrt(sum);
        for (int32_t i = 0; i < width; ++i) {
            output[i] = static_cast<float>(cls[i] / norm);
        }
        return 0;
    } catch (...) {
        last_error = "native BGE-M3 encoder failed";
        return -1;
    }
}

void desk_bge_close(void * handle) {
    delete static_cast<encoder *>(handle);
}
