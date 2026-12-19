#ifndef DESKLEMUR_BGE_BRIDGE_H
#define DESKLEMUR_BGE_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(DESK_BGE_BUILD_DLL)
#    define DESK_BGE_API __declspec(dllexport)
#  else
#    define DESK_BGE_API __declspec(dllimport)
#  endif
#else
#  define DESK_BGE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DESK_BGE_ABI_VERSION = 1,
    DESK_BGE_STATUS_APPLE_BLAS = 1u << 0,
    DESK_BGE_STATUS_LAZY_ROWS = 1u << 1,
    DESK_BGE_STATUS_FULL_POSITIONS = 1u << 2,
};

struct desk_bge_status_v1 {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t dimensions;
    uint32_t max_tokens;
    uint32_t context_capacity;
    uint32_t threads;
    uint32_t flags;
    uint32_t reserved;
};

DESK_BGE_API uint32_t desk_bge_abi_version(void);
DESK_BGE_API const char * desk_bge_error(void);

// Use a UTF-8 path to the pinned, locally verified model. lazy_rows is 0 or 1.
// Context scratch is allocated on first encode, not model open.
DESK_BGE_API void * desk_bge_open_ex(const char * path, int32_t threads, uint32_t max_tokens, int32_t lazy_rows);
DESK_BGE_API void * desk_bge_open(const char * path, int32_t threads, uint32_t max_tokens);

// Calls on the same handle must not overlap. Error text is local to the calling thread.
DESK_BGE_API int32_t desk_bge_get_status(void * handle, struct desk_bge_status_v1 * out, size_t out_bytes);
DESK_BGE_API int32_t desk_bge_tokenize(void * handle, const char * text, int32_t len, int32_t * output, int32_t capacity);
DESK_BGE_API int32_t desk_bge_encode(void * handle, const int32_t * ids, int32_t count, float * output, int32_t width);
DESK_BGE_API void desk_bge_close(void * handle);

#ifdef __cplusplus
}
#endif

#endif
