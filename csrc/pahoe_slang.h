/*
 * pahoe_slang.h — In-process Slang compiler + reflection C API for pahoehoe.
 */
#ifndef PAHOE_SLANG_H
#define PAHOE_SLANG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PahoeSlangOutput {
    int32_t ok;               /* 1 on success, 0 on compile/link error */
    uint8_t *spv_bytes;       /* owned SPIR-V bytecode buffer (NULL on error) */
    size_t spv_size;          /* byte length of spv_bytes */
    char *reflection_json;    /* owned UTF-8 JSON with bindings, push fields, threadgroup */
    char *diagnostics;        /* owned UTF-8 compiler diagnostics (may be empty) */
} PahoeSlangOutput;

/*
 * Compile a Slang source string in-process to SPIR-V and reflect its layout.
 * `search_paths` is an array of `num_search_paths` directory paths for `import`.
 * Free the result with `pahoe_slang_free_output`.
 */
PahoeSlangOutput *pahoe_slang_compile_source(
    const char *module_name,
    const char *source_code,
    const char *entry_name,
    const char *const *search_paths,
    uint32_t num_search_paths
);

void pahoe_slang_free_output(PahoeSlangOutput *out);

#ifdef __cplusplus
}
#endif

#endif /* PAHOE_SLANG_H */
