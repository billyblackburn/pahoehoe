/*
 * pahoehoe C SDK + Apache Arrow C Data Interface example.
 *
 * A dependency-free C11 example showing zero-copy ArrowArray / ArrowSchema
 * handoff across the C SDK:
 *
 *   1. A producer builds a nullable float32 ArrowSchema + ArrowArray with a
 *      non-zero offset (a slice of a larger buffer) and a validity bitmap.
 *   2. A consumer reads array->buffers directly (no Arrow normalization copy),
 *      uploads the raw values + bitmap to PahoeBuffers, runs a Slang kernel
 *      that applies Arrow offset + Kleene null semantics on the GPU, and
 *      downloads the result into fresh ArrowArray buffers.
 *   3. The output ArrowSchema (preserving metadata) and ArrowArray are moved
 *      and released with standard Arrow C Data callbacks. The same path is
 *      exercised for an all-valid column with a NULL validity bitmap.
 *
 * The Arrow C Data structs below are the canonical ABI (nanoarrow, PyArrow,
 * Arrow C++, Polars, DuckDB, etc. all speak it), defined inline so this
 * example needs only <pahoe/pahoe.h> and the C11 standard library. Data
 * crossing the host<->Vulkan boundary is transferred explicitly with
 * pahoe_buf_upload/download; no intermediate Arrow copy is made.
 *
 * Build with CMake (build tree target `pahoe_c_arrow_example`) or:
 *   cc arrow_c_data.c $(pkg-config --cflags --libs pahoe) -o pahoe_c_arrow_example
 *   ./pahoe_c_arrow_example
 */
#include <pahoe/pahoe.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Arrow C Data Interface ABI (https://arrow.apache.org/docs/format/CDataInterface.html) */
/* ------------------------------------------------------------------------- */

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

/* ABI layout checks for Linux x86_64 / aarch64 (LP64). */
_Static_assert(sizeof(int64_t) == 8, "Arrow C Data requires 64-bit fields");
_Static_assert(sizeof(struct ArrowSchema) == 72, "unexpected ArrowSchema layout");
_Static_assert(offsetof(struct ArrowSchema, release) == 56, "unexpected ArrowSchema.release offset");
_Static_assert(sizeof(struct ArrowArray) == 80, "unexpected ArrowArray layout");
_Static_assert(offsetof(struct ArrowArray, release) == 64, "unexpected ArrowArray.release offset");

/* ------------------------------------------------------------------------- */
/* Small Arrow helpers: bitmaps, metadata, ownership, move semantics         */
/* ------------------------------------------------------------------------- */

static int bitmap_get(const uint8_t *bitmap, int64_t index) {
    return (bitmap[index >> 3] >> (index & 7)) & 1;
}

static void bitmap_set(uint8_t *bitmap, int64_t index) {
    bitmap[index >> 3] |= (uint8_t)(1u << (index & 7));
}

static int32_t metadata_read_i32(const char **cursor) {
    int32_t value = 0;
    memcpy(&value, *cursor, sizeof(value));
    *cursor += sizeof(value);
    return value;
}

static void metadata_write_i32(char **cursor, int32_t value) {
    memcpy(*cursor, &value, sizeof(value));
    *cursor += sizeof(value);
}

/* Compute the byte size of an Arrow binary metadata blob (validates bounds). */
static int arrow_metadata_nbytes(const char *metadata, size_t *out_size) {
    if (out_size) *out_size = 0;
    if (!metadata) return 0;
    const char *p = metadata;
    const size_t limit = 1u << 20;
    int32_t count = metadata_read_i32(&p);
    if (count < 0 || count > 1024) return -1;
    size_t total = 4;
    for (int32_t i = 0; i < count; ++i) {
        if (total + 4 > limit) return -1;
        int32_t key_len = metadata_read_i32(&p);
        total += 4;
        if (key_len < 0 || (size_t)key_len > limit - total) return -1;
        p += key_len;
        total += (size_t)key_len;
        if (total + 4 > limit) return -1;
        int32_t value_len = metadata_read_i32(&p);
        total += 4;
        if (value_len < 0 || (size_t)value_len > limit - total) return -1;
        p += value_len;
        total += (size_t)value_len;
    }
    if (out_size) *out_size = total;
    return 0;
}

static char *arrow_metadata_encode_pair(const char *key, const char *value, size_t *out_size) {
    int32_t count = 1;
    int32_t key_len = (int32_t)strlen(key);
    int32_t value_len = (int32_t)strlen(value);
    size_t total = 4u + 4u + (size_t)key_len + 4u + (size_t)value_len;
    char *buffer = (char *)calloc(1, total);
    if (!buffer) return NULL;
    char *p = buffer;
    metadata_write_i32(&p, count);
    metadata_write_i32(&p, key_len);
    memcpy(p, key, (size_t)key_len);
    p += key_len;
    metadata_write_i32(&p, value_len);
    memcpy(p, value, (size_t)value_len);
    if (out_size) *out_size = total;
    return buffer;
}

struct owned_schema {
    char *metadata;
};

static void owned_schema_release(struct ArrowSchema *schema) {
    if (!schema || !schema->release) return;
    struct owned_schema *priv = (struct owned_schema *)schema->private_data;
    if (priv) {
        free(priv->metadata);
        free(priv);
    }
    schema->format = NULL;
    schema->name = NULL;
    schema->metadata = NULL;
    schema->n_children = 0;
    schema->children = NULL;
    schema->dictionary = NULL;
    schema->private_data = NULL;
    schema->release = NULL;
}

static int owned_schema_init(struct ArrowSchema *out, const char *format, const char *name,
                             const char *metadata, size_t metadata_size) {
    struct owned_schema *priv = (struct owned_schema *)calloc(1, sizeof(*priv));
    if (!priv) return -1;
    if (metadata && metadata_size > 0) {
        priv->metadata = (char *)malloc(metadata_size);
        if (!priv->metadata) {
            free(priv);
            return -1;
        }
        memcpy(priv->metadata, metadata, metadata_size);
    }
    memset(out, 0, sizeof(*out));
    out->format = format;
    out->name = name;
    out->metadata = priv->metadata;
    out->flags = ARROW_FLAG_NULLABLE;
    out->n_children = 0;
    out->children = NULL;
    out->dictionary = NULL;
    out->release = owned_schema_release;
    out->private_data = priv;
    return 0;
}

int pahoe_arrow_example_build(struct ArrowSchema *out_schema, struct ArrowArray *out_array);

struct owned_array {
    void *validity;
    void *values;
    const void *buffers[2];
};

static void owned_array_release(struct ArrowArray *array) {
    if (!array || !array->release) return;
    struct owned_array *priv = (struct owned_array *)array->private_data;
    if (priv) {
        free(priv->validity);
        free(priv->values);
        free(priv);
    }
    array->length = 0;
    array->null_count = 0;
    array->offset = 0;
    array->n_buffers = 0;
    array->buffers = NULL;
    array->children = NULL;
    array->dictionary = NULL;
    array->private_data = NULL;
    array->release = NULL;
}

static int owned_array_init(struct ArrowArray *out, void *validity, void *values,
                            int64_t length, int64_t null_count) {
    struct owned_array *priv = (struct owned_array *)calloc(1, sizeof(*priv));
    if (!priv) return -1;
    priv->validity = validity;
    priv->values = values;
    priv->buffers[0] = validity;
    priv->buffers[1] = values;
    memset(out, 0, sizeof(*out));
    out->length = length;
    out->null_count = null_count;
    out->offset = 0;
    out->n_buffers = 2;
    out->buffers = priv->buffers;
    out->children = NULL;
    out->dictionary = NULL;
    out->release = owned_array_release;
    out->private_data = priv;
    return 0;
}

/* A borrowed input array: the producer keeps ownership of the backing memory. */
static void borrowed_array_release(struct ArrowArray *array) {
    if (!array) return;
    array->private_data = NULL;
    array->release = NULL;
}

static void arrow_schema_release(struct ArrowSchema *schema) {
    if (schema && schema->release) schema->release(schema);
}

static void arrow_array_release(struct ArrowArray *array) {
    if (array && array->release) array->release(array);
}

/* ------------------------------------------------------------------------- */
/* GPU kernel: Arrow offset + validity bitmap + scale                         */
/* ------------------------------------------------------------------------- */

static const char *kArrowScaleSource =
    "[[vk::binding(0, 0)]] StructuredBuffer<float> values_buf;\n"
    "[[vk::binding(1, 0)]] StructuredBuffer<uint> validity_buf;\n"
    "[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;\n"
    "struct ArrowParams { uint length; uint offset; float scale; uint has_validity; };\n"
    "[[vk::push_constant]] ConstantBuffer<ArrowParams> pc;\n"
    "[shader(\"compute\")] [numthreads(64, 1, 1)]\n"
    "void arrow_scale_kernel(uint3 tid : SV_DispatchThreadID) {\n"
    "    uint i = tid.x;\n"
    "    if (i >= pc.length) return;\n"
    "    uint src = pc.offset + i;\n"
    "    bool valid = true;\n"
    "    if (pc.has_validity != 0u) {\n"
    "        uint word = validity_buf[src >> 5];\n"
    "        valid = ((word >> (src & 31u)) & 1u) != 0u;\n"
    "    }\n"
    "    out_buf[i] = valid ? values_buf[src] * pc.scale : 0.0f;\n"
    "}\n";

struct ArrowParams {
    uint32_t length;
    uint32_t offset;
    float scale;
    uint32_t has_validity;
};

_Static_assert(sizeof(struct ArrowParams) == 16, "unexpected ArrowParams layout");

/*
 * Import a nullable float32 ArrowSchema/ArrowArray, read offsets/validity
 * semantics directly from its buffers, run the GPU kernel, and return a
 * freshly-owned ArrowSchema/ArrowArray (offset 0, metadata preserved).
 *
 * The input structs are borrowed for the call; the output structs must be
 * released by the caller via their release callbacks or moved with
 * arrow_schema_move/arrow_array_move.
 */
static int arrow_scale_column(PahoeContext *ctx, const struct ArrowSchema *schema,
                              const struct ArrowArray *input, float scale,
                              struct ArrowSchema *out_schema, struct ArrowArray *out_array) {
    memset(out_schema, 0, sizeof(*out_schema));
    memset(out_array, 0, sizeof(*out_array));

    if (!schema->release || !input->release) {
        fprintf(stderr, "arrow example: released ArrowSchema/ArrowArray passed to consumer\n");
        return 1;
    }
    if (!schema->format || strcmp(schema->format, "f") != 0 ||
        schema->n_children != 0 || schema->dictionary != NULL) {
        fprintf(stderr, "arrow example: only a non-nested float32 column (format \"f\") is supported\n");
        return 1;
    }
    if (input->n_buffers != 2 || input->n_children != 0 || input->dictionary != NULL) {
        fprintf(stderr, "arrow example: unexpected ArrowArray layout for float32 column\n");
        return 1;
    }
    if (input->length < 0 || input->offset < 0 || input->length > INT64_MAX - input->offset) {
        fprintf(stderr, "arrow example: invalid ArrowArray length/offset\n");
        return 1;
    }
    if ((uint64_t)input->length > UINT32_MAX || (uint64_t)input->offset > UINT32_MAX) {
        fprintf(stderr, "arrow example: column exceeds the example's 32-bit index range\n");
        return 1;
    }

    size_t metadata_size = 0;
    if (schema->metadata && arrow_metadata_nbytes(schema->metadata, &metadata_size) != 0) {
        fprintf(stderr, "arrow example: malformed Arrow schema metadata\n");
        return 1;
    }
    if (owned_schema_init(out_schema, "f", "scaled", schema->metadata, metadata_size) != 0) {
        fprintf(stderr, "arrow example: out of memory creating output schema\n");
        return 1;
    }

    const int64_t length = input->length;
    const int64_t offset = input->offset;
    if (length == 0) {
        if (owned_array_init(out_array, NULL, NULL, 0, 0) != 0) {
            arrow_schema_release(out_schema);
            fprintf(stderr, "arrow example: out of memory creating empty output array\n");
            return 1;
        }
        return 0;
    }

    if (!input->buffers || !input->buffers[1]) {
        arrow_schema_release(out_schema);
        fprintf(stderr, "arrow example: ArrowArray values buffer is NULL\n");
        return 1;
    }

    const float *in_values = (const float *)input->buffers[1];
    const uint8_t *in_validity = input->buffers[0] ? (const uint8_t *)input->buffers[0] : NULL;
    const int64_t total = offset + length;

    /* Slice the validity bitmap (handles non-byte-aligned offsets) and validate null_count. */
    const size_t out_bitmap_bytes = (size_t)((length + 7) / 8);
    uint8_t *out_validity = NULL;
    int64_t out_null_count = 0;
    if (in_validity) {
        out_validity = (uint8_t *)calloc(1, out_bitmap_bytes);
        if (!out_validity) {
            arrow_schema_release(out_schema);
            fprintf(stderr, "arrow example: out of memory creating validity bitmap\n");
            return 1;
        }
        for (int64_t i = 0; i < length; ++i) {
            if (bitmap_get(in_validity, offset + i)) {
                bitmap_set(out_validity, i);
            } else {
                out_null_count++;
            }
        }
        if (input->null_count >= 0 && input->null_count != out_null_count) {
            free(out_validity);
            arrow_schema_release(out_schema);
            fprintf(stderr, "arrow example: ArrowArray null_count mismatch (declared %lld, found %lld)\n",
                    (long long)input->null_count, (long long)out_null_count);
            return 1;
        }
        if (out_null_count == 0) {
            free(out_validity);
            out_validity = NULL;
        }
    } else if (input->null_count > 0) {
        arrow_schema_release(out_schema);
        fprintf(stderr, "arrow example: ArrowArray has nulls but no validity bitmap\n");
        return 1;
    }

    /* Raw Arrow bitmap bytes round-tripped into little-endian 32-bit words for the GPU. */
    const size_t bitmap_bytes = (size_t)((total + 7) / 8);
    size_t bitmap_words = (bitmap_bytes + 3u) / 4u;
    if (bitmap_words == 0) bitmap_words = 1;
    uint32_t *validity_words = (uint32_t *)calloc(bitmap_words, sizeof(uint32_t));
    if (!validity_words) {
        free(out_validity);
        arrow_schema_release(out_schema);
        fprintf(stderr, "arrow example: out of memory preparing validity bitmap\n");
        return 1;
    }
    if (in_validity) memcpy(validity_words, in_validity, bitmap_bytes);

    float *out_values = (float *)calloc((size_t)length, sizeof(float));
    if (!out_values) {
        free(validity_words);
        free(out_validity);
        arrow_schema_release(out_schema);
        fprintf(stderr, "arrow example: out of memory creating output values buffer\n");
        return 1;
    }

    PahoeBuffer *in_values_buf = NULL;
    PahoeBuffer *validity_buf = NULL;
    PahoeBuffer *out_values_buf = NULL;
    PahoeKernel *kernel = NULL;
    PahoeSlangOutput *compiled = NULL;
    int rc = 1;

    const uint64_t in_values_bytes = (uint64_t)total * sizeof(float);
    const uint64_t validity_bytes = (uint64_t)bitmap_words * 4u;
    const uint64_t out_values_bytes = (uint64_t)length * sizeof(float);

    in_values_buf = pahoe_buf_create(ctx, in_values_bytes);
    validity_buf = pahoe_buf_create(ctx, validity_bytes);
    out_values_buf = pahoe_buf_create(ctx, out_values_bytes);
    if (!in_values_buf || !validity_buf || !out_values_buf) {
        fprintf(stderr, "arrow example: %s\n", pahoe_last_error());
        goto cleanup;
    }
    if (pahoe_buf_upload(ctx, in_values_buf, in_values, in_values_bytes) != 0 ||
        pahoe_buf_upload(ctx, validity_buf, validity_words, validity_bytes) != 0) {
        fprintf(stderr, "arrow example: %s\n", pahoe_last_error());
        goto cleanup;
    }

    compiled = pahoe_slang_compile_source("c_arrow_scale", kArrowScaleSource, "arrow_scale_kernel", NULL, 0);
    if (!compiled) {
        fprintf(stderr, "arrow example: %s\n", pahoe_last_error());
        goto cleanup;
    }
    if (!compiled->ok) {
        fprintf(stderr, "arrow example: Slang compile failed:\n%s\n",
                compiled->diagnostics ? compiled->diagnostics : "(no diagnostics)");
        goto cleanup;
    }
    kernel = pahoe_kernel_create(
        ctx,
        (const uint32_t *)compiled->spv_bytes,
        compiled->spv_size,
        "arrow_scale_kernel",
        3,
        (uint32_t)sizeof(struct ArrowParams));
    if (!kernel) {
        fprintf(stderr, "arrow example: %s\n", pahoe_last_error());
        goto cleanup;
    }

    PahoeBuffer *buffers[3] = {in_values_buf, validity_buf, out_values_buf};
    struct ArrowParams pc = {
        .length = (uint32_t)length,
        .offset = (uint32_t)offset,
        .scale = scale,
        .has_validity = in_validity ? 1u : 0u,
    };
    const uint32_t grid_x = (uint32_t)((length + 63) / 64);
    if (pahoe_dispatch(ctx, kernel, buffers, 3, &pc, (uint32_t)sizeof(pc), grid_x, 1, 1) != 0 ||
        pahoe_flush(ctx) != 0 ||
        pahoe_buf_download(ctx, out_values_buf, out_values, out_values_bytes) != 0) {
        fprintf(stderr, "arrow example: %s\n", pahoe_last_error());
        goto cleanup;
    }

    if (owned_array_init(out_array, out_validity, out_values, length, out_null_count) != 0) {
        fprintf(stderr, "arrow example: out of memory creating output ArrowArray\n");
        goto cleanup;
    }
    out_validity = NULL;
    out_values = NULL;
    rc = 0;

cleanup:
    if (compiled) pahoe_slang_free_output(compiled);
    if (kernel) pahoe_kernel_destroy(ctx, kernel);
    if (in_values_buf) pahoe_buf_destroy(ctx, in_values_buf);
    if (validity_buf) pahoe_buf_destroy(ctx, validity_buf);
    if (out_values_buf) pahoe_buf_destroy(ctx, out_values_buf);
    free(validity_words);
    if (rc != 0) {
        free(out_validity);
        free(out_values);
        arrow_schema_release(out_schema);
    }
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Demo producer/consumer path                                                */
/* ------------------------------------------------------------------------- */

static int verify_all_valid_path(PahoeContext *ctx, const char *metadata, size_t metadata_size) {
    static const float backing[4] = {1.0f, -2.0f, 0.5f, 3.25f};
    static const float expected[4] = {2.5f, -5.0f, 1.25f, 8.125f};
    const void *buffers[2] = {NULL, backing};

    struct ArrowSchema in_schema = {0};
    struct ArrowArray in_array = {0};
    struct ArrowSchema out_schema = {0};
    struct ArrowArray out_array = {0};
    int rc = 1;

    if (owned_schema_init(&in_schema, "f", "all_valid", metadata, metadata_size) != 0) {
        fprintf(stderr, "arrow example: out of memory creating all-valid schema\n");
        return 1;
    }
    memset(&in_array, 0, sizeof(in_array));
    in_array.length = 4;
    in_array.null_count = 0;
    in_array.offset = 0;
    in_array.n_buffers = 2;
    in_array.n_children = 0;
    in_array.buffers = buffers;
    in_array.children = NULL;
    in_array.dictionary = NULL;
    in_array.release = borrowed_array_release;

    if (arrow_scale_column(ctx, &in_schema, &in_array, 2.5f, &out_schema, &out_array) != 0) {
        goto cleanup;
    }
    if (out_array.buffers[0] != NULL || out_array.null_count != 0 || out_array.length != 4) {
        fprintf(stderr, "arrow example: all-valid column unexpectedly gained a validity bitmap\n");
        goto cleanup;
    }
    const float *got = (const float *)out_array.buffers[1];
    for (int i = 0; i < 4; ++i) {
        if (fabsf(got[i] - expected[i]) > 1e-6f) {
            fprintf(stderr, "arrow example: all-valid mismatch at %d: got %f expected %f\n",
                    i, got[i], expected[i]);
            goto cleanup;
        }
    }
#ifndef PAHOE_ARROW_NO_MAIN
    printf("all-valid ArrowArray: length=4 offset=0 null_count=0 validity=NULL\n");
#endif
    rc = 0;

cleanup:
    arrow_array_release(&out_array);
    arrow_schema_release(&out_schema);
    arrow_array_release(&in_array);
    arrow_schema_release(&in_schema);
    return rc;
}

/*
 * Exported entry point (also callable from a shared library / FFI test):
 * fills caller-provided ArrowSchema/ArrowArray with the owned, verified output
 * of the sliced nullable float32 demo column. Returns 0 on success.
 */
int pahoe_arrow_example_build(struct ArrowSchema *out_schema, struct ArrowArray *out_array) {
    if (!out_schema || !out_array) return 1;
    memset(out_schema, 0, sizeof(*out_schema));
    memset(out_array, 0, sizeof(*out_array));
    if (pahoe_device_count() < 1) {
        fprintf(stderr, "No Vulkan compute device available\n");
        return 2;
    }

    PahoeContext *ctx = pahoe_ctx_create(0);
    if (!ctx) {
        fprintf(stderr, "FAIL: %s\n", pahoe_last_error());
        return 1;
    }
    const uint32_t api = pahoe_device_api_version(ctx);
#ifndef PAHOE_ARROW_NO_MAIN
    printf("device: %s (Vulkan %u.%u.%u)\n", pahoe_device_name(ctx),
           (api >> 22) & 0x7Fu, (api >> 12) & 0x3FFu, api & 0xFFFu);
#else
    (void)api;
#endif

    enum {
        kBackingLength = 16,
        kSliceOffset = 3,
        kSliceLength = 11,
    };
    const float scale = 2.5f;
    float backing[kBackingLength];
    uint8_t validity[2] = {0, 0};
    for (int i = 0; i < kBackingLength; ++i) {
        backing[i] = (float)i * 0.5f - 2.0f;
        /* Nulls at backing indices 2, 5, 8, 12, 15; the slice sees 5, 8, 12. */
        if (i != 2 && i != 5 && i != 8 && i != 12 && i != 15) {
            bitmap_set(validity, i);
        }
    }

    size_t metadata_size = 0;
    char *metadata = arrow_metadata_encode_pair("pahoe:example", "c-sdk", &metadata_size);
    if (!metadata) {
        fprintf(stderr, "arrow example: out of memory encoding schema metadata\n");
        pahoe_ctx_destroy(ctx);
        return 1;
    }

    const void *in_buffers[2] = {validity, backing};
    struct ArrowSchema in_schema = {0};
    struct ArrowArray in_array = {0};
    int rc = 1;

    if (owned_schema_init(&in_schema, "f", "signal", metadata, metadata_size) != 0) {
        fprintf(stderr, "arrow example: out of memory creating input schema\n");
        goto cleanup;
    }
    memset(&in_array, 0, sizeof(in_array));
    in_array.length = kSliceLength;
    in_array.null_count = 3;
    in_array.offset = kSliceOffset;
    in_array.n_buffers = 2;
    in_array.n_children = 0;
    in_array.buffers = in_buffers;
    in_array.children = NULL;
    in_array.dictionary = NULL;
    in_array.release = borrowed_array_release;

    /* Producer -> consumer handoff: structs are passed by pointer; buffers stay in place. */
    if (arrow_scale_column(ctx, &in_schema, &in_array, scale, out_schema, out_array) != 0) {
        goto cleanup;
    }

    /* Verify schema metadata was preserved and the output layout is normalized. */
    size_t out_metadata_size = 0;
    if (!out_schema->release || !out_array->release ||
        strcmp(out_schema->format, "f") != 0 || strcmp(out_schema->name, "scaled") != 0 ||
        (out_schema->flags & ARROW_FLAG_NULLABLE) == 0 ||
        arrow_metadata_nbytes(out_schema->metadata, &out_metadata_size) != 0 ||
        out_metadata_size != metadata_size ||
        memcmp(out_schema->metadata, metadata, metadata_size) != 0) {
        fprintf(stderr, "arrow example: output schema/metadata mismatch\n");
        goto cleanup;
    }
    if (out_array->length != kSliceLength || out_array->offset != 0 ||
        out_array->null_count != 3 || out_array->n_buffers != 2 ||
        !out_array->buffers || !out_array->buffers[0] || !out_array->buffers[1]) {
        fprintf(stderr, "arrow example: unexpected output ArrowArray metadata\n");
        goto cleanup;
    }

    /* Verify zero-copy output buffers directly (offset bits repacked on CPU, values from GPU). */
    const uint8_t *out_validity = (const uint8_t *)out_array->buffers[0];
    const float *out_values = (const float *)out_array->buffers[1];
    for (int64_t i = 0; i < kSliceLength; ++i) {
        const int64_t src = kSliceOffset + i;
        const int expected_valid = bitmap_get(validity, src);
        if (bitmap_get(out_validity, i) != expected_valid) {
            fprintf(stderr, "arrow example: output validity mismatch at %lld\n", (long long)i);
            goto cleanup;
        }
        const float expected = expected_valid ? backing[src] * scale : 0.0f;
        if (fabsf(out_values[i] - expected) > 1e-6f) {
            fprintf(stderr, "arrow example: output value mismatch at %lld: got %f expected %f\n",
                    (long long)i, out_values[i], expected);
            goto cleanup;
        }
    }

    if (verify_all_valid_path(ctx, metadata, metadata_size) != 0) {
        goto cleanup;
    }
    rc = 0;

cleanup:
    arrow_array_release(&in_array);
    arrow_schema_release(&in_schema);
    free(metadata);
    pahoe_ctx_destroy(ctx);
    if (rc != 0) {
        arrow_array_release(out_array);
        arrow_schema_release(out_schema);
    }
    return rc;
}

#ifndef PAHOE_ARROW_NO_MAIN
static void arrow_schema_move(struct ArrowSchema *dst, struct ArrowSchema *src) {
    *dst = *src;
    src->release = NULL;
    src->private_data = NULL;
}

static void arrow_array_move(struct ArrowArray *dst, struct ArrowArray *src) {
    *dst = *src;
    src->release = NULL;
    src->private_data = NULL;
}

int main(void) {
    printf("pahoe C SDK %s — Arrow C Data example\n", PAHOE_VERSION_STRING);

    struct ArrowSchema schema = {0};
    struct ArrowArray array = {0};
    const int rc = pahoe_arrow_example_build(&schema, &array);
    if (rc != 0) return rc;

    /* Demonstrate Arrow C Data struct move semantics without copying buffers. */
    struct ArrowSchema moved_schema = {0};
    struct ArrowArray moved_array = {0};
    arrow_schema_move(&moved_schema, &schema);
    arrow_array_move(&moved_array, &array);
    if (schema.release != NULL || array.release != NULL) {
        fprintf(stderr, "arrow example: move did not clear source release callbacks\n");
        arrow_array_release(&moved_array);
        arrow_schema_release(&moved_schema);
        return 1;
    }

    printf("schema: format=%s name=%s flags=%lld metadata=pahoe:example=c-sdk\n",
           moved_schema.format, moved_schema.name, (long long)moved_schema.flags);
    printf("ArrowArray: length=%lld offset=%lld null_count=%lld buffers=%lld (zero-copy handoff)\n",
           (long long)moved_array.length, (long long)moved_array.offset,
           (long long)moved_array.null_count, (long long)moved_array.n_buffers);

    /* A downstream consumer reads the moved buffers directly; release frees them. */
    const float *values = (const float *)moved_array.buffers[1];
    const uint8_t *validity = (const uint8_t *)moved_array.buffers[0];
    int valid_count = 0;
    for (int64_t i = 0; i < moved_array.length; ++i) {
        if (bitmap_get(validity, i)) {
            if (!isfinite(values[i])) {
                fprintf(stderr, "arrow example: non-finite valid output at %lld\n", (long long)i);
                arrow_array_release(&moved_array);
                arrow_schema_release(&moved_schema);
                return 1;
            }
            valid_count++;
        }
    }
    if (valid_count != moved_array.length - moved_array.null_count) {
        fprintf(stderr, "arrow example: validity bitmap does not match null_count\n");
        arrow_array_release(&moved_array);
        arrow_schema_release(&moved_schema);
        return 1;
    }

    arrow_array_release(&moved_array);
    arrow_schema_release(&moved_schema);
    printf("pahoe_c_arrow_c_data OK (offset=%d length=%d null_count=%d + all-valid)\n",
           (int)3, (int)11, (int)3);
    return 0;
}
#endif /* PAHOE_ARROW_NO_MAIN */
