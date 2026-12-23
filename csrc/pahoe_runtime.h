/*
 * pahoe_runtime.h — Slim C11 Vulkan/SPIR-V compute runtime for pahoehoe.
 */
#ifndef PAHOE_RUNTIME_H
#define PAHOE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PahoeContext PahoeContext;
typedef struct PahoeBuffer PahoeBuffer;
typedef struct PahoeKernel PahoeKernel;

/* Last error string (thread-local static buffer, never NULL). */
const char *pahoe_last_error(void);

typedef struct PahoeMemoryInfo {
    uint64_t allocated_bytes;   /* live buffers owned by callers */
    uint64_t reserved_bytes;    /* allocated + pool + pending-free + staging */
    uint64_t pool_bytes;        /* buffers parked in the reuse freelist */
    uint64_t pending_bytes;     /* deferred frees awaiting batch completion */
    uint64_t staging_bytes;     /* reusable staging buffer allocation */
    uint64_t peak_bytes;        /* high-water mark of reserved_bytes */
    uint64_t total_bytes;       /* primary device-local memory heap size */
    uint64_t free_bytes;        /* budget - usage from VK_EXT_memory_budget (0 if unavailable) */
    uint64_t heap_budget_bytes;
    uint64_t heap_usage_bytes;
    uint64_t live_buffers;
    uint64_t total_allocs;
    uint64_t total_frees;
    int32_t has_memory_budget;
} PahoeMemoryInfo;

typedef struct PahoeDeviceInfo {
    uint32_t api_version;
    uint32_t subgroup_size;
    uint32_t max_workgroup_size[3];
    uint32_t max_push_constant_size;
    int32_t has_unified_memory;
    int32_t force_staging;
    int32_t validation_enabled;
    int32_t has_float64;
    int32_t has_int64;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    char driver_name[128];
    char driver_info[128];
} PahoeDeviceInfo;

/* Device enumeration & context lifecycle */
int32_t pahoe_device_count(void);
PahoeContext *pahoe_ctx_create(int32_t device_index);
void pahoe_ctx_destroy(PahoeContext *ctx);
const char *pahoe_device_name(const PahoeContext *ctx);
uint32_t pahoe_device_api_version(const PahoeContext *ctx);
int32_t pahoe_device_info(const PahoeContext *ctx, PahoeDeviceInfo *out);
int32_t pahoe_device_memory_info(const PahoeContext *ctx, PahoeMemoryInfo *out);
void pahoe_reset_peak_memory(PahoeContext *ctx);
void pahoe_trim_pool(PahoeContext *ctx);

/* Storage buffer lifecycle + host transfers */
PahoeBuffer *pahoe_buf_create(PahoeContext *ctx, uint64_t size_bytes);
void pahoe_buf_destroy(PahoeContext *ctx, PahoeBuffer *buf);
uint64_t pahoe_buf_size(const PahoeBuffer *buf);
int32_t pahoe_buf_is_device_local(const PahoeBuffer *buf);
int32_t pahoe_buf_upload(PahoeContext *ctx, PahoeBuffer *buf, const void *src, uint64_t size_bytes);
int32_t pahoe_buf_download(PahoeContext *ctx, const PahoeBuffer *buf, void *dst, uint64_t size_bytes);

/* Compute pipeline lifecycle + dispatch */
PahoeKernel *pahoe_kernel_create(
    PahoeContext *ctx,
    const uint32_t *spv_words,
    size_t spv_bytes,
    const char *entry_name,
    uint32_t num_buffers,
    uint32_t push_bytes
);
void pahoe_kernel_destroy(PahoeContext *ctx, PahoeKernel *kernel);

/* Flush any queued dispatches and wait for GPU completion. */
int32_t pahoe_flush(PahoeContext *ctx);

int32_t pahoe_dispatch(
    PahoeContext *ctx,
    PahoeKernel *kernel,
    PahoeBuffer *const *bufs,
    uint32_t num_bufs,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
);

#ifdef __cplusplus
}
#endif

#endif /* PAHOE_RUNTIME_H */
