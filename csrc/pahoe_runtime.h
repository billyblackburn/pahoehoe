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
typedef struct PahoeSemaphore PahoeSemaphore;
typedef struct PahoeImage PahoeImage;
typedef struct PahoeSampler PahoeSampler;

/* External memory / semaphore handle types (aligned with vkinterop_handle_type_t). */
#define PAHOE_EXT_HANDLE_DMA_BUF 0
#define PAHOE_EXT_HANDLE_OPAQUE_FD 1
#define PAHOE_EXT_HANDLE_SYNC_FD 2

/* DLPack protocol constants (aligned with dlpack.h v1.0). */
#define PAHOE_DLPACK_MAJOR_VERSION 1u
#define PAHOE_DLPACK_MINOR_VERSION 0u
#define PAHOE_DLPACK_DEVICE_CPU 1
#define PAHOE_DLPACK_DEVICE_VULKAN 7
#define PAHOE_DLPACK_FLAG_READ_ONLY (1ULL << 0)
#define PAHOE_DLPACK_FLAG_IS_COPIED (1ULL << 1)
#define PAHOE_VULKAN_DLPACK_MAGIC 0x31304C444B564850ULL /* "PHVKDL01" */
#define PAHOE_VULKAN_DLPACK_HANDLE_VERSION 1u
#define PAHOE_DLPACK_MAX_NDIM 16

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

typedef struct PahoeExternalMemoryCaps {
    int32_t has_vkinterop;
    int32_t external_memory_fd;
    int32_t external_memory_dma_buf;
    int32_t external_semaphore_fd;
    int32_t opaque_fd_buffer_export;
    int32_t opaque_fd_buffer_import;
    int32_t dma_buf_buffer_export;
    int32_t dma_buf_buffer_import;
    int32_t semaphore_opaque_fd_export;
    int32_t semaphore_opaque_fd_import;
    int32_t timeline_semaphore;
    int32_t semaphore_sync_fd_export;
    int32_t semaphore_sync_fd_import;
    int32_t image_drm_format_modifier;
    int32_t default_handle_type; /* PAHOE_EXT_HANDLE_* or -1 if unsupported */
    uint8_t device_uuid[16];
} PahoeExternalMemoryCaps;

typedef struct PahoeExternalBufferDesc {
    int32_t fd;
    int32_t handle_type;
    int32_t dedicated_allocation;
    int32_t is_copied;
    uint64_t size;
    uint64_t allocation_size;
    uint8_t device_uuid[16];
} PahoeExternalBufferDesc;

/* 2D image formats (v0 M0 surface; mapped to VkFormat in the runtime). */
typedef enum PahoeImageFormat {
    PAHOE_IMAGE_FORMAT_RGBA8_UNORM = 0,
    PAHOE_IMAGE_FORMAT_RGBA8_SRGB = 1,
    PAHOE_IMAGE_FORMAT_BGRA8_UNORM = 2,
    PAHOE_IMAGE_FORMAT_R8_UNORM = 3,
    PAHOE_IMAGE_FORMAT_RG8_UNORM = 4,
    PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT = 5,
    PAHOE_IMAGE_FORMAT_R32_SFLOAT = 6,
    PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT = 7,
    PAHOE_IMAGE_FORMAT_NV12 = 8
} PahoeImageFormat;

typedef enum PahoeImageTiling {
    PAHOE_IMAGE_TILING_AUTO = -1,
    PAHOE_IMAGE_TILING_LINEAR = 0,
    PAHOE_IMAGE_TILING_OPTIMAL = 1,
    PAHOE_IMAGE_TILING_DRM_MODIFIER = 2
} PahoeImageTiling;

#define PAHOE_IMAGE_USAGE_TRANSFER_SRC (1u << 0)
#define PAHOE_IMAGE_USAGE_TRANSFER_DST (1u << 1)
#define PAHOE_IMAGE_USAGE_SAMPLED (1u << 2)
#define PAHOE_IMAGE_USAGE_STORAGE (1u << 3)
#define PAHOE_IMAGE_USAGE_DEFAULT (PAHOE_IMAGE_USAGE_TRANSFER_SRC | PAHOE_IMAGE_USAGE_TRANSFER_DST)

#define PAHOE_IMAGE_MAX_PLANES 4u
#define PAHOE_IMAGE_DRM_MODIFIER_AUTO UINT64_MAX

typedef struct PahoeImagePlaneLayout {
    uint64_t offset;
    uint64_t size;
    uint64_t row_pitch;
} PahoeImagePlaneLayout;

typedef struct PahoeImageDesc {
    uint32_t width;
    uint32_t height;
    int32_t format;      /* PahoeImageFormat */
    uint32_t usage;      /* PAHOE_IMAGE_USAGE_* bits; 0 -> PAHOE_IMAGE_USAGE_DEFAULT */
    int32_t tiling;      /* PahoeImageTiling */
    uint64_t drm_modifier; /* 0 unless DRM_MODIFIER tiling; AUTO resolves */
    int32_t handle_type; /* PAHOE_EXT_HANDLE_* or -1 for auto */
    uint32_t plane_count;
    PahoeImagePlaneLayout plane_layouts[PAHOE_IMAGE_MAX_PLANES];
} PahoeImageDesc;

typedef struct PahoeExternalImageDesc {
    int32_t fd;
    int32_t handle_type;
    int32_t format;      /* PahoeImageFormat */
    int32_t tiling;      /* PahoeImageTiling (explicit for import) */
    uint32_t width;
    uint32_t height;
    uint32_t usage;
    uint32_t plane_count; /* producer memory-plane count forwarded for DRM_MODIFIER; ignored for linear/optimal */
    uint64_t drm_modifier;
    uint64_t allocation_size;
    PahoeImagePlaneLayout plane_layouts[PAHOE_IMAGE_MAX_PLANES];
    uint8_t device_uuid[16];
} PahoeExternalImageDesc;

typedef struct PahoeImageCaps {
    int32_t supported;
    int32_t exportable;
    int32_t importable;
    int32_t handle_type; /* resolved PAHOE_EXT_HANDLE_* */
    int32_t tiling;      /* resolved PahoeImageTiling */
    uint64_t drm_modifier;
    uint32_t plane_count;
} PahoeImageCaps;

/* Versioned M1 kernel resource manifest (images + samplers on set 0). */
typedef enum PahoeKernelResourceKind {
    PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER = 0,
    PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE = 1,
    PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE = 2,
    PAHOE_KERNEL_RESOURCE_SAMPLER = 3,
    PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER = 4
} PahoeKernelResourceKind;

#define PAHOE_KERNEL_RESOURCE_FLAG_UNUSED (1u << 0)

typedef struct PahoeKernelResourceDesc {
    uint32_t binding;
    uint32_t set;
    int32_t kind;   /* PahoeKernelResourceKind */
    uint32_t flags; /* PAHOE_KERNEL_RESOURCE_FLAG_UNUSED */
} PahoeKernelResourceDesc;

typedef struct PahoeKernelArg {
    const void *resource; /* PahoeBuffer*, PahoeImage*, or PahoeSampler* */
    uint32_t image_plane; /* logical image plane: 0, or 1 for NV12 UV */
    uint32_t reserved;
    const void *sampler;  /* PahoeSampler* for COMBINED_IMAGE_SAMPLER, else NULL */
} PahoeKernelArg;

/* Vulkan sampler descriptor (M1 image/sampler ABI). */
typedef enum PahoeFilter {
    PAHOE_FILTER_NEAREST = 0,
    PAHOE_FILTER_LINEAR = 1
} PahoeFilter;

typedef enum PahoeAddressMode {
    PAHOE_ADDRESS_REPEAT = 0,
    PAHOE_ADDRESS_MIRRORED_REPEAT = 1,
    PAHOE_ADDRESS_CLAMP_TO_EDGE = 2,
    PAHOE_ADDRESS_CLAMP_TO_BORDER = 3
} PahoeAddressMode;

typedef struct PahoeSamplerDesc {
    int32_t mag_filter;      /* PahoeFilter */
    int32_t min_filter;      /* PahoeFilter */
    int32_t mipmap_mode;     /* PahoeFilter */
    int32_t address_u;       /* PahoeAddressMode */
    int32_t address_v;       /* PahoeAddressMode */
    int32_t address_w;       /* PahoeAddressMode */
    int32_t reserved;
    float min_lod;
    float max_lod;
    int32_t anisotropy_enable;
    float max_anisotropy;
} PahoeSamplerDesc;

PahoeSampler *pahoe_sampler_create(PahoeContext *ctx, const PahoeSamplerDesc *desc);
void pahoe_sampler_destroy(PahoeContext *ctx, PahoeSampler *sampler);
PahoeKernel *pahoe_kernel_create_ex(
    PahoeContext *ctx,
    const uint32_t *spv_words,
    size_t spv_bytes,
    const char *entry_name,
    const PahoeKernelResourceDesc *resources,
    uint32_t num_resources,
    uint32_t push_bytes
);
int32_t pahoe_dispatch_resources(
    PahoeContext *ctx,
    PahoeKernel *kernel,
    const PahoeKernelArg *args,
    uint32_t num_args,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
);

typedef struct PahoeVulkanDLPackHandle {
    uint64_t magic;
    uint32_t version;
    uint32_t struct_size;
    int32_t fd;
    int32_t handle_type;
    int32_t dedicated_allocation;
    int32_t semaphore_fd;
    uint64_t size;
    uint64_t allocation_size;
    uint64_t semaphore_value;
    int32_t semaphore_timeline;
    int32_t reserved;
    uint8_t device_uuid[16];
} PahoeVulkanDLPackHandle;

typedef struct PahoeDLPackImportMeta {
    int32_t ndim;
    int32_t device_id;
    uint8_t dtype_code;
    uint8_t dtype_bits;
    uint16_t dtype_lanes;
    int32_t handle_type;
    int32_t dedicated_allocation;
    uint64_t flags;
    uint64_t size;
    uint64_t allocation_size;
    int64_t shape[PAHOE_DLPACK_MAX_NDIM];
    int64_t strides[PAHOE_DLPACK_MAX_NDIM];
    uint8_t device_uuid[16];
} PahoeDLPackImportMeta;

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

/* External memory (vkinterop) & semaphore interop */
int32_t pahoe_device_external_memory_caps(const PahoeContext *ctx, PahoeExternalMemoryCaps *out);
PahoeBuffer *pahoe_buf_create_external(PahoeContext *ctx, uint64_t size_bytes, int32_t handle_type);
int32_t pahoe_buf_is_external(const PahoeBuffer *buf);
int32_t pahoe_buf_export_external(
    PahoeContext *ctx,
    PahoeBuffer *buf,
    int32_t handle_type,
    int32_t force_copy,
    PahoeExternalBufferDesc *out_desc
);
PahoeBuffer *pahoe_buf_import_external(
    PahoeContext *ctx,
    int32_t fd,
    uint64_t size_bytes,
    int32_t handle_type
);
/* 2D external-memory images (vkinterop-backed M0 surface) */
int32_t pahoe_image_query_support(const PahoeContext *ctx, const PahoeImageDesc *desc, PahoeImageCaps *out_caps);
PahoeImage *pahoe_image_create(PahoeContext *ctx, const PahoeImageDesc *desc);
void pahoe_image_destroy(PahoeContext *ctx, PahoeImage *image);
int32_t pahoe_image_export(
    PahoeContext *ctx,
    PahoeImage *image,
    int32_t handle_type,
    PahoeExternalImageDesc *out_desc
);
PahoeImage *pahoe_image_import(PahoeContext *ctx, const PahoeExternalImageDesc *desc);
int32_t pahoe_image_copy_to_buffer(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    PahoeBuffer *buffer,
    uint64_t buffer_offset
);
int32_t pahoe_image_copy_from_buffer(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    const PahoeBuffer *buffer,
    uint64_t buffer_offset
);
int32_t pahoe_image_plane_count(const PahoeImage *image);
uint64_t pahoe_image_plane_nbytes(const PahoeImage *image, uint32_t plane);
int32_t pahoe_image_plane_layout(const PahoeImage *image, uint32_t plane, PahoeImagePlaneLayout *out_layout);
uint64_t pahoe_image_allocation_size(const PahoeImage *image);
int32_t pahoe_image_width(const PahoeImage *image);
int32_t pahoe_image_height(const PahoeImage *image);
int32_t pahoe_image_format(const PahoeImage *image);
int32_t pahoe_image_tiling(const PahoeImage *image);
int32_t pahoe_image_handle_type(const PahoeImage *image);
uint32_t pahoe_image_usage(const PahoeImage *image);
uint64_t pahoe_image_drm_modifier(const PahoeImage *image);

PahoeSemaphore *pahoe_sem_create_external(
    PahoeContext *ctx,
    int32_t timeline,
    uint64_t initial_value,
    int32_t handle_type,
    int32_t *out_fd
);
PahoeSemaphore *pahoe_sem_import_external(
    PahoeContext *ctx,
    int32_t timeline,
    int32_t handle_type,
    int32_t fd
);
int32_t pahoe_sem_export_sync_fd(PahoeContext *ctx, PahoeSemaphore *sem, int32_t *out_fd);
int32_t pahoe_sem_import_sync_fd(PahoeContext *ctx, PahoeSemaphore *sem, int32_t fd);
void pahoe_sem_destroy(PahoeContext *ctx, PahoeSemaphore *sem);
int32_t pahoe_flush_sync(
    PahoeContext *ctx,
    PahoeSemaphore *wait_sem,
    uint64_t wait_value,
    PahoeSemaphore *signal_sem,
    uint64_t signal_value,
    int32_t wait
);

/* Zero-copy Vulkan DLPack capsule hooks */
void pahoe_dlpack_set_capsule_api(void *pycapsule_get_name, void *pycapsule_get_pointer);
void *pahoe_dlpack_capsule_destructor_ptr(void);
void pahoe_dlpack_release(void *dl_managed_ptr, int32_t versioned);
void *pahoe_buf_export_vulkan_dlpack(
    PahoeContext *ctx,
    PahoeBuffer *buf,
    int32_t ndim,
    const int64_t *shape,
    const int64_t *strides,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    uint16_t dtype_lanes,
    int32_t versioned,
    int32_t handle_type,
    int32_t force_copy
);
PahoeBuffer *pahoe_buf_import_vulkan_dlpack(
    PahoeContext *ctx,
    void *dl_managed_ptr,
    int32_t versioned,
    PahoeDLPackImportMeta *out_meta
);

#ifdef __cplusplus
}
#endif

#endif /* PAHOE_RUNTIME_H */
