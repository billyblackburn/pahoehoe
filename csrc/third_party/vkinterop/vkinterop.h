/*
 * vkinterop — standard Vulkan external memory + external semaphore interop.
 *
 * This library attaches to an app-owned Vulkan device and creates or imports
 * shareable 2D images, shareable buffers, and external semaphores using existing
 * Vulkan extensions:
 *   - VK_KHR_external_memory_fd
 *   - VK_EXT_external_memory_dma_buf
 *   - VK_EXT_image_drm_format_modifier (DRM format modifier tiling)
 *   - VK_KHR_external_semaphore_fd
 *
 * The app keeps ownership of its VkInstance, VkPhysicalDevice, VkDevice,
 * queues, command buffers, layout transitions, and synchronization protocol.
 * vkinterop never creates a Vulkan device or queue.
 */
#ifndef VKINTEROP_H
#define VKINTEROP_H

#include <vulkan/vulkan.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(VKINTEROP_BUILDING)
#    define VKINTEROP_API __declspec(dllexport)
#  else
#    define VKINTEROP_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define VKINTEROP_API __attribute__((visibility("default")))
#else
#  define VKINTEROP_API
#endif

#define VKINTEROP_DRM_MODIFIER_LINEAR 0ULL
#define VKINTEROP_DRM_MODIFIER_AUTO UINT64_MAX
#define VKINTEROP_INVALID_MEMORY_TYPE UINT32_MAX
#define VKINTEROP_MAX_IMAGE_PLANES 4u

/* Handle families supported by vkinterop. SYNC_FD is for binary semaphores only. */
typedef enum vkinterop_handle_type {
    VKINTEROP_HANDLE_DMA_BUF = 0,
    VKINTEROP_HANDLE_OPAQUE_FD = 1,
    VKINTEROP_HANDLE_SYNC_FD = 2
} vkinterop_handle_type_t;

/* Opaque context that wraps caller-owned Vulkan handles. */
typedef struct vkinterop_device vkinterop_device_t;

typedef struct vkinterop_caps {
    VkBool32 external_memory_fd;        /* VK_KHR_external_memory_fd enabled */
    VkBool32 external_semaphore_fd;     /* VK_KHR_external_semaphore_fd enabled */
    VkBool32 external_memory_dma_buf;   /* VK_EXT_external_memory_dma_buf advertised */
    VkBool32 image_drm_format_modifier; /* DRM modifier tiling available */
    VkBool32 dma_buf_buffer_export;
    VkBool32 dma_buf_buffer_import;
    VkBool32 opaque_fd_buffer_export;
    VkBool32 opaque_fd_buffer_import;
    VkBool32 semaphore_opaque_fd_export;
    VkBool32 semaphore_opaque_fd_import;
    VkBool32 timeline_semaphore;        /* Vulkan 1.2 timeline feature supported */
    VkBool32 semaphore_sync_fd_export;
    VkBool32 semaphore_sync_fd_import;
} vkinterop_caps_t;

/*
 * Per-plane layout for a linear or DRM format modifier image.
 * size is filled by export/import; offset and row_pitch describe the start and
 * stride of that plane within the image's memory allocation.
 */
typedef struct vkinterop_plane_layout {
    VkDeviceSize offset;
    VkDeviceSize size;
    VkDeviceSize row_pitch;
} vkinterop_plane_layout_t;

/*
 * Parameters for a 2D shareable image (mipLevels=1, arrayLayers=1, samples=1,
 * exclusive sharing, initialLayout=VK_IMAGE_LAYOUT_UNDEFINED). Multi-planar
 * formats such as NV12 (VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) are supported with
 * DRM format modifier tiling; all memory planes are bound to one VkDeviceMemory
 * allocation and exported as one DMA-BUF fd.
 *
 * tiling may be VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL, or
 * VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT (requires VK_EXT_image_drm_format_modifier).
 * VK_IMAGE_CREATE_DISJOINT_BIT is not supported: multi-plane images use one
 * memory allocation and one fd, with per-plane offsets/row pitches.
 *
 * drm_modifier is used only when tiling is DRM_FORMAT_MODIFIER_EXT:
 *   - export: set VKINTEROP_DRM_MODIFIER_AUTO to choose a supported modifier,
 *     or pass an explicit modifier
 *   - import/query: must be the explicit modifier exported by the producer
 *
 * plane_count and plane_layouts are import inputs for DRM format modifier
 * images. Export and query ignore them. When importing an image whose modifier
 * has multiple memory planes (e.g. NV12 or AMD DCC metadata planes), set
 * plane_count to the exported plane count and copy the producer's plane_layouts
 * (size is ignored; offsets and row_pitch are used). Single-plane imports may
 * leave plane_count == 0 to let the driver select the layout as before.
 *
 * memory_type_index may be VKINTEROP_INVALID_MEMORY_TYPE to auto-select a compatible
 * memory type (preferring VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).
 *
 * view_formats / view_format_count optionally populate VkImageFormatListCreateInfo
 * on query, export, and import. They are required when VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
 * is requested with DRM_FORMAT_MODIFIER_EXT tiling, and are what multi-planar plane
 * views (for example NV12 R8_UNORM + R8G8_UNORM views) need for VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT.
 */
#define VKINTEROP_MAX_IMAGE_VIEW_FORMATS 8u

typedef struct vkinterop_image_info {
    uint32_t width;
    uint32_t height;
    VkFormat format;
    VkImageUsageFlags usage;
    VkImageTiling tiling;
    uint64_t drm_modifier;
    vkinterop_handle_type_t handle_type;
    uint32_t memory_type_index;
    VkImageCreateFlags flags;
    uint32_t plane_count;
    vkinterop_plane_layout_t plane_layouts[VKINTEROP_MAX_IMAGE_PLANES];
    uint32_t view_format_count;
    VkFormat view_formats[VKINTEROP_MAX_IMAGE_VIEW_FORMATS];
} vkinterop_image_info_t;

/*
 * Resulting image. The VkImage and VkDeviceMemory are owned by this record and
 * released with vkinterop_image_destroy().
 *
 * For LINEAR and DRM_FORMAT_MODIFIER_EXT tiling, plane_count is the number of
 * memory planes (1 for single-plane formats, 2 for NV12, up to
 * VKINTEROP_MAX_IMAGE_PLANES) and plane_layouts describes each plane. offset,
 * size, and row_pitch mirror plane 0 for backward compatibility. For OPTIMAL
 * tiling plane_count is 0 and offset=0, row_pitch=0, size=allocation_size.
 */
typedef struct vkinterop_image {
    VkImage image;
    VkDeviceMemory memory;
    VkDeviceSize allocation_size;
    VkDeviceSize offset;
    VkDeviceSize size;
    VkDeviceSize row_pitch;
    VkFormat format;
    VkImageTiling tiling;
    uint64_t drm_modifier; /* modifier for DRM_FORMAT_MODIFIER_EXT tiling, else 0 */
    uint32_t width;
    uint32_t height;
    uint32_t memory_type_index;
    uint32_t plane_count;
    vkinterop_plane_layout_t plane_layouts[VKINTEROP_MAX_IMAGE_PLANES];
} vkinterop_image_t;

/*
 * Parameters for a shareable buffer (exclusive sharing).
 *
 * memory_type_index may be VKINTEROP_INVALID_MEMORY_TYPE to auto-select a compatible
 * memory type (preferring VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).
 */
typedef struct vkinterop_buffer_info {
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    vkinterop_handle_type_t handle_type;
    uint32_t memory_type_index;
    VkBufferCreateFlags flags;
} vkinterop_buffer_info_t;

/*
 * Resulting buffer. The VkBuffer and VkDeviceMemory are owned by this record and
 * released with vkinterop_buffer_destroy().
 *
 * size is the requested logical buffer size; allocation_size is the backing
 * VkDeviceMemory allocation size reported by Vulkan memory requirements.
 * dedicated_allocation indicates whether VkMemoryDedicatedAllocateInfo was used
 * (useful for external consumers such as CUDA/ROCm).
 */
typedef struct vkinterop_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
    VkDeviceSize allocation_size;
    VkBufferUsageFlags usage;
    uint32_t memory_type_index;
    VkBool32 dedicated_allocation;
} vkinterop_buffer_t;

typedef struct vkinterop_semaphore_info {
    vkinterop_handle_type_t handle_type; /* OPAQUE_FD (binary/timeline) or SYNC_FD (binary only) */
    VkBool32 timeline;                 /* VK_FALSE = binary semaphore; must be VK_FALSE for SYNC_FD */
    uint64_t initial_value;            /* timeline only; import requires 0 */
} vkinterop_semaphore_info_t;

typedef struct vkinterop_semaphore {
    VkSemaphore semaphore;
    VkBool32 timeline;
    vkinterop_handle_type_t handle_type;
} vkinterop_semaphore_t;

/* Human-readable detail for the most recent failure on the calling thread. */
VKINTEROP_API const char *vkinterop_last_error(void);

/*
 * Attach to caller-owned Vulkan handles. Does not create/destroy instance,
 * physical device, or device; the caller must enable the relevant device
 * extensions before creating VkDevice.
 */
VKINTEROP_API VkResult vkinterop_device_create(VkInstance instance,
                                           VkPhysicalDevice physical_device,
                                           VkDevice device,
                                           vkinterop_device_t **out_device);
VKINTEROP_API void vkinterop_device_destroy(vkinterop_device_t *device);

/* Query advertised/usable interop capabilities for this device. */
VKINTEROP_API VkResult vkinterop_device_caps(const vkinterop_device_t *device, vkinterop_caps_t *out_caps);

/*
 * Query external memory feature bits for an image configuration.
 * Returns VK_SUCCESS with *out_features == 0 if Vulkan reports the combination
 * as unsupported; returns an error for invalid arguments, unsupported
 * multi-plane layouts, unresolved VKINTEROP_DRM_MODIFIER_AUTO, or query failure.
 */
VKINTEROP_API VkResult vkinterop_query_image_support(const vkinterop_device_t *device,
                                                 const vkinterop_image_info_t *info,
                                                 VkExternalMemoryFeatureFlags *out_features);

/*
 * Find a DRM format modifier supported for format/usage/handle_type.
 * required_features defaults to EXPORTABLE|IMPORTABLE when 0. prefer_linear
 * tries modifier 0 first, then the driver-advertised list. Single-plane
 * modifiers are preferred when available; formats such as NV12 fall back to
 * multi-plane modifiers (up to VKINTEROP_MAX_IMAGE_PLANES memory planes).
 */
VKINTEROP_API VkResult vkinterop_find_drm_modifier(const vkinterop_device_t *device,
                                               VkFormat format,
                                               VkImageUsageFlags usage,
                                               vkinterop_handle_type_t handle_type,
                                               VkExternalMemoryFeatureFlags required_features,
                                               VkBool32 prefer_linear,
                                               uint64_t *out_modifier);

/*
 * Query the number of memory planes for an explicit DRM format modifier and
 * format (1..VKINTEROP_MAX_IMAGE_PLANES). For example NV12 returns 2, while AMD
 * DCC modifiers may return 2 or 3.
 */
VKINTEROP_API VkResult vkinterop_query_drm_modifier_planes(const vkinterop_device_t *device,
                                                       VkFormat format,
                                                       uint64_t modifier,
                                                       uint32_t *out_plane_count);

/*
 * Create an exportable shareable image and export a Linux file descriptor.
 * On success the caller owns *out_fd (with FD_CLOEXEC set) and must close() it
 * when no longer needed.
 * VKINTEROP_DRM_MODIFIER_AUTO is resolved before creation when DRM modifier tiling
 * is requested.
 */
VKINTEROP_API VkResult vkinterop_export_image(const vkinterop_device_t *device,
                                          const vkinterop_image_info_t *info,
                                          vkinterop_image_t *out_image,
                                          int *out_fd);

/*
 * Import a Linux file descriptor into a shareable image on this device.
 * The fd is duplicated internally with FD_CLOEXEC; the caller retains ownership
 * of fd and may close it after this call returns. When fstat reports a positive
 * fd size smaller than the imported image's memory requirements, the import is
 * rejected with VK_ERROR_INVALID_EXTERNAL_HANDLE and a descriptive error.
 * Multi-plane DRM format modifier images require the producer's plane_count and
 * plane_layouts in info; missing or mismatched layouts are rejected with
 * VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT and a descriptive error.
 * out_image must be released with vkinterop_image_destroy().
 */
VKINTEROP_API VkResult vkinterop_import_image(const vkinterop_device_t *device,
                                          const vkinterop_image_info_t *info,
                                          int fd,
                                          vkinterop_image_t *out_image);

VKINTEROP_API void vkinterop_image_destroy(const vkinterop_device_t *device, vkinterop_image_t *image);

/*
 * Query external memory feature bits for a buffer configuration.
 * Returns VK_SUCCESS with *out_features == 0 if Vulkan reports the combination
 * as unsupported; returns an error for invalid arguments or unsupported flags.
 */
VKINTEROP_API VkResult vkinterop_query_buffer_support(const vkinterop_device_t *device,
                                                  const vkinterop_buffer_info_t *info,
                                                  VkExternalMemoryFeatureFlags *out_features);

/*
 * Create an exportable shareable buffer and export a Linux file descriptor.
 * On success the caller owns *out_fd (with FD_CLOEXEC set) and must close() it
 * when no longer needed.
 * out_buffer must be released with vkinterop_buffer_destroy().
 */
VKINTEROP_API VkResult vkinterop_export_buffer(const vkinterop_device_t *device,
                                           const vkinterop_buffer_info_t *info,
                                           vkinterop_buffer_t *out_buffer,
                                           int *out_fd);

/*
 * Import a Linux file descriptor into a shareable buffer on this device.
 * The fd is duplicated internally with FD_CLOEXEC; the caller retains ownership
 * of fd and may close it after this call returns. When fstat reports a positive
 * fd size smaller than the imported buffer's memory requirements, the import is
 * rejected with VK_ERROR_INVALID_EXTERNAL_HANDLE and a descriptive error.
 * out_buffer must be released with vkinterop_buffer_destroy().
 */
VKINTEROP_API VkResult vkinterop_import_buffer(const vkinterop_device_t *device,
                                           const vkinterop_buffer_info_t *info,
                                           int fd,
                                           vkinterop_buffer_t *out_buffer);

VKINTEROP_API void vkinterop_buffer_destroy(const vkinterop_device_t *device, vkinterop_buffer_t *buffer);

/*
 * Create an exportable external semaphore (OPAQUE_FD binary/timeline or SYNC_FD
 * binary) without exporting an fd yet. Required for SYNC_FD because Vulkan
 * requires a pending or completed queue signal before calling
 * vkinterop_export_sync_fd(). Also valid for OPAQUE_FD.
 */
VKINTEROP_API VkResult vkinterop_create_semaphore(const vkinterop_device_t *device,
                                              const vkinterop_semaphore_info_t *info,
                                              vkinterop_semaphore_t *out_semaphore);

/*
 * Create an exportable external semaphore (binary or timeline) and export an
 * OPAQUE_FD handle. On success the caller owns *out_fd (with FD_CLOEXEC set)
 * and must close() it or import it into another device.
 *
 * For SYNC_FD semaphores, use vkinterop_create_semaphore() followed by
 * vkinterop_export_sync_fd() after vkQueueSubmit(); passing VKINTEROP_HANDLE_SYNC_FD
 * here fails loudly with VK_ERROR_FEATURE_NOT_PRESENT.
 */
VKINTEROP_API VkResult vkinterop_export_semaphore(const vkinterop_device_t *device,
                                              const vkinterop_semaphore_info_t *info,
                                              vkinterop_semaphore_t *out_semaphore,
                                              int *out_fd);

/*
 * Export a one-shot Linux sync_file fd from a VKINTEROP_HANDLE_SYNC_FD binary
 * semaphore after vkQueueSubmit(). Per Vulkan spec, *out_fd == -1 is valid
 * when the semaphore is already signaled; when *out_fd >= 0, FD_CLOEXEC is set
 * and the caller owns the fd. Exporting resets the semaphore to unsignaled.
 */
VKINTEROP_API VkResult vkinterop_export_sync_fd(const vkinterop_device_t *device,
                                            const vkinterop_semaphore_t *semaphore,
                                            int *out_fd);

/*
 * Temporarily import a SYNC_FD (VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) into an
 * existing binary vkinterop_semaphore_t. When fd >= 0, the fd is duplicated
 * internally with FD_CLOEXEC and the caller retains ownership of fd. Passing
 * fd == -1 is valid per Vulkan spec and represents an already-signaled fence.
 */
VKINTEROP_API VkResult vkinterop_import_sync_fd(const vkinterop_device_t *device,
                                            vkinterop_semaphore_t *semaphore,
                                            int fd);

/*
 * Import an external semaphore payload into this device:
 *   - OPAQUE_FD: requires fd >= 0; permanent import (flags = 0).
 *   - SYNC_FD: binary only; accepts fd >= 0 or fd == -1 (already signaled);
 *     temporary import (VK_SEMAPHORE_IMPORT_TEMPORARY_BIT).
 *
 * When fd >= 0, the fd is duplicated internally with FD_CLOEXEC; the caller
 * retains ownership of fd. Imported semaphores are not exportable; destroy with
 * vkinterop_semaphore_destroy().
 */
VKINTEROP_API VkResult vkinterop_import_semaphore(const vkinterop_device_t *device,
                                              const vkinterop_semaphore_info_t *info,
                                              int fd,
                                              vkinterop_semaphore_t *out_semaphore);

VKINTEROP_API void vkinterop_semaphore_destroy(const vkinterop_device_t *device,
                                           vkinterop_semaphore_t *semaphore);

#ifdef __cplusplus
}
#endif

#endif /* VKINTEROP_H */
