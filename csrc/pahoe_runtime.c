/*
 * pahoe_runtime.c — Slim C11 Vulkan 1.2+ compute runtime for Slang SPIR-V.
 *
 * Features:
 *   - Deferred command-buffer batching (auto-flushes on download/upload/sync or
 *     after PAHOE_MAX_BATCH_DISPATCHES, inserting compute-to-compute barriers).
 *   - Size-bucketed HOST_VISIBLE|HOST_COHERENT storage buffer pool so temporary
 *     pahoe.Array allocations reuse pre-mapped VkBuffers in O(1).
 */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "pahoe_runtime.h"
#include "pahoe_bindings.h"
#include "vkinterop.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define PAHOE_EXT_BUF_USAGE \
    (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)

#define PAHOE_MAX_BATCH_DISPATCHES 256u
#define PAHOE_POOL_BUCKETS 32u
#define PAHOE_POOL_MAX_PER_BUCKET 64u
#define PAHOE_POOL_MAX_TOTAL_BYTES (256ULL * 1024ULL * 1024ULL)
#define PAHOE_WC_READBACK_THRESHOLD 16384u

static _Thread_local char g_last_error[512] = "";

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

const char *pahoe_last_error(void) {
    return g_last_error;
}

struct PahoeBuffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint64_t size;            /* logical requested size */
    uint64_t capacity;        /* power-of-two backing allocation size (or allocation_size for external) */
    uint64_t allocation_size; /* Vulkan memory allocation size (external buffers) */
    uint32_t bucket;
    int32_t is_device_local;  /* 1 = discrete VRAM (uses staging copy), 0 = host-mapped */
    int32_t is_host_cached;   /* 1 = memory type has VK_MEMORY_PROPERTY_HOST_CACHED_BIT */
    int32_t is_external;      /* 1 = vkinterop-backed external memory (never pooled) */
    int32_t export_fd;        /* owned CLOEXEC export fd for shareable created buffers, or -1 */
    int32_t ext_handle_type;  /* PAHOE_EXT_HANDLE_* */
    int32_t dedicated_allocation;
    void *mapped;
    struct PahoeBuffer *next;
};

struct PahoeSemaphore {
    vkinterop_semaphore_t handle;
    int32_t timeline;
    int32_t handle_type;
};

struct PahoeSampler {
    VkSampler sampler;
};

struct PahoeImage {
    vkinterop_image_t handle;
    uint32_t width;
    uint32_t height;
    int32_t format;      /* PahoeImageFormat */
    uint32_t usage;      /* PAHOE_IMAGE_USAGE_* bits */
    int32_t tiling;      /* PahoeImageTiling */
    int32_t handle_type; /* PAHOE_EXT_HANDLE_* */
    int32_t export_fd;   /* owned CLOEXEC fd, or -1 */
    uint32_t plane_count;        /* logical planes for copy geometry (1 or 2) */
    uint32_t memory_plane_count; /* vkinterop memory planes (0 for optimal tiling) */
    PahoeImagePlaneLayout plane_layouts[PAHOE_IMAGE_MAX_PLANES];
    VkImageLayout plane_layout_state[PAHOE_IMAGE_MAX_PLANES];
    uint8_t plane_touched[PAHOE_IMAGE_MAX_PLANES];
    VkImageView plane_views[PAHOE_IMAGE_MAX_PLANES];
};

#define PAHOE_MAX_INFLIGHT 4u

typedef struct PahoeSubmitSlot {
    VkCommandBuffer cmd_buf;
    VkFence fence;
    VkDescriptorPool dpool;
    PahoeBuffer *pending_free;
    uint64_t pending_free_bytes;
    int32_t in_flight;
} PahoeSubmitSlot;

struct PahoeContext {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    int32_t device_index;
    uint8_t device_uuid[16];
    VkCommandPool cmd_pool;
    PahoeSubmitSlot slots[PAHOE_MAX_INFLIGHT];
    uint32_t cur_slot;
    uint32_t inflight_count;
    uint32_t batch_count;
    int32_t force_staging;
    int32_t has_host_cached_staging;
    int32_t validation_enabled;
    int32_t has_float64;
    int32_t has_int64;
    int32_t has_memory_budget;
    int32_t has_timeline_semaphore;
    int32_t primary_heap;
    uint64_t heap_total_bytes;
    uint32_t subgroup_size;
    char driver_name[128];
    char driver_info[128];
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    vkinterop_device_t *vkinterop;
    PahoeExternalMemoryCaps ext_caps;

    /* Reusable host-visible staging buffer for discrete DEVICE_LOCAL transfers */
    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    uint64_t staging_cap;
    void *staging_mapped;

    /* Power-of-two buffer freelist + deferred-free list during active batches */
    PahoeBuffer *pool_heads[PAHOE_POOL_BUCKETS];
    uint32_t pool_counts[PAHOE_POOL_BUCKETS];
    uint64_t pool_total_bytes;
    uint64_t pending_free_bytes;

    /* Buffers destroyed during an open batch (no older in-flight submits). They are
     * reusable by a subsequent dispatch in the same batch once the compute-to-compute
     * barrier is recorded; on flush they move to the submit slot and wait for its fence. */
    PahoeBuffer *intra_free;
    uint64_t intra_free_bytes;

    /* Memory accounting (capacity-based, in bytes) for Device.memory_info(). */
    uint64_t live_alloc_bytes;
    uint64_t live_buffers;
    uint64_t reserved_bytes;
    uint64_t reserved_peak_bytes;
    uint64_t staging_alloc_bytes;
    uint64_t total_allocs;
    uint64_t total_frees;
};

struct PahoeKernel {
    VkShaderModule shader;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    uint32_t num_buffers;
    uint32_t push_bytes;
    uint8_t versioned;
    uint32_t num_resources;
    PahoeKernelResourceDesc resources[PAHOE_MAX_KERNEL_RESOURCES];
};

static int32_t image_acquire_view(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    int32_t for_storage,
    VkImageView *out_view
);
static VkImageAspectFlags image_aspect_for_plane(const PahoeImage *image, uint32_t plane);

static uint32_t size_to_bucket(uint64_t size, uint64_t *out_cap) {
    uint64_t cap = 256u;
    uint32_t b = 0u;
    while (cap < size && b + 1u < PAHOE_POOL_BUCKETS) {
        cap <<= 1;
        ++b;
    }
    if (cap < size) {
        /* Oversized allocation: exact capacity, bypass freelist pool */
        *out_cap = size;
        return PAHOE_POOL_BUCKETS;
    }
    *out_cap = cap;
    return b;
}

static void buf_free_now(PahoeContext *ctx, PahoeBuffer *buf) {
    if (!buf) return;
    if (buf->mapped) vkUnmapMemory(ctx->device, buf->memory);
    if (buf->buffer) vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(ctx->device, buf->memory, NULL);
    if (buf->export_fd >= 0) close(buf->export_fd);
    free(buf);
}

static void reserved_add(PahoeContext *ctx, uint64_t nbytes) {
    ctx->reserved_bytes += nbytes;
    if (ctx->reserved_bytes > ctx->reserved_peak_bytes) {
        ctx->reserved_peak_bytes = ctx->reserved_bytes;
    }
}

static void reserved_sub(PahoeContext *ctx, uint64_t nbytes) {
    ctx->reserved_bytes = (ctx->reserved_bytes >= nbytes) ? (ctx->reserved_bytes - nbytes) : 0u;
}

static void buf_free_accounted(PahoeContext *ctx, PahoeBuffer *buf) {
    if (!buf) return;
    uint64_t cap = buf->capacity;
    buf_free_now(ctx, buf);
    reserved_sub(ctx, cap);
    ctx->total_frees += 1u;
}

static void buf_recycle(PahoeContext *ctx, PahoeBuffer *buf) {
    if (buf->is_external) {
        buf_free_accounted(ctx, buf);
        return;
    }
    uint32_t b = buf->bucket;
    if (b < PAHOE_POOL_BUCKETS &&
        ctx->pool_counts[b] < PAHOE_POOL_MAX_PER_BUCKET &&
        ctx->pool_total_bytes + buf->capacity <= PAHOE_POOL_MAX_TOTAL_BYTES) {
        buf->next = ctx->pool_heads[b];
        ctx->pool_heads[b] = buf;
        ctx->pool_counts[b] += 1u;
        ctx->pool_total_bytes += buf->capacity;
    } else {
        buf_free_accounted(ctx, buf);
    }
}

static void drain_slot_pending_free(PahoeContext *ctx, PahoeSubmitSlot *slot) {
    PahoeBuffer *cur = slot->pending_free;
    slot->pending_free = NULL;
    while (cur) {
        PahoeBuffer *next = cur->next;
        cur->next = NULL;
        uint64_t cap = cur->capacity;
        slot->pending_free_bytes = (slot->pending_free_bytes >= cap) ? (slot->pending_free_bytes - cap) : 0u;
        ctx->pending_free_bytes = (ctx->pending_free_bytes >= cap) ? (ctx->pending_free_bytes - cap) : 0u;
        buf_recycle(ctx, cur);
        cur = next;
    }
    if (slot->pending_free_bytes != 0u) {
        ctx->pending_free_bytes =
            (ctx->pending_free_bytes >= slot->pending_free_bytes)
                ? (ctx->pending_free_bytes - slot->pending_free_bytes)
                : 0u;
        slot->pending_free_bytes = 0u;
    }
}

static void move_intra_free_to_slot(PahoeContext *ctx, PahoeSubmitSlot *slot) {
    PahoeBuffer *cur = ctx->intra_free;
    ctx->intra_free = NULL;
    ctx->intra_free_bytes = 0u;
    while (cur) {
        PahoeBuffer *next = cur->next;
        cur->next = slot->pending_free;
        slot->pending_free = cur;
        slot->pending_free_bytes += cur->capacity;
        cur = next;
    }
}

static void drain_intra_free_to_pool(PahoeContext *ctx) {
    PahoeBuffer *cur = ctx->intra_free;
    ctx->intra_free = NULL;
    ctx->intra_free_bytes = 0u;
    while (cur) {
        PahoeBuffer *next = cur->next;
        cur->next = NULL;
        uint64_t cap = cur->capacity;
        ctx->pending_free_bytes = (ctx->pending_free_bytes >= cap) ? (ctx->pending_free_bytes - cap) : 0u;
        buf_recycle(ctx, cur);
        cur = next;
    }
}

static void drain_all_pending_free(PahoeContext *ctx) {
    drain_intra_free_to_pool(ctx);
    for (uint32_t i = 0; i < PAHOE_MAX_INFLIGHT; ++i) {
        drain_slot_pending_free(ctx, &ctx->slots[i]);
    }
}

static int32_t wait_slot(PahoeContext *ctx, uint32_t idx) {
    PahoeSubmitSlot *slot = &ctx->slots[idx];
    if (!slot->in_flight) return 0;
    VkResult rc = vkWaitForFences(ctx->device, 1, &slot->fence, VK_TRUE, UINT64_MAX);
    slot->in_flight = 0;
    if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;
    if (slot->dpool) {
        vkResetDescriptorPool(ctx->device, slot->dpool, 0);
    }
    drain_slot_pending_free(ctx, slot);
    if (rc != VK_SUCCESS) {
        set_error("vkWaitForFences failed (VkResult=%d)", (int)rc);
        return -6;
    }
    return 0;
}

static int32_t wait_all_inflight(PahoeContext *ctx) {
    int32_t first_err = 0;
    for (uint32_t i = 0; i < PAHOE_MAX_INFLIGHT; ++i) {
        if (ctx->slots[i].in_flight) {
            int32_t rc = wait_slot(ctx, i);
            if (rc != 0 && first_err == 0) {
                first_err = rc;
            }
        }
    }
    return first_err;
}

static int32_t find_memory_type(
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t type_bits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred
) {
    int32_t fallback = -1;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags flags = mp->memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            if ((flags & preferred) == preferred) {
                return (int32_t)i;
            }
            if (fallback < 0) {
                fallback = (int32_t)i;
            }
        }
    }
    return fallback;
}

static int has_instance_layer(const char *layer_name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkLayerProperties *layers = (VkLayerProperties *)calloc(count, sizeof(VkLayerProperties));
    if (!layers) return 0;
    int found = 0;
    if (vkEnumerateInstanceLayerProperties(&count, layers) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(layers[i].layerName, layer_name) == 0) {
                found = 1;
                break;
            }
        }
    }
    free(layers);
    return found;
}

static int has_device_extension(VkPhysicalDevice phys, const char *ext_name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(count, sizeof(VkExtensionProperties));
    if (!exts) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(exts[i].extensionName, ext_name) == 0) {
                found = 1;
                break;
            }
        }
    }
    free(exts);
    return found;
}

static int env_is_enabled(const char *name) {
    const char *v = getenv(name);
    return v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "TRUE") == 0);
}

static int32_t ensure_staging(PahoeContext *ctx, uint64_t size_bytes) {
    if (ctx->staging_buf && ctx->staging_cap >= size_bytes) return 0;
    if (ctx->staging_alloc_bytes) {
        reserved_sub(ctx, ctx->staging_alloc_bytes);
        ctx->staging_alloc_bytes = 0;
    }
    if (ctx->staging_mapped) {
        vkUnmapMemory(ctx->device, ctx->staging_mem);
        ctx->staging_mapped = NULL;
    }
    if (ctx->staging_buf) {
        vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        ctx->staging_buf = VK_NULL_HANDLE;
    }
    if (ctx->staging_mem) {
        vkFreeMemory(ctx->device, ctx->staging_mem, NULL);
        ctx->staging_mem = VK_NULL_HANDLE;
    }
    ctx->staging_cap = 0;

    if (size_bytes > (1ULL << 62)) {
        set_error("staging allocation size %llu too large", (unsigned long long)size_bytes);
        return -1;
    }
    uint64_t cap = 4096u;
    while (cap < size_bytes) cap <<= 1;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = cap,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult rc = vkCreateBuffer(ctx->device, &bci, NULL, &ctx->staging_buf);
    if (rc != VK_SUCCESS) {
        set_error("staging vkCreateBuffer failed (VkResult=%d)", (int)rc);
        return -1;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, ctx->staging_buf, &req);
    int32_t mtype = find_memory_type(
        &ctx->mem_props,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT
    );
    if (mtype < 0) {
        set_error("no HOST_VISIBLE | HOST_COHERENT memory type for staging");
        vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        ctx->staging_buf = VK_NULL_HANDLE;
        return -2;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mtype,
    };
    rc = vkAllocateMemory(ctx->device, &mai, NULL, &ctx->staging_mem);
    if (rc != VK_SUCCESS) {
        set_error("staging vkAllocateMemory failed (VkResult=%d)", (int)rc);
        vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        ctx->staging_buf = VK_NULL_HANDLE;
        return -3;
    }
    rc = vkBindBufferMemory(ctx->device, ctx->staging_buf, ctx->staging_mem, 0);
    if (rc != VK_SUCCESS) {
        set_error("staging vkBindBufferMemory failed (VkResult=%d)", (int)rc);
        vkFreeMemory(ctx->device, ctx->staging_mem, NULL);
        vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        ctx->staging_mem = VK_NULL_HANDLE;
        ctx->staging_buf = VK_NULL_HANDLE;
        return -4;
    }
    rc = vkMapMemory(ctx->device, ctx->staging_mem, 0, cap, 0, &ctx->staging_mapped);
    if (rc != VK_SUCCESS) {
        set_error("staging vkMapMemory failed (VkResult=%d)", (int)rc);
        vkFreeMemory(ctx->device, ctx->staging_mem, NULL);
        vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        ctx->staging_mem = VK_NULL_HANDLE;
        ctx->staging_buf = VK_NULL_HANDLE;
        return -5;
    }
    ctx->staging_cap = cap;
    ctx->staging_alloc_bytes = req.size;
    reserved_add(ctx, req.size);
    return 0;
}

static int32_t copy_buffer_sync(
    PahoeContext *ctx,
    VkBuffer src,
    VkBuffer dst,
    uint64_t size_bytes,
    int32_t host_read_barrier
) {
    PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
    if (slot->in_flight) {
        int32_t wrc = wait_slot(ctx, ctx->cur_slot);
        if (wrc != 0) return wrc;
    }
    vkResetCommandBuffer(slot->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult rc = vkBeginCommandBuffer(slot->cmd_buf, &cbbi);
    if (rc != VK_SUCCESS) {
        set_error("staging vkBeginCommandBuffer failed (VkResult=%d)", (int)rc);
        return -3;
    }
    VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = size_bytes};
    vkCmdCopyBuffer(slot->cmd_buf, src, dst, 1, &region);
    if (host_read_barrier) {
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(
            slot->cmd_buf,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1, &mb,
            0, NULL,
            0, NULL
        );
    }
    rc = vkEndCommandBuffer(slot->cmd_buf);
    if (rc != VK_SUCCESS) {
        set_error("staging vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
        return -4;
    }
    vkResetFences(ctx->device, 1, &slot->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &slot->cmd_buf,
    };
    rc = vkQueueSubmit(ctx->queue, 1, &si, slot->fence);
    if (rc != VK_SUCCESS) {
        set_error("staging vkQueueSubmit failed (VkResult=%d)", (int)rc);
        return -5;
    }
    rc = vkWaitForFences(ctx->device, 1, &slot->fence, VK_TRUE, UINT64_MAX);
    if (rc != VK_SUCCESS) {
        set_error("staging vkWaitForFences failed (VkResult=%d)", (int)rc);
        return -6;
    }
    return 0;
}

PahoeContext *pahoe_ctx_create(int32_t device_index) {
    g_last_error[0] = '\0';
    PahoeContext *ctx = (PahoeContext *)calloc(1, sizeof(PahoeContext));
    if (!ctx) {
        set_error("out of host memory");
        return NULL;
    }
    ctx->force_staging = env_is_enabled("PAHOE_FORCE_STAGING");

    const char *vvl_name = "VK_LAYER_KHRONOS_validation";
    uint32_t layer_count = 0;
    const char *enabled_layers[1] = {vvl_name};
    if (env_is_enabled("PAHOE_VALIDATION")) {
        if (has_instance_layer(vvl_name)) {
            layer_count = 1;
            ctx->validation_enabled = 1;
        } else {
            fprintf(stderr, "[pahoe] PAHOE_VALIDATION=1 requested, but %s not found\n", vvl_name);
        }
    }

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "pahoehoe",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "pahoe",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = layer_count,
        .ppEnabledLayerNames = layer_count ? enabled_layers : NULL,
    };
    VkResult rc = vkCreateInstance(&inst_ci, NULL, &ctx->instance);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateInstance failed (VkResult=%d)", (int)rc);
        free(ctx);
        return NULL;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL);
    if (dev_count == 0) {
        set_error("no Vulkan physical devices found");
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }
    VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(dev_count, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs);
    if (device_index < 0 || (uint32_t)device_index >= dev_count) {
        set_error("device_index %d out of range [0, %u)", (int)device_index, dev_count);
        free(devs);
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }
    ctx->phys = devs[device_index];
    ctx->device_index = device_index;
    free(devs);

    vkGetPhysicalDeviceProperties(ctx->phys, &ctx->props);
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags need =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if ((ctx->mem_props.memoryTypes[i].propertyFlags & need) == need) {
            ctx->has_host_cached_staging = 1;
            break;
        }
    }
    ctx->primary_heap = -1;
    for (uint32_t i = 0; i < ctx->mem_props.memoryHeapCount; ++i) {
        if (ctx->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (ctx->primary_heap < 0 ||
                ctx->mem_props.memoryHeaps[i].size > ctx->mem_props.memoryHeaps[ctx->primary_heap].size) {
                ctx->primary_heap = (int32_t)i;
            }
        }
    }
    if (ctx->primary_heap < 0 && ctx->mem_props.memoryHeapCount > 0u) {
        ctx->primary_heap = 0;
        for (uint32_t i = 1; i < ctx->mem_props.memoryHeapCount; ++i) {
            if (ctx->mem_props.memoryHeaps[i].size > ctx->mem_props.memoryHeaps[ctx->primary_heap].size) {
                ctx->primary_heap = (int32_t)i;
            }
        }
    }
    if (ctx->primary_heap >= 0) {
        ctx->heap_total_bytes = (uint64_t)ctx->mem_props.memoryHeaps[ctx->primary_heap].size;
    }
    /* On discrete GPUs with Resizable BAR, DEVICE_LOCAL | HOST_VISIBLE is PCIe
     * write-combined VRAM where CPU readbacks are uncached (~50 MB/s — 150x slower
     * than DMA staging to HOST_CACHED RAM). Use discrete staging by default on
     * discrete GPUs while keeping zero-copy unified memory on APUs / iGPUs. */
    if (ctx->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
        !env_is_enabled("PAHOE_FORCE_UNIFIED")) {
        ctx->force_staging = 1;
    }
    VkPhysicalDeviceIDProperties id_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    VkPhysicalDeviceDriverProperties driver_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        .pNext = &id_props,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &driver_props,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);
    ctx->subgroup_size = sg_props.subgroupSize;
    snprintf(ctx->driver_name, sizeof(ctx->driver_name), "%s", driver_props.driverName);
    snprintf(ctx->driver_info, sizeof(ctx->driver_info), "%s", driver_props.driverInfo);
    memcpy(ctx->device_uuid, id_props.deviceUUID, sizeof(ctx->device_uuid));

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);
    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            chosen = i;
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                break;
            }
        }
    }
    free(qfs);
    if (chosen == UINT32_MAX) {
        set_error("no Vulkan compute queue family on device %s", ctx->props.deviceName);
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }
    ctx->queue_family = chosen;

    VkPhysicalDeviceFeatures supported_features = {0};
    vkGetPhysicalDeviceFeatures(ctx->phys, &supported_features);
    VkPhysicalDeviceFeatures enabled_features = {0};
    if (supported_features.shaderFloat64) {
        enabled_features.shaderFloat64 = VK_TRUE;
        ctx->has_float64 = 1;
    }
    if (supported_features.shaderInt64) {
        enabled_features.shaderInt64 = VK_TRUE;
        ctx->has_int64 = 1;
    }
    /* M1 image/sampler ABI: Slang emits format-less float storage images (Unknown), so
     * enable the format-less storage image features when the physical device supports them. */
    if (supported_features.shaderStorageImageWriteWithoutFormat) {
        enabled_features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    }
    if (supported_features.shaderStorageImageReadWithoutFormat) {
        enabled_features.shaderStorageImageReadWithoutFormat = VK_TRUE;
    }
    if (supported_features.shaderStorageImageExtendedFormats) {
        enabled_features.shaderStorageImageExtendedFormats = VK_TRUE;
    }

    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_supported = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    };
    VkPhysicalDeviceFeatures2 features2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &timeline_supported,
    };
    vkGetPhysicalDeviceFeatures2(ctx->phys, &features2);
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .timelineSemaphore = timeline_supported.timelineSemaphore ? VK_TRUE : VK_FALSE,
    };

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *enabled_exts[8];
    uint32_t ext_count = 0;
    int32_t use_memory_budget = has_device_extension(ctx->phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (use_memory_budget) {
        enabled_exts[ext_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    }
    int32_t use_ext_mem_fd = has_device_extension(ctx->phys, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (use_ext_mem_fd) {
        enabled_exts[ext_count++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
        if (has_device_extension(ctx->phys, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
            enabled_exts[ext_count++] = VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME;
        }
        if (has_device_extension(ctx->phys, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME)) {
            enabled_exts[ext_count++] = VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME;
        }
    }
    if (has_device_extension(ctx->phys, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
        enabled_exts[ext_count++] = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
    }
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = timeline_supported.timelineSemaphore ? &timeline_enable : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &enabled_features,
        .enabledExtensionCount = ext_count,
        .ppEnabledExtensionNames = ext_count ? enabled_exts : NULL,
    };
    rc = vkCreateDevice(ctx->phys, &dci, NULL, &ctx->device);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateDevice failed (VkResult=%d)", (int)rc);
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    ctx->has_memory_budget = use_memory_budget;
    ctx->has_timeline_semaphore = timeline_supported.timelineSemaphore ? 1 : 0;

    ctx->ext_caps.default_handle_type = -1;
    memcpy(ctx->ext_caps.device_uuid, ctx->device_uuid, sizeof(ctx->device_uuid));
    if (vkinterop_device_create(ctx->instance, ctx->phys, ctx->device, &ctx->vkinterop) == VK_SUCCESS && ctx->vkinterop) {
        vkinterop_caps_t vcaps = {0};
        if (vkinterop_device_caps(ctx->vkinterop, &vcaps) == VK_SUCCESS) {
            ctx->ext_caps.has_vkinterop = 1;
            ctx->ext_caps.external_memory_fd = vcaps.external_memory_fd ? 1 : 0;
            ctx->ext_caps.external_memory_dma_buf = (use_ext_mem_fd && vcaps.external_memory_dma_buf) ? 1 : 0;
            ctx->ext_caps.external_semaphore_fd = vcaps.external_semaphore_fd ? 1 : 0;
            ctx->ext_caps.semaphore_opaque_fd_export = vcaps.semaphore_opaque_fd_export ? 1 : 0;
            ctx->ext_caps.semaphore_opaque_fd_import = vcaps.semaphore_opaque_fd_import ? 1 : 0;
            ctx->ext_caps.timeline_semaphore = (ctx->has_timeline_semaphore && vcaps.timeline_semaphore) ? 1 : 0;
            ctx->ext_caps.semaphore_sync_fd_export = vcaps.semaphore_sync_fd_export ? 1 : 0;
            ctx->ext_caps.semaphore_sync_fd_import = vcaps.semaphore_sync_fd_import ? 1 : 0;
            ctx->ext_caps.image_drm_format_modifier = vcaps.image_drm_format_modifier ? 1 : 0;

            if (vcaps.external_memory_fd) {
                VkExternalMemoryFeatureFlags feats = 0;
                vkinterop_buffer_info_t probe = {
                    .size = 4096u,
                    .usage = PAHOE_EXT_BUF_USAGE,
                    .handle_type = VKINTEROP_HANDLE_OPAQUE_FD,
                    .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
                };
                if (vkinterop_query_buffer_support(ctx->vkinterop, &probe, &feats) == VK_SUCCESS) {
                    ctx->ext_caps.opaque_fd_buffer_export =
                        (feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ? 1 : 0;
                    ctx->ext_caps.opaque_fd_buffer_import =
                        (feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ? 1 : 0;
                }
                if (ctx->ext_caps.external_memory_dma_buf) {
                    feats = 0;
                    probe.handle_type = VKINTEROP_HANDLE_DMA_BUF;
                    if (vkinterop_query_buffer_support(ctx->vkinterop, &probe, &feats) == VK_SUCCESS) {
                        ctx->ext_caps.dma_buf_buffer_export =
                            (feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ? 1 : 0;
                        ctx->ext_caps.dma_buf_buffer_import =
                            (feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ? 1 : 0;
                    }
                }
            }
            if (ctx->ext_caps.opaque_fd_buffer_export && ctx->ext_caps.opaque_fd_buffer_import) {
                ctx->ext_caps.default_handle_type = PAHOE_EXT_HANDLE_OPAQUE_FD;
            } else if (ctx->ext_caps.dma_buf_buffer_export && ctx->ext_caps.dma_buf_buffer_import) {
                ctx->ext_caps.default_handle_type = PAHOE_EXT_HANDLE_DMA_BUF;
            }
        }
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->queue_family,
    };
    rc = vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateCommandPool failed (VkResult=%d)", (int)rc);
        pahoe_ctx_destroy(ctx);
        return NULL;
    }

    VkCommandBuffer cmd_bufs[PAHOE_MAX_INFLIGHT];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = PAHOE_MAX_INFLIGHT,
    };
    rc = vkAllocateCommandBuffers(ctx->device, &cbai, cmd_bufs);
    if (rc != VK_SUCCESS) {
        set_error("vkAllocateCommandBuffers failed (VkResult=%d)", (int)rc);
        pahoe_ctx_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkDescriptorPoolSize dpss[5] = {
        {
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_KERNEL_RESOURCES,
        },
        {
            .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_KERNEL_RESOURCES,
        },
        {
            .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_KERNEL_RESOURCES,
        },
        {
            .type = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_KERNEL_RESOURCES,
        },
        {
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_KERNEL_RESOURCES,
        },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = PAHOE_MAX_BATCH_DISPATCHES,
        .poolSizeCount = 5,
        .pPoolSizes = dpss,
    };
    for (uint32_t i = 0; i < PAHOE_MAX_INFLIGHT; ++i) {
        ctx->slots[i].cmd_buf = cmd_bufs[i];
        rc = vkCreateFence(ctx->device, &fci, NULL, &ctx->slots[i].fence);
        if (rc != VK_SUCCESS) {
            set_error("vkCreateFence failed (VkResult=%d)", (int)rc);
            pahoe_ctx_destroy(ctx);
            return NULL;
        }
        rc = vkCreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->slots[i].dpool);
        if (rc != VK_SUCCESS) {
            set_error("vkCreateDescriptorPool failed (VkResult=%d)", (int)rc);
            pahoe_ctx_destroy(ctx);
            return NULL;
        }
    }

    return ctx;
}

int32_t pahoe_device_count(void) {
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "pahoehoe",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "pahoe",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&inst_ci, NULL, &inst) != VK_SUCCESS) {
        return 0;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, NULL);
    vkDestroyInstance(inst, NULL);
    return (int32_t)count;
}

int32_t pahoe_flush(PahoeContext *ctx) {
    if (!ctx || (ctx->batch_count == 0u && ctx->inflight_count == 0u)) return 0;

    if (ctx->batch_count > 0u) {
        PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
        move_intra_free_to_slot(ctx, slot);
        VkResult rc = vkEndCommandBuffer(slot->cmd_buf);
        if (rc != VK_SUCCESS) {
            ctx->batch_count = 0u;
            vkResetDescriptorPool(ctx->device, slot->dpool, 0);
            drain_slot_pending_free(ctx, slot);
            wait_all_inflight(ctx);
            set_error("vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
            return -4;
        }

        vkResetFences(ctx->device, 1, &slot->fence);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &slot->cmd_buf,
        };
        rc = vkQueueSubmit(ctx->queue, 1, &si, slot->fence);
        if (rc != VK_SUCCESS) {
            ctx->batch_count = 0u;
            vkResetDescriptorPool(ctx->device, slot->dpool, 0);
            drain_slot_pending_free(ctx, slot);
            wait_all_inflight(ctx);
            set_error("vkQueueSubmit failed (VkResult=%d)", (int)rc);
            return -5;
        }
        slot->in_flight = 1;
        ctx->inflight_count += 1u;
        ctx->batch_count = 0u;
        ctx->cur_slot = (ctx->cur_slot + 1u) % PAHOE_MAX_INFLIGHT;
    }

    return wait_all_inflight(ctx);
}

void pahoe_trim_pool(PahoeContext *ctx) {
    if (!ctx || !ctx->device) return;
    pahoe_flush(ctx);
    drain_all_pending_free(ctx);
    ctx->pool_total_bytes = 0u;
    for (uint32_t b = 0; b < PAHOE_POOL_BUCKETS; ++b) {
        PahoeBuffer *cur = ctx->pool_heads[b];
        while (cur) {
            PahoeBuffer *next = cur->next;
            buf_free_accounted(ctx, cur);
            cur = next;
        }
        ctx->pool_heads[b] = NULL;
        ctx->pool_counts[b] = 0u;
    }
}

void pahoe_ctx_destroy(PahoeContext *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        pahoe_flush(ctx);
        vkDeviceWaitIdle(ctx->device);
        drain_all_pending_free(ctx);
        ctx->pool_total_bytes = 0u;
        for (uint32_t b = 0; b < PAHOE_POOL_BUCKETS; ++b) {
            PahoeBuffer *cur = ctx->pool_heads[b];
            while (cur) {
                PahoeBuffer *next = cur->next;
                buf_free_accounted(ctx, cur);
                cur = next;
            }
            ctx->pool_heads[b] = NULL;
            ctx->pool_counts[b] = 0u;
        }
        if (ctx->staging_alloc_bytes) {
            reserved_sub(ctx, ctx->staging_alloc_bytes);
            ctx->staging_alloc_bytes = 0;
        }
        if (ctx->staging_mapped) vkUnmapMemory(ctx->device, ctx->staging_mem);
        if (ctx->staging_buf) vkDestroyBuffer(ctx->device, ctx->staging_buf, NULL);
        if (ctx->staging_mem) vkFreeMemory(ctx->device, ctx->staging_mem, NULL);
        for (uint32_t i = 0; i < PAHOE_MAX_INFLIGHT; ++i) {
            if (ctx->slots[i].dpool) vkDestroyDescriptorPool(ctx->device, ctx->slots[i].dpool, NULL);
            if (ctx->slots[i].fence) vkDestroyFence(ctx->device, ctx->slots[i].fence, NULL);
        }
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        if (ctx->vkinterop) {
            vkinterop_device_destroy(ctx->vkinterop);
            ctx->vkinterop = NULL;
        }
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

const char *pahoe_device_name(const PahoeContext *ctx) {
    return ctx ? ctx->props.deviceName : "";
}

uint32_t pahoe_device_api_version(const PahoeContext *ctx) {
    return ctx ? ctx->props.apiVersion : 0u;
}

int32_t pahoe_device_info(const PahoeContext *ctx, PahoeDeviceInfo *out) {
    if (!ctx || !out) {
        set_error("NULL context or output pointer");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->api_version = ctx->props.apiVersion;
    out->subgroup_size = ctx->subgroup_size;
    out->max_workgroup_size[0] = ctx->props.limits.maxComputeWorkGroupSize[0];
    out->max_workgroup_size[1] = ctx->props.limits.maxComputeWorkGroupSize[1];
    out->max_workgroup_size[2] = ctx->props.limits.maxComputeWorkGroupSize[2];
    out->max_push_constant_size = ctx->props.limits.maxPushConstantsSize;
    int32_t unified = find_memory_type(
        &ctx->mem_props,
        0xFFFFFFFFu,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0
    );
    out->has_unified_memory =
        (unified >= 0 && ctx->props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1 : 0;
    out->force_staging = ctx->force_staging;
    out->validation_enabled = ctx->validation_enabled;
    out->has_float64 = ctx->has_float64;
    out->has_int64 = ctx->has_int64;
    out->vendor_id = ctx->props.vendorID;
    out->device_id = ctx->props.deviceID;
    out->driver_version = ctx->props.driverVersion;
    snprintf(out->driver_name, sizeof(out->driver_name), "%s", ctx->driver_name);
    snprintf(out->driver_info, sizeof(out->driver_info), "%s", ctx->driver_info);
    return 0;
}

int32_t pahoe_device_memory_info(const PahoeContext *ctx, PahoeMemoryInfo *out) {
    if (!ctx || !out) {
        set_error("NULL context or output pointer");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->allocated_bytes = ctx->live_alloc_bytes;
    out->reserved_bytes = ctx->reserved_bytes;
    out->pool_bytes = ctx->pool_total_bytes;
    out->pending_bytes = ctx->pending_free_bytes;
    out->staging_bytes = ctx->staging_alloc_bytes;
    out->peak_bytes = ctx->reserved_peak_bytes;
    out->total_bytes = ctx->heap_total_bytes;
    out->live_buffers = ctx->live_buffers;
    out->total_allocs = ctx->total_allocs;
    out->total_frees = ctx->total_frees;
    out->has_memory_budget = ctx->has_memory_budget;
    if (ctx->has_memory_budget && ctx->primary_heap >= 0 && ctx->primary_heap < VK_MAX_MEMORY_HEAPS) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
        };
        VkPhysicalDeviceMemoryProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            .pNext = &budget,
        };
        vkGetPhysicalDeviceMemoryProperties2(ctx->phys, &props2);
        uint32_t h = (uint32_t)ctx->primary_heap;
        out->heap_budget_bytes = (uint64_t)budget.heapBudget[h];
        out->heap_usage_bytes = (uint64_t)budget.heapUsage[h];
        out->free_bytes = out->heap_budget_bytes > out->heap_usage_bytes
            ? out->heap_budget_bytes - out->heap_usage_bytes : 0u;
    }
    return 0;
}

void pahoe_reset_peak_memory(PahoeContext *ctx) {
    if (ctx) ctx->reserved_peak_bytes = ctx->reserved_bytes;
}

PahoeBuffer *pahoe_buf_create(PahoeContext *ctx, uint64_t size_bytes) {
    if (!ctx) {
        set_error("NULL context");
        return NULL;
    }
    uint64_t alloc_size = 0;
    uint32_t bucket = size_to_bucket(size_bytes > 0 ? size_bytes : 4u, &alloc_size);

    /* Fast path: pop pre-mapped buffer from power-of-two freelist */
    if (bucket < PAHOE_POOL_BUCKETS && ctx->pool_heads[bucket]) {
        PahoeBuffer *buf = ctx->pool_heads[bucket];
        ctx->pool_heads[bucket] = buf->next;
        buf->next = NULL;
        ctx->pool_counts[bucket] -= 1u;
        ctx->pool_total_bytes -= buf->capacity;
        buf->size = size_bytes;
        ctx->live_alloc_bytes += buf->capacity;
        ctx->live_buffers += 1u;
        return buf;
    }

    /* Active-batch reuse: a buffer freed after its last recorded dispatch can be
     * recycled by a later dispatch in the same command buffer because pahoe_dispatch
     * inserts a compute-to-compute execution/memory barrier between dispatches. */
    if (ctx->batch_count > 0u && ctx->intra_free) {
        PahoeBuffer **pp = &ctx->intra_free;
        while (*pp) {
            PahoeBuffer *cand = *pp;
            if (cand->bucket == bucket &&
                (bucket < PAHOE_POOL_BUCKETS || cand->capacity == alloc_size)) {
                *pp = cand->next;
                cand->next = NULL;
                ctx->intra_free_bytes -= cand->capacity;
                ctx->pending_free_bytes =
                    (ctx->pending_free_bytes >= cand->capacity)
                        ? (ctx->pending_free_bytes - cand->capacity)
                        : 0u;
                cand->size = size_bytes;
                ctx->live_alloc_bytes += cand->capacity;
                ctx->live_buffers += 1u;
                return cand;
            }
            pp = &cand->next;
        }
    }

    PahoeBuffer *buf = (PahoeBuffer *)calloc(1, sizeof(PahoeBuffer));
    if (!buf) {
        set_error("out of host memory");
        return NULL;
    }
    buf->size = size_bytes;
    buf->capacity = alloc_size;
    buf->bucket = bucket;
    buf->export_fd = -1;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult rc = vkCreateBuffer(ctx->device, &bci, NULL, &buf->buffer);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateBuffer failed (VkResult=%d)", (int)rc);
        free(buf);
        return NULL;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &req);
    int32_t mtype = -1;
    int32_t use_device_local = 0;

    if (!ctx->force_staging) {
        /* Prefer unified/ReBAR memory (HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL), preferring HOST_CACHED */
        mtype = find_memory_type(
            &ctx->mem_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        );
    }
    if (mtype < 0) {
        /* Discrete GPU path (or PAHOE_FORCE_STAGING=1): allocate DEVICE_LOCAL VRAM and transfer via staging */
        mtype = find_memory_type(&ctx->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mtype >= 0) {
            use_device_local = 1;
        } else {
            /* Final fallback: plain host-visible coherent, preferring HOST_CACHED */
            mtype = find_memory_type(
                &ctx->mem_props,
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT
            );
        }
    }
    if (mtype < 0) {
        set_error("no suitable Vulkan memory type available");
        vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mtype,
    };
    rc = vkAllocateMemory(ctx->device, &mai, NULL, &buf->memory);
    if (rc != VK_SUCCESS) {
        set_error("vkAllocateMemory failed for %llu bytes (VkResult=%d)", (unsigned long long)req.size, (int)rc);
        vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }
    rc = vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);
    if (rc != VK_SUCCESS) {
        set_error("vkBindBufferMemory failed (VkResult=%d)", (int)rc);
        vkFreeMemory(ctx->device, buf->memory, NULL);
        vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }
    buf->is_device_local = use_device_local;
    buf->is_host_cached =
        (ctx->mem_props.memoryTypes[mtype].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0;
    if (!use_device_local) {
        rc = vkMapMemory(ctx->device, buf->memory, 0, alloc_size, 0, &buf->mapped);
        if (rc != VK_SUCCESS) {
            set_error("vkMapMemory failed (VkResult=%d)", (int)rc);
            vkFreeMemory(ctx->device, buf->memory, NULL);
            vkDestroyBuffer(ctx->device, buf->buffer, NULL);
            free(buf);
            return NULL;
        }
    }
    ctx->live_alloc_bytes += alloc_size;
    ctx->live_buffers += 1u;
    reserved_add(ctx, alloc_size);
    ctx->total_allocs += 1u;
    return buf;
}

void pahoe_buf_destroy(PahoeContext *ctx, PahoeBuffer *buf) {
    if (!ctx || !buf) return;
    uint64_t cap = buf->capacity;
    ctx->live_alloc_bytes = (ctx->live_alloc_bytes >= cap) ? (ctx->live_alloc_bytes - cap) : 0u;
    if (ctx->live_buffers > 0u) ctx->live_buffers -= 1u;
    if (ctx->batch_count > 0u && ctx->inflight_count == 0u && !buf->is_external) {
        buf->next = ctx->intra_free;
        ctx->intra_free = buf;
        ctx->intra_free_bytes += cap;
        ctx->pending_free_bytes += cap;
    } else if (ctx->batch_count > 0u) {
        PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
        buf->next = slot->pending_free;
        slot->pending_free = buf;
        slot->pending_free_bytes += cap;
        ctx->pending_free_bytes += cap;
    } else if (ctx->inflight_count > 0u) {
        uint32_t last = (ctx->cur_slot + PAHOE_MAX_INFLIGHT - 1u) % PAHOE_MAX_INFLIGHT;
        PahoeSubmitSlot *slot = &ctx->slots[last];
        buf->next = slot->pending_free;
        slot->pending_free = buf;
        slot->pending_free_bytes += cap;
        ctx->pending_free_bytes += cap;
    } else {
        buf_recycle(ctx, buf);
    }
}

uint64_t pahoe_buf_size(const PahoeBuffer *buf) {
    return buf ? buf->size : 0u;
}

int32_t pahoe_buf_is_device_local(const PahoeBuffer *buf) {
    return buf ? buf->is_device_local : 0;
}

int32_t pahoe_buf_upload(PahoeContext *ctx, PahoeBuffer *buf, const void *src, uint64_t size_bytes) {
    if (!ctx || !buf || (!src && size_bytes > 0)) {
        set_error("invalid upload arguments");
        return -1;
    }
    if (size_bytes > buf->size) {
        set_error("upload size %llu exceeds buffer size %llu", (unsigned long long)size_bytes, (unsigned long long)buf->size);
        return -2;
    }
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    if (size_bytes == 0) return 0;
    if (!buf->is_device_local) {
        memcpy(buf->mapped, src, (size_t)size_bytes);
        return 0;
    }
    int32_t src_rc = ensure_staging(ctx, size_bytes);
    if (src_rc != 0) return src_rc;
    memcpy(ctx->staging_mapped, src, (size_t)size_bytes);
    return copy_buffer_sync(ctx, ctx->staging_buf, buf->buffer, size_bytes, 0);
}

int32_t pahoe_buf_download(PahoeContext *ctx, const PahoeBuffer *buf, void *dst, uint64_t size_bytes) {
    if (!ctx || !buf || (!dst && size_bytes > 0)) {
        set_error("invalid download arguments");
        return -1;
    }
    if (size_bytes > buf->size) {
        set_error("download size %llu exceeds buffer size %llu", (unsigned long long)size_bytes, (unsigned long long)buf->size);
        return -2;
    }
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    if (size_bytes == 0) return 0;
    if (!buf->is_device_local &&
        (buf->is_host_cached || !ctx->has_host_cached_staging || size_bytes <= PAHOE_WC_READBACK_THRESHOLD)) {
        memcpy(dst, buf->mapped, (size_t)size_bytes);
        return 0;
    }
    int32_t src_rc = ensure_staging(ctx, size_bytes);
    if (src_rc != 0) return src_rc;
    int32_t crc = copy_buffer_sync(ctx, buf->buffer, ctx->staging_buf, size_bytes, 1);
    if (crc != 0) return crc;
    memcpy(dst, ctx->staging_mapped, (size_t)size_bytes);
    return 0;
}

PahoeKernel *pahoe_kernel_create(
    PahoeContext *ctx,
    const uint32_t *spv_words,
    size_t spv_bytes,
    const char *entry_name,
    uint32_t num_buffers,
    uint32_t push_bytes
) {
    if (!ctx || !spv_words || spv_bytes == 0 || (spv_bytes % 4) != 0) {
        set_error("invalid SPIR-V payload");
        return NULL;
    }
    if (num_buffers == 0 || num_buffers > PAHOE_MAX_BUFFERS) {
        set_error("num_buffers %u out of range [1, %u]", num_buffers, PAHOE_MAX_BUFFERS);
        return NULL;
    }
    if (push_bytes > PAHOE_MAX_PUSH_BYTES) {
        set_error("push_bytes %u exceeds limit %u", push_bytes, PAHOE_MAX_PUSH_BYTES);
        return NULL;
    }

    PahoeKernel *k = (PahoeKernel *)calloc(1, sizeof(PahoeKernel));
    if (!k) {
        set_error("out of host memory");
        return NULL;
    }
    k->num_buffers = num_buffers;
    k->push_bytes = push_bytes;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = spv_words,
    };
    VkResult rc = vkCreateShaderModule(ctx->device, &smci, NULL, &k->shader);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateShaderModule failed (VkResult=%d)", (int)rc);
        free(k);
        return NULL;
    }

    VkDescriptorSetLayoutBinding bindings[PAHOE_MAX_BUFFERS];
    for (uint32_t i = 0; i < num_buffers; ++i) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = num_buffers,
        .pBindings = bindings,
    };
    rc = vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &k->dsl);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateDescriptorSetLayout failed (VkResult=%d)", (int)rc);
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_bytes,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->dsl,
        .pushConstantRangeCount = push_bytes > 0 ? 1u : 0u,
        .pPushConstantRanges = push_bytes > 0 ? &pcr : NULL,
    };
    rc = vkCreatePipelineLayout(ctx->device, &plci, NULL, &k->layout);
    if (rc != VK_SUCCESS) {
        set_error("vkCreatePipelineLayout failed (VkResult=%d)", (int)rc);
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = k->shader,
            .pName = (entry_name && entry_name[0]) ? entry_name : "main",
        },
        .layout = k->layout,
    };
    rc = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &k->pipeline);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateComputePipelines failed (VkResult=%d)", (int)rc);
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }

    return k;
}

void pahoe_kernel_destroy(PahoeContext *ctx, PahoeKernel *k) {
    if (!ctx || !k) return;
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        pahoe_flush(ctx);
    }
    if (k->pipeline) vkDestroyPipeline(ctx->device, k->pipeline, NULL);
    if (k->layout) vkDestroyPipelineLayout(ctx->device, k->layout, NULL);
    if (k->dsl) vkDestroyDescriptorSetLayout(ctx->device, k->dsl, NULL);
    if (k->shader) vkDestroyShaderModule(ctx->device, k->shader, NULL);
    free(k);
}

int32_t pahoe_dispatch(
    PahoeContext *ctx,
    PahoeKernel *k,
    PahoeBuffer *const *bufs,
    uint32_t num_bufs,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
) {
    if (!ctx || !k) {
        set_error("NULL context or kernel");
        return -1;
    }
    if (k->versioned) {
        set_error("kernel uses an M1 resource manifest; dispatch it with pahoe_dispatch_resources");
        return -1;
    }
    if (!bufs || num_bufs != k->num_buffers) {
        set_error("buffer count mismatch: got %u, kernel expects %u", num_bufs, k ? k->num_buffers : 0u);
        return -1;
    }
    if (push_bytes != k->push_bytes) {
        set_error("push_bytes mismatch: got %u, kernel expects %u", push_bytes, k->push_bytes);
        return -2;
    }
    if (push_bytes > 0 && !push_data) {
        set_error("push_data is NULL but kernel expects %u push bytes", push_bytes);
        return -2;
    }
    for (uint32_t i = 0; i < num_bufs; ++i) {
        if (!bufs[i] || !bufs[i]->buffer) {
            set_error("buffer argument %u is NULL or destroyed", i);
            return -1;
        }
    }

    if (ctx->batch_count >= PAHOE_MAX_BATCH_DISPATCHES) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }

    PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
    if (ctx->batch_count == 0u) {
        if (slot->in_flight) {
            int32_t wrc = wait_slot(ctx, ctx->cur_slot);
            if (wrc != 0) return wrc;
        }
        vkResetCommandBuffer(slot->cmd_buf, 0);
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VkResult rc = vkBeginCommandBuffer(slot->cmd_buf, &cbbi);
        if (rc != VK_SUCCESS) {
            set_error("vkBeginCommandBuffer failed (VkResult=%d)", (int)rc);
            return -3;
        }
    } else {
        /* Compute-to-compute memory barrier between consecutive batched dispatches */
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(
            slot->cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, NULL, 0, NULL
        );
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = slot->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->dsl,
    };
    VkResult rc = vkAllocateDescriptorSets(ctx->device, &dsai, &dset);
    if (rc != VK_SUCCESS) {
        set_error("vkAllocateDescriptorSets failed (VkResult=%d)", (int)rc);
        return -7;
    }

    VkDescriptorBufferInfo dbis[PAHOE_MAX_BUFFERS];
    VkWriteDescriptorSet writes[PAHOE_MAX_BUFFERS];
    for (uint32_t i = 0; i < num_bufs; ++i) {
        dbis[i] = (VkDescriptorBufferInfo){
            .buffer = bufs[i]->buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i],
        };
    }
    vkUpdateDescriptorSets(ctx->device, num_bufs, writes, 0, NULL);

    vkCmdBindPipeline(slot->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    vkCmdBindDescriptorSets(slot->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout, 0, 1, &dset, 0, NULL);
    if (push_bytes > 0 && push_data) {
        vkCmdPushConstants(slot->cmd_buf, k->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(slot->cmd_buf, gx, gy, gz);
    ctx->batch_count += 1u;
    return 0;
}

static VkDescriptorType kernel_resource_descriptor_type(int32_t kind) {
    switch (kind) {
        case PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case PAHOE_KERNEL_RESOURCE_SAMPLER: return VK_DESCRIPTOR_TYPE_SAMPLER;
        case PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        default: return VK_DESCRIPTOR_TYPE_MAX_ENUM;
    }
}

static const char *kernel_resource_kind_name(int32_t kind) {
    switch (kind) {
        case PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER: return "storage_buffer";
        case PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE: return "sampled_image";
        case PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE: return "storage_image";
        case PAHOE_KERNEL_RESOURCE_SAMPLER: return "sampler";
        case PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER: return "combined_image_sampler";
        default: return "unknown";
    }
}

PahoeKernel *pahoe_kernel_create_ex(
    PahoeContext *ctx,
    const uint32_t *spv_words,
    size_t spv_bytes,
    const char *entry_name,
    const PahoeKernelResourceDesc *resources,
    uint32_t num_resources,
    uint32_t push_bytes
) {
    if (!ctx || !spv_words || spv_bytes == 0 || (spv_bytes % 4) != 0) {
        set_error("invalid SPIR-V payload");
        return NULL;
    }
    if (!resources || num_resources == 0 || num_resources > PAHOE_MAX_KERNEL_RESOURCES) {
        set_error("resource manifest must declare 1..%u descriptors (got %u)",
                  PAHOE_MAX_KERNEL_RESOURCES, num_resources);
        return NULL;
    }
    if (push_bytes > PAHOE_MAX_PUSH_BYTES) {
        set_error("push_bytes %u exceeds limit %u", push_bytes, PAHOE_MAX_PUSH_BYTES);
        return NULL;
    }
    VkDescriptorSetLayoutBinding bindings[PAHOE_MAX_KERNEL_RESOURCES];
    for (uint32_t i = 0; i < num_resources; ++i) {
        const PahoeKernelResourceDesc *r = &resources[i];
        if (r->set != PAHOE_DESCRIPTOR_SET) {
            set_error("resource %u (%s) uses descriptor set %u; pahoehoe M1 requires set 0",
                      i, kernel_resource_kind_name(r->kind), r->set);
            return NULL;
        }
        VkDescriptorType dt = kernel_resource_descriptor_type(r->kind);
        if (dt == VK_DESCRIPTOR_TYPE_MAX_ENUM) {
            set_error("resource %u has invalid kind %d", i, r->kind);
            return NULL;
        }
        if ((r->flags & ~PAHOE_KERNEL_RESOURCE_FLAG_UNUSED) != 0u) {
            set_error("resource %u has unknown flags 0x%x", i, r->flags);
            return NULL;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (resources[j].binding == r->binding) {
                set_error("duplicate descriptor binding %u (resources %u and %u)", r->binding, j, i);
                return NULL;
            }
        }
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = r->binding,
            .descriptorType = dt,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }

    PahoeKernel *k = (PahoeKernel *)calloc(1, sizeof(PahoeKernel));
    if (!k) {
        set_error("out of host memory");
        return NULL;
    }
    k->versioned = 1u;
    k->num_resources = num_resources;
    memcpy(k->resources, resources, num_resources * sizeof(PahoeKernelResourceDesc));
    k->num_buffers = 0u;
    k->push_bytes = push_bytes;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = spv_words,
    };
    VkResult rc = vkCreateShaderModule(ctx->device, &smci, NULL, &k->shader);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateShaderModule failed (VkResult=%d)", (int)rc);
        free(k);
        return NULL;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = num_resources,
        .pBindings = bindings,
    };
    rc = vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &k->dsl);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateDescriptorSetLayout (M1 resource manifest) failed (VkResult=%d)", (int)rc);
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_bytes,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->dsl,
        .pushConstantRangeCount = push_bytes > 0 ? 1u : 0u,
        .pPushConstantRanges = push_bytes > 0 ? &pcr : NULL,
    };
    rc = vkCreatePipelineLayout(ctx->device, &plci, NULL, &k->layout);
    if (rc != VK_SUCCESS) {
        set_error("vkCreatePipelineLayout (M1 resource manifest) failed (VkResult=%d)", (int)rc);
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = k->shader,
            .pName = (entry_name && entry_name[0]) ? entry_name : "main",
        },
        .layout = k->layout,
    };
    rc = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &k->pipeline);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateComputePipelines (M1 resource manifest) failed (VkResult=%d): %s",
                  (int)rc, vkinterop_last_error());
        pahoe_kernel_destroy(ctx, k);
        return NULL;
    }
    return k;
}

PahoeSampler *pahoe_sampler_create(PahoeContext *ctx, const PahoeSamplerDesc *desc) {
    if (!ctx || !desc) {
        set_error("NULL argument to pahoe_sampler_create");
        return NULL;
    }
    if (desc->mag_filter < PAHOE_FILTER_NEAREST || desc->mag_filter > PAHOE_FILTER_LINEAR ||
        desc->min_filter < PAHOE_FILTER_NEAREST || desc->min_filter > PAHOE_FILTER_LINEAR ||
        desc->mipmap_mode < PAHOE_FILTER_NEAREST || desc->mipmap_mode > PAHOE_FILTER_LINEAR) {
        set_error("invalid sampler filter/mipmap mode");
        return NULL;
    }
    if (desc->address_u < PAHOE_ADDRESS_REPEAT || desc->address_u > PAHOE_ADDRESS_CLAMP_TO_BORDER ||
        desc->address_v < PAHOE_ADDRESS_REPEAT || desc->address_v > PAHOE_ADDRESS_CLAMP_TO_BORDER ||
        desc->address_w < PAHOE_ADDRESS_REPEAT || desc->address_w > PAHOE_ADDRESS_CLAMP_TO_BORDER) {
        set_error("invalid sampler address mode");
        return NULL;
    }
    if (desc->min_lod < 0.0f || desc->max_lod < 0.0f || desc->min_lod > desc->max_lod) {
        set_error("invalid sampler LOD range [%f, %f]", desc->min_lod, desc->max_lod);
        return NULL;
    }
    if (desc->anisotropy_enable) {
        if (!(desc->max_anisotropy > 0.0f) ||
            desc->max_anisotropy > ctx->props.limits.maxSamplerAnisotropy) {
            set_error("sampler max_anisotropy %f out of range (device max %f)",
                      desc->max_anisotropy, ctx->props.limits.maxSamplerAnisotropy);
            return NULL;
        }
    }
    PahoeSampler *out = (PahoeSampler *)calloc(1, sizeof(PahoeSampler));
    if (!out) {
        set_error("out of host memory");
        return NULL;
    }
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = desc->mag_filter == PAHOE_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = desc->min_filter == PAHOE_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = desc->mipmap_mode == PAHOE_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = (VkSamplerAddressMode)(
            desc->address_u == PAHOE_ADDRESS_REPEAT ? VK_SAMPLER_ADDRESS_MODE_REPEAT :
            desc->address_u == PAHOE_ADDRESS_MIRRORED_REPEAT ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT :
            desc->address_u == PAHOE_ADDRESS_CLAMP_TO_EDGE ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE :
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER),
        .addressModeV = (VkSamplerAddressMode)(
            desc->address_v == PAHOE_ADDRESS_REPEAT ? VK_SAMPLER_ADDRESS_MODE_REPEAT :
            desc->address_v == PAHOE_ADDRESS_MIRRORED_REPEAT ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT :
            desc->address_v == PAHOE_ADDRESS_CLAMP_TO_EDGE ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE :
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER),
        .addressModeW = (VkSamplerAddressMode)(
            desc->address_w == PAHOE_ADDRESS_REPEAT ? VK_SAMPLER_ADDRESS_MODE_REPEAT :
            desc->address_w == PAHOE_ADDRESS_MIRRORED_REPEAT ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT :
            desc->address_w == PAHOE_ADDRESS_CLAMP_TO_EDGE ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE :
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER),
        .anisotropyEnable = desc->anisotropy_enable ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = desc->anisotropy_enable ? desc->max_anisotropy : 1.0f,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_ALWAYS,
        .mipLodBias = 0.0f,
        .minLod = desc->min_lod,
        .maxLod = desc->max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    VkResult rc = vkCreateSampler(ctx->device, &sci, NULL, &out->sampler);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateSampler failed (VkResult=%d)", (int)rc);
        free(out);
        return NULL;
    }
    return out;
}

void pahoe_sampler_destroy(PahoeContext *ctx, PahoeSampler *sampler) {
    if (!ctx || !sampler) return;
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        pahoe_flush(ctx);
    }
    if (sampler->sampler) vkDestroySampler(ctx->device, sampler->sampler, NULL);
    free(sampler);
}

int32_t pahoe_dispatch_resources(
    PahoeContext *ctx,
    PahoeKernel *k,
    const PahoeKernelArg *args,
    uint32_t num_args,
    const void *push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
) {
    if (!ctx || !k || !k->versioned) {
        set_error("pahoe_dispatch_resources requires a kernel created with pahoe_kernel_create_ex");
        return -1;
    }
    if (!args || num_args != k->num_resources) {
        set_error("resource count mismatch: got %u, kernel expects %u", num_args, k->num_resources);
        return -1;
    }
    if (push_bytes != k->push_bytes) {
        set_error("push_bytes mismatch: got %u, kernel expects %u", push_bytes, k->push_bytes);
        return -2;
    }
    if (push_bytes > 0 && !push_data) {
        set_error("push_data is NULL but kernel expects %u push bytes", push_bytes);
        return -2;
    }

    VkImageView views[PAHOE_MAX_KERNEL_RESOURCES];
    PahoeBuffer *bufs[PAHOE_MAX_KERNEL_RESOURCES];
    PahoeImage *images[PAHOE_MAX_KERNEL_RESOURCES];
    PahoeSampler *samplers[PAHOE_MAX_KERNEL_RESOURCES];
    memset(views, 0, sizeof(views));
    memset(bufs, 0, sizeof(bufs));
    memset(images, 0, sizeof(images));
    memset(samplers, 0, sizeof(samplers));

    for (uint32_t i = 0; i < k->num_resources; ++i) {
        const PahoeKernelResourceDesc *r = &k->resources[i];
        const PahoeKernelArg *a = &args[i];
        if (r->flags & PAHOE_KERNEL_RESOURCE_FLAG_UNUSED) {
            continue;
        }
        switch (r->kind) {
            case PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER: {
                if (a->image_plane != 0u || a->sampler != NULL) {
                    set_error("resource %u (%s) is a storage buffer; image_plane/sampler must be unset",
                              i, r->kind == 0 ? "?" : kernel_resource_kind_name(r->kind));
                    return -3;
                }
                PahoeBuffer *b = (PahoeBuffer *)a->resource;
                if (!b || !b->buffer) {
                    set_error("storage buffer argument %u is NULL or destroyed", i);
                    return -3;
                }
                bufs[i] = b;
                break;
            }
            case PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE:
            case PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER: {
                if (a->resource == NULL) {
                    set_error("image argument %u is NULL", i);
                    return -3;
                }
                if (r->kind == PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER) {
                    if (!a->sampler) {
                        set_error("combined image sampler argument %u requires a sampler", i);
                        return -3;
                    }
                } else if (a->sampler != NULL) {
                    set_error("sampled image argument %u does not take a sampler (use a separate sampler resource)",
                              i);
                    return -3;
                }
                PahoeImage *img = (PahoeImage *)a->resource;
                if (!img->handle.image) {
                    set_error("image argument %u is destroyed", i);
                    return -3;
                }
                if ((img->usage & PAHOE_IMAGE_USAGE_SAMPLED) == 0u) {
                    set_error("image argument %u (%ux%u format=%d) lacks 'sampled' usage; create it with usage including 'sampled'",
                              i, img->width, img->height, img->format);
                    return -4;
                }
                if (a->image_plane >= img->plane_count) {
                    set_error("image argument %u plane %u is out of range (format has %u logical plane(s))",
                              i, a->image_plane, img->plane_count);
                    return -4;
                }
                if (image_acquire_view(ctx, img, a->image_plane, 0, &views[i]) != 0) {
                    return -5;
                }
                images[i] = img;
                if (r->kind == PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER) {
                    PahoeSampler *sp = (PahoeSampler *)a->sampler;
                    if (!sp->sampler) {
                        set_error("sampler for combined image argument %u is destroyed", i);
                        return -3;
                    }
                    samplers[i] = sp;
                }
                break;
            }
            case PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE: {
                if (a->sampler != NULL) {
                    set_error("storage image argument %u does not take a sampler", i);
                    return -3;
                }
                PahoeImage *img = (PahoeImage *)a->resource;
                if (!img || !img->handle.image) {
                    set_error("storage image argument %u is NULL or destroyed", i);
                    return -3;
                }
                if ((img->usage & PAHOE_IMAGE_USAGE_STORAGE) == 0u) {
                    set_error("storage image argument %u (%ux%u format=%d) lacks 'storage' usage; create it with usage including 'storage'",
                              i, img->width, img->height, img->format);
                    return -4;
                }
                if (img->format == PAHOE_IMAGE_FORMAT_NV12) {
                    set_error("storage image argument %u is NV12; multi-planar storage images are not supported (sample its planes instead)",
                              i);
                    return -4;
                }
                if (a->image_plane >= img->plane_count) {
                    set_error("storage image argument %u plane %u is out of range", i, a->image_plane);
                    return -4;
                }
                if (image_acquire_view(ctx, img, a->image_plane, 1, &views[i]) != 0) {
                    return -5;
                }
                images[i] = img;
                break;
            }
            case PAHOE_KERNEL_RESOURCE_SAMPLER: {
                if (a->image_plane != 0u || a->sampler != NULL) {
                    set_error("sampler argument %u must not set image_plane or sampler fields", i);
                    return -3;
                }
                PahoeSampler *sp = (PahoeSampler *)a->resource;
                if (!sp || !sp->sampler) {
                    set_error("sampler argument %u is NULL or destroyed", i);
                    return -3;
                }
                samplers[i] = sp;
                break;
            }
            default:
                set_error("resource %u has unsupported kind %d", i, r->kind);
                return -3;
        }
    }

    if (ctx->batch_count >= PAHOE_MAX_BATCH_DISPATCHES) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
    if (ctx->batch_count == 0u) {
        if (slot->in_flight) {
            int32_t wrc = wait_slot(ctx, ctx->cur_slot);
            if (wrc != 0) return wrc;
        }
        vkResetCommandBuffer(slot->cmd_buf, 0);
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VkResult rc = vkBeginCommandBuffer(slot->cmd_buf, &cbbi);
        if (rc != VK_SUCCESS) {
            set_error("vkBeginCommandBuffer failed (VkResult=%d)", (int)rc);
            return -3;
        }
    } else {
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(
            slot->cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, NULL, 0, NULL
        );
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = slot->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->dsl,
    };
    VkResult rc = vkAllocateDescriptorSets(ctx->device, &dsai, &dset);
    if (rc != VK_SUCCESS) {
        set_error("vkAllocateDescriptorSets failed (VkResult=%d)", (int)rc);
        return -7;
    }

    /* Transition bound images to GENERAL (valid for sampled + storage descriptors) and
     * order them against prior transfers/dispatches. */
    for (uint32_t i = 0; i < k->num_resources; ++i) {
        const PahoeKernelResourceDesc *r = &k->resources[i];
        if (!images[i] || (r->flags & PAHOE_KERNEL_RESOURCE_FLAG_UNUSED)) continue;
        PahoeImage *img = images[i];
        uint32_t plane = args[i].image_plane;
        VkImageLayout old_layout = img->plane_layout_state[plane];
        VkPipelineStageFlags src_stage;
        VkAccessFlags src_access;
        if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            src_access = 0u;
        } else {
            src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            src_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        }
        VkImageMemoryBarrier ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = src_access,
            .dstAccessMask = (r->kind == PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE)
                ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                : VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = old_layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img->handle.image,
            .subresourceRange = {
                .aspectMask = image_aspect_for_plane(img, plane),
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(slot->cmd_buf, src_stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, NULL, 0, NULL, 1, &ib);
        img->plane_layout_state[plane] = VK_IMAGE_LAYOUT_GENERAL;
        img->plane_touched[plane] = 1u;
    }

    VkDescriptorBufferInfo dbis[PAHOE_MAX_KERNEL_RESOURCES];
    VkDescriptorImageInfo iis[PAHOE_MAX_KERNEL_RESOURCES];
    VkWriteDescriptorSet writes[PAHOE_MAX_KERNEL_RESOURCES];
    memset(dbis, 0, sizeof(dbis));
    memset(iis, 0, sizeof(iis));
    memset(writes, 0, sizeof(writes));
    uint32_t num_writes = 0;
    for (uint32_t i = 0; i < k->num_resources; ++i) {
        const PahoeKernelResourceDesc *r = &k->resources[i];
        if (r->flags & PAHOE_KERNEL_RESOURCE_FLAG_UNUSED) continue;
        VkWriteDescriptorSet *w = &writes[num_writes];
        *w = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = r->binding,
            .descriptorCount = 1,
            .descriptorType = kernel_resource_descriptor_type(r->kind),
        };
        if (r->kind == PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER) {
            dbis[i] = (VkDescriptorBufferInfo){
                .buffer = bufs[i]->buffer,
                .offset = 0,
                .range = VK_WHOLE_SIZE,
            };
            w->pBufferInfo = &dbis[i];
        } else if (r->kind == PAHOE_KERNEL_RESOURCE_SAMPLER) {
            iis[i] = (VkDescriptorImageInfo){
                .sampler = samplers[i]->sampler,
                .imageView = VK_NULL_HANDLE,
                .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            w->pImageInfo = &iis[i];
        } else if (r->kind == PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER) {
            iis[i] = (VkDescriptorImageInfo){
                .sampler = samplers[i]->sampler,
                .imageView = views[i],
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            w->pImageInfo = &iis[i];
        } else {
            iis[i] = (VkDescriptorImageInfo){
                .sampler = VK_NULL_HANDLE,
                .imageView = views[i],
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            w->pImageInfo = &iis[i];
        }
        ++num_writes;
    }
    if (num_writes > 0u) {
        vkUpdateDescriptorSets(ctx->device, num_writes, writes, 0, NULL);
    }

    vkCmdBindPipeline(slot->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    vkCmdBindDescriptorSets(slot->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout, 0, 1, &dset, 0, NULL);
    if (push_bytes > 0 && push_data) {
        vkCmdPushConstants(slot->cmd_buf, k->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(slot->cmd_buf, gx, gy, gz);
    ctx->batch_count += 1u;
    return 0;
}

/* =========================================================================
 * External memory (vkinterop), external semaphores & zero-copy Vulkan DLPack
 * ========================================================================= */

typedef struct {
    uint32_t major;
    uint32_t minor;
} PahoeDLPackVersion;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} PahoeDLDevice;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} PahoeDLDataType;

typedef struct {
    void *data;
    PahoeDLDevice device;
    int32_t ndim;
    PahoeDLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} PahoeDLTensor;

typedef struct PahoeDLManagedTensor {
    PahoeDLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct PahoeDLManagedTensor *self);
} PahoeDLManagedTensor;

typedef struct PahoeDLManagedTensorVersioned {
    PahoeDLPackVersion version;
    void *manager_ctx;
    void (*deleter)(struct PahoeDLManagedTensorVersioned *self);
    uint64_t flags;
    PahoeDLTensor dl_tensor;
} PahoeDLManagedTensorVersioned;

typedef struct PahoeDLPackManager {
    union {
        PahoeDLManagedTensorVersioned versioned;
        PahoeDLManagedTensor legacy;
    } box;
    PahoeVulkanDLPackHandle handle;
    int64_t shape[PAHOE_DLPACK_MAX_NDIM];
    int64_t strides[PAHOE_DLPACK_MAX_NDIM];
} PahoeDLPackManager;

typedef const char *(*PahoePyCapsuleGetNameFn)(void *capsule);
typedef void *(*PahoePyCapsuleGetPointerFn)(void *capsule, const char *name);

static PahoePyCapsuleGetNameFn g_pycapsule_get_name = NULL;
static PahoePyCapsuleGetPointerFn g_pycapsule_get_pointer = NULL;

static int32_t resolve_handle_type(
    const PahoeContext *ctx,
    int32_t handle_type,
    int32_t need_export,
    int32_t need_import,
    int32_t *out_type
) {
    if (!ctx || !out_type) {
        set_error("NULL context or output handle type");
        return -1;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.has_vkinterop || !ctx->ext_caps.external_memory_fd) {
        set_error("Vulkan external memory (VK_KHR_external_memory_fd / vkinterop) is not available on this device");
        return -2;
    }
    if (handle_type < 0) {
        if (ctx->ext_caps.default_handle_type >= 0) {
            int32_t d = ctx->ext_caps.default_handle_type;
            int32_t ok_exp = (d == PAHOE_EXT_HANDLE_OPAQUE_FD)
                ? ctx->ext_caps.opaque_fd_buffer_export
                : ctx->ext_caps.dma_buf_buffer_export;
            int32_t ok_imp = (d == PAHOE_EXT_HANDLE_OPAQUE_FD)
                ? ctx->ext_caps.opaque_fd_buffer_import
                : ctx->ext_caps.dma_buf_buffer_import;
            if ((!need_export || ok_exp) && (!need_import || ok_imp)) {
                *out_type = d;
                return 0;
            }
        }
        if ((!need_export || ctx->ext_caps.opaque_fd_buffer_export) &&
            (!need_import || ctx->ext_caps.opaque_fd_buffer_import)) {
            *out_type = PAHOE_EXT_HANDLE_OPAQUE_FD;
            return 0;
        }
        if ((!need_export || ctx->ext_caps.dma_buf_buffer_export) &&
            (!need_import || ctx->ext_caps.dma_buf_buffer_import)) {
            *out_type = PAHOE_EXT_HANDLE_DMA_BUF;
            return 0;
        }
        set_error("no external buffer handle type supports required export/import operations on this device");
        return -3;
    }
    if (handle_type != PAHOE_EXT_HANDLE_OPAQUE_FD && handle_type != PAHOE_EXT_HANDLE_DMA_BUF) {
        set_error("invalid external handle type %d (expected 0=dma_buf or 1=opaque_fd)", handle_type);
        return -1;
    }
    if (handle_type == PAHOE_EXT_HANDLE_OPAQUE_FD) {
        if (need_export && !ctx->ext_caps.opaque_fd_buffer_export) {
            set_error("OPAQUE_FD storage buffer export is not supported on this device");
            return -3;
        }
        if (need_import && !ctx->ext_caps.opaque_fd_buffer_import) {
            set_error("OPAQUE_FD storage buffer import is not supported on this device");
            return -3;
        }
    } else {
        if (!ctx->ext_caps.external_memory_dma_buf) {
            set_error("VK_EXT_external_memory_dma_buf is not available on this device");
            return -3;
        }
        if (need_export && !ctx->ext_caps.dma_buf_buffer_export) {
            set_error("DMA_BUF storage buffer export is not supported on this device");
            return -3;
        }
        if (need_import && !ctx->ext_caps.dma_buf_buffer_import) {
            set_error("DMA_BUF storage buffer import is not supported on this device");
            return -3;
        }
    }
    *out_type = handle_type;
    return 0;
}

int32_t pahoe_device_external_memory_caps(const PahoeContext *ctx, PahoeExternalMemoryCaps *out) {
    if (!ctx || !out) {
        set_error("NULL context or output pointer");
        return -1;
    }
    *out = ctx->ext_caps;
    return 0;
}

int32_t pahoe_buf_is_external(const PahoeBuffer *buf) {
    return buf ? buf->is_external : 0;
}

PahoeBuffer *pahoe_buf_create_external(PahoeContext *ctx, uint64_t size_bytes, int32_t handle_type) {
    int32_t resolved = -1;
    if (resolve_handle_type(ctx, handle_type, 1, 0, &resolved) != 0) {
        return NULL;
    }
    uint64_t vk_size = size_bytes > 0 ? size_bytes : 4u;
    vkinterop_buffer_info_t info = {
        .size = vk_size,
        .usage = PAHOE_EXT_BUF_USAGE,
        .handle_type = (vkinterop_handle_type_t)resolved,
        .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
    };
    vkinterop_buffer_t vkbuf = {0};
    int fd = -1;
    VkResult rc = vkinterop_export_buffer(ctx->vkinterop, &info, &vkbuf, &fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_export_buffer failed (%d): %s", (int)rc, vkinterop_last_error());
        return NULL;
    }
    PahoeBuffer *buf = (PahoeBuffer *)calloc(1, sizeof(PahoeBuffer));
    if (!buf) {
        if (fd >= 0) close(fd);
        vkinterop_buffer_destroy(ctx->vkinterop, &vkbuf);
        set_error("out of host memory");
        return NULL;
    }
    buf->buffer = vkbuf.buffer;
    buf->memory = vkbuf.memory;
    buf->size = size_bytes;
    buf->capacity = vkbuf.allocation_size;
    buf->allocation_size = vkbuf.allocation_size;
    buf->bucket = PAHOE_POOL_BUCKETS;
    buf->is_device_local = 1;
    buf->is_external = 1;
    buf->export_fd = fd;
    buf->ext_handle_type = resolved;
    buf->dedicated_allocation = vkbuf.dedicated_allocation ? 1 : 0;

    ctx->live_alloc_bytes += buf->capacity;
    ctx->live_buffers += 1u;
    reserved_add(ctx, buf->capacity);
    ctx->total_allocs += 1u;
    return buf;
}

int32_t pahoe_buf_export_external(
    PahoeContext *ctx,
    PahoeBuffer *buf,
    int32_t handle_type,
    int32_t force_copy,
    PahoeExternalBufferDesc *out_desc
) {
    if (!ctx || !buf || !out_desc) {
        set_error("invalid arguments to pahoe_buf_export_external");
        return -1;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->fd = -1;
    if (!buf->buffer) {
        set_error("cannot export a closed buffer");
        return -1;
    }
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }

    if (!force_copy && buf->is_external && buf->export_fd >= 0 &&
        (handle_type < 0 || handle_type == buf->ext_handle_type)) {
        int dup_fd = fcntl(buf->export_fd, F_DUPFD_CLOEXEC, 0);
        if (dup_fd < 0) {
            set_error("fcntl(F_DUPFD_CLOEXEC) failed: %s", strerror(errno));
            return -4;
        }
        out_desc->fd = dup_fd;
        out_desc->handle_type = buf->ext_handle_type;
        out_desc->dedicated_allocation = buf->dedicated_allocation;
        out_desc->is_copied = 0;
        out_desc->size = buf->size;
        out_desc->allocation_size = buf->allocation_size;
        memcpy(out_desc->device_uuid, ctx->device_uuid, sizeof(ctx->device_uuid));
        return 0;
    }

    int32_t resolved = -1;
    int32_t rrc = resolve_handle_type(ctx, handle_type, 1, 0, &resolved);
    if (rrc != 0) return rrc;

    uint64_t vk_size = buf->size > 0 ? buf->size : 4u;
    vkinterop_buffer_info_t info = {
        .size = vk_size,
        .usage = PAHOE_EXT_BUF_USAGE,
        .handle_type = (vkinterop_handle_type_t)resolved,
        .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
    };
    vkinterop_buffer_t tmp = {0};
    int fd = -1;
    VkResult rc = vkinterop_export_buffer(ctx->vkinterop, &info, &tmp, &fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_export_buffer failed (%d): %s", (int)rc, vkinterop_last_error());
        return -5;
    }
    if (buf->size > 0) {
        int32_t crc = copy_buffer_sync(ctx, buf->buffer, tmp.buffer, buf->size, 0);
        if (crc != 0) {
            if (fd >= 0) close(fd);
            vkinterop_buffer_destroy(ctx->vkinterop, &tmp);
            return crc;
        }
    }
    out_desc->fd = fd;
    out_desc->handle_type = resolved;
    out_desc->dedicated_allocation = tmp.dedicated_allocation ? 1 : 0;
    out_desc->is_copied = 1;
    out_desc->size = buf->size;
    out_desc->allocation_size = tmp.allocation_size;
    memcpy(out_desc->device_uuid, ctx->device_uuid, sizeof(ctx->device_uuid));
    vkinterop_buffer_destroy(ctx->vkinterop, &tmp);
    return 0;
}

PahoeBuffer *pahoe_buf_import_external(
    PahoeContext *ctx,
    int32_t fd,
    uint64_t size_bytes,
    int32_t handle_type
) {
    if (fd < 0) {
        set_error("fd must be non-negative (got %d)", fd);
        return NULL;
    }
    int32_t resolved = -1;
    if (resolve_handle_type(ctx, handle_type, 0, 1, &resolved) != 0) {
        return NULL;
    }
    uint64_t vk_size = size_bytes > 0 ? size_bytes : 4u;
    vkinterop_buffer_info_t info = {
        .size = vk_size,
        .usage = PAHOE_EXT_BUF_USAGE,
        .handle_type = (vkinterop_handle_type_t)resolved,
        .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
    };
    vkinterop_buffer_t vkbuf = {0};
    VkResult rc = vkinterop_import_buffer(ctx->vkinterop, &info, fd, &vkbuf);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_import_buffer failed (%d): %s", (int)rc, vkinterop_last_error());
        return NULL;
    }
    PahoeBuffer *buf = (PahoeBuffer *)calloc(1, sizeof(PahoeBuffer));
    if (!buf) {
        vkinterop_buffer_destroy(ctx->vkinterop, &vkbuf);
        set_error("out of host memory");
        return NULL;
    }
    buf->buffer = vkbuf.buffer;
    buf->memory = vkbuf.memory;
    buf->size = size_bytes;
    buf->capacity = vkbuf.allocation_size;
    buf->allocation_size = vkbuf.allocation_size;
    buf->bucket = PAHOE_POOL_BUCKETS;
    buf->is_device_local = 1;
    buf->is_external = 1;
    buf->export_fd = -1;
    buf->ext_handle_type = resolved;
    buf->dedicated_allocation = vkbuf.dedicated_allocation ? 1 : 0;

    ctx->live_alloc_bytes += buf->capacity;
    ctx->live_buffers += 1u;
    reserved_add(ctx, buf->capacity);
    ctx->total_allocs += 1u;
    return buf;
}

PahoeSemaphore *pahoe_sem_create_external(
    PahoeContext *ctx,
    int32_t timeline,
    uint64_t initial_value,
    int32_t handle_type,
    int32_t *out_fd
) {
    if (!ctx || !out_fd) {
        set_error("NULL context or out_fd");
        return NULL;
    }
    *out_fd = -1;
    if (handle_type != PAHOE_EXT_HANDLE_OPAQUE_FD && handle_type != PAHOE_EXT_HANDLE_SYNC_FD) {
        set_error("invalid semaphore handle_type %d (expected 1=opaque_fd or 2=sync_fd)", handle_type);
        return NULL;
    }
    if (handle_type == PAHOE_EXT_HANDLE_SYNC_FD) {
        if (timeline) {
            set_error("SYNC_FD external semaphores must be binary (timeline=0)");
            return NULL;
        }
        if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_sync_fd_export) {
            set_error("external SYNC_FD semaphore export is not supported on this device");
            return NULL;
        }
        vkinterop_semaphore_info_t info = {
            .handle_type = VKINTEROP_HANDLE_SYNC_FD,
            .timeline = VK_FALSE,
            .initial_value = 0u,
        };
        PahoeSemaphore *sem = (PahoeSemaphore *)calloc(1, sizeof(PahoeSemaphore));
        if (!sem) {
            set_error("out of host memory");
            return NULL;
        }
        VkResult rc = vkinterop_create_semaphore(ctx->vkinterop, &info, &sem->handle);
        if (rc != VK_SUCCESS) {
            set_error("vkinterop_create_semaphore (SYNC_FD) failed (%d): %s", (int)rc, vkinterop_last_error());
            free(sem);
            return NULL;
        }
        sem->timeline = 0;
        sem->handle_type = PAHOE_EXT_HANDLE_SYNC_FD;
        *out_fd = -1;
        return sem;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_opaque_fd_export) {
        set_error("external OPAQUE_FD semaphore export is not supported on this device");
        return NULL;
    }
    if (timeline && !ctx->ext_caps.timeline_semaphore) {
        set_error("timeline semaphores are not enabled/supported on this device");
        return NULL;
    }
    vkinterop_semaphore_info_t info = {
        .handle_type = VKINTEROP_HANDLE_OPAQUE_FD,
        .timeline = timeline ? VK_TRUE : VK_FALSE,
        .initial_value = timeline ? initial_value : 0u,
    };
    PahoeSemaphore *sem = (PahoeSemaphore *)calloc(1, sizeof(PahoeSemaphore));
    if (!sem) {
        set_error("out of host memory");
        return NULL;
    }
    int fd = -1;
    VkResult rc = vkinterop_export_semaphore(ctx->vkinterop, &info, &sem->handle, &fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_export_semaphore failed (%d): %s", (int)rc, vkinterop_last_error());
        free(sem);
        return NULL;
    }
    sem->timeline = timeline ? 1 : 0;
    sem->handle_type = PAHOE_EXT_HANDLE_OPAQUE_FD;
    *out_fd = fd;
    return sem;
}

PahoeSemaphore *pahoe_sem_import_external(
    PahoeContext *ctx,
    int32_t timeline,
    int32_t handle_type,
    int32_t fd
) {
    if (!ctx) {
        set_error("NULL context");
        return NULL;
    }
    if (handle_type != PAHOE_EXT_HANDLE_OPAQUE_FD && handle_type != PAHOE_EXT_HANDLE_SYNC_FD) {
        set_error("invalid semaphore handle_type %d (expected 1=opaque_fd or 2=sync_fd)", handle_type);
        return NULL;
    }
    if (handle_type == PAHOE_EXT_HANDLE_SYNC_FD) {
        if (timeline) {
            set_error("SYNC_FD external semaphores must be binary (timeline=0)");
            return NULL;
        }
        if (fd < -1) {
            set_error("invalid SYNC_FD fd %d (expected >= 0 or -1 for already signaled)", fd);
            return NULL;
        }
        if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_sync_fd_import) {
            set_error("external SYNC_FD semaphore import is not supported on this device");
            return NULL;
        }
        vkinterop_semaphore_info_t info = {
            .handle_type = VKINTEROP_HANDLE_SYNC_FD,
            .timeline = VK_FALSE,
            .initial_value = 0u,
        };
        PahoeSemaphore *sem = (PahoeSemaphore *)calloc(1, sizeof(PahoeSemaphore));
        if (!sem) {
            set_error("out of host memory");
            return NULL;
        }
        VkResult rc = vkinterop_import_semaphore(ctx->vkinterop, &info, fd, &sem->handle);
        if (rc != VK_SUCCESS) {
            set_error("vkinterop_import_semaphore (SYNC_FD) failed (%d): %s", (int)rc, vkinterop_last_error());
            free(sem);
            return NULL;
        }
        sem->timeline = 0;
        sem->handle_type = PAHOE_EXT_HANDLE_SYNC_FD;
        return sem;
    }
    if (fd < 0) {
        set_error("invalid OPAQUE_FD semaphore fd %d", fd);
        return NULL;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_opaque_fd_import) {
        set_error("external OPAQUE_FD semaphore import is not supported on this device");
        return NULL;
    }
    if (timeline && !ctx->ext_caps.timeline_semaphore) {
        set_error("timeline semaphores are not enabled/supported on this device");
        return NULL;
    }
    vkinterop_semaphore_info_t info = {
        .handle_type = VKINTEROP_HANDLE_OPAQUE_FD,
        .timeline = timeline ? VK_TRUE : VK_FALSE,
        .initial_value = 0u,
    };
    PahoeSemaphore *sem = (PahoeSemaphore *)calloc(1, sizeof(PahoeSemaphore));
    if (!sem) {
        set_error("out of host memory");
        return NULL;
    }
    VkResult rc = vkinterop_import_semaphore(ctx->vkinterop, &info, fd, &sem->handle);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_import_semaphore failed (%d): %s", (int)rc, vkinterop_last_error());
        free(sem);
        return NULL;
    }
    sem->timeline = timeline ? 1 : 0;
    sem->handle_type = PAHOE_EXT_HANDLE_OPAQUE_FD;
    return sem;
}

int32_t pahoe_sem_export_sync_fd(PahoeContext *ctx, PahoeSemaphore *sem, int32_t *out_fd) {
    if (!ctx || !sem || !out_fd) {
        set_error("NULL context, semaphore, or out_fd");
        return -1;
    }
    *out_fd = -1;
    if (sem->timeline || sem->handle_type != PAHOE_EXT_HANDLE_SYNC_FD) {
        set_error("pahoe_sem_export_sync_fd requires a binary SYNC_FD semaphore");
        return -1;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_sync_fd_export) {
        set_error("external SYNC_FD semaphore export is not supported on this device");
        return -1;
    }
    int fd = -1;
    VkResult rc = vkinterop_export_sync_fd(ctx->vkinterop, &sem->handle, &fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_export_sync_fd failed (%d): %s", (int)rc, vkinterop_last_error());
        return -1;
    }
    *out_fd = fd;
    return 0;
}

int32_t pahoe_sem_import_sync_fd(PahoeContext *ctx, PahoeSemaphore *sem, int32_t fd) {
    if (!ctx || !sem) {
        set_error("NULL context or semaphore");
        return -1;
    }
    if (sem->timeline) {
        set_error("pahoe_sem_import_sync_fd requires a binary semaphore (timeline=0)");
        return -1;
    }
    if (fd < -1) {
        set_error("invalid SYNC_FD fd %d (expected >= 0 or -1 for already signaled)", fd);
        return -1;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.external_semaphore_fd || !ctx->ext_caps.semaphore_sync_fd_import) {
        set_error("external SYNC_FD semaphore import is not supported on this device");
        return -1;
    }
    VkResult rc = vkinterop_import_sync_fd(ctx->vkinterop, &sem->handle, fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_import_sync_fd failed (%d): %s", (int)rc, vkinterop_last_error());
        return -1;
    }
    return 0;
}

void pahoe_sem_destroy(PahoeContext *ctx, PahoeSemaphore *sem) {
    if (!ctx || !sem) return;
    if (ctx->inflight_count > 0u) {
        wait_all_inflight(ctx);
    }
    if (ctx->vkinterop) {
        vkinterop_semaphore_destroy(ctx->vkinterop, &sem->handle);
    }
    free(sem);
}

int32_t pahoe_flush_sync(
    PahoeContext *ctx,
    PahoeSemaphore *wait_sem,
    uint64_t wait_value,
    PahoeSemaphore *signal_sem,
    uint64_t signal_value,
    int32_t wait
) {
    if (!ctx) {
        set_error("NULL context");
        return -1;
    }
    PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
    int had_batch = (ctx->batch_count > 0u);
    if (!had_batch && slot->in_flight) {
        int32_t wrc = wait_slot(ctx, ctx->cur_slot);
        if (wrc != 0) return wrc;
    }
    if (had_batch) {
        move_intra_free_to_slot(ctx, slot);
        VkResult rc = vkEndCommandBuffer(slot->cmd_buf);
        if (rc != VK_SUCCESS) {
            ctx->batch_count = 0u;
            vkResetDescriptorPool(ctx->device, slot->dpool, 0);
            drain_slot_pending_free(ctx, slot);
            set_error("vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
            return -4;
        }
    }

    VkSemaphore wait_sems[1];
    VkPipelineStageFlags wait_stages[1] = {
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT
    };
    uint64_t wait_vals[1] = {0u};
    VkSemaphore sig_sems[1];
    uint64_t sig_vals[1] = {0u};

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = had_batch ? 1u : 0u,
        .pCommandBuffers = had_batch ? &slot->cmd_buf : NULL,
    };
    if (wait_sem) {
        wait_sems[0] = wait_sem->handle.semaphore;
        wait_vals[0] = wait_sem->timeline ? wait_value : 0u;
        si.waitSemaphoreCount = 1u;
        si.pWaitSemaphores = wait_sems;
        si.pWaitDstStageMask = wait_stages;
    }
    if (signal_sem) {
        sig_sems[0] = signal_sem->handle.semaphore;
        sig_vals[0] = signal_sem->timeline ? signal_value : 0u;
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = sig_sems;
    }

    int use_timeline = (wait_sem && wait_sem->timeline) || (signal_sem && signal_sem->timeline);
    VkTimelineSemaphoreSubmitInfo tssi = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = si.waitSemaphoreCount,
        .pWaitSemaphoreValues = si.waitSemaphoreCount ? wait_vals : NULL,
        .signalSemaphoreValueCount = si.signalSemaphoreCount,
        .pSignalSemaphoreValues = si.signalSemaphoreCount ? sig_vals : NULL,
    };
    if (use_timeline) {
        si.pNext = &tssi;
    }

    vkResetFences(ctx->device, 1, &slot->fence);
    VkResult rc = vkQueueSubmit(ctx->queue, 1, &si, slot->fence);
    if (rc != VK_SUCCESS) {
        if (had_batch) {
            ctx->batch_count = 0u;
            vkResetDescriptorPool(ctx->device, slot->dpool, 0);
            drain_slot_pending_free(ctx, slot);
        }
        set_error("vkQueueSubmit (sync) failed (VkResult=%d)", (int)rc);
        return -5;
    }
    slot->in_flight = 1;
    ctx->inflight_count += 1u;
    ctx->batch_count = 0u;
    ctx->cur_slot = (ctx->cur_slot + 1u) % PAHOE_MAX_INFLIGHT;
    if (wait) {
        return wait_all_inflight(ctx);
    }
    return 0;
}


/* =========================================================================
 * 2D external-memory images (M0: vkinterop handles + GPU copy to/from buffers)
 * ========================================================================= */

static int32_t map_image_format(int32_t format, VkFormat *out_vk, uint32_t *out_texel_bytes, int32_t *out_planes) {
    switch (format) {
        case PAHOE_IMAGE_FORMAT_RGBA8_UNORM:
            *out_vk = VK_FORMAT_R8G8B8A8_UNORM; *out_texel_bytes = 4u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_RGBA8_SRGB:
            *out_vk = VK_FORMAT_R8G8B8A8_SRGB; *out_texel_bytes = 4u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_BGRA8_UNORM:
            *out_vk = VK_FORMAT_B8G8R8A8_UNORM; *out_texel_bytes = 4u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_R8_UNORM:
            *out_vk = VK_FORMAT_R8_UNORM; *out_texel_bytes = 1u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_RG8_UNORM:
            *out_vk = VK_FORMAT_R8G8_UNORM; *out_texel_bytes = 2u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT:
            *out_vk = VK_FORMAT_R16G16B16A16_SFLOAT; *out_texel_bytes = 8u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_R32_SFLOAT:
            *out_vk = VK_FORMAT_R32_SFLOAT; *out_texel_bytes = 4u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT:
            *out_vk = VK_FORMAT_R32G32B32A32_SFLOAT; *out_texel_bytes = 16u; *out_planes = 1; return 0;
        case PAHOE_IMAGE_FORMAT_NV12:
            *out_vk = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; *out_texel_bytes = 0u; *out_planes = 2; return 0;
        default:
            return -1;
    }
}

static int32_t map_image_usage(uint32_t usage, VkImageUsageFlags *out_vk_usage) {
    if (usage == 0u) usage = PAHOE_IMAGE_USAGE_DEFAULT;
    VkImageUsageFlags flags = 0;
    if (usage & PAHOE_IMAGE_USAGE_TRANSFER_SRC) flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (usage & PAHOE_IMAGE_USAGE_TRANSFER_DST) flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & PAHOE_IMAGE_USAGE_SAMPLED) flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (usage & PAHOE_IMAGE_USAGE_STORAGE) flags |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (flags == 0) return -1;
    *out_vk_usage = flags;
    return 0;
}

static int32_t map_image_tiling_vk(int32_t tiling, VkImageTiling *out_vk) {
    switch (tiling) {
        case PAHOE_IMAGE_TILING_LINEAR: *out_vk = VK_IMAGE_TILING_LINEAR; return 0;
        case PAHOE_IMAGE_TILING_OPTIMAL: *out_vk = VK_IMAGE_TILING_OPTIMAL; return 0;
        case PAHOE_IMAGE_TILING_DRM_MODIFIER: *out_vk = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT; return 0;
        default: return -1;
    }
}

static int32_t map_image_tiling_code(VkImageTiling tiling) {
    switch (tiling) {
        case VK_IMAGE_TILING_LINEAR: return PAHOE_IMAGE_TILING_LINEAR;
        case VK_IMAGE_TILING_OPTIMAL: return PAHOE_IMAGE_TILING_OPTIMAL;
        case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: return PAHOE_IMAGE_TILING_DRM_MODIFIER;
        default: return PAHOE_IMAGE_TILING_LINEAR;
    }
}

static uint32_t image_logical_planes(int32_t format) {
    return format == PAHOE_IMAGE_FORMAT_NV12 ? 2u : 1u;
}

static VkImageCreateFlags image_create_flags(int32_t format) {
    /* Multi-planar NV12 plane views need per-plane formats, which Vulkan permits on a
     * multi-planar image only when the image is created with MUTABLE_FORMAT. */
    return format == PAHOE_IMAGE_FORMAT_NV12 ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0u;
}

static uint32_t image_view_formats(
    int32_t format,
    VkFormat *out_formats,
    uint32_t max_formats
) {
    if (format == PAHOE_IMAGE_FORMAT_NV12 && out_formats && max_formats >= 2u) {
        out_formats[0] = VK_FORMAT_R8_UNORM;
        out_formats[1] = VK_FORMAT_R8G8_UNORM;
        return 2u;
    }
    return 0u;
}

static int32_t image_plane_geometry(
    const PahoeImage *img,
    uint32_t plane,
    VkImageAspectFlags *out_aspect,
    uint32_t *out_width,
    uint32_t *out_height,
    uint64_t *out_nbytes
) {
    if (!img || !out_aspect || !out_width || !out_height || !out_nbytes) return -1;
    if (plane >= image_logical_planes(img->format)) return -1;
    if (img->format == PAHOE_IMAGE_FORMAT_NV12) {
        if ((img->width & 1u) != 0u || (img->height & 1u) != 0u) return -1;
        if (plane == 0) {
            *out_aspect = VK_IMAGE_ASPECT_PLANE_0_BIT;
            *out_width = img->width;
            *out_height = img->height;
            *out_nbytes = (uint64_t)img->width * (uint64_t)img->height;
        } else {
            uint32_t pw = img->width / 2u;
            uint32_t ph = img->height / 2u;
            *out_aspect = VK_IMAGE_ASPECT_PLANE_1_BIT;
            *out_width = pw;
            *out_height = ph;
            *out_nbytes = (uint64_t)pw * (uint64_t)ph * 2u;
        }
        return 0;
    }
    VkFormat vkfmt = VK_FORMAT_UNDEFINED;
    uint32_t texel = 0;
    int32_t planes = 0;
    if (plane != 0 || map_image_format(img->format, &vkfmt, &texel, &planes) != 0) return -1;
    *out_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    *out_width = img->width;
    *out_height = img->height;
    *out_nbytes = (uint64_t)img->width * (uint64_t)img->height * (uint64_t)texel;
    return 0;
}

static VkImageAspectFlags image_aspect_for_plane(const PahoeImage *image, uint32_t plane) {
    if (!image) return VK_IMAGE_ASPECT_COLOR_BIT;
    if (image->format == PAHOE_IMAGE_FORMAT_NV12) {
        return plane == 0u ? VK_IMAGE_ASPECT_PLANE_0_BIT : VK_IMAGE_ASPECT_PLANE_1_BIT;
    }
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

static int32_t image_acquire_view(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    int32_t for_storage,
    VkImageView *out_view
) {
    if (!ctx || !image || !out_view) {
        set_error("NULL argument to image view acquisition");
        return -1;
    }
    if (plane >= image->plane_count || plane >= PAHOE_IMAGE_MAX_PLANES) {
        set_error("image plane %u out of range (image has %u plane(s))", plane, image->plane_count);
        return -1;
    }
    if (for_storage && image->format == PAHOE_IMAGE_FORMAT_NV12) {
        set_error("NV12 multi-planar images cannot be bound as storage images; bind plane views as sampled images");
        return -2;
    }
    if (image->plane_views[plane]) {
        *out_view = image->plane_views[plane];
        return 0;
    }
    VkFormat view_format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (image->format == PAHOE_IMAGE_FORMAT_NV12) {
        view_format = plane == 0u ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8G8_UNORM;
        aspect = plane == 0u ? VK_IMAGE_ASPECT_PLANE_0_BIT : VK_IMAGE_ASPECT_PLANE_1_BIT;
    } else {
        VkFormat vkfmt = VK_FORMAT_UNDEFINED;
        uint32_t texel = 0u;
        int32_t fmt_planes = 0;
        if (map_image_format(image->format, &vkfmt, &texel, &fmt_planes) != 0) {
            set_error("unsupported image format %d for descriptor view", image->format);
            return -1;
        }
        view_format = vkfmt;
        aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image->handle.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = view_format,
        .components = {
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    VkImageView view = VK_NULL_HANDLE;
    VkResult rc = vkCreateImageView(ctx->device, &ivci, NULL, &view);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateImageView failed (VkResult=%d) for image format %d plane %u", (int)rc, image->format, plane);
        return -3;
    }
    image->plane_views[plane] = view;
    *out_view = view;
    return 0;
}

static int32_t query_image_candidate(
    const PahoeContext *ctx,
    const PahoeImageDesc *desc,
    VkFormat vk_format,
    VkImageUsageFlags vk_usage,
    int32_t handle_type,
    int32_t tiling,
    uint64_t modifier,
    VkExternalMemoryFeatureFlags required,
    vkinterop_image_info_t *out_info,
    PahoeImageCaps *out_caps,
    char *last_err,
    size_t last_err_size
) {
    VkImageTiling vk_tiling = VK_IMAGE_TILING_LINEAR;
    if (map_image_tiling_vk(tiling, &vk_tiling) != 0) {
        if (last_err && last_err_size) snprintf(last_err, last_err_size, "invalid tiling code %d", tiling);
        return -1;
    }
    uint64_t vk_modifier = 0;
    uint32_t planes = image_logical_planes(desc->format);
    if (tiling == PAHOE_IMAGE_TILING_DRM_MODIFIER) {
        if (modifier == VKINTEROP_DRM_MODIFIER_AUTO || modifier == PAHOE_IMAGE_DRM_MODIFIER_AUTO) {
            VkExternalMemoryFeatureFlags need = required ? required
                : (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
            uint64_t found = 0;
            VkResult fr = vkinterop_find_drm_modifier(
                ctx->vkinterop, vk_format, vk_usage, (vkinterop_handle_type_t)handle_type,
                need, VK_FALSE, &found
            );
            if (fr != VK_SUCCESS) {
                if (last_err && last_err_size) {
                    snprintf(last_err, last_err_size, "%s", vkinterop_last_error());
                }
                return -1;
            }
            modifier = found;
        }
        vk_modifier = modifier;
        uint32_t mod_planes = 0;
        if (vkinterop_query_drm_modifier_planes(ctx->vkinterop, vk_format, vk_modifier, &mod_planes) == VK_SUCCESS) {
            planes = mod_planes;
        }
    } else if (modifier != 0u) {
        if (last_err && last_err_size) {
            snprintf(last_err, last_err_size, "drm_modifier must be 0 unless tiling is DRM_MODIFIER");
        }
        return -1;
    }

    vkinterop_image_info_t info = {
        .width = desc->width,
        .height = desc->height,
        .format = vk_format,
        .usage = vk_usage,
        .tiling = vk_tiling,
        .drm_modifier = vk_modifier,
        .handle_type = (vkinterop_handle_type_t)handle_type,
        .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
        .flags = image_create_flags(desc->format),
        .plane_count = 0,
    };
    info.view_format_count = image_view_formats(
        desc->format, info.view_formats, VKINTEROP_MAX_IMAGE_VIEW_FORMATS);
    VkExternalMemoryFeatureFlags feats = 0;
    VkResult rc = vkinterop_query_image_support(ctx->vkinterop, &info, &feats);
    if (rc != VK_SUCCESS || feats == 0u) {
        if (last_err && last_err_size) {
            snprintf(last_err, last_err_size, "%s", vkinterop_last_error());
        }
        return -1;
    }
    if ((feats & required) != required) {
        if (last_err && last_err_size) {
            snprintf(last_err, last_err_size,
                     "image config format=%d tiling=%d handle=%d supports features=0x%x but required=0x%x",
                     desc->format, tiling, handle_type, (unsigned)feats, (unsigned)required);
        }
        return -1;
    }
    if (out_info) *out_info = info;
    if (out_caps) {
        memset(out_caps, 0, sizeof(*out_caps));
        out_caps->supported = 1;
        out_caps->exportable = (feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ? 1 : 0;
        out_caps->importable = (feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ? 1 : 0;
        out_caps->handle_type = handle_type;
        out_caps->tiling = tiling;
        out_caps->drm_modifier = vk_modifier;
        out_caps->plane_count = planes;
    }
    return 0;
}

static int32_t select_image_config(
    const PahoeContext *ctx,
    const PahoeImageDesc *desc,
    VkExternalMemoryFeatureFlags required,
    vkinterop_image_info_t *out_info,
    PahoeImageCaps *out_caps
) {
    if (!ctx || !desc || !out_info || !out_caps) {
        set_error("NULL argument to image configuration resolver");
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    memset(out_caps, 0, sizeof(*out_caps));
    if (!ctx->vkinterop || !ctx->ext_caps.has_vkinterop || !ctx->ext_caps.external_memory_fd) {
        set_error("external Vulkan images require VK_KHR_external_memory_fd / vkinterop");
        return -2;
    }
    if (desc->width == 0u || desc->height == 0u) {
        set_error("image width and height must be > 0");
        return -1;
    }
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t texel_bytes = 0;
    int32_t format_planes = 0;
    if (map_image_format(desc->format, &vk_format, &texel_bytes, &format_planes) != 0) {
        set_error("unsupported PahoeImageFormat %d", desc->format);
        return -1;
    }
    (void)texel_bytes;
    if (desc->format == PAHOE_IMAGE_FORMAT_NV12 && ((desc->width & 1u) != 0u || (desc->height & 1u) != 0u)) {
        set_error("NV12 image width and height must be even (got %ux%u)", desc->width, desc->height);
        return -1;
    }
    VkImageUsageFlags vk_usage = 0;
    if (map_image_usage(desc->usage, &vk_usage) != 0) {
        set_error("invalid image usage bits 0x%x", desc->usage);
        return -1;
    }
    if (desc->tiling != PAHOE_IMAGE_TILING_AUTO &&
        desc->tiling != PAHOE_IMAGE_TILING_LINEAR &&
        desc->tiling != PAHOE_IMAGE_TILING_OPTIMAL &&
        desc->tiling != PAHOE_IMAGE_TILING_DRM_MODIFIER) {
        set_error("invalid image tiling %d", desc->tiling);
        return -1;
    }
    if (desc->handle_type >= 0 &&
        desc->handle_type != PAHOE_EXT_HANDLE_DMA_BUF &&
        desc->handle_type != PAHOE_EXT_HANDLE_OPAQUE_FD) {
        set_error("invalid image handle type %d (expected 0=dma_buf, 1=opaque_fd, or -1=auto)", desc->handle_type);
        return -1;
    }
    if (desc->tiling != PAHOE_IMAGE_TILING_DRM_MODIFIER && desc->drm_modifier != 0u) {
        set_error("drm_modifier must be 0 unless tiling is DRM_MODIFIER (got tiling=%d modifier=0x%llx)",
                  desc->tiling, (unsigned long long)desc->drm_modifier);
        return -1;
    }

    int32_t handles[2];
    int nhandles = 0;
    if (desc->handle_type >= 0) {
        handles[nhandles++] = desc->handle_type;
    } else {
        if (ctx->ext_caps.external_memory_dma_buf) handles[nhandles++] = PAHOE_EXT_HANDLE_DMA_BUF;
        handles[nhandles++] = PAHOE_EXT_HANDLE_OPAQUE_FD;
    }

    char last_err[256] = "";
    for (int hi = 0; hi < nhandles; ++hi) {
        int32_t ht = handles[hi];
        if (desc->tiling == PAHOE_IMAGE_TILING_AUTO) {
            if (ht == PAHOE_EXT_HANDLE_DMA_BUF && ctx->ext_caps.image_drm_format_modifier) {
                if (query_image_candidate(ctx, desc, vk_format, vk_usage, ht,
                                          PAHOE_IMAGE_TILING_DRM_MODIFIER, PAHOE_IMAGE_DRM_MODIFIER_AUTO,
                                          required, out_info, out_caps, last_err, sizeof(last_err)) == 0) {
                    return 0;
                }
            }
            if (query_image_candidate(ctx, desc, vk_format, vk_usage, ht,
                                      PAHOE_IMAGE_TILING_LINEAR, 0u,
                                      required, out_info, out_caps, last_err, sizeof(last_err)) == 0) {
                return 0;
            }
            if (query_image_candidate(ctx, desc, vk_format, vk_usage, ht,
                                      PAHOE_IMAGE_TILING_OPTIMAL, 0u,
                                      required, out_info, out_caps, last_err, sizeof(last_err)) == 0) {
                return 0;
            }
        } else {
            uint64_t modifier = desc->tiling == PAHOE_IMAGE_TILING_DRM_MODIFIER
                ? (desc->drm_modifier == 0u ? 0u : desc->drm_modifier)
                : 0u;
            if (query_image_candidate(ctx, desc, vk_format, vk_usage, ht, desc->tiling, modifier,
                                      required, out_info, out_caps, last_err, sizeof(last_err)) == 0) {
                return 0;
            }
        }
    }
    set_error("no supported external image configuration for format=%d %ux%u: %s",
              desc->format, desc->width, desc->height, last_err[0] ? last_err : "no candidate matched");
    return -3;
}

int32_t pahoe_image_query_support(const PahoeContext *ctx, const PahoeImageDesc *desc, PahoeImageCaps *out_caps) {
    if (!ctx || !desc || !out_caps) {
        set_error("NULL argument to pahoe_image_query_support");
        return -1;
    }
    vkinterop_image_info_t info;
    VkExternalMemoryFeatureFlags required =
        VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    int32_t rc = select_image_config(ctx, desc, required, &info, out_caps);
    if (rc != 0) {
        memset(out_caps, 0, sizeof(*out_caps));
        return rc;
    }
    return 0;
}

PahoeImage *pahoe_image_create(PahoeContext *ctx, const PahoeImageDesc *desc) {
    if (!ctx || !desc) {
        set_error("NULL argument to pahoe_image_create");
        return NULL;
    }
    vkinterop_image_info_t info;
    PahoeImageCaps caps;
    if (select_image_config(ctx, desc, VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT, &info, &caps) != 0) {
        return NULL;
    }
    vkinterop_image_t vkimg = {0};
    int fd = -1;
    VkResult rc = vkinterop_export_image(ctx->vkinterop, &info, &vkimg, &fd);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_export_image failed (%d): %s", (int)rc, vkinterop_last_error());
        return NULL;
    }
    PahoeImage *img = (PahoeImage *)calloc(1, sizeof(PahoeImage));
    if (!img) {
        if (fd >= 0) close(fd);
        vkinterop_image_destroy(ctx->vkinterop, &vkimg);
        set_error("out of host memory");
        return NULL;
    }
    img->handle = vkimg;
    img->width = desc->width;
    img->height = desc->height;
    img->format = desc->format;
    img->usage = desc->usage == 0u ? PAHOE_IMAGE_USAGE_DEFAULT : desc->usage;
    img->tiling = caps.tiling;
    img->handle_type = caps.handle_type;
    img->export_fd = fd;
    img->plane_count = image_logical_planes(desc->format);
    for (uint32_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
        img->plane_layout_state[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        img->plane_layouts[i].offset = 0u;
        img->plane_layouts[i].size = 0u;
        img->plane_layouts[i].row_pitch = 0u;
    }
    uint32_t nvkplanes = vkimg.plane_count <= PAHOE_IMAGE_MAX_PLANES ? vkimg.plane_count : 0u;
    img->memory_plane_count = nvkplanes;
    for (uint32_t i = 0; i < nvkplanes; ++i) {
        img->plane_layouts[i].offset = vkimg.plane_layouts[i].offset;
        img->plane_layouts[i].size = vkimg.plane_layouts[i].size;
        img->plane_layouts[i].row_pitch = vkimg.plane_layouts[i].row_pitch;
    }
    return img;
}

void pahoe_image_destroy(PahoeContext *ctx, PahoeImage *image) {
    if (!ctx || !image) return;
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        pahoe_flush(ctx);
    }
    for (uint32_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
        if (image->plane_views[i]) {
            vkDestroyImageView(ctx->device, image->plane_views[i], NULL);
            image->plane_views[i] = VK_NULL_HANDLE;
        }
    }
    if (ctx->vkinterop) {
        vkinterop_image_destroy(ctx->vkinterop, &image->handle);
    }
    if (image->export_fd >= 0) close(image->export_fd);
    free(image);
}

int32_t pahoe_image_export(
    PahoeContext *ctx,
    PahoeImage *image,
    int32_t handle_type,
    PahoeExternalImageDesc *out_desc
) {
    if (!ctx || !image || !out_desc) {
        set_error("NULL argument to pahoe_image_export");
        return -1;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->fd = -1;
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    if (handle_type < 0) handle_type = image->handle_type;
    if (handle_type != image->handle_type) {
        set_error("image was created/imported with handle type %d; cannot export as %d",
                  image->handle_type, handle_type);
        return -1;
    }
    if (image->export_fd < 0) {
        set_error("image has no retained exportable fd");
        return -2;
    }
    int dup_fd = fcntl(image->export_fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0) {
        set_error("fcntl(F_DUPFD_CLOEXEC) failed: %s", strerror(errno));
        return -3;
    }
    out_desc->fd = dup_fd;
    out_desc->handle_type = image->handle_type;
    out_desc->format = image->format;
    out_desc->tiling = image->tiling;
    out_desc->width = image->width;
    out_desc->height = image->height;
    out_desc->usage = image->usage;
    out_desc->plane_count = image->memory_plane_count;
    out_desc->drm_modifier = image->handle.drm_modifier;
    out_desc->allocation_size = image->handle.allocation_size;
    for (uint32_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
        out_desc->plane_layouts[i] = image->plane_layouts[i];
    }
    memcpy(out_desc->device_uuid, ctx->device_uuid, sizeof(ctx->device_uuid));
    return 0;
}

PahoeImage *pahoe_image_import(PahoeContext *ctx, const PahoeExternalImageDesc *desc) {
    if (!ctx || !desc) {
        set_error("NULL argument to pahoe_image_import");
        return NULL;
    }
    if (desc->fd < 0) {
        set_error("image import fd must be non-negative (got %d)", desc->fd);
        return NULL;
    }
    if (!ctx->vkinterop || !ctx->ext_caps.has_vkinterop || !ctx->ext_caps.external_memory_fd) {
        set_error("external Vulkan image import requires VK_KHR_external_memory_fd / vkinterop");
        return NULL;
    }
    if (desc->width == 0u || desc->height == 0u) {
        set_error("image width and height must be > 0");
        return NULL;
    }
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t texel_bytes = 0;
    int32_t format_planes = 0;
    if (map_image_format(desc->format, &vk_format, &texel_bytes, &format_planes) != 0) {
        set_error("unsupported PahoeImageFormat %d", desc->format);
        return NULL;
    }
    (void)texel_bytes;
    if (desc->format == PAHOE_IMAGE_FORMAT_NV12 && ((desc->width & 1u) != 0u || (desc->height & 1u) != 0u)) {
        set_error("NV12 image width and height must be even (got %ux%u)", desc->width, desc->height);
        return NULL;
    }
    VkImageUsageFlags vk_usage = 0;
    if (map_image_usage(desc->usage, &vk_usage) != 0) {
        set_error("invalid image usage bits 0x%x", desc->usage);
        return NULL;
    }
    int32_t tiling = desc->tiling;
    if (tiling == PAHOE_IMAGE_TILING_AUTO || tiling < 0 || tiling > PAHOE_IMAGE_TILING_DRM_MODIFIER) {
        set_error("image import requires explicit tiling (linear, optimal, or drm_modifier)");
        return NULL;
    }
    VkImageTiling vk_tiling = VK_IMAGE_TILING_LINEAR;
    if (map_image_tiling_vk(tiling, &vk_tiling) != 0) {
        set_error("invalid image tiling %d", tiling);
        return NULL;
    }
    int32_t handle_type = desc->handle_type;
    if (handle_type < 0) {
        if (ctx->ext_caps.external_memory_dma_buf) {
            handle_type = PAHOE_EXT_HANDLE_DMA_BUF;
        } else {
            handle_type = PAHOE_EXT_HANDLE_OPAQUE_FD;
        }
    }
    if (handle_type != PAHOE_EXT_HANDLE_DMA_BUF && handle_type != PAHOE_EXT_HANDLE_OPAQUE_FD) {
        set_error("invalid image handle type %d", handle_type);
        return NULL;
    }
    if (tiling == PAHOE_IMAGE_TILING_DRM_MODIFIER && desc->drm_modifier == PAHOE_IMAGE_DRM_MODIFIER_AUTO) {
        set_error("image import requires an explicit DRM modifier (not AUTO)");
        return NULL;
    }
    if (tiling != PAHOE_IMAGE_TILING_DRM_MODIFIER && desc->drm_modifier != 0u) {
        set_error("drm_modifier must be 0 unless tiling is DRM_MODIFIER");
        return NULL;
    }
    if (desc->plane_count > PAHOE_IMAGE_MAX_PLANES) {
        set_error("plane_count %u exceeds max %u", desc->plane_count, PAHOE_IMAGE_MAX_PLANES);
        return NULL;
    }
    /* vkinterop derives linear/optimal subresource layouts itself and rejects explicit
     * plane layouts for those tilings. Export descriptors carry memory-plane layouts for
     * linear images too, so only forward them for DRM format-modifier imports. */
    uint32_t import_plane_count =
        vk_tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ? desc->plane_count : 0u;
    vkinterop_image_info_t info = {
        .width = desc->width,
        .height = desc->height,
        .format = vk_format,
        .usage = vk_usage,
        .tiling = vk_tiling,
        .drm_modifier = desc->drm_modifier,
        .handle_type = (vkinterop_handle_type_t)handle_type,
        .memory_type_index = VKINTEROP_INVALID_MEMORY_TYPE,
        .flags = image_create_flags(desc->format),
        .plane_count = import_plane_count,
    };
    info.view_format_count = image_view_formats(
        desc->format, info.view_formats, VKINTEROP_MAX_IMAGE_VIEW_FORMATS);
    for (uint32_t i = 0; i < import_plane_count && i < PAHOE_IMAGE_MAX_PLANES; ++i) {
        info.plane_layouts[i].offset = (VkDeviceSize)desc->plane_layouts[i].offset;
        info.plane_layouts[i].size = (VkDeviceSize)desc->plane_layouts[i].size;
        info.plane_layouts[i].row_pitch = (VkDeviceSize)desc->plane_layouts[i].row_pitch;
    }
    vkinterop_image_t vkimg = {0};
    VkResult rc = vkinterop_import_image(ctx->vkinterop, &info, desc->fd, &vkimg);
    if (rc != VK_SUCCESS) {
        set_error("vkinterop_import_image failed (%d): %s", (int)rc, vkinterop_last_error());
        return NULL;
    }
    PahoeImage *img = (PahoeImage *)calloc(1, sizeof(PahoeImage));
    if (!img) {
        vkinterop_image_destroy(ctx->vkinterop, &vkimg);
        set_error("out of host memory");
        return NULL;
    }
    img->handle = vkimg;
    img->width = desc->width;
    img->height = desc->height;
    img->format = desc->format;
    img->usage = desc->usage == 0u ? PAHOE_IMAGE_USAGE_DEFAULT : desc->usage;
    img->tiling = tiling;
    img->handle_type = handle_type;
    img->plane_count = image_logical_planes(desc->format);
    img->export_fd = fcntl(desc->fd, F_DUPFD_CLOEXEC, 0);
    for (uint32_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
        /* Imported memory may already hold producer data: treat the initial layout as
         * GENERAL (preserve contents) and only acquire it on first use, never as UNDEFINED. */
        img->plane_layout_state[i] = VK_IMAGE_LAYOUT_GENERAL;
        img->plane_layouts[i].offset = 0u;
        img->plane_layouts[i].size = 0u;
        img->plane_layouts[i].row_pitch = 0u;
    }
    uint32_t nvkplanes = vkimg.plane_count <= PAHOE_IMAGE_MAX_PLANES ? vkimg.plane_count : 0u;
    img->memory_plane_count = nvkplanes;
    for (uint32_t i = 0; i < nvkplanes; ++i) {
        img->plane_layouts[i].offset = vkimg.plane_layouts[i].offset;
        img->plane_layouts[i].size = vkimg.plane_layouts[i].size;
        img->plane_layouts[i].row_pitch = vkimg.plane_layouts[i].row_pitch;
    }
    return img;
}

int32_t pahoe_image_plane_count(const PahoeImage *image) {
    return image ? (int32_t)image->plane_count : 0;
}

uint64_t pahoe_image_plane_nbytes(const PahoeImage *image, uint32_t plane) {
    VkImageAspectFlags aspect = 0;
    uint32_t w = 0, h = 0;
    uint64_t nbytes = 0;
    if (image_plane_geometry(image, plane, &aspect, &w, &h, &nbytes) != 0) return 0u;
    return nbytes;
}

int32_t pahoe_image_plane_layout(const PahoeImage *image, uint32_t plane, PahoeImagePlaneLayout *out_layout) {
    if (!image || !out_layout || plane >= image->memory_plane_count || plane >= PAHOE_IMAGE_MAX_PLANES) {
        return -1;
    }
    *out_layout = image->plane_layouts[plane];
    return 0;
}

uint64_t pahoe_image_allocation_size(const PahoeImage *image) {
    return image ? (uint64_t)image->handle.allocation_size : 0u;
}

int32_t pahoe_image_width(const PahoeImage *image) { return image ? (int32_t)image->width : -1; }
int32_t pahoe_image_height(const PahoeImage *image) { return image ? (int32_t)image->height : -1; }
int32_t pahoe_image_format(const PahoeImage *image) { return image ? image->format : -1; }
int32_t pahoe_image_tiling(const PahoeImage *image) { return image ? image->tiling : -1; }
int32_t pahoe_image_handle_type(const PahoeImage *image) { return image ? image->handle_type : -1; }
uint32_t pahoe_image_usage(const PahoeImage *image) { return image ? image->usage : 0u; }
uint64_t pahoe_image_drm_modifier(const PahoeImage *image) { return image ? (uint64_t)image->handle.drm_modifier : 0u; }

static uint32_t image_plane_block_bytes(const PahoeImage *image, uint32_t plane) {
    if (!image) return 1u;
    if (image->format == PAHOE_IMAGE_FORMAT_NV12) {
        return plane == 0u ? 1u : 2u;
    }
    VkFormat vkfmt = VK_FORMAT_UNDEFINED;
    uint32_t texel = 1u;
    int32_t fmt_planes = 0;
    if (map_image_format(image->format, &vkfmt, &texel, &fmt_planes) != 0 || texel == 0u) {
        return 1u;
    }
    return texel;
}

static int32_t image_copy_impl(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    PahoeBuffer *buffer,
    uint64_t buffer_offset,
    int32_t to_buffer
) {
    if (!ctx || !image || !buffer) {
        set_error("NULL argument to image copy");
        return -1;
    }
    if (!buffer->buffer) {
        set_error("image copy buffer is destroyed");
        return -1;
    }
    VkImageAspectFlags aspect = 0;
    uint32_t pw = 0, ph = 0;
    uint64_t nbytes = 0;
    if (image_plane_geometry(image, plane, &aspect, &pw, &ph, &nbytes) != 0) {
        set_error("invalid plane %u for image format %d (%ux%u)", plane, image->format, image->width, image->height);
        return -1;
    }
    if ((to_buffer && (image->usage & PAHOE_IMAGE_USAGE_TRANSFER_SRC) == 0u) ||
        (!to_buffer && (image->usage & PAHOE_IMAGE_USAGE_TRANSFER_DST) == 0u)) {
        set_error("image missing %s usage for copy", to_buffer ? "transfer_src" : "transfer_dst");
        return -1;
    }
    uint32_t block_bytes = image_plane_block_bytes(image, plane);
    if ((buffer_offset % (uint64_t)block_bytes) != 0u) {
        set_error("buffer_offset %llu must be a multiple of %u bytes for plane %u of format %d",
                  (unsigned long long)buffer_offset, block_bytes, plane, image->format);
        return -3;
    }
    if (buffer_offset > UINT64_MAX - nbytes || buffer->size < buffer_offset + nbytes) {
        set_error("buffer too small for image plane: need %llu bytes at offset %llu, buffer has %llu",
                  (unsigned long long)nbytes, (unsigned long long)buffer_offset,
                  (unsigned long long)buffer->size);
        return -2;
    }
    if (ctx->batch_count > 0u || ctx->inflight_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    PahoeSubmitSlot *slot = &ctx->slots[ctx->cur_slot];
    if (slot->in_flight) {
        int32_t wrc = wait_slot(ctx, ctx->cur_slot);
        if (wrc != 0) return wrc;
    }
    vkResetCommandBuffer(slot->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult rc = vkBeginCommandBuffer(slot->cmd_buf, &cbbi);
    if (rc != VK_SUCCESS) {
        set_error("image copy vkBeginCommandBuffer failed (VkResult=%d)", (int)rc);
        return -3;
    }
    VkImageLayout old_layout = image->plane_layout_state[plane];
    VkPipelineStageFlags src_stage;
    VkAccessFlags src_access;
    if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        src_access = 0u;
    } else if (!image->plane_touched[plane]) {
        /* First use of imported memory: acquire producer writes without discarding contents. */
        src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        src_access = VK_ACCESS_MEMORY_WRITE_BIT;
    } else {
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        src_access = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = to_buffer ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = old_layout,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image->handle.image,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(slot->cmd_buf, src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
    if (!to_buffer) {
        VkMemoryBarrier host_barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        vkCmdPipelineBarrier(slot->cmd_buf, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &host_barrier, 0, NULL, 0, NULL);
    }
    VkBufferMemoryBarrier buf_barrier = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = to_buffer ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = buffer->buffer,
        .offset = 0u,
        .size = VK_WHOLE_SIZE,
    };
    vkCmdPipelineBarrier(slot->cmd_buf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &buf_barrier, 0, NULL);
    VkBufferImageCopy region = {
        .bufferOffset = (VkDeviceSize)buffer_offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {
            .aspectMask = aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {pw, ph, 1},
    };
    if (to_buffer) {
        vkCmdCopyImageToBuffer(slot->cmd_buf, image->handle.image, VK_IMAGE_LAYOUT_GENERAL,
                               buffer->buffer, 1, &region);
        VkMemoryBarrier host_barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(slot->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_barrier, 0, NULL, 0, NULL);
    } else {
        vkCmdCopyBufferToImage(slot->cmd_buf, buffer->buffer, image->handle.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    }
    rc = vkEndCommandBuffer(slot->cmd_buf);
    if (rc != VK_SUCCESS) {
        set_error("image copy vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
        return -4;
    }
    vkResetFences(ctx->device, 1, &slot->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &slot->cmd_buf,
    };
    rc = vkQueueSubmit(ctx->queue, 1, &si, slot->fence);
    if (rc != VK_SUCCESS) {
        set_error("image copy vkQueueSubmit failed (VkResult=%d)", (int)rc);
        return -5;
    }
    rc = vkWaitForFences(ctx->device, 1, &slot->fence, VK_TRUE, UINT64_MAX);
    if (rc != VK_SUCCESS) {
        set_error("image copy vkWaitForFences failed (VkResult=%d)", (int)rc);
        return -6;
    }
    image->plane_layout_state[plane] = VK_IMAGE_LAYOUT_GENERAL;
    image->plane_touched[plane] = 1u;
    return 0;
}

int32_t pahoe_image_copy_to_buffer(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    PahoeBuffer *buffer,
    uint64_t buffer_offset
) {
    return image_copy_impl(ctx, image, plane, buffer, buffer_offset, 1);
}

int32_t pahoe_image_copy_from_buffer(
    PahoeContext *ctx,
    PahoeImage *image,
    uint32_t plane,
    const PahoeBuffer *buffer,
    uint64_t buffer_offset
) {
    return image_copy_impl(ctx, image, plane, (PahoeBuffer *)buffer, buffer_offset, 0);
}

static void dlpack_manager_free(PahoeDLPackManager *mgr) {
    if (!mgr) return;
    if (mgr->handle.fd >= 0) {
        close(mgr->handle.fd);
        mgr->handle.fd = -1;
    }
    if (mgr->handle.semaphore_fd >= 0) {
        close(mgr->handle.semaphore_fd);
        mgr->handle.semaphore_fd = -1;
    }
    free(mgr);
}

static void dlpack_versioned_deleter(PahoeDLManagedTensorVersioned *self) {
    if (!self) return;
    dlpack_manager_free((PahoeDLPackManager *)self->manager_ctx);
}

static void dlpack_legacy_deleter(PahoeDLManagedTensor *self) {
    if (!self) return;
    dlpack_manager_free((PahoeDLPackManager *)self->manager_ctx);
}

void pahoe_dlpack_set_capsule_api(void *pycapsule_get_name, void *pycapsule_get_pointer) {
    g_pycapsule_get_name = (PahoePyCapsuleGetNameFn)pycapsule_get_name;
    g_pycapsule_get_pointer = (PahoePyCapsuleGetPointerFn)pycapsule_get_pointer;
}

void pahoe_dlpack_release(void *dl_managed_ptr, int32_t versioned) {
    if (!dl_managed_ptr) return;
    if (versioned) {
        PahoeDLManagedTensorVersioned *m = (PahoeDLManagedTensorVersioned *)dl_managed_ptr;
        if (m->deleter) m->deleter(m);
    } else {
        PahoeDLManagedTensor *m = (PahoeDLManagedTensor *)dl_managed_ptr;
        if (m->deleter) m->deleter(m);
    }
}

static void pahoe_dlpack_capsule_destructor(void *capsule) {
    if (!capsule || !g_pycapsule_get_name || !g_pycapsule_get_pointer) return;
    const char *name = g_pycapsule_get_name(capsule);
    if (!name) return;
    if (strcmp(name, "dltensor_versioned") == 0) {
        void *ptr = g_pycapsule_get_pointer(capsule, "dltensor_versioned");
        pahoe_dlpack_release(ptr, 1);
    } else if (strcmp(name, "dltensor") == 0) {
        void *ptr = g_pycapsule_get_pointer(capsule, "dltensor");
        pahoe_dlpack_release(ptr, 0);
    }
}

void *pahoe_dlpack_capsule_destructor_ptr(void) {
    return (void *)&pahoe_dlpack_capsule_destructor;
}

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
) {
    if (!ctx || !buf) {
        set_error("NULL context or buffer");
        return NULL;
    }
    if (ndim < 0 || ndim > PAHOE_DLPACK_MAX_NDIM) {
        set_error("ndim %d out of range [0, %d]", ndim, PAHOE_DLPACK_MAX_NDIM);
        return NULL;
    }
    if (ndim > 0 && (!shape || !strides)) {
        set_error("shape and strides must be non-NULL for ndim > 0");
        return NULL;
    }
    PahoeExternalBufferDesc desc = {0};
    desc.fd = -1;
    if (pahoe_buf_export_external(ctx, buf, handle_type, force_copy, &desc) != 0) {
        return NULL;
    }
    PahoeDLPackManager *mgr = (PahoeDLPackManager *)calloc(1, sizeof(PahoeDLPackManager));
    if (!mgr) {
        if (desc.fd >= 0) close(desc.fd);
        set_error("out of host memory");
        return NULL;
    }
    mgr->handle.magic = PAHOE_VULKAN_DLPACK_MAGIC;
    mgr->handle.version = PAHOE_VULKAN_DLPACK_HANDLE_VERSION;
    mgr->handle.struct_size = (uint32_t)sizeof(PahoeVulkanDLPackHandle);
    mgr->handle.fd = desc.fd;
    mgr->handle.handle_type = desc.handle_type;
    mgr->handle.dedicated_allocation = desc.dedicated_allocation;
    mgr->handle.semaphore_fd = -1;
    mgr->handle.size = desc.size;
    mgr->handle.allocation_size = desc.allocation_size;
    mgr->handle.semaphore_value = 0u;
    mgr->handle.semaphore_timeline = 0;
    mgr->handle.reserved = 0;
    memcpy(mgr->handle.device_uuid, desc.device_uuid, sizeof(mgr->handle.device_uuid));

    for (int32_t i = 0; i < ndim; ++i) {
        mgr->shape[i] = shape[i];
        mgr->strides[i] = strides[i];
    }

    PahoeDLTensor *t = NULL;
    if (versioned) {
        mgr->box.versioned.version.major = PAHOE_DLPACK_MAJOR_VERSION;
        mgr->box.versioned.version.minor = PAHOE_DLPACK_MINOR_VERSION;
        mgr->box.versioned.manager_ctx = mgr;
        mgr->box.versioned.deleter = dlpack_versioned_deleter;
        mgr->box.versioned.flags = desc.is_copied ? PAHOE_DLPACK_FLAG_IS_COPIED : 0u;
        t = &mgr->box.versioned.dl_tensor;
    } else {
        mgr->box.legacy.manager_ctx = mgr;
        mgr->box.legacy.deleter = dlpack_legacy_deleter;
        t = &mgr->box.legacy.dl_tensor;
    }
    t->data = &mgr->handle;
    t->device.device_type = PAHOE_DLPACK_DEVICE_VULKAN;
    t->device.device_id = ctx->device_index;
    t->ndim = ndim;
    t->dtype.code = dtype_code;
    t->dtype.bits = dtype_bits;
    t->dtype.lanes = dtype_lanes;
    t->shape = ndim > 0 ? mgr->shape : NULL;
    t->strides = ndim > 0 ? mgr->strides : NULL;
    t->byte_offset = 0u;
    return versioned ? (void *)&mgr->box.versioned : (void *)&mgr->box.legacy;
}

PahoeBuffer *pahoe_buf_import_vulkan_dlpack(
    PahoeContext *ctx,
    void *dl_managed_ptr,
    int32_t versioned,
    PahoeDLPackImportMeta *out_meta
) {
    if (!ctx || !dl_managed_ptr || !out_meta) {
        set_error("NULL argument passed to pahoe_buf_import_vulkan_dlpack");
        return NULL;
    }
    memset(out_meta, 0, sizeof(*out_meta));

    const PahoeDLTensor *t = NULL;
    uint64_t flags = 0u;
    if (versioned) {
        const PahoeDLManagedTensorVersioned *m = (const PahoeDLManagedTensorVersioned *)dl_managed_ptr;
        if (m->version.major != PAHOE_DLPACK_MAJOR_VERSION) {
            set_error("unsupported DLPack major version %u (expected %u)", m->version.major, PAHOE_DLPACK_MAJOR_VERSION);
            return NULL;
        }
        flags = m->flags;
        t = &m->dl_tensor;
    } else {
        const PahoeDLManagedTensor *m = (const PahoeDLManagedTensor *)dl_managed_ptr;
        t = &m->dl_tensor;
    }
    if (t->device.device_type != PAHOE_DLPACK_DEVICE_VULKAN) {
        set_error("expected kDLVulkan (device_type=7), got device_type=%d", t->device.device_type);
        return NULL;
    }
    if (t->ndim < 0 || t->ndim > PAHOE_DLPACK_MAX_NDIM) {
        set_error("DLPack ndim %d out of range [0, %d]", t->ndim, PAHOE_DLPACK_MAX_NDIM);
        return NULL;
    }
    if (t->byte_offset != 0u) {
        set_error("non-zero DLPack byte_offset (%llu) is not supported for Vulkan import",
                  (unsigned long long)t->byte_offset);
        return NULL;
    }
    if (t->dtype.lanes != 1u || t->dtype.bits == 0u || (t->dtype.bits % 8u) != 0u) {
        set_error("unsupported DLPack dtype (code=%u bits=%u lanes=%u)",
                  t->dtype.code, t->dtype.bits, t->dtype.lanes);
        return NULL;
    }
    if (!t->data) {
        set_error("DLPack tensor data pointer is NULL");
        return NULL;
    }

    uint64_t elem_bytes = (uint64_t)(t->dtype.bits / 8u);
    uint64_t numel = 1u;
    if (t->ndim > 0) {
        if (!t->shape) {
            set_error("DLPack shape pointer is NULL for ndim=%d", t->ndim);
            return NULL;
        }
        for (int32_t i = 0; i < t->ndim; ++i) {
            if (t->shape[i] < 0) {
                set_error("DLPack shape[%d]=%lld is negative", i, (long long)t->shape[i]);
                return NULL;
            }
            uint64_t dim = (uint64_t)t->shape[i];
            if (dim > 0 && numel > UINT64_MAX / dim) {
                set_error("DLPack tensor element count overflows uint64");
                return NULL;
            }
            numel *= dim;
        }
        if (t->strides && numel > 0) {
            int64_t expected_stride = 1;
            for (int32_t i = t->ndim - 1; i >= 0; --i) {
                if (t->shape[i] > 1 && t->strides[i] != expected_stride) {
                    set_error("non-contiguous DLPack stride[%d]=%lld (expected %lld)",
                              i, (long long)t->strides[i], (long long)expected_stride);
                    return NULL;
                }
                expected_stride *= t->shape[i];
            }
        }
    }
    if (numel > UINT64_MAX / elem_bytes) {
        set_error("DLPack tensor byte size overflows uint64");
        return NULL;
    }
    uint64_t expected_bytes = numel * elem_bytes;

    const PahoeVulkanDLPackHandle *h = (const PahoeVulkanDLPackHandle *)t->data;
    if (h->magic != PAHOE_VULKAN_DLPACK_MAGIC ||
        h->version != PAHOE_VULKAN_DLPACK_HANDLE_VERSION ||
        h->struct_size < sizeof(PahoeVulkanDLPackHandle)) {
        set_error("invalid or incompatible kDLVulkan external handle payload (magic=0x%llx version=%u)",
                  (unsigned long long)h->magic, h->version);
        return NULL;
    }
    if (h->fd < 0) {
        set_error("kDLVulkan external handle contains invalid fd=%d", h->fd);
        return NULL;
    }
    if (memcmp(h->device_uuid, ctx->device_uuid, sizeof(ctx->device_uuid)) != 0) {
        set_error("kDLVulkan tensor deviceUUID does not match target Vulkan device");
        return NULL;
    }
    if (h->size < expected_bytes) {
        set_error("kDLVulkan handle size %llu is smaller than tensor bytes %llu",
                  (unsigned long long)h->size, (unsigned long long)expected_bytes);
        return NULL;
    }

    PahoeBuffer *buf = pahoe_buf_import_external(ctx, h->fd, h->size, h->handle_type);
    if (!buf) {
        return NULL;
    }
    out_meta->ndim = t->ndim;
    out_meta->device_id = t->device.device_id;
    out_meta->dtype_code = t->dtype.code;
    out_meta->dtype_bits = t->dtype.bits;
    out_meta->dtype_lanes = t->dtype.lanes;
    out_meta->handle_type = h->handle_type;
    out_meta->dedicated_allocation = h->dedicated_allocation;
    out_meta->flags = flags;
    out_meta->size = h->size;
    out_meta->allocation_size = h->allocation_size;
    memcpy(out_meta->device_uuid, h->device_uuid, sizeof(out_meta->device_uuid));
    for (int32_t i = 0; i < t->ndim; ++i) {
        out_meta->shape[i] = t->shape[i];
        out_meta->strides[i] = t->strides ? t->strides[i] : 0;
    }
    return buf;
}
