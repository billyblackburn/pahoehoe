/*
 * pahoe_runtime.c — Slim C11 Vulkan 1.2+ compute runtime for Slang SPIR-V.
 *
 * Features:
 *   - Deferred command-buffer batching (auto-flushes on download/upload/sync or
 *     after PAHOE_MAX_BATCH_DISPATCHES, inserting compute-to-compute barriers).
 *   - Size-bucketed HOST_VISIBLE|HOST_COHERENT storage buffer pool so temporary
 *     pahoe.Array allocations reuse pre-mapped VkBuffers in O(1).
 */
#include "pahoe_runtime.h"
#include "pahoe_bindings.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define PAHOE_MAX_BATCH_DISPATCHES 256u
#define PAHOE_POOL_BUCKETS 32u
#define PAHOE_POOL_MAX_PER_BUCKET 16u
#define PAHOE_POOL_MAX_TOTAL_BYTES (256ULL * 1024ULL * 1024ULL)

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
    uint64_t size;       /* logical requested size */
    uint64_t capacity;   /* power-of-two backing allocation size */
    uint32_t bucket;
    int32_t is_device_local; /* 1 = discrete VRAM (uses staging copy), 0 = host-mapped */
    void *mapped;
    struct PahoeBuffer *next;
};

struct PahoeContext {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
    VkDescriptorPool batch_dpool;
    uint32_t batch_count;
    int32_t force_staging;
    int32_t validation_enabled;
    int32_t has_float64;
    int32_t has_int64;
    int32_t has_memory_budget;
    int32_t primary_heap;
    uint64_t heap_total_bytes;
    uint32_t subgroup_size;
    char driver_name[128];
    char driver_info[128];
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;

    /* Reusable host-visible staging buffer for discrete DEVICE_LOCAL transfers */
    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    uint64_t staging_cap;
    void *staging_mapped;

    /* Power-of-two buffer freelist + deferred-free list during active batches */
    PahoeBuffer *pool_heads[PAHOE_POOL_BUCKETS];
    uint32_t pool_counts[PAHOE_POOL_BUCKETS];
    uint64_t pool_total_bytes;
    PahoeBuffer *pending_free;
    uint64_t pending_free_bytes;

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
};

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

static void drain_pending_free(PahoeContext *ctx) {
    PahoeBuffer *cur = ctx->pending_free;
    ctx->pending_free = NULL;
    while (cur) {
        PahoeBuffer *next = cur->next;
        cur->next = NULL;
        uint64_t cap = cur->capacity;
        ctx->pending_free_bytes = (ctx->pending_free_bytes >= cap) ? (ctx->pending_free_bytes - cap) : 0u;
        buf_recycle(ctx, cur);
        cur = next;
    }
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
        0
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

static int32_t copy_buffer_sync(PahoeContext *ctx, VkBuffer src, VkBuffer dst, uint64_t size_bytes) {
    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult rc = vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);
    if (rc != VK_SUCCESS) {
        set_error("staging vkBeginCommandBuffer failed (VkResult=%d)", (int)rc);
        return -3;
    }
    VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = size_bytes};
    vkCmdCopyBuffer(ctx->cmd_buf, src, dst, 1, &region);
    rc = vkEndCommandBuffer(ctx->cmd_buf);
    if (rc != VK_SUCCESS) {
        set_error("staging vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
        return -4;
    }
    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd_buf,
    };
    rc = vkQueueSubmit(ctx->queue, 1, &si, ctx->fence);
    if (rc != VK_SUCCESS) {
        set_error("staging vkQueueSubmit failed (VkResult=%d)", (int)rc);
        return -5;
    }
    rc = vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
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
    free(devs);

    vkGetPhysicalDeviceProperties(ctx->phys, &ctx->props);
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);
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
    VkPhysicalDeviceDriverProperties driver_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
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

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    int32_t use_memory_budget = has_device_extension(ctx->phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const char *enabled_exts[1] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &enabled_features,
        .enabledExtensionCount = use_memory_budget ? 1u : 0u,
        .ppEnabledExtensionNames = use_memory_budget ? enabled_exts : NULL,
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

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    rc = vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd_buf);
    if (rc != VK_SUCCESS) {
        set_error("vkAllocateCommandBuffers failed (VkResult=%d)", (int)rc);
        pahoe_ctx_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    rc = vkCreateFence(ctx->device, &fci, NULL, &ctx->fence);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateFence failed (VkResult=%d)", (int)rc);
        pahoe_ctx_destroy(ctx);
        return NULL;
    }

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = PAHOE_MAX_BATCH_DISPATCHES * PAHOE_MAX_BUFFERS,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = PAHOE_MAX_BATCH_DISPATCHES,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    rc = vkCreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->batch_dpool);
    if (rc != VK_SUCCESS) {
        set_error("vkCreateDescriptorPool failed (VkResult=%d)", (int)rc);
        pahoe_ctx_destroy(ctx);
        return NULL;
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
    if (!ctx || ctx->batch_count == 0u) return 0;

    VkResult rc = vkEndCommandBuffer(ctx->cmd_buf);
    if (rc != VK_SUCCESS) {
        ctx->batch_count = 0u;
        vkResetDescriptorPool(ctx->device, ctx->batch_dpool, 0);
        drain_pending_free(ctx);
        set_error("vkEndCommandBuffer failed (VkResult=%d)", (int)rc);
        return -4;
    }

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd_buf,
    };
    rc = vkQueueSubmit(ctx->queue, 1, &si, ctx->fence);
    if (rc != VK_SUCCESS) {
        ctx->batch_count = 0u;
        vkResetDescriptorPool(ctx->device, ctx->batch_dpool, 0);
        drain_pending_free(ctx);
        set_error("vkQueueSubmit failed (VkResult=%d)", (int)rc);
        return -5;
    }
    rc = vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    ctx->batch_count = 0u;
    vkResetDescriptorPool(ctx->device, ctx->batch_dpool, 0);
    drain_pending_free(ctx);

    if (rc != VK_SUCCESS) {
        set_error("vkWaitForFences failed (VkResult=%d)", (int)rc);
        return -6;
    }
    return 0;
}

void pahoe_trim_pool(PahoeContext *ctx) {
    if (!ctx || !ctx->device) return;
    pahoe_flush(ctx);
    drain_pending_free(ctx);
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
        drain_pending_free(ctx);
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
        if (ctx->batch_dpool) vkDestroyDescriptorPool(ctx->device, ctx->batch_dpool, NULL);
        if (ctx->fence) vkDestroyFence(ctx->device, ctx->fence, NULL);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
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

    PahoeBuffer *buf = (PahoeBuffer *)calloc(1, sizeof(PahoeBuffer));
    if (!buf) {
        set_error("out of host memory");
        return NULL;
    }
    buf->size = size_bytes;
    buf->capacity = alloc_size;
    buf->bucket = bucket;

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
        /* Prefer unified/ReBAR memory (HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL) */
        mtype = find_memory_type(
            &ctx->mem_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0
        );
    }
    if (mtype < 0) {
        /* Discrete GPU path (or PAHOE_FORCE_STAGING=1): allocate DEVICE_LOCAL VRAM and transfer via staging */
        mtype = find_memory_type(&ctx->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mtype >= 0) {
            use_device_local = 1;
        } else {
            /* Final fallback: plain host-visible coherent */
            mtype = find_memory_type(
                &ctx->mem_props,
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0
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
    if (ctx->batch_count > 0u) {
        buf->next = ctx->pending_free;
        ctx->pending_free = buf;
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
    if (ctx->batch_count > 0u) {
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
    return copy_buffer_sync(ctx, ctx->staging_buf, buf->buffer, size_bytes);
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
    if (ctx->batch_count > 0u) {
        int32_t frc = pahoe_flush(ctx);
        if (frc != 0) return frc;
    }
    if (size_bytes == 0) return 0;
    if (!buf->is_device_local) {
        memcpy(dst, buf->mapped, (size_t)size_bytes);
        return 0;
    }
    int32_t src_rc = ensure_staging(ctx, size_bytes);
    if (src_rc != 0) return src_rc;
    int32_t crc = copy_buffer_sync(ctx, buf->buffer, ctx->staging_buf, size_bytes);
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
    if (ctx->batch_count > 0u) {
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
    if (!ctx || !k || !bufs || num_bufs != k->num_buffers) {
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

    if (ctx->batch_count == 0u) {
        vkResetCommandBuffer(ctx->cmd_buf, 0);
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VkResult rc = vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);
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
            ctx->cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, NULL, 0, NULL
        );
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->batch_dpool,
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

    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout, 0, 1, &dset, 0, NULL);
    if (push_bytes > 0 && push_data) {
        vkCmdPushConstants(ctx->cmd_buf, k->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(ctx->cmd_buf, gx, gy, gz);
    ctx->batch_count += 1u;
    return 0;
}
