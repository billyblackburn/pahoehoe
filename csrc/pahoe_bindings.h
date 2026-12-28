/*
 * pahoe_bindings.h — Strict Slang <-> C Vulkan binding contract.
 *
 * Every Slang compute kernel in pahoehoe follows one uniform ABI:
 *   - Descriptor set 0, bindings 0..(PAHOE_MAX_BUFFERS - 1): storage buffers (SSBOs).
 *   - Push constants (stage COMPUTE): up to PAHOE_MAX_PUSH_BYTES bytes.
 *
 * This eliminates per-kernel C/Python glue code: one tiny dispatcher handles
 * every kernel cleanly.
 */
#ifndef PAHOE_BINDINGS_H
#define PAHOE_BINDINGS_H

#define PAHOE_DESCRIPTOR_SET 0u
#define PAHOE_MAX_BUFFERS 8u
#define PAHOE_MAX_PUSH_BYTES 128u
/* Versioned M1 resource-manifest kernels: buffers, images, and samplers on set 0. */
#define PAHOE_MAX_KERNEL_RESOURCES 16u

#endif /* PAHOE_BINDINGS_H */
