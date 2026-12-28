/*
 * pahoe.h — Public C SDK umbrella header for pahoehoe.
 *
 * One dependency-free C11 surface over the Vulkan compute runtime and the
 * optional in-process Slang compiler/reflection bridge:
 *
 *   #include <pahoe/pahoe.h>
 *
 * Links against libpahoe.so (runtime: devices, buffers, kernels, dispatch,
 * external memory/semaphores, DLPack hooks) and, when built with Slang,
 * libpahoe_slang.so (source compilation + reflection).
 *
 * Install/link with CMake:
 *   find_package(pahoe CONFIG REQUIRED)
 *   target_link_libraries(my_app PRIVATE pahoe::pahoe pahoe::pahoe_slang)
 *
 * or pkg-config:
 *   cc app.c $(pkg-config --cflags --libs pahoe)
 *
 * ABI note: pahoehoe is pre-1.0 (0.x); check PAHOE_VERSION_MAJOR/MINOR before
 * binding to experimental native entry points (DLPack capsule hooks).
 */
#ifndef PAHOE_PAHOE_H
#define PAHOE_PAHOE_H

#define PAHOE_VERSION_MAJOR 0
#define PAHOE_VERSION_MINOR 4
#define PAHOE_VERSION_PATCH 0
#define PAHOE_VERSION_STRING "0.4.0"

#include "pahoe_bindings.h"
#include "pahoe_runtime.h"
#include "pahoe_slang.h"

#endif /* PAHOE_PAHOE_H */
