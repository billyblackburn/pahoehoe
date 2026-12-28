/*
 * pahoehoe C SDK smoke example.
 *
 * Compiles a tiny Slang scale kernel in-process, dispatches it on Vulkan, and
 * verifies the result. Uses only the public <pahoe/pahoe.h> API.
 *
 * Build with CMake (from a source build / installed SDK):
 *   cc smoke.c $(pkg-config --cflags --libs pahoe) -o pahoe_c_smoke
 *   ./pahoe_c_smoke
 */
#include <pahoe/pahoe.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const char *kScaleSource =
    "[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;\n"
    "[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;\n"
    "struct Params { uint n; float scale; };\n"
    "[[vk::push_constant]] ConstantBuffer<Params> pc;\n"
    "[shader(\"compute\")] [numthreads(64, 1, 1)]\n"
    "void scale_kernel(uint3 tid : SV_DispatchThreadID) {\n"
    "    uint i = tid.x;\n"
    "    if (i >= pc.n) return;\n"
    "    out_buf[i] = x_buf[i] * pc.scale;\n"
    "}\n";

struct ScaleParams {
    uint32_t n;
    float scale;
};

static int fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

static int smoke_image_roundtrip(PahoeContext *ctx) {
    PahoeImageDesc desc = {0};
    desc.width = 8;
    desc.height = 8;
    desc.format = PAHOE_IMAGE_FORMAT_RGBA8_UNORM;
    desc.usage = PAHOE_IMAGE_USAGE_DEFAULT;
    desc.tiling = PAHOE_IMAGE_TILING_AUTO;
    desc.handle_type = -1;

    PahoeImageCaps caps;
    memset(&caps, 0, sizeof(caps));
    if (pahoe_image_query_support(ctx, &desc, &caps) != 0 || !caps.supported) {
        return fail(pahoe_last_error());
    }
    PahoeImage *image = pahoe_image_create(ctx, &desc);
    if (!image) {
        return fail(pahoe_last_error());
    }

    uint8_t pixels[8 * 8 * 4];
    for (size_t i = 0; i < sizeof(pixels); ++i) {
        pixels[i] = (uint8_t)(i * 37u + 11u);
    }
    PahoeBuffer *in_buf = pahoe_buf_create(ctx, sizeof(pixels));
    if (!in_buf) {
        pahoe_image_destroy(ctx, image);
        return fail(pahoe_last_error());
    }
    if (pahoe_buf_upload(ctx, in_buf, pixels, sizeof(pixels)) != 0 ||
        pahoe_image_copy_from_buffer(ctx, image, 0, in_buf, 0) != 0) {
        pahoe_buf_destroy(ctx, in_buf);
        pahoe_image_destroy(ctx, image);
        return fail(pahoe_last_error());
    }

    PahoeExternalImageDesc exported;
    memset(&exported, 0, sizeof(exported));
    if (pahoe_image_export(ctx, image, -1, &exported) != 0) {
        pahoe_buf_destroy(ctx, in_buf);
        pahoe_image_destroy(ctx, image);
        return fail(pahoe_last_error());
    }
    PahoeImage *imported = pahoe_image_import(ctx, &exported);
    if (exported.fd >= 0) close(exported.fd);
    if (!imported) {
        pahoe_buf_destroy(ctx, in_buf);
        pahoe_image_destroy(ctx, image);
        return fail(pahoe_last_error());
    }

    PahoeBuffer *out_buf = pahoe_buf_create(ctx, sizeof(pixels));
    uint8_t out[8 * 8 * 4] = {0};
    int bad = 0;
    if (!out_buf) {
        bad = fail(pahoe_last_error());
    } else if (pahoe_image_copy_to_buffer(ctx, imported, 0, out_buf, 0) != 0 ||
               pahoe_buf_download(ctx, out_buf, out, sizeof(out)) != 0) {
        bad = fail(pahoe_last_error());
    } else if (memcmp(pixels, out, sizeof(pixels)) != 0) {
        bad = fail("image roundtrip mismatch");
    } else if (pahoe_image_plane_count(imported) != 1 ||
               pahoe_image_plane_nbytes(imported, 0) != sizeof(pixels) ||
               pahoe_image_width(imported) != 8 ||
               pahoe_image_height(imported) != 8 ||
               pahoe_image_format(imported) != PAHOE_IMAGE_FORMAT_RGBA8_UNORM) {
        bad = fail("unexpected imported image metadata");
    }

    if (out_buf) pahoe_buf_destroy(ctx, out_buf);
    pahoe_buf_destroy(ctx, in_buf);
    pahoe_image_destroy(ctx, imported);
    pahoe_image_destroy(ctx, image);
    return bad;
}

int main(void) {
    printf("pahoe C SDK %s\n", PAHOE_VERSION_STRING);

    if (pahoe_device_count() < 1) {
        fprintf(stderr, "No Vulkan compute device available\n");
        return 2;
    }

    PahoeContext *ctx = pahoe_ctx_create(0);
    if (!ctx) {
        return fail(pahoe_last_error());
    }
    printf("device: %s (Vulkan %u.%u.%u)\n", pahoe_device_name(ctx),
           (pahoe_device_api_version(ctx) >> 22) & 0x7Fu,
           (pahoe_device_api_version(ctx) >> 12) & 0x3FFu,
           pahoe_device_api_version(ctx) & 0xFFFu);

    const uint32_t n = 8;
    const float input[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    const float scale = 2.5f;
    float output[8] = {0};

    PahoeSlangOutput *compiled = pahoe_slang_compile_source(
        "c_sdk_smoke", kScaleSource, "scale_kernel", NULL, 0);
    if (!compiled) {
        pahoe_ctx_destroy(ctx);
        return fail("pahoe_slang_compile_source returned NULL");
    }
    if (!compiled->ok) {
        fprintf(stderr, "Slang compile failed:\n%s\n",
                compiled->diagnostics ? compiled->diagnostics : "(no diagnostics)");
        pahoe_slang_free_output(compiled);
        pahoe_ctx_destroy(ctx);
        return 1;
    }

    PahoeBuffer *in_buf = pahoe_buf_create(ctx, sizeof(input));
    PahoeBuffer *out_buf = pahoe_buf_create(ctx, sizeof(output));
    if (!in_buf || !out_buf) {
        pahoe_slang_free_output(compiled);
        pahoe_ctx_destroy(ctx);
        return fail(pahoe_last_error());
    }
    if (pahoe_buf_upload(ctx, in_buf, input, sizeof(input)) != 0) {
        return fail(pahoe_last_error());
    }

    PahoeKernel *kernel = pahoe_kernel_create(
        ctx,
        (const uint32_t *)compiled->spv_bytes,
        compiled->spv_size,
        "scale_kernel",
        2,
        (uint32_t)sizeof(struct ScaleParams));
    pahoe_slang_free_output(compiled);
    if (!kernel) {
        return fail(pahoe_last_error());
    }

    PahoeBuffer *buffers[2] = {in_buf, out_buf};
    struct ScaleParams pc = {.n = n, .scale = scale};
    if (pahoe_dispatch(ctx, kernel, buffers, 2, &pc, (uint32_t)sizeof(pc), 1, 1, 1) != 0) {
        return fail(pahoe_last_error());
    }
    if (pahoe_flush(ctx) != 0) {
        return fail(pahoe_last_error());
    }
    if (pahoe_buf_download(ctx, out_buf, output, sizeof(output)) != 0) {
        return fail(pahoe_last_error());
    }

    int bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        float expected = input[i] * scale;
        if (fabsf(output[i] - expected) > 1e-5f) {
            fprintf(stderr, "mismatch at %u: got %f expected %f\n", i, output[i], expected);
            bad++;
        }
    }

    pahoe_kernel_destroy(ctx, kernel);
    pahoe_buf_destroy(ctx, in_buf);
    pahoe_buf_destroy(ctx, out_buf);

    if (smoke_image_roundtrip(ctx) != 0) {
        pahoe_ctx_destroy(ctx);
        return 1;
    }
    pahoe_ctx_destroy(ctx);

    if (bad) {
        return 1;
    }
    printf("pahoe_c_smoke OK (%u float32 elements)\n", n);
    return 0;
}
