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

static const char *kImageKernelSource =
    "[[vk::binding(0, 0)]] Texture2D<float4> src_tex;\n"
    "[[vk::binding(1, 0)]] SamplerState src_sampler;\n"
    "[[vk::binding(2, 0)]] RWTexture2D<float4> dst_tex;\n"
    "[shader(\"compute\")] [numthreads(8, 8, 1)]\n"
    "void image_scale(uint3 tid : SV_DispatchThreadID) {\n"
    "    if (tid.x >= 8 || tid.y >= 8) return;\n"
    "    float2 uv = (float2(tid.xy) + 0.5) / 8.0;\n"
    "    dst_tex[tid.xy] = src_tex.SampleLevel(src_sampler, uv, 0);\n"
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

static int smoke_image_kernel(PahoeContext *ctx) {
    PahoeSlangOutput *compiled = pahoe_slang_compile_source(
        "c_sdk_image_kernel", kImageKernelSource, "image_scale", NULL, 0);
    if (!compiled) {
        return fail(pahoe_last_error());
    }
    if (!compiled->ok) {
        fprintf(stderr, "Slang image kernel compile failed:\n%s\n",
                compiled->diagnostics ? compiled->diagnostics : "(no diagnostics)");
        pahoe_slang_free_output(compiled);
        return 1;
    }

    const uint32_t w = 8;
    const uint32_t h = 8;
    uint8_t pixels[w * h * 4];
    for (size_t i = 0; i < sizeof(pixels); ++i) {
        pixels[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
    }
    PahoeImageDesc src_desc = {0};
    src_desc.width = w;
    src_desc.height = h;
    src_desc.format = PAHOE_IMAGE_FORMAT_RGBA8_UNORM;
    src_desc.usage = PAHOE_IMAGE_USAGE_TRANSFER_SRC | PAHOE_IMAGE_USAGE_TRANSFER_DST | PAHOE_IMAGE_USAGE_SAMPLED;
    src_desc.tiling = PAHOE_IMAGE_TILING_AUTO;
    src_desc.handle_type = -1;
    PahoeImageDesc dst_desc = {0};
    dst_desc.width = w;
    dst_desc.height = h;
    dst_desc.format = PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT;
    dst_desc.usage = PAHOE_IMAGE_USAGE_TRANSFER_SRC | PAHOE_IMAGE_USAGE_TRANSFER_DST | PAHOE_IMAGE_USAGE_STORAGE;
    dst_desc.tiling = PAHOE_IMAGE_TILING_AUTO;
    dst_desc.handle_type = -1;

    PahoeImage *src = pahoe_image_create(ctx, &src_desc);
    PahoeImage *dst = pahoe_image_create(ctx, &dst_desc);
    if (!src || !dst) {
        if (src) pahoe_image_destroy(ctx, src);
        if (dst) pahoe_image_destroy(ctx, dst);
        pahoe_slang_free_output(compiled);
        return fail(pahoe_last_error());
    }

    PahoeSamplerDesc sampler_desc = {0};
    sampler_desc.mag_filter = PAHOE_FILTER_NEAREST;
    sampler_desc.min_filter = PAHOE_FILTER_NEAREST;
    sampler_desc.mipmap_mode = PAHOE_FILTER_NEAREST;
    sampler_desc.address_u = PAHOE_ADDRESS_CLAMP_TO_EDGE;
    sampler_desc.address_v = PAHOE_ADDRESS_CLAMP_TO_EDGE;
    sampler_desc.address_w = PAHOE_ADDRESS_CLAMP_TO_EDGE;
    sampler_desc.max_lod = 0.0f;
    PahoeSampler *sampler = pahoe_sampler_create(ctx, &sampler_desc);
    if (!sampler) {
        pahoe_image_destroy(ctx, src);
        pahoe_image_destroy(ctx, dst);
        pahoe_slang_free_output(compiled);
        return fail(pahoe_last_error());
    }

    PahoeBuffer *in_buf = pahoe_buf_create(ctx, sizeof(pixels));
    PahoeBuffer *out_buf = pahoe_buf_create(ctx, w * h * 4 * sizeof(float));
    if (!in_buf || !out_buf) {
        if (in_buf) pahoe_buf_destroy(ctx, in_buf);
        if (out_buf) pahoe_buf_destroy(ctx, out_buf);
        pahoe_sampler_destroy(ctx, sampler);
        pahoe_image_destroy(ctx, src);
        pahoe_image_destroy(ctx, dst);
        pahoe_slang_free_output(compiled);
        return fail(pahoe_last_error());
    }
    if (pahoe_buf_upload(ctx, in_buf, pixels, sizeof(pixels)) != 0 ||
        pahoe_image_copy_from_buffer(ctx, src, 0, in_buf, 0) != 0) {
        pahoe_buf_destroy(ctx, in_buf);
        pahoe_buf_destroy(ctx, out_buf);
        pahoe_sampler_destroy(ctx, sampler);
        pahoe_image_destroy(ctx, src);
        pahoe_image_destroy(ctx, dst);
        pahoe_slang_free_output(compiled);
        return fail(pahoe_last_error());
    }

    PahoeKernelResourceDesc resources[3] = {
        {.binding = 0, .set = 0, .kind = PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE, .flags = 0},
        {.binding = 1, .set = 0, .kind = PAHOE_KERNEL_RESOURCE_SAMPLER, .flags = 0},
        {.binding = 2, .set = 0, .kind = PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE, .flags = 0},
    };
    PahoeKernel *kernel = pahoe_kernel_create_ex(
        ctx,
        (const uint32_t *)compiled->spv_bytes,
        compiled->spv_size,
        "image_scale",
        resources,
        3,
        0);
    pahoe_slang_free_output(compiled);
    if (!kernel) {
        pahoe_buf_destroy(ctx, in_buf);
        pahoe_buf_destroy(ctx, out_buf);
        pahoe_sampler_destroy(ctx, sampler);
        pahoe_image_destroy(ctx, src);
        pahoe_image_destroy(ctx, dst);
        return fail(pahoe_last_error());
    }

    PahoeKernelArg args[3];
    memset(args, 0, sizeof(args));
    args[0].resource = src;
    args[1].resource = sampler;
    args[2].resource = dst;
    int bad = 0;
    if (pahoe_dispatch_resources(ctx, kernel, args, 3, NULL, 0, 1, 1, 1) != 0 ||
        pahoe_flush(ctx) != 0 ||
        pahoe_image_copy_to_buffer(ctx, dst, 0, out_buf, 0) != 0) {
        bad = fail(pahoe_last_error());
    } else {
        float out[w * h * 4];
        if (pahoe_buf_download(ctx, out_buf, out, sizeof(out)) != 0) {
            bad = fail(pahoe_last_error());
        } else {
            for (uint32_t i = 0; i < w * h * 4u; ++i) {
                float expected = (float)pixels[i] / 255.0f;
                if (fabsf(out[i] - expected) > 2e-5f) {
                    fprintf(stderr, "image kernel mismatch at %u: got %f expected %f\n", i, out[i], expected);
                    bad = 1;
                    break;
                }
            }
        }
    }

    pahoe_kernel_destroy(ctx, kernel);
    pahoe_buf_destroy(ctx, in_buf);
    pahoe_buf_destroy(ctx, out_buf);
    pahoe_sampler_destroy(ctx, sampler);
    pahoe_image_destroy(ctx, src);
    pahoe_image_destroy(ctx, dst);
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
    if (smoke_image_kernel(ctx) != 0) {
        pahoe_ctx_destroy(ctx);
        return 1;
    }
    printf("pahoe_c_image_kernel OK\n");
    pahoe_ctx_destroy(ctx);

    if (bad) {
        return 1;
    }
    printf("pahoe_c_smoke OK (%u float32 elements)\n", n);
    return 0;
}
