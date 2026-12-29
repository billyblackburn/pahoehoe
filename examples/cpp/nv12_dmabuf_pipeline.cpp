/*
 * pahoehoe C++20 multi-plane NV12 DMA-BUF + SYNC_FD media pipeline example.
 *
 * Demonstrates zero-copy cross-context external image sharing using <pahoe/pahoe.hpp>:
 *   - Producer Vulkan context uploads synthetic BT.709 8-bar NV12 planes (Y + UV)
 *     into a multi-plane external image (DMA_BUF + DRM format modifier when supported,
 *     with clean OPAQUE_FD fallback on software drivers like Lavapipe).
 *   - Producer exports the external image handle (UniqueFd) and signals a SYNC_FD
 *     binary semaphore via flush_sync(..., wait=false) without blocking.
 *   - Consumer Vulkan context imports the NV12 frame zero-copy, imports the SYNC_FD
 *     semaphore for GPU-side ordering, runs a two-stage Slang compute pipeline:
 *       1. nv12_to_rgba (BT.709 full-range, Texture2D Y + UV plane views -> RWTexture2D RGBA32F)
 *       2. rgba_to_nv12 (BT.709 full-range, 2x2 chroma box average -> packed Y/UV SSBOs)
 *     copies the packed planes into an output NV12 image, and verifies both the RGBA
 *     intermediate and NV12 roundtrip against a CPU BT.709 reference.
 */
#include <pahoe/pahoe.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr const char *kNv12ToRgbaSource = R"slang(
[[vk::binding(0, 0)]] Texture2D<float> y_tex;
[[vk::binding(1, 0)]] Texture2D<float2> uv_tex;
[[vk::binding(2, 0)]] SamplerState samp;
[[vk::binding(3, 0)]] RWTexture2D<float4> rgba_out;

struct Dims {
    uint width;
    uint height;
};
[[vk::push_constant]] ConstantBuffer<Dims> pc;

[shader("compute")] [numthreads(8, 8, 1)]
void nv12_to_rgba(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float2 uv_coord = (float2(tid.xy) + 0.5) / float2(pc.width, pc.height);
    float y = y_tex.SampleLevel(samp, uv_coord, 0);
    float2 uv = uv_tex.SampleLevel(samp, uv_coord, 0);
    float cb = uv.x - (128.0 / 255.0);
    float cr = uv.y - (128.0 / 255.0);
    // BT.709 full-range YUV -> RGB
    float r = clamp(y + 1.5748 * cr, 0.0, 1.0);
    float g = clamp(y - 0.18732427 * cb - 0.46812427 * cr, 0.0, 1.0);
    float b = clamp(y + 1.8556 * cb, 0.0, 1.0);
    rgba_out[tid.xy] = float4(r, g, b, 1.0);
}
)slang";

constexpr const char *kRgbaToNv12Source = R"slang(
[[vk::binding(0, 0)]] Texture2D<float4> rgba_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> y_out;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> uv_out;

struct Dims {
    uint width;
    uint height;
};
[[vk::push_constant]] ConstantBuffer<Dims> pc;

uint quant8(float v) {
    return uint(clamp(floor(v * 255.0 + 0.5), 0.0, 255.0));
}

float luma709(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

[shader("compute")] [numthreads(8, 8, 1)]
void rgba_to_nv12(uint3 tid : SV_DispatchThreadID) {
    // 1. Pack 4 horizontal Y pixels per uint32.
    uint y_words_x = pc.width / 4u;
    if (tid.x < y_words_x && tid.y < pc.height) {
        uint x0 = tid.x * 4u;
        uint p0 = quant8(clamp(luma709(rgba_in.Load(int3(int(x0 + 0u), int(tid.y), 0)).xyz), 0.0, 1.0));
        uint p1 = quant8(clamp(luma709(rgba_in.Load(int3(int(x0 + 1u), int(tid.y), 0)).xyz), 0.0, 1.0));
        uint p2 = quant8(clamp(luma709(rgba_in.Load(int3(int(x0 + 2u), int(tid.y), 0)).xyz), 0.0, 1.0));
        uint p3 = quant8(clamp(luma709(rgba_in.Load(int3(int(x0 + 3u), int(tid.y), 0)).xyz), 0.0, 1.0));
        y_out[tid.y * y_words_x + tid.x] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
    }

    // 2. Pack 2 interleaved UV pairs (4 bytes) per uint32 using 2x2 box average.
    uint uv_h = pc.height / 2u;
    uint uv_words_x = (pc.width / 2u) / 2u;
    if (tid.x < uv_words_x && tid.y < uv_h) {
        uint packed = 0u;
        for (uint k = 0u; k < 2u; ++k) {
            uint cx = tid.x * 2u + k;
            uint px = cx * 2u;
            uint py = tid.y * 2u;
            float3 avg = (rgba_in.Load(int3(int(px + 0u), int(py + 0u), 0)).xyz +
                          rgba_in.Load(int3(int(px + 1u), int(py + 0u), 0)).xyz +
                          rgba_in.Load(int3(int(px + 0u), int(py + 1u), 0)).xyz +
                          rgba_in.Load(int3(int(px + 1u), int(py + 1u), 0)).xyz) * 0.25;
            float yr = luma709(avg);
            float cb = (avg.z - yr) / (2.0 * (1.0 - 0.0722));
            float cr = (avg.x - yr) / (2.0 * (1.0 - 0.2126));
            uint u = quant8(clamp((128.0 / 255.0) + cb, 0.0, 1.0));
            uint v = quant8(clamp((128.0 / 255.0) + cr, 0.0, 1.0));
            packed |= (u << (k * 16u)) | (v << (k * 16u + 8u));
        }
        uv_out[tid.y * uv_words_x + tid.x] = packed;
    }
}
)slang";

struct Dims {
    uint32_t width;
    uint32_t height;
};

void require(bool cond, const char *msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

const char *handle_type_name(pahoe::HandleType h) {
    switch (h) {
        case pahoe::HandleType::DmaBuf: return "dma_buf";
        case pahoe::HandleType::OpaqueFd: return "opaque_fd";
        case pahoe::HandleType::SyncFd: return "sync_fd";
        case pahoe::HandleType::Auto: return "auto";
    }
    return "unknown";
}

const char *tiling_name(pahoe::ImageTiling t) {
    switch (t) {
        case pahoe::ImageTiling::Linear: return "linear";
        case pahoe::ImageTiling::Optimal: return "optimal";
        case pahoe::ImageTiling::DrmModifier: return "drm_modifier";
        case pahoe::ImageTiling::Auto: return "auto";
    }
    return "unknown";
}

pahoe::ImageDesc choose_nv12_desc(const pahoe::Device &dev, uint32_t width, uint32_t height, uint32_t usage) {
    struct Candidate {
        pahoe::ImageTiling tiling;
        pahoe::HandleType handle;
    };
    constexpr std::array<Candidate, 3> kCandidates{{
        {pahoe::ImageTiling::Auto, pahoe::HandleType::Auto},
        {pahoe::ImageTiling::Optimal, pahoe::HandleType::OpaqueFd},
        {pahoe::ImageTiling::Linear, pahoe::HandleType::OpaqueFd},
    }};
    for (const auto &c : kCandidates) {
        pahoe::ImageDesc desc{};
        desc.width = width;
        desc.height = height;
        desc.format = pahoe::ImageFormat::Nv12;
        desc.usage = usage;
        desc.tiling = c.tiling;
        desc.handle_type = c.handle;
        const PahoeImageCaps caps = dev.query_image_support(desc);
        if (caps.supported && caps.exportable && caps.importable) {
            return desc;
        }
    }
    throw std::runtime_error("No exportable/importable NV12 external image configuration supported on this device");
}

pahoe::ImageDesc choose_rgba32f_desc(const pahoe::Device &dev, uint32_t width, uint32_t height, uint32_t usage) {
    struct Candidate {
        pahoe::ImageTiling tiling;
        pahoe::HandleType handle;
    };
    constexpr std::array<Candidate, 3> kCandidates{{
        {pahoe::ImageTiling::Auto, pahoe::HandleType::Auto},
        {pahoe::ImageTiling::Optimal, pahoe::HandleType::OpaqueFd},
        {pahoe::ImageTiling::Linear, pahoe::HandleType::OpaqueFd},
    }};
    for (const auto &c : kCandidates) {
        pahoe::ImageDesc desc{};
        desc.width = width;
        desc.height = height;
        desc.format = pahoe::ImageFormat::Rgba32Sfloat;
        desc.usage = usage;
        desc.tiling = c.tiling;
        desc.handle_type = c.handle;
        const PahoeImageCaps caps = dev.query_image_support(desc);
        if (caps.supported) {
            return desc;
        }
    }
    throw std::runtime_error("No RGBA32F compute image configuration supported on this device");
}

uint8_t quant8_cpu(float v) {
    return static_cast<uint8_t>(std::clamp(std::floor(v * 255.0f + 0.5f), 0.0f, 255.0f));
}

void generate_colorbar_nv12(
    uint32_t w,
    uint32_t h,
    std::vector<uint8_t> &y_plane,
    std::vector<uint8_t> &uv_plane,
    std::vector<float> &expected_rgba) {
    // SMPTE-style 8 vertical color bars (pure sRGB primaries, clean roundtrip).
    constexpr std::array<std::array<float, 3>, 8> kBars{{
        {1.0f, 1.0f, 1.0f}, // white
        {1.0f, 1.0f, 0.0f}, // yellow
        {0.0f, 1.0f, 1.0f}, // cyan
        {0.0f, 1.0f, 0.0f}, // green
        {1.0f, 0.0f, 1.0f}, // magenta
        {1.0f, 0.0f, 0.0f}, // red
        {0.0f, 0.0f, 1.0f}, // blue
        {0.0f, 0.0f, 0.0f}, // black
    }};

    y_plane.resize(w * h);
    uv_plane.resize((w / 2) * (h / 2) * 2);
    expected_rgba.resize(w * h * 4);

    auto rgb_to_yuv = [](float r, float g, float b) -> std::array<float, 3> {
        const float yr = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float cb = (b - yr) / (2.0f * (1.0f - 0.0722f));
        const float cr = (r - yr) / (2.0f * (1.0f - 0.2126f));
        return {
            std::clamp(yr, 0.0f, 1.0f),
            std::clamp((128.0f / 255.0f) + cb, 0.0f, 1.0f),
            std::clamp((128.0f / 255.0f) + cr, 0.0f, 1.0f),
        };
    };

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const auto &bar = kBars[(x * 8u) / w];
            const auto yuv = rgb_to_yuv(bar[0], bar[1], bar[2]);
            y_plane[y * w + x] = quant8_cpu(yuv[0]);
        }
    }
    for (uint32_t cy = 0; cy < h / 2; ++cy) {
        for (uint32_t cx = 0; cx < w / 2; ++cx) {
            const auto &bar = kBars[((cx * 2u) * 8u) / w];
            const auto yuv = rgb_to_yuv(bar[0], bar[1], bar[2]);
            const std::size_t idx = (static_cast<std::size_t>(cy) * (w / 2) + cx) * 2;
            uv_plane[idx + 0] = quant8_cpu(yuv[1]);
            uv_plane[idx + 1] = quant8_cpu(yuv[2]);
        }
    }

    // CPU BT.709 reference matching the GPU nv12_to_rgba kernel.
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float yy = static_cast<float>(y_plane[y * w + x]) / 255.0f;
            const std::size_t uv_idx = (static_cast<std::size_t>(y / 2) * (w / 2) + (x / 2)) * 2;
            const float cb = (static_cast<float>(uv_plane[uv_idx + 0]) - 128.0f) / 255.0f;
            const float cr = (static_cast<float>(uv_plane[uv_idx + 1]) - 128.0f) / 255.0f;
            const std::size_t out_idx = (static_cast<std::size_t>(y) * w + x) * 4;
            expected_rgba[out_idx + 0] = std::clamp(yy + 1.5748f * cr, 0.0f, 1.0f);
            expected_rgba[out_idx + 1] = std::clamp(yy - 0.18732427f * cb - 0.46812427f * cr, 0.0f, 1.0f);
            expected_rgba[out_idx + 2] = std::clamp(yy + 1.8556f * cb, 0.0f, 1.0f);
            expected_rgba[out_idx + 3] = 1.0f;
        }
    }
}

} // namespace

int main() {
    constexpr uint32_t kWidth = 64;
    constexpr uint32_t kHeight = 64;
    const Dims dims{kWidth, kHeight};

    std::cout << "pahoe C++20 NV12 DMA-BUF media pipeline (" << kWidth << "x" << kHeight << ")\n";
    if (pahoe::Device::count() < 1) {
        std::cerr << "No Vulkan compute device available\n";
        return 2;
    }

    // Two independent Vulkan contexts simulate a producer (e.g. decoder/capture) and
    // a consumer (e.g. compute/filter/compositor) exchanging frames via external FDs.
    pahoe::Device producer(0);
    pahoe::Device consumer(0);
    const PahoeExternalMemoryCaps prod_caps = producer.external_memory_caps();
    const PahoeExternalMemoryCaps cons_caps = consumer.external_memory_caps();
    const bool use_sync_fd =
        prod_caps.semaphore_sync_fd_export && cons_caps.semaphore_sync_fd_import;

    // 1. Producer stage: generate BT.709 color bars, upload planes, export NV12 handle.
    std::vector<uint8_t> y_src, uv_src;
    std::vector<float> expected_rgba;
    generate_colorbar_nv12(kWidth, kHeight, y_src, uv_src, expected_rgba);

    const uint32_t nv12_in_usage =
        pahoe::image_usage::TransferSrc | pahoe::image_usage::TransferDst | pahoe::image_usage::Sampled;
    const pahoe::ImageDesc nv12_desc = choose_nv12_desc(producer, kWidth, kHeight, nv12_in_usage);
    pahoe::Image nv12_prod = producer.create_image(nv12_desc);

    pahoe::Buffer y_in_buf = producer.upload(y_src);
    pahoe::Buffer uv_in_buf = producer.upload(uv_src);
    nv12_prod.copy_from(y_in_buf, 0);
    nv12_prod.copy_from(uv_in_buf, 1);

    pahoe::ExternalImage ext_nv12 = nv12_prod.export_external();
    require(ext_nv12.fd.valid(), "expected valid exported NV12 fd");

    std::cout << "exported NV12: handle=" << handle_type_name(ext_nv12.handle_type)
              << " tiling=" << tiling_name(ext_nv12.tiling)
              << " modifier=0x" << std::hex << ext_nv12.drm_modifier << std::dec
              << " planes=" << ext_nv12.plane_count << " sync_fd=" << (use_sync_fd ? "yes" : "no") << "\n";
    for (uint32_t p = 0; p < ext_nv12.plane_count && p < PAHOE_IMAGE_MAX_PLANES; ++p) {
        std::cout << "  plane[" << p << "]: offset=" << ext_nv12.plane_layouts[p].offset
                  << " size=" << ext_nv12.plane_layouts[p].size
                  << " row_pitch=" << ext_nv12.plane_layouts[p].row_pitch << "\n";
    }

    pahoe::Semaphore prod_sem;
    pahoe::UniqueFd sync_fd;
    if (use_sync_fd) {
        prod_sem = producer.create_external_semaphore(false, 0, pahoe::HandleType::SyncFd);
        producer.flush_sync(nullptr, 0, &prod_sem, 0, /*wait=*/false);
        sync_fd = prod_sem.export_sync_fd();
    } else {
        producer.flush();
    }

    // 2. Consumer stage: import NV12 zero-copy, run NV12 -> RGBA32F -> NV12 on GPU.
    pahoe::Image nv12_in = consumer.import_image(ext_nv12);
    require(nv12_in.format() == pahoe::ImageFormat::Nv12, "expected imported NV12 format");
    require(nv12_in.plane_count() == 2, "expected 2 logical NV12 planes");

    const uint32_t rgba_usage =
        pahoe::image_usage::TransferSrc | pahoe::image_usage::TransferDst |
        pahoe::image_usage::Sampled | pahoe::image_usage::Storage;
    pahoe::Image rgba_img = consumer.create_image(choose_rgba32f_desc(consumer, kWidth, kHeight, rgba_usage));
    pahoe::Image nv12_out = consumer.create_image(choose_nv12_desc(consumer, kWidth, kHeight, pahoe::image_usage::Default));

    pahoe::SamplerDesc sampler_desc{};
    sampler_desc.mag_filter = pahoe::Filter::Nearest;
    sampler_desc.min_filter = pahoe::Filter::Nearest;
    pahoe::Sampler sampler = consumer.create_sampler(sampler_desc);

    pahoe::Buffer y_out_buf = consumer.create_buffer(y_src.size());
    pahoe::Buffer uv_out_buf = consumer.create_buffer(uv_src.size());
    pahoe::Buffer rgba_verify_buf = consumer.create_buffer(expected_rgba.size() * sizeof(float));
    pahoe::Buffer y_verify_buf = consumer.create_buffer(y_src.size());
    pahoe::Buffer uv_verify_buf = consumer.create_buffer(uv_src.size());

    pahoe::Kernel k_nv12_to_rgba = consumer.compile_kernel_ex(
        "cpp_nv12_to_rgba",
        kNv12ToRgbaSource,
        "nv12_to_rgba",
        {
            pahoe::ResourceDesc::sampled_image(0),
            pahoe::ResourceDesc::sampled_image(1),
            pahoe::ResourceDesc::sampler(2),
            pahoe::ResourceDesc::storage_image(3),
        },
        static_cast<uint32_t>(sizeof(Dims)));

    pahoe::Kernel k_rgba_to_nv12 = consumer.compile_kernel_ex(
        "cpp_rgba_to_nv12",
        kRgbaToNv12Source,
        "rgba_to_nv12",
        {
            pahoe::ResourceDesc::sampled_image(0),
            pahoe::ResourceDesc::storage_buffer(1),
            pahoe::ResourceDesc::storage_buffer(2),
        },
        static_cast<uint32_t>(sizeof(Dims)));

    const pahoe::Grid grid{kWidth / 8u, kHeight / 8u, 1u};
    k_nv12_to_rgba.dispatch(
        {
            pahoe::KernelArg::image(nv12_in, 0),
            pahoe::KernelArg::image(nv12_in, 1),
            sampler,
            rgba_img,
        },
        dims,
        grid);
    k_rgba_to_nv12.dispatch({rgba_img, y_out_buf, uv_out_buf}, dims, grid);

    if (use_sync_fd) {
        pahoe::Semaphore cons_wait =
            consumer.import_external_semaphore(false, pahoe::HandleType::SyncFd, sync_fd.get());
        consumer.flush_sync(&cons_wait, 0, nullptr, 0, /*wait=*/true);
    } else {
        consumer.flush();
    }

    nv12_out.copy_from(y_out_buf, 0);
    nv12_out.copy_from(uv_out_buf, 1);

    // 3. Verify RGBA32F intermediate and NV12 output planes.
    rgba_img.copy_to(rgba_verify_buf);
    nv12_out.copy_to(y_verify_buf, 0);
    nv12_out.copy_to(uv_verify_buf, 1);

    const std::vector<float> got_rgba = rgba_verify_buf.to_vector<float>();
    const std::vector<uint8_t> got_y = y_verify_buf.to_vector<uint8_t>();
    const std::vector<uint8_t> got_uv = uv_verify_buf.to_vector<uint8_t>();

    float max_rgba_err = 0.0f;
    for (std::size_t i = 0; i < got_rgba.size(); ++i) {
        max_rgba_err = std::max(max_rgba_err, std::fabs(got_rgba[i] - expected_rgba[i]));
    }
    int max_y_err = 0;
    for (std::size_t i = 0; i < got_y.size(); ++i) {
        max_y_err = std::max(max_y_err, std::abs(static_cast<int>(got_y[i]) - static_cast<int>(y_src[i])));
    }
    int max_uv_err = 0;
    for (std::size_t i = 0; i < got_uv.size(); ++i) {
        max_uv_err = std::max(max_uv_err, std::abs(static_cast<int>(got_uv[i]) - static_cast<int>(uv_src[i])));
    }

    require(max_rgba_err <= 2.0f / 255.0f, "RGBA32F BT.709 mismatch exceeded tolerance");
    require(max_y_err <= 2, "NV12 Y roundtrip mismatch exceeded tolerance");
    require(max_uv_err <= 2, "NV12 UV roundtrip mismatch exceeded tolerance");

    std::cout << "pahoe_cpp_nv12_dmabuf_pipeline OK (handle=" << handle_type_name(ext_nv12.handle_type)
              << ", sync_fd=" << (use_sync_fd ? "yes" : "no")
              << ", max_rgba_err=" << max_rgba_err
              << ", max_y_err=" << max_y_err
              << ", max_uv_err=" << max_uv_err << ")\n";
    return 0;
}
