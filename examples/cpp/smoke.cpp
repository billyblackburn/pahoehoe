/*
 * pahoehoe C++20 SDK smoke example.
 *
 * Exercises the header-only <pahoe/pahoe.hpp> RAII wrapper over <pahoe/pahoe.h>:
 *   - Device/Buffer/Kernel move semantics & std::span transfers
 *   - In-process Slang SSBO compute kernel + push constants
 *   - Error handling (try_compile_slang, compile_slang throws, bounds checks)
 *   - PahoeImage M0 create/export/import/copy roundtrip with UniqueFd
 *   - Sampler + M1 image kernel (Texture2D + SamplerState -> RWTexture2D)
 *   - Capability-gated external buffer & SYNC_FD semaphore roundtrips
 */
#include <pahoe/pahoe.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

constexpr const char *kScaleSource = R"slang(
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void scale_kernel(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    out_buf[i] = x_buf[i] * pc.scale;
}
)slang";

constexpr const char *kImageKernelSource = R"slang(
[[vk::binding(0, 0)]] Texture2D<float4> src_tex;
[[vk::binding(1, 0)]] SamplerState src_sampler;
[[vk::binding(2, 0)]] RWTexture2D<float4> dst_tex;
[shader("compute")] [numthreads(8, 8, 1)]
void image_scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float2 uv = (float2(tid.xy) + 0.5) / 8.0;
    dst_tex[tid.xy] = src_tex.SampleLevel(src_sampler, uv, 0);
}
)slang";

struct ScaleParams {
    uint32_t n;
    float scale;
};

void require(bool cond, const char *msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void smoke_error_handling() {
    auto bad = pahoe::try_compile_slang("bad_mod", "void broken( {", "broken");
    require(bad.valid() && !bad.ok(), "expected try_compile_slang to report failure");

    bool threw_compile = false;
    try {
        (void)pahoe::compile_slang("bad_mod", "void broken( {", "broken");
    } catch (const pahoe::Error &) {
        threw_compile = true;
    }
    require(threw_compile, "expected compile_slang to throw pahoe::Error");
}

void smoke_image_roundtrip(pahoe::Device &dev) {
    pahoe::ImageDesc desc{};
    desc.width = 8;
    desc.height = 8;
    desc.format = pahoe::ImageFormat::Rgba8Unorm;
    desc.usage = pahoe::image_usage::Default;
    desc.tiling = pahoe::ImageTiling::Auto;
    desc.handle_type = pahoe::HandleType::Auto;

    const PahoeImageCaps caps = dev.query_image_support(desc);
    require(caps.supported != 0, "expected RGBA8 image support");

    pahoe::Image image = dev.create_image(desc);
    std::vector<uint8_t> pixels(8 * 8 * 4);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }

    pahoe::Buffer in_buf = dev.upload(pixels);
    image.copy_from(in_buf);

    pahoe::ExternalImage exported = image.export_external();
    pahoe::Image imported = dev.import_image(exported);

    require(imported.plane_count() == 1, "expected 1 image plane");
    require(imported.plane_nbytes(0) == pixels.size(), "unexpected plane byte size");
    require(imported.width() == 8 && imported.height() == 8, "unexpected image dimensions");
    require(imported.format() == pahoe::ImageFormat::Rgba8Unorm, "unexpected image format");

    pahoe::Buffer out_buf = dev.create_buffer(pixels.size());
    imported.copy_to(out_buf);
    const std::vector<uint8_t> got = out_buf.to_vector<uint8_t>();
    require(got == pixels, "image roundtrip pixel mismatch");
}

void smoke_image_kernel(pahoe::Device &dev) {
    constexpr uint32_t w = 8;
    constexpr uint32_t h = 8;
    std::vector<uint8_t> pixels(w * h * 4);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
    }

    pahoe::ImageDesc src_desc{};
    src_desc.width = w;
    src_desc.height = h;
    src_desc.format = pahoe::ImageFormat::Rgba8Unorm;
    src_desc.usage = pahoe::image_usage::TransferSrc | pahoe::image_usage::TransferDst | pahoe::image_usage::Sampled;

    pahoe::ImageDesc dst_desc{};
    dst_desc.width = w;
    dst_desc.height = h;
    dst_desc.format = pahoe::ImageFormat::Rgba32Sfloat;
    dst_desc.usage = pahoe::image_usage::TransferSrc | pahoe::image_usage::TransferDst | pahoe::image_usage::Storage;

    pahoe::Image src = dev.create_image(src_desc);
    pahoe::Image dst = dev.create_image(dst_desc);

    pahoe::SamplerDesc sampler_desc{};
    sampler_desc.mag_filter = pahoe::Filter::Nearest;
    sampler_desc.min_filter = pahoe::Filter::Nearest;
    pahoe::Sampler sampler = dev.create_sampler(sampler_desc);

    pahoe::Buffer in_buf = dev.upload(pixels);
    pahoe::Buffer out_buf = dev.create_buffer(w * h * 4 * sizeof(float));
    src.copy_from(in_buf);

    pahoe::Kernel kernel = dev.compile_kernel_ex(
        "cpp_sdk_image_kernel",
        kImageKernelSource,
        "image_scale",
        {
            pahoe::ResourceDesc::sampled_image(0),
            pahoe::ResourceDesc::sampler(1),
            pahoe::ResourceDesc::storage_image(2),
        });

    kernel.dispatch({src, sampler, dst}, pahoe::Grid{1, 1, 1});
    dev.flush();
    dst.copy_to(out_buf);

    const std::vector<float> out = out_buf.to_vector<float>();
    for (std::size_t i = 0; i < out.size(); ++i) {
        const float expected = static_cast<float>(pixels[i]) / 255.0f;
        require(std::fabs(out[i] - expected) <= 2e-5f, "image kernel pixel mismatch");
    }
    std::cout << "pahoe_cpp_image_kernel OK\n";
}

void smoke_external_buffer_and_sync_fd(pahoe::Device &dev) {
    const PahoeExternalMemoryCaps caps = dev.external_memory_caps();
    if (caps.default_handle_type >= 0) {
        const auto htype = static_cast<pahoe::HandleType>(caps.default_handle_type);
        const std::vector<float> src{1.0f, 2.0f, 3.0f, 4.0f};
        pahoe::Buffer ext = dev.create_external_buffer(src.size() * sizeof(float), htype);
        require(ext.is_external(), "expected external buffer flag");
        ext.upload(src);
        pahoe::ExternalBuffer exported = ext.export_external(htype);
        require(exported.fd.valid(), "expected valid exported buffer fd");
        pahoe::Buffer imported = dev.import_external_buffer(exported.fd.get(), exported.size, exported.handle_type);
        const std::vector<float> got = imported.to_vector<float>();
        require(got == src, "external buffer roundtrip mismatch");
    }

    if (caps.semaphore_sync_fd_export && caps.semaphore_sync_fd_import) {
        pahoe::Semaphore sig = dev.create_external_semaphore(false, 0, pahoe::HandleType::SyncFd);
        dev.flush_sync(nullptr, 0, &sig, 0, /*wait=*/false);
        pahoe::UniqueFd sync_fd = sig.export_sync_fd();
        pahoe::Semaphore waiter = dev.import_external_semaphore(false, pahoe::HandleType::SyncFd, sync_fd.get());
        dev.flush_sync(&waiter, 0, nullptr, 0, /*wait=*/true);
    }
}

} // namespace

int main() {
    std::cout << "pahoe C++20 SDK " << PAHOE_VERSION_STRING << "\n";
    if (pahoe::Device::count() < 1) {
        std::cerr << "No Vulkan compute device available\n";
        return 2;
    }

    pahoe::Device dev(0);
    const uint32_t ver = dev.api_version();
    std::cout << "device: " << dev.name() << " (Vulkan "
              << ((ver >> 22) & 0x7Fu) << "."
              << ((ver >> 12) & 0x3FFu) << "."
              << (ver & 0xFFFu) << ")\n";

    const PahoeDeviceInfo info = dev.info();
    require(info.max_push_constant_size >= PAHOE_MAX_PUSH_BYTES, "unexpected push constant limit");
    const PahoeMemoryInfo mem = dev.memory_info();
    (void)mem;

    smoke_error_handling();

    const std::vector<float> input{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    const float scale = 2.5f;

    pahoe::Buffer in_buf = dev.upload(input);
    pahoe::Buffer moved_in = std::move(in_buf);
    require(!in_buf.valid() && moved_in.valid(), "buffer move semantics failed");

    bool threw_bounds = false;
    try {
        const std::vector<float> too_big(input.size() + 1, 1.0f);
        moved_in.upload(too_big);
    } catch (const pahoe::Error &) {
        threw_bounds = true;
    }
    require(threw_bounds, "expected oversized upload to throw pahoe::Error");

    pahoe::Buffer out_buf = dev.create_buffer(input.size() * sizeof(float));
    pahoe::Kernel kernel = dev.compile_kernel(
        "cpp_sdk_smoke", kScaleSource, "scale_kernel", 2, static_cast<uint32_t>(sizeof(ScaleParams)));

    const ScaleParams pc{static_cast<uint32_t>(input.size()), scale};
    kernel.dispatch({moved_in, out_buf}, pc, pahoe::Grid::linear(input.size(), 64));
    dev.flush();

    std::vector<float> output_span(input.size());
    out_buf.download(std::span<float>{output_span});
    const std::vector<float> output_vec = out_buf.to_vector<float>();
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float expected = input[i] * scale;
        require(std::fabs(output_span[i] - expected) <= 1e-5f, "SSBO span output mismatch");
        require(std::fabs(output_vec[i] - expected) <= 1e-5f, "SSBO vector output mismatch");
    }

    smoke_image_roundtrip(dev);
    smoke_image_kernel(dev);
    smoke_external_buffer_and_sync_fd(dev);

    std::cout << "pahoe_cpp_smoke OK (" << input.size() << " float32 elements)\n";
    return 0;
}
