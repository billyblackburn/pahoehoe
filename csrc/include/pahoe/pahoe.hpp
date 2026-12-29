/*
 * pahoe.hpp — Header-only C++20 RAII wrapper over the pahoehoe C11 SDK.
 *
 * Wraps <pahoe/pahoe.h> with move-only resource handles, std::span transfers,
 * scoped enums, UniqueFd external-handle ownership, and exception-based errors.
 * Zero extra dependencies beyond <pahoe/pahoe.h>, the C++20 standard library,
 * and POSIX <unistd.h> (close()).
 *
 * Lifetime rule: Device must outlive all Buffer, Image, Sampler, Semaphore,
 * and Kernel objects created from it.
 *
 * Runtime-only use: consumers linking only pahoe::pahoe_cpp (without
 * pahoe::pahoe_slang) may include this header and run precompiled SPIR-V
 * kernels as long as they do not call compile_slang / try_compile_slang /
 * Device::compile_kernel / Device::compile_kernel_ex.
 */
#pragma once

#if !defined(__cplusplus) || __cplusplus < 202002L
#error "<pahoe/pahoe.hpp> requires C++20 or later (-std=c++20)"
#endif

#include <pahoe/pahoe.h>

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace pahoe {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace detail {

[[noreturn]] inline void throw_last_error(std::string_view op) {
    const char *msg = pahoe_last_error();
    std::string full;
    full.reserve(op.size() + 2 + (msg ? std::strlen(msg) : 0));
    full.append(op);
    full.append(": ");
    full.append(msg ? msg : "unknown error");
    throw Error(std::move(full));
}

template <typename T>
struct is_std_span : std::false_type {};

template <typename T, std::size_t Extent>
struct is_std_span<std::span<T, Extent>> : std::true_type {};

template <typename T>
inline constexpr bool is_std_span_v = is_std_span<std::remove_cvref_t<T>>::value;

} // namespace detail

/* Move-only owner for POSIX file descriptors (DMA_BUF, OPAQUE_FD, SYNC_FD). */
class UniqueFd {
public:
    constexpr UniqueFd() noexcept = default;
    constexpr explicit UniqueFd(int fd) noexcept : fd_(fd) {}

    UniqueFd(const UniqueFd &) = delete;
    UniqueFd &operator=(const UniqueFd &) = delete;

    UniqueFd(UniqueFd &&other) noexcept : fd_(other.release()) {}
    UniqueFd &operator=(UniqueFd &&other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    ~UniqueFd() noexcept { reset(); }

    [[nodiscard]] constexpr int get() const noexcept { return fd_; }
    [[nodiscard]] constexpr bool valid() const noexcept { return fd_ >= 0; }
    constexpr explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }

    void reset(int fd = -1) noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = fd;
    }

private:
    int fd_ = -1;
};

enum class HandleType : int32_t {
    Auto = -1,
    DmaBuf = PAHOE_EXT_HANDLE_DMA_BUF,
    OpaqueFd = PAHOE_EXT_HANDLE_OPAQUE_FD,
    SyncFd = PAHOE_EXT_HANDLE_SYNC_FD,
};

enum class ImageFormat : int32_t {
    Rgba8Unorm = PAHOE_IMAGE_FORMAT_RGBA8_UNORM,
    Rgba8Srgb = PAHOE_IMAGE_FORMAT_RGBA8_SRGB,
    Bgra8Unorm = PAHOE_IMAGE_FORMAT_BGRA8_UNORM,
    R8Unorm = PAHOE_IMAGE_FORMAT_R8_UNORM,
    Rg8Unorm = PAHOE_IMAGE_FORMAT_RG8_UNORM,
    Rgba16Sfloat = PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT,
    R32Sfloat = PAHOE_IMAGE_FORMAT_R32_SFLOAT,
    Rgba32Sfloat = PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT,
    Nv12 = PAHOE_IMAGE_FORMAT_NV12,
};

enum class ImageTiling : int32_t {
    Auto = PAHOE_IMAGE_TILING_AUTO,
    Linear = PAHOE_IMAGE_TILING_LINEAR,
    Optimal = PAHOE_IMAGE_TILING_OPTIMAL,
    DrmModifier = PAHOE_IMAGE_TILING_DRM_MODIFIER,
};

enum class Filter : int32_t {
    Nearest = PAHOE_FILTER_NEAREST,
    Linear = PAHOE_FILTER_LINEAR,
};

enum class AddressMode : int32_t {
    Repeat = PAHOE_ADDRESS_REPEAT,
    MirroredRepeat = PAHOE_ADDRESS_MIRRORED_REPEAT,
    ClampToEdge = PAHOE_ADDRESS_CLAMP_TO_EDGE,
    ClampToBorder = PAHOE_ADDRESS_CLAMP_TO_BORDER,
};

enum class ResourceKind : int32_t {
    StorageBuffer = PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER,
    SampledImage = PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE,
    StorageImage = PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE,
    Sampler = PAHOE_KERNEL_RESOURCE_SAMPLER,
    CombinedImageSampler = PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER,
};

namespace image_usage {
inline constexpr uint32_t TransferSrc = PAHOE_IMAGE_USAGE_TRANSFER_SRC;
inline constexpr uint32_t TransferDst = PAHOE_IMAGE_USAGE_TRANSFER_DST;
inline constexpr uint32_t Sampled = PAHOE_IMAGE_USAGE_SAMPLED;
inline constexpr uint32_t Storage = PAHOE_IMAGE_USAGE_STORAGE;
inline constexpr uint32_t Default = PAHOE_IMAGE_USAGE_DEFAULT;
} // namespace image_usage

struct Grid {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;

    [[nodiscard]] static constexpr Grid linear(uint64_t n, uint32_t block = 64) noexcept {
        if (n == 0) {
            return Grid{0, 1, 1};
        }
        const uint32_t safe_block = block == 0 ? 1u : block;
        const uint64_t groups = (n + safe_block - 1u) / safe_block;
        return Grid{static_cast<uint32_t>(groups), 1u, 1u};
    }
};

struct ImageDesc {
    uint32_t width = 0;
    uint32_t height = 0;
    ImageFormat format = ImageFormat::Rgba8Unorm;
    uint32_t usage = image_usage::Default;
    ImageTiling tiling = ImageTiling::Auto;
    uint64_t drm_modifier = 0;
    HandleType handle_type = HandleType::Auto;
    uint32_t plane_count = 0;
    std::array<PahoeImagePlaneLayout, PAHOE_IMAGE_MAX_PLANES> plane_layouts{};

    [[nodiscard]] PahoeImageDesc to_c() const noexcept {
        PahoeImageDesc out{};
        out.width = width;
        out.height = height;
        out.format = static_cast<int32_t>(format);
        out.usage = usage;
        out.tiling = static_cast<int32_t>(tiling);
        out.drm_modifier = drm_modifier;
        out.handle_type = static_cast<int32_t>(handle_type);
        out.plane_count = plane_count;
        for (std::size_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
            out.plane_layouts[i] = plane_layouts[i];
        }
        return out;
    }
};

struct SamplerDesc {
    Filter mag_filter = Filter::Linear;
    Filter min_filter = Filter::Linear;
    Filter mipmap_mode = Filter::Nearest;
    AddressMode address_u = AddressMode::ClampToEdge;
    AddressMode address_v = AddressMode::ClampToEdge;
    AddressMode address_w = AddressMode::ClampToEdge;
    float min_lod = 0.0f;
    float max_lod = 0.0f;
    bool anisotropy_enable = false;
    float max_anisotropy = 1.0f;

    [[nodiscard]] PahoeSamplerDesc to_c() const noexcept {
        PahoeSamplerDesc out{};
        out.mag_filter = static_cast<int32_t>(mag_filter);
        out.min_filter = static_cast<int32_t>(min_filter);
        out.mipmap_mode = static_cast<int32_t>(mipmap_mode);
        out.address_u = static_cast<int32_t>(address_u);
        out.address_v = static_cast<int32_t>(address_v);
        out.address_w = static_cast<int32_t>(address_w);
        out.reserved = 0;
        out.min_lod = min_lod;
        out.max_lod = max_lod;
        out.anisotropy_enable = anisotropy_enable ? 1 : 0;
        out.max_anisotropy = max_anisotropy;
        return out;
    }
};

struct ResourceDesc {
    uint32_t binding = 0;
    uint32_t set = PAHOE_DESCRIPTOR_SET;
    ResourceKind kind = ResourceKind::StorageBuffer;
    uint32_t flags = 0;

    [[nodiscard]] constexpr PahoeKernelResourceDesc to_c() const noexcept {
        return PahoeKernelResourceDesc{binding, set, static_cast<int32_t>(kind), flags};
    }

    [[nodiscard]] static constexpr ResourceDesc storage_buffer(
        uint32_t binding, uint32_t set = PAHOE_DESCRIPTOR_SET, uint32_t flags = 0) noexcept {
        return ResourceDesc{binding, set, ResourceKind::StorageBuffer, flags};
    }
    [[nodiscard]] static constexpr ResourceDesc sampled_image(
        uint32_t binding, uint32_t set = PAHOE_DESCRIPTOR_SET, uint32_t flags = 0) noexcept {
        return ResourceDesc{binding, set, ResourceKind::SampledImage, flags};
    }
    [[nodiscard]] static constexpr ResourceDesc storage_image(
        uint32_t binding, uint32_t set = PAHOE_DESCRIPTOR_SET, uint32_t flags = 0) noexcept {
        return ResourceDesc{binding, set, ResourceKind::StorageImage, flags};
    }
    [[nodiscard]] static constexpr ResourceDesc sampler(
        uint32_t binding, uint32_t set = PAHOE_DESCRIPTOR_SET, uint32_t flags = 0) noexcept {
        return ResourceDesc{binding, set, ResourceKind::Sampler, flags};
    }
    [[nodiscard]] static constexpr ResourceDesc combined_image_sampler(
        uint32_t binding, uint32_t set = PAHOE_DESCRIPTOR_SET, uint32_t flags = 0) noexcept {
        return ResourceDesc{binding, set, ResourceKind::CombinedImageSampler, flags};
    }
};

struct ExternalBuffer {
    UniqueFd fd;
    HandleType handle_type = HandleType::Auto;
    bool dedicated_allocation = false;
    bool is_copied = false;
    uint64_t size = 0;
    uint64_t allocation_size = 0;
    std::array<uint8_t, 16> device_uuid{};

    ExternalBuffer() noexcept = default;
    explicit ExternalBuffer(const PahoeExternalBufferDesc &d) noexcept
        : fd(d.fd),
          handle_type(static_cast<HandleType>(d.handle_type)),
          dedicated_allocation(d.dedicated_allocation != 0),
          is_copied(d.is_copied != 0),
          size(d.size),
          allocation_size(d.allocation_size) {
        std::memcpy(device_uuid.data(), d.device_uuid, device_uuid.size());
    }

    ExternalBuffer(const ExternalBuffer &) = delete;
    ExternalBuffer &operator=(const ExternalBuffer &) = delete;
    ExternalBuffer(ExternalBuffer &&) noexcept = default;
    ExternalBuffer &operator=(ExternalBuffer &&) noexcept = default;
};

struct ExternalImage {
    UniqueFd fd;
    HandleType handle_type = HandleType::Auto;
    ImageFormat format = ImageFormat::Rgba8Unorm;
    ImageTiling tiling = ImageTiling::Auto;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t usage = 0;
    uint32_t plane_count = 0;
    uint64_t drm_modifier = 0;
    uint64_t allocation_size = 0;
    std::array<PahoeImagePlaneLayout, PAHOE_IMAGE_MAX_PLANES> plane_layouts{};
    std::array<uint8_t, 16> device_uuid{};

    ExternalImage() noexcept = default;
    explicit ExternalImage(const PahoeExternalImageDesc &d) noexcept
        : fd(d.fd),
          handle_type(static_cast<HandleType>(d.handle_type)),
          format(static_cast<ImageFormat>(d.format)),
          tiling(static_cast<ImageTiling>(d.tiling)),
          width(d.width),
          height(d.height),
          usage(d.usage),
          plane_count(d.plane_count),
          drm_modifier(d.drm_modifier),
          allocation_size(d.allocation_size) {
        for (std::size_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
            plane_layouts[i] = d.plane_layouts[i];
        }
        std::memcpy(device_uuid.data(), d.device_uuid, device_uuid.size());
    }

    ExternalImage(const ExternalImage &) = delete;
    ExternalImage &operator=(const ExternalImage &) = delete;
    ExternalImage(ExternalImage &&) noexcept = default;
    ExternalImage &operator=(ExternalImage &&) noexcept = default;

    /* Borrows fd.get(); ExternalImage retains ownership of the descriptor. */
    [[nodiscard]] PahoeExternalImageDesc to_c() const noexcept {
        PahoeExternalImageDesc out{};
        out.fd = fd.get();
        out.handle_type = static_cast<int32_t>(handle_type);
        out.format = static_cast<int32_t>(format);
        out.tiling = static_cast<int32_t>(tiling);
        out.width = width;
        out.height = height;
        out.usage = usage;
        out.plane_count = plane_count;
        out.drm_modifier = drm_modifier;
        out.allocation_size = allocation_size;
        for (std::size_t i = 0; i < PAHOE_IMAGE_MAX_PLANES; ++i) {
            out.plane_layouts[i] = plane_layouts[i];
        }
        std::memcpy(out.device_uuid, device_uuid.data(), device_uuid.size());
        return out;
    }
};

/* Move-only owner for in-process Slang compilation output (libpahoe_slang.so). */
class CompiledSlang {
public:
    CompiledSlang() noexcept = default;
    explicit CompiledSlang(PahoeSlangOutput *raw) noexcept : raw_(raw) {}

    CompiledSlang(const CompiledSlang &) = delete;
    CompiledSlang &operator=(const CompiledSlang &) = delete;

    CompiledSlang(CompiledSlang &&other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}
    CompiledSlang &operator=(CompiledSlang &&other) noexcept {
        if (this != &other) {
            reset();
            raw_ = std::exchange(other.raw_, nullptr);
        }
        return *this;
    }

    ~CompiledSlang() noexcept { reset(); }

    void reset() noexcept {
        if (raw_) {
            pahoe_slang_free_output(raw_);
            raw_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return raw_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] bool ok() const noexcept { return raw_ && raw_->ok != 0; }
    [[nodiscard]] PahoeSlangOutput *raw() const noexcept { return raw_; }

    [[nodiscard]] std::size_t spirv_size() const noexcept { return raw_ ? raw_->spv_size : 0; }

    [[nodiscard]] std::span<const uint8_t> spirv_bytes() const noexcept {
        if (!raw_ || !raw_->spv_bytes || raw_->spv_size == 0) {
            return {};
        }
        return {raw_->spv_bytes, raw_->spv_size};
    }

    [[nodiscard]] std::span<const uint32_t> spirv_words() const {
        if (!raw_ || !raw_->spv_bytes || raw_->spv_size == 0) {
            return {};
        }
        if ((raw_->spv_size % sizeof(uint32_t)) != 0) {
            throw Error("Slang output SPIR-V size is not a multiple of 4 bytes");
        }
        return {reinterpret_cast<const uint32_t *>(raw_->spv_bytes), raw_->spv_size / sizeof(uint32_t)};
    }

    [[nodiscard]] std::string_view reflection_json() const noexcept {
        return (raw_ && raw_->reflection_json) ? std::string_view(raw_->reflection_json) : std::string_view{};
    }

    [[nodiscard]] std::string_view diagnostics() const noexcept {
        return (raw_ && raw_->diagnostics) ? std::string_view(raw_->diagnostics) : std::string_view{};
    }

private:
    PahoeSlangOutput *raw_ = nullptr;
};

inline CompiledSlang try_compile_slang(
    std::string_view module_name,
    std::string_view source,
    std::string_view entry,
    std::span<const char *const> search_paths = {},
    std::span<const char *const> specialize_args = {},
    int32_t opt_level = 1) {
    const std::string mod_str(module_name);
    const std::string src_str(source);
    const std::string entry_str(entry);
    PahoeSlangOutput *out = nullptr;
    if (specialize_args.empty() && opt_level == 1) {
        out = pahoe_slang_compile_source(
            mod_str.c_str(),
            src_str.c_str(),
            entry_str.c_str(),
            search_paths.empty() ? nullptr : search_paths.data(),
            static_cast<uint32_t>(search_paths.size()));
    } else {
        out = pahoe_slang_compile_source_ex(
            mod_str.c_str(),
            src_str.c_str(),
            entry_str.c_str(),
            search_paths.empty() ? nullptr : search_paths.data(),
            static_cast<uint32_t>(search_paths.size()),
            specialize_args.empty() ? nullptr : specialize_args.data(),
            static_cast<uint32_t>(specialize_args.size()),
            opt_level);
    }
    if (!out) {
        detail::throw_last_error("pahoe_slang_compile_source");
    }
    return CompiledSlang(out);
}

inline CompiledSlang compile_slang(
    std::string_view module_name,
    std::string_view source,
    std::string_view entry,
    std::span<const char *const> search_paths = {},
    std::span<const char *const> specialize_args = {},
    int32_t opt_level = 1) {
    CompiledSlang out = try_compile_slang(module_name, source, entry, search_paths, specialize_args, opt_level);
    if (!out.ok()) {
        std::string msg = "Slang compile failed for entry '";
        msg.append(entry);
        msg.append("'");
        const std::string_view diag = out.diagnostics();
        if (!diag.empty()) {
            msg.append(":\n");
            msg.append(diag);
        }
        throw Error(std::move(msg));
    }
    return out;
}

class Device;

class Buffer {
public:
    Buffer() noexcept = default;
    Buffer(PahoeContext *ctx, PahoeBuffer *buf) noexcept : ctx_(ctx), buf_(buf) {}

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    Buffer(Buffer &&other) noexcept
        : ctx_(std::exchange(other.ctx_, nullptr)), buf_(std::exchange(other.buf_, nullptr)) {}

    Buffer &operator=(Buffer &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
            buf_ = std::exchange(other.buf_, nullptr);
        }
        return *this;
    }

    ~Buffer() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_ && buf_) {
            pahoe_buf_destroy(ctx_, buf_);
        }
        ctx_ = nullptr;
        buf_ = nullptr;
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr && buf_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] PahoeBuffer *raw() const noexcept { return buf_; }
    [[nodiscard]] PahoeContext *context() const noexcept { return ctx_; }

    [[nodiscard]] uint64_t size_bytes() const noexcept { return buf_ ? pahoe_buf_size(buf_) : 0; }
    [[nodiscard]] bool is_device_local() const noexcept { return buf_ && pahoe_buf_is_device_local(buf_) != 0; }
    [[nodiscard]] bool is_external() const noexcept { return buf_ && pahoe_buf_is_external(buf_) != 0; }

    void upload_bytes(std::span<const std::byte> src) {
        ensure_valid();
        if (src.size() > size_bytes()) {
            throw Error("Buffer::upload_bytes size exceeds buffer capacity");
        }
        if (pahoe_buf_upload(ctx_, buf_, src.data(), static_cast<uint64_t>(src.size())) != 0) {
            detail::throw_last_error("pahoe_buf_upload");
        }
    }

    void download_bytes(std::span<std::byte> dst) const {
        ensure_valid();
        if (dst.size() > size_bytes()) {
            throw Error("Buffer::download_bytes size exceeds buffer capacity");
        }
        if (pahoe_buf_download(ctx_, buf_, dst.data(), static_cast<uint64_t>(dst.size())) != 0) {
            detail::throw_last_error("pahoe_buf_download");
        }
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void upload(std::span<const T> src) {
        upload_bytes(std::as_bytes(src));
    }

    template <typename R>
        requires(!detail::is_std_span_v<R> && requires(const R &r) { std::span{r}; } &&
                 std::is_trivially_copyable_v<typename decltype(std::span{std::declval<const R &>()})::value_type>)
    void upload(const R &src) {
        upload_bytes(std::as_bytes(std::span{src}));
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void download(std::span<T> dst) const {
        download_bytes(std::as_writable_bytes(dst));
    }

    template <typename R>
        requires(!detail::is_std_span_v<R> && requires(R &r) { std::span{r}; } &&
                 !std::is_const_v<typename decltype(std::span{std::declval<R &>()})::value_type> &&
                 std::is_trivially_copyable_v<typename decltype(std::span{std::declval<R &>()})::value_type>)
    void download(R &dst) const {
        download_bytes(std::as_writable_bytes(std::span{dst}));
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] std::vector<T> to_vector() const {
        ensure_valid();
        const uint64_t bytes = size_bytes();
        if ((bytes % sizeof(T)) != 0) {
            throw Error("Buffer::to_vector buffer byte size is not divisible by sizeof(T)");
        }
        std::vector<T> out(static_cast<std::size_t>(bytes / sizeof(T)));
        download(std::span<T>{out});
        return out;
    }

    [[nodiscard]] ExternalBuffer export_external(HandleType handle_type = HandleType::Auto, bool force_copy = false) {
        ensure_valid();
        PahoeExternalBufferDesc desc{};
        desc.fd = -1;
        if (pahoe_buf_export_external(
                ctx_, buf_, static_cast<int32_t>(handle_type), force_copy ? 1 : 0, &desc) != 0) {
            detail::throw_last_error("pahoe_buf_export_external");
        }
        return ExternalBuffer(desc);
    }

private:
    void ensure_valid() const {
        if (!valid()) {
            throw Error("Buffer is empty or moved-from");
        }
    }

    PahoeContext *ctx_ = nullptr;
    PahoeBuffer *buf_ = nullptr;
};

class Sampler {
public:
    Sampler() noexcept = default;
    Sampler(PahoeContext *ctx, PahoeSampler *sampler) noexcept : ctx_(ctx), sampler_(sampler) {}

    Sampler(const Sampler &) = delete;
    Sampler &operator=(const Sampler &) = delete;

    Sampler(Sampler &&other) noexcept
        : ctx_(std::exchange(other.ctx_, nullptr)), sampler_(std::exchange(other.sampler_, nullptr)) {}

    Sampler &operator=(Sampler &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
            sampler_ = std::exchange(other.sampler_, nullptr);
        }
        return *this;
    }

    ~Sampler() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_ && sampler_) {
            pahoe_sampler_destroy(ctx_, sampler_);
        }
        ctx_ = nullptr;
        sampler_ = nullptr;
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr && sampler_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] PahoeSampler *raw() const noexcept { return sampler_; }
    [[nodiscard]] PahoeContext *context() const noexcept { return ctx_; }

private:
    PahoeContext *ctx_ = nullptr;
    PahoeSampler *sampler_ = nullptr;
};

class Image {
public:
    Image() noexcept = default;
    Image(PahoeContext *ctx, PahoeImage *image) noexcept : ctx_(ctx), image_(image) {}

    Image(const Image &) = delete;
    Image &operator=(const Image &) = delete;

    Image(Image &&other) noexcept
        : ctx_(std::exchange(other.ctx_, nullptr)), image_(std::exchange(other.image_, nullptr)) {}

    Image &operator=(Image &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
            image_ = std::exchange(other.image_, nullptr);
        }
        return *this;
    }

    ~Image() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_ && image_) {
            pahoe_image_destroy(ctx_, image_);
        }
        ctx_ = nullptr;
        image_ = nullptr;
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr && image_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] PahoeImage *raw() const noexcept { return image_; }
    [[nodiscard]] PahoeContext *context() const noexcept { return ctx_; }

    [[nodiscard]] uint32_t width() const noexcept {
        return image_ ? static_cast<uint32_t>(pahoe_image_width(image_)) : 0;
    }
    [[nodiscard]] uint32_t height() const noexcept {
        return image_ ? static_cast<uint32_t>(pahoe_image_height(image_)) : 0;
    }
    [[nodiscard]] ImageFormat format() const noexcept {
        return static_cast<ImageFormat>(image_ ? pahoe_image_format(image_) : 0);
    }
    [[nodiscard]] ImageTiling tiling() const noexcept {
        return static_cast<ImageTiling>(image_ ? pahoe_image_tiling(image_) : static_cast<int32_t>(ImageTiling::Auto));
    }
    [[nodiscard]] HandleType handle_type() const noexcept {
        return static_cast<HandleType>(image_ ? pahoe_image_handle_type(image_) : static_cast<int32_t>(HandleType::Auto));
    }
    [[nodiscard]] uint32_t usage() const noexcept { return image_ ? pahoe_image_usage(image_) : 0; }
    [[nodiscard]] uint64_t drm_modifier() const noexcept { return image_ ? pahoe_image_drm_modifier(image_) : 0; }
    [[nodiscard]] uint32_t plane_count() const noexcept {
        return image_ ? static_cast<uint32_t>(pahoe_image_plane_count(image_)) : 0;
    }
    [[nodiscard]] uint64_t plane_nbytes(uint32_t plane = 0) const noexcept {
        return image_ ? pahoe_image_plane_nbytes(image_, plane) : 0;
    }
    [[nodiscard]] uint64_t allocation_size() const noexcept { return image_ ? pahoe_image_allocation_size(image_) : 0; }

    [[nodiscard]] PahoeImagePlaneLayout plane_layout(uint32_t plane = 0) const {
        ensure_valid();
        PahoeImagePlaneLayout out{};
        if (pahoe_image_plane_layout(image_, plane, &out) != 0) {
            detail::throw_last_error("pahoe_image_plane_layout");
        }
        return out;
    }

    void copy_from(const Buffer &src, uint32_t plane = 0, uint64_t buffer_offset = 0) {
        ensure_valid();
        if (!src.valid()) {
            throw Error("Image::copy_from source buffer is empty or moved-from");
        }
        if (pahoe_image_copy_from_buffer(ctx_, image_, plane, src.raw(), buffer_offset) != 0) {
            detail::throw_last_error("pahoe_image_copy_from_buffer");
        }
    }

    void copy_to(Buffer &dst, uint32_t plane = 0, uint64_t buffer_offset = 0) {
        ensure_valid();
        if (!dst.valid()) {
            throw Error("Image::copy_to destination buffer is empty or moved-from");
        }
        if (pahoe_image_copy_to_buffer(ctx_, image_, plane, dst.raw(), buffer_offset) != 0) {
            detail::throw_last_error("pahoe_image_copy_to_buffer");
        }
    }

    [[nodiscard]] ExternalImage export_external(HandleType handle_type = HandleType::Auto) {
        ensure_valid();
        PahoeExternalImageDesc desc{};
        desc.fd = -1;
        if (pahoe_image_export(ctx_, image_, static_cast<int32_t>(handle_type), &desc) != 0) {
            detail::throw_last_error("pahoe_image_export");
        }
        return ExternalImage(desc);
    }

private:
    void ensure_valid() const {
        if (!valid()) {
            throw Error("Image is empty or moved-from");
        }
    }

    PahoeContext *ctx_ = nullptr;
    PahoeImage *image_ = nullptr;
};

class Semaphore {
public:
    Semaphore() noexcept = default;
    Semaphore(PahoeContext *ctx, PahoeSemaphore *sem, bool timeline) noexcept
        : ctx_(ctx), sem_(sem), timeline_(timeline) {}

    Semaphore(const Semaphore &) = delete;
    Semaphore &operator=(const Semaphore &) = delete;

    Semaphore(Semaphore &&other) noexcept
        : ctx_(std::exchange(other.ctx_, nullptr)),
          sem_(std::exchange(other.sem_, nullptr)),
          timeline_(std::exchange(other.timeline_, false)) {}

    Semaphore &operator=(Semaphore &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
            sem_ = std::exchange(other.sem_, nullptr);
            timeline_ = std::exchange(other.timeline_, false);
        }
        return *this;
    }

    ~Semaphore() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_ && sem_) {
            pahoe_sem_destroy(ctx_, sem_);
        }
        ctx_ = nullptr;
        sem_ = nullptr;
        timeline_ = false;
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr && sem_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] bool is_timeline() const noexcept { return timeline_; }
    [[nodiscard]] PahoeSemaphore *raw() const noexcept { return sem_; }
    [[nodiscard]] PahoeContext *context() const noexcept { return ctx_; }

    /* Returns a UniqueFd; fd may be -1 when the binary semaphore is already signaled. */
    [[nodiscard]] UniqueFd export_sync_fd() {
        ensure_valid();
        int32_t fd = -1;
        if (pahoe_sem_export_sync_fd(ctx_, sem_, &fd) != 0) {
            detail::throw_last_error("pahoe_sem_export_sync_fd");
        }
        return UniqueFd(fd);
    }

    /* Borrows fd (duplicated internally with FD_CLOEXEC); pass -1 for already signaled. */
    void import_sync_fd(int32_t fd) {
        ensure_valid();
        if (pahoe_sem_import_sync_fd(ctx_, sem_, fd) != 0) {
            detail::throw_last_error("pahoe_sem_import_sync_fd");
        }
    }

private:
    void ensure_valid() const {
        if (!valid()) {
            throw Error("Semaphore is empty or moved-from");
        }
    }

    PahoeContext *ctx_ = nullptr;
    PahoeSemaphore *sem_ = nullptr;
    bool timeline_ = false;
};

class KernelArg {
public:
    KernelArg(const Buffer &buf) noexcept // NOLINT(google-explicit-constructor)
        : raw_{buf.raw(), 0u, 0u, nullptr}, is_buffer_(true) {}

    KernelArg(const Image &img, uint32_t plane = 0) noexcept // NOLINT(google-explicit-constructor)
        : raw_{img.raw(), plane, 0u, nullptr}, is_buffer_(false) {}

    KernelArg(const Sampler &smp) noexcept // NOLINT(google-explicit-constructor)
        : raw_{smp.raw(), 0u, 0u, nullptr}, is_buffer_(false) {}

    [[nodiscard]] static KernelArg buffer(const Buffer &buf) noexcept { return KernelArg(buf); }
    [[nodiscard]] static KernelArg image(const Image &img, uint32_t plane = 0) noexcept {
        return KernelArg(img, plane);
    }
    [[nodiscard]] static KernelArg sampler(const Sampler &smp) noexcept { return KernelArg(smp); }
    [[nodiscard]] static KernelArg combined(
        const Image &img, const Sampler &smp, uint32_t plane = 0) noexcept {
        KernelArg arg(img, plane);
        arg.raw_.sampler = smp.raw();
        return arg;
    }

    [[nodiscard]] const PahoeKernelArg &to_c() const noexcept { return raw_; }
    [[nodiscard]] bool is_buffer() const noexcept { return is_buffer_; }

private:
    PahoeKernelArg raw_{};
    bool is_buffer_ = false;
};

class Kernel {
public:
    Kernel() noexcept = default;
    Kernel(PahoeContext *ctx, PahoeKernel *kernel, bool uses_resources) noexcept
        : ctx_(ctx), kernel_(kernel), uses_resources_(uses_resources) {}

    Kernel(const Kernel &) = delete;
    Kernel &operator=(const Kernel &) = delete;

    Kernel(Kernel &&other) noexcept
        : ctx_(std::exchange(other.ctx_, nullptr)),
          kernel_(std::exchange(other.kernel_, nullptr)),
          uses_resources_(std::exchange(other.uses_resources_, false)) {}

    Kernel &operator=(Kernel &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
            kernel_ = std::exchange(other.kernel_, nullptr);
            uses_resources_ = std::exchange(other.uses_resources_, false);
        }
        return *this;
    }

    ~Kernel() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_ && kernel_) {
            pahoe_kernel_destroy(ctx_, kernel_);
        }
        ctx_ = nullptr;
        kernel_ = nullptr;
        uses_resources_ = false;
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr && kernel_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] bool uses_resources() const noexcept { return uses_resources_; }
    [[nodiscard]] PahoeKernel *raw() const noexcept { return kernel_; }
    [[nodiscard]] PahoeContext *context() const noexcept { return ctx_; }

    void dispatch_raw(
        std::span<const KernelArg> args,
        Grid grid,
        const void *push_data = nullptr,
        uint32_t push_bytes = 0) {
        ensure_valid();
        if (push_bytes > PAHOE_MAX_PUSH_BYTES) {
            throw Error("Kernel::dispatch_raw push_bytes exceeds PAHOE_MAX_PUSH_BYTES");
        }
        if (uses_resources_) {
            std::vector<PahoeKernelArg> c_args;
            c_args.reserve(args.size());
            for (const auto &arg : args) {
                if (!arg.to_c().resource) {
                    throw Error("Kernel::dispatch_raw received null resource argument");
                }
                c_args.push_back(arg.to_c());
            }
            if (pahoe_dispatch_resources(
                    ctx_,
                    kernel_,
                    c_args.empty() ? nullptr : c_args.data(),
                    static_cast<uint32_t>(c_args.size()),
                    push_data,
                    push_bytes,
                    grid.x,
                    grid.y,
                    grid.z) != 0) {
                detail::throw_last_error("pahoe_dispatch_resources");
            }
            return;
        }

        std::vector<PahoeBuffer *> bufs;
        bufs.reserve(args.size());
        for (const auto &arg : args) {
            if (!arg.is_buffer() || !arg.to_c().resource) {
                throw Error("Legacy SSBO kernel requires valid Buffer arguments");
            }
            bufs.push_back(const_cast<PahoeBuffer *>(static_cast<const PahoeBuffer *>(arg.to_c().resource)));
        }
        if (pahoe_dispatch(
                ctx_,
                kernel_,
                bufs.empty() ? nullptr : bufs.data(),
                static_cast<uint32_t>(bufs.size()),
                push_data,
                push_bytes,
                grid.x,
                grid.y,
                grid.z) != 0) {
            detail::throw_last_error("pahoe_dispatch");
        }
    }

    void dispatch(std::span<const KernelArg> args, Grid grid) {
        dispatch_raw(args, grid, nullptr, 0);
    }

    void dispatch(std::initializer_list<KernelArg> args, Grid grid) {
        dispatch_raw(std::span<const KernelArg>{args.begin(), args.size()}, grid, nullptr, 0);
    }

    template <typename Push>
        requires std::is_trivially_copyable_v<Push>
    void dispatch(std::span<const KernelArg> args, const Push &push, Grid grid) {
        static_assert(sizeof(Push) <= PAHOE_MAX_PUSH_BYTES, "Push constant struct exceeds PAHOE_MAX_PUSH_BYTES");
        dispatch_raw(args, grid, &push, static_cast<uint32_t>(sizeof(Push)));
    }

    template <typename Push>
        requires std::is_trivially_copyable_v<Push>
    void dispatch(std::initializer_list<KernelArg> args, const Push &push, Grid grid) {
        static_assert(sizeof(Push) <= PAHOE_MAX_PUSH_BYTES, "Push constant struct exceeds PAHOE_MAX_PUSH_BYTES");
        dispatch_raw(
            std::span<const KernelArg>{args.begin(), args.size()},
            grid,
            &push,
            static_cast<uint32_t>(sizeof(Push)));
    }

private:
    void ensure_valid() const {
        if (!valid()) {
            throw Error("Kernel is empty or moved-from");
        }
    }

    PahoeContext *ctx_ = nullptr;
    PahoeKernel *kernel_ = nullptr;
    bool uses_resources_ = false;
};

class Device {
public:
    [[nodiscard]] static int32_t count() noexcept { return pahoe_device_count(); }

    explicit Device(int32_t device_index = 0) : ctx_(pahoe_ctx_create(device_index)) {
        if (!ctx_) {
            detail::throw_last_error("pahoe_ctx_create");
        }
    }

    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;

    Device(Device &&other) noexcept : ctx_(std::exchange(other.ctx_, nullptr)) {}
    Device &operator=(Device &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_ = std::exchange(other.ctx_, nullptr);
        }
        return *this;
    }

    ~Device() noexcept { reset(); }

    void reset() noexcept {
        if (ctx_) {
            pahoe_ctx_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] PahoeContext *raw() const noexcept { return ctx_; }

    [[nodiscard]] std::string_view name() const noexcept {
        const char *n = ctx_ ? pahoe_device_name(ctx_) : nullptr;
        return n ? std::string_view(n) : std::string_view{};
    }

    [[nodiscard]] uint32_t api_version() const noexcept {
        return ctx_ ? pahoe_device_api_version(ctx_) : 0;
    }

    [[nodiscard]] PahoeDeviceInfo info() const {
        ensure_valid();
        PahoeDeviceInfo out{};
        if (pahoe_device_info(ctx_, &out) != 0) {
            detail::throw_last_error("pahoe_device_info");
        }
        return out;
    }

    [[nodiscard]] PahoeMemoryInfo memory_info() const {
        ensure_valid();
        PahoeMemoryInfo out{};
        if (pahoe_device_memory_info(ctx_, &out) != 0) {
            detail::throw_last_error("pahoe_device_memory_info");
        }
        return out;
    }

    [[nodiscard]] PahoeExternalMemoryCaps external_memory_caps() const {
        ensure_valid();
        PahoeExternalMemoryCaps out{};
        if (pahoe_device_external_memory_caps(ctx_, &out) != 0) {
            detail::throw_last_error("pahoe_device_external_memory_caps");
        }
        return out;
    }

    void reset_peak_memory() noexcept {
        if (ctx_) {
            pahoe_reset_peak_memory(ctx_);
        }
    }

    void trim_pool() noexcept {
        if (ctx_) {
            pahoe_trim_pool(ctx_);
        }
    }

    void flush() {
        ensure_valid();
        if (pahoe_flush(ctx_) != 0) {
            detail::throw_last_error("pahoe_flush");
        }
    }

    void flush_sync(
        Semaphore *wait_sem,
        uint64_t wait_value,
        Semaphore *signal_sem,
        uint64_t signal_value,
        bool wait = true) {
        ensure_valid();
        if (pahoe_flush_sync(
                ctx_,
                wait_sem ? wait_sem->raw() : nullptr,
                wait_value,
                signal_sem ? signal_sem->raw() : nullptr,
                signal_value,
                wait ? 1 : 0) != 0) {
            detail::throw_last_error("pahoe_flush_sync");
        }
    }

    /* --- Buffers --- */
    [[nodiscard]] Buffer create_buffer(uint64_t size_bytes) {
        ensure_valid();
        PahoeBuffer *buf = pahoe_buf_create(ctx_, size_bytes);
        if (!buf) {
            detail::throw_last_error("pahoe_buf_create");
        }
        return Buffer(ctx_, buf);
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] Buffer upload(std::span<const T> data) {
        Buffer buf = create_buffer(static_cast<uint64_t>(data.size_bytes()));
        buf.upload(data);
        return buf;
    }

    template <typename R>
        requires(!detail::is_std_span_v<R> && requires(const R &r) { std::span{r}; } &&
                 std::is_trivially_copyable_v<typename decltype(std::span{std::declval<const R &>()})::value_type>)
    [[nodiscard]] Buffer upload(const R &data) {
        auto sp = std::span{data};
        Buffer buf = create_buffer(static_cast<uint64_t>(sp.size_bytes()));
        buf.upload_bytes(std::as_bytes(sp));
        return buf;
    }

    [[nodiscard]] Buffer create_external_buffer(
        uint64_t size_bytes, HandleType handle_type = HandleType::Auto) {
        ensure_valid();
        PahoeBuffer *buf = pahoe_buf_create_external(ctx_, size_bytes, static_cast<int32_t>(handle_type));
        if (!buf) {
            detail::throw_last_error("pahoe_buf_create_external");
        }
        return Buffer(ctx_, buf);
    }

    [[nodiscard]] Buffer import_external_buffer(
        int32_t fd, uint64_t size_bytes, HandleType handle_type = HandleType::Auto) {
        ensure_valid();
        PahoeBuffer *buf = pahoe_buf_import_external(ctx_, fd, size_bytes, static_cast<int32_t>(handle_type));
        if (!buf) {
            detail::throw_last_error("pahoe_buf_import_external");
        }
        return Buffer(ctx_, buf);
    }

    /* --- Images & Samplers --- */
    [[nodiscard]] PahoeImageCaps query_image_support(const ImageDesc &desc) const {
        ensure_valid();
        const PahoeImageDesc c_desc = desc.to_c();
        PahoeImageCaps out{};
        if (pahoe_image_query_support(ctx_, &c_desc, &out) != 0) {
            detail::throw_last_error("pahoe_image_query_support");
        }
        return out;
    }

    [[nodiscard]] Image create_image(const ImageDesc &desc) {
        ensure_valid();
        const PahoeImageDesc c_desc = desc.to_c();
        PahoeImage *img = pahoe_image_create(ctx_, &c_desc);
        if (!img) {
            detail::throw_last_error("pahoe_image_create");
        }
        return Image(ctx_, img);
    }

    [[nodiscard]] Image import_image(const PahoeExternalImageDesc &desc) {
        ensure_valid();
        PahoeImage *img = pahoe_image_import(ctx_, &desc);
        if (!img) {
            detail::throw_last_error("pahoe_image_import");
        }
        return Image(ctx_, img);
    }

    [[nodiscard]] Image import_image(const ExternalImage &ext) {
        return import_image(ext.to_c());
    }

    [[nodiscard]] Sampler create_sampler(const SamplerDesc &desc = {}) {
        ensure_valid();
        const PahoeSamplerDesc c_desc = desc.to_c();
        PahoeSampler *smp = pahoe_sampler_create(ctx_, &c_desc);
        if (!smp) {
            detail::throw_last_error("pahoe_sampler_create");
        }
        return Sampler(ctx_, smp);
    }

    /* --- External Semaphores --- */
    [[nodiscard]] Semaphore create_external_semaphore(
        bool timeline,
        uint64_t initial_value,
        HandleType handle_type,
        UniqueFd *out_fd = nullptr) {
        ensure_valid();
        int32_t raw_fd = -1;
        PahoeSemaphore *sem = pahoe_sem_create_external(
            ctx_,
            timeline ? 1 : 0,
            initial_value,
            static_cast<int32_t>(handle_type),
            &raw_fd);
        if (!sem) {
            detail::throw_last_error("pahoe_sem_create_external");
        }
        UniqueFd owned(raw_fd);
        if (out_fd) {
            *out_fd = std::move(owned);
        }
        return Semaphore(ctx_, sem, timeline);
    }

    [[nodiscard]] Semaphore import_external_semaphore(bool timeline, HandleType handle_type, int32_t fd) {
        ensure_valid();
        PahoeSemaphore *sem = pahoe_sem_import_external(
            ctx_, timeline ? 1 : 0, static_cast<int32_t>(handle_type), fd);
        if (!sem) {
            detail::throw_last_error("pahoe_sem_import_external");
        }
        return Semaphore(ctx_, sem, timeline);
    }

    /* --- Kernels (legacy SSBO & M1 resource manifest) --- */
    [[nodiscard]] Kernel create_kernel(
        std::span<const uint32_t> spv_words,
        std::string_view entry_name,
        uint32_t num_buffers,
        uint32_t push_bytes = 0) {
        ensure_valid();
        const std::string entry(entry_name);
        PahoeKernel *k = pahoe_kernel_create(
            ctx_,
            spv_words.data(),
            spv_words.size_bytes(),
            entry.c_str(),
            num_buffers,
            push_bytes);
        if (!k) {
            detail::throw_last_error("pahoe_kernel_create");
        }
        return Kernel(ctx_, k, false);
    }

    [[nodiscard]] Kernel create_kernel(
        const CompiledSlang &compiled,
        std::string_view entry_name,
        uint32_t num_buffers,
        uint32_t push_bytes = 0) {
        if (!compiled.ok()) {
            throw Error("Device::create_kernel received invalid CompiledSlang");
        }
        return create_kernel(compiled.spirv_words(), entry_name, num_buffers, push_bytes);
    }

    [[nodiscard]] Kernel create_kernel_ex(
        std::span<const uint32_t> spv_words,
        std::string_view entry_name,
        std::span<const ResourceDesc> resources,
        uint32_t push_bytes = 0) {
        ensure_valid();
        std::vector<PahoeKernelResourceDesc> c_res;
        c_res.reserve(resources.size());
        for (const auto &r : resources) {
            c_res.push_back(r.to_c());
        }
        const std::string entry(entry_name);
        PahoeKernel *k = pahoe_kernel_create_ex(
            ctx_,
            spv_words.data(),
            spv_words.size_bytes(),
            entry.c_str(),
            c_res.empty() ? nullptr : c_res.data(),
            static_cast<uint32_t>(c_res.size()),
            push_bytes);
        if (!k) {
            detail::throw_last_error("pahoe_kernel_create_ex");
        }
        return Kernel(ctx_, k, true);
    }

    [[nodiscard]] Kernel create_kernel_ex(
        std::span<const uint32_t> spv_words,
        std::string_view entry_name,
        std::initializer_list<ResourceDesc> resources,
        uint32_t push_bytes = 0) {
        return create_kernel_ex(
            spv_words,
            entry_name,
            std::span<const ResourceDesc>{resources.begin(), resources.size()},
            push_bytes);
    }

    [[nodiscard]] Kernel create_kernel_ex(
        const CompiledSlang &compiled,
        std::string_view entry_name,
        std::span<const ResourceDesc> resources,
        uint32_t push_bytes = 0) {
        if (!compiled.ok()) {
            throw Error("Device::create_kernel_ex received invalid CompiledSlang");
        }
        return create_kernel_ex(compiled.spirv_words(), entry_name, resources, push_bytes);
    }

    [[nodiscard]] Kernel create_kernel_ex(
        const CompiledSlang &compiled,
        std::string_view entry_name,
        std::initializer_list<ResourceDesc> resources,
        uint32_t push_bytes = 0) {
        if (!compiled.ok()) {
            throw Error("Device::create_kernel_ex received invalid CompiledSlang");
        }
        return create_kernel_ex(
            compiled.spirv_words(),
            entry_name,
            std::span<const ResourceDesc>{resources.begin(), resources.size()},
            push_bytes);
    }

    /* Convenience inline-Slang helpers (require linking pahoe::pahoe_slang). */
    [[nodiscard]] Kernel compile_kernel(
        std::string_view module_name,
        std::string_view source,
        std::string_view entry_name,
        uint32_t num_buffers,
        uint32_t push_bytes = 0,
        std::span<const char *const> search_paths = {},
        std::span<const char *const> specialize_args = {},
        int32_t opt_level = 1) {
        CompiledSlang compiled =
            compile_slang(module_name, source, entry_name, search_paths, specialize_args, opt_level);
        return create_kernel(compiled, entry_name, num_buffers, push_bytes);
    }

    [[nodiscard]] Kernel compile_kernel_ex(
        std::string_view module_name,
        std::string_view source,
        std::string_view entry_name,
        std::span<const ResourceDesc> resources,
        uint32_t push_bytes = 0,
        std::span<const char *const> search_paths = {},
        std::span<const char *const> specialize_args = {},
        int32_t opt_level = 1) {
        CompiledSlang compiled =
            compile_slang(module_name, source, entry_name, search_paths, specialize_args, opt_level);
        return create_kernel_ex(compiled, entry_name, resources, push_bytes);
    }

    [[nodiscard]] Kernel compile_kernel_ex(
        std::string_view module_name,
        std::string_view source,
        std::string_view entry_name,
        std::initializer_list<ResourceDesc> resources,
        uint32_t push_bytes = 0,
        std::span<const char *const> search_paths = {},
        std::span<const char *const> specialize_args = {},
        int32_t opt_level = 1) {
        return compile_kernel_ex(
            module_name,
            source,
            entry_name,
            std::span<const ResourceDesc>{resources.begin(), resources.size()},
            push_bytes,
            search_paths,
            specialize_args,
            opt_level);
    }

private:
    void ensure_valid() const {
        if (!valid()) {
            throw Error("Device is closed or moved-from");
        }
    }

    PahoeContext *ctx_ = nullptr;
};

} // namespace pahoe
