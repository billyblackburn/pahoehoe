//! Minimal, zero-dependency Rust FFI wrapper over `libpahoe.so` (and optional `libpahoe_slang.so`).
//!
//! Every child handle (`Buffer`, `Image`, `Sampler`, `Semaphore`, `Kernel`) keeps an `Arc`
//! to the owning `DeviceInner`, so dropping `Device` early is completely memory-safe.

pub mod ffi;

use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::mem::{size_of, size_of_val};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr;
use std::slice;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn last_error(op: &str) -> Error {
    let msg = unsafe {
        let p = ffi::pahoe_last_error();
        if p.is_null() {
            "unknown error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Error(format!("{op}: {msg}"))
}

fn cstring(label: &str, s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error(format!("{label} contains interior NUL byte")))
}

/// Marker trait for plain-old-data types safe to copy across the GPU boundary.
///
/// # Safety
/// Implementors must have no uninitialized padding bytes or invalid bit patterns
/// and be safely copyable as raw bytes to/from Vulkan storage buffers or push constants.
pub unsafe trait Pod: Copy + 'static {}

unsafe impl Pod for u8 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleType {
    Auto = -1,
    DmaBuf = ffi::PAHOE_EXT_HANDLE_DMA_BUF,
    OpaqueFd = ffi::PAHOE_EXT_HANDLE_OPAQUE_FD,
    SyncFd = ffi::PAHOE_EXT_HANDLE_SYNC_FD,
}

impl HandleType {
    fn from_raw(v: i32) -> Self {
        match v {
            ffi::PAHOE_EXT_HANDLE_DMA_BUF => Self::DmaBuf,
            ffi::PAHOE_EXT_HANDLE_OPAQUE_FD => Self::OpaqueFd,
            ffi::PAHOE_EXT_HANDLE_SYNC_FD => Self::SyncFd,
            _ => Self::Auto,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Rgba8Unorm = ffi::PAHOE_IMAGE_FORMAT_RGBA8_UNORM,
    Rgba8Srgb = ffi::PAHOE_IMAGE_FORMAT_RGBA8_SRGB,
    Bgra8Unorm = ffi::PAHOE_IMAGE_FORMAT_BGRA8_UNORM,
    R8Unorm = ffi::PAHOE_IMAGE_FORMAT_R8_UNORM,
    Rg8Unorm = ffi::PAHOE_IMAGE_FORMAT_RG8_UNORM,
    Rgba16Sfloat = ffi::PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT,
    R32Sfloat = ffi::PAHOE_IMAGE_FORMAT_R32_SFLOAT,
    Rgba32Sfloat = ffi::PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT,
    Nv12 = ffi::PAHOE_IMAGE_FORMAT_NV12,
}

impl ImageFormat {
    fn from_raw(v: i32) -> Self {
        match v {
            ffi::PAHOE_IMAGE_FORMAT_RGBA8_UNORM => Self::Rgba8Unorm,
            ffi::PAHOE_IMAGE_FORMAT_RGBA8_SRGB => Self::Rgba8Srgb,
            ffi::PAHOE_IMAGE_FORMAT_BGRA8_UNORM => Self::Bgra8Unorm,
            ffi::PAHOE_IMAGE_FORMAT_R8_UNORM => Self::R8Unorm,
            ffi::PAHOE_IMAGE_FORMAT_RG8_UNORM => Self::Rg8Unorm,
            ffi::PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT => Self::Rgba16Sfloat,
            ffi::PAHOE_IMAGE_FORMAT_R32_SFLOAT => Self::R32Sfloat,
            ffi::PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT => Self::Rgba32Sfloat,
            ffi::PAHOE_IMAGE_FORMAT_NV12 => Self::Nv12,
            _ => Self::Rgba8Unorm,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTiling {
    Auto = ffi::PAHOE_IMAGE_TILING_AUTO,
    Linear = ffi::PAHOE_IMAGE_TILING_LINEAR,
    Optimal = ffi::PAHOE_IMAGE_TILING_OPTIMAL,
    DrmModifier = ffi::PAHOE_IMAGE_TILING_DRM_MODIFIER,
}

impl ImageTiling {
    fn from_raw(v: i32) -> Self {
        match v {
            ffi::PAHOE_IMAGE_TILING_LINEAR => Self::Linear,
            ffi::PAHOE_IMAGE_TILING_OPTIMAL => Self::Optimal,
            ffi::PAHOE_IMAGE_TILING_DRM_MODIFIER => Self::DrmModifier,
            _ => Self::Auto,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest = ffi::PAHOE_FILTER_NEAREST,
    Linear = ffi::PAHOE_FILTER_LINEAR,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressMode {
    Repeat = ffi::PAHOE_ADDRESS_REPEAT,
    MirroredRepeat = ffi::PAHOE_ADDRESS_MIRRORED_REPEAT,
    ClampToEdge = ffi::PAHOE_ADDRESS_CLAMP_TO_EDGE,
    ClampToBorder = ffi::PAHOE_ADDRESS_CLAMP_TO_BORDER,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    StorageBuffer = ffi::PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER,
    SampledImage = ffi::PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE,
    StorageImage = ffi::PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE,
    Sampler = ffi::PAHOE_KERNEL_RESOURCE_SAMPLER,
    CombinedImageSampler = ffi::PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER,
}

pub mod image_usage {
    pub const TRANSFER_SRC: u32 = crate::ffi::PAHOE_IMAGE_USAGE_TRANSFER_SRC;
    pub const TRANSFER_DST: u32 = crate::ffi::PAHOE_IMAGE_USAGE_TRANSFER_DST;
    pub const SAMPLED: u32 = crate::ffi::PAHOE_IMAGE_USAGE_SAMPLED;
    pub const STORAGE: u32 = crate::ffi::PAHOE_IMAGE_USAGE_STORAGE;
    pub const DEFAULT: u32 = crate::ffi::PAHOE_IMAGE_USAGE_DEFAULT;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Grid {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    pub const fn linear(n: u64, block: u32) -> Self {
        if n == 0 {
            return Self { x: 0, y: 1, z: 1 };
        }
        let safe_block = if block == 0 { 1 } else { block } as u64;
        Self {
            x: n.div_ceil(safe_block) as u32,
            y: 1,
            z: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,
    pub usage: u32,
    pub tiling: ImageTiling,
    pub drm_modifier: u64,
    pub handle_type: HandleType,
    pub plane_count: u32,
    pub plane_layouts: [ffi::PahoeImagePlaneLayout; ffi::PAHOE_IMAGE_MAX_PLANES],
}

impl Default for ImageDesc {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            format: ImageFormat::Rgba8Unorm,
            usage: image_usage::DEFAULT,
            tiling: ImageTiling::Auto,
            drm_modifier: 0,
            handle_type: HandleType::Auto,
            plane_count: 0,
            plane_layouts: [ffi::PahoeImagePlaneLayout::default(); ffi::PAHOE_IMAGE_MAX_PLANES],
        }
    }
}

impl ImageDesc {
    pub fn to_c(&self) -> ffi::PahoeImageDesc {
        ffi::PahoeImageDesc {
            width: self.width,
            height: self.height,
            format: self.format as i32,
            usage: self.usage,
            tiling: self.tiling as i32,
            drm_modifier: self.drm_modifier,
            handle_type: self.handle_type as i32,
            plane_count: self.plane_count,
            plane_layouts: self.plane_layouts,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SamplerDesc {
    pub mag_filter: Filter,
    pub min_filter: Filter,
    pub mipmap_mode: Filter,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub min_lod: f32,
    pub max_lod: f32,
    pub anisotropy_enable: bool,
    pub max_anisotropy: f32,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mipmap_mode: Filter::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            min_lod: 0.0,
            max_lod: 0.0,
            anisotropy_enable: false,
            max_anisotropy: 1.0,
        }
    }
}

impl SamplerDesc {
    pub fn to_c(&self) -> ffi::PahoeSamplerDesc {
        ffi::PahoeSamplerDesc {
            mag_filter: self.mag_filter as i32,
            min_filter: self.min_filter as i32,
            mipmap_mode: self.mipmap_mode as i32,
            address_u: self.address_u as i32,
            address_v: self.address_v as i32,
            address_w: self.address_w as i32,
            reserved: 0,
            min_lod: self.min_lod,
            max_lod: self.max_lod,
            anisotropy_enable: i32::from(self.anisotropy_enable),
            max_anisotropy: self.max_anisotropy,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    pub binding: u32,
    pub set: u32,
    pub kind: ResourceKind,
    pub flags: u32,
}

impl ResourceDesc {
    pub const fn storage_buffer(binding: u32) -> Self {
        Self {
            binding,
            set: ffi::PAHOE_DESCRIPTOR_SET,
            kind: ResourceKind::StorageBuffer,
            flags: 0,
        }
    }

    pub const fn sampled_image(binding: u32) -> Self {
        Self {
            binding,
            set: ffi::PAHOE_DESCRIPTOR_SET,
            kind: ResourceKind::SampledImage,
            flags: 0,
        }
    }

    pub const fn storage_image(binding: u32) -> Self {
        Self {
            binding,
            set: ffi::PAHOE_DESCRIPTOR_SET,
            kind: ResourceKind::StorageImage,
            flags: 0,
        }
    }

    pub const fn sampler(binding: u32) -> Self {
        Self {
            binding,
            set: ffi::PAHOE_DESCRIPTOR_SET,
            kind: ResourceKind::Sampler,
            flags: 0,
        }
    }

    pub const fn combined_image_sampler(binding: u32) -> Self {
        Self {
            binding,
            set: ffi::PAHOE_DESCRIPTOR_SET,
            kind: ResourceKind::CombinedImageSampler,
            flags: 0,
        }
    }

    pub const fn to_c(self) -> ffi::PahoeKernelResourceDesc {
        ffi::PahoeKernelResourceDesc {
            binding: self.binding,
            set: self.set,
            kind: self.kind as i32,
            flags: self.flags,
        }
    }
}

#[derive(Debug)]
pub struct ExternalBuffer {
    pub fd: OwnedFd,
    pub handle_type: HandleType,
    pub dedicated_allocation: bool,
    pub is_copied: bool,
    pub size: u64,
    pub allocation_size: u64,
    pub device_uuid: [u8; 16],
}

#[derive(Debug)]
pub struct ExternalImage {
    pub fd: OwnedFd,
    pub handle_type: HandleType,
    pub format: ImageFormat,
    pub tiling: ImageTiling,
    pub width: u32,
    pub height: u32,
    pub usage: u32,
    pub plane_count: u32,
    pub drm_modifier: u64,
    pub allocation_size: u64,
    pub plane_layouts: [ffi::PahoeImagePlaneLayout; ffi::PAHOE_IMAGE_MAX_PLANES],
    pub device_uuid: [u8; 16],
}

impl ExternalImage {
    /// Borrows `self.fd`; `ExternalImage` retains ownership of the descriptor.
    pub fn to_c(&self) -> ffi::PahoeExternalImageDesc {
        ffi::PahoeExternalImageDesc {
            fd: self.fd.as_raw_fd(),
            handle_type: self.handle_type as i32,
            format: self.format as i32,
            tiling: self.tiling as i32,
            width: self.width,
            height: self.height,
            usage: self.usage,
            plane_count: self.plane_count,
            drm_modifier: self.drm_modifier,
            allocation_size: self.allocation_size,
            plane_layouts: self.plane_layouts,
            device_uuid: self.device_uuid,
        }
    }
}

#[cfg(feature = "slang")]
pub struct CompiledSlang {
    raw: *mut ffi::PahoeSlangOutput,
}

#[cfg(feature = "slang")]
impl CompiledSlang {
    pub fn ok(&self) -> bool {
        unsafe { !self.raw.is_null() && (*self.raw).ok != 0 }
    }

    pub fn spirv_bytes(&self) -> &[u8] {
        unsafe {
            if self.raw.is_null() || (*self.raw).spv_bytes.is_null() || (*self.raw).spv_size == 0 {
                return &[];
            }
            slice::from_raw_parts((*self.raw).spv_bytes, (*self.raw).spv_size)
        }
    }

    pub fn spirv_words(&self) -> Result<Vec<u32>> {
        let bytes = self.spirv_bytes();
        if bytes.len() % size_of::<u32>() != 0 {
            return Err(Error(
                "Slang output SPIR-V byte length is not a multiple of 4".to_string(),
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn reflection_json(&self) -> &str {
        unsafe {
            if self.raw.is_null() || (*self.raw).reflection_json.is_null() {
                ""
            } else {
                CStr::from_ptr((*self.raw).reflection_json)
                    .to_str()
                    .unwrap_or("")
            }
        }
    }

    pub fn diagnostics(&self) -> &str {
        unsafe {
            if self.raw.is_null() || (*self.raw).diagnostics.is_null() {
                ""
            } else {
                CStr::from_ptr((*self.raw).diagnostics)
                    .to_str()
                    .unwrap_or("")
            }
        }
    }
}

#[cfg(feature = "slang")]
impl Drop for CompiledSlang {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::pahoe_slang_free_output(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

#[cfg(feature = "slang")]
pub fn try_compile_slang(
    module_name: &str,
    source: &str,
    entry: &str,
    search_paths: &[&str],
    specialize_args: &[&str],
    opt_level: i32,
) -> Result<CompiledSlang> {
    let mod_c = cstring("module_name", module_name)?;
    let src_c = cstring("source", source)?;
    let entry_c = cstring("entry", entry)?;
    let search_c: Vec<CString> = search_paths
        .iter()
        .map(|s| cstring("search_path", s))
        .collect::<Result<_>>()?;
    let search_ptrs: Vec<*const std::ffi::c_char> = search_c.iter().map(|s| s.as_ptr()).collect();
    let spec_c: Vec<CString> = specialize_args
        .iter()
        .map(|s| cstring("specialize_arg", s))
        .collect::<Result<_>>()?;
    let spec_ptrs: Vec<*const std::ffi::c_char> = spec_c.iter().map(|s| s.as_ptr()).collect();

    let raw = unsafe {
        if spec_ptrs.is_empty() && opt_level == 1 {
            ffi::pahoe_slang_compile_source(
                mod_c.as_ptr(),
                src_c.as_ptr(),
                entry_c.as_ptr(),
                if search_ptrs.is_empty() {
                    ptr::null()
                } else {
                    search_ptrs.as_ptr()
                },
                search_ptrs.len() as u32,
            )
        } else {
            ffi::pahoe_slang_compile_source_ex(
                mod_c.as_ptr(),
                src_c.as_ptr(),
                entry_c.as_ptr(),
                if search_ptrs.is_empty() {
                    ptr::null()
                } else {
                    search_ptrs.as_ptr()
                },
                search_ptrs.len() as u32,
                if spec_ptrs.is_empty() {
                    ptr::null()
                } else {
                    spec_ptrs.as_ptr()
                },
                spec_ptrs.len() as u32,
                opt_level,
            )
        }
    };
    if raw.is_null() {
        return Err(last_error("pahoe_slang_compile_source"));
    }
    Ok(CompiledSlang { raw })
}

#[cfg(feature = "slang")]
pub fn compile_slang(module_name: &str, source: &str, entry: &str) -> Result<CompiledSlang> {
    let out = try_compile_slang(module_name, source, entry, &[], &[], 1)?;
    if !out.ok() {
        return Err(Error(format!(
            "Slang compile failed for entry '{entry}':\n{}",
            out.diagnostics()
        )));
    }
    Ok(out)
}

struct DeviceInner {
    ctx: *mut ffi::PahoeContext,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { ffi::pahoe_ctx_destroy(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}

/// Handle to a Vulkan compute device context.
///
/// Cloning is cheap (shares the underlying `Arc`). Child handles also keep the
/// context alive, so dropping `Device` before buffers/images/kernels is safe.
#[derive(Clone)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

impl Device {
    pub fn count() -> i32 {
        unsafe { ffi::pahoe_device_count() }
    }

    pub fn new(device_index: i32) -> Result<Self> {
        let ctx = unsafe { ffi::pahoe_ctx_create(device_index) };
        if ctx.is_null() {
            return Err(last_error("pahoe_ctx_create"));
        }
        Ok(Self {
            inner: Arc::new(DeviceInner { ctx }),
        })
    }

    pub fn raw(&self) -> *mut ffi::PahoeContext {
        self.inner.ctx
    }

    pub fn name(&self) -> String {
        unsafe {
            let p = ffi::pahoe_device_name(self.inner.ctx);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn api_version(&self) -> u32 {
        unsafe { ffi::pahoe_device_api_version(self.inner.ctx) }
    }

    pub fn info(&self) -> Result<ffi::PahoeDeviceInfo> {
        let mut out = ffi::PahoeDeviceInfo::default();
        if unsafe { ffi::pahoe_device_info(self.inner.ctx, &mut out) } != 0 {
            return Err(last_error("pahoe_device_info"));
        }
        Ok(out)
    }

    pub fn memory_info(&self) -> Result<ffi::PahoeMemoryInfo> {
        let mut out = ffi::PahoeMemoryInfo::default();
        if unsafe { ffi::pahoe_device_memory_info(self.inner.ctx, &mut out) } != 0 {
            return Err(last_error("pahoe_device_memory_info"));
        }
        Ok(out)
    }

    pub fn external_memory_caps(&self) -> Result<ffi::PahoeExternalMemoryCaps> {
        let mut out = ffi::PahoeExternalMemoryCaps::default();
        if unsafe { ffi::pahoe_device_external_memory_caps(self.inner.ctx, &mut out) } != 0 {
            return Err(last_error("pahoe_device_external_memory_caps"));
        }
        Ok(out)
    }

    pub fn reset_peak_memory(&self) {
        unsafe { ffi::pahoe_reset_peak_memory(self.inner.ctx) };
    }

    pub fn trim_pool(&self) {
        unsafe { ffi::pahoe_trim_pool(self.inner.ctx) };
    }

    pub fn flush(&self) -> Result<()> {
        if unsafe { ffi::pahoe_flush(self.inner.ctx) } != 0 {
            return Err(last_error("pahoe_flush"));
        }
        Ok(())
    }

    pub fn flush_sync(
        &self,
        wait_sem: Option<&Semaphore>,
        wait_value: u64,
        signal_sem: Option<&Semaphore>,
        signal_value: u64,
        wait: bool,
    ) -> Result<()> {
        let rc = unsafe {
            ffi::pahoe_flush_sync(
                self.inner.ctx,
                wait_sem.map_or(ptr::null_mut(), Semaphore::raw),
                wait_value,
                signal_sem.map_or(ptr::null_mut(), Semaphore::raw),
                signal_value,
                i32::from(wait),
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_flush_sync"));
        }
        Ok(())
    }

    pub fn create_buffer(&self, size_bytes: u64) -> Result<Buffer> {
        let buf = unsafe { ffi::pahoe_buf_create(self.inner.ctx, size_bytes) };
        if buf.is_null() {
            return Err(last_error("pahoe_buf_create"));
        }
        Ok(Buffer {
            dev: Arc::clone(&self.inner),
            buf,
        })
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<Buffer> {
        let mut buf = self.create_buffer(data.len() as u64)?;
        buf.upload_bytes(data)?;
        Ok(buf)
    }

    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let bytes = unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
        self.upload_bytes(bytes)
    }

    pub fn create_external_buffer(
        &self,
        size_bytes: u64,
        handle_type: HandleType,
    ) -> Result<Buffer> {
        let buf =
            unsafe { ffi::pahoe_buf_create_external(self.inner.ctx, size_bytes, handle_type as i32) };
        if buf.is_null() {
            return Err(last_error("pahoe_buf_create_external"));
        }
        Ok(Buffer {
            dev: Arc::clone(&self.inner),
            buf,
        })
    }

    /// Borrows `fd` (the runtime duplicates it internally).
    pub fn import_external_buffer(
        &self,
        fd: RawFd,
        size_bytes: u64,
        handle_type: HandleType,
    ) -> Result<Buffer> {
        let buf = unsafe {
            ffi::pahoe_buf_import_external(self.inner.ctx, fd, size_bytes, handle_type as i32)
        };
        if buf.is_null() {
            return Err(last_error("pahoe_buf_import_external"));
        }
        Ok(Buffer {
            dev: Arc::clone(&self.inner),
            buf,
        })
    }

    pub fn query_image_support(&self, desc: &ImageDesc) -> Result<ffi::PahoeImageCaps> {
        let c_desc = desc.to_c();
        let mut out = ffi::PahoeImageCaps::default();
        if unsafe { ffi::pahoe_image_query_support(self.inner.ctx, &c_desc, &mut out) } != 0 {
            return Err(last_error("pahoe_image_query_support"));
        }
        Ok(out)
    }

    pub fn create_image(&self, desc: &ImageDesc) -> Result<Image> {
        let c_desc = desc.to_c();
        let image = unsafe { ffi::pahoe_image_create(self.inner.ctx, &c_desc) };
        if image.is_null() {
            return Err(last_error("pahoe_image_create"));
        }
        Ok(Image {
            dev: Arc::clone(&self.inner),
            image,
        })
    }

    pub fn import_image(&self, ext: &ExternalImage) -> Result<Image> {
        let c_desc = ext.to_c();
        let image = unsafe { ffi::pahoe_image_import(self.inner.ctx, &c_desc) };
        if image.is_null() {
            return Err(last_error("pahoe_image_import"));
        }
        Ok(Image {
            dev: Arc::clone(&self.inner),
            image,
        })
    }

    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let c_desc = desc.to_c();
        let sampler = unsafe { ffi::pahoe_sampler_create(self.inner.ctx, &c_desc) };
        if sampler.is_null() {
            return Err(last_error("pahoe_sampler_create"));
        }
        Ok(Sampler {
            dev: Arc::clone(&self.inner),
            sampler,
        })
    }

    pub fn create_external_semaphore(
        &self,
        timeline: bool,
        initial_value: u64,
        handle_type: HandleType,
    ) -> Result<(Semaphore, Option<OwnedFd>)> {
        let mut raw_fd: i32 = -1;
        let sem = unsafe {
            ffi::pahoe_sem_create_external(
                self.inner.ctx,
                i32::from(timeline),
                initial_value,
                handle_type as i32,
                &mut raw_fd,
            )
        };
        if sem.is_null() {
            return Err(last_error("pahoe_sem_create_external"));
        }
        let owned = if raw_fd >= 0 {
            Some(unsafe { OwnedFd::from_raw_fd(raw_fd) })
        } else {
            None
        };
        Ok((
            Semaphore {
                dev: Arc::clone(&self.inner),
                sem,
                timeline,
            },
            owned,
        ))
    }

    /// Borrows `fd` (pass `None` for an already-signaled `SYNC_FD` semaphore).
    pub fn import_external_semaphore(
        &self,
        timeline: bool,
        handle_type: HandleType,
        fd: Option<RawFd>,
    ) -> Result<Semaphore> {
        let raw_fd = fd.unwrap_or(-1);
        let sem = unsafe {
            ffi::pahoe_sem_import_external(
                self.inner.ctx,
                i32::from(timeline),
                handle_type as i32,
                raw_fd,
            )
        };
        if sem.is_null() {
            return Err(last_error("pahoe_sem_import_external"));
        }
        Ok(Semaphore {
            dev: Arc::clone(&self.inner),
            sem,
            timeline,
        })
    }

    pub fn create_kernel(
        &self,
        spv_words: &[u32],
        entry: &str,
        num_buffers: u32,
        push_bytes: u32,
    ) -> Result<Kernel> {
        let entry_c = cstring("entry", entry)?;
        let kernel = unsafe {
            ffi::pahoe_kernel_create(
                self.inner.ctx,
                spv_words.as_ptr(),
                size_of_val(spv_words),
                entry_c.as_ptr(),
                num_buffers,
                push_bytes,
            )
        };
        if kernel.is_null() {
            return Err(last_error("pahoe_kernel_create"));
        }
        Ok(Kernel {
            dev: Arc::clone(&self.inner),
            kernel,
            uses_resources: false,
        })
    }

    pub fn create_kernel_ex(
        &self,
        spv_words: &[u32],
        entry: &str,
        resources: &[ResourceDesc],
        push_bytes: u32,
    ) -> Result<Kernel> {
        let entry_c = cstring("entry", entry)?;
        let c_res: Vec<ffi::PahoeKernelResourceDesc> =
            resources.iter().map(|r| r.to_c()).collect();
        let kernel = unsafe {
            ffi::pahoe_kernel_create_ex(
                self.inner.ctx,
                spv_words.as_ptr(),
                size_of_val(spv_words),
                entry_c.as_ptr(),
                if c_res.is_empty() {
                    ptr::null()
                } else {
                    c_res.as_ptr()
                },
                c_res.len() as u32,
                push_bytes,
            )
        };
        if kernel.is_null() {
            return Err(last_error("pahoe_kernel_create_ex"));
        }
        Ok(Kernel {
            dev: Arc::clone(&self.inner),
            kernel,
            uses_resources: true,
        })
    }

    #[cfg(feature = "slang")]
    pub fn compile_kernel(
        &self,
        module_name: &str,
        source: &str,
        entry: &str,
        num_buffers: u32,
        push_bytes: u32,
    ) -> Result<Kernel> {
        let compiled = compile_slang(module_name, source, entry)?;
        let words = compiled.spirv_words()?;
        self.create_kernel(&words, entry, num_buffers, push_bytes)
    }

    #[cfg(feature = "slang")]
    pub fn compile_kernel_ex(
        &self,
        module_name: &str,
        source: &str,
        entry: &str,
        resources: &[ResourceDesc],
        push_bytes: u32,
    ) -> Result<Kernel> {
        let compiled = compile_slang(module_name, source, entry)?;
        let words = compiled.spirv_words()?;
        self.create_kernel_ex(&words, entry, resources, push_bytes)
    }
}

pub struct Buffer {
    dev: Arc<DeviceInner>,
    buf: *mut ffi::PahoeBuffer,
}

impl Buffer {
    pub fn raw(&self) -> *mut ffi::PahoeBuffer {
        self.buf
    }

    pub fn size_bytes(&self) -> u64 {
        unsafe { ffi::pahoe_buf_size(self.buf) }
    }

    pub fn is_device_local(&self) -> bool {
        unsafe { ffi::pahoe_buf_is_device_local(self.buf) != 0 }
    }

    pub fn is_external(&self) -> bool {
        unsafe { ffi::pahoe_buf_is_external(self.buf) != 0 }
    }

    pub fn upload_bytes(&mut self, src: &[u8]) -> Result<()> {
        if src.len() as u64 > self.size_bytes() {
            return Err(Error(format!(
                "Buffer::upload_bytes size {} exceeds capacity {}",
                src.len(),
                self.size_bytes()
            )));
        }
        let rc = unsafe {
            ffi::pahoe_buf_upload(
                self.dev.ctx,
                self.buf,
                src.as_ptr().cast::<c_void>(),
                src.len() as u64,
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_buf_upload"));
        }
        Ok(())
    }

    pub fn download_bytes(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() as u64 > self.size_bytes() {
            return Err(Error(format!(
                "Buffer::download_bytes size {} exceeds capacity {}",
                dst.len(),
                self.size_bytes()
            )));
        }
        let rc = unsafe {
            ffi::pahoe_buf_download(
                self.dev.ctx,
                self.buf,
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len() as u64,
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_buf_download"));
        }
        Ok(())
    }

    pub fn upload<T: Pod>(&mut self, src: &[T]) -> Result<()> {
        let bytes = unsafe { slice::from_raw_parts(src.as_ptr().cast::<u8>(), size_of_val(src)) };
        self.upload_bytes(bytes)
    }

    pub fn download<T: Pod>(&self, dst: &mut [T]) -> Result<()> {
        let bytes =
            unsafe { slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), size_of_val(dst)) };
        self.download_bytes(bytes)
    }

    pub fn to_vec<T: Pod>(&self) -> Result<Vec<T>> {
        let elem_size = size_of::<T>();
        let bytes = self.size_bytes() as usize;
        if elem_size == 0 || bytes % elem_size != 0 {
            return Err(Error(format!(
                "Buffer::to_vec byte size {bytes} is not divisible by sizeof(T)={elem_size}"
            )));
        }
        let mut out = vec![unsafe { std::mem::zeroed::<T>() }; bytes / elem_size];
        self.download(&mut out)?;
        Ok(out)
    }

    pub fn export_external(
        &mut self,
        handle_type: HandleType,
        force_copy: bool,
    ) -> Result<ExternalBuffer> {
        let mut desc = ffi::PahoeExternalBufferDesc {
            fd: -1,
            ..Default::default()
        };
        let rc = unsafe {
            ffi::pahoe_buf_export_external(
                self.dev.ctx,
                self.buf,
                handle_type as i32,
                i32::from(force_copy),
                &mut desc,
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_buf_export_external"));
        }
        if desc.fd < 0 {
            return Err(Error(
                "pahoe_buf_export_external returned invalid fd".to_string(),
            ));
        }
        Ok(ExternalBuffer {
            fd: unsafe { OwnedFd::from_raw_fd(desc.fd) },
            handle_type: HandleType::from_raw(desc.handle_type),
            dedicated_allocation: desc.dedicated_allocation != 0,
            is_copied: desc.is_copied != 0,
            size: desc.size,
            allocation_size: desc.allocation_size,
            device_uuid: desc.device_uuid,
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.buf.is_null() {
            unsafe { ffi::pahoe_buf_destroy(self.dev.ctx, self.buf) };
            self.buf = ptr::null_mut();
        }
    }
}

pub struct Sampler {
    dev: Arc<DeviceInner>,
    sampler: *mut ffi::PahoeSampler,
}

impl Sampler {
    pub fn raw(&self) -> *mut ffi::PahoeSampler {
        self.sampler
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        if !self.sampler.is_null() {
            unsafe { ffi::pahoe_sampler_destroy(self.dev.ctx, self.sampler) };
            self.sampler = ptr::null_mut();
        }
    }
}

pub struct Image {
    dev: Arc<DeviceInner>,
    image: *mut ffi::PahoeImage,
}

impl Image {
    pub fn raw(&self) -> *mut ffi::PahoeImage {
        self.image
    }

    pub fn width(&self) -> u32 {
        unsafe { ffi::pahoe_image_width(self.image) as u32 }
    }

    pub fn height(&self) -> u32 {
        unsafe { ffi::pahoe_image_height(self.image) as u32 }
    }

    pub fn format(&self) -> ImageFormat {
        ImageFormat::from_raw(unsafe { ffi::pahoe_image_format(self.image) })
    }

    pub fn tiling(&self) -> ImageTiling {
        ImageTiling::from_raw(unsafe { ffi::pahoe_image_tiling(self.image) })
    }

    pub fn handle_type(&self) -> HandleType {
        HandleType::from_raw(unsafe { ffi::pahoe_image_handle_type(self.image) })
    }

    pub fn usage(&self) -> u32 {
        unsafe { ffi::pahoe_image_usage(self.image) }
    }

    pub fn drm_modifier(&self) -> u64 {
        unsafe { ffi::pahoe_image_drm_modifier(self.image) }
    }

    pub fn plane_count(&self) -> u32 {
        unsafe { ffi::pahoe_image_plane_count(self.image) as u32 }
    }

    pub fn plane_nbytes(&self, plane: u32) -> u64 {
        unsafe { ffi::pahoe_image_plane_nbytes(self.image, plane) }
    }

    pub fn allocation_size(&self) -> u64 {
        unsafe { ffi::pahoe_image_allocation_size(self.image) }
    }

    pub fn plane_layout(&self, plane: u32) -> Result<ffi::PahoeImagePlaneLayout> {
        let mut out = ffi::PahoeImagePlaneLayout::default();
        if unsafe { ffi::pahoe_image_plane_layout(self.image, plane, &mut out) } != 0 {
            return Err(last_error("pahoe_image_plane_layout"));
        }
        Ok(out)
    }

    pub fn copy_from(&mut self, src: &Buffer, plane: u32, buffer_offset: u64) -> Result<()> {
        let rc = unsafe {
            ffi::pahoe_image_copy_from_buffer(
                self.dev.ctx,
                self.image,
                plane,
                src.buf,
                buffer_offset,
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_image_copy_from_buffer"));
        }
        Ok(())
    }

    pub fn copy_to(&self, dst: &mut Buffer, plane: u32, buffer_offset: u64) -> Result<()> {
        let rc = unsafe {
            ffi::pahoe_image_copy_to_buffer(self.dev.ctx, self.image, plane, dst.buf, buffer_offset)
        };
        if rc != 0 {
            return Err(last_error("pahoe_image_copy_to_buffer"));
        }
        Ok(())
    }

    pub fn export_external(&mut self, handle_type: HandleType) -> Result<ExternalImage> {
        let mut desc = ffi::PahoeExternalImageDesc {
            fd: -1,
            ..Default::default()
        };
        let rc = unsafe {
            ffi::pahoe_image_export(self.dev.ctx, self.image, handle_type as i32, &mut desc)
        };
        if rc != 0 {
            return Err(last_error("pahoe_image_export"));
        }
        if desc.fd < 0 {
            return Err(Error("pahoe_image_export returned invalid fd".to_string()));
        }
        Ok(ExternalImage {
            fd: unsafe { OwnedFd::from_raw_fd(desc.fd) },
            handle_type: HandleType::from_raw(desc.handle_type),
            format: ImageFormat::from_raw(desc.format),
            tiling: ImageTiling::from_raw(desc.tiling),
            width: desc.width,
            height: desc.height,
            usage: desc.usage,
            plane_count: desc.plane_count,
            drm_modifier: desc.drm_modifier,
            allocation_size: desc.allocation_size,
            plane_layouts: desc.plane_layouts,
            device_uuid: desc.device_uuid,
        })
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        if !self.image.is_null() {
            unsafe { ffi::pahoe_image_destroy(self.dev.ctx, self.image) };
            self.image = ptr::null_mut();
        }
    }
}

pub struct Semaphore {
    dev: Arc<DeviceInner>,
    sem: *mut ffi::PahoeSemaphore,
    timeline: bool,
}

impl Semaphore {
    pub fn raw(&self) -> *mut ffi::PahoeSemaphore {
        self.sem
    }

    pub fn is_timeline(&self) -> bool {
        self.timeline
    }

    /// Exports a `SYNC_FD`. Returns `Ok(None)` when the binary semaphore is already signaled.
    pub fn export_sync_fd(&mut self) -> Result<Option<OwnedFd>> {
        let mut fd: i32 = -1;
        if unsafe { ffi::pahoe_sem_export_sync_fd(self.dev.ctx, self.sem, &mut fd) } != 0 {
            return Err(last_error("pahoe_sem_export_sync_fd"));
        }
        if fd >= 0 {
            Ok(Some(unsafe { OwnedFd::from_raw_fd(fd) }))
        } else {
            Ok(None)
        }
    }

    /// Borrows `fd` (pass `None` for already signaled).
    pub fn import_sync_fd(&mut self, fd: Option<RawFd>) -> Result<()> {
        let raw_fd = fd.unwrap_or(-1);
        if unsafe { ffi::pahoe_sem_import_sync_fd(self.dev.ctx, self.sem, raw_fd) } != 0 {
            return Err(last_error("pahoe_sem_import_sync_fd"));
        }
        Ok(())
    }
}

impl Drop for Semaphore {
    fn drop(&mut self) {
        if !self.sem.is_null() {
            unsafe { ffi::pahoe_sem_destroy(self.dev.ctx, self.sem) };
            self.sem = ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
pub enum KernelArg<'a> {
    Buffer(&'a Buffer),
    Image(&'a Image, u32),
    Sampler(&'a Sampler),
    Combined(&'a Image, &'a Sampler, u32),
}

impl<'a> From<&'a Buffer> for KernelArg<'a> {
    fn from(buf: &'a Buffer) -> Self {
        Self::Buffer(buf)
    }
}

impl<'a> From<&'a Image> for KernelArg<'a> {
    fn from(img: &'a Image) -> Self {
        Self::Image(img, 0)
    }
}

impl<'a> From<&'a Sampler> for KernelArg<'a> {
    fn from(smp: &'a Sampler) -> Self {
        Self::Sampler(smp)
    }
}

pub struct Kernel {
    dev: Arc<DeviceInner>,
    kernel: *mut ffi::PahoeKernel,
    uses_resources: bool,
}

impl Kernel {
    pub fn raw(&self) -> *mut ffi::PahoeKernel {
        self.kernel
    }

    pub fn uses_resources(&self) -> bool {
        self.uses_resources
    }

    pub fn dispatch(
        &self,
        args: &[KernelArg<'_>],
        push_bytes: Option<&[u8]>,
        grid: Grid,
    ) -> Result<()> {
        let (push_ptr, push_len) = match push_bytes {
            Some(b) => {
                if b.len() as u32 > ffi::PAHOE_MAX_PUSH_BYTES {
                    return Err(Error(format!(
                        "push_bytes ({}) exceeds PAHOE_MAX_PUSH_BYTES ({})",
                        b.len(),
                        ffi::PAHOE_MAX_PUSH_BYTES
                    )));
                }
                (b.as_ptr().cast::<c_void>(), b.len() as u32)
            }
            None => (ptr::null(), 0),
        };

        if self.uses_resources {
            let c_args: Vec<ffi::PahoeKernelArg> = args
                .iter()
                .map(|a| match *a {
                    KernelArg::Buffer(b) => ffi::PahoeKernelArg {
                        resource: b.buf.cast::<c_void>(),
                        image_plane: 0,
                        reserved: 0,
                        sampler: ptr::null(),
                    },
                    KernelArg::Image(img, plane) => ffi::PahoeKernelArg {
                        resource: img.image.cast::<c_void>(),
                        image_plane: plane,
                        reserved: 0,
                        sampler: ptr::null(),
                    },
                    KernelArg::Sampler(s) => ffi::PahoeKernelArg {
                        resource: s.sampler.cast::<c_void>(),
                        image_plane: 0,
                        reserved: 0,
                        sampler: ptr::null(),
                    },
                    KernelArg::Combined(img, s, plane) => ffi::PahoeKernelArg {
                        resource: img.image.cast::<c_void>(),
                        image_plane: plane,
                        reserved: 0,
                        sampler: s.sampler.cast::<c_void>(),
                    },
                })
                .collect();
            let rc = unsafe {
                ffi::pahoe_dispatch_resources(
                    self.dev.ctx,
                    self.kernel,
                    if c_args.is_empty() {
                        ptr::null()
                    } else {
                        c_args.as_ptr()
                    },
                    c_args.len() as u32,
                    push_ptr,
                    push_len,
                    grid.x,
                    grid.y,
                    grid.z,
                )
            };
            if rc != 0 {
                return Err(last_error("pahoe_dispatch_resources"));
            }
            return Ok(());
        }

        let mut bufs: Vec<*mut ffi::PahoeBuffer> = Vec::with_capacity(args.len());
        for a in args {
            match *a {
                KernelArg::Buffer(b) => bufs.push(b.buf),
                _ => {
                    return Err(Error(
                        "Legacy SSBO kernel requires KernelArg::Buffer arguments".to_string(),
                    ));
                }
            }
        }
        let rc = unsafe {
            ffi::pahoe_dispatch(
                self.dev.ctx,
                self.kernel,
                if bufs.is_empty() {
                    ptr::null()
                } else {
                    bufs.as_ptr()
                },
                bufs.len() as u32,
                push_ptr,
                push_len,
                grid.x,
                grid.y,
                grid.z,
            )
        };
        if rc != 0 {
            return Err(last_error("pahoe_dispatch"));
        }
        Ok(())
    }

    pub fn dispatch_push<P: Pod>(
        &self,
        args: &[KernelArg<'_>],
        push: &P,
        grid: Grid,
    ) -> Result<()> {
        let bytes =
            unsafe { slice::from_raw_parts((push as *const P).cast::<u8>(), size_of::<P>()) };
        self.dispatch(args, Some(bytes), grid)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if !self.kernel.is_null() {
            unsafe { ffi::pahoe_kernel_destroy(self.dev.ctx, self.kernel) };
            self.kernel = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_buffer_and_drop_order_safety() {
        assert!(Device::count() >= 1);
        let dev = Device::new(0).expect("open Vulkan device 0");
        let info = dev.info().expect("device_info");
        assert!(info.max_push_constant_size >= ffi::PAHOE_MAX_PUSH_BYTES);

        let src = vec![1.0f32, -2.5, 3.25, 4.0];
        let mut buf = dev.upload(&src).expect("upload");
        // Explicitly drop Device BEFORE using Buffer: Arc<DeviceInner> keeps context alive.
        drop(dev);

        assert!(buf.upload(&[0.0f32; 5]).is_err());
        let got = buf.to_vec::<f32>().expect("to_vec after device drop");
        assert_eq!(got, src);
    }

    #[test]
    fn image_m0_external_roundtrip() {
        let dev = Device::new(0).expect("open device");
        let desc = ImageDesc {
            width: 8,
            height: 8,
            format: ImageFormat::Rgba8Unorm,
            usage: image_usage::DEFAULT,
            ..Default::default()
        };
        let caps = dev.query_image_support(&desc).expect("query_image_support");
        assert_ne!(caps.supported, 0);

        let mut img = dev.create_image(&desc).expect("create_image");
        let pixels: Vec<u8> = (0..(8 * 8 * 4))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let in_buf = dev.upload(&pixels).expect("upload pixels");
        img.copy_from(&in_buf, 0, 0).expect("copy_from");

        let ext = img.export_external(HandleType::Auto).expect("export");
        let imported = dev.import_image(&ext).expect("import");
        assert_eq!(imported.width(), 8);
        assert_eq!(imported.height(), 8);
        assert_eq!(imported.format(), ImageFormat::Rgba8Unorm);
        assert_eq!(imported.plane_count(), 1);
        assert_eq!(imported.plane_nbytes(0), pixels.len() as u64);

        let mut out_buf = dev.create_buffer(pixels.len() as u64).expect("out_buf");
        imported.copy_to(&mut out_buf, 0, 0).expect("copy_to");
        assert_eq!(out_buf.to_vec::<u8>().expect("readback"), pixels);
    }

    #[test]
    fn external_buffer_and_sync_fd_if_supported() {
        let dev = Device::new(0).expect("open device");
        let caps = dev.external_memory_caps().expect("caps");
        if caps.default_handle_type >= 0 {
            let htype = HandleType::from_raw(caps.default_handle_type);
            let src = [1.0f32, 2.0, 3.0, 4.0];
            let mut ext = dev
                .create_external_buffer(size_of_val(&src) as u64, htype)
                .expect("create_external_buffer");
            assert!(ext.is_external());
            ext.upload(&src).expect("upload");
            let handle = ext.export_external(htype, false).expect("export");
            let imported = dev
                .import_external_buffer(handle.fd.as_raw_fd(), handle.size, handle.handle_type)
                .expect("import");
            assert_eq!(imported.to_vec::<f32>().expect("readback"), src);
        }

        if caps.semaphore_sync_fd_export != 0 && caps.semaphore_sync_fd_import != 0 {
            let (mut sig, _) = dev
                .create_external_semaphore(false, 0, HandleType::SyncFd)
                .expect("create sync_fd sem");
            dev.flush_sync(None, 0, Some(&sig), 0, false)
                .expect("flush_sync signal");
            let sync_fd = sig.export_sync_fd().expect("export_sync_fd");
            let waiter = dev
                .import_external_semaphore(
                    false,
                    HandleType::SyncFd,
                    sync_fd.as_ref().map(AsRawFd::as_raw_fd),
                )
                .expect("import sync_fd sem");
            dev.flush_sync(Some(&waiter), 0, None, 0, true)
                .expect("flush_sync wait");
        }
    }

    #[cfg(feature = "slang")]
    #[test]
    fn slang_compile_error_and_ssbo_kernel() {
        let bad = try_compile_slang("bad_mod", "void broken( {", "broken", &[], &[], 1)
            .expect("try_compile_slang");
        assert!(!bad.ok());
        assert!(compile_slang("bad_mod", "void broken( {", "broken").is_err());

        const SRC: &str = r#"
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void scale_kernel(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out_buf[tid.x] = x_buf[tid.x] * pc.scale;
}
"#;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            n: u32,
            scale: f32,
        }
        unsafe impl Pod for Params {}

        let dev = Device::new(0).expect("open device");
        let input = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let in_buf = dev.upload(&input).expect("upload");
        let out_buf = dev
            .create_buffer(size_of_val(&input) as u64)
            .expect("out_buf");
        let kern = dev
            .compile_kernel("rs_test", SRC, "scale_kernel", 2, size_of::<Params>() as u32)
            .expect("compile_kernel");
        let pc = Params {
            n: input.len() as u32,
            scale: 2.5,
        };
        kern.dispatch_push(
            &[(&in_buf).into(), (&out_buf).into()],
            &pc,
            Grid::linear(input.len() as u64, 64),
        )
        .expect("dispatch");
        dev.flush().expect("flush");
        let out = out_buf.to_vec::<f32>().expect("readback");
        for (got, x) in out.iter().zip(input.iter()) {
            assert!((got - x * 2.5).abs() <= 1e-5);
        }
    }

    #[cfg(feature = "slang")]
    #[test]
    fn m1_image_sampler_kernel() {
        const SRC: &str = r#"
[[vk::binding(0, 0)]] Texture2D<float4> src_tex;
[[vk::binding(1, 0)]] SamplerState src_sampler;
[[vk::binding(2, 0)]] RWTexture2D<float4> dst_tex;
[shader("compute")] [numthreads(8, 8, 1)]
void image_scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float2 uv = (float2(tid.xy) + 0.5) / 8.0;
    dst_tex[tid.xy] = src_tex.SampleLevel(src_sampler, uv, 0);
}
"#;
        let dev = Device::new(0).expect("open device");
        let (w, h) = (8u32, 8u32);
        let pixels: Vec<u8> = (0..(w * h * 4))
            .map(|i| ((i * 53 + 7) & 0xFF) as u8)
            .collect();
        let mut src = dev
            .create_image(&ImageDesc {
                width: w,
                height: h,
                format: ImageFormat::Rgba8Unorm,
                usage: image_usage::TRANSFER_SRC | image_usage::TRANSFER_DST | image_usage::SAMPLED,
                ..Default::default()
            })
            .expect("src");
        let dst = dev
            .create_image(&ImageDesc {
                width: w,
                height: h,
                format: ImageFormat::Rgba32Sfloat,
                usage: image_usage::TRANSFER_SRC | image_usage::TRANSFER_DST | image_usage::STORAGE,
                ..Default::default()
            })
            .expect("dst");
        let sampler = dev
            .create_sampler(&SamplerDesc {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                ..Default::default()
            })
            .expect("sampler");
        let in_buf = dev.upload(&pixels).expect("in_buf");
        let mut out_buf = dev
            .create_buffer((w * h * 4 * 4) as u64)
            .expect("out_buf");
        src.copy_from(&in_buf, 0, 0).expect("copy_from");

        let kern = dev
            .compile_kernel_ex(
                "rs_img_test",
                SRC,
                "image_scale",
                &[
                    ResourceDesc::sampled_image(0),
                    ResourceDesc::sampler(1),
                    ResourceDesc::storage_image(2),
                ],
                0,
            )
            .expect("compile_kernel_ex");
        kern.dispatch(
            &[(&src).into(), (&sampler).into(), (&dst).into()],
            None,
            Grid::new(1, 1, 1),
        )
        .expect("dispatch");
        dev.flush().expect("flush");
        dst.copy_to(&mut out_buf, 0, 0).expect("copy_to");
        let out = out_buf.to_vec::<f32>().expect("readback");
        for (got, &px) in out.iter().zip(pixels.iter()) {
            let expected = (px as f32) / 255.0;
            assert!((got - expected).abs() <= 2e-5);
        }
    }
}
