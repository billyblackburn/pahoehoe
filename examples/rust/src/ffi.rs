//! Raw C ABI bindings matching `csrc/pahoe_bindings.h`, `csrc/pahoe_runtime.h`,
//! and (with feature `slang`) `csrc/pahoe_slang.h`.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub const PAHOE_VERSION_MAJOR: u32 = 0;
pub const PAHOE_VERSION_MINOR: u32 = 6;
pub const PAHOE_VERSION_PATCH: u32 = 0;
pub const PAHOE_VERSION_STRING: &str = "0.6.0";

pub const PAHOE_DESCRIPTOR_SET: u32 = 0;
pub const PAHOE_MAX_BUFFERS: u32 = 8;
pub const PAHOE_MAX_PUSH_BYTES: u32 = 128;
pub const PAHOE_MAX_KERNEL_RESOURCES: u32 = 16;

pub const PAHOE_EXT_HANDLE_DMA_BUF: i32 = 0;
pub const PAHOE_EXT_HANDLE_OPAQUE_FD: i32 = 1;
pub const PAHOE_EXT_HANDLE_SYNC_FD: i32 = 2;

pub const PAHOE_IMAGE_FORMAT_RGBA8_UNORM: i32 = 0;
pub const PAHOE_IMAGE_FORMAT_RGBA8_SRGB: i32 = 1;
pub const PAHOE_IMAGE_FORMAT_BGRA8_UNORM: i32 = 2;
pub const PAHOE_IMAGE_FORMAT_R8_UNORM: i32 = 3;
pub const PAHOE_IMAGE_FORMAT_RG8_UNORM: i32 = 4;
pub const PAHOE_IMAGE_FORMAT_RGBA16_SFLOAT: i32 = 5;
pub const PAHOE_IMAGE_FORMAT_R32_SFLOAT: i32 = 6;
pub const PAHOE_IMAGE_FORMAT_RGBA32_SFLOAT: i32 = 7;
pub const PAHOE_IMAGE_FORMAT_NV12: i32 = 8;

pub const PAHOE_IMAGE_TILING_AUTO: i32 = -1;
pub const PAHOE_IMAGE_TILING_LINEAR: i32 = 0;
pub const PAHOE_IMAGE_TILING_OPTIMAL: i32 = 1;
pub const PAHOE_IMAGE_TILING_DRM_MODIFIER: i32 = 2;

pub const PAHOE_IMAGE_USAGE_TRANSFER_SRC: u32 = 1 << 0;
pub const PAHOE_IMAGE_USAGE_TRANSFER_DST: u32 = 1 << 1;
pub const PAHOE_IMAGE_USAGE_SAMPLED: u32 = 1 << 2;
pub const PAHOE_IMAGE_USAGE_STORAGE: u32 = 1 << 3;
pub const PAHOE_IMAGE_USAGE_DEFAULT: u32 =
    PAHOE_IMAGE_USAGE_TRANSFER_SRC | PAHOE_IMAGE_USAGE_TRANSFER_DST;

pub const PAHOE_IMAGE_MAX_PLANES: usize = 4;
pub const PAHOE_IMAGE_DRM_MODIFIER_AUTO: u64 = u64::MAX;

pub const PAHOE_KERNEL_RESOURCE_STORAGE_BUFFER: i32 = 0;
pub const PAHOE_KERNEL_RESOURCE_SAMPLED_IMAGE: i32 = 1;
pub const PAHOE_KERNEL_RESOURCE_STORAGE_IMAGE: i32 = 2;
pub const PAHOE_KERNEL_RESOURCE_SAMPLER: i32 = 3;
pub const PAHOE_KERNEL_RESOURCE_COMBINED_IMAGE_SAMPLER: i32 = 4;

pub const PAHOE_FILTER_NEAREST: i32 = 0;
pub const PAHOE_FILTER_LINEAR: i32 = 1;

pub const PAHOE_ADDRESS_REPEAT: i32 = 0;
pub const PAHOE_ADDRESS_MIRRORED_REPEAT: i32 = 1;
pub const PAHOE_ADDRESS_CLAMP_TO_EDGE: i32 = 2;
pub const PAHOE_ADDRESS_CLAMP_TO_BORDER: i32 = 3;

#[repr(C)]
pub struct PahoeContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PahoeBuffer {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PahoeKernel {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PahoeSemaphore {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PahoeImage {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PahoeSampler {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeMemoryInfo {
    pub allocated_bytes: u64,
    pub reserved_bytes: u64,
    pub pool_bytes: u64,
    pub pending_bytes: u64,
    pub staging_bytes: u64,
    pub peak_bytes: u64,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub heap_budget_bytes: u64,
    pub heap_usage_bytes: u64,
    pub live_buffers: u64,
    pub total_allocs: u64,
    pub total_frees: u64,
    pub has_memory_budget: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PahoeDeviceInfo {
    pub api_version: u32,
    pub subgroup_size: u32,
    pub max_workgroup_size: [u32; 3],
    pub max_push_constant_size: u32,
    pub has_unified_memory: i32,
    pub force_staging: i32,
    pub validation_enabled: i32,
    pub has_float64: i32,
    pub has_int64: i32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub driver_name: [c_char; 128],
    pub driver_info: [c_char; 128],
}

impl Default for PahoeDeviceInfo {
    fn default() -> Self {
        Self {
            api_version: 0,
            subgroup_size: 0,
            max_workgroup_size: [0; 3],
            max_push_constant_size: 0,
            has_unified_memory: 0,
            force_staging: 0,
            validation_enabled: 0,
            has_float64: 0,
            has_int64: 0,
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            driver_name: [0; 128],
            driver_info: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeExternalMemoryCaps {
    pub has_vkinterop: i32,
    pub external_memory_fd: i32,
    pub external_memory_dma_buf: i32,
    pub external_semaphore_fd: i32,
    pub opaque_fd_buffer_export: i32,
    pub opaque_fd_buffer_import: i32,
    pub dma_buf_buffer_export: i32,
    pub dma_buf_buffer_import: i32,
    pub semaphore_opaque_fd_export: i32,
    pub semaphore_opaque_fd_import: i32,
    pub timeline_semaphore: i32,
    pub semaphore_sync_fd_export: i32,
    pub semaphore_sync_fd_import: i32,
    pub image_drm_format_modifier: i32,
    pub default_handle_type: i32,
    pub device_uuid: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeExternalBufferDesc {
    pub fd: i32,
    pub handle_type: i32,
    pub dedicated_allocation: i32,
    pub is_copied: i32,
    pub size: u64,
    pub allocation_size: u64,
    pub device_uuid: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeImagePlaneLayout {
    pub offset: u64,
    pub size: u64,
    pub row_pitch: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeImageDesc {
    pub width: u32,
    pub height: u32,
    pub format: i32,
    pub usage: u32,
    pub tiling: i32,
    pub drm_modifier: u64,
    pub handle_type: i32,
    pub plane_count: u32,
    pub plane_layouts: [PahoeImagePlaneLayout; PAHOE_IMAGE_MAX_PLANES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeExternalImageDesc {
    pub fd: i32,
    pub handle_type: i32,
    pub format: i32,
    pub tiling: i32,
    pub width: u32,
    pub height: u32,
    pub usage: u32,
    pub plane_count: u32,
    pub drm_modifier: u64,
    pub allocation_size: u64,
    pub plane_layouts: [PahoeImagePlaneLayout; PAHOE_IMAGE_MAX_PLANES],
    pub device_uuid: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeImageCaps {
    pub supported: i32,
    pub exportable: i32,
    pub importable: i32,
    pub handle_type: i32,
    pub tiling: i32,
    pub drm_modifier: u64,
    pub plane_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeKernelResourceDesc {
    pub binding: u32,
    pub set: u32,
    pub kind: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PahoeKernelArg {
    pub resource: *const c_void,
    pub image_plane: u32,
    pub reserved: u32,
    pub sampler: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PahoeSamplerDesc {
    pub mag_filter: i32,
    pub min_filter: i32,
    pub mipmap_mode: i32,
    pub address_u: i32,
    pub address_v: i32,
    pub address_w: i32,
    pub reserved: i32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub anisotropy_enable: i32,
    pub max_anisotropy: f32,
}

#[cfg(feature = "slang")]
#[repr(C)]
pub struct PahoeSlangOutput {
    pub ok: i32,
    pub spv_bytes: *mut u8,
    pub spv_size: usize,
    pub reflection_json: *mut c_char,
    pub diagnostics: *mut c_char,
}

extern "C" {
    pub fn pahoe_last_error() -> *const c_char;

    pub fn pahoe_device_count() -> i32;
    pub fn pahoe_ctx_create(device_index: i32) -> *mut PahoeContext;
    pub fn pahoe_ctx_destroy(ctx: *mut PahoeContext);
    pub fn pahoe_device_name(ctx: *const PahoeContext) -> *const c_char;
    pub fn pahoe_device_api_version(ctx: *const PahoeContext) -> u32;
    pub fn pahoe_device_info(ctx: *const PahoeContext, out: *mut PahoeDeviceInfo) -> i32;
    pub fn pahoe_device_memory_info(ctx: *const PahoeContext, out: *mut PahoeMemoryInfo) -> i32;
    pub fn pahoe_reset_peak_memory(ctx: *mut PahoeContext);
    pub fn pahoe_trim_pool(ctx: *mut PahoeContext);

    pub fn pahoe_buf_create(ctx: *mut PahoeContext, size_bytes: u64) -> *mut PahoeBuffer;
    pub fn pahoe_buf_destroy(ctx: *mut PahoeContext, buf: *mut PahoeBuffer);
    pub fn pahoe_buf_size(buf: *const PahoeBuffer) -> u64;
    pub fn pahoe_buf_is_device_local(buf: *const PahoeBuffer) -> i32;
    pub fn pahoe_buf_upload(
        ctx: *mut PahoeContext,
        buf: *mut PahoeBuffer,
        src: *const c_void,
        size_bytes: u64,
    ) -> i32;
    pub fn pahoe_buf_download(
        ctx: *mut PahoeContext,
        buf: *const PahoeBuffer,
        dst: *mut c_void,
        size_bytes: u64,
    ) -> i32;

    pub fn pahoe_kernel_create(
        ctx: *mut PahoeContext,
        spv_words: *const u32,
        spv_bytes: usize,
        entry_name: *const c_char,
        num_buffers: u32,
        push_bytes: u32,
    ) -> *mut PahoeKernel;
    pub fn pahoe_kernel_create_ex(
        ctx: *mut PahoeContext,
        spv_words: *const u32,
        spv_bytes: usize,
        entry_name: *const c_char,
        resources: *const PahoeKernelResourceDesc,
        num_resources: u32,
        push_bytes: u32,
    ) -> *mut PahoeKernel;
    pub fn pahoe_kernel_destroy(ctx: *mut PahoeContext, kernel: *mut PahoeKernel);

    pub fn pahoe_flush(ctx: *mut PahoeContext) -> i32;
    pub fn pahoe_dispatch(
        ctx: *mut PahoeContext,
        kernel: *mut PahoeKernel,
        bufs: *const *mut PahoeBuffer,
        num_bufs: u32,
        push_data: *const c_void,
        push_bytes: u32,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> i32;
    pub fn pahoe_dispatch_resources(
        ctx: *mut PahoeContext,
        kernel: *mut PahoeKernel,
        args: *const PahoeKernelArg,
        num_args: u32,
        push_data: *const c_void,
        push_bytes: u32,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> i32;

    pub fn pahoe_device_external_memory_caps(
        ctx: *const PahoeContext,
        out: *mut PahoeExternalMemoryCaps,
    ) -> i32;
    pub fn pahoe_buf_create_external(
        ctx: *mut PahoeContext,
        size_bytes: u64,
        handle_type: i32,
    ) -> *mut PahoeBuffer;
    pub fn pahoe_buf_is_external(buf: *const PahoeBuffer) -> i32;
    pub fn pahoe_buf_export_external(
        ctx: *mut PahoeContext,
        buf: *mut PahoeBuffer,
        handle_type: i32,
        force_copy: i32,
        out_desc: *mut PahoeExternalBufferDesc,
    ) -> i32;
    pub fn pahoe_buf_import_external(
        ctx: *mut PahoeContext,
        fd: i32,
        size_bytes: u64,
        handle_type: i32,
    ) -> *mut PahoeBuffer;

    pub fn pahoe_image_query_support(
        ctx: *const PahoeContext,
        desc: *const PahoeImageDesc,
        out_caps: *mut PahoeImageCaps,
    ) -> i32;
    pub fn pahoe_image_create(
        ctx: *mut PahoeContext,
        desc: *const PahoeImageDesc,
    ) -> *mut PahoeImage;
    pub fn pahoe_image_destroy(ctx: *mut PahoeContext, image: *mut PahoeImage);
    pub fn pahoe_image_export(
        ctx: *mut PahoeContext,
        image: *mut PahoeImage,
        handle_type: i32,
        out_desc: *mut PahoeExternalImageDesc,
    ) -> i32;
    pub fn pahoe_image_import(
        ctx: *mut PahoeContext,
        desc: *const PahoeExternalImageDesc,
    ) -> *mut PahoeImage;
    pub fn pahoe_image_copy_to_buffer(
        ctx: *mut PahoeContext,
        image: *mut PahoeImage,
        plane: u32,
        buffer: *mut PahoeBuffer,
        buffer_offset: u64,
    ) -> i32;
    pub fn pahoe_image_copy_from_buffer(
        ctx: *mut PahoeContext,
        image: *mut PahoeImage,
        plane: u32,
        buffer: *const PahoeBuffer,
        buffer_offset: u64,
    ) -> i32;
    pub fn pahoe_image_plane_count(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_plane_nbytes(image: *const PahoeImage, plane: u32) -> u64;
    pub fn pahoe_image_plane_layout(
        image: *const PahoeImage,
        plane: u32,
        out_layout: *mut PahoeImagePlaneLayout,
    ) -> i32;
    pub fn pahoe_image_allocation_size(image: *const PahoeImage) -> u64;
    pub fn pahoe_image_width(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_height(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_format(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_tiling(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_handle_type(image: *const PahoeImage) -> i32;
    pub fn pahoe_image_usage(image: *const PahoeImage) -> u32;
    pub fn pahoe_image_drm_modifier(image: *const PahoeImage) -> u64;

    pub fn pahoe_sampler_create(
        ctx: *mut PahoeContext,
        desc: *const PahoeSamplerDesc,
    ) -> *mut PahoeSampler;
    pub fn pahoe_sampler_destroy(ctx: *mut PahoeContext, sampler: *mut PahoeSampler);

    pub fn pahoe_sem_create_external(
        ctx: *mut PahoeContext,
        timeline: i32,
        initial_value: u64,
        handle_type: i32,
        out_fd: *mut i32,
    ) -> *mut PahoeSemaphore;
    pub fn pahoe_sem_import_external(
        ctx: *mut PahoeContext,
        timeline: i32,
        handle_type: i32,
        fd: i32,
    ) -> *mut PahoeSemaphore;
    pub fn pahoe_sem_export_sync_fd(
        ctx: *mut PahoeContext,
        sem: *mut PahoeSemaphore,
        out_fd: *mut i32,
    ) -> i32;
    pub fn pahoe_sem_import_sync_fd(
        ctx: *mut PahoeContext,
        sem: *mut PahoeSemaphore,
        fd: i32,
    ) -> i32;
    pub fn pahoe_sem_destroy(ctx: *mut PahoeContext, sem: *mut PahoeSemaphore);
    pub fn pahoe_flush_sync(
        ctx: *mut PahoeContext,
        wait_sem: *mut PahoeSemaphore,
        wait_value: u64,
        signal_sem: *mut PahoeSemaphore,
        signal_value: u64,
        wait: i32,
    ) -> i32;
}

#[cfg(feature = "slang")]
extern "C" {
    pub fn pahoe_slang_compile_source(
        module_name: *const c_char,
        source_code: *const c_char,
        entry_name: *const c_char,
        search_paths: *const *const c_char,
        num_search_paths: u32,
    ) -> *mut PahoeSlangOutput;

    pub fn pahoe_slang_compile_source_ex(
        module_name: *const c_char,
        source_code: *const c_char,
        entry_name: *const c_char,
        search_paths: *const *const c_char,
        num_search_paths: u32,
        specialize_args: *const *const c_char,
        num_specialize_args: u32,
        opt_level: i32,
    ) -> *mut PahoeSlangOutput;

    pub fn pahoe_slang_free_output(out: *mut PahoeSlangOutput);
}
