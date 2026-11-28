//! Safe views of a compiled module's per-resource arrays (`kyty_shader_module_buffers` /
//! `_images` / `_samplers` / `_sampled_pairs` / `_address_bases` / `_user_address_bases` /
//! `_user_data_registers` / `_rect_parameters`): what descriptor binding needs to place the walk's
//! resources (walk-resource order) into the module's bindings.

use crate::{Module, sys};

pub use sys::{
    KYTY_SHADER_BUFFER_ATOMIC as BUFFER_ATOMIC, KYTY_SHADER_BUFFER_FORMATTED as BUFFER_FORMATTED,
    KYTY_SHADER_BUFFER_HEAP_ROWS as BUFFER_HEAP_ROWS, KYTY_SHADER_BUFFER_LIVE as BUFFER_LIVE,
    KYTY_SHADER_BUFFER_RAW as BUFFER_RAW, KYTY_SHADER_BUFFER_READ as BUFFER_READ,
    KYTY_SHADER_BUFFER_SCALAR as BUFFER_SCALAR, KYTY_SHADER_BUFFER_WRITTEN as BUFFER_WRITTEN,
    KYTY_SHADER_IMAGE_ATOMIC as IMAGE_ATOMIC, KYTY_SHADER_IMAGE_ATOMIC64 as IMAGE_ATOMIC64,
    KYTY_SHADER_IMAGE_CLAMP_HALF_FLOAT as IMAGE_CLAMP_HALF_FLOAT,
    KYTY_SHADER_IMAGE_CUBE as IMAGE_CUBE, KYTY_SHADER_IMAGE_DEPTH_COMPARE as IMAGE_DEPTH_COMPARE,
    KYTY_SHADER_IMAGE_HEAP as IMAGE_HEAP, KYTY_SHADER_IMAGE_R128 as IMAGE_R128,
    KYTY_SHADER_IMAGE_READ as IMAGE_READ,
    KYTY_SHADER_IMAGE_SAMPLE_ACCESS_ONLY as IMAGE_SAMPLE_ACCESS_ONLY,
    KYTY_SHADER_IMAGE_SKIP_DEGAMMA as IMAGE_SKIP_DEGAMMA,
    KYTY_SHADER_IMAGE_UNFILTERED_ACCESS_ONLY as IMAGE_UNFILTERED_ACCESS_ONLY,
    KYTY_SHADER_IMAGE_WRITTEN as IMAGE_WRITTEN,
    KYTY_SHADER_SAMPLER_DEPTH_COMPARE as SAMPLER_DEPTH_COMPARE,
    KYTY_SHADER_SAMPLER_FORCE_POINT_FILTERING as SAMPLER_FORCE_POINT_FILTERING,
    KYTY_SHADER_SAMPLER_GATHER_LOD as SAMPLER_GATHER_LOD,
    KYTY_SHADER_SAMPLER_INTEGER_BORDER as SAMPLER_INTEGER_BORDER,
    kyty_shader_rect_parameter as RectParameter, kyty_shader_sampled_pair as SampledPair,
};

/// One buffer resource of a module (`kyty_shader_buffer_resource`), in walk-resource order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferResource<'m> {
    pub source: u32,
    pub descriptor_index: u32,
    pub first_use_pc: u32,
    pub max_byte_extent: u32,
    pub packed_stride: u32,
    pub descriptor_format: u32,
    pub descriptor_swizzle: u32,
    /// `BUFFER_*` bits.
    pub flags: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resources: &'m [u32],
}

/// One image resource of a module (`kyty_shader_image_resource`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageResource<'m> {
    pub source: u32,
    pub descriptor_index: u32,
    pub first_use_pc: u32,
    pub resource_class: u32,
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_mode: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    /// `IMAGE_*` bits (incl. `IMAGE_HEAP`).
    pub flags: u32,
    pub binding_kind: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resources: &'m [u32],
}

/// One sampler resource of a module (`kyty_shader_sampler_resource`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerResource<'m> {
    pub source: u32,
    pub first_use_pc: u32,
    pub snapshot_index: u32,
    /// `SAMPLER_*` bits.
    pub flags: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resources: &'m [u32],
}

/// `(ptr, count)` -> slice borrowing the module. The header guarantees the arrays live as long
/// as the module and are immutable.
fn arr<T>(_m: &Module, p: *const T, n: u32) -> &[T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `p` points to `n` initialized, immutable elements owned by the module; the
        // returned lifetime is tied to the `&Module` borrow.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

impl Module {
    /// Buffer resources in walk-resource order (`StageBinding.buffers` order).
    pub fn buffers(&self) -> Vec<BufferResource<'_>> {
        let mut n = 0u32;
        // SAFETY: module live; `n` writable.
        let p = unsafe { sys::kyty_shader_module_buffers(self.0, &mut n) };
        arr(self, p, n)
            .iter()
            .map(|b| BufferResource {
                source: b.source,
                descriptor_index: b.descriptor_index,
                first_use_pc: b.first_use_pc,
                max_byte_extent: b.max_byte_extent,
                packed_stride: b.packed_stride,
                descriptor_format: b.descriptor_format,
                descriptor_swizzle: b.descriptor_swizzle,
                flags: b.flags,
                indirect_root: b.indirect_root,
                indirect_mapping_offset: b.indirect_mapping_offset,
                indirect_search_iterations: b.indirect_search_iterations,
                indirect_resources: arr(self, b.indirect_resources, b.indirect_resource_count),
            })
            .collect()
    }

    /// Image resources in walk-resource order.
    pub fn images(&self) -> Vec<ImageResource<'_>> {
        let mut n = 0u32;
        // SAFETY: as buffers().
        let p = unsafe { sys::kyty_shader_module_images(self.0, &mut n) };
        arr(self, p, n)
            .iter()
            .map(|m| ImageResource {
                source: m.source,
                descriptor_index: m.descriptor_index,
                first_use_pc: m.first_use_pc,
                resource_class: m.resource_class,
                numeric_class: m.numeric_class,
                dimension: m.dimension,
                mip_mode: m.mip_mode,
                mip_count: m.mip_count,
                conversion_format: m.conversion_format,
                shader_swizzle: m.shader_swizzle,
                srgb_decode: m.srgb_decode,
                flags: m.flags,
                binding_kind: m.binding_kind,
                indirect_root: m.indirect_root,
                indirect_mapping_offset: m.indirect_mapping_offset,
                indirect_search_iterations: m.indirect_search_iterations,
                indirect_resources: arr(self, m.indirect_resources, m.indirect_resource_count),
            })
            .collect()
    }

    /// Sampler resources in walk-resource order.
    pub fn samplers(&self) -> Vec<SamplerResource<'_>> {
        let mut n = 0u32;
        // SAFETY: as buffers().
        let p = unsafe { sys::kyty_shader_module_samplers(self.0, &mut n) };
        arr(self, p, n)
            .iter()
            .map(|s| SamplerResource {
                source: s.source,
                first_use_pc: s.first_use_pc,
                snapshot_index: s.snapshot_index,
                flags: s.flags,
                indirect_root: s.indirect_root,
                indirect_mapping_offset: s.indirect_mapping_offset,
                indirect_search_iterations: s.indirect_search_iterations,
                indirect_resources: arr(self, s.indirect_resources, s.indirect_resource_count),
            })
            .collect()
    }

    /// (image, sampler, first use pc) pairs of combined sampling.
    pub fn sampled_pairs(&self) -> &[SampledPair] {
        let mut n = 0u32;
        // SAFETY: as buffers().
        let p = unsafe { sys::kyty_shader_module_sampled_pairs(self.0, &mut n) };
        arr(self, p, n)
    }

    /// (low, high) word pairs (flattened-SRT slot or user-data dword) of device-address bases.
    pub fn address_bases(&self) -> &[[u32; 2]] {
        let mut n = 0u32;
        // SAFETY: as buffers(); the array holds `n` pairs = 2n dwords; [u32; 2] has u32 alignment.
        let p = unsafe { sys::kyty_shader_module_address_bases(self.0, &mut n) };
        arr(self, p.cast::<[u32; 2]>(), n)
    }

    /// (low, high) user-data dword pairs of user device-address bases.
    pub fn user_address_bases(&self) -> &[[u32; 2]] {
        let mut n = 0u32;
        // SAFETY: as address_bases().
        let p = unsafe { sys::kyty_shader_module_user_address_bases(self.0, &mut n) };
        arr(self, p.cast::<[u32; 2]>(), n)
    }

    /// User-data registers the module's shader data reads (in shader-data order).
    pub fn user_data_registers(&self) -> &[u32] {
        let mut n = 0u32;
        // SAFETY: as buffers().
        let p = unsafe { sys::kyty_shader_module_user_data_registers(self.0, &mut n) };
        arr(self, p, n)
    }

    /// Stored rect-list parameters (input location, output location, flat).
    pub fn rect_parameters(&self) -> &[RectParameter] {
        let mut n = 0u32;
        // SAFETY: as buffers().
        let p = unsafe { sys::kyty_shader_module_rect_parameters(self.0, &mut n) };
        arr(self, p, n)
    }
}
