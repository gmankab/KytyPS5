// GPL-2.0-only. Image heap (bindless texture table) declarations and lowering.
//
// Reference (KytyPS5 translator, GPL-2.0):
// - set 1, binding 0: sampled-image arrays, one per type alias needed (see test shader
//   psvi-imageheap/shaders/heap_sample.comp:10-14);
// - slot word format: `kind << 20 | element`, element in lower 20 bits (IR::ImageHeapKindShift,
//   psvi-pipeline/src/layout.rs:56-57);
// - element index extracted: `slot_word & 0xFFFFF` (heap_sample.comp:43);
// - nonuniformEXT qualifier on indices (heap_sample.comp:47-51);
// - slot buffer accessed via buffer device address (BDA) from push constants or user data
//   (heap_sample.comp:16, 32; TODO: verify exact source from spirvEmitterImage.cpp).
//
// TODO: The exact mechanism for passing the slot buffer address and computing the key offset
// needs verification from the reference C++ code (spirvEmitterModule.cpp, spirvEmitterImage.cpp).
// This implementation declares the heap structure and provides the lowering framework; the actual
// slot buffer access is a gap until the reference is available.

use crate::builder::{SpirvBuilder, deco, op, storage};
use psvi_shc_ir::IrProgram;
use std::collections::HashMap;

/// Element mask: lower 20 bits of the slot word (IR::ImageHeapElementMask).
pub const ELEMENT_MASK: u32 = 0xFFFFF;

/// Capacity of the heap array (IR::ImageHeapCapacity, psvi-pipeline/src/layout.rs:55).
pub const CAPACITY: u32 = 262_144;

/// Heap image type kinds (mirrors the type aliases in heap_sample.comp:10-14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeapKind {
    /// float 2D (texture2D)
    Float2D,
    /// uint 2D (utexture2D)
    Uint2D,
    /// sint 2D (itexture2D)
    Sint2D,
    /// float 2D array (texture2DArray)
    Float2DArray,
    /// float 3D (texture3D)
    Float3D,
    /// depth-compare 2D (texture2D with Depth = 1)
    Depth2D,
    /// uint 2D array (utexture2DArray)
    Uint2DArray,
    /// sint 2D array (itexture2DArray)
    Sint2DArray,
    /// uint 3D (utexture3D)
    Uint3D,
    /// sint 3D (itexture3D)
    Sint3D,
}

impl HeapKind {
    /// Numeric class: 1 = float, 2 = uint, 3 = sint (matches psvi-shc-spirv::images::numeric).
    pub fn numeric_class(self) -> u32 {
        match self {
            Self::Float2D | Self::Float2DArray | Self::Float3D | Self::Depth2D => 1,
            Self::Uint2D | Self::Uint2DArray | Self::Uint3D => 2,
            Self::Sint2D | Self::Sint2DArray | Self::Sint3D => 3,
        }
    }

    /// SPIR-V Dim (1 = 2D, 2 = 3D).
    pub fn spirv_dim(self) -> u32 {
        match self {
            Self::Float3D | Self::Uint3D | Self::Sint3D => 2,
            _ => 1,
        }
    }

    /// Arrayed flag.
    pub fn arrayed(self) -> bool {
        matches!(
            self,
            Self::Float2DArray | Self::Uint2DArray | Self::Sint2DArray
        )
    }

    /// Depth flag.
    pub fn depth(self) -> bool {
        matches!(self, Self::Depth2D)
    }
}

/// One declared heap array.
#[derive(Clone, Copy, Debug)]
pub struct HeapDecl {
    pub var: u32,
    pub ty_img: u32,
    pub ty_ptr_elem: u32,
    pub kind: HeapKind,
}

/// Heap declarations for one module.
pub struct HeapDecls {
    pub arrays: Vec<HeapDecl>,
    pub ty_u32: u32,
    pub ty_u64: u32,
    pub ty_ptr_u32: u32,
    /// Whether any heap images are used.
    pub used: bool,
}

impl HeapDecls {
    /// Declares the heap arrays at set 1, binding 0. Returns the declarations and whether any
    /// heap images are used.
    #[allow(clippy::too_many_arguments)]
    pub fn declare(
        b: &mut SpirvBuilder,
        ir: &IrProgram,
        ty_u32: u32,
        ty_i32: u32,
        ty_f32: u32,
        types: &mut crate::images::TypeCache,
        _u32c: &mut HashMap<u32, u32>,
        _descriptor_counts: &mut [u32],
        _descriptor_mask: &mut u64,
    ) -> Self {
        let spec = ir.specialization.as_ref();
        let mut arrays = Vec::new();

        // Check if any images are heap images.
        let heap_images: Vec<_> = ir
            .resources
            .images
            .iter()
            .enumerate()
            .filter(|(i, _)| spec.and_then(|s| s.images.get(*i)).is_some_and(|s| s.heap))
            .collect();

        if heap_images.is_empty() {
            return Self {
                arrays,
                ty_u32,
                ty_u64: 0,
                ty_ptr_u32: 0,
                used: false,
            };
        }

        // Determine which heap kinds are needed.
        let mut kinds_needed = std::collections::BTreeSet::new();
        for (_, img) in &heap_images {
            let s = spec.and_then(|s| s.images.get(img.id.0 as usize));
            let numeric_class = s.map_or(1, |s| s.numeric_class.max(1));
            let dimension = s.map_or(crate::images::ref_dimension(img.dimension), |s| s.dimension);
            let kind = match (numeric_class, dimension, img.is_depth_compare) {
                (1, d, false) if d == crate::images::dim::D2 => HeapKind::Float2D,
                (2, d, false) if d == crate::images::dim::D2 => HeapKind::Uint2D,
                (3, d, false) if d == crate::images::dim::D2 => HeapKind::Sint2D,
                (1, d, false) if d == crate::images::dim::D2_ARRAY => HeapKind::Float2DArray,
                (2, d, false) if d == crate::images::dim::D2_ARRAY => HeapKind::Uint2DArray,
                (3, d, false) if d == crate::images::dim::D2_ARRAY => HeapKind::Sint2DArray,
                (1, d, false) if d == crate::images::dim::D3 => HeapKind::Float3D,
                (2, d, false) if d == crate::images::dim::D3 => HeapKind::Uint3D,
                (3, d, false) if d == crate::images::dim::D3 => HeapKind::Sint3D,
                (_, d, true) if d == crate::images::dim::D2 => HeapKind::Depth2D,
                _ => continue, // Unsupported combination; gap
            };
            kinds_needed.insert(kind);
        }

        // Declare each needed kind as a separate array at set 1, binding 0.
        let capacity_const = {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u32, id, CAPACITY]);
            id
        };

        for kind in kinds_needed {
            let sampled_ty = match kind.numeric_class() {
                2 => ty_u32,
                3 => ty_i32,
                _ => ty_f32,
            };
            let ty_img = types.get(
                b,
                op::TYPE_IMAGE,
                &[
                    sampled_ty,
                    kind.spirv_dim(),
                    u32::from(kind.depth()),
                    u32::from(kind.arrayed()),
                    0, // ms
                    1, // sampled
                    0, // format Unknown
                ],
            );
            let ty_arr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::TYPE_ARRAY,
                &[ty_arr, ty_img, capacity_const],
            );
            let ty_ptr_arr = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_arr]);
            let ty_ptr_elem = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_img]);
            let var = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::VARIABLE,
                &[ty_ptr_arr, var, storage::UNIFORM_CONSTANT],
            );
            // Set 1, binding 0 (IR::ImageHeapSet, psvi-pipeline/src/layout.rs:52).
            b.decorate(var, deco::DESCRIPTOR_SET, &[1]);
            b.decorate(var, deco::BINDING, &[0]);
            // NonUniformEXT decorations will be added at use sites.
            arrays.push(HeapDecl {
                var,
                ty_img,
                ty_ptr_elem,
                kind,
            });
        }

        // TODO: Update descriptor_counts and descriptor_mask for set 1 binding 0.
        // The current descriptor_counts array is sized for set 0 kinds (58 kinds).
        // Set 1 is separate and tracked by PipelineLayoutDesc::uses_image_heap.

        // Declare u64 type for device addresses if needed.
        let ty_u64 = types.get(b, op::TYPE_INT, &[64, 0]);
        let ty_ptr_u32 = types.get(b, op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, ty_u32]);

        Self {
            arrays,
            ty_u32,
            ty_u64,
            ty_ptr_u32,
            used: true,
        }
    }

    /// Finds the heap declaration for a given heap kind.
    pub fn find(&self, kind: HeapKind) -> Option<&HeapDecl> {
        self.arrays.iter().find(|d| d.kind == kind)
    }

    /// Computes the heap kind for a heap image.
    pub fn heap_kind_for_image(ir: &IrProgram, image_idx: usize) -> Option<HeapKind> {
        let spec = ir.specialization.as_ref()?;
        let img = ir.resources.images.get(image_idx)?;
        let s = spec.images.get(image_idx)?;
        if !s.heap {
            return None;
        }
        let numeric_class = s.numeric_class.max(1);
        let dimension = if s.dimension != 0 {
            s.dimension
        } else {
            crate::images::ref_dimension(img.dimension)
        };
        match (numeric_class, dimension, img.is_depth_compare) {
            (1, d, false) if d == crate::images::dim::D2 => Some(HeapKind::Float2D),
            (2, d, false) if d == crate::images::dim::D2 => Some(HeapKind::Uint2D),
            (3, d, false) if d == crate::images::dim::D2 => Some(HeapKind::Sint2D),
            (1, d, false) if d == crate::images::dim::D2_ARRAY => Some(HeapKind::Float2DArray),
            (2, d, false) if d == crate::images::dim::D2_ARRAY => Some(HeapKind::Uint2DArray),
            (3, d, false) if d == crate::images::dim::D2_ARRAY => Some(HeapKind::Sint2DArray),
            (1, d, false) if d == crate::images::dim::D3 => Some(HeapKind::Float3D),
            (2, d, false) if d == crate::images::dim::D3 => Some(HeapKind::Uint3D),
            (3, d, false) if d == crate::images::dim::D3 => Some(HeapKind::Sint3D),
            (_, d, true) if d == crate::images::dim::D2 => Some(HeapKind::Depth2D),
            _ => None,
        }
    }
}
