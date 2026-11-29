// GPL-2.0-only. Image heap (bindless texture table) declarations and lowering.
//
// Reference (KytyPS5 translator, GPL-2.0):
// - set 1, binding 0: sampled-image arrays, one per indirect_resources entry (other than [0])
//   (spirvEmitterModule.cpp:255-262);
// - slot word format: `kind << 20 | element`, element in lower 20 bits (image_heap::KIND_SHIFT);
// - element index extracted: `slot_word & ELEMENT_MASK` (spirvEmitterImage.cpp:689-702);
// - nonuniformEXT qualifier on indices (spirvEmitterAnalysis.cpp:157-175).

use crate::builder::{SpirvBuilder, deco, op, storage};
use psvi_shc_ir::ir::{image_heap, IndirectCandidate, IrProgram};
use std::collections::HashMap;

/// Element mask: lower 20 bits of the slot word.
pub const ELEMENT_MASK: u32 = (1 << image_heap::KIND_SHIFT) - 1;

/// One declared heap array.
#[derive(Clone, Copy, Debug)]
pub struct HeapDecl {
    pub var: u32,
    pub ty_img: u32,
    pub ty_ptr_elem: u32,
    /// index into indirect_resources (0 = root, k+1 = kind k)
    pub resource_index: u32,
}

/// Heap declarations for one module.
pub struct HeapDecls {
    pub arrays: Vec<HeapDecl>,
    pub ty_u32: u32,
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
    ) -> Self {
        let mut arrays = Vec::new();

        // Find heap images with indirect_resources.
        let heap_images: Vec<_> = ir
            .resources
            .images
            .iter()
            .filter(|img| img.indirect.as_ref().is_some_and(|ind| ind.heap))
            .collect();

        if heap_images.is_empty() {
            return Self {
                arrays,
                ty_u32,
                used: false,
            };
        }

        // Collect all indirect_resources (except [0] which is the root).
        let mut candidates: Vec<(u32, &IndirectCandidate)> = Vec::new();
        for img in &heap_images {
            if let Some(indirect) = &img.indirect {
                for (k, candidate) in indirect.indirect_resources.iter().skip(1).enumerate() {
                    candidates.push((k as u32, candidate));
                }
            }
        }

        // Deduplicate candidates by (numeric_class, dimension, depth_compare, cube, storage).
        let mut seen = std::collections::BTreeSet::new();
        let mut unique_candidates: Vec<(u32, &IndirectCandidate)> = Vec::new();
        for (k, candidate) in candidates {
            let key = (
                candidate.numeric_class,
                candidate.dimension,
                candidate.depth_compare,
                candidate.cube,
                candidate.storage,
            );
            if seen.insert(key) {
                unique_candidates.push((k, candidate));
            }
        }

        // Declare one array per unique candidate.
        let capacity_const = {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::CONSTANT,
                &[ty_u32, id, image_heap::CAPACITY],
            );
            id
        };

        for (resource_index, candidate) in unique_candidates {
            let sampled_ty = match candidate.numeric_class {
                2 => ty_u32,
                3 => ty_i32,
                _ => ty_f32,
            };

            let spirv_dim = match candidate.dimension {
                4 => 2, // 3D
                _ => 1, // 2D, 1D, etc.
            };

            let arrayed = matches!(candidate.dimension, 2 | 5 | 7); // 1D array, 2D array, 2D MSAA array

            let ty_img = types.get(
                b,
                op::TYPE_IMAGE,
                &[
                    sampled_ty,
                    spirv_dim,
                    u32::from(candidate.depth_compare),
                    u32::from(arrayed),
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

            b.decorate(var, deco::DESCRIPTOR_SET, &[image_heap::SET]);
            b.decorate(var, deco::BINDING, &[image_heap::BINDING]);

            arrays.push(HeapDecl {
                var,
                ty_img,
                ty_ptr_elem,
                resource_index: resource_index + 1, // +1 because [0] is the root
            });
        }

        Self {
            arrays,
            ty_u32,
            used: true,
        }
    }

    /// Finds the heap declaration for a given resource index (k+1 for kind k).
    pub fn find_by_resource(&self, resource_index: u32) -> Option<&HeapDecl> {
        self.arrays.iter().find(|d| d.resource_index == resource_index)
    }
}
