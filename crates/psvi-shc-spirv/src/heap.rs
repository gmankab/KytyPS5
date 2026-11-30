// GPL-2.0-only. Image heap (bindless texture table) declarations and lowering.
//
// Reference (KytyPS5 translator, GPL-2.0):
// - set 1, binding 0: sampled-image arrays, one per indirect_resources entry (other than [0])
//   (spirvEmitterModule.cpp:255-262);
// - slot word format: `kind << 20 | element`, element in lower 20 bits (image_heap::KIND_SHIFT);
// - element index extracted: `slot_word & ELEMENT_MASK` (spirvEmitterImage.cpp:689-702);
// - nonuniformEXT qualifier on indices (spirvEmitterAnalysis.cpp:157-175).

use crate::builder::{SpirvBuilder, cap, deco, op, storage};
use crate::images::{self, ImageSlot};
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
    pub ty_sampled: u32,
    pub binding_kind: u32,
    /// index into indirect_resources (0 = root, k+1 = kind k)
    pub resource_index: u32,
}

/// Converts an `IndirectCandidate` into an `ImageSlot` suitable for the shared image helpers.
pub fn candidate_slot(c: &IndirectCandidate) -> Option<ImageSlot> {
    let kind = images::binding_kind(c.numeric_class, c.depth_compare, c.storage, false, false, c.dimension)?;
    let info = images::dim_info(c.dimension)?;
    Some(ImageSlot {
        kind,
        index: 0,
        numeric_class: c.numeric_class,
        dimension: c.dimension,
        info,
        depth: c.depth_compare,
        storage: c.storage,
        atomic: false,
        cube: c.cube,
        mip_count: c.mip_count.max(1),
        mip_dynamic: false,
        conversion_format: 0,
        shader_swizzle: 0,
        srgb_decode: 0,
    })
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
        u32c: &mut HashMap<u32, u32>,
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

        // Collect all indirect_resources (except [0] which is the root) and deduplicate by
        // reference DescriptorBindingKind (spirvEmitterModule.cpp:255-262).
        let mut seen = std::collections::BTreeSet::new();
        let mut unique_candidates: Vec<(u32, ImageSlot)> = Vec::new();
        for img in &heap_images {
            if let Some(indirect) = &img.indirect {
                for (k, candidate) in indirect.indirect_resources.iter().skip(1).enumerate() {
                    if let Some(slot) = candidate_slot(candidate) {
                        if seen.insert(slot.kind) {
                            unique_candidates.push((k as u32, slot));
                        }
                    }
                }
            }
        }

        if unique_candidates.is_empty() {
            return Self {
                arrays,
                ty_u32,
                used: false,
            };
        }

        // Declare one array per unique binding kind.
        let capacity_const = *u32c.entry(image_heap::CAPACITY).or_insert_with(|| {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::CONSTANT,
                &[ty_u32, id, image_heap::CAPACITY],
            );
            id
        });

        for (resource_index, slot) in unique_candidates {
            let sampled_ty = match slot.numeric_class {
                images::numeric::UINT => ty_u32,
                images::numeric::SINT => ty_i32,
                _ => ty_f32,
            };

            let i = slot.info;
            if slot.storage && i.ms {
                b.capability(images::cap::STORAGE_IMAGE_MULTISAMPLE);
            }

            let ty_img = types.get(
                b,
                op::TYPE_IMAGE,
                &[
                    sampled_ty,
                    i.spirv_dim,
                    u32::from(slot.depth),
                    u32::from(i.arrayed),
                    u32::from(i.ms),
                    if slot.storage { 2 } else { 1 },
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
            let ty_sampled = if slot.storage {
                0
            } else {
                types.get(b, op::TYPE_SAMPLED_IMAGE, &[ty_img])
            };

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
                ty_sampled,
                binding_kind: slot.kind,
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

    /// Finds the heap declaration for a given reference `DescriptorBindingKind`.
    pub fn find_by_kind(&self, binding_kind: u32) -> Option<&HeapDecl> {
        self.arrays.iter().find(|d| d.binding_kind == binding_kind)
    }

    /// Loads an image descriptor from a heap array at dynamic `element_id`, adding NonUniform
    /// decorations and capabilities (spirvEmitterAnalysis.cpp:149-175).
    pub fn load_image(
        b: &mut SpirvBuilder,
        decl: &HeapDecl,
        slot: &ImageSlot,
        element_id: u32,
    ) -> u32 {
        b.extension("SPV_EXT_descriptor_indexing");
        b.capability(cap::SHADER_NON_UNIFORM);
        b.capability(if slot.storage {
            cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING
        } else {
            cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING
        });
        let ptr = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::ACCESS_CHAIN,
            &[decl.ty_ptr_elem, ptr, decl.var, element_id],
        );
        b.decorate(ptr, deco::NON_UNIFORM, &[]);
        let img_val = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[decl.ty_img, img_val, ptr]);
        b.decorate(img_val, deco::NON_UNIFORM, &[]);
        img_val
    }

    /// Combines a heap-loaded image with a sampler (`MakeSampledImage`,
    /// spirvEmitterAnalysis.cpp:194-212), decorating the combined sampled image NonUniform.
    pub fn make_sampled_image(
        b: &mut SpirvBuilder,
        ty_sampled: u32,
        img_val: u32,
        samp_val: u32,
    ) -> u32 {
        b.extension("SPV_EXT_descriptor_indexing");
        b.capability(cap::SHADER_NON_UNIFORM);
        b.capability(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
        let combined = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SAMPLED_IMAGE,
            &[ty_sampled, combined, img_val, samp_val],
        );
        b.decorate(combined, deco::NON_UNIFORM, &[]);
        combined
    }
}

/// Emits a structured switch over `kind_id` for `0..count` (`EmitFlatIndexSwitch`,
/// spirvEmitterInternal.h:600-636).
///
/// - When `result_type != 0`, default jumps to case 0 and the merge block emits an `OpPhi` of
///   `result_type` merging each case's result.
/// - When `result_type == 0` (void), default jumps to `merge_label` and no `OpPhi` is emitted.
///
/// Updates `*cur_label` to the merge block's label.
pub fn emit_index_switch<F>(
    b: &mut SpirvBuilder,
    kind_id: u32,
    count: u32,
    result_type: u32,
    cur_label: &mut u32,
    mut emit_case: F,
) -> u32
where
    F: FnMut(&mut SpirvBuilder, u32, &mut u32) -> u32,
{
    debug_assert!(count >= 2);
    let merge_label = b.alloc_id();
    let labels: Vec<u32> = (0..count).map(|_| b.alloc_id()).collect();
    let default_label = if result_type != 0 { labels[0] } else { merge_label };
    let mut switch_ops = Vec::with_capacity(2 + (count as usize) * 2);
    switch_ops.push(kind_id);
    switch_ops.push(default_label);
    for (k, &lbl) in labels.iter().enumerate() {
        switch_ops.push(k as u32);
        switch_ops.push(lbl);
    }
    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_label, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::SWITCH, &switch_ops);

    let phi_id = if result_type != 0 { b.alloc_id() } else { 0 };
    let mut phi_ops = if result_type != 0 {
        let mut v = Vec::with_capacity(2 + (count as usize) * 2);
        v.push(result_type);
        v.push(phi_id);
        v
    } else {
        Vec::new()
    };

    for (k, &lbl) in labels.iter().enumerate() {
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[lbl]);
        *cur_label = lbl;
        let val = emit_case(b, k as u32, cur_label);
        if result_type != 0 {
            phi_ops.push(val);
            phi_ops.push(*cur_label);
        }
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_label]);
    }

    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_label]);
    *cur_label = merge_label;
    if result_type != 0 {
        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &phi_ops);
    }
    phi_id
}

/// Dispatches a heap image operation over `ind.indirect_resources[1..]` (`EmitImageAccess` heap
/// path, spirvEmitterImage.cpp:689-702):
/// - Reads the slot word via `images::emit_heap_slot_word`.
/// - Extracts `(kind_id, element)` via `images::emit_heap_element`.
/// - For 1 kind: invokes `emit_kind` directly with `element` (no switch).
/// - For >1 kinds: emits `OpSelectionMerge` + `OpSwitch` over `kind_id`, invoking `emit_kind` once
///   per kind in its own case block and merging the result with `OpPhi` (or no merge value when
///   `result_type == 0`).
#[allow(clippy::too_many_arguments)]
pub fn emit_heap_dispatch<F>(
    b: &mut SpirvBuilder,
    u32c: &mut HashMap<u32, u32>,
    flat_srt: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ty_ptr_ssbo_u32: u32,
    ty_ptr_psb_elem_u32: u32,
    c0: u32,
    ind: &psvi_shc_ir::ir::IndirectImage,
    key_id: u32,
    result_type: u32,
    cur_label: &mut u32,
    mut emit_kind: F,
) -> u32
where
    F: FnMut(&mut SpirvBuilder, &mut HashMap<u32, u32>, &IndirectCandidate, u32) -> u32,
{
    let num_kinds = (ind.indirect_resources.len() - 1) as u32;
    let slot_word = images::emit_heap_slot_word(
        b,
        u32c,
        flat_srt,
        ty_bool,
        ty_u32,
        ty_u64,
        ty_ptr_ssbo_u32,
        ty_ptr_psb_elem_u32,
        c0,
        ind.indirect_mapping_offset,
        key_id,
    );
    let (kind_id, element) = images::emit_heap_element(b, u32c, ty_u32, slot_word, num_kinds);
    if num_kinds == 1 {
        emit_kind(b, u32c, &ind.indirect_resources[1], element)
    } else {
        emit_index_switch(b, kind_id, num_kinds, result_type, cur_label, |b, k, _| {
            emit_kind(b, u32c, &ind.indirect_resources[k as usize + 1], element)
        })
    }
}
