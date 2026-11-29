// GPL-2.0-only. Tests for image heap declarations.

use psvi_shc_spirv::heap::HeapDecls;
use psvi_shc_ir::{IrProgram, ImageResource, ImageId, ResourceSource, AccessFlags, ImageDimension};
use psvi_shc_ir::spec::{Specialization, ImageSpec};
use psvi_shc_ir::ir::{IndirectImage, IndirectCandidate};
use std::collections::HashMap;

/// Helper to create a minimal IrProgram with heap images.
fn make_ir_with_heap_images(candidates: &[IndirectCandidate]) -> IrProgram {
    let mut ir = IrProgram::default();
    
    // Create a root image with heap=true and indirect_resources.
    let img = ImageResource {
        identity: vec![],
        id: ImageId(0),
        source: ResourceSource::Fixed(0),
        access: AccessFlags::default(),
        dimension: ImageDimension::Dim2D,
        is_depth_compare: false,
        is_cube: false,
        binding_kind: 0,
        storage: false,
        mip_dynamic: false,
        r128: false,
        indirect: Some(IndirectImage {
            heap: true,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
            indirect_resources: {
                let mut resources = vec![IndirectCandidate {
                    resource: 0,
                    numeric_class: 1,
                    dimension: 3,
                    cube: false,
                    depth_compare: false,
                    storage: false,
                    mip_count: 1,
                }];
                resources.extend_from_slice(candidates);
                resources
            },
        }),
    };
    ir.resources.images.push(img);
    
    // Create specialization with heap=true for the root image.
    let mut spec = Specialization::default();
    spec.images.push(ImageSpec {
        heap: true,
        numeric_class: 1,
        dimension: 3,
        ..Default::default()
    });
    ir.specialization = Some(spec);
    
    ir
}

#[test]
fn heap_declarations_single_kind() {
    let candidates = vec![
        IndirectCandidate {
            resource: 1,
            numeric_class: 1, // Float
            dimension: 3, // Dim2D
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
    ];
    let ir = make_ir_with_heap_images(&candidates);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    // Create base types
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    // Declare heap arrays
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    // Verify heap is used
    assert!(heap.used, "Heap should be marked as used");
    
    // Verify we have one array declaration
    assert_eq!(heap.arrays.len(), 1, "Should have one array for the single kind");
    
    let decl = &heap.arrays[0];
    assert_eq!(decl.resource_index, 1, "Array should be for resource_index 1");
    
    // Verify set 1, binding 0 decorations
    // (In a real test, we'd check the actual SPIR-V decorations, but for now we verify the structure)
    assert!(decl.var > 0, "Variable ID should be allocated");
    assert!(decl.ty_img > 0, "Image type ID should be allocated");
}

#[test]
fn heap_declarations_multiple_kinds() {
    let candidates = vec![
        IndirectCandidate {
            resource: 1,
            numeric_class: 1, // Float
            dimension: 3, // Dim2D
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
        IndirectCandidate {
            resource: 2,
            numeric_class: 2, // Uint
            dimension: 3,
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
        IndirectCandidate {
            resource: 3,
            numeric_class: 1, // Float
            dimension: 5, // Dim2DArray
            cube: false,
            depth_compare: false,
            storage: false,
            mip_count: 1,
        },
    ];
    let ir = make_ir_with_heap_images(&candidates);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    assert!(heap.used);
    assert_eq!(heap.arrays.len(), 3, "Should have three arrays");
    
    // Verify each resource_index is present
    let resource_indices: Vec<_> = heap.arrays.iter().map(|d| d.resource_index).collect();
    assert!(resource_indices.contains(&1));
    assert!(resource_indices.contains(&2));
    assert!(resource_indices.contains(&3));
}

#[test]
fn heap_declarations_no_heap_images() {
    // Create IR with no heap images
    let ir = IrProgram::default();
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    
    let heap = HeapDecls::declare(
        &mut b,
        &ir,
        ty_u32,
        ty_i32,
        ty_f32,
        &mut types,
        &mut u32_consts,
    );
    
    // Verify heap is not used when there are no heap images
    assert!(!heap.used, "Heap should not be marked as used");
    assert_eq!(heap.arrays.len(), 0, "Should have no array declarations");
}
