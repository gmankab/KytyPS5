// GPL-2.0-only. Tests for image heap declarations.

use psvi_shc_spirv::heap::{HeapDecls, HeapKind};
use psvi_shc_ir::{IrProgram, ImageResource, ImageId, ResourceSource, AccessFlags, ImageDimension};
use psvi_shc_ir::spec::{Specialization, ImageSpec};
use std::collections::HashMap;

/// Helper to create a minimal IrProgram with heap images.
fn make_ir_with_heap_images(kinds: &[HeapKind]) -> IrProgram {
    let mut ir = IrProgram::default();
    
    // Create images
    for i in 0..kinds.len() {
        let img = ImageResource {
            identity: vec![],
            id: ImageId(i as u32),
            source: ResourceSource::Fixed(0),
            access: AccessFlags::default(),
            dimension: ImageDimension::Dim2D,
            is_depth_compare: false,
            is_cube: false,
            binding_kind: 0,
            storage: false,
            mip_dynamic: false,
            r128: false,
        };
        ir.resources.images.push(img);
    }
    
    // Create specialization with heap=true for each image
    let mut spec = Specialization::default();
    for kind in kinds {
        let img_spec = match kind {
            HeapKind::Float2D => ImageSpec {
                heap: true,
                numeric_class: 1, // Float
                dimension: 3, // Dim2D
                ..Default::default()
            },
            HeapKind::Uint2D => ImageSpec {
                heap: true,
                numeric_class: 2, // Uint
                dimension: 3,
                ..Default::default()
            },
            HeapKind::Sint2D => ImageSpec {
                heap: true,
                numeric_class: 3, // Sint
                dimension: 3,
                ..Default::default()
            },
            HeapKind::Float2DArray => ImageSpec {
                heap: true,
                numeric_class: 1,
                dimension: 5, // Dim2DArray
                ..Default::default()
            },
            HeapKind::Float3D => ImageSpec {
                heap: true,
                numeric_class: 1,
                dimension: 4, // Dim3D
                ..Default::default()
            },
            HeapKind::Depth2D => ImageSpec {
                heap: true,
                numeric_class: 1,
                dimension: 3,
                ..Default::default()
            },
            HeapKind::Uint2DArray => ImageSpec {
                heap: true,
                numeric_class: 2,
                dimension: 5,
                ..Default::default()
            },
            HeapKind::Sint2DArray => ImageSpec {
                heap: true,
                numeric_class: 3,
                dimension: 5,
                ..Default::default()
            },
            HeapKind::Uint3D => ImageSpec {
                heap: true,
                numeric_class: 2,
                dimension: 4,
                ..Default::default()
            },
            HeapKind::Sint3D => ImageSpec {
                heap: true,
                numeric_class: 3,
                dimension: 4,
                ..Default::default()
            },
        };
        spec.images.push(img_spec);
    }
    ir.specialization = Some(spec);
    
    ir
}

#[test]
fn heap_declarations_single_kind() {
    let kinds = vec![HeapKind::Float2D];
    let ir = make_ir_with_heap_images(&kinds);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    let mut descriptor_counts = vec![0u32; 58];
    let mut descriptor_mask = 0u64;
    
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
        &mut descriptor_counts,
        &mut descriptor_mask,
    );
    
    // Verify heap is used
    assert!(heap.used, "Heap should be marked as used");
    
    // Verify we have one array declaration
    assert_eq!(heap.arrays.len(), 1, "Should have one array for Float2D");
    
    let decl = &heap.arrays[0];
    assert_eq!(decl.kind, HeapKind::Float2D, "Array should be for Float2D");
    
    // Verify set 1, binding 0 decorations
    // (In a real test, we'd check the actual SPIR-V decorations, but for now we verify the structure)
    assert!(decl.var > 0, "Variable ID should be allocated");
    assert!(decl.ty_img > 0, "Image type ID should be allocated");
}

#[test]
fn heap_declarations_multiple_kinds() {
    let kinds = vec![
        HeapKind::Float2D,
        HeapKind::Uint2D,
        HeapKind::Float2DArray,
    ];
    let ir = make_ir_with_heap_images(&kinds);
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    let mut descriptor_counts = vec![0u32; 58];
    let mut descriptor_mask = 0u64;
    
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
        &mut descriptor_counts,
        &mut descriptor_mask,
    );
    
    assert!(heap.used);
    assert_eq!(heap.arrays.len(), 3, "Should have three arrays");
    
    // Verify each kind is present
    let declared_kinds: Vec<_> = heap.arrays.iter().map(|d| d.kind).collect();
    assert!(declared_kinds.contains(&HeapKind::Float2D));
    assert!(declared_kinds.contains(&HeapKind::Uint2D));
    assert!(declared_kinds.contains(&HeapKind::Float2DArray));
}

#[test]
fn heap_declarations_no_heap_images() {
    // Create IR with no heap images
    let ir = IrProgram::default();
    
    let mut b = psvi_shc_spirv::builder::SpirvBuilder::new();
    let mut types = psvi_shc_spirv::images::TypeCache::default();
    let mut u32_consts = HashMap::new();
    let mut descriptor_counts = vec![0u32; 58];
    let mut descriptor_mask = 0u64;
    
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
        &mut descriptor_counts,
        &mut descriptor_mask,
    );
    
    // Verify heap is not used when there are no heap images
    assert!(!heap.used, "Heap should not be marked as used");
    assert_eq!(heap.arrays.len(), 0, "Should have no array declarations");
}
