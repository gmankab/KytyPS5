// GPL-2.0-only. The image-heap IR contract (README "Image heap: IR contract for the emitter"):
// one sampled image that the specialization makes a resident-heap root with two slot kinds.

use psvi_shc_ir::ir::{KeySource, image_heap};
use psvi_shc_ir::spec::{ImageSpec, SamplerSpec, Specialization};
use psvi_shc_ir::{
    AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Stage, Uniformity,
};

/// IR of `v = image_sample(heap[s_buffer_load_dwordx8(table, soffset)], sampler0, (0.5, 0.5))`
/// as the translator leaves it: the table read's dynamic offset is recorded as the key source.
fn heap_program() -> (IrProgram, psvi_shc_ir::types::ValueId) {
    let mut ir = IrProgram::new(Stage::Pixel, 0x1234, 64);
    let b = ir.add_block();
    let soffset = ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
    let half = ir.emit(b, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.5f32.to_bits()));
    let image = ir.resources.get_or_insert_image(
        ResourceSource::Fixed(0),
        AccessFlags { read: true, written: false, atomic: false },
        ImageDimension::Dim2D,
        false,
        false,
        false,
        false,
    );
    let sampler = ir.resources.get_or_insert_sampler(ResourceSource::Fixed(1), false);
    let v = ir.emit(
        b,
        IrType::Vec4F32,
        Uniformity::Varying,
        IrOp::ImageSample { image, sampler, coords: vec![half, half], lod: None, bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,},
    );
    ir.key_sources.insert(v.0, (Some(KeySource { dynamic: soffset, immediate: 0x40, buffer_table: true }), None));
    // the specialization: image 0 is a heap root (mapping at flattened-SRT word 7); images 1 and
    // 2 are its slot kinds (float 2D, uint 2D)
    let root = ImageSpec { numeric_class: 1, dimension: 3, mip_count: 1, indirect_root: 0, indirect_mapping_offset: 7, heap: true, ..ImageSpec::default() };
    ir.specialization = Some(Specialization {
        buffers: vec![],
        images: vec![root, root, ImageSpec { numeric_class: 2, ..root }],
        samplers: vec![SamplerSpec { indirect_root: u32::MAX, ..SamplerSpec::default() }],
    });
    (ir, v)
}

#[test]
fn heap_root_carries_the_reference_fields_and_a_key() {
    let (mut ir, v) = heap_program();
    assert_eq!(psvi_shc_ir::indirect::fill_indirect(&mut ir), 1);
    let ind = ir.resources.images[0].indirect.clone().expect("heap root");
    assert!(ind.heap);
    assert_eq!(ind.indirect_mapping_offset, 7);
    // [0] = the root, then one image per slot kind
    let kinds: Vec<(u32, u32)> = ind.indirect_resources.iter().map(|c| (c.resource, c.numeric_class)).collect();
    assert_eq!(kinds, vec![(0, 1), (1, 1), (2, 2)]);
    assert!(ir.resources.samplers[0].indirect.is_none());

    // no plan facts needed for a V# table: key = (soffset & ~3) + (0x40 & ~3), MAX when it wraps
    let missing = psvi_shc_ir::indirect::materialize_keys(&mut ir, &|_| None, &|_| None);
    assert_eq!(missing, 0);
    let key = *ir.image_keys.get(&v.0).expect("key of the sample");
    let insts = &ir.blocks[0].insts;
    let def = |id: psvi_shc_ir::types::ValueId| insts.iter().find(|i| i.id == id).map(|i| i.op.clone());
    let Some(IrOp::Select { cond, if_true, if_false }) = def(key) else { panic!("key is a select") };
    assert_eq!(def(if_false), Some(IrOp::ConstU32(u32::MAX)));
    let Some(IrOp::IAdd(d, imm)) = def(if_true) else { panic!("byte offset") };
    assert_eq!(def(imm), Some(IrOp::ConstU32(0x40)));
    assert_eq!(def(cond), Some(IrOp::CmpLeU(d, if_true)));
    // the key is computed before the operation
    let pos = |id| insts.iter().position(|i| i.id == id).unwrap();
    assert!(pos(key) < pos(v));
    assert!(ir.key_sources.is_empty());
    assert_eq!((image_heap::SET, image_heap::BINDING, image_heap::KIND_SHIFT), (1, 0, 20));
}
