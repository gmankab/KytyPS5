// GPL-2.0-only. Unit tests for psvi-shc-spirv (Layout v0 and v1).

use psvi_shc_decode::decode_program;
use psvi_shc_ir::{HostProfile, LayoutVersion, Stage};
use psvi_shc_spirv::{KIND_BUFFERS, emit_spirv, verify_spirv_structure};
use psvi_shc_translate::{TranslateConfig, translate_program};

const S_ENDPGM: u32 = 0xbf81_0000;

#[test]
fn emits_valid_spirv_v0_and_v1_for_compute() {
    // s_buffer_load_dwordx4 s[4:7], s[0:3], 0x0
    let sbuf0 = (0x3du32 << 26) | (0x0a << 18) | (4 << 6);
    let sbuf1 = 125 << 25;
    // v_add_nc_u32 v1, s4, v0
    let vadd = (0x25u32 << 25) | (1 << 17) | 4;
    // buffer_store_dword v1, v0, s[8:11], 0 offen
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128 << 24) | (2 << 16) | (1 << 8);

    let decoded = decode_program(&[sbuf0, sbuf1, vadd, bstore0, bstore1, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Compute,
            shader_hash: 0x42,
            ..TranslateConfig::default()
        },
    )
    .unwrap();

    // Layout v0 (compatible with psvi-pipeline)
    let m0 = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m0.spirv).unwrap();
    assert_eq!(m0.layout_version, LayoutVersion::V0);
    assert_eq!(m0.descriptor_counts[KIND_BUFFERS as usize], 2);
    assert_ne!(m0.descriptor_mask & (1 << KIND_BUFFERS), 0);

    // Layout v1 (separate read-only NonWritable bindings)
    let p1 = HostProfile {
        layout: LayoutVersion::V1,
        ..HostProfile::default()
    };
    let m1 = emit_spirv(&ir, &p1).unwrap();
    verify_spirv_structure(&m1.spirv).unwrap();
    assert_eq!(m1.layout_version, LayoutVersion::V1);
    // Verify NonWritable decoration (24) is emitted in v1 for the read-only buffer!
    assert!(m1.spirv.contains(&24));
}

#[test]
fn emits_valid_spirv_for_pixel_stage() {
    let vmov = (0x3fu32 << 25) | (4 << 17) | (0x01 << 9) | 242;
    let exp0 = (0x3eu32 << 26) | (1 << 11) | 0xf;
    let exp1 = 4 | (4 << 8) | (4 << 16) | (4 << 24);
    let decoded = decode_program(&[vmov, exp0, exp1, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Pixel,
            ..TranslateConfig::default()
        },
    )
    .unwrap();
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
}

/// SHCBIND: only buffers a buffer operation accesses get a descriptor element, in resource order
/// (ShaderInfoCollection.cpp:296-315, DefineDescriptors spirvEmitterModule.cpp:240-247); the
/// shader data holds offsets/sizes/strides per element.
#[test]
fn buffer_elements_only_for_live_buffers() {
    use psvi_shc_ir::{AccessFlags, BufferId, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x52, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    // buffer 0: a descriptor table read only by the walker (no buffer operation)
    ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, true, false);
    let b1 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 4, dwords: 4 }, AccessFlags::READ, false, false);
    assert_eq!(b1, BufferId(1));
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let v = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b1, dword_offset: off, count: 1, unchecked_bounds: false });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b1, dword_offset: off, values: vec![v] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert_eq!(m.descriptor_counts[KIND_BUFFERS as usize], 1);
    // one element: one offset dword, one size dword, one stride dword
    assert_eq!(m.shader_data_dwords, 3);
}

/// (opcode, operands) of every instruction after the 5-word header.
fn insts(w: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            break;
        }
        out.push((w[i] & 0xffff, w[i + 1..i + n].to_vec()));
        i += n;
    }
    out
}

/// SHCWAVE: memory ordering as the reference emits it: S_BARRIER with buffer/image memory
/// semantics when the program writes a buffer (EmitBarrier, spirvEmitterFlow.cpp:719-739), a
/// memory barrier after each atomic (EmitAtomicMemoryBarrier, spirvEmitterMemoryHelpers.cpp:829-842),
/// store completion and cache invalidate (spirvEmitterFlow.cpp:703-717), and DS_CMPST as a
/// compare-exchange (it was emitted as an add).
#[test]
fn memory_ordering_follows_reference() {
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x53, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let old = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset: off, op: AtomicOp::CmpSwap, value: one, compare: Some(off) });
    ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: true, memory: true });
    ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: false, memory: true });
    ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: false, memory: false });
    let r = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferAtomic { buffer: b0, dword_offset: off, op: AtomicOp::Add, value: old, compare: None });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![r] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let consts: std::collections::HashMap<u32, u32> =
        is.iter().filter(|(op, a)| *op == 43 && a.len() == 3).map(|(_, a)| (a[1], a[2])).collect();
    let val = |id: u32| consts.get(&id).copied();
    assert!(is.iter().any(|(op, _)| *op == 230), "DS_CMPST is an OpAtomicCompareExchange");
    assert!(!is.iter().any(|(op, a)| *op == 234 && val(a[3]) == Some(2)), "no workgroup-scope add for DS_CMPST");
    let ctrl: Vec<(Option<u32>, Option<u32>, Option<u32>)> =
        is.iter().filter(|(op, _)| *op == 224).map(|(_, a)| (val(a[0]), val(a[1]), val(a[2]))).collect();
    assert!(ctrl.contains(&(Some(2), Some(2), Some(0x948))), "S_BARRIER with buffer/image semantics: {ctrl:?}");
    assert!(ctrl.contains(&(Some(3), Some(1), Some(0x844))), "store completion: {ctrl:?}");
    let mem: Vec<(Option<u32>, Option<u32>)> = is.iter().filter(|(op, _)| *op == 225).map(|(_, a)| (val(a[0]), val(a[1]))).collect();
    assert!(mem.contains(&(Some(1), Some(0x842))), "cache invalidate: {mem:?}");
    assert!(mem.contains(&(Some(2), Some(0x108))), "LDS atomic fence: {mem:?}");
    assert!(mem.contains(&(Some(1), Some(0x48))), "buffer atomic fence: {mem:?}");
}

/// SHC7: a wave64 compute program on a 32-lane host subgroup runs as two 32-lane halves per host
/// invocation (SpirvEmitter.cpp:45-48): half the local size (spirvEmitterModule.cpp:925-931), every
/// instruction twice, a 64-lane ballot from two 32-lane ballots (spirvEmitterProgram.cpp:521-543),
/// a shuffle from both halves selected by bit 5 of the lane (:565-588), one S_BARRIER
/// (EmitBlock :341-361), the guest index h + (h & ~31) + 32 * half (spirvEmitterHelpers.cpp:163-176).
#[test]
fn wave64_on_32_lane_host_runs_two_halves() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let build = |host: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x64, 64);
        ir.host_subgroup_size = host;
        ir.compute.workgroup_size = [128, 1, 1];
        let bb = ir.add_block();
        let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, false);
        let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
        let five = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(5));
        let p = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(tid, five));
        ir.emit(bb, IrType::Vec4U32, Uniformity::Uniform, IrOp::SubgroupBallot(p));
        ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: true, memory: true });
        let lane = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(40));
        let sh = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(tid, lane));
        ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: tid, values: vec![sh] });
        emit_spirv(&ir, &HostProfile::default()).unwrap()
    };
    let count = |m: &psvi_shc_spirv::EmittedModule, opc: u32| insts(&m.spirv).iter().filter(|(op, _)| *op == opc).count();
    let local = |m: &psvi_shc_spirv::EmittedModule| {
        insts(&m.spirv).iter().find(|(op, a)| *op == 16 && a.get(1) == Some(&17)).map(|(_, a)| a[2..5].to_vec())
    };
    let (one, two) = (build(0), build(32));
    verify_spirv_structure(&two.spirv).unwrap();
    assert_eq!(local(&one), Some(vec![128, 1, 1]));
    assert_eq!(local(&two), Some(vec![64, 1, 1]), "half the local size");
    // OpGroupNonUniformBallot (339): one per half, each building the 64-lane mask from two
    assert_eq!(count(&one, 339), 1);
    assert_eq!(count(&two, 339), 4);
    // OpGroupNonUniformShuffle (345): both halves' values in each half
    assert_eq!(count(&two, 345), 4);
    // S_BARRIER (OpControlBarrier 224) once
    assert_eq!(count(&one, 224), count(&two, 224));
    assert!(!two.gaps.iter().any(|g| g.contains("wave-level")), "{:?}", two.gaps);
}
