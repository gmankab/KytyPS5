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

/// Evaluates u32-bit dataflow in emitted SPIR-V for the store-merge tests: shader-data loads
/// are zero, every CAS-loop phi and OpAtomicLoad is the given old memory word, everything else is
/// computed. Float instructions operate on their f32 bit pattern.
struct Eval {
    ops: std::collections::HashMap<u32, (u32, Vec<u32>)>,
    consts: std::collections::HashMap<u32, u32>,
    old_mem: u32,
    memo: std::collections::HashMap<u32, u32>,
}

impl Eval {
    fn new(words: &[u32], old_mem: u32) -> Self {
        let mut ops = std::collections::HashMap::new();
        let mut consts = std::collections::HashMap::new();
        // opcodes that produce a value and that the store-merge tests may evaluate
        const VALUE_OPS: &[u32] = &[
            61, 109, 110, 111, 112, 113, 124, 128, 130, 132, 133, 134, 136, 137, 156, 165, 166, 167, 168, 169, 170, 171, 172, 174, 176, 178, 194,
            196, 197, 198, 199, 200, 201, 202, 203, 12, 227, 245,
        ];
        for (op, a) in insts(words) {
            if a.len() < 2 {
                continue;
            }
            match op {
                41 => {
                    consts.insert(a[1], 1);
                }
                42 => {
                    consts.insert(a[1], 0);
                }
                43 => {
                    consts.insert(a[1], a[2]);
                }
                _ if VALUE_OPS.contains(&op) => {
                    ops.insert(a[1], (op, a.clone()));
                }
                _ => {}
            }
        }
        Self { ops, consts, old_mem, memo: std::collections::HashMap::new() }
    }
    fn v(&mut self, id: u32) -> u32 {
        if let Some(&c) = self.consts.get(&id) {
            return c;
        }
        if let Some(&m) = self.memo.get(&id) {
            return m;
        }
        let Some((op, a)) = self.ops.get(&id).cloned() else { panic!("no producer for {id}") };
        let a = a.as_slice();
        let val = match op {
            61 | 227 | 245 => self.old_mem, // shader-data load / atomic load / CAS phi: first iteration
            113 | 124 => self.v(a[2]),      // OpUConvert / OpBitcast (u32 <-> i32 <-> f32 bits)
            128 => self.v(a[2]).wrapping_add(self.v(a[3])),
            130 => self.v(a[2]).wrapping_sub(self.v(a[3])),
            132 => self.v(a[2]).wrapping_mul(self.v(a[3])),
            194 => self.v(a[2]).wrapping_shr(self.v(a[3])),
            196 => self.v(a[2]).wrapping_shl(self.v(a[3])),
            197 => self.v(a[2]) | self.v(a[3]),
            198 => self.v(a[2]) ^ self.v(a[3]),
            199 => self.v(a[2]) & self.v(a[3]),
            200 => !self.v(a[2]),
            165 => u32::from(self.v(a[2]) != self.v(a[3])),
            166 => u32::from(self.v(a[2]) != 0 || self.v(a[3]) != 0),
            167 => u32::from(self.v(a[2]) != 0 && self.v(a[3]) != 0),
            168 => u32::from(self.v(a[2]) == 0),
            169 => if self.v(a[2]) != 0 { self.v(a[3]) } else { self.v(a[4]) },
            170 => u32::from(self.v(a[2]) == self.v(a[3])),
            171 => u32::from(self.v(a[2]) != self.v(a[3])),
            174 => u32::from(self.v(a[2]) >= self.v(a[3])),
            176 => u32::from(self.v(a[2]) < self.v(a[3])),
            178 => u32::from(self.v(a[2]) <= self.v(a[3])),
            172 => u32::from(self.v(a[2]) > self.v(a[3])),
            203 => {
                // OpBitFieldUExtract: base, offset, count
                let (x, off, w) = (self.v(a[2]), self.v(a[3]), self.v(a[4]));
                (x >> off) & ((1u32 << w) - 1)
            }
            201 => {
                // OpBitFieldInsert: base, insert, offset, count
                let (base, ins, off, w) = (self.v(a[2]), self.v(a[3]), self.v(a[4]), self.v(a[5]));
                let mask = (1u32 << w) - 1;
                (base & !(mask << off)) | ((ins & mask) << off)
            }
            12 => {
                // OpExtInst GLSLstd450: a = [ty, id, set, num, operands...]
                let num = a[3];
                match num {
                    2 => f32::from_bits(self.v(a[4])).round_ties_even().to_bits(), // RoundEven
                    4 => f32::from_bits(self.v(a[4])).abs().to_bits(),              // FAbs
                    37 => f32::from_bits(self.v(a[4])).min(f32::from_bits(self.v(a[5]))).to_bits(),
                    40 => f32::from_bits(self.v(a[4])).max(f32::from_bits(self.v(a[5]))).to_bits(),
                    43 => {
                        let x = f32::from_bits(self.v(a[4]));
                        x.clamp(f32::from_bits(self.v(a[5])), f32::from_bits(self.v(a[6]))).to_bits()
                    }
                    39 => ((self.v(a[4]) as i32).min(self.v(a[5]) as i32)) as u32,
                    42 => ((self.v(a[4]) as i32).max(self.v(a[5]) as i32)) as u32,
                    38 => self.v(a[4]).min(self.v(a[5])),
                    41 => self.v(a[4]).max(self.v(a[5])),
                    other => panic!("ext inst {other} not evaluated"),
                }
            }
            109 => f32::from_bits(self.v(a[2])) as u32, // OpConvertFToU (truncates)
            110 => f32::from_bits(self.v(a[2])) as i32 as u32, // OpConvertFToS
            111 => ((self.v(a[2]) as i32) as f32).to_bits(), // OpConvertSToF
            112 => (self.v(a[2]) as f32).to_bits(),          // OpConvertUToF
            133 => (f32::from_bits(self.v(a[2])) * f32::from_bits(self.v(a[3]))).to_bits(), // OpFMul
            136 => (f32::from_bits(self.v(a[2])) / f32::from_bits(self.v(a[3]))).to_bits(), // OpFDiv
            156 => u32::from(f32::from_bits(self.v(a[2])).is_nan()), // OpIsNan
            other => panic!("opcode {other} not evaluated (id {id})"),
        };
        self.memo.insert(id, val);
        val
    }
}

/// shc-subword-stores: a sub-dword formatted store must merge each component into the shared
/// dword instead of recording "formatted buffer store ... not lowered" (StoreSubwordInBounds,
/// spirvEmitterMemory.cpp:658-692): shift = (address & 3) * 8, merged = (old & ~mask) | (data << shift)
/// through a compare-exchange loop, one per component.
#[test]
fn subword_formatted_store_merges_into_dwords() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    // 60 = k8_8_8_8UInt (gpu_defs.h:356-364): four 8-bit unsigned components in one dword
    let mut ir = IrProgram::new(Stage::Compute, 0x5a, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(8));
    let vals: Vec<_> = [0xaau32, 0xbb, 0xcc, 0xdd]
        .iter()
        .map(|&v| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v)))
        .collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 60 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    // one compare-exchange loop per component
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 4, "one atomic merge per byte component: {cas:?}");
    // byte-level check: each merge replaces only its byte of the old dword
    let old = 0x1122_3344u32;
    for (k, a) in cas.iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, old);
        let next = ev.v(a[6]); // OpAtomicCompareExchange operands: value, comparator
        let want = [0xaau32, 0xbb, 0xcc, 0xdd][k] << (8 * k as u32);
        let mask = 0xffu32 << (8 * k as u32);
        assert_eq!(next, (old & !mask) | want, "component {k} must merge byte {k}");
    }
    // 27 = k16_16UInt (gpu_defs.h:322-330): two 16-bit components
    let mut ir = IrProgram::new(Stage::Compute, 0x5b, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(4));
    let vals: Vec<_> = [0x1234u32, 0xabcd]
        .iter()
        .map(|&v| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v)))
        .collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 27 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 2, "one atomic merge per half component: {cas:?}");
    let old = 0xdead_beefu32;
    for (k, want_v) in [0x1234u32, 0xabcd].iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, old);
        let next = ev.v(cas[k][6]);
        let mask = 0xffffu32 << (16 * k as u32);
        assert_eq!(next, (old & !mask) | (want_v << (16 * k as u32)), "half {k}");
    }
    // 56 = k8_8_8_8UNorm: the float values encode to bytes through the reference's
    // clamp/scale/round-even chain (EncodeFormattedStoreComponent, spirvEmitterMemoryHelpers.cpp:697-728)
    let mut ir = IrProgram::new(Stage::Compute, 0x5c, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals: Vec<_> = [0.5f32, 1.0, 0.25, -0.5]
        .iter()
        .map(|&v| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v.to_bits())))
        .collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 56 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 4);
    // unorm-8 of 0.5 rounds 127.5 to even = 128 = 0x80; 1.0 -> 255; 0.25 -> round(63.75) = 64; -0.5 clamps to 0
    let want = [0x80u32, 0xff, 0x40, 0x00];
    let old = 0xffff_ffffu32;
    for (k, w) in want.iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, old);
        let next = ev.v(cas[k][6]);
        let mask = 0xffu32 << (8 * k as u32);
        assert_eq!(next, (old & !mask) | (w << (8 * k as u32)), "unorm byte {k}");
    }
}

/// shc-subword-stores: a packed bitfield format (11_11_10 / 2_10_10_10 / 10_10_10_2 families)
/// assembles every component into the single format dword with OpBitFieldInsert and stores it
/// whole — no per-component atomic merge (spirvEmitterMemory.cpp:1050-1072).
#[test]
fn packed_formatted_store_assembles_one_dword() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    // 48 = k2_10_10_10UInt (gpu_defs.h:366-374): bits [2,10,10,10] at bit offsets [0,2,12,22]
    let mut ir = IrProgram::new(Stage::Compute, 0x5d, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(4));
    // values wider than their field must be masked by the insert
    let vals: Vec<_> = [3u32, 0x155, 0x2aa, 0x3ff]
        .iter()
        .map(|&v| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v)))
        .collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 48 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    // four BitFieldInsert (201) ops and no compare-exchange loop
    assert_eq!(is.iter().filter(|(op, _)| *op == 201).count(), 4, "one insert per packed component");
    assert!(!is.iter().any(|(op, _)| *op == 230), "packed store must not CAS-merge");
    // the single OpStore (62) writes the assembled dword
    let stores: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 62).map(|(_, a)| a).collect();
    assert_eq!(stores.len(), 1, "packed format stores one dword: {stores:?}");
    let mut ev = Eval::new(&m.spirv, 0);
    let want = 3u32 | (0x155 << 2) | (0x2aa << 12) | (0x3ff << 22);
    assert_eq!(ev.v(stores[0][1]), want, "packed 2_10_10_10 dword");
    // 34 = k11_11_10UInt (30 + 4): three components, 11/11/10 bits at offsets 0/11/22
    let mut ir = IrProgram::new(Stage::Compute, 0x5e, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals: Vec<_> = [0x7ffu32, 0x123, 0x2ab]
        .iter()
        .map(|&v| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v)))
        .collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 34 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let stores: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 62).map(|(_, a)| a).collect();
    assert_eq!(stores.len(), 1);
    let mut ev = Eval::new(&m.spirv, 0);
    // 0x7ff is 11 bits -> masked to 0x7ff; 0x123 fits; 0x2ab is 10 bits -> masked to 0x2ab
    let want = 0x7ffu32 | (0x123 << 11) | (0x2ab << 22);
    assert_eq!(ev.v(stores[0][1]), want, "packed 11_11_10 dword");
}
