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

/// SHC7: ds_cmpst_rtn_b64 lowers to a 64-bit compare-exchange over a second, u64 view of the
/// workgroup array (SharedAtomicCmpSwap64, Memory.cpp:1102; EnsureLdsStorage
/// spirvEmitterMemoryHelpers.cpp:325-343): both views are explicit-layout Blocks decorated
/// Aliased under SPV_KHR_workgroup_memory_explicit_layout, and the old qword comes back as a
/// v2u32 composite for the two destination dwords.
#[test]
fn lds_cmpst_b64_uses_u64_view() {
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x65, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let old = ir.emit(
        bb,
        IrType::Vec2U32,
        Uniformity::Varying,
        IrOp::SharedAtomic64 { byte_offset: off, op: AtomicOp::CmpSwap, value_lo: one, value_hi: two, compare_lo: off, compare_hi: one },
    );
    let lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 0 });
    let hi = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 1 });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![lo, hi] });
    // a plain u32 LDS access keeps working through the Block member index
    let v = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedLoad { byte_offset: off });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: one, values: vec![v] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let caps: Vec<u32> = is.iter().filter(|(op, _)| *op == 17).map(|(_, a)| a[0]).collect();
    assert!(caps.contains(&11) && caps.contains(&12) && caps.contains(&4428), "Int64, Int64Atomics, WorkgroupMemoryExplicitLayoutKHR: {caps:?}");
    // one 64-bit OpAtomicCompareExchange and the v2u32 composite split
    assert!(is.iter().any(|(op, _)| *op == 230), "OpAtomicCompareExchange for the qword CAS");
    assert!(is.iter().any(|(op, _)| *op == 80), "OpCompositeConstruct for the old pair");
    assert!(is.iter().any(|(op, _)| *op == 81), "OpCompositeExtract for the destination dwords");
    let aliased = is.iter().filter(|(op, a)| *op == 71 && a.get(1) == Some(&20)).count();
    assert!(aliased >= 2, "both LDS views decorated Aliased: {aliased}");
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

/// f16 -> f32 for the store/load format tests (IEEE binary16).
fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    sign
        * match e {
            0 => m * 2f32.powi(-24),
            31 => {
                if m == 0.0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            _ => (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15),
        }
}

/// f32 -> f16 bits, round-to-nearest-even (what PackHalf2x16 does on the drivers we target).
fn f32_to_f16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax > 65504.0 {
        return sign | 0x7c00; // finite overflow -> infinity (round-up boundary is 65520)
    }
    let b = ax.to_bits();
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    let mut e = exp - 127 + 15;
    if e <= 0 {
        // subnormal or zero: value = mantissa * 2^-24
        if e < -10 {
            return sign;
        }
        let shift = (14 - e) as u32; // drop hidden bit + mantissa low bits
        let m = (mant | 0x80_0000) >> shift;
        let rem = (mant | 0x80_0000) & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let mut r = m + u32::from(rem > half || (rem == half && m & 1 == 1));
        // rounding can carry into the min normal exponent
        if r & 0x400 != 0 {
            r = 0x400;
        }
        return sign | (r as u16 & 0x3ff);
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    m += u32::from(rem > 0x1000 || (rem == 0x1000 && m & 1 == 1));
    if m & 0x400 != 0 {
        // mantissa carried into the exponent
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((e as u16) << 10) | (m as u16 & 0x3ff)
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
            61, 81, 109, 110, 111, 112, 113, 124, 128, 130, 132, 133, 134, 136, 137, 156, 165, 166, 167, 168, 169, 170, 171, 172, 174, 176, 178, 194,
            196, 197, 198, 199, 200, 201, 202, 203, 12, 80, 227, 245,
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
            202 => {
                // OpBitFieldSExtract: base, offset, count, sign-extended
                let (x, off, w) = (self.v(a[2]), self.v(a[3]), self.v(a[4]));
                let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
                let v = (x >> off) & mask;
                if w > 0 && w < 32 && (v >> (w - 1)) & 1 == 1 { v | !mask } else { v }
            }
            80 => self.v(a[2]), // OpCompositeConstruct: model lane 0 (consumers read lanes via 81)
            81 => {
                // OpCompositeExtract: composite, literal lane — only lane 0 of a vector is
                // modeled; a construct's lane is read from its operands
                let comp = a[2];
                let lane = a[3] as usize;
                if let Some((80, cargs)) = self.ops.get(&comp).cloned() {
                    self.v(cargs[2 + lane])
                } else {
                    assert_eq!(lane, 0, "only lane 0 of ext-produced vectors is modeled");
                    self.v(comp)
                }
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
                    58 => {
                        // PackHalf2x16: operand is a v2f32 construct; read its two f32 lanes
                        let Some((80, cargs)) = self.ops.get(&a[4]).cloned() else {
                            panic!("pack operand is not a composite construct")
                        };
                        let lo = f32::from_bits(self.v(cargs[2]));
                        let hi = f32::from_bits(self.v(cargs[3]));
                        (f32_to_f16_bits(lo) as u32) | ((f32_to_f16_bits(hi) as u32) << 16)
                    }
                    62 => {
                        // UnpackHalf2x16: model lane 0 only (the emitter extracts lane 0)
                        f16_to_f32_bits((self.v(a[4]) & 0xffff) as u16).to_bits()
                    }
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

/// Runs `spirv-val` on an emitted module when the tool is on PATH (as the other tests do).
fn run_spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("psvi-shc-spirv-test-{}-{tag}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(r.status.success(), "spirv-val ({tag}): {}", String::from_utf8_lossy(&r.stderr));
}

/// Structural CFG check for when spirv-val is not on PATH: every block ends in a terminator
/// and every OpPhi's incoming blocks are exactly the block's control-flow predecessors. This is
/// what the bounds-gate wiring (selections around whole CAS loops) gets wrong when it is wrong.
fn verify_cfg(words: &[u32], tag: &str) {
    let is = insts(words);
    let mut cur: Option<u32> = None;
    let mut terminated = false;
    let mut preds: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    let mut phis: Vec<(u32, u32, Vec<u32>)> = Vec::new(); // (block, result id, incoming labels)
    for (op, a) in &is {
        match op {
            248 => {
                // OpLabel
                if let Some(prev) = cur {
                    assert!(terminated, "{tag}: block {prev} ends without a terminator");
                }
                cur = Some(a[0]);
                terminated = false;
            }
            249 => {
                // OpBranch
                preds.entry(a[0]).or_default().push(cur.unwrap());
                terminated = true;
            }
            250 => {
                // OpBranchConditional
                preds.entry(a[1]).or_default().push(cur.unwrap());
                preds.entry(a[2]).or_default().push(cur.unwrap());
                terminated = true;
            }
            252 | 253 | 254 | 255 => terminated = true, // OpKill / OpReturn / OpReturnValue / OpUnreachable
            245 => {
                // OpPhi: pairs of (value, block) from operand 2
                let incoming: Vec<u32> = a[2..].chunks(2).map(|pair| pair[1]).collect();
                phis.push((cur.unwrap(), a[1], incoming));
            }
            _ => {}
        }
    }
    if let Some(prev) = cur {
        assert!(terminated, "{tag}: last block {prev} ends without a terminator");
    }
    for (blk, id, inc) in &phis {
        let mut p = preds.get(blk).cloned().unwrap_or_default();
        p.sort_unstable();
        let mut i2 = inc.clone();
        i2.sort_unstable();
        assert_eq!(p, i2, "{tag}: phi {id} incoming blocks differ from the control-flow predecessors of {blk}");
    }
}

/// shc-ftz: the translator emulates the guest's flush-to-zero on the inputs of V_RCP / V_RSQ /
/// V_SQRT / V_LOG as `select(|a| < FLT_MIN, a * 0, a)` (EmitFlushF32DenormToSignedZero,
/// spirvEmitterAluHelpers.cpp:163-175). With `HostProfile::denorm_flush_to_zero` (the device's
/// shaderDenormFlushToZeroFloat32) the module declares DenormFlushToZero 32 and the emulation's
/// instructions are gone; the value that reached the op is the same one the select would return.
#[test]
fn denorm_flush_native_float_controls() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x67, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let x = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(0x3fc0_0000)); // 1.5
    let abs = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(x));
    let min = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x0080_0000));
    let den = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpLt(abs, min));
    let zero = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
    let sz = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(x, zero));
    let a = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: den, if_true: sz, if_false: x });
    let r = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FRcp(a));
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![r] });

    // the id of the OpConstant holding 1.5 (the flush input)
    let input = |is: &[(u32, Vec<u32>)]| {
        is.iter().find(|(op, a)| *op == 43 && a.get(2) == Some(&0x3fc0_0000)).map(|(_, a)| a[1]).expect("1.5 constant")
    };
    let divisor = |is: &[(u32, Vec<u32>)]| {
        is.iter().find(|(op, _)| *op == 136).map(|(_, a)| a[3]).expect("OpFDiv of V_RCP")
    };

    let p = HostProfile { denorm_flush_to_zero: true, ..HostProfile::default() };
    let m = emit_spirv(&ir, &p).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "native-denorm");
    let is = insts(&m.spirv);
    assert!(is.iter().any(|(op, a)| *op == 17 && a == &[4465]), "capability DenormFlushToZero");
    assert!(
        is.iter().any(|(op, a)| *op == 16 && a.len() == 3 && a[1] == 4460 && a[2] == 32),
        "execution mode DenormFlushToZero 32"
    );
    // the emulation is not emitted: no FAbs, no FOrdLessThan, no a * 0
    assert!(!is.iter().any(|(op, a)| *op == 12 && a.get(3) == Some(&4)), "no GLSL FAbs");
    assert!(!is.iter().any(|(op, _)| *op == 184), "no FOrdLessThan");
    assert!(!is.iter().any(|(op, _)| *op == 133), "no FMul");
    assert_eq!(divisor(&is), input(&is), "V_RCP takes the unmodified input");
    let emulated = emit_spirv(&ir, &HostProfile::default()).unwrap();
    assert!(
        m.spirv_instruction_count < emulated.spirv_instruction_count,
        "fewer instructions: {} vs {}",
        m.spirv_instruction_count,
        emulated.spirv_instruction_count
    );
}

/// The default profile keeps today's emulation: the select is emitted and the native mode is not.
#[test]
fn denorm_flush_emulated_by_default() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x68, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let x = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(0x3fc0_0000));
    let abs = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(x));
    let min = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x0080_0000));
    let den = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpLt(abs, min));
    let zero = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
    let sz = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(x, zero));
    let a = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: den, if_true: sz, if_false: x });
    let r = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FRcp(a));
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![r] });

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "emulated-denorm");
    let is = insts(&m.spirv);
    assert!(!is.iter().any(|(op, a)| *op == 17 && a == &[4465]), "no DenormFlushToZero capability");
    assert!(!is.iter().any(|(op, a)| *op == 16 && a.get(1) == Some(&4460)), "no DenormFlushToZero mode");
    assert!(is.iter().any(|(op, _)| *op == 184), "FOrdLessThan of the emulation");
    assert!(is.iter().any(|(op, _)| *op == 133), "a * 0 of the emulation");
    // the flushed zero comes back to the unmodified input
    let input = is.iter().find(|(op, a)| *op == 43 && a.get(2) == Some(&0x3fc0_0000)).map(|(_, a)| a[1]).expect("1.5 constant");
    let div = is.iter().find(|(op, _)| *op == 136).map(|(_, a)| a[3]).expect("OpFDiv of V_RCP");
    let select = is.iter().find(|(op, a)| *op == 169 && a[1] == div).expect("the emulation's select");
    assert_eq!(select.1[4], input, "select returns the input when it is not a denormal");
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
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 60, data_bits: 32, component_count: 4 });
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
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 27, data_bits: 32, component_count: 4 });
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
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 56, data_bits: 32, component_count: 4 });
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
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 48, data_bits: 32, component_count: 4 });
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
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 34, data_bits: 32, component_count: 4 });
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

/// shc-float-formats: 16-bit and packed float buffer formats (13 k16Float, 29 k16_16Float,
/// 36 k11_11_10Float, 43 k10_11_11Float, 71 k16_16_16_16Float) must encode through the
/// reference's f16/mini-float chains on stores and decode them on loads
/// (NormalizeFormatComponent spirvEmitterMemoryHelpers.cpp:644-652, EmitUFloatToF32Bits
/// :569-596; EncodeFormattedStoreComponent :675-684, :731-737).
#[test]
fn float_formats_store_and_load() {
    use psvi_shc_ir::{AccessFlags, BlockId, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let f32v = |ir: &mut IrProgram, bb: BlockId, v: f32| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v.to_bits()));
    // -- stores: each CAS merge's "next" must carry the encoded component --
    // 13 = k16Float: one f16 per store, merged into the low half of its dword
    let mut ir = IrProgram::new(Stage::Compute, 0x60, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let v = f32v(&mut ir, bb, 1.5);
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vec![v], typed_format: 13, data_bits: 32, component_count: 1 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 1, "one f16 merge: {cas:?}");
    // the guest dword offset comes from the shader-data buffer offset (Eval's old_mem),
    // so keep it 4-aligned for a shift-0 merge
    let mut ev = Eval::new(&m.spirv, 0xdead_beec);
    // 1.5 -> f16 0x3e00, merged into bits [0,16)
    assert_eq!(ev.v(cas[0][6]), (0xdead_beec & !0xffff) | 0x3e00, "k16Float store");
    // 29 = k16_16Float: two halves at byte offsets 0 and 2 (bit shifts 0 and 16)
    let mut ir = IrProgram::new(Stage::Compute, 0x61, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals = vec![f32v(&mut ir, bb, 1.5), f32v(&mut ir, bb, -2.0)];
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 29, data_bits: 32, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 2);
    let old = 0x1234_5678u32;
    // 1.5 -> 0x3e00 at shift 0; -2.0 -> 0xc000 at shift 16
    for (k, want) in [0x3e00u32, 0xc000].iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, old);
        let next = ev.v(cas[k][6]);
        let mask = 0xffffu32 << (16 * k as u32);
        assert_eq!(next, (old & !mask) | (want << (16 * k as u32)), "k16_16Float comp {k}");
    }
    // 36 = k11_11_10Float (packed): positive values truncate f16->mini-float, negatives store 0
    let mut ir = IrProgram::new(Stage::Compute, 0x62, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals = vec![f32v(&mut ir, bb, 1.0), f32v(&mut ir, bb, 2.0), f32v(&mut ir, bb, -1.0)];
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 36, data_bits: 32, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let stores: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 62).map(|(_, a)| a).collect();
    assert_eq!(stores.len(), 1, "packed float stores one dword");
    let mut ev = Eval::new(&m.spirv, 0);
    // 1.0 -> f16 0x3c00 >> 4 = 0x3c0 (11b); 2.0 -> 0x4000 >> 4 = 0x400 (11b @11);
    // -1.0 -> f16 0xbc00 > 0x7c00 -> 0 (10b @22)
    let want = 0x3c0u32 | (0x400 << 11);
    assert_eq!(ev.v(stores[0][1]), want, "k11_11_10Float packed store");
    // 43 = k10_11_11Float (packed): 10/11/11-bit fields at offsets 0/10/21
    let mut ir = IrProgram::new(Stage::Compute, 0x63, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals = vec![f32v(&mut ir, bb, 1.0), f32v(&mut ir, bb, 2.0), f32v(&mut ir, bb, 4.0)];
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 43, data_bits: 32, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let stores: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 62).map(|(_, a)| a).collect();
    assert_eq!(stores.len(), 1);
    let mut ev = Eval::new(&m.spirv, 0);
    // 1.0 -> 0x3c00 >> 5 = 0x1e0 (10b); 2.0 -> 0x4000 >> 4 = 0x400 (11b @10);
    // 4.0 -> 0x4400 >> 4 = 0x440 (11b @21)
    let want = 0x1e0u32 | (0x400 << 10) | (0x440 << 21);
    assert_eq!(ev.v(stores[0][1]), want, "k10_11_11Float packed store");
    // 71 = k16_16_16_16Float: four halves over two dwords, four CAS merges
    let mut ir = IrProgram::new(Stage::Compute, 0x64, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::WRITE, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let vals = vec![
        f32v(&mut ir, bb, 0.5),
        f32v(&mut ir, bb, 1.5),
        f32v(&mut ir, bb, -2.0),
        f32v(&mut ir, bb, 4.0),
    ];
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vals, typed_format: 71, data_bits: 32, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 4, "one merge per half: {cas:?}");
    // f16 bits: 0.5->0x3800, 1.5->0x3e00, -2.0->0xc000, 4.0->0x4400; comps 2,3 live in dword 1
    for (k, want) in [0x3800u32, 0x3e00, 0xc000, 0x4400].iter().enumerate() {
        let old = if k < 2 { 0xaaaa_aaaa } else { 0xbbbb_bbbb };
        let mut ev = Eval::new(&m.spirv, old);
        let next = ev.v(cas[k][6]);
        let shift = 16 * (k % 2) as u32;
        let mask = 0xffffu32 << shift;
        assert_eq!(next, (old & !mask) | (want << shift), "k16_16_16_16Float comp {k}");
    }
    // -- loads: the in-bounds phi input is the decoded component --
    // 13 = k16Float: memory half 0x3e00 decodes to 1.5
    let mut ir = IrProgram::new(Stage::Compute, 0x65, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoadFormat { buffer: b0, byte_address: addr, components: 1, typed_format: 13, data_bits: 32, component_count: 1 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer access")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let phi = is.iter().find(|(op, _)| *op == 245).map(|(_, a)| a).expect("result phi");
    let mut ev = Eval::new(&m.spirv, 0x0000_3e00);
    assert_eq!(ev.v(phi[2]), 1.5f32.to_bits(), "k16Float load decodes f16 0x3e00");
    // 36 = k11_11_10Float: comp0 raw 0x3c0 (exp 15, mant 0) decodes to 1.0
    let mut ir = IrProgram::new(Stage::Compute, 0x66, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, true);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoadFormat { buffer: b0, byte_address: addr, components: 1, typed_format: 36, data_bits: 32, component_count: 1 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer access")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let phi = is.iter().find(|(op, _)| *op == 245).map(|(_, a)| a).expect("result phi");
    let mut ev = Eval::new(&m.spirv, 0x0000_03c0);
    assert_eq!(ev.v(phi[2]), 1.0f32.to_bits(), "k11_11_10Float load decodes mini-float 0x3c0");
}

/// Vulkan has no sampling of multisampled images, no depth comparison with a 3D image and no
/// 3D gather: the emitter refuses them like the reference (spirvEmitterImage.cpp:1166-1188)
/// instead of emitting invalid SPIR-V.
#[test]
fn refuses_msaa_3d_dref_and_3d_gather() {
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |dim: ImageDimension, depth: bool, gather: bool, with_dref: bool| {
        let mut ir = IrProgram::new(Stage::Compute, 0x53, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, dim, depth, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, depth);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        if gather {
            ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageGather4 { image: img, sampler: smp, coords: vec![c, c, c], component: 0, dref: None, offset: None, lod: None,
                horizontal: false,});
        } else {
            let dref = if with_dref { Some(c) } else { None };
            ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref, offset: None, grad: vec![],
                clamp: None,});
        }
        ir
    };
    // multisampled sampling is refused
    let r = emit_spirv(&prog(ImageDimension::Dim2DMsaa, false, false, false), &HostProfile::default());
    assert!(matches!(&r, Err(e) if format!("{e:?}").contains("multisampled")), "{r:?}");
    // depth comparison with a 3D image is refused
    let r = emit_spirv(&prog(ImageDimension::Dim3D, true, false, true), &HostProfile::default());
    assert!(matches!(&r, Err(e) if format!("{e:?}").contains("3D image")), "{r:?}");
    // a gather from a 3D image is refused
    let r = emit_spirv(&prog(ImageDimension::Dim3D, false, true, false), &HostProfile::default());
    assert!(matches!(&r, Err(e) if format!("{e:?}").contains("gathers")), "{r:?}");
    // ordinary cases still compile: 2D sample, 2D depth compare, 3D plain sample, 2D gather
    for (dim, depth, gather, dref) in [
        (ImageDimension::Dim2D, false, false, false),
        (ImageDimension::Dim2D, true, false, true),
        (ImageDimension::Dim3D, false, false, false),
        (ImageDimension::Dim2D, false, true, false),
    ] {
        let m = emit_spirv(&prog(dim, depth, gather, dref), &HostProfile::default());
        assert!(m.is_ok(), "{dim:?} depth={depth} gather={gather}: {m:?}");
        verify_spirv_structure(&m.unwrap().spirv).unwrap();
    }
}

/// A uscaled conversion format backed by a unorm view scales the filtered components to
/// integer-valued floats and applies the shader swizzle (UnpackImageTexel,
/// spirvEmitterImage.cpp:444-506); packed conversions stay a gap.
#[test]
fn image_uscaled_conversion_scales_and_swizzles() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |conversion: u32, swizzle: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x54, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
        ir.specialization = Some(Specialization {
            images: vec![ImageSpec { numeric_class: 1, dimension: 3, conversion_format: conversion, shader_swizzle: swizzle, ..ImageSpec::default() }],
            ..Specialization::default()
        });
        ir
    };
    // format 58 = k8_8_8_8Uscaled (non-packed, 4 x 8 bits): scale by 255 = 0x437f0000, no gap
    let m = emit_spirv(&prog(58, 0xfac), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(m.spirv.contains(&0x437f0000), "missing the 255.0 scale constant");
    assert!(!m.gaps.iter().any(|g| g.contains("conversion")), "uscaled conversion gapped: {:?}", m.gaps);
    // a swizzle constant ONE (selector 1 in the alpha slot) injects 1.0 = 0x3f800000
    let m = emit_spirv(&prog(58, 4 | (5 << 3) | (6 << 6) | (1 << 9)), &HostProfile::default()).unwrap();
    assert!(m.spirv.contains(&0x3f800000), "missing the swizzle one constant");
    // format 32 = packed 11_11_10 uscaled: still a gap, no conversion scaling
    let m = emit_spirv(&prog(32, 0xfac), &HostProfile::default()).unwrap();
    assert!(m.gaps.iter().any(|g| g.contains("conversion")), "packed conversion not gapped: {:?}", m.gaps);
}

/// shc-float-image-atomic: IMAGE_ATOMIC_FMIN/FMAX order f32 bit patterns like the reference's
/// EmitFloatAtomicReplacement (spirvEmitterMemoryHelpers.cpp:866-887): a sign-magnitude key,
/// NaN never replaces, and +0/-0 are unordered. Evaluated on the value each
/// OpAtomicCompareExchange would store, with the texel's old bits as memory.
#[test]
fn float_image_atomic_orders_floats() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    use psvi_shc_spirv::images::{dim, numeric};
    // one program: an FMin then an FMax image atomic on the same atomic image
    let module = |src_bits: u32| -> Vec<u32> {
        let mut ir = IrProgram::new(Stage::Compute, 0x67, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        // atomic images bind the raw R32 UInt view whatever the numeric class
        // (ResourceMaterialization.cpp: "Atomics bind a raw R32/R64 UInt view")
        let img = ir.resources.get_or_insert_image(
            ResourceSource::UserData { start_sgpr: 0, dwords: 8 },
            AccessFlags::ATOMIC,
            psvi_shc_ir::ImageDimension::Dim2D,
            false,
            false,
            false,
            false,
        );
        let mut spec = Specialization::default();
        spec.images.push(ImageSpec { numeric_class: numeric::UINT, dimension: dim::D2, mip_count: 1, ..ImageSpec::default() });
        ir.specialization = Some(spec);
        let c = |v: u32, ir: &mut IrProgram| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v));
        let coords = vec![c(0, &mut ir), c(0, &mut ir), c(0, &mut ir), c(0, &mut ir)];
        let src = c(src_bits, &mut ir);
        for op in [AtomicOp::FMin, AtomicOp::FMax] {
            ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ImageAtomic { image: img, coords: coords.clone(), op, value: src, compare: None });
        }
        let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        assert!(!m.gaps.iter().any(|g| g.contains("float image atomic")), "{:?}", m.gaps);
        m.spirv
    };
    let cas_next = |spirv: &[u32], old: u32, which: usize| -> u32 {
        let is = insts(spirv);
        let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
        assert_eq!(cas.len(), 2, "one CAS loop per float atomic");
        let mut ev = Eval::new(spirv, old);
        ev.v(cas[which][6]) // OpAtomicCompareExchange desired value
    };
    let f = |x: f32| x.to_bits();
    let nan = f32::NAN.to_bits();
    let inf = f32::INFINITY.to_bits();
    // (old, src, want_fmin, want_fmax): unordered pairs keep the old texel
    let cases: &[(u32, u32, u32, u32)] = &[
        (f(1.0), f(2.0), f(1.0), f(2.0)),
        (f(2.0), f(1.0), f(1.0), f(2.0)),
        (f(-1.0), f(1.0), f(-1.0), f(1.0)),
        (f(1.0), f(-1.0), f(-1.0), f(1.0)),
        (f(1.0), nan, f(1.0), f(1.0)),  // NaN source: unordered, keep old
        (nan, f(1.0), nan, nan),        // NaN old: unordered, keep old
        (f(-0.0), f(0.0), f(-0.0), f(-0.0)), // zeros: unordered, keep old
        (f(0.0), f(-0.0), f(0.0), f(0.0)),
        (f(1.0), 0x0000_0001, 0x0000_0001, f(1.0)), // min denormal below 1.0
        (0x8000_0001, 0x0000_0001, 0x8000_0001, 0x0000_0001), // -denormal < +denormal
        (inf, f(1.0), f(1.0), inf),
        (f32::NEG_INFINITY.to_bits(), f(-1.0), f32::NEG_INFINITY.to_bits(), f(-1.0)),
    ];
    for &(old, src, want_min, want_max) in cases {
        let spirv = module(src);
        assert_eq!(cas_next(&spirv, old, 0), want_min, "FMin old={old:#x} src={src:#x}");
        assert_eq!(cas_next(&spirv, old, 1), want_max, "FMax old={old:#x} src={src:#x}");
    }
}

/// SHCBIND: a packed-UNorm render target encodes the export's rgb into the k11_11_10UNorm
/// bitfield (spirvEmitterFlow.cpp:617-646); refused exports error like the reference's EXIT.
#[test]
fn packed_unorm_render_target_export() {
    use psvi_shc_ir::pixel::PixelInputInfo;
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};

    let pixel_info = |mode: u8, compr_gate: bool| {
        let mut b = vec![0u8; 232];
        b[160] = mode; // target_output_mode[0]
        b[168..172].copy_from_slice(&0xfu32.to_le_bytes()); // target_shader_mask: target 0
        b[172] = 0xe4; // target_export_mapping[0]: identity
        b[180] = 1; // target_packed_unorm_mask: render target 0
        b[183] = 0; // target_round_mode: HalfUp
        let _ = compr_gate;
        PixelInputInfo::parse(&b).unwrap()
    };
    let prog = |mode: u8, en: u32, compr: bool| {
        let mut ir = IrProgram::new(Stage::Pixel, 0x77, 64);
        ir.pixel = Some(pixel_info(mode, compr));
        let bb = ir.add_block();
        let vals: Vec<_> = [0.25f32, 0.5, 1.0, 0.0]
            .iter()
            .map(|&v| ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(v.to_bits())))
            .collect();
        ir.emit(
            bb,
            IrType::Void,
            Uniformity::Varying,
            IrOp::ExportColor { target: 0, values: [vals[0], vals[1], vals[2], vals[3]], en, compr },
        );
        ir
    };

    // mode 9 + full rgb enable: lowered, valid SPIR-V, no gap
    let m = emit_spirv(&prog(9, 0xf, false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("packed UNorm")), "{:?}", m.gaps);

    // the reference refuses: compressed export, wrong output mode, partial enable mask
    for (mode, en, compr) in [(9, 0xf, true), (0, 0xf, false), (9, 0x3, false)] {
        let r = emit_spirv(&prog(mode, en, compr), &HostProfile::default());
        assert!(matches!(&r, Err(e) if format!("{e:?}").contains("packed UNorm")), "mode={mode} en={en:#x} compr={compr}: {r:?}");
    }
    // en == 0 stores nothing and is not an error
    let m = emit_spirv(&prog(9, 0, false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
}

/// 8 and 8_8 sRGB decode where the device has no sRGB view (DecodeSrgb,
/// spirvEmitterImage.cpp:401-432): the pow curve constants appear only when the host lacks the
/// view; the module no longer carries the conversion gap for sRGB.
#[test]
fn image_srgb_decode_pow_curve() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |srgb: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x56, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
        ir.specialization = Some(Specialization {
            images: vec![ImageSpec { numeric_class: 1, dimension: 3, srgb_decode: srgb, ..ImageSpec::default() }],
            ..Specialization::default()
        });
        ir
    };
    // no native view (default profile): the decode curve constants are emitted, no gap
    let m = emit_spirv(&prog(128), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(m.spirv.contains(&2.4f32.to_bits()), "missing the pow exponent");
    assert!(m.spirv.contains(&0.04045f32.to_bits()), "missing the segment threshold");
    assert!(!m.gaps.iter().any(|g| g.contains("conversion") || g.contains("sRGB")), "srgb gapped: {:?}", m.gaps);
    // a host with r8 sRGB views decodes in the view: no curve math
    let p = HostProfile { r8_srgb_views: true, ..HostProfile::default() };
    let m = emit_spirv(&prog(128), &p).unwrap();
    assert!(!m.spirv.contains(&2.4f32.to_bits()), "curve emitted despite native views");
    // 8_8 sRGB follows the r8g8 view bit
    let m = emit_spirv(&prog(129), &HostProfile { r8_srgb_views: true, ..HostProfile::default() }).unwrap();
    assert!(m.spirv.contains(&2.4f32.to_bits()), "8_8 decode missing without r8g8 views");
}

/// Fetched texels of packed conversion formats extract and normalize the components from the
/// packed dword (UnpackImageTexel bitfield path, spirvEmitterImage.cpp:444-506).
#[test]
fn image_packed_conversion_fetch_extracts_components() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |conversion: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x55, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        // a uint-class image: the conversion backing view is raw integer storage
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageLoad { image: img, coords: vec![c, c], lod: None });
        ir.specialization = Some(Specialization {
            images: vec![ImageSpec { numeric_class: 2, dimension: 3, conversion_format: conversion, shader_swizzle: 0xfac, ..ImageSpec::default() }],
            ..Specialization::default()
        });
        ir
    };
    // format 34 = k11_11_10UInt: extracts at offsets 0/11/22 with widths 11/11/10
    let m = emit_spirv(&prog(34), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let xs: Vec<_> = insts(&m.spirv).into_iter().filter(|(opc, _)| *opc == 203).collect();
    assert!(xs.len() >= 3, "expected bitfield extracts, got {xs:?}");
    // operands: [ty, id, packed, offset_id, width_id]; the offsets/widths are constants - just count
    // format 30 = k11_11_10UNorm: normalization divides by the format maximum (2047.0 for 11 bits)
    let m = emit_spirv(&prog(30), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(m.spirv.contains(&2047.0f32.to_bits()), "missing the 2047.0 unorm divisor");
}

/// A direct 2D sample_lz of a k11_11_10UNorm conversion image is bilinear-filtered by hand:
/// one gather, fractional weights from the image size, dot products per component
/// (SamplePackedUnormLz, spirvEmitterImage.cpp:538-607).
#[test]
fn image_packed_unorm_sample_filters_by_hand() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |conversion: u32, pixel: bool| {
        let mut ir = IrProgram::new(if pixel { Stage::Pixel } else { Stage::Compute }, 0x57, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
        ir.specialization = Some(Specialization {
            images: vec![ImageSpec { numeric_class: 1, dimension: 3, conversion_format: conversion, shader_swizzle: 0xfac, ..ImageSpec::default() }],
            ..Specialization::default()
        });
        ir
    };
    // format 30 = k11_11_10UNorm with a zero LOD: gather + size query + dot product filtering
    let m = emit_spirv(&prog(30, false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let ops: Vec<u32> = insts(&m.spirv).iter().map(|(opc, _)| *opc).collect();
    assert!(ops.contains(&96), "missing OpImageGather: {ops:?}");
    assert!(ops.contains(&103), "missing OpImageQuerySizeLod");
    assert!(ops.contains(&148), "missing OpDot");
    // scale by 1/2047 for the 11-bit components
    assert!(m.spirv.contains(&(1.0f32 / 2047.0).to_bits()), "missing the inverse maximum");
    // no conversion format: no manual filtering
    let m = emit_spirv(&prog(0, false), &HostProfile::default()).unwrap();
    let ops: Vec<u32> = insts(&m.spirv).iter().map(|(opc, _)| *opc).collect();
    assert!(!ops.contains(&148), "dot product without a conversion format");
}

/// A storage image that is also sampled registers two resources, as the reference keys the
/// resource class on the access (AddImage, ResourceTracking.cpp:5638-5676; stores and atomics
/// are storage images, loads/samples/gathers sampled ones, ValueOpcodes.cpp:231-262): the
/// store binds the storage array element, the sample a real sampled read of the sampled array
/// element, and both survive resource merging. Regression for the stale README gap line
/// "a storage image that is also sampled returns zero".
#[test]
fn storage_image_also_sampled_binds_two_resources() {
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x99, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let src = ResourceSource::UserData { start_sgpr: 0, dwords: 8 };
    let img_w = ir.resources.get_or_insert_image(src.clone(), AccessFlags::WRITE, ImageDimension::Dim2D, false, false, false, false);
    let img_r = ir.resources.get_or_insert_image(src, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
    assert_ne!(img_w, img_r, "one resource for both classes");
    assert_eq!(ir.resources.images.len(), 2);
    let (w, r) = (&ir.resources.images[img_w.0 as usize], &ir.resources.images[img_r.0 as usize]);
    assert!(w.storage && !r.storage, "classes follow the access");
    // 2D float: storage binding kind 29 + 2, sampled 1 + 2 (images.rs:6)
    assert_eq!((w.binding_kind, r.binding_kind), (31, 3));
    let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
    let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(0x3f80_0000));
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::ImageStore { image: img_w, coords: vec![c, c], lod: None, values: vec![one, one, one, one] });
    let rd = ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img_r, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
                clamp: None,});
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::ImageStore { image: img_w, coords: vec![c, c], lod: None, values: vec![rd] });
    psvi_shc_ir::merge_equivalent_resources(&mut ir);
    psvi_shc_ir::compact_resources(&mut ir);
    assert_eq!(ir.resources.images.len(), 2, "merge collapses the classes");
    let m = emit_spirv(&ir, &HostProfile::default()).expect("emit");
    verify_spirv_structure(&m.spirv).unwrap();
    let count = |opc: u32| {
        let (mut n, mut i) = (0, 5);
        while i < m.spirv.len() {
            let wc = (m.spirv[i] >> 16) as usize;
            if wc == 0 { break; }
            n += usize::from(m.spirv[i] & 0xffff == opc);
            i += wc;
        }
        n
    };
    assert_eq!(count(88), 1, "the sample is a real OpImageSampleExplicitLod, not a zero");
    assert_eq!(count(99), 2, "both stores emit OpImageWrite");
}

/// shc-d16-formatted: D16 formatted buffer stores split packed VGPR dwords into 16-bit
/// components (widening f16 lanes to f32 for non-integer kinds) and D16 loads decode each
/// 16-bit component and repack pairs into output dwords — integer kinds mask/or, float kinds
/// PackHalf2x16 (LoadFormattedPrepared/StoreFormattedPrepared, spirvEmitterMemory.cpp:978-1117;
/// EncodeFormattedStoreComponent's data_bits=16 prelude, spirvEmitterMemoryHelpers.cpp:606-668).
#[test]
fn d16_formatted_store_and_load() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let cu32 = |ir: &mut IrProgram, bb: psvi_shc_ir::BlockId, v: u32| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v));
    // -- store, float: 71 = k16_16_16_16Float, two packed input dwords, four f16 lanes --
    // lanes: 0x3e00 = 1.5, 0xc000 = -2.0, 0x3800 = 0.5, 0x4400 = 4.0; the f16->f32->f16
    // roundtrip is lossless, so each merge writes the lane pattern back into its half
    let mut ir = IrProgram::new(Stage::Compute, 0x70, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::WRITE, false, true);
    let addr = cu32(&mut ir, bb, 0);
    let w0 = cu32(&mut ir, bb, 0xc000_3e00); // comp0 = 1.5, comp1 = -2.0
    let w1 = cu32(&mut ir, bb, 0x4400_3800); // comp2 = 0.5, comp3 = 4.0
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vec![w0, w1], typed_format: 71, data_bits: 16, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer store")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 4, "one merge per 16-bit component: {cas:?}");
    for (k, want) in [0x3e00u32, 0xc000, 0x3800, 0x4400].iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, 0xdead_beef);
        let next = ev.v(cas[k][6]);
        let shift = 16 * (k % 2) as u32;
        let mask = 0xffffu32 << shift;
        assert_eq!(next, (0xdead_beef & !mask) | (want << shift), "k16_16_16_16Float D16 comp {k}");
    }
    // -- store, integer: 27 = k16_16UInt — no f16 decode, the lanes pass through raw --
    let mut ir = IrProgram::new(Stage::Compute, 0x71, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = cu32(&mut ir, bb, 0);
    let w0 = cu32(&mut ir, bb, 0xabcd_1234);
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vec![w0], typed_format: 27, data_bits: 16, component_count: 2 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 2);
    for (k, want) in [0x1234u32, 0xabcd].iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, 0x5555_5555);
        let next = ev.v(cas[k][6]);
        let mask = 0xffffu32 << (16 * k as u32);
        assert_eq!(next, (0x5555_5555 & !mask) | (want << (16 * k as u32)), "k16_16UInt D16 comp {k}");
    }
    // -- store, signed integer: 28 = k16_16Sint — lanes sign-extend before clamping, so
    // negative int16 values survive the encode instead of clamping to +32767 --
    let mut ir = IrProgram::new(Stage::Compute, 0x75, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, true);
    let addr = cu32(&mut ir, bb, 0);
    let w0 = cu32(&mut ir, bb, 0x8000_ffff); // comp0 = -1, comp1 = -32768 as int16
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreFormat { buffer: b0, byte_address: addr, values: vec![w0], typed_format: 28, data_bits: 16, component_count: 2 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let cas: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 230).map(|(_, a)| a).collect();
    assert_eq!(cas.len(), 2);
    for (k, want) in [0xffffu32, 0x8000].iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, 0x5555_5555);
        let next = ev.v(cas[k][6]);
        let mask = 0xffffu32 << (16 * k as u32);
        assert_eq!(next, (0x5555_5555 & !mask) | (want << (16 * k as u32)), "k16_16Sint D16 comp {k}");
    }
    // -- load, float: 71 = k16_16_16_16Float, four components repacked into two dwords --
    // Eval models phis as the memory dword (a CAS-loop shortcut), so the decode is checked
    // through each phi's in-bounds input and the repack through its operand wiring
    let mut ir = IrProgram::new(Stage::Compute, 0x72, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, false, true);
    let addr = cu32(&mut ir, bb, 0);
    ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::BufferLoadFormat { buffer: b0, byte_address: addr, components: 2, typed_format: 71, data_bits: 16, component_count: 4 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("formatted buffer access")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let ops: std::collections::HashMap<u32, (u32, &Vec<u32>)> = is.iter().filter(|(_, a)| a.len() >= 2).map(|(op, a)| (a[1], (*op, a))).collect();
    let phis: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 245).map(|(_, a)| a).collect();
    assert_eq!(phis.len(), 4, "one phi per 16-bit component: {phis:?}");
    // memory 0x3e00_3800: comp0/comp2 decode the low half 0x3800 -> 0.5, comp1/comp3 the high
    // half 0x3e00 -> 1.5
    let want = [0.5f32, 1.5, 0.5, 1.5];
    for (k, w) in want.iter().enumerate() {
        let mut ev = Eval::new(&m.spirv, 0x3e00_3800);
        assert_eq!(ev.v(phis[k][2]), w.to_bits(), "k16_16_16_16Float D16 decode comp {k}");
    }
    // the repack pairs the components in order: each pack's v2f32 lanes are bitcasts of the
    // component phis, word w taking comps 2w and 2w+1
    let packs: Vec<&Vec<u32>> = is.iter().filter(|(op, a)| *op == 12 && a[3] == 58).map(|(_, a)| a).collect();
    assert_eq!(packs.len(), 2, "two repacked dwords: {packs:?}");
    for (w, pack) in packs.iter().enumerate() {
        let (pair_op, pair) = ops[&pack[4]];
        assert_eq!(pair_op, 80, "pack operand is a composite");
        for (lane, c) in [(2, 2 * w), (3, 2 * w + 1)] {
            let (bc_op, bc) = ops[&pair[lane]];
            assert_eq!(bc_op, 124, "lane is a bitcast");
            assert_eq!(bc[2], phis[c][1], "word {w} lane {lane} must come from comp {c}");
        }
    }
    // -- load, odd component count: the missing fourth packs as +0.0 in word1's high half --
    let mut ir = IrProgram::new(Stage::Compute, 0x73, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, false, true);
    let addr = cu32(&mut ir, bb, 0);
    ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::BufferLoadFormat { buffer: b0, byte_address: addr, components: 2, typed_format: 71, data_bits: 16, component_count: 3 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let ops: std::collections::HashMap<u32, (u32, &Vec<u32>)> = is.iter().filter(|(_, a)| a.len() >= 2).map(|(op, a)| (a[1], (*op, a))).collect();
    let phis: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 245).map(|(_, a)| a).collect();
    assert_eq!(phis.len(), 3, "three components only");
    let packs: Vec<&Vec<u32>> = is.iter().filter(|(op, a)| *op == 12 && a[3] == 58).map(|(_, a)| a).collect();
    assert_eq!(packs.len(), 2);
    let (pair_op, pair) = ops[&packs[1][4]];
    assert_eq!(pair_op, 80);
    let (lo_op, lo) = ops[&pair[2]];
    assert_eq!(lo_op, 124);
    assert_eq!(lo[2], phis[2][1], "word1 low lane is comp2");
    // the high lane is the f32 zero bitcast, not a component phi
    let (hi_op, _) = ops[&pair[3]];
    assert_eq!(hi_op, 124);
    let mut ev = Eval::new(&m.spirv, 0);
    assert_eq!(ev.v(pair[3]), 0.0f32.to_bits(), "missing comp packs +0.0");
    // -- load, integer: 27 = k16_16UInt — mask/or repack, raw component decode --
    let mut ir = IrProgram::new(Stage::Compute, 0x74, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, true);
    let addr = cu32(&mut ir, bb, 0);
    ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::BufferLoadFormat { buffer: b0, byte_address: addr, components: 2, typed_format: 27, data_bits: 16, component_count: 2 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert!(!is.iter().any(|(op, a)| *op == 12 && a[3] == 58), "integer repack must not pack halves");
    assert!(is.iter().any(|(op, _)| *op == 197), "integer repack ors the masked lanes");
    let phis: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 245).map(|(_, a)| a).collect();
    assert_eq!(phis.len(), 2);
    let mut ev = Eval::new(&m.spirv, 0xabcd_1234);
    assert_eq!(ev.v(phis[0][2]), 0x1234, "uint comp0 raw decode");
    let mut ev = Eval::new(&m.spirv, 0xabcd_1234);
    assert_eq!(ev.v(phis[1][2]), 0xabcd, "uint comp1 raw decode");
}

#[test]
fn dual_source_blending_exports() {
    use psvi_shc_ir::pixel::PixelInputInfo;
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};

    let pixel_info = |alpha: u8, dual: bool| {
        let mut b = vec![0u8; 232];
        b[168..172].copy_from_slice(&0xffu32.to_le_bytes()); // target_shader_mask: targets 0 and 1
        b[172] = 0xe4; // target_export_mapping[0]: identity
        b[173] = 0xe4;
        if dual {
            b[205] = 1;
        }
        b[207] = alpha;
        PixelInputInfo::parse(&b).unwrap()
    };
    let prog = |alpha: u8, dual: bool, targets: &[u32]| {
        let mut ir = IrProgram::new(Stage::Pixel, 0x78, 64);
        ir.pixel = Some(pixel_info(alpha, dual));
        let bb = ir.add_block();
        let vals: Vec<_> = [0.25f32, 0.5, 1.0, 0.0]
            .iter()
            .map(|&v| ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(v.to_bits())))
            .collect();
        for &t in targets {
            ir.emit(
                bb,
                IrType::Void,
                Uniformity::Varying,
                IrOp::ExportColor { target: t, values: [vals[0], vals[1], vals[2], vals[3]], en: 0xf, compr: false },
            );
        }
        ir
    };
    // count instructions by opcode in the module words
    let count_op = |spirv: &[u32], opcode: u16| -> usize {
        let mut n = 0;
        let mut i = 5;
        while i < spirv.len() {
            let word = spirv[i];
            let wc = (word >> 16) as usize;
            if wc == 0 {
                break;
            }
            if word as u16 == opcode {
                n += 1;
            }
            i += wc;
        }
        n
    };
    const OP_STORE: u16 = 62;
    const OP_COMPOSITE_INSERT: u16 = 82;

    // SourceAlphaOne (2): the index-1 export is dormant, the alpha broadcast writes the blend
    // output once; index-0 stores its primary -> exactly 2 stores, one CompositeInsert
    let m = emit_spirv(&prog(2, true, &[0, 1]), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("dual-source")), "{:?}", m.gaps);
    assert_eq!(count_op(&m.spirv, OP_STORE), 2, "primary store + alpha broadcast only");
    assert_eq!(count_op(&m.spirv, OP_COMPOSITE_INSERT), 1, "alpha factor insert");

    // alpha source None: both exports store normally, no broadcast
    let m = emit_spirv(&prog(0, true, &[0, 1]), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert_eq!(count_op(&m.spirv, OP_STORE), 2);
    assert_eq!(count_op(&m.spirv, OP_COMPOSITE_INSERT), 0);

    // dual-source outputs beyond index 1 are refused (spirvEmitterModule.cpp:796-799)
    let r = emit_spirv(&prog(0, true, &[2]), &HostProfile::default());
    assert!(matches!(&r, Err(e) if format!("{e:?}").contains("dual-source")), "{r:?}");
}

/// SHCBIND: per-vertex pixel inputs (mixed flat/smooth at one mapped location) are vec4[3]
/// input arrays decorated PerVertexKHR under the barycentric extension; smooth reads
/// interpolate manually from BaryCoordKHR weights, flat reads load the provoking vertex
/// (spirvEmitterModule.cpp:628-657, EmitPixelAttribute spirvEmitterFlow.cpp:204-256).
#[test]
fn per_vertex_pixel_inputs_interpolate_from_barycoords() {
    use psvi_shc_ir::pixel::PixelInputInfo;
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};

    // input 0 smooth at location 5, input 1 flat at location 5: both per-vertex
    let pixel_info = |no_perspective: bool| {
        let mut b = vec![0u8; 232];
        b[0..4].copy_from_slice(&5u32.to_le_bytes()); // interpolator_settings[0]: loc 5
        b[4..8].copy_from_slice(&(5u32 | 0x400).to_le_bytes()); // [1]: loc 5, flat
        b[128..132].copy_from_slice(&2u32.to_le_bytes()); // input_num
        b[168..172].copy_from_slice(&0xfu32.to_le_bytes());
        b[172] = 0xe4;
        b[199] = no_perspective as u8;
        PixelInputInfo::parse(&b).unwrap()
    };
    let prog = |no_perspective: bool| {
        let mut ir = IrProgram::new(Stage::Pixel, 0x88, 64);
        ir.pixel = Some(pixel_info(no_perspective));
        let bb = ir.add_block();
        ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::LoadInputAttr { location: 0, component: 1 });
        ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::LoadInputAttr { location: 1, component: 2 });
        ir
    };

    let m = emit_spirv(&prog(false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("pixel input")), "gapped: {:?}", m.gaps);
    let list = insts(&m.spirv);
    // capability FragmentBarycentricKHR (5284) and the extension string
    assert!(list.iter().any(|(o, a)| *o == 17 && a.first() == Some(&5284)), "missing barycentric capability");
    let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(bytes.windows(35).any(|w| w == b"SPV_KHR_fragment_shader_barycentric"), "missing extension string");
    // the input variable carries PerVertexKHR (5285)
    assert!(list.iter().any(|(o, a)| *o == 71 && a.get(1) == Some(&5285)), "missing PerVertexKHR decoration");
    // smooth read: BaryCoordKHR (5286) builtin input, three weighted vertex loads
    assert!(list.iter().any(|(o, a)| *o == 71 && a.get(1) == Some(&11) && a.get(2) == Some(&5286)), "missing BaryCoordKHR builtin");
    let fmuls = list.iter().filter(|(o, _)| *o == 133).count();
    assert!(fmuls >= 3, "expected the 3-way weighted interpolation, got {fmuls} fmuls");
    let chains = list.iter().filter(|(o, _)| *o == 65).count();
    assert!(chains >= 4, "expected access chains into the per-vertex array, got {chains}");

    // no-perspective input info uses BaryCoordNoPerspKHR (5287) instead
    let m = emit_spirv(&prog(true), &HostProfile::default()).unwrap();
    let list = insts(&m.spirv);
    assert!(list.iter().any(|(o, a)| *o == 71 && a.get(1) == Some(&11) && a.get(2) == Some(&5287)), "missing BaryCoordNoPerspKHR builtin");

    // control: uniform interpolation modes are ordinary inputs, no barycentric anything
    let mut ir = IrProgram::new(Stage::Pixel, 0x89, 64);
    let mut b = vec![0u8; 232];
    b[0..4].copy_from_slice(&5u32.to_le_bytes());
    b[128..132].copy_from_slice(&1u32.to_le_bytes());
    b[168..172].copy_from_slice(&0xfu32.to_le_bytes());
    b[172] = 0xe4;
    ir.pixel = Some(PixelInputInfo::parse(&b).unwrap());
    let bb = ir.add_block();
    ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::LoadInputAttr { location: 0, component: 0 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    let list = insts(&m.spirv);
    assert!(!list.iter().any(|(o, a)| *o == 17 && a.first() == Some(&5284)), "barycentric capability without per-vertex inputs");
    assert!(!list.iter().any(|(o, a)| *o == 71 && a.get(1) == Some(&5285)), "PerVertexKHR without per-vertex inputs");
}
#[test]
fn export_mapping_and_compression() {
    use psvi_shc_ir::pixel::PixelInputInfo;
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};

    let pixel_info = |mapping: u8, uint_mask: u8, output_mode: u8| {
        let mut b = vec![0u8; 232];
        b[160] = output_mode;
        b[168..172].copy_from_slice(&0xfu32.to_le_bytes()); // target_shader_mask: target 0
        b[172] = mapping;
        b[181] = uint_mask;
        PixelInputInfo::parse(&b).unwrap()
    };
    let prog = |info: PixelInputInfo, en: u32, compr: bool| {
        let mut ir = IrProgram::new(Stage::Pixel, 0x79, 64);
        ir.pixel = Some(info);
        let bb = ir.add_block();
        let vals: Vec<_> = [0.25f32, 0.5, 1.0, 0.0]
            .iter()
            .map(|&v| ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::ConstF32(v.to_bits())))
            .collect();
        ir.emit(
            bb,
            IrType::Void,
            Uniformity::Varying,
            IrOp::ExportColor { target: 0, values: [vals[0], vals[1], vals[2], vals[3]], en, compr },
        );
        ir
    };
    let count_op = |spirv: &[u32], opcode: u16| -> usize {
        let mut n = 0;
        let mut i = 5;
        while i < spirv.len() {
            let word = spirv[i];
            let wc = (word >> 16) as usize;
            if wc == 0 {
                break;
            }
            if word as u16 == opcode {
                n += 1;
            }
            i += wc;
        }
        n
    };
    let has_ext_inst = |spirv: &[u32], inst: u32| {
        insts(spirv).iter().any(|(op, a)| *op == 12 && a.get(3) == Some(&inst))
    };
    const OP_STORE: u16 = 62;
    const OP_VECTOR_SHUFFLE: u16 = 79;
    const OP_EXT_INST: u16 = 12;
    const OP_BITFIELD_S_EXTRACT: u16 = 202;
    const OP_BITFIELD_U_EXTRACT: u16 = 203;
    const GLSL_UNPACK_SNORM_2X16: u32 = 60;
    const GLSL_UNPACK_UNORM_2X16: u32 = 61;
    const GLSL_UNPACK_HALF_2X16: u32 = 62;

    // non-identity mapping: exactly one swizzle with the mapping's component order, no gap
    let m = emit_spirv(&prog(pixel_info(0xc6, 0, 0), 0xf, false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert_eq!(count_op(&m.spirv, OP_VECTOR_SHUFFLE), 1);
    let shuffles: Vec<_> = insts(&m.spirv).into_iter().filter(|(op, _)| *op == 79).collect();
    assert!(
        shuffles.iter().any(|(_, a)| a.len() >= 8 && a[4] == 2 && a[5] == 1 && a[6] == 0 && a[7] == 3),
        "missing mapped component order: {shuffles:?}"
    );
    assert!(!m.gaps.iter().any(|g| g.contains("mapping") || g.contains("compression")), "{:?}", m.gaps);

    // identity mapping: no swizzle
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 0), 0xf, false), &HostProfile::default()).unwrap();
    assert_eq!(count_op(&m.spirv, OP_VECTOR_SHUFFLE), 0);

    // compressed float export: half unpack by default, unorm/snorm for modes 5/6
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 0), 0xf, true), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(count_op(&m.spirv, OP_EXT_INST) >= 2, "two unpack pairs expected");
    assert!(has_ext_inst(&m.spirv, GLSL_UNPACK_HALF_2X16), "no half unpack");
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 5), 0xf, true), &HostProfile::default()).unwrap();
    assert!(has_ext_inst(&m.spirv, GLSL_UNPACK_UNORM_2X16), "no unorm unpack");
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 6), 0xf, true), &HostProfile::default()).unwrap();
    assert!(has_ext_inst(&m.spirv, GLSL_UNPACK_SNORM_2X16), "no snorm unpack");

    // compressed integer export: unsigned bitfield extracts, no signed extract or unpack
    let m = emit_spirv(&prog(pixel_info(0xe4, 1, 0), 0xf, true), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(count_op(&m.spirv, OP_BITFIELD_U_EXTRACT) > 0, "uint output uses unsigned extract");
    assert_eq!(count_op(&m.spirv, OP_BITFIELD_S_EXTRACT), 0, "uint output must not use signed extract");

    // en == 0: nothing stored
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 0), 0, false), &HostProfile::default()).unwrap();
    assert_eq!(count_op(&m.spirv, OP_STORE), 0);

    // partial mask is lowered, no gap
    let m = emit_spirv(&prog(pixel_info(0xe4, 0, 0), 0x5, false), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("compression") || g.contains("partial")), "{:?}", m.gaps);
}

/// SHCWAVE end-to-end: a wave64 compute program on a 32-lane host with a partial last wave
/// carries no gap — the translator clamps the initial EXEC to the thread count
/// (frontend Translate.cpp:1146-1157) and the halves lower the comparison per half.
#[test]
fn partial_wave_halves_emit_without_gap() {
    use psvi_shc_ir::ComputeInputs;
    let vadd = (0x25u32 << 25) | (1 << 17) | 4;
    let decoded = decode_program(&[vadd, S_ENDPGM]).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig {
            stage: Stage::Compute,
            shader_hash: 0x9a,
            wave_size: 64,
            compute: psvi_shc_ir::ComputeMeta {
                workgroup_size: [48, 1, 1],
                inputs: Some(ComputeInputs {
                    host_subgroup_size: 32,
                    wave_size: 64,
                    thread_ids_num: 3,
                    group_id: [false; 3],
                    workgroup_register: 2,
                    tg_size_en: false,
                    dispatch_thread_dimensions: false,
                }),
                ..psvi_shc_ir::ComputeMeta::default()
            },
            ..TranslateConfig::default()
        },
    )
    .unwrap();
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("partial wave")), "gapped: {:?}", m.gaps);
}
#[test]
fn flattened_srt_read_binds_and_loads() {
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};
    // a flattened-SRT slot read without any image heap still binds the table and loads
    let mut ir = IrProgram::new(Stage::Compute, 0x7a, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::SrtRead { slot: 2 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("SRT") || g.contains("srt")), "gaps: {:?}", m.gaps);
    // binding 55 (flattened SRT) present among the decorations
    let mut found = false;
    let mut i = 5;
    while i < m.spirv.len() {
        let word = m.spirv[i];
        let wc = (word >> 16) as usize;
        if wc == 0 { break; }
        if word as u16 == 71 && wc >= 4 && m.spirv[i + 2] == 33 && m.spirv[i + 3] == 55 {
            found = true; // OpDecorate x Binding 55
        }
        i += wc;
    }
    assert!(found, "flattened SRT binding 55 missing");
}

/// shc-buffer-swizzle: a buffer whose packed stride carries the swizzle or ADD_TID bits no
/// longer gaps: the address emission is the reference's CalculateBufferAddress
/// (spirvEmitterMemory.cpp:72-133) — ADD_TID adds the lane before scaling, the swizzle
/// spreads the element index over stride-sized rows of `1 << (index_stride + 3)` dwords.
#[test]
fn buffer_address_lowers_swizzle_and_add_tid() {
    use psvi_shc_ir::spec::{BufferSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let module = |packed_stride: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x71, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let buf = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
            AccessFlags::READ,
            false,
            false,
        );
        let index = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(3));
        let offset = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(12));
        let addr = ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BufferAddress { buffer: buf, index: Some(index), offset, soffset: None },
        );
        let two = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(2));
        let dword = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(addr, two));
        ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: buf, dword_offset: dword, count: 1, unchecked_bounds: false });
        ir.specialization = Some(Specialization {
            buffers: vec![BufferSpec { packed_stride, ..BufferSpec::default() }],
            ..Specialization::default()
        });
        ir
    };
    // swizzled, index_stride 0, static stride 16: no gap, valid SPIR-V, the rows constant 8
    let m = emit_spirv(&module(16 | (1 << 14)), &HostProfile::default()).expect("emit swizzled");
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("swizzle") || g.contains("ADD_TID")), "{:?}", m.gaps);
    assert!(m.spirv.contains(&8), "the swizzle rows constant 1 << (0 + 3) missing");
    // ADD_TID, static stride 8: no gap, valid, reads the lane built-in
    let m = emit_spirv(&module(8 | (1 << 20)), &HostProfile::default()).expect("emit add_tid");
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("swizzle") || g.contains("ADD_TID")), "{:?}", m.gaps);
    // a plain stride composes the plain product (no swizzle rows constant, no gap)
    let m = emit_spirv(&module(16), &HostProfile::default()).expect("emit plain");
    verify_spirv_structure(&m.spirv).unwrap();
    assert!(!m.gaps.iter().any(|g| g.contains("swizzle") || g.contains("ADD_TID")), "{:?}", m.gaps);
}

/// shc-image-d16: PackImageD16 pairs the dense dmask component sequence into dwords —
/// PackHalf2x16 for float textures, mask/or for integer ones (ResultVector,
/// spirvEmitterImage.cpp:241-280) — and UnpackImageD16 widens store lanes f16->f32 for
/// non-integer classes or passes them raw (StoreTexel, spirvEmitterImage.cpp:621-656).
#[test]
fn image_d16_pack_and_unpack() {
    use psvi_shc_ir::spec::{ImageSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let prog = |numeric: u32| {
        let mut ir = IrProgram::new(Stage::Compute, 0x80, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let bb = ir.add_block();
        let src = ResourceSource::UserData { start_sgpr: 0, dwords: 8 };
        let rw = AccessFlags { read: true, written: true, atomic: false };
        let img = ir.resources.get_or_insert_image(src, rw, ImageDimension::Dim2D, false, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 100, dwords: 4 }, false);
        let mut spec = Specialization::default();
        spec.images.push(ImageSpec { numeric_class: numeric, dimension: psvi_shc_spirv::images::dim::D2, mip_count: 1, ..ImageSpec::default() });
        ir.specialization = Some(spec);
        let c = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
        (ir, bb, img, smp, c)
    };
    // -- float texture, dmask 0b1101 (dense channels 0,2,3): PackHalf2x16 pairs, lanes
    // extracted in dense order --
    let (mut ir, bb, img, smp, c) = prog(psvi_shc_spirv::images::numeric::FLOAT);
    let res = ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
            clamp: None,});
    ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::PackImageD16 { source: res, image: img, dmask: 0xd, component_count: 3 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let ops: std::collections::HashMap<u32, (u32, &Vec<u32>)> = is.iter().filter(|(_, a)| a.len() >= 2).map(|(op, a)| (a[1], (*op, a))).collect();
    let packs: Vec<&Vec<u32>> = is.iter().filter(|(op, a)| *op == 12 && a[3] == 58).map(|(_, a)| a).collect();
    assert_eq!(packs.len(), 2, "three components pack into two dwords: {packs:?}");
    // word0 lanes are extracts of channels 0 and 2, word1's low lane channel 3, high lane zero
    let lane_channel = |ops: &std::collections::HashMap<u32, (u32, &Vec<u32>)>, id: u32| {
        let (op, a) = ops[&id];
        assert_eq!(op, 81, "lane is a composite extract");
        a[3]
    };
    let pair0 = ops[&packs[0][4]].1;
    assert_eq!(lane_channel(&ops, pair0[2]), 0, "comp0 is dense channel 0");
    assert_eq!(lane_channel(&ops, pair0[3]), 2, "comp1 is dense channel 2");
    let pair1 = ops[&packs[1][4]].1;
    assert_eq!(lane_channel(&ops, pair1[2]), 3, "comp2 is dense channel 3");
    // -- integer texture: mask/or, no pack-half anywhere --
    let (mut ir, bb, img, smp, c) = prog(psvi_shc_spirv::images::numeric::UINT);
    let res = ir.emit(bb, IrType::Vec4F32, Uniformity::Varying, IrOp::ImageSample { image: img, sampler: smp, coords: vec![c, c], lod: Some(c), bias: None, dref: None, offset: None, grad: vec![],
            clamp: None,});
    ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::PackImageD16 { source: res, image: img, dmask: 0x3, component_count: 2 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert!(!is.iter().any(|(op, a)| *op == 12 && a[3] == 58), "integer textures must not pack halves");
    assert!(is.iter().any(|(op, _)| *op == 197), "integer pack ors the masked lanes");
    // -- store lane unpacking, float texture: the lanes widen f16 -> f32 exactly --
    let (mut ir, bb, img, _smp, c) = prog(psvi_shc_spirv::images::numeric::FLOAT);
    let imgw = img;
    let packed = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xc000_3e00));
    let lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UnpackImageD16 { source: packed, image: imgw, lane: 0 });
    let hi = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UnpackImageD16 { source: packed, image: imgw, lane: 1 });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::ImageStore { image: imgw, coords: vec![c, c], lod: None, values: vec![lo, hi] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let unpacks: Vec<&Vec<u32>> = is.iter().filter(|(op, a)| *op == 12 && a[3] == 62).map(|(_, a)| a).collect();
    assert_eq!(unpacks.len(), 2, "both lanes widen through UnpackHalf2x16");
    let mut ev = Eval::new(&m.spirv, 0);
    assert_eq!(ev.v(unpacks[0][1]), 1.5f32.to_bits(), "low lane 0x3e00 widens to 1.5");
    // unpack order follows emission; find the lane that decodes -2.0 via its input shift
    let widened: Vec<u32> = unpacks.iter().map(|a| { let mut ev = Eval::new(&m.spirv, 0); ev.v(a[1]) }).collect();
    assert!(widened.contains(&1.5f32.to_bits()) && widened.contains(&(-2.0f32).to_bits()), "lanes widen exactly: {widened:x?}");
    // -- integer texture store: lanes pass through raw --
    let (mut ir, bb, img, _smp, c) = prog(psvi_shc_spirv::images::numeric::UINT);
    let imgw = img;
    let packed = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xabcd_1234));
    let lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UnpackImageD16 { source: packed, image: imgw, lane: 0 });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::ImageStore { image: imgw, coords: vec![c, c], lod: None, values: vec![lo] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert!(!is.iter().any(|(op, a)| *op == 12 && a[3] == 62), "integer lanes must not unpack halves");
    // the raw lane feeds the texel construct: the bitfield extract of lane 0 evaluates to 0x1234
    let exts: Vec<&Vec<u32>> = is.iter().filter(|(op, _)| *op == 203).map(|(_, a)| a).collect();
    assert!(!exts.is_empty(), "lane extraction is a bitfield extract");
    let mut ev = Eval::new(&m.spirv, 0);
    assert_eq!(ev.v(exts[0][1]), 0x1234, "integer lane passes through raw");
}
#[test]
fn sample_lod_clamp_and_horizontal_gather() {
    use psvi_shc_ir::{AccessFlags, ImageDimension, IrOp, IrProgram, IrType, ResourceSource, Uniformity};

    let ops = |spirv: &[u32]| -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let word = spirv[i];
            let wc = (word >> 16) as usize;
            if wc == 0 {
                break;
            }
            out.push((word as u16, spirv[i + 1..(i + wc).min(spirv.len())].to_vec()));
            i += wc;
        }
        out
    };
    let prog = |clamped: bool, lod: bool, stage: Stage| {
        let mut ir = IrProgram::new(stage, 0x7b, 64);
        let bb = ir.add_block();
        let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
        let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
        let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
        let cl = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0x3f00_0000));
        ir.emit(
            bb,
            IrType::Vec4F32,
            Uniformity::Varying,
            IrOp::ImageSample {
                image: img,
                sampler: smp,
                coords: vec![c, c],
                lod: if lod { Some(c) } else { None },
                bias: None,
                dref: None,
                offset: None,
                grad: vec![],
                clamp: if clamped { Some(cl) } else { None },
            },
        );
        ir
    };
    const OP_CAPABILITY: u16 = 17;
    const OP_EXT_INST: u16 = 12;
    const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;

    // explicit lod + clamp: folded FMax, no MinLod operand bit, no sample-flag gap
    let m = emit_spirv(&prog(true, true, Stage::Compute), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let list = ops(&m.spirv);
    assert!(!m.gaps.iter().any(|g| g.contains("sample flag")), "{:?}", m.gaps);
    assert!(list.iter().any(|(o, _)| *o == OP_EXT_INST), "folded FMax missing");
    let sample = list.iter().find(|(o, _)| *o == OP_IMAGE_SAMPLE_EXPLICIT_LOD).expect("explicit sample");
    let mask = sample.1.get(4).copied().unwrap_or(0);
    assert_eq!(mask & 0x80, 0, "MinLod on an explicit sample");

    // implicit pixel sample + clamp: MinLod operand + capability
    let m = emit_spirv(&prog(true, false, Stage::Pixel), &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let list = ops(&m.spirv);
    assert!(list.iter().any(|(o, a)| *o == OP_CAPABILITY && a.first() == Some(&42)), "MinLod capability missing");
    let sample = list.iter().find(|(o, _)| *o == OP_IMAGE_SAMPLE_IMPLICIT_LOD).expect("implicit sample");
    let mask = sample.1.get(4).copied().unwrap_or(0);
    assert_ne!(mask & 0x80, 0, "MinLod operand missing");

    // no clamp: no capability, no MinLod
    let m = emit_spirv(&prog(false, false, Stage::Pixel), &HostProfile::default()).unwrap();
    let list = ops(&m.spirv);
    assert!(!list.iter().any(|(o, a)| *o == OP_CAPABILITY && a.first() == Some(&42)));

    // horizontal gather: ConstOffsets operand + extended-gather capability
    let mut ir = IrProgram::new(Stage::Pixel, 0x7c, 64);
    let bb = ir.add_block();
    let img = ir.resources.get_or_insert_image(ResourceSource::UserData { start_sgpr: 0, dwords: 8 }, AccessFlags::READ, ImageDimension::Dim2D, false, false, false, false);
    let smp = ir.resources.get_or_insert_sampler(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, false);
    let c = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
    ir.emit(
        bb,
        IrType::Vec4F32,
        Uniformity::Varying,
        IrOp::ImageGather4 { image: img, sampler: smp, coords: vec![c, c], component: 0, dref: None, offset: None, lod: None, horizontal: true },
    );
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let list = ops(&m.spirv);
    assert!(list.iter().any(|(o, a)| *o == OP_CAPABILITY && a.first() == Some(&25)), "ImageGatherExtended capability missing");
    const OP_IMAGE_GATHER: u16 = 96;
    let gather = list.iter().find(|(o, _)| *o == OP_IMAGE_GATHER).expect("gather");
    let mask = gather.1.get(5).copied().unwrap_or(0);
    assert_ne!(mask & 0x20, 0, "ConstOffsets operand missing");
}

/// shc-subword-raw-stores: BufferStoreSubword lowers to the reference's subword merge —
/// shift/mask within the dword, compare-exchange loop, memory barrier (StoreSubwordInBounds,
/// spirvEmitterMemory.cpp:658-692) — under the byte-address bounds of the formatted path.
#[test]
fn subword_raw_store_cas_merges() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x80, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let buf = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::WRITE, false, false);
    let addr = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(3));
    let v = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xdead_beef));
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreSubword { buffer: buf, byte_address: addr, value: v, bits: 8 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert!(is.iter().any(|(op, _)| *op == 230), "subword stores merge with a compare-exchange loop");
    assert!(is.iter().any(|(op, _)| *op == 245), "the loop phi threads the dword");
    assert!(is.iter().any(|(op, _)| *op == 225), "memory barrier after the merge");
    // the byte lane mask is the constant 0xff shifted by the in-dword byte position
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&0xff)), "the byte mask constant 0xff is materialized");
    assert!(is.iter().any(|(op, _)| *op == 194), "the mask shifts by the in-dword position");
}

/// DS_INC_U32 / DS_DEC_U32 wrap at the data operand (the limit), which OpAtomicIIncrement /
/// OpAtomicIDecrement cannot express (they wrap at the integer type's range): like the reference
/// (EmitSharedIncDec spirvEmitterMemory.cpp:2374-2379, AtomicIncrement/Decrement :884-899) they
/// lower to a compare-exchange loop computing `old >= limit ? 0 : old + 1` / `old == 0 || old >
/// limit ? limit : old - 1`.
#[test]
fn lds_inc_dec_wrap_at_the_limit_in_a_cas_loop() {
    use psvi_shc_ir::{AtomicOp, IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x54, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset: off, op: AtomicOp::Inc, value: one, compare: None });
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset: off, op: AtomicOp::Dec, value: one, compare: None });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    verify_cfg(&m.spirv, "inc-dec-wrap");
    let is = insts(&m.spirv);
    assert!(!is.iter().any(|(op, _)| *op == 232 || *op == 233), "the native inc/dec cannot express the wrap limit");
    assert_eq!(is.iter().filter(|(op, _)| *op == 230).count(), 2, "two compare-exchange loops");
    // 2 loop phis thread the dword + 2 more phis merging 0 for the out-of-range lanes of the
    // bounds gates around each atomic
    assert_eq!(is.iter().filter(|(op, _)| *op == 245).count(), 4, "the loop phis thread the dword and the bounds gates merge 0");
    // inc: old >= limit ? 0 : old + 1 — one unsigned >=, one select of the wrapped value
    assert!(is.iter().any(|(op, _)| *op == 174), "inc compares old >= limit");
    // dec: old == 0 || old > limit — equality against zero and unsigned >
    assert!(is.iter().any(|(op, _)| *op == 170), "dec compares old == 0");
    assert!(is.iter().any(|(op, _)| *op == 172), "dec compares old > limit");
    assert!(is.iter().filter(|(op, _)| *op == 169).count() >= 2, "both wraps select the wrapped value");
}

/// shc-lds-bounds: every LDS access is bounds-checked against the dword length of the LDS
/// declaration, like the reference (PrepareMemoryResourceAccess spirvEmitterMemoryHelpers.cpp
/// :441-446, EmitMemoryElementInBounds :449-467): out of range a load reads 0, a store is
/// dropped and an atomic does not run (EmitValueOrZeroIfCondition spirvEmitterMemory.cpp
/// :866-870). DS atomics first truncate the index into the 16-KiB region with `& 0x3fff`
/// (EmitAtomicAccess spirvEmitterMemory.cpp:860-864) and the 64-bit atomic bounds at half the
/// dword count in the qword view (spirvEmitterMemory.cpp:2089-2095).
#[test]
fn lds_accesses_are_bounds_checked() {
    use psvi_shc_ir::{AtomicOp, IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x55, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedLoad { byte_offset: off });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::SharedStore { byte_offset: off, value: one });
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset: off, op: AtomicOp::Add, value: one, compare: None });
    ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::SharedAtomic64 { byte_offset: off, op: AtomicOp::CmpSwap, value_lo: one, value_hi: two, compare_lo: off, compare_hi: one });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    run_spirv_val(&m.spirv, "lds-bounds");
    verify_cfg(&m.spirv, "lds-bounds");
    let is = insts(&m.spirv);
    // one in-range compare per access (the store produces no result phi but is gated the same)
    assert_eq!(is.iter().filter(|(op, _)| *op == 176).count(), 4, "load, store and both atomics compare the index against the length");
    // the compare is against the dword length of the LDS array: compute sizes at
    // max(shared_memory_bytes / 4, 256) dwords and the qword view at half of it
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&256)), "the dword length constant 256 is materialized");
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&128)), "the qword length constant 128 is materialized");
    // the atomic index is truncated into the 16-KiB region before the compare
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&0x3fff)), "the region mask constant 0x3fff is materialized");
    // every gate is a selection merging the in-range result with 0
    assert!(is.iter().filter(|(op, _)| *op == 247).count() >= 4, "each access opens a bounds selection");
}

/// shc-float64-vector: F64Alu/F64Compare lower through packed doubles — the Float64 capability and
/// an `OpTypeFloat 64` are declared, each operand pair goes through PackDouble2x32 and each result
/// through UnpackDouble2x32 (spirvEmitterAlu.cpp:16-37, :245-270, :339-370; Compare.cpp:63-77).
#[test]
fn float64_alu_and_compare_lower() {
    use psvi_shc_ir::{F64Cmp, F64Op, IrOp, IrProgram, IrType, Uniformity};
    const CAP_FLOAT64: u32 = 10;
    let build = |f: &dyn Fn(&mut IrProgram, psvi_shc_ir::BlockId, &dyn Fn(&mut IrProgram, u32) -> psvi_shc_ir::ValueId)| {
        let mut ir = IrProgram::new(Stage::Compute, 0x80, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        ir.resources.uses_float64 = true;
        let bb = ir.add_block();
        let c = |ir: &mut IrProgram, v: u32| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v));
        f(&mut ir, bb, &c);
        let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        assert!(m.gaps.is_empty(), "no gaps: {:?}", m.gaps);
        let is = insts(&m.spirv);
        assert!(is.iter().any(|(op, a)| *op == 17 && a.first() == Some(&CAP_FLOAT64)), "Float64 capability");
        assert!(is.iter().any(|(op, a)| *op == 22 && a.get(1) == Some(&64)), "OpTypeFloat 64");
        is
    };
    let count_ext = |is: &[(u32, Vec<u32>)], inst: u32| is.iter().filter(|(op, a)| *op == 12 && a.get(3) == Some(&inst)).count();
    let has = |is: &[(u32, Vec<u32>)], opc: u32| is.iter().any(|(op, _)| *op == opc);
    // every ALU op: pairs in through PackDouble2x32 (59), result out through UnpackDouble2x32 (65)
    for (f64op, words, extra) in [
        (F64Op::Add, 4, 129),   // OpFAdd
        (F64Op::Mul, 4, 133),   // OpFMul
        (F64Op::Min, 4, 184),   // OpFOrdLessThan
        (F64Op::Max, 4, 186),   // OpFOrdGreaterThan
        (F64Op::Fma, 6, 0),
        (F64Op::Rcp, 2, 136),   // OpFDiv
        (F64Op::Fract, 2, 186), // below-one clamp
        (F64Op::Trunc, 2, 0),
        (F64Op::Ceil, 2, 0),
        (F64Op::Floor, 2, 0),
    ] {
        let is = build(&|ir, bb, c| {
            let args: Vec<_> = (0..words).map(|k| c(ir, 0x1000 + k as u32)).collect();
            ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op: f64op, args });
        });
        assert_eq!(count_ext(&is, 59), words / 2 + usize::from(f64op == F64Op::Min || f64op == F64Op::Max), "{f64op:?}: one pack per operand pair (min/max repack the merged bits)");
        assert_eq!(count_ext(&is, 65), 1, "{f64op:?}: one unpack for the result");
        if extra != 0 {
            assert!(has(&is, extra), "{f64op:?}: expected SPIR-V opcode {extra}");
        }
    }
    // min/max merge the bits of equal values (min or, max and) and select lhs for a NaN rhs
    for (f64op, merge) in [(F64Op::Min, 197u32), (F64Op::Max, 199)] {
        let is = build(&|ir, bb, c| {
            let args: Vec<_> = (0..4).map(|k| c(ir, k)).collect();
            ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op: f64op, args });
        });
        assert!(has(&is, merge), "{f64op:?}: bit merge opcode {merge}");
        assert!(has(&is, 156), "{f64op:?}: OpIsNan(rhs)");
    }
    // conversions
    let is = build(&|ir, bb, c| {
        let a = c(ir, 5);
        ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op: F64Op::FromI32, args: vec![a] });
        ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op: F64Op::FromU32, args: vec![a] });
    });
    assert!(has(&is, 111) && has(&is, 112), "OpConvertSToF / OpConvertUToF to f64");
    // F32 -> F64 flushes a denormal input then widens
    let is = build(&|ir, bb, c| {
        let a = c(ir, 0x0000_0001);
        let f = ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::BitcastU32ToF32(a));
        ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op: F64Op::FromF32, args: vec![f] });
    });
    assert!(has(&is, 115), "OpFConvert f32 -> f64");
    assert!(has(&is, 184), "denormal flush compares |a| < FLT_MIN");
    // F64 -> F32 saturates overflow, flushes, and yields a plain u32 (no unpack)
    let is = build(&|ir, bb, c| {
        let (lo, hi) = (c(ir, 0), c(ir, 0x7ff0_0000));
        ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F64Alu { op: F64Op::ToF32, args: vec![lo, hi] });
    });
    assert_eq!(count_ext(&is, 65), 0, "a one-word result is not unpacked");
    assert!(has(&is, 115), "OpFConvert f64 -> f32");
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&0x47e0_0000)), "overflow threshold constant");
    assert!(is.iter().any(|(op, a)| *op == 43 && a.get(2) == Some(&0x7f7f_ffff)), "largest finite f32 clamp constant");
    // compares: every predicate maps to its SPIR-V comparison
    for (pred, opcode) in [
        (F64Cmp::OrdEq, 180u32),
        (F64Cmp::UnordEq, 181),
        (F64Cmp::OrdNe, 182),
        (F64Cmp::UnordNe, 183),
        (F64Cmp::OrdLt, 184),
        (F64Cmp::UnordLt, 185),
        (F64Cmp::OrdGt, 186),
        (F64Cmp::UnordGt, 187),
        (F64Cmp::OrdLe, 188),
        (F64Cmp::UnordLe, 189),
        (F64Cmp::OrdGe, 190),
        (F64Cmp::UnordGe, 191),
    ] {
        let is = build(&|ir, bb, c| {
            let (a, b) = ([c(ir, 1), c(ir, 2)], [c(ir, 3), c(ir, 4)]);
            ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::F64Compare { pred, a, b });
        });
        assert_eq!(count_ext(&is, 59), 2, "{pred:?}: both operands packed");
        assert!(has(&is, opcode), "{pred:?}: expected SPIR-V opcode {opcode}");
    }
    for (pred, negated) in [(F64Cmp::Unordered, false), (F64Cmp::Ordered, true)] {
        let is = build(&|ir, bb, c| {
            let (a, b) = ([c(ir, 1), c(ir, 2)], [c(ir, 3), c(ir, 4)]);
            ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::F64Compare { pred, a, b });
        });
        assert_eq!(is.iter().filter(|(op, _)| *op == 156).count(), 2, "{pred:?}: isnan of both operands");
        assert!(has(&is, 166), "{pred:?}: OpLogicalOr");
        assert_eq!(has(&is, 168), negated, "{pred:?}: ordered negates the unordered test");
    }
}

/// The 64-bit LDS atomics use the u64 view with plain OpAtomicIAdd/Or/UMax — only the
/// compare-exchange form carries a comparator operand (EmitSharedAtomic64,
/// spirvEmitterMemory.cpp:2080-2121).
#[test]
fn lds_atomic64_lowers_per_op() {
    use psvi_shc_ir::{AtomicOp, IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x64, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.uses_int64_atomics = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    for op in [AtomicOp::Add, AtomicOp::Or, AtomicOp::UMax, AtomicOp::CmpSwap] {
        ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::SharedAtomic64 { byte_offset: off, op, value_lo: one, value_hi: two, compare_lo: off, compare_hi: one });
    }
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    let count = |opcode: u32| is.iter().filter(|(op, _)| *op == opcode).count();
    assert_eq!(count(234), 1, "one u64 OpAtomicIAdd");
    assert_eq!(count(241), 1, "one u64 OpAtomicOr");
    assert_eq!(count(239), 1, "one u64 OpAtomicUMax");
    assert_eq!(count(230), 1, "one u64 OpAtomicCompareExchange");
    // the plain atomics have no comparator: ptr, scope, sem, value = 6 operands total
    let add = is.iter().find(|(op, _)| *op == 234).unwrap();
    assert_eq!(add.1.len(), 6, "type, id, ptr, scope, semantics, value");
}

#[test]
fn flat_subword_memory_ops_lower_v1_bda() {
    // FLAT: word0 = 0xdc000000 | (opcode << 18) | offset, word1 = addr | (data << 8) | (saddr << 16) | (vdst << 24);
    // saddr 0x7f keeps the address in the vgpr pair addr/addr+1
    let flat = |op: u32, addr: u32, data: u32, vdst: u32| -> [u32; 2] {
        [0xdc000000 | (op << 18), addr | (data << 8) | (0x7f << 16) | (vdst << 24)]
    };
    let mut words: Vec<u32> = Vec::new();
    for (op, addr, data, vdst) in [(0x08u32, 4, 0, 2), (0x09, 6, 0, 3), (0x18, 8, 10, 0), (0x1a, 12, 11, 0)] {
        words.extend(flat(op, addr, data, vdst));
    }
    words.push(S_ENDPGM);
    let decoded = decode_program(&words).unwrap();
    let ir = translate_program(
        &decoded,
        &TranslateConfig { stage: Stage::Compute, shader_hash: 0x42, run_optimizations: false, ..TranslateConfig::default() },
    )
    .unwrap();
    let m = emit_spirv(&ir, &HostProfile { layout: LayoutVersion::V1, ..HostProfile::default() }).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let count = |opc: u32| m.spirv.iter().filter(|w| (**w & 0xffff) == opc).count();
    // byte-granular access through physical-storage-buffer pointers: loads extract the lane
    // (ubyte zero-extended, sbyte sign-extended), stores merge through compare-exchange
    assert!(count(120) >= 4, "ConvertUToPtr for each access: {}", count(120));
    assert_eq!(count(203), 3, "unsigned extracts: the ubyte load lane + the two store narrowings");
    assert_eq!(count(202), 1, "one signed bitfield extract (sbyte load)");
    assert_eq!(count(230), 2, "one compare-exchange per store");
    assert_eq!(count(225), 2, "one memory barrier per store");
}

/// DS_MSKOR_B32 lowers as a compare-exchange loop computing (old & ~mask) | value
/// (EmitSharedAtomicMaskedOr32, spirvEmitterMemory.cpp:2382-2389).
#[test]
fn lds_mskor_is_a_cas_loop() {
    use psvi_shc_ir::{AtomicOp, IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x51, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_shared_memory = true;
    ir.resources.shared_memory_bytes = 256;
    let bb = ir.add_block();
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset: off, op: AtomicOp::MaskedOr, value: one, compare: Some(one) });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert!(is.iter().any(|(op, _)| *op == 230), "compare-exchange loop");
    assert!(is.iter().any(|(op, _)| *op == 249), "the loop-merge of the retry loop");
    let nots = is.iter().filter(|(op, _)| *op == 200).count();
    assert!(nots >= 1, "the inverted mask");
}

/// S_MEMREALTIME reads the device clock once as a u64 and extracts both words
/// (ReadRealtimeClock, spirvEmitterFlow.cpp:1059-1075).
#[test]
fn realtime_clock_reads_once_and_extracts() {
    use psvi_shc_ir::{IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0xc1, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let clk = ir.emit(bb, IrType::Vec2U32, Uniformity::Uniform, IrOp::RealtimeClock);
    ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: clk, index: 0 });
    ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: clk, index: 1 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    assert_eq!(is.iter().filter(|(op, _)| *op == 5056).count(), 1, "one OpReadClockKHR");
    assert!(is.iter().filter(|(op, _)| *op == 113).count() >= 2, "both word extractions");
    let caps: Vec<u32> = m.spirv.windows(2).filter(|w| w[0] == (2 << 16) | 17).map(|w| w[1]).collect();
    assert!(caps.contains(&60), "ShaderClockKHR capability");
}

/// 64-bit buffer atomics (BUFFER_ATOMIC_*_X2): the atomic runs on the buffer's u64 view at the
/// qword index (byte address >> 3), the pair value is packed, the old qword is unpacked back
/// into a Vec2U32, low dword first (EmitBufferAtomic64, spirvEmitterMemory.cpp:2408-2447).
#[test]
fn buffer_atomic64_lowers_through_u64_view() {
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x53, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_int64_atomics = true;
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::ATOMIC, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(8));
    let vlo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(1));
    let vhi = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0));
    let old = ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::BufferAtomic64 { buffer: b0, byte_offset: off, op: AtomicOp::Add, value_lo: vlo, value_hi: vhi });
    let lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 0 });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![lo] });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let is = insts(&m.spirv);
    // the u64 view: OpTypeInt 64, an OpAtomicIAdd typed u64 (result type is the int64 type id)
    let int64 = is.iter().find(|(op, a)| *op == 21 && a.len() == 3 && a[1] == 64).map(|(_, a)| a[0]).expect("u64 type");
    let atomic = is.iter().find(|(op, a)| *op == 234 && a[0] == int64);
    assert!(atomic.is_some(), "OpAtomicIAdd returning u64");
    // a memory barrier follows the atomic (0x48 = AcquireRelease | UniformMemory)
    assert!(is.iter().any(|(op, _)| *op == 225), "atomic memory barrier");
    // the result is truncated back into a u32 pair (two u64 -> u32 converts after the atomic)
    assert!(is.iter().filter(|(op, _)| *op == 113).count() >= 2, "the qword is unpacked into the pair");
}

/// BUFFER_ATOMIC_FMIN/FMAX (BufferAtomicFMin32/FMax32, Memory.cpp:1056-1059): an
/// OpAtomicLoad + OpAtomicCompareExchange loop storing the reference's float replacement
/// (EmitBufferFloatAtomic spirvEmitterMemory.cpp:2134-2141, EmitFloatAtomicReplacement
/// spirvEmitterMemoryHelpers.cpp:866-888), never an integer min/max, in both layouts.
#[test]
fn buffer_atomic_fminmax_lowers_to_a_compare_exchange_loop() {
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    for layout in [LayoutVersion::V0, LayoutVersion::V1] {
        for aop in [AtomicOp::FMin, AtomicOp::FMax] {
            let mut ir = IrProgram::new(Stage::Compute, 0x54, 64);
            ir.compute.workgroup_size = [64, 1, 1];
            let bb = ir.add_block();
            let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::ATOMIC, false, false);
            let off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(2));
            let val = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ConstU32(0xbf80_0000));
            let old = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferAtomic { buffer: b0, dword_offset: off, op: aop, value: val, compare: None });
            ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b0, dword_offset: off, values: vec![old] });
            let m = emit_spirv(&ir, &HostProfile { layout, ..HostProfile::default() }).unwrap_or_else(|e| panic!("{layout:?} {aop:?}: {e:?}"));
            verify_spirv_structure(&m.spirv).unwrap();
            spirv_val(&m.spirv, &format!("fminmax-{layout:?}-{aop:?}"));
            let is = insts(&m.spirv);
            let count = |opc: u32| is.iter().filter(|(op, _)| *op == opc).count();
            // OpAtomicLoad 227, OpAtomicCompareExchange 230, OpLoopMerge 246
            assert_eq!(count(227), 1, "{layout:?} {aop:?}: one initial atomic load");
            assert_eq!(count(230), 1, "{layout:?} {aop:?}: one compare-exchange");
            assert!(count(246) >= 1, "{layout:?} {aop:?}: the retry loop");
            // no integer min/max atomics (OpAtomicSMin..UMax 236..239)
            assert!((236..=239).all(|o| count(o) == 0), "{layout:?} {aop:?}: no integer min/max");
            // the ordering compare: OpUGreaterThan 172 for max, OpULessThan 176 for min
            let cmp = if aop == AtomicOp::FMax { 172 } else { 176 };
            assert!(count(cmp) >= 1, "{layout:?} {aop:?}: key compare");
        }
    }
}

fn spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else { return };
    if !out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("psvi-shc-spirv-test-{}-{tag}", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(r.status.success(), "spirv-val ({tag}): {}", String::from_utf8_lossy(&r.stderr));
}

/// DS_SWIZZLE_B32 in each mode translates to a subgroup shuffle with the EXEC-masked source
/// read (EmitSwizzleU32 spirvEmitterMemory.cpp:2391-2398, EmitDsMaskedLaneRead :49-63) and
/// emits valid SPIR-V in both layouts.
#[test]
fn ds_swizzle_emits_a_masked_subgroup_shuffle() {
    // buffer_store_dword v10, v0, s[8:11], 0 offen keeps the result live
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128u32 << 24) | (2 << 16) | (10 << 8);
    for control in [0x801bu32, 0x041e, 0xc083, 0xc483] {
        // ds_swizzle_b32 v10, v1 offset:<control>
        let words = [0xd8d4_0000 | control, 0x0a00_0001, bstore0, bstore1, S_ENDPGM];
        let decoded = decode_program(&words).unwrap();
        let ir = translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x55, ..TranslateConfig::default() })
            .unwrap_or_else(|e| panic!("{control:#x}: {e:?}"));
        for layout in [LayoutVersion::V0, LayoutVersion::V1] {
            let m = emit_spirv(&ir, &HostProfile { layout, ..HostProfile::default() }).unwrap();
            verify_spirv_structure(&m.spirv).unwrap();
            check_spirv_val(&m.spirv, &format!("swizzle-{control:#x}-{layout:?}"));
            // OpGroupNonUniformShuffle 345
            assert!(insts(&m.spirv).iter().any(|(op, _)| *op == 345), "{control:#x} {layout:?}: shuffle");
        }
    }
}

fn check_spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else { return };
    if !out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("psvi-shc-spirv-swz-{}-{tag}", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(r.status.success(), "spirv-val ({tag}): {}", String::from_utf8_lossy(&r.stderr));
}

/// DS_APPEND / DS_CONSUME on LDS (EmitAppendConsume spirvEmitterMemory.cpp:2152-2230): one
/// OpAtomicIAdd / OpAtomicISub of the EXEC lane count, run by the elected lane inside a
/// selection, its result broadcast with OpGroupNonUniformShuffle; valid in both layouts.
/// The GDS form stays refused (no GDS binding in the emitter).
#[test]
fn ds_append_consume_emit_one_elected_atomic() {
    // buffer_store_dword v10, v0, s[8:11], 0 offen keeps the result live
    let bstore0 = (0x38u32 << 26) | (0x1c << 18) | (1 << 12);
    let bstore1 = (128u32 << 24) | (2 << 16) | (10 << 8);
    // ds_append / ds_consume v10 offset:18 (OpAtomicIAdd 234, OpAtomicISub 235)
    for (word0, atomic, other) in [(0xd8f8_0012u32, 234u32, 235u32), (0xd8f4_0012, 235, 234)] {
        let words = [word0, 0x0a00_0000, bstore0, bstore1, S_ENDPGM];
        let decoded = decode_program(&words).unwrap();
        let ir = translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x57, ..TranslateConfig::default() })
            .unwrap_or_else(|e| panic!("{word0:#x}: {e:?}"));
        for layout in [LayoutVersion::V0, LayoutVersion::V1] {
            let m = emit_spirv(&ir, &HostProfile { layout, ..HostProfile::default() }).unwrap();
            verify_spirv_structure(&m.spirv).unwrap();
            spirv_val(&m.spirv, &format!("append-{word0:#x}-{layout:?}"));
            let is = insts(&m.spirv);
            let count = |opc: u32| is.iter().filter(|(op, _)| *op == opc).count();
            assert_eq!(count(atomic), 1, "{word0:#x} {layout:?}: one counter atomic");
            assert_eq!(count(other), 0, "{word0:#x} {layout:?}: not the other direction");
            // OpSelectionMerge 247 (the elected-lane guard), OpGroupNonUniformShuffle 345
            assert!(count(247) >= 1 && count(345) >= 1, "{word0:#x} {layout:?}: guarded atomic, broadcast");
        }
    }
    // gds bit (word 0 bit 17): refused, never an LDS substitute
    let words = [0xd8f8_0012u32 | (1 << 17), 0x0a00_0000, bstore0, bstore1, S_ENDPGM];
    let decoded = decode_program(&words).unwrap();
    assert!(translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x58, ..TranslateConfig::default() }).is_err(), "GDS append is refused");
}

/// Hardware bounds checks (`HostProfile::robust_buffer_access`, reference
/// `EmitStorageElementInBounds` spirvEmitterMemoryHelpers.cpp:498-506, `EmitReadConstBuffer`
/// spirvEmitterMemory.cpp:2277-2290, `LoadWordPrepared` :516-522, `StoreWordPrepared` :786-798):
/// - Default `HostProfile` keeps `robust_buffer_access == false` (explicit bounds checks) so
///   devices without `VK_EXT_robustness2` + `robustStorageBufferAccessSizeAlignment == 1` +
///   `nullDescriptor` keep identical behavior.
/// - With `robust_buffer_access: true`, raw 32-bit `BufferLoad`, `BufferStore`, and raw-fallback
///   `BufferLoadFormat` (format 0) drop their explicit `OpULessThan` / `OpSelectionMerge` /
///   `OpBranchConditional` bounds branches and clamp dword indices to `0x3fff_ffff` via
///   `GLSLstd450 UMin` where 32-bit byte-offset multiplication could wrap.
#[test]
fn robust_buffer_access_elides_raw_dword_bounds_checks() {
    use psvi_shc_ir::spec::{BufferSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    assert!(
        !HostProfile::default().robust_buffer_access,
        "HostProfile::default() must keep robust_buffer_access off for devices without robustness2"
    );

    let mut ir = IrProgram::new(Stage::Compute, 0xd0, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let b_ro = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
        AccessFlags::READ,
        false,
        false,
    );
    let b_rw = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::READ_WRITE,
        false,
        false,
    );
    ir.specialization = Some(Specialization {
        buffers: vec![
            BufferSpec { descriptor_format: 0, ..BufferSpec::default() },
            BufferSpec { descriptor_format: 0, ..BufferSpec::default() },
        ],
        ..Specialization::default()
    });
    let bb = ir.add_block();
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let c2 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    // Scalar-style dword offset (not LShr(_, 2)) -> needs 30-bit UMin clamp under hw bounds
    let s = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::BufferLoad { buffer: b_ro, dword_offset: tid, count: 1, unchecked_bounds: false },
    );
    // MUBUF byte address >> 2, 4-dword load -> lane 0 <= 0x3fff_ffff, lanes 1..3 need UMin clamp
    let byte_addr = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, c2));
    let dw_addr = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(byte_addr, c2));
    let v4 = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BufferLoad { buffer: b_ro, dword_offset: dw_addr, count: 4, unchecked_bounds: false },
    );
    let e0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 0 });
    let e3 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 3 });
    // Raw-fallback formatted load (format 0, 2 dwords)
    let raw_fmt = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BufferLoadFormat {
            buffer: b_ro,
            byte_address: byte_addr,
            components: 2,
            typed_format: 0,
            data_bits: 32,
            component_count: 2,
        },
    );
    let r0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: raw_fmt, index: 0 });
    let sum = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(s, e0));
    let sum2 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(sum, r0));
    // 2-dword raw store
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: dw_addr, values: vec![sum2, e3] });

    let p_sw = HostProfile { robust_buffer_access: false, ..HostProfile::default() };
    let p_hw = HostProfile { robust_buffer_access: true, ..HostProfile::default() };
    let m_sw = emit_spirv(&ir, &p_sw).unwrap();
    let m_hw = emit_spirv(&ir, &p_hw).unwrap();
    verify_spirv_structure(&m_sw.spirv).unwrap();
    verify_spirv_structure(&m_hw.spirv).unwrap();
    run_spirv_val(&m_sw.spirv, "robust-raw-sw");
    run_spirv_val(&m_hw.spirv, "robust-raw-hw");

    let is_sw = insts(&m_sw.spirv);
    let is_hw = insts(&m_hw.spirv);
    let count = |is: &[(u32, Vec<u32>)], opc: u32| is.iter().filter(|(op, _)| *op == opc).count();

    // Software path: 1 + (1 coalesced fast-path check + 4 exact fallback checks for the 4-dword
    // load, pull request 211) + 2 + 2 = 10 bounds selections
    assert_eq!(count(&is_sw, 247), 10, "sw path emits 10 OpSelectionMerge bounds checks");
    assert_eq!(count(&is_sw, 176), 10, "sw path emits 10 OpULessThan bounds checks");

    // Hardware path: zero explicit bounds selections/branches/comparisons
    assert_eq!(count(&is_hw, 247), 0, "hw path elides all OpSelectionMerge for raw dword ops");
    assert_eq!(count(&is_hw, 250), 0, "hw path elides all OpBranchConditional for raw dword ops");
    assert_eq!(count(&is_hw, 176), 0, "hw path elides all OpULessThan for raw dword ops");
    // 32-bit byte-offset wrap guard: GLSLstd450 UMin (38) against 0x3fff_ffff
    let max_elem_const = is_hw
        .iter()
        .find(|(op, a)| *op == 43 && a.len() == 3 && a[2] == 0x3fff_ffff)
        .map(|(_, a)| a[1]);
    assert!(max_elem_const.is_some(), "0x3fff_ffff wrap-clamp constant must be emitted");
    let umin_clamps = is_hw
        .iter()
        .filter(|(op, a)| *op == 12 && a.get(3) == Some(&38) && a.get(5) == max_elem_const.as_ref())
        .count();
    // 1 scalar load + 3 upper lanes of vec4 load + 1 upper lane of 2-dword store = 5 clamps
    assert_eq!(umin_clamps, 5, "30-bit UMin clamp for scalar load and multi-dword upper lanes");
    assert!(
        m_hw.spirv.len() < m_sw.spirv.len(),
        "hw path produces smaller SPIR-V: {} vs {}",
        m_hw.spirv.len(),
        m_sw.spirv.len()
    );
}

/// Operations where `VK_EXT_robustness2` is NOT semantically identical to explicit checks MUST
/// keep their explicit bounds selections even when `HostProfile::robust_buffer_access` is true:
/// - `BufferAtomic` & `BufferAtomic64` (OOB atomics return undefined, not 0; reference
///   spirvEmitterMemory.cpp:851, :867, :2048),
/// - Formatted `BufferLoadFormat` (whole-span check + swizzled 1/1.0f OOB constants; :907-926),
/// - `BufferStoreFormat` & `BufferStoreSubword` (whole-span check + CAS merge loop; :701-705, :922).
#[test]
fn robust_buffer_access_keeps_explicit_bounds_for_atomics_formatted_and_subword() {
    use psvi_shc_ir::spec::{BufferSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, AtomicOp, IrOp, IrProgram, IrType, ResourceSource, Uniformity};

    let mut ir = IrProgram::new(Stage::Compute, 0xd1, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.uses_int64_atomics = true;
    let b0 = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
        AccessFlags::READ_WRITE.merge(AccessFlags::ATOMIC),
        false,
        true,
    );
    ir.specialization = Some(Specialization {
        buffers: vec![BufferSpec {
            // k16Float (format 7): valid non-raw formatted buffer
            descriptor_format: 7,
            descriptor_swizzle: 0x0000_0fac,
            ..BufferSpec::default()
        }],
        ..Specialization::default()
    });
    let bb = ir.add_block();
    let off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let zero = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));

    let a32 = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::BufferAtomic { buffer: b0, dword_offset: off, op: AtomicOp::Add, value: one, compare: None },
    );
    let _a64 = ir.emit(
        bb,
        IrType::Vec2U32,
        Uniformity::Varying,
        IrOp::BufferAtomic64 { buffer: b0, byte_offset: off, op: AtomicOp::Add, value_lo: one, value_hi: zero },
    );
    let fl = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::BufferLoadFormat { buffer: b0, byte_address: off, components: 1, typed_format: 0, data_bits: 32, component_count: 1 },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStoreFormat { buffer: b0, byte_address: off, values: vec![fl], typed_format: 0, data_bits: 32, component_count: 1 },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStoreSubword { buffer: b0, byte_address: off, value: a32, bits: 8 },
    );
    // Raw load on a formatted buffer slot MUST also keep explicit bounds (its descriptor keeps
    // exact byte range `size + adj`, not truncated to `& !3`).
    let _raw_on_fmt = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::BufferLoad { buffer: b0, dword_offset: off, count: 1, unchecked_bounds: false },
    );

    let p_sw = HostProfile { robust_buffer_access: false, ..HostProfile::default() };
    let p_hw = HostProfile { robust_buffer_access: true, ..HostProfile::default() };
    let m_sw = emit_spirv(&ir, &p_sw).unwrap();
    let m_hw = emit_spirv(&ir, &p_hw).unwrap();
    verify_spirv_structure(&m_hw.spirv).unwrap();
    run_spirv_val(&m_hw.spirv, "robust-keep-explicit");

    let is_sw = insts(&m_sw.spirv);
    let is_hw = insts(&m_hw.spirv);
    let count = |is: &[(u32, Vec<u32>)], opc: u32| is.iter().filter(|(op, _)| *op == opc).count();
    assert_eq!(count(&is_hw, 247), count(&is_sw, 247), "all 6 ops on formatted/atomic slot keep OpSelectionMerge");
    assert_eq!(count(&is_hw, 176), count(&is_sw, 176), "all 6 ops on formatted/atomic slot keep OpULessThan");
    assert_eq!(count(&is_hw, 247), 6);
}

/// Read-only buffer alias (`HostProfile::read_only_buffers`, reference `KYTY_RO_BUFFERS`,
/// `spirvEmitterModule.cpp:362-393`, `spirvEmitterMemoryHelpers.cpp:372-378`):
/// - Mixed read-only + read-write buffers: a second `NonWritable` variable aliases the same
///   `KIND_BUFFERS` binding; loads from read-only slots target the `NonWritable` variable while
///   writable slots stay on the writable array.
/// - All read-only buffers: the single `KIND_BUFFERS` variable itself is decorated `NonWritable`.
/// - Default (`read_only_buffers: false`) emits no `NonWritable` decoration on `KIND_BUFFERS`.
/// - Any indirect written buffer disables `NonWritable` aliasing.
#[test]
fn read_only_buffers_uses_nonwritable_alias() {
    use psvi_shc_ir::spec::{BufferSpec, Specialization};
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};

    let build_mixed = |indirect_write: bool| {
        let mut ir = IrProgram::new(Stage::Compute, 0xd2, 64);
        ir.compute.workgroup_size = [64, 1, 1];
        let b_ro = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
            AccessFlags::READ,
            false,
            false,
        );
        let b_rw = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
            AccessFlags::READ_WRITE,
            false,
            false,
        );
        if indirect_write {
            ir.specialization = Some(Specialization {
                buffers: vec![
                    BufferSpec::default(),
                    BufferSpec { indirect_root: 1, ..BufferSpec::default() },
                ],
                ..Specialization::default()
            });
        }
        let bb = ir.add_block();
        let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
        let v_ro = ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BufferLoad { buffer: b_ro, dword_offset: tid, count: 1, unchecked_bounds: false },
        );
        let v_rw = ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BufferLoad { buffer: b_rw, dword_offset: tid, count: 1, unchecked_bounds: false },
        );
        let sum = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(v_ro, v_rw));
        ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: tid, values: vec![sum] });
        ir
    };

    let buf_vars = |w: &[u32]| -> Vec<(u32, bool)> {
        let is = insts(w);
        let has_deco = |id: u32, d: u32, val: Option<u32>| {
            is.iter().any(|(op, a)| {
                *op == 71 && a.first() == Some(&id) && a.get(1) == Some(&d) && val.is_none_or(|v| a.get(2) == Some(&v))
            })
        };
        is.iter()
            .filter(|(op, a)| *op == 59 && a.get(2) == Some(&12)) // OpVariable StorageBuffer
            .filter(|(_, a)| has_deco(a[1], 34, Some(0)) && has_deco(a[1], 33, Some(KIND_BUFFERS)))
            .map(|(_, a)| (a[1], has_deco(a[1], 24, None))) // (var_id, NonWritable)
            .collect()
    };

    // 1. Default off: single writable variable
    let ir_mixed = build_mixed(false);
    let m_def = emit_spirv(&ir_mixed, &HostProfile::default()).unwrap();
    assert_eq!(buf_vars(&m_def.spirv).len(), 1);
    assert!(!buf_vars(&m_def.spirv)[0].1, "default keeps KIND_BUFFERS writable");

    // 2. Mixed RO + RW with read_only_buffers: one writable + one NonWritable alias on same binding
    let p_ro = HostProfile { read_only_buffers: true, robust_buffer_access: true, ..HostProfile::default() };
    let m_ro = emit_spirv(&ir_mixed, &p_ro).unwrap();
    verify_spirv_structure(&m_ro.spirv).unwrap();
    run_spirv_val(&m_ro.spirv, "ro-mixed");
    let vars = buf_vars(&m_ro.spirv);
    assert_eq!(vars.len(), 2, "mixed RO+RW emits writable array + NonWritable alias: {vars:?}");
    let var_rw = vars.iter().find(|&&(_, nw)| !nw).map(|&(id, _)| id).expect("writable var");
    let var_ro = vars.iter().find(|&&(_, nw)| nw).map(|&(id, _)| id).expect("NonWritable var");
    // AccessChains: slot 0 load uses var_ro; slot 1 load & store use var_rw
    let is_ro = insts(&m_ro.spirv);
    let consts: std::collections::HashMap<u32, u32> =
        is_ro.iter().filter(|(op, a)| *op == 43 && a.len() == 3).map(|(_, a)| (a[1], a[2])).collect();
    let acs: Vec<(u32, Option<u32>)> = is_ro
        .iter()
        .filter(|(op, a)| *op == 65 && (a.get(2) == Some(&var_ro) || a.get(2) == Some(&var_rw)))
        .map(|(_, a)| (a[2], consts.get(&a[3]).copied()))
        .collect();
    assert!(acs.contains(&(var_ro, Some(0))), "slot 0 reads via NonWritable alias: {acs:?}");
    assert!(!acs.iter().any(|&(v, _)| v == var_ro && acs.iter().any(|&(v2, s)| v2 == var_ro && s == Some(1))));
    assert!(acs.iter().filter(|&&(v, s)| v == var_rw && s == Some(1)).count() == 2, "slot 1 load+store use writable var: {acs:?}");

    // 3. All read-only buffers: single variable decorated NonWritable directly
    let mut ir_all_ro = IrProgram::new(Stage::Compute, 0xd3, 64);
    ir_all_ro.compute.workgroup_size = [64, 1, 1];
    let b0 = ir_all_ro.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
        AccessFlags::READ,
        false,
        false,
    );
    let bb = ir_all_ro.add_block();
    let zero = ir_all_ro.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let _v = ir_all_ro.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::BufferLoad { buffer: b0, dword_offset: zero, count: 1, unchecked_bounds: false },
    );
    let m_all_ro = emit_spirv(&ir_all_ro, &p_ro).unwrap();
    verify_spirv_structure(&m_all_ro.spirv).unwrap();
    run_spirv_val(&m_all_ro.spirv, "ro-all");
    let vars_all = buf_vars(&m_all_ro.spirv);
    assert_eq!(vars_all.len(), 1, "all-RO needs only one variable");
    assert!(vars_all[0].1, "all-RO variable is decorated NonWritable");

    // 4. Indirect written buffer disables RO aliasing (spirvEmitterModule.cpp:371-384)
    let m_ind = emit_spirv(&build_mixed(true), &p_ro).unwrap();
    let vars_ind = buf_vars(&m_ind.spirv);
    assert_eq!(vars_ind.len(), 1, "indirect write disables RO alias");
    assert!(!vars_ind[0].1, "indirect write leaves KIND_BUFFERS writable");
}

/// shc-loop-at-entry: a loop whose header is the first instruction still needs a separate
/// SPIR-V function entry block: SPIR-V forbids the function's first block from being a branch
/// target. The reference emits `entry_label` and branches from it to the first IR block
/// (spirvEmitterProgram.cpp:848-851, :513-515).
#[test]
fn loop_at_entry_has_an_untargeted_function_entry() {
    // s_add_u32 s5, s5, 1 ; s_cmp_lg_u32 s4, s5 ; s_cbranch_scc1 -3 ; s_endpgm
    // The branch is at pc 2 and jumps back to pc 0.
    let words = [0x8005_8105, 0xbf07_0504, 0xbf85_fffd, S_ENDPGM];
    let decoded = decode_program(&words).unwrap();
    let ir = translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x5b, ..TranslateConfig::default() }).unwrap();
    for layout in [LayoutVersion::V0, LayoutVersion::V1] {
        let m = emit_spirv(&ir, &HostProfile { layout, ..HostProfile::default() }).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        verify_cfg(&m.spirv, "loop-at-entry");
        run_spirv_val(&m.spirv, "loop-at-entry");
        let is = insts(&m.spirv);
        let first_label = is.iter().skip_while(|(op, _)| *op != 248).next().map(|(_, a)| a[0]).unwrap();
        let mut targeted = std::collections::BTreeSet::new();
        for (op, a) in &is {
            match op {
                249 => {
                    targeted.insert(a[0]);
                }
                250 => {
                    targeted.insert(a[1]);
                    targeted.insert(a[2]);
                }
                _ => {}
            }
        }
        assert!(!targeted.contains(&first_label), "{layout:?}: the function entry block {first_label} is a branch target");
    }
}

/// Coalesced scalar const loads: an x4 BufferLoad gets a single bounds check.
#[test]
fn coalesced_scalar_const_load_one_bounds_check() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x71, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let _v = ir.emit(bb, IrType::Vec4U32, Uniformity::Uniform, IrOp::BufferLoad { buffer: b0, dword_offset: off, count: 4, unchecked_bounds: false });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let checks = insts(&m.spirv).iter().filter(|(op, _)| *op == 176).count();
    assert_eq!(checks, 5, "expected 5 bounds checks (1 fast path + 4 per-dword fallback) for an x4 load, got {checks}");
}

/// Coalesced scalar const loads: a vector that straddles the end falls back to the
/// per-dword path (lanes 0-1 load, lanes 2-3 are zero); the else branch keeps the
/// per-dword bounds checks.
#[test]
fn coalesced_scalar_const_load_straddles_end() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x71, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let b0 = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 0, dwords: 4 }, AccessFlags::READ, false, false);
    let off = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let _v = ir.emit(bb, IrType::Vec4U32, Uniformity::Uniform, IrOp::BufferLoad { buffer: b0, dword_offset: off, count: 4, unchecked_bounds: false });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    let checks = insts(&m.spirv).iter().filter(|(op, _)| *op == 176).count();
    assert_eq!(checks, 5, "expected 5 bounds checks (1 fast path + 4 per-dword fallback) for a straddling x4 load, got {checks}");
    // spirv-val, when available
    let path = std::env::temp_dir().join(format!("psvi-shc-straddle-{}.spv", std::process::id()));
    std::fs::write(&path, m.spirv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    if let Ok(o) = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output() {
        assert!(o.status.success(), "spirv-val: {}", String::from_utf8_lossy(&o.stderr));
    }
    let _ = std::fs::remove_file(&path);
}

/// IMAGE_BVH8_INTERSECT_RAY: the result is the reference's struct {uvec4 x4, uint}
/// (TypeBvh8Result, spirvEmitterTrinityBvh.cpp:5-11), lanes outside EXEC get OpConstantNull
/// (EmitBvh8Intersect :488-505), and dword i is member i/4, component i%4 with dword 16 member 4
/// (EmitBvh8Extract :475-486). The node fetch and intersection are not emitted: every lane gets
/// the reference's result for a node it cannot fetch (origin and direction passed through, not an
/// instance; :369-376), and the module carries the BVH gap.
#[test]
fn bvh8_intersect_result_struct_exec_guard_and_extracts() {
    use psvi_shc_ir::{AccessFlags, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x6b8, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let bb = ir.add_block();
    let out = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 4, dwords: 4 }, AccessFlags::WRITE, false, false);
    let k = |ir: &mut IrProgram, x: u32| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(x));
    let descriptor = [k(&mut ir, 0xd0), k(&mut ir, 0xd1), k(&mut ir, 0xd2), k(&mut ir, 0xd3)];
    let base = [k(&mut ir, 0x1000), k(&mut ir, 0)];
    let extent = k(&mut ir, 0x4000_0000);
    let mask = k(&mut ir, 0xff);
    let origin = [k(&mut ir, 0x11), k(&mut ir, 0x12), k(&mut ir, 0x13)];
    let dir = [k(&mut ir, 0x21), k(&mut ir, 0x22), k(&mut ir, 0x23)];
    let node = k(&mut ir, 0x25);
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let sixteen = k(&mut ir, 16);
    let exec = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(tid, sixteen));
    let x = ir.emit(
        bb,
        IrType::Bvh8Result,
        Uniformity::Varying,
        IrOp::Bvh8IntersectRay { descriptor, base, extent, mask, origin, dir, node, exec },
    );
    let values: Vec<_> =
        [0u8, 9, 10, 16].iter().map(|&i| ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Bvh8Extract { result: x, index: i })).collect();
    let zero = k(&mut ir, 0);
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: out, dword_offset: zero, values });

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    verify_cfg(&m.spirv, "bvh8");
    run_spirv_val(&m.spirv, "bvh8");
    assert!(m.gaps.iter().any(|g| g.contains("BVH operation")), "{:?}", m.gaps);
    let is = insts(&m.spirv);
    let consts: std::collections::HashMap<u32, u32> = is.iter().filter(|(op, _)| *op == 43).map(|(_, a)| (a[1], a[2])).collect();
    // uvec4 (OpTypeVector of a 32-bit unsigned int, 4) and uint
    let uint = is.iter().find(|(op, a)| *op == 21 && a[1] == 32 && a[2] == 0).map(|(_, a)| a[0]).expect("uint");
    let uvec4 = is.iter().find(|(op, a)| *op == 23 && a[1] == uint && a[2] == 4).map(|(_, a)| a[0]).expect("uvec4");
    let result_ty = is
        .iter()
        .find(|(op, a)| *op == 30 && a[1..] == [uvec4, uvec4, uvec4, uvec4, uint])
        .map(|(_, a)| a[0])
        .expect("OpTypeStruct {uvec4, uvec4, uvec4, uvec4, uint}");
    assert!(is.iter().any(|(op, a)| *op == 46 && a[0] == result_ty), "OpConstantNull of the result for lanes outside EXEC");
    assert!(is.iter().any(|(op, a)| *op == 245 && a[0] == result_ty), "EXEC-guarded selection merges the result");
    // extracts: dword 0 -> (0, 0), 9 -> (2, 1), 10 -> (2, 2), 16 -> (4)
    let struct_values: std::collections::HashSet<u32> =
        is.iter().filter(|(op, a)| (*op == 245 || *op == 80) && a[0] == result_ty).map(|(_, a)| a[1]).collect();
    let mut paths: Vec<Vec<u32>> =
        is.iter().filter(|(op, a)| *op == 81 && struct_values.contains(&a[2])).map(|(_, a)| a[3..].to_vec()).collect();
    paths.sort();
    paths.dedup();
    for p in [vec![0, 0], vec![2, 1], vec![2, 2], vec![4]] {
        assert!(paths.contains(&p), "extract {p:?} of the result struct, have {paths:?}");
    }
    // the unfetched-node result: dwords 8, 9 ~0 then origin x, y; then origin z and the direction
    let lits = |a: &[u32]| a.iter().map(|id| consts.get(id).copied()).collect::<Vec<_>>();
    let groups: Vec<Vec<Option<u32>>> = is.iter().filter(|(op, a)| *op == 80 && a[0] == uvec4).map(|(_, a)| lits(&a[2..])).collect();
    assert!(groups.contains(&vec![Some(u32::MAX), Some(u32::MAX), Some(0x11), Some(0x12)]), "{groups:?}");
    assert!(groups.contains(&vec![Some(0x13), Some(0x21), Some(0x22), Some(0x23)]), "{groups:?}");
    // a triangle node (kind < 2) reports a miss (t = +inf, 1.0) in its triangle slots
    let values: std::collections::HashSet<u32> = consts.values().copied().collect();
    assert!(values.contains(&0x7f80_0000) && values.contains(&0x3f80_0000), "triangle miss constants");
}

/// A translated IMAGE_BVH8_INTERSECT_RAY walk loop (the op sits in the loop header, so its EXEC
/// selection opens the loop body) emits a structurally valid module under both layouts, with
/// only the BVH gap.
#[test]
fn bvh8_translated_walk_loop_emits() {
    // s_mov_b32 s[8:11]; v_mov_b32 v10..v20; L: image_bvh8_intersect_ray v[40:49], v[10:20], s[8:11];
    // v_mov_b32 v20, v40; v_cmp_ne_u32 vcc, -1, v40; s_cbranch_vccnz L
    let mut code: Vec<u32> = (0..4u32).flat_map(|i| [0xbe80_0300 | ((8 + i) << 16) | 0xff, 0xd0 + i]).collect();
    for i in 0..11u32 {
        code.extend([(0x3f << 25) | ((10 + i) << 17) | (1 << 9) | 255, 0x100 * (i + 1)]);
    }
    code.extend([(0x3c << 26) | ((0xe5 & 0x7f) << 18) | (1 << 15) | (0xf << 8) | (0xe5 >> 7), (2 << 16) | (40 << 8) | 10]);
    code.push((0x3f << 25) | (20 << 17) | (1 << 9) | (256 + 40));
    code.push((0x3e << 25) | (0xc5 << 17) | (40 << 9) | 0xc1);
    code.push(0xbf87_0000 | 0xfffb);
    code.push(S_ENDPGM);
    let decoded = decode_program(&code).unwrap();
    let ir = translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x6b9, ..TranslateConfig::default() }).unwrap();
    for p in [HostProfile::default(), HostProfile { layout: LayoutVersion::V1, ..HostProfile::default() }] {
        let m = emit_spirv(&ir, &p).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        verify_cfg(&m.spirv, "bvh8 loop");
        run_spirv_val(&m.spirv, "bvh8_loop");
        assert_eq!(m.gaps, vec!["BVH operation".to_string()]);
        // lowered as BVH8: the 5-member result struct {uvec4 x4, uint}
        assert!(insts(&m.spirv).iter().any(|(op, a)| *op == 30 && a.len() == 6), "BVH8 result struct");
    }
}

/// IMAGE_BVH_INTERSECT_RAY / IMAGE_BVH64_INTERSECT_RAY: the reference's intersection
/// (DefineBvhIntersect, spirvEmitterBvh.cpp:245-353) is emitted inline, with no BVH gap, under
/// both layouts: the node fetch through the device address of `base + (node >> 3) * 64`, the
/// validity tests (:293-306, three OpIsInf on the origin), the triangle test with every float
/// operation NoContraction (EmitBvhTriangle :69-73: 9 relative, 18 projected, 9 edge, 3
/// weighted, 5 numerator, 2 denominator = 46), the half-box decode (12 UnpackHalf2x16, :160-165),
/// four box slabs (8 FMin + 8 FMax, :202-205) and the EXEC selection with a zero result outside
/// it (EmitBvhIntersect :374-380).
#[test]
fn bvh_intersect_lowered_as_reference() {
    use psvi_shc_ir::{AccessFlags, DeviceAddressAccess, IrOp, IrProgram, IrType, ResourceSource, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x6b4, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, AccessFlags::WRITE, false, false);
    let descriptor = [0, 1, 2, 3].map(|i| ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(i)));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(4));
    let f = |ir: &mut IrProgram, x: f32| ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(x.to_bits()));
    let extent = f(&mut ir, 100.0);
    let origin = [f(&mut ir, 0.25), f(&mut ir, 0.5), f(&mut ir, -5.0)];
    let dir = [f(&mut ir, 0.0), f(&mut ir, 0.0), f(&mut ir, 1.0)];
    let inv = [f(&mut ir, f32::INFINITY), f(&mut ir, f32::INFINITY), f(&mut ir, 1.0)];
    let sixteen = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(16));
    let exec = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(tid, sixteen));
    let x = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BvhIntersectRay {
            descriptor,
            node_ptr_lo: tid,
            node_ptr_hi: hi,
            ray_extent: extent,
            ray_origin: origin,
            ray_dir: dir,
            ray_inv_dir: inv,
            exec,
        },
    );
    let values: Vec<_> = (0..4u8).map(|i| ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: x, index: i })).collect();
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: out, dword_offset: tid, values });
    for (tag, p) in [("v0", HostProfile::default()), ("v1", HostProfile { layout: LayoutVersion::V1, ..HostProfile::default() })] {
        let m = emit_spirv(&ir, &p).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        verify_cfg(&m.spirv, tag);
        run_spirv_val(&m.spirv, &format!("bvh4_{tag}"));
        assert!(!m.gaps.iter().any(|g| g.contains("BVH")), "{tag}: {:?}", m.gaps);
        let is = insts(&m.spirv);
        let count = |opc: u32| is.iter().filter(|(op, _)| *op == opc).count();
        let glsl = |inst: u32| is.iter().filter(|(op, a)| *op == 12 && a[3] == inst).count();
        assert_eq!(is.iter().filter(|(op, a)| *op == 71 && a[1] == 42).count(), 46, "{tag}: NoContraction decorations");
        assert_eq!(count(157), 3, "{tag}: OpIsInf on the origin");
        assert_eq!(count(156), 3 * 3 + 1 + 1, "{tag}: OpIsNan: extent, origin/dir/inverse, numerator");
        assert_eq!(glsl(62), 12, "{tag}: UnpackHalf2x16");
        assert_eq!(glsl(37), 8, "{tag}: FMin");
        assert_eq!(glsl(40), 8, "{tag}: FMax");
        assert_eq!(count(57), 0, "{tag}: no OpFunctionCall");
        // node dword loads through device addresses: 9 vertex + 1 flag dwords, 12 half + 24
        // full bound dwords, 4 child indices
        assert_eq!(count(120), 50, "{tag}: OpConvertUToPtr");
        let consts: std::collections::HashSet<u32> = is.iter().filter(|(op, _)| *op == 43).map(|(_, a)| a[2]).collect();
        for c in [0x7f80_0000, 0x3f80_0000, 0x0100_0000, 0x8000_0000, u32::MAX] {
            assert!(consts.contains(&c), "{tag}: constant {c:#x}");
        }
        // 2^48 as a 64-bit constant (:300)
        assert!(is.iter().any(|(op, a)| *op == 43 && a.len() == 4 && a[2] == 0 && a[3] == 0x1_0000), "{tag}: 2^48");
        // lanes outside EXEC: OpConstantNull uvec4 into the result phi
        let uint = is.iter().find(|(op, a)| *op == 21 && a[1] == 32 && a[2] == 0).map(|(_, a)| a[0]).unwrap();
        let uvec4 = is.iter().find(|(op, a)| *op == 23 && a[1] == uint && a[2] == 4).map(|(_, a)| a[0]).unwrap();
        let null = is.iter().find(|(op, a)| *op == 46 && a[0] == uvec4).map(|(_, a)| a[1]).expect("null uvec4");
        assert!(is.iter().any(|(op, a)| *op == 245 && a[0] == uvec4 && a[2..].chunks(2).any(|p| p[0] == null)), "{tag}: EXEC phi");
    }
}

/// A translated IMAGE_BVH_INTERSECT_RAY walk loop (op 0xe6 in the loop header; the intersection's
/// selections open the loop body) emits a valid module under both layouts with no gap.
#[test]
fn bvh_intersect_translated_walk_loop_emits() {
    // s_mov_b32 s[8:11]; v_mov_b32 v10..v20; L: image_bvh_intersect_ray v[40:43], v[10:20], s[8:11];
    // v_mov_b32 v10, v40; v_cmp_ne_u32 vcc, -1, v40; s_cbranch_vccnz L
    let tsharp = [0x1000u32, 0, 0x100, 8 << 28];
    let mut code: Vec<u32> = (0..4u32).flat_map(|i| [0xbe80_0300 | ((8 + i) << 16) | 0xff, tsharp[i as usize]]).collect();
    for i in 0..11u32 {
        code.extend([(0x3f << 25) | ((10 + i) << 17) | (1 << 9) | 255, 0x100 * (i + 1)]);
    }
    code.extend([(0x3c << 26) | ((0xe6 & 0x7f) << 18) | (1 << 15) | (0xf << 8) | (0xe6 >> 7), (2 << 16) | (40 << 8) | 10]);
    code.push((0x3f << 25) | (10 << 17) | (1 << 9) | (256 + 40));
    code.push((0x3e << 25) | (0xc5 << 17) | (40 << 9) | 0xc1);
    code.push(0xbf87_0000 | 0xfffb);
    code.push(S_ENDPGM);
    let decoded = decode_program(&code).unwrap();
    let ir = translate_program(&decoded, &TranslateConfig { stage: Stage::Compute, shader_hash: 0x6b5, ..TranslateConfig::default() }).unwrap();
    for p in [HostProfile::default(), HostProfile { layout: LayoutVersion::V1, ..HostProfile::default() }] {
        let m = emit_spirv(&ir, &p).unwrap();
        verify_spirv_structure(&m.spirv).unwrap();
        verify_cfg(&m.spirv, "bvh4 loop");
        run_spirv_val(&m.spirv, "bvh4_loop");
        assert!(m.gaps.is_empty(), "{:?}", m.gaps);
        assert_eq!(insts(&m.spirv).iter().filter(|(op, a)| *op == 71 && a[1] == 42).count(), 46);
    }
}

/// A module with the 4-wide intersect and the DS BVH stack op keeps the gap for the stack op.
#[test]
fn bvh_stack_op_keeps_its_gap() {
    use psvi_shc_ir::{DeviceAddressAccess, IrOp, IrProgram, IrType, Uniformity};
    let mut ir = IrProgram::new(Stage::Compute, 0x6b6, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    ir.resources.uses_shared_memory = true;
    let bb = ir.add_block();
    let z = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let t = ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
    ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BvhIntersectRay {
            descriptor: [z; 4],
            node_ptr_lo: z,
            node_ptr_hi: z,
            ray_extent: z,
            ray_origin: [z; 3],
            ray_dir: [z; 3],
            ray_inv_dir: [z; 3],
            exec: t,
        },
    );
    ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::DsBvhStackPushPop { addr: z, data0: z, data1: z, offset: 0 });
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    assert_eq!(m.gaps, vec!["BVH operation".to_string()]);
}
