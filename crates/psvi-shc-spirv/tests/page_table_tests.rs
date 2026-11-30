// GPL-2.0-only. Inline + wave-hoisted V0 BDA page-table lookup tests (`psvi-shc-spirv`).
//
// Reference (KytyPS5 C++ translator, GPL-2.0):
// - Page-table constants: `src/graphics/shader_capi/bufferCacheLayout.h:20-36`,
//   `src/graphics/host_gpu/renderer/cache/bufferCache.h:42-60`,
//   `src/graphics/shader/recompiler/ir/ShaderIR.h:47,397`.
// - Descriptor bindings: `spirvEmitterModule.cpp:285-289, 396-404`
//   (kind 53 = bda_pagetable u64[] NonWritable/Restrict, kind 54 = fault_buffer u32[]).
// - Lookup & fault semantics: `spirvEmitterMemory.cpp:208-219` (RecordBdaFault),
//   `:241-310` (LoadBdaDword / LoadBda), `:1251-1305` (RecordBdaWrite / StoreBdaDword),
//   `:1877-1939` (DefineGetBdaPointer).

use psvi_shc_ir::{
    AccessFlags, DeviceAddressAccess, HostProfile, IrOp, IrProgram, IrTerminator, IrType,
    LayoutVersion, ResourceSource, Stage, Uniformity,
};
use psvi_shc_spirv::{KIND_BDA_PAGETABLE, emit_spirv, verify_spirv_structure};
use std::collections::HashMap;

const KIND_FAULT_BUFFER: u32 = 54;

// Reference BufferCacheLayout constants (bufferCacheLayout.h:20-36)
const LOWER_ADDRESS_SIZE: u64 = 1u64 << 40;
const EXTENDED_MEMORY_BASE: u64 = 0x0800_0000_0000;
const EXTENDED_MEMORY_SIZE: u64 = 512u64 << 30;
const EXTENDED_FOLD: u64 = EXTENDED_MEMORY_BASE - LOWER_ADDRESS_SIZE;
const CACHING_PAGE_BITS: u32 = 14;
const CACHING_PAGE_MASK: u64 = (1u64 << CACHING_PAGE_BITS) - 1;
const CACHING_NUM_PAGES: u64 = (LOWER_ADDRESS_SIZE + EXTENDED_MEMORY_SIZE) >> CACHING_PAGE_BITS;
const HEAP_ROW_BITS: u64 = 1u64 << 24;
const FAULT_BITMAP_BYTES: u64 = (CACHING_NUM_PAGES + HEAP_ROW_BITS) / 8;
const IMAGE_ATOMIC_LOCK_WORDS: u64 = 4096;
const WRITE_BITMAP_OFFSET: u64 =
    (FAULT_BITMAP_BYTES + IMAGE_ATOMIC_LOCK_WORDS * 4 + 255) & !255;
const WRITE_BITMAP_DWORD_OFFSET: u32 = (WRITE_BITMAP_OFFSET / 4) as u32;

// SPIR-V opcodes
const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_LOGICAL_NOT: u32 = 168;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_GREATER_THAN: u32 = 172;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_U_LESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_NOT: u32 = 200;
const OP_BIT_FIELD_S_EXTRACT: u32 = 202;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_ATOMIC_OR: u32 = 241;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_GROUP_NON_UNIFORM_ELECT: u32 = 333;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;

fn parse_insts(w: &[u32]) -> Vec<(u32, Vec<u32>)> {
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

fn spirv_val(words: &[u32], tag: &str) {
    let Ok(out) = std::process::Command::new("spirv-val").arg("--version").output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("psvi-shc-pt-{tag}-{}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        r.status.success(),
        "spirv-val ({tag}): {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

fn find_var_at_binding(ins: &[(u32, Vec<u32>)], set: u32, binding: u32) -> Option<u32> {
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    for (op, a) in ins {
        if *op == OP_DECORATE && a.len() >= 3 {
            if a[1] == 34 {
                sets.insert(a[0], a[2]);
            } else if a[1] == 33 {
                bindings.insert(a[0], a[2]);
            }
        }
    }
    for (op, a) in ins {
        if *op == OP_VARIABLE && a.len() >= 3 {
            let id = a[1];
            if sets.get(&id) == Some(&set) && bindings.get(&id) == Some(&binding) {
                return Some(id);
            }
        }
    }
    None
}

fn u64_constants(ins: &[(u32, Vec<u32>)]) -> Vec<u64> {
    let int64_types: Vec<u32> = ins
        .iter()
        .filter(|(op, a)| *op == OP_TYPE_INT && a.len() == 3 && a[1] == 64)
        .map(|(_, a)| a[0])
        .collect();
    ins.iter()
        .filter(|(op, a)| *op == OP_CONSTANT && a.len() == 4 && int64_types.contains(&a[0]))
        .map(|(_, a)| u64::from(a[2]) | (u64::from(a[3]) << 32))
        .collect()
}

fn u32_constants(ins: &[(u32, Vec<u32>)]) -> Vec<u32> {
    let int32_types: Vec<u32> = ins
        .iter()
        .filter(|(op, a)| *op == OP_TYPE_INT && a.len() == 3 && a[1] == 32)
        .map(|(_, a)| a[0])
        .collect();
    ins.iter()
        .filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3 && int32_types.contains(&a[0]))
        .map(|(_, a)| a[2])
        .collect()
}

fn has_decoration(ins: &[(u32, Vec<u32>)], target: u32, deco: u32) -> bool {
    ins.iter()
        .any(|(op, a)| *op == OP_DECORATE && a.len() >= 2 && a[0] == target && a[1] == deco)
}

/// Varying device-address load under Layout v0 lowers inline through `bda_pagetable` (binding 53)
/// and `fault_buffer` (binding 54) with ZERO `OpFunctionCall`s and no wave-uniform broadcast.
#[test]
fn v0_bda_varying_load_inlines_page_table_without_function_call() {
    let mut ir = IrProgram::new(Stage::Compute, 0x701, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let base_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let base_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let byte_off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, two));
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_lo, byte_off));
    let val = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoad {
            addr_lo,
            addr_hi: base_hi,
            byte_offset: 0,
            count: 1,
        },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_varying");
    assert_eq!(m.layout_version, LayoutVersion::V0);
    assert_eq!(m.descriptor_counts[KIND_BDA_PAGETABLE as usize], 1);
    assert_ne!(m.descriptor_mask & (1u64 << KIND_BDA_PAGETABLE), 0);
    assert_eq!(m.descriptor_counts[KIND_FAULT_BUFFER as usize], 1);
    assert_ne!(m.descriptor_mask & (1u64 << KIND_FAULT_BUFFER), 0);
    assert!(
        !m.gaps.iter().any(|g| g.contains("page-table")),
        "V0 BDA should no longer report page-table gap: {:?}",
        m.gaps
    );

    let ins = parse_insts(&m.spirv);
    // Zero OpFunctionCall, single OpFunction (main): page-table lookup is completely inline
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(),
        0,
        "must not emit OpFunctionCall for page-table lookup"
    );
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1,
        "must only have main function (no get_bda_pointer helper)"
    );
    // PhysicalStorageBuffer64 memory model + Int64 + PhysicalStorageBufferAddresses
    assert!(ins.iter().any(|(op, a)| *op == OP_MEMORY_MODEL && a.as_slice() == [5348, 1]));
    let caps: Vec<u32> = ins.iter().filter(|(op, _)| *op == OP_CAPABILITY).map(|(_, a)| a[0]).collect();
    assert!(caps.contains(&11) && caps.contains(&5347), "Int64 + PhysicalStorageBufferAddresses: {caps:?}");

    // Both bda_pagetable (binding 53, NonWritable + Restrict) and fault_buffer (binding 54) declared
    let pt_var = find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE)
        .expect("bda_pagetable variable at set 0 binding 53");
    assert!(has_decoration(&ins, pt_var, 24), "bda_pagetable NonWritable");
    assert!(has_decoration(&ins, pt_var, 19), "bda_pagetable Restrict");
    let fb_var = find_var_at_binding(&ins, 0, KIND_FAULT_BUFFER)
        .expect("fault_buffer variable at set 0 binding 54");
    assert!(!has_decoration(&ins, fb_var, 24), "fault_buffer must be writable");

    // Reference geometry constants (bufferCacheLayout.h:20-27)
    let c64 = u64_constants(&ins);
    assert!(c64.contains(&EXTENDED_MEMORY_BASE), "missing EXTENDED_MEMORY_BASE: {c64:?}");
    assert!(c64.contains(&EXTENDED_FOLD), "missing EXTENDED_FOLD: {c64:?}");
    assert!(c64.contains(&CACHING_NUM_PAGES), "missing CACHING_NUM_PAGES: {c64:?}");
    assert!(c64.contains(&CACHING_PAGE_MASK), "missing CACHING_PAGE_MASK: {c64:?}");
    assert!(u32_constants(&ins).contains(&CACHING_PAGE_BITS), "missing CACHING_PAGE_BITS");

    // Inline access chain into bda_pagetable, atomic OR into fault_buffer, ConvertUToPtr for PSB load
    assert!(ins.iter().any(|(op, a)| *op == OP_ACCESS_CHAIN && a.get(2) == Some(&pt_var)));
    assert!(ins.iter().any(|(op, a)| *op == OP_ACCESS_CHAIN && a.get(2) == Some(&fb_var)));
    assert!(ins.iter().any(|(op, _)| *op == OP_ATOMIC_OR), "fault bitmap OpAtomicOr");
    assert!(ins.iter().any(|(op, _)| *op == OP_CONVERT_U_TO_PTR), "PSB OpConvertUToPtr");

    // Varying address must NOT use subgroup elect/broadcast
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ELECT).count(),
        0,
        "varying address must not hoist with OpGroupNonUniformElect"
    );
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST).count(),
        0,
        "varying address must not hoist with OpGroupNonUniformBroadcastFirst"
    );
}

/// Wave-uniform device-address lookup under V0 hoists the page-table load to one active lane
/// per wave via `OpGroupNonUniformElect` + `OpGroupNonUniformBroadcastFirst`.
#[test]
fn v0_bda_wave_uniform_lookup_uses_elect_and_broadcast_first() {
    let mut ir = IrProgram::new(Stage::Compute, 0x702, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let addr_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let val = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::DeviceAddrLoad {
            addr_lo,
            addr_hi,
            byte_offset: 0,
            count: 1,
        },
    );
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_uniform");
    let ins = parse_insts(&m.spirv);

    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    let caps: Vec<u32> = ins.iter().filter(|(op, _)| *op == OP_CAPABILITY).map(|(_, a)| a[0]).collect();
    assert!(caps.contains(&61), "GroupNonUniform capability for Elect");
    assert!(caps.contains(&64), "GroupNonUniformBallot capability for BroadcastFirst");
    assert!(
        ins.iter().any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ELECT),
        "wave-uniform lookup must guard page-table load with OpGroupNonUniformElect"
    );
    assert!(
        ins.iter().any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST),
        "wave-uniform lookup must broadcast page entry with OpGroupNonUniformBroadcastFirst"
    );
    // The entry is broadcast as uvec2: a 64-bit subgroup op needs shaderSubgroupExtendedTypes
    // (VUID-RuntimeSpirv-None-06275), which not every device enables.
    let int64_types: Vec<u32> =
        ins.iter().filter(|(op, a)| *op == 21 && a.get(1) == Some(&64)).map(|(_, a)| a[0]).collect();
    assert!(
        ins.iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST)
            .all(|(_, a)| !int64_types.contains(&a[0])),
        "no OpGroupNonUniformBroadcastFirst on a 64-bit integer"
    );
}

/// Loop-invariant wave-uniform BDA lookup is hoisted out of the loop into the dominating
/// preheader block, while fault recording stays inside the loop (so a 0-iteration loop never
/// records a spurious fault). Repeated lookups of the same address reuse the hoisted entry.
#[test]
fn v0_bda_loop_invariant_uniform_address_hoists_lookup_out_of_loop() {
    let mut ir = IrProgram::new(Stage::Compute, 0x703, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let b0 = ir.add_block(); // preheader
    let b1 = ir.add_block(); // loop header
    let b2 = ir.add_block(); // loop body
    let b3 = ir.add_block(); // loop continue
    let b4 = ir.add_block(); // merge / exit

    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let addr_lo = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let addr_hi = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let limit = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
    let zero = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    ir.blocks[b0.0 as usize].terminator = IrTerminator::Branch(b1);

    // Loop header
    ir.blocks[b1.0 as usize].is_loop_header = true;
    ir.blocks[b1.0 as usize].continue_bb = Some(b3);
    ir.blocks[b1.0 as usize].merge_bb = Some(b4);
    let idx_phi = ir.emit(
        b1,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::Phi { incoming: vec![(b0, zero)] },
    );
    let acc_phi = ir.emit(
        b1,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::Phi { incoming: vec![(b0, zero)] },
    );
    let cond = ir.emit(b1, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(idx_phi, limit));
    ir.blocks[b1.0 as usize].terminator = IrTerminator::CondBranch {
        cond,
        true_bb: b2,
        false_bb: b4,
        merge_bb: Some(b4),
    };

    // Loop body: two loads from the same loop-invariant wave-uniform address
    let v1 = ir.emit(
        b2,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 0, count: 1 },
    );
    let v2 = ir.emit(
        b2,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 0, count: 1 },
    );
    let sum1 = ir.emit(b2, IrType::U32, Uniformity::Uniform, IrOp::IAdd(acc_phi, v1));
    let sum2 = ir.emit(b2, IrType::U32, Uniformity::Uniform, IrOp::IAdd(sum1, v2));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::Branch(b3);

    // Loop continue
    let next_idx = ir.emit(b3, IrType::U32, Uniformity::Uniform, IrOp::IAdd(idx_phi, one));
    ir.blocks[b3.0 as usize].terminator = IrTerminator::Branch(b1);

    // Patch back-edge operands on the loop phis
    for inst in &mut ir.blocks[b1.0 as usize].insts {
        if inst.id == idx_phi {
            inst.op = IrOp::Phi { incoming: vec![(b0, zero), (b3, next_idx)] };
        } else if inst.id == acc_phi {
            inst.op = IrOp::Phi { incoming: vec![(b0, zero), (b3, sum2)] };
        }
    }

    // Merge block stores accumulated sum
    ir.emit(
        b4,
        IrType::Void,
        Uniformity::Uniform,
        IrOp::BufferStore { buffer: out_buf, dword_offset: zero, values: vec![acc_phi] },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_loop_hoist");
    let ins = parse_insts(&m.spirv);

    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    let pt_var = find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).expect("bda_pagetable var");

    // Locate the first OpLoopMerge: every bda_pagetable access chain must appear BEFORE it
    // (hoisted into the preheader), and there must be exactly 1 page-table lookup total.
    let loop_merge_pos = ins
        .iter()
        .position(|(op, _)| *op == OP_LOOP_MERGE)
        .expect("loop merge");
    let pt_access_positions: Vec<usize> = ins
        .iter()
        .enumerate()
        .filter(|(_, (op, a))| *op == OP_ACCESS_CHAIN && a.get(2) == Some(&pt_var))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        pt_access_positions.len(),
        1,
        "loop-invariant repeated lookup should emit exactly 1 page-table access, got {pt_access_positions:?}"
    );
    assert!(
        pt_access_positions[0] < loop_merge_pos,
        "page-table access at {} must be hoisted before OpLoopMerge at {}",
        pt_access_positions[0],
        loop_merge_pos
    );
    // Fault recording must stay inside the loop (after OpLoopMerge) so 0 iterations never faults
    let fault_positions: Vec<usize> = ins
        .iter()
        .enumerate()
        .filter(|(_, (op, _))| *op == OP_ATOMIC_OR)
        .map(|(i, _)| i)
        .collect();
    assert!(!fault_positions.is_empty(), "expected fault OpAtomicOr");
    assert!(
        fault_positions.iter().all(|&p| p > loop_merge_pos),
        "fault recording must stay inside loop (after {loop_merge_pos}), got {fault_positions:?}"
    );

    // Execute the hoisted loop shader across 32 lanes:
    // (a) limit = 0 on an UNMAPPED page: must return 0 and record ZERO fault bits!
    let ps = m.push_data_start_dword as usize;
    {
        let guest_addr = 0x0000_0000_0004_0000u64; // page 16 (unmapped)
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        push[ps + 2] = 0; // limit = 0 iterations
        push[ps + 3] = 0; // buf_off
        push[ps + 4] = 256; // buf_size
        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m.spirv, 32, &mut env);
        assert_eq!(env.out_buf.get(&0).copied(), Some(0));
        assert!(
            env.fault_buf.values().all(|&v| v == 0),
            "0-iteration loop must not record spurious fault: {:?}",
            env.fault_buf
        );
    }
    // (b) limit = 3 on a MAPPED page: 2 loads per iteration * 3 iterations = 6 * val
    {
        let guest_addr = 0x0000_0000_0004_0010u64; // page 16, off 16
        let page = ref_page_index(guest_addr).unwrap();
        let host_base = 0x5000_0000_0000u64;
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        push[ps + 2] = 3; // limit = 3 iterations
        push[ps + 3] = 0;
        push[ps + 4] = 256;
        let mut env = SimEnv {
            push,
            page_table: HashMap::from([(page, host_base)]),
            fault_buf: HashMap::new(),
            host_mem: HashMap::from([(host_base + 16, 7)]),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m.spirv, 32, &mut env);
        assert_eq!(env.out_buf.get(&0).copied(), Some(42));
        assert!(env.fault_buf.values().all(|&v| v == 0));
    }
    // (c) limit = 2 on an UNMAPPED page: must return 0 AND set the exact fault bit
    {
        let guest_addr = 0x0000_0000_0004_4000u64; // page 17 (unmapped)
        let page = ref_page_index(guest_addr).unwrap();
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        push[ps + 2] = 2; // limit = 2 iterations
        push[ps + 3] = 0;
        push[ps + 4] = 256;
        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m.spirv, 32, &mut env);
        assert_eq!(env.out_buf.get(&0).copied(), Some(0));
        let bit = 1u32 << (page & 31);
        assert_eq!(env.fault_buf.get(&(page >> 5)).copied().unwrap_or(0) & bit, bit);
    }
}

/// In fragment (pixel) shaders, lane 0 of a quad may be a helper invocation whose atomics are
/// discarded by hardware: wave-uniform lookup still hoists the read-only `bda_pagetable` load
/// with a single `OpGroupNonUniformElect` + `OpGroupNonUniformBroadcastFirst`, while fault
/// recording runs without a second `Elect` guard.
#[test]
fn v0_bda_fragment_uniform_fault_not_gated_by_elect() {
    let mut ir = IrProgram::new(Stage::Pixel, 0x707, 64);
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let v = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: 0, count: 1 },
    );
    let vf = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::BitcastU32ToF32(v));
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::ExportColor { target: 0, values: [vf, vf, vf, vf], en: 0xf, compr: false },
    );
    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_fragment_uniform");
    let ins = parse_insts(&m.spirv);
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    // Exactly 1 Elect (for the page-table load) and 1 BroadcastFirst; no second Elect on fault
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ELECT).count(), 1);
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST).count(), 1);
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_ATOMIC_OR).count(), 1);
}

/// V0 stores (`DeviceAddrStore`, `DeviceAddrStoreSubword`) and subword loads
/// (`DeviceAddrLoadSubword`) lower inline through the page table, record the write bitmap
/// (`WRITE_BITMAP_DWORD_OFFSET`), and keep null/unmapped guards.
#[test]
fn v0_bda_store_and_subword_record_write_bitmap() {
    let mut ir = IrProgram::new(Stage::Compute, 0x704, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadWrite;
    let bb = ir.add_block();
    let lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let v_u8 = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoadSubword {
            addr_lo: lo,
            addr_hi: hi,
            byte_offset: 0,
            bits: 8,
            sign_extend: false,
        },
    );
    let v_s16 = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoadSubword {
            addr_lo: lo,
            addr_hi: hi,
            byte_offset: 4,
            bits: 16,
            sign_extend: true,
        },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::DeviceAddrStore {
            addr_lo: lo,
            addr_hi: hi,
            byte_offset: 8,
            values: vec![v_u8, v_s16],
        },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::DeviceAddrStoreSubword {
            addr_lo: lo,
            addr_hi: hi,
            byte_offset: 16,
            bits: 8,
            value: v_u8,
        },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_store_subword");
    assert!(!m.gaps.iter().any(|g| g.contains("page-table")), "{:?}", m.gaps);

    let ins = parse_insts(&m.spirv);
    assert!(find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).is_some(), "must lower via page table");
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    assert!(
        u32_constants(&ins).contains(&WRITE_BITMAP_DWORD_OFFSET),
        "RecordBdaWrite must reference WRITE_BITMAP_DWORD_OFFSET ({WRITE_BITMAP_DWORD_OFFSET:#x})"
    );
    assert!(ins.iter().any(|(op, _)| *op == OP_ATOMIC_LOAD), "RecordBdaWrite pre-check OpAtomicLoad");
    assert!(ins.iter().any(|(op, _)| *op == OP_ATOMIC_OR), "fault/write bitmap OpAtomicOr");
    assert!(ins.iter().any(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE), "subword store CAS");
    assert!(ins.iter().any(|(op, _)| *op == OP_MEMORY_BARRIER), "subword store barrier");
    assert!(ins.iter().any(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT), "u8 load extract");
    assert!(ins.iter().any(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT), "s16 load extract");
}

/// BVH traversal programs under V0 use inline page-table lookups and read `0xffff_ffff` (~0u)
/// for unmapped pages (LoadBdaDword, spirvEmitterMemory.cpp:246-249).
#[test]
fn v0_bda_bvh_uses_inline_page_table_and_all_ones_missing() {
    let mut ir = IrProgram::new(Stage::Compute, 0x705, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let zf = ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
    let t = ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
    let bvh = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BvhIntersectRay {
            descriptor: [lo, hi, lo, hi],
            exec: t,
            node_ptr_lo: lo,
            node_ptr_hi: hi,
            ray_extent: zf,
            ray_origin: [zf, zf, zf],
            ray_dir: [zf, zf, zf],
            ray_inv_dir: [zf, zf, zf],
        },
    );
    let c0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: bvh, index: 0 });
    let zero = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: zero, values: vec![c0] },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_bvh");
    let ins = parse_insts(&m.spirv);
    assert!(find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).is_some(), "must lower via page table");
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    assert!(find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).is_some());
    assert!(ins.iter().any(|(op, _)| *op == OP_CONVERT_U_TO_PTR), "BVH node fetch via inline page table");
    assert!(u32_constants(&ins).contains(&u32::MAX), "missing BVH page returns ~0u");
}

/// Soundness: a Phi at the merge of a divergent branch is varying even if every incoming operand
/// is a constant and the IR mistakenly marks the Phi as Uniform. The emitter must NOT hoist it
/// with `OpGroupNonUniformElect` / `OpGroupNonUniformBroadcastFirst`.
#[test]
fn v0_bda_divergent_phi_address_is_not_wave_hoisted() {
    let mut ir = IrProgram::new(Stage::Compute, 0x706, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let b0 = ir.add_block();
    let b1 = ir.add_block();
    let b2 = ir.add_block();
    let b3 = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let tid = ir.emit(b0, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let sixteen = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(16));
    let hi = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let cond = ir.emit(b0, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(tid, sixteen));
    ir.blocks[b0.0 as usize].terminator = IrTerminator::CondBranch {
        cond,
        true_bb: b1,
        false_bb: b2,
        merge_bb: Some(b3),
    };
    let a1 = ir.emit(b1, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0x1000));
    ir.blocks[b1.0 as usize].terminator = IrTerminator::Branch(b3);
    let a2 = ir.emit(b2, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0x2000));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::Branch(b3);
    // Deliberately mark the divergent Phi as Uniform to test emitter soundness
    let phi_lo = ir.emit(
        b3,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::Phi { incoming: vec![(b1, a1), (b2, a2)] },
    );
    let val = ir.emit(
        b3,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoad { addr_lo: phi_lo, addr_hi: hi, byte_offset: 0, count: 1 },
    );
    ir.emit(
        b3,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );

    let m = emit_spirv(&ir, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m.spirv).unwrap();
    spirv_val(&m.spirv, "v0_bda_divergent_phi");
    let ins = parse_insts(&m.spirv);
    assert!(find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).is_some(), "must lower via page table");
    assert_eq!(ins.iter().filter(|(op, _)| *op == OP_FUNCTION_CALL).count(), 0);
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ELECT).count(),
        0,
        "divergent Phi address must NOT be hoisted per wave"
    );
    assert_eq!(
        ins.iter().filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST).count(),
        0,
        "divergent Phi address must NOT broadcast lane 0's page"
    );
}

// ---------------------------------------------------------------------------
// Wave-level SPIR-V semantics evaluator for exact behavioral verification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum SVal {
    Bool(bool),
    U32(u32),
    U64(u64),
    Ptr(Ptr),
}

#[derive(Clone, Copy, Debug)]
enum Ptr {
    Push(u32),
    OutBuf(u32),
    PageTable(u32),
    FaultBuf(u32),
    Psb(u64),
    BuiltinTid,
}

impl SVal {
    fn as_bool(self) -> bool {
        match self {
            SVal::Bool(b) => b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
    fn as_u32(self) -> u32 {
        match self {
            SVal::U32(x) => x,
            other => panic!("expected U32, got {other:?}"),
        }
    }
    fn as_u64(self) -> u64 {
        match self {
            SVal::U64(x) => x,
            other => panic!("expected U64, got {other:?}"),
        }
    }
    fn as_ptr(self) -> Ptr {
        match self {
            SVal::Ptr(p) => p,
            other => panic!("expected Ptr, got {other:?}"),
        }
    }
}

struct SimEnv {
    push: Vec<u32>,
    page_table: HashMap<u32, u64>,
    fault_buf: HashMap<u32, u32>,
    host_mem: HashMap<u64, u32>,
    out_buf: HashMap<u32, u32>,
}

/// Executes a single-function compute SPIR-V module across `lanes` invocations in lockstep
/// (supporting structured branches, loops, subgroup Elect/BroadcastFirst, page table, fault
/// buffer, PSB loads/stores, and output buffer stores).
fn run_wave_spirv(words: &[u32], lanes: usize, env: &mut SimEnv) {
    let ins = parse_insts(words);
    let mut ty_int_bits: HashMap<u32, u32> = HashMap::new();
    let mut consts: HashMap<u32, SVal> = HashMap::new();
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut builtins: HashMap<u32, u32> = HashMap::new();
    let mut var_kind: HashMap<u32, u32> = HashMap::new(); // id -> storage class

    for (op, a) in &ins {
        match *op {
            OP_TYPE_INT => {
                ty_int_bits.insert(a[0], a[1]);
            }
            OP_DECORATE if a.len() >= 3 => match a[1] {
                34 => {
                    sets.insert(a[0], a[2]);
                }
                33 => {
                    bindings.insert(a[0], a[2]);
                }
                11 => {
                    builtins.insert(a[0], a[2]);
                }
                _ => {}
            },
            OP_CONSTANT_TRUE => {
                consts.insert(a[1], SVal::Bool(true));
            }
            OP_CONSTANT_FALSE => {
                consts.insert(a[1], SVal::Bool(false));
            }
            OP_CONSTANT => {
                let ty = a[0];
                if ty_int_bits.get(&ty) == Some(&64) {
                    let v = u64::from(a[2]) | (u64::from(a[3]) << 32);
                    consts.insert(a[1], SVal::U64(v));
                } else {
                    consts.insert(a[1], SVal::U32(a[2]));
                }
            }
            OP_VARIABLE => {
                var_kind.insert(a[1], a[2]);
            }
            _ => {}
        }
    }

    let pt_var = find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE);
    let fb_var = find_var_at_binding(&ins, 0, KIND_FAULT_BUFFER);
    let out_var = find_var_at_binding(&ins, 0, 0);
    let push_var = var_kind.iter().find(|(_, sc)| **sc == 9).map(|(id, _)| *id);
    let tid_var = builtins.iter().find(|(_, bi)| **bi == 27 || **bi == 29).map(|(id, _)| *id);

    // Split function body into basic blocks indexed by label id
    let fn_start = ins.iter().position(|(op, _)| *op == OP_FUNCTION).unwrap();
    let fn_end = ins.iter().position(|(op, _)| *op == OP_FUNCTION_END).unwrap();
    let mut blocks: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut cur_lbl = 0u32;
    let mut entry_lbl = 0u32;
    for (op, a) in &ins[fn_start + 1..fn_end] {
        if *op == OP_LABEL {
            cur_lbl = a[0];
            if entry_lbl == 0 {
                entry_lbl = cur_lbl;
            }
            blocks.insert(cur_lbl, Vec::new());
        } else if cur_lbl != 0 {
            blocks.get_mut(&cur_lbl).unwrap().push((*op, a.clone()));
        }
    }

    // Per-lane state; execute lanes using structured reconvergence stack so subgroup ops see
    // the exact active mask at every block!
    let mut vals: Vec<HashMap<u32, SVal>> = vec![consts.clone(); lanes];
    let mut prev_block: Vec<u32> = vec![0; lanes];
    let mut cur_block: Vec<u32> = vec![entry_lbl; lanes];
    let mut active: Vec<bool> = vec![true; lanes];

    // Map label -> topological index (order in SPIR-V) so we always advance the earliest block
    // first, which guarantees reconvergence at every structured merge point!
    let mut lbl_order: HashMap<u32, usize> = HashMap::new();
    for (idx, (op, a)) in ins[fn_start + 1..fn_end].iter().enumerate() {
        if *op == OP_LABEL {
            lbl_order.insert(a[0], idx);
        }
    }

    let mut steps = 0usize;
    while active.iter().any(|&a| a) {
        steps += 1;
        assert!(steps < 10_000, "SPIR-V simulation exceeded step limit");
        // Pick the active block with the smallest topological index (ensures reconvergence).
        let target_lbl = (0..lanes)
            .filter(|&l| active[l])
            .min_by_key(|&l| lbl_order[&cur_block[l]])
            .map(|l| cur_block[l])
            .unwrap();
        let group: Vec<usize> = (0..lanes)
            .filter(|&l| active[l] && cur_block[l] == target_lbl)
            .collect();

        let body = &blocks[&target_lbl];
        // Evaluate Phis first (snapshot previous values)
        let mut phi_updates: Vec<(usize, u32, SVal)> = Vec::new();
        for (op, a) in body {
            if *op != OP_PHI {
                break;
            }
            let res_id = a[1];
            for &l in &group {
                let pb = prev_block[l];
                let mut chosen = None;
                let mut k = 2;
                while k + 1 < a.len() {
                    if a[k + 1] == pb {
                        chosen = Some(vals[l][&a[k]]);
                        break;
                    }
                    k += 2;
                }
                phi_updates.push((l, res_id, chosen.expect("phi predecessor match")));
            }
        }
        for (l, id, v) in phi_updates {
            vals[l].insert(id, v);
        }

        for (op, a) in body {
            match *op {
                OP_PHI | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_MEMORY_BARRIER => {}
                OP_GROUP_NON_UNIFORM_ELECT => {
                    let first = *group.iter().min().unwrap();
                    for &l in &group {
                        vals[l].insert(a[1], SVal::Bool(l == first));
                    }
                }
                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                    let first = *group.iter().min().unwrap();
                    let broadcast_val = vals[first][&a[3]];
                    for &l in &group {
                        vals[l].insert(a[1], broadcast_val);
                    }
                }
                OP_ACCESS_CHAIN => {
                    let res = a[1];
                    let base = a[2];
                    for &l in &group {
                        let ptr = if Some(base) == push_var {
                            let idx = vals[l][&a[4]].as_u32();
                            Ptr::Push(idx)
                        } else if Some(base) == pt_var {
                            let idx = vals[l][&a[4]].as_u32();
                            Ptr::PageTable(idx)
                        } else if Some(base) == fb_var {
                            let idx = vals[l][&a[4]].as_u32();
                            Ptr::FaultBuf(idx)
                        } else if Some(base) == out_var {
                            // array index a[3], member 0 a[4], elem index a[5]
                            let idx = vals[l][&a[5]].as_u32();
                            Ptr::OutBuf(idx)
                        } else if Some(base) == tid_var {
                            Ptr::BuiltinTid
                        } else if let Some(SVal::Ptr(Ptr::Psb(addr))) = vals[l].get(&base) {
                            Ptr::Psb(*addr)
                        } else {
                            panic!("unhandled OpAccessChain base {base} operands {a:?}");
                        };
                        vals[l].insert(res, SVal::Ptr(ptr));
                    }
                }
                OP_LOAD => {
                    let ty = a[0];
                    let res = a[1];
                    let ptr_id = a[2];
                    for &l in &group {
                        let v = if Some(ptr_id) == tid_var {
                            SVal::U32(l as u32)
                        } else {
                            match vals[l][&ptr_id].as_ptr() {
                                Ptr::Push(i) => SVal::U32(*env.push.get(i as usize).unwrap_or(&0)),
                                Ptr::PageTable(page) => {
                                    assert!(
                                        u64::from(page) < CACHING_NUM_PAGES,
                                        "OOB page table read at page {page:#x}"
                                    );
                                    SVal::U64(*env.page_table.get(&page).unwrap_or(&0))
                                }
                                Ptr::FaultBuf(w) => SVal::U32(*env.fault_buf.get(&w).unwrap_or(&0)),
                                Ptr::OutBuf(i) => SVal::U32(*env.out_buf.get(&i).unwrap_or(&0)),
                                Ptr::Psb(addr) => {
                                    assert_ne!(addr, 0, "NULL physical storage buffer dereference!");
                                    let word = *env.host_mem.get(&addr).unwrap_or(&0);
                                    if ty_int_bits.get(&ty) == Some(&64) {
                                        SVal::U64(u64::from(word))
                                    } else {
                                        SVal::U32(word)
                                    }
                                }
                                Ptr::BuiltinTid => SVal::U32(l as u32),
                            }
                        };
                        vals[l].insert(res, v);
                    }
                }
                OP_STORE => {
                    let ptr_id = a[0];
                    let val_id = a[1];
                    for &l in &group {
                        let v = vals[l][&val_id].as_u32();
                        match vals[l][&ptr_id].as_ptr() {
                            Ptr::OutBuf(i) => {
                                env.out_buf.insert(i, v);
                            }
                            Ptr::Psb(addr) => {
                                assert_ne!(addr, 0, "NULL physical storage buffer store!");
                                env.host_mem.insert(addr, v);
                            }
                            other => panic!("unexpected store to {other:?}"),
                        }
                    }
                }
                OP_ATOMIC_LOAD => {
                    let res = a[1];
                    let ptr_id = a[2];
                    for &l in &group {
                        let v = match vals[l][&ptr_id].as_ptr() {
                            Ptr::FaultBuf(w) => *env.fault_buf.get(&w).unwrap_or(&0),
                            Ptr::Psb(addr) => {
                                assert_ne!(addr, 0, "NULL PSB atomic load!");
                                *env.host_mem.get(&addr).unwrap_or(&0)
                            }
                            other => panic!("unexpected atomic load from {other:?}"),
                        };
                        vals[l].insert(res, SVal::U32(v));
                    }
                }
                OP_ATOMIC_OR => {
                    let res = a[1];
                    let ptr_id = a[2];
                    let val_id = a[5];
                    for &l in &group {
                        let mask = vals[l][&val_id].as_u32();
                        match vals[l][&ptr_id].as_ptr() {
                            Ptr::FaultBuf(w) => {
                                let e = env.fault_buf.entry(w).or_insert(0);
                                let old = *e;
                                *e |= mask;
                                vals[l].insert(res, SVal::U32(old));
                            }
                            other => panic!("unexpected OpAtomicOr on {other:?}"),
                        }
                    }
                }
                OP_ATOMIC_COMPARE_EXCHANGE => {
                    let res = a[1];
                    let ptr_id = a[2];
                    let val_id = a[6];
                    let cmp_id = a[7];
                    for &l in &group {
                        let new_v = vals[l][&val_id].as_u32();
                        let cmp_v = vals[l][&cmp_id].as_u32();
                        match vals[l][&ptr_id].as_ptr() {
                            Ptr::Psb(addr) => {
                                assert_ne!(addr, 0, "NULL PSB CAS!");
                                let e = env.host_mem.entry(addr).or_insert(0);
                                let old = *e;
                                if old == cmp_v {
                                    *e = new_v;
                                }
                                vals[l].insert(res, SVal::U32(old));
                            }
                            other => panic!("unexpected CAS on {other:?}"),
                        }
                    }
                }
                OP_U_CONVERT => {
                    let bits = ty_int_bits[&a[0]];
                    let res = a[1];
                    for &l in &group {
                        let v = match (vals[l][&a[2]], bits) {
                            (SVal::U32(x), 64) => SVal::U64(u64::from(x)),
                            (SVal::U64(x), 32) => SVal::U32(x as u32),
                            (x, _) => x,
                        };
                        vals[l].insert(res, v);
                    }
                }
                OP_CONVERT_U_TO_PTR => {
                    let res = a[1];
                    for &l in &group {
                        let addr = vals[l][&a[2]].as_u64();
                        vals[l].insert(res, SVal::Ptr(Ptr::Psb(addr)));
                    }
                }
                OP_BITCAST | OP_COPY_OBJECT => {
                    let res = a[1];
                    for &l in &group {
                        let v = vals[l][&a[2]];
                        vals[l].insert(res, v);
                    }
                }
                OP_I_ADD => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64().wrapping_add(vals[l][&a[3]].as_u64()))
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32().wrapping_add(vals[l][&a[3]].as_u32()))
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_I_SUB => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64().wrapping_sub(vals[l][&a[3]].as_u64()))
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32().wrapping_sub(vals[l][&a[3]].as_u32()))
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_SHIFT_LEFT_LOGICAL => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let sh = match vals[l][&a[3]] {
                            SVal::U32(s) => s,
                            SVal::U64(s) => s as u32,
                            _ => panic!("bad shift"),
                        };
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64().wrapping_shl(sh))
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32().wrapping_shl(sh))
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_SHIFT_RIGHT_LOGICAL => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let sh = match vals[l][&a[3]] {
                            SVal::U32(s) => s,
                            SVal::U64(s) => s as u32,
                            _ => panic!("bad shift"),
                        };
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64().wrapping_shr(sh))
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32().wrapping_shr(sh))
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_BITWISE_OR => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64() | vals[l][&a[3]].as_u64())
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32() | vals[l][&a[3]].as_u32())
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_BITWISE_AND => {
                    let bits = ty_int_bits[&a[0]];
                    for &l in &group {
                        let v = if bits == 64 {
                            SVal::U64(vals[l][&a[2]].as_u64() & vals[l][&a[3]].as_u64())
                        } else {
                            SVal::U32(vals[l][&a[2]].as_u32() & vals[l][&a[3]].as_u32())
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_NOT => {
                    for &l in &group {
                        let v = SVal::U32(!vals[l][&a[2]].as_u32());
                        vals[l].insert(a[1], v);
                    }
                }
                OP_BIT_FIELD_U_EXTRACT => {
                    for &l in &group {
                        let base = vals[l][&a[2]].as_u32();
                        let off = vals[l][&a[3]].as_u32();
                        let cnt = vals[l][&a[4]].as_u32();
                        let mask = if cnt >= 32 { u32::MAX } else { (1u32 << cnt) - 1 };
                        vals[l].insert(a[1], SVal::U32((base >> off) & mask));
                    }
                }
                OP_BIT_FIELD_S_EXTRACT => {
                    for &l in &group {
                        let base = vals[l][&a[2]].as_u32();
                        let off = vals[l][&a[3]].as_u32();
                        let cnt = vals[l][&a[4]].as_u32();
                        let sh = 32 - cnt;
                        let r = (((base >> off) << sh) as i32) >> sh;
                        vals[l].insert(a[1], SVal::U32(r as u32));
                    }
                }
                OP_LOGICAL_OR => {
                    for &l in &group {
                        let v = SVal::Bool(vals[l][&a[2]].as_bool() || vals[l][&a[3]].as_bool());
                        vals[l].insert(a[1], v);
                    }
                }
                OP_LOGICAL_AND => {
                    for &l in &group {
                        let v = SVal::Bool(vals[l][&a[2]].as_bool() && vals[l][&a[3]].as_bool());
                        vals[l].insert(a[1], v);
                    }
                }
                OP_LOGICAL_NOT => {
                    for &l in &group {
                        let v = SVal::Bool(!vals[l][&a[2]].as_bool());
                        vals[l].insert(a[1], v);
                    }
                }
                OP_SELECT => {
                    for &l in &group {
                        let c = vals[l][&a[2]].as_bool();
                        let v = if c { vals[l][&a[3]] } else { vals[l][&a[4]] };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_I_EQUAL | OP_I_NOT_EQUAL | OP_U_LESS_THAN | OP_U_GREATER_THAN | OP_U_GREATER_THAN_EQUAL => {
                    for &l in &group {
                        let b = match (vals[l][&a[2]], vals[l][&a[3]]) {
                            (SVal::U64(x), SVal::U64(y)) => match *op {
                                OP_I_EQUAL => x == y,
                                OP_I_NOT_EQUAL => x != y,
                                OP_U_LESS_THAN => x < y,
                                OP_U_GREATER_THAN => x > y,
                                OP_U_GREATER_THAN_EQUAL => x >= y,
                                _ => unreachable!(),
                            },
                            (SVal::U32(x), SVal::U32(y)) => match *op {
                                OP_I_EQUAL => x == y,
                                OP_I_NOT_EQUAL => x != y,
                                OP_U_LESS_THAN => x < y,
                                OP_U_GREATER_THAN => x > y,
                                OP_U_GREATER_THAN_EQUAL => x >= y,
                                _ => unreachable!(),
                            },
                            other => panic!("mismatched compare {other:?}"),
                        };
                        vals[l].insert(a[1], SVal::Bool(b));
                    }
                }
                OP_COMPOSITE_CONSTRUCT => {}
                OP_COMPOSITE_EXTRACT => {
                    for &l in &group {
                        let comp = a[3];
                        let v = if comp == 0 {
                            vals[l][&a[2]]
                        } else {
                            SVal::U32(0)
                        };
                        vals[l].insert(a[1], v);
                    }
                }
                OP_BRANCH => {
                    for &l in &group {
                        prev_block[l] = target_lbl;
                        cur_block[l] = a[0];
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    for &l in &group {
                        prev_block[l] = target_lbl;
                        cur_block[l] = if vals[l][&a[0]].as_bool() { a[1] } else { a[2] };
                    }
                }
                OP_RETURN => {
                    for &l in &group {
                        active[l] = false;
                    }
                }
                other => panic!("unhandled SPIR-V opcode {other} ({a:?})"),
            }
        }
    }
}

/// Reference page-index model (`BufferCacheLayout`, bufferCacheLayout.h:20-27;
/// `DefineGetBdaPointer`, spirvEmitterMemory.cpp:1892-1938).
fn ref_page_index(addr: u64) -> Option<u32> {
    let packed = if addr >= EXTENDED_MEMORY_BASE {
        addr.wrapping_sub(EXTENDED_FOLD)
    } else {
        addr
    };
    let page64 = packed >> CACHING_PAGE_BITS;
    if page64 < CACHING_NUM_PAGES {
        Some(page64 as u32)
    } else {
        None
    }
}

/// Evaluates the actual emitted SPIR-V across a 32-lane wave for mapped lower window, mapped
/// extended window, null/unmapped pages, hole out-of-range, high out-of-range, and stores
/// (write bitmap), verifying bit-for-bit equivalence with the reference `DefineGetBdaPointer`
/// semantics for both wave-uniform and varying addresses.
#[test]
fn v0_bda_exact_reference_semantics_all_edge_cases() {
    // Build a wave-uniform load shader: loads dword at (push[0], push[1]) and writes to out[tid]
    let build_uniform_load = || {
        let mut ir = IrProgram::new(Stage::Compute, 0x710, 64);
        ir.compute.workgroup_size = [32, 1, 1];
        ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
        let bb = ir.add_block();
        let out_buf = ir.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
            AccessFlags::WRITE,
            false,
            false,
        );
        let lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
        let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
        let v = ir.emit(
            bb,
            IrType::U32,
            Uniformity::Uniform,
            IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: 0, count: 1 },
        );
        let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
        ir.emit(
            bb,
            IrType::Void,
            Uniformity::Varying,
            IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![v] },
        );
        emit_spirv(&ir, &HostProfile::default()).unwrap()
    };

    let m_load = build_uniform_load();
    verify_spirv_structure(&m_load.spirv).unwrap();
    spirv_val(&m_load.spirv, "v0_bda_sim_load");
    let push_start = m_load.push_data_start_dword as usize;

    let cases: &[(u64, Option<u64>, u32, bool)] = &[
        // (guest_addr, host_page_base, expected_val, expect_fault)
        (0x0000_0000_0001_4008, Some(0x1000_0000_0000), 0x1234_5678, false), // lower window mapped (page 5, off 8)
        (EXTENDED_MEMORY_BASE + 0x4004, Some(0x2000_0000_0000), 0xCAFE_BABE, false), // extended window mapped
        (0x0000_0000_0002_8000, None, 0, true), // lower window unmapped -> 0 + fault bit
        (EXTENDED_MEMORY_BASE + 0x8000, None, 0, true), // extended window unmapped -> 0 + fault bit
        (LOWER_ADDRESS_SIZE, None, 0, false), // hole out-of-range -> 0, NO fault
        (EXTENDED_MEMORY_BASE - 0x4000, None, 0, false), // hole just below extended -> 0, NO fault
        (EXTENDED_MEMORY_BASE + EXTENDED_MEMORY_SIZE, None, 0, false), // past extended -> 0, NO fault
        (u64::MAX - 3, None, 0, false), // top of 64-bit space -> 0, NO fault
    ];

    for &(guest_addr, host_base, expected_val, expect_fault) in cases {
        let mut push = vec![0u32; 32];
        // user_regs: 0, 1; then buffer offset dword (0), size dword (1024 bytes), stride (0)
        push[push_start] = guest_addr as u32;
        push[push_start + 1] = (guest_addr >> 32) as u32;
        push[push_start + 2] = 0; // buf_off
        push[push_start + 3] = 1024; // buf_size (256 dwords)

        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        if let Some(base) = host_base {
            let page = ref_page_index(guest_addr).unwrap();
            env.page_table.insert(page, base);
            env.host_mem.insert(base + (guest_addr & CACHING_PAGE_MASK), expected_val);
        }

        run_wave_spirv(&m_load.spirv, 32, &mut env);
        for lane in 0..32u32 {
            assert_eq!(
                env.out_buf.get(&lane).copied(),
                Some(expected_val),
                "guest_addr={guest_addr:#x} lane={lane}"
            );
        }
        if expect_fault {
            let page = ref_page_index(guest_addr).unwrap();
            let word = page >> 5;
            let bit = 1u32 << (page & 31);
            assert_eq!(
                env.fault_buf.get(&word).copied().unwrap_or(0) & bit,
                bit,
                "expected fault bit for guest_addr={guest_addr:#x} (page {page:#x})"
            );
        } else {
            assert!(
                env.fault_buf.values().all(|&v| v == 0),
                "unexpected fault recorded for guest_addr={guest_addr:#x}: {:?}",
                env.fault_buf
            );
        }
    }

    // Store test: mapped writes host memory + sets write bitmap; unmapped records fault only;
    // out-of-range does neither.
    let mut ir_s = IrProgram::new(Stage::Compute, 0x711, 64);
    ir_s.compute.workgroup_size = [32, 1, 1];
    ir_s.resources.device_address_access = DeviceAddressAccess::ReadWrite;
    let bb = ir_s.add_block();
    let lo = ir_s.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let hi = ir_s.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let data = ir_s.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xDEAD_BEEF));
    ir_s.emit(
        bb,
        IrType::Void,
        Uniformity::Uniform,
        IrOp::DeviceAddrStore { addr_lo: lo, addr_hi: hi, byte_offset: 0, values: vec![data] },
    );
    let m_store = emit_spirv(&ir_s, &HostProfile::default()).unwrap();
    verify_spirv_structure(&m_store.spirv).unwrap();
    spirv_val(&m_store.spirv, "v0_bda_sim_store");
    let ps = m_store.push_data_start_dword as usize;

    // 1. Mapped store
    {
        let guest_addr = 0x0000_0000_0003_0010u64; // page 12, off 16
        let page = ref_page_index(guest_addr).unwrap();
        let host_base = 0x3000_0000_0000u64;
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        let mut env = SimEnv {
            push,
            page_table: HashMap::from([(page, host_base)]),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m_store.spirv, 32, &mut env);
        assert_eq!(env.host_mem.get(&(host_base + 16)), Some(&0xDEAD_BEEF));
        let wb_word = WRITE_BITMAP_DWORD_OFFSET + (page >> 5);
        let wb_bit = 1u32 << (page & 31);
        assert_eq!(env.fault_buf.get(&wb_word).copied().unwrap_or(0) & wb_bit, wb_bit);
        assert_eq!(env.fault_buf.get(&(page >> 5)).copied().unwrap_or(0), 0);
    }

    // 2. Unmapped store -> fault bit set, NO host write, NO write bitmap bit
    {
        let guest_addr = 0x0000_0000_0003_4010u64; // page 13
        let page = ref_page_index(guest_addr).unwrap();
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m_store.spirv, 32, &mut env);
        assert!(env.host_mem.is_empty());
        assert_eq!(
            env.fault_buf.get(&(page >> 5)).copied().unwrap_or(0) & (1u32 << (page & 31)),
            1u32 << (page & 31)
        );
        assert_eq!(
            env.fault_buf.get(&(WRITE_BITMAP_DWORD_OFFSET + (page >> 5))).copied().unwrap_or(0),
            0
        );
    }

    // 3. Out-of-range store -> NO host write, NO fault bit, NO write bitmap bit
    {
        let guest_addr = LOWER_ADDRESS_SIZE + 0x1000;
        let mut push = vec![0u32; 32];
        push[ps] = guest_addr as u32;
        push[ps + 1] = (guest_addr >> 32) as u32;
        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        run_wave_spirv(&m_store.spirv, 32, &mut env);
        assert!(env.host_mem.is_empty());
        assert!(env.fault_buf.is_empty());
    }

    // 4. Varying multi-lane load: lane i reads page (10 + i); even lanes mapped, odd unmapped
    {
        let mut ir_v = IrProgram::new(Stage::Compute, 0x712, 64);
        ir_v.compute.workgroup_size = [32, 1, 1];
        ir_v.resources.device_address_access = DeviceAddressAccess::ReadOnly;
        let bb = ir_v.add_block();
        let out_buf = ir_v.resources.get_or_insert_buffer(
            ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
            AccessFlags::WRITE,
            false,
            false,
        );
        let tid = ir_v.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
        let ten = ir_v.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(10));
        let sh14 = ir_v.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(14));
        let page_v = ir_v.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(tid, ten));
        let addr_lo = ir_v.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(page_v, sh14));
        let addr_hi = ir_v.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
        let v = ir_v.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 8, count: 1 },
        );
        ir_v.emit(
            bb,
            IrType::Void,
            Uniformity::Varying,
            IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![v] },
        );
        let m_v = emit_spirv(&ir_v, &HostProfile::default()).unwrap();
        verify_spirv_structure(&m_v.spirv).unwrap();
        spirv_val(&m_v.spirv, "v0_bda_sim_varying");
        let vps = m_v.push_data_start_dword as usize;
        let mut push = vec![0u32; 32];
        push[vps] = 0; // buf_off
        push[vps + 1] = 1024; // buf_size
        let mut env = SimEnv {
            push,
            page_table: HashMap::new(),
            fault_buf: HashMap::new(),
            host_mem: HashMap::new(),
            out_buf: HashMap::new(),
        };
        for l in 0..32u32 {
            if l % 2 == 0 {
                let host_base = 0x4000_0000_0000u64 + u64::from(l) * 0x4000;
                env.page_table.insert(10 + l, host_base);
                env.host_mem.insert(host_base + 8, 0xA000_0000 + l);
            }
        }
        run_wave_spirv(&m_v.spirv, 32, &mut env);
        for l in 0..32u32 {
            let want = if l % 2 == 0 { 0xA000_0000 + l } else { 0 };
            assert_eq!(env.out_buf.get(&l).copied(), Some(want), "varying lane {l}");
            let p = 10 + l;
            let bit = 1u32 << (p & 31);
            let got_fault = (env.fault_buf.get(&(p >> 5)).copied().unwrap_or(0) & bit) != 0;
            assert_eq!(got_fault, l % 2 == 1, "varying fault bit for lane {l} (page {p})");
        }
    }
}
