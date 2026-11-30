// GPL-2.0-only. End-to-end SPIR-V emission test for lowered BVH walks (`shc-rt-ray-query-step2`).
// CPU only; validates with `spirv-val --target-env vulkan1.3` when available on PATH.

use psvi_shc_ir::ray_query::lower_bvh_walks;
use psvi_shc_ir::{BlockId, HostProfile, IrOp, IrProgram, IrTerminator, IrType, Stage, Uniformity, ValueId};
use psvi_shc_spirv::builder::{cap, op};
use psvi_shc_spirv::emit_spirv;

fn c(ir: &mut IrProgram, b: BlockId, x: u32) -> ValueId {
    ir.emit(b, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(x))
}

fn v(ir: &mut IrProgram, b: BlockId, ty: IrType, op: IrOp) -> ValueId {
    ir.emit(b, ty, Uniformity::Varying, op)
}

fn scan_opcodes(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opc = (words[i] & 0xffff) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V word count at {i}");
        out.push((opc, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

#[test]
fn emit_lowered_direct_bvh_walk_to_ray_query_spirv() {
    let mut ir = IrProgram::new(Stage::Compute, 0x1234, 32);
    let [b0, b1, b2, b3] = [ir.add_block(), ir.add_block(), ir.add_block(), ir.add_block()];
    ir.blocks[b0.0 as usize].terminator = IrTerminator::Branch(b1);
    ir.blocks[b1.0 as usize].terminator = IrTerminator::Branch(b2);
    ir.blocks[b3.0 as usize].terminator = IrTerminator::Return;
    // the structurizer's loop facts for b1 (the translator sets them on every loop header):
    // without them the emitter writes no OpLoopMerge and the b2 -> b1 back-edge is invalid
    // ("Back-edges can only be formed between a block and a loop header")
    ir.blocks[b1.0 as usize].is_loop_header = true;
    ir.blocks[b1.0 as usize].merge_bb = Some(b3);
    ir.blocks[b1.0 as usize].continue_bb = Some(b2);

    let init_t = c(&mut ir, b0, 0x42c8_0000);
    let orig = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0)];
    let dir = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let inv = [c(&mut ir, b0, 0), c(&mut ir, b0, 0), c(&mut ir, b0, 0x3f80_0000)];
    let root = c(&mut ir, b0, 0x25);
    let hi = c(&mut ir, b0, 0);
    let all_lanes = ir.emit(b0, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));

    let node = v(&mut ir, b1, IrType::U32, IrOp::Phi { incoming: Vec::new() });
    let res = v(
        &mut ir,
        b2,
        IrType::Vec4U32,
        IrOp::BvhIntersectRay {
            descriptor: [hi, hi, hi, hi],
            exec: all_lanes,
            node_ptr_lo: node,
            node_ptr_hi: hi,
            ray_extent: init_t,
            ray_origin: orig,
            ray_dir: dir,
            ray_inv_dir: inv,
        },
    );
    let next = v(&mut ir, b2, IrType::U32, IrOp::ExtractElement { composite: res, index: 0 });
    for inst in &mut ir.blocks[b1.0 as usize].insts {
        if inst.id == node {
            inst.op = IrOp::Phi { incoming: vec![(b0, root), (b2, next)] };
        }
    }
    let null = c(&mut ir, b2, u32::MAX);
    let cont = v(&mut ir, b2, IrType::Bool, IrOp::CmpNe(next, null));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::CondBranch {
        cond: cont,
        true_bb: b1,
        false_bb: b3,
        merge_bb: None,
    };

    let rep = lower_bvh_walks(&mut ir);
    assert_eq!(rep.lowered.len(), 1);

    let emitted = emit_spirv(&ir, &HostProfile::default()).expect("emit_spirv");
    assert!(!emitted.gaps.iter().any(|g| g == "BVH operation"), "lowered walk must not carry BVH gap");
    assert!(emitted.shader_data_dwords >= emitted.ray_query_dword + 2);

    let ops = scan_opcodes(&emitted.spirv);
    assert!(ops.iter().any(|(o, args)| *o == op::CAPABILITY && args == &[cap::RAY_QUERY_KHR]));
    assert!(ops.iter().any(|(o, args)| *o == op::CAPABILITY && args == &[cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES]));
    assert!(ops.iter().any(|(o, _)| *o == op::TYPE_RAY_QUERY_KHR));
    assert!(ops.iter().any(|(o, _)| *o == op::TYPE_ACCELERATION_STRUCTURE_KHR));
    assert_eq!(ops.iter().filter(|(o, _)| *o == op::LOOP_MERGE).count(), 1);
    assert!(ops.iter().any(|(o, _)| *o == op::RAY_QUERY_INITIALIZE_KHR));
    assert!(ops.iter().any(|(o, _)| *o == op::RAY_QUERY_PROCEED_KHR));
    assert!(ops.iter().any(|(o, _)| *o == op::RAY_QUERY_GET_INTERSECTION_T_KHR));
    assert!(ops.iter().any(|(o, _)| *o == op::RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR));
    assert!(ops.iter().any(|(o, _)| *o == op::RAY_QUERY_CONFIRM_INTERSECTION_KHR));

    // Validate with spirv-val if available on PATH.
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let bytes: Vec<u8> = emitted.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
