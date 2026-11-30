//! RDNA2/GCN guest shader translator to typed SSA IR (`psvi-shc-translate`).
//!
//! GPL-2.0-only. Ported conceptually from KytyPS5:
//! `src/graphics/shader/recompiler/frontend/translate/`.
//!
//! Pure crate (`#![forbid(unsafe_code)]`), no Vulkan, no host dependencies.

#![forbid(unsafe_code)]

use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program, image_sample_flag};
use psvi_shc_ir::{
    AccessFlags, AtomicOp, BlockId, BranchCondition, ComputeMeta, DeviceAddressAccess, F64Cmp, F64Op, FailureKind,
    IrInst, IrOp, IrProgram, IrTerminator, IrType, ResourceSource, SafeReason, Stage, TerminatorKind,
    Uniformity, ValueId, build_graph, optimize, ExprOp, Graph, structurize,
};
use std::collections::{BTreeSet, HashMap};

pub mod mesh; // mesh/primitive stage (SHCMESH)
mod image; // MIMG address operands (SHCBIND)

/// Translation configuration supplied by the caller (stage, user data, workgroup size, etc.).
#[derive(Clone, Debug)]
pub struct TranslateConfig {
    pub stage: Stage,
    pub shader_hash: u64,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub compute: ComputeMeta,
    pub run_optimizations: bool,
    /// Mesh stage launch facts (SHCMESH; required for `Stage::Mesh`).
    pub mesh: Option<psvi_shc_ir::MeshInputInfo>,
    /// MODE-dependent float modifiers (output modifier under IEEE mode).
    pub mode: psvi_shc_ir::ModeSemantics,
    /// Plan source (SHC7): keep scalar buffer reads one dword each, so every read keeps its
    /// own plan entry (the reference plans per dword; coalesced loads have no entry).
    pub keep_scalar_reads_split: bool,
}

impl Default for TranslateConfig {
    fn default() -> Self {
        Self {
            stage: Stage::Compute,
            shader_hash: 0,
            wave_size: 64,
            user_data_base: 0,
            user_data_count: 16,
            compute: ComputeMeta::default(),
            run_optimizations: true,
            mesh: None,
            mode: psvi_shc_ir::ModeSemantics::Reference,
            keep_scalar_reads_split: false,
        }
    }
}

/// Tracks where an SGPR's value came from for SRT pointer-chain and descriptor discovery.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SrtOrigin {
    UserData(u32),
    SrtLoad {
        base_user_sgpr: u32,
        offsets: Vec<u32>,
    },
}

#[derive(Clone)]
struct RegState {
    sgpr: HashMap<u32, ValueId>,
    vgpr: HashMap<u32, ValueId>,
    srt_origin: HashMap<u32, SrtOrigin>,
    scc: ValueId,
    vcc: ValueId,
    exec: ValueId,
    m0: ValueId,
    goto_vars: HashMap<u32, ValueId>,
    masks: HashMap<MaskKey, ValueId>,
}

/// Wave-mask state beside the per-lane Booleans (reference: EXEC/VCC words, per-SGPR thread
/// bit and mask tag; Translate.cpp:581-730).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum MaskKey {
    ExecLo,
    ExecHi,
    VccLo,
    VccHi,
    /// per-lane Boolean of a lane mask held in an SGPR pair (`ThreadBitScalarReg`)
    Tb(u32),
    /// the SGPR pair holds a lane mask whose per-lane Boolean is `Tb` (`ScalarMaskTag`)
    Tag(u32),
}

impl MaskKey {
    const fn ty(self) -> (IrType, Uniformity) {
        match self {
            Self::ExecLo | Self::ExecHi | Self::VccLo | Self::VccHi => (IrType::U32, Uniformity::Uniform),
            Self::Tb(_) => (IrType::Bool, Uniformity::Varying),
            Self::Tag(_) => (IrType::Bool, Uniformity::Uniform),
        }
    }
}

#[derive(Clone, Copy)]
enum PhiTarget {
    Mask(MaskKey),
    Goto(u32),
    Sgpr(u32),
    Vgpr(u32),
    Scc,
    Vcc,
    Exec,
    M0,
}

struct PendingPhi {
    block_idx: usize,
    inst_idx: usize,
    target: PhiTarget,
    missing_preds: Vec<u32>,
}

struct Translator<'a> {
    cfg: &'a TranslateConfig,
    ir: IrProgram,
    cur_bb: BlockId,
    sgpr: HashMap<u32, ValueId>,
    vgpr: HashMap<u32, ValueId>,
    srt_origin: HashMap<u32, SrtOrigin>,
    scc: ValueId,
    vcc: ValueId,
    exec: ValueId,
    m0: ValueId,
    zero_u32: ValueId,
    true_val: ValueId,
    false_val: ValueId,
    masks: HashMap<MaskKey, ValueId>,
    /// registers (sgpr, vgpr) written by each IR block's guest instructions
    written: Vec<(BTreeSet<u32>, BTreeSet<u32>)>,
    /// Route variables and captured branch conditions of the structured graph (Bool).
    goto_vars: HashMap<u32, ValueId>,
    /// values read by scalar buffer loads (descriptor tables)
    buffer_loaded: std::collections::HashSet<ValueId>,
    /// SHC7: dwords of s_load reads with a register SGPR offset: value -> (offset, immediate)
    smem_dynamic: HashMap<ValueId, (ValueId, u32)>,
    /// V_WRITELANE results: (constant lane, written value, previous register value)
    writelanes: HashMap<ValueId, (Option<u32>, ValueId, ValueId)>,
    /// V_READLANE results with a constant lane: (result, source, lane), resolved after translation
    readlanes: Vec<(ValueId, ValueId, u32)>,
    /// whether loop-header Phis are complete (after the back edges are patched)
    phis_complete: bool,
    /// DPP write condition of the instruction being translated (None = write every EXEC lane)
    dpp_keep: Option<ValueId>,
    /// SHCWAVE: one past the highest VGPR any instruction names (reference `vector_limit`,
    /// Translate.cpp:855-985); the candidate registers of V_MOVRELS/V_MOVRELD
    vector_limit: u32,
    /// SHCWAVE: per VGPR (first V_WRITELANE pc, last V_READLANE pc): SGPR spill lanes
    /// (reference `lane_spills`, Translate.cpp:1043-1065)
    lane_spills: HashMap<u32, (u32, u32)>,
}

/// SHCWAVE: one past the highest VGPR an instruction names (reference
/// IncludeInstructionVectorRegisters, Translate.cpp:855-985), at most 256.
fn include_vector_registers(inst: &Instruction, limit: &mut u32) {
    use psvi_shc_decode::Family;
    let mut inc = |op: &Operand, count: u32| {
        if op.kind == OperandKind::Vgpr {
            *limit = (*limit).max(op.reg.saturating_add(count)).min(256);
        }
    };
    let memory = matches!(inst.family, Family::Mubuf | Family::Mtbuf | Family::Flat | Family::Ds | Family::Mimg);
    inc(&inst.dst, if memory { inst.data_dwords.max(1) } else { 1 });
    for op in [&inst.dst2, &inst.src0, &inst.src1, &inst.src2, &inst.src3] {
        inc(op, 1);
    }
    // 64-bit VALU operands (F64 arithmetic/compares, I64/U64 compares) name register pairs
    let name = format!("{:?}", inst.opcode);
    if inst.family != Family::Ds && matches!(inst.family, Family::Vop1 | Family::Vop2 | Family::Vop3 | Family::Vopc)
        && (name.ends_with("F64") || name.ends_with("I64") || name.ends_with("U64") || name.starts_with("VCvtF64"))
    {
        for op in [&inst.dst, &inst.src0, &inst.src1, &inst.src2] {
            inc(op, 2);
        }
    }
    if inst.family == Family::Ds {
        let w = if name.starts_with("DsWrite2") { (inst.data_dwords / 2).max(1) } else { inst.data_dwords.max(1) };
        inc(&inst.src1, w);
        inc(&inst.src2, w);
    }
    for &nsa in inst.image_nsa_addr.iter().take((inst.image_address_components.saturating_sub(1) as usize).min(inst.image_nsa_addr.len())) {
        *limit = (*limit).max(nsa.saturating_add(1)).min(256);
    }
}

/// Register state at the end of the last block in placement order (the program's exit for
/// straight-line code). Used by instruction-level tests that evaluate the IR on the CPU.
#[derive(Clone, Debug, Default)]
pub struct FinalState {
    pub sgpr: HashMap<u32, ValueId>,
    pub vgpr: HashMap<u32, ValueId>,
    pub scc: Option<ValueId>,
    pub vcc: Option<ValueId>,
    pub exec: Option<ValueId>,
}

/// Translates a decoded guest [`Program`] into an analyzed (and optionally optimized) [`IrProgram`].
pub fn translate_program(
    program: &Program,
    config: &TranslateConfig,
) -> Result<IrProgram, SafeReason> {
    translate_program_with_state(program, config).map(|(ir, _)| ir)
}

/// [`translate_program`] that also returns the final register state.
pub fn translate_program_with_state(
    program: &Program,
    config: &TranslateConfig,
) -> Result<(IrProgram, FinalState), SafeReason> {
    let native = build_graph(program);
    if native.failure_kind != FailureKind::None {
        return Err(match native.failure_kind {
            FailureKind::IrreducibleControlFlow => SafeReason::IrreducibleCfg {
                block: native.failure_block.unwrap_or(0),
            },
            _ => SafeReason::DecodeError(native.failure_reason),
        });
    }
    if let Some(b) = native.blocks.iter().find(|b| b.terminator.kind == TerminatorKind::IndirectBranch) {
        return Err(SafeReason::IndirectBranch { pc: b.end_pc.saturating_sub(4) });
    }
    // Structured control flow: the reference translates the goto-eliminated graph
    // (ShaderRecompiler.cpp:606, ShaderCFG.cpp:1708) and emits merges from it.
    let graph = structurize(&native).map_err(|r| SafeReason::Unstructured(r.to_owned()))?;

    let mut ir = IrProgram::new(config.stage, config.shader_hash, config.wave_size);
    ir.user_data_base = config.user_data_base;
    ir.user_data_count = config.user_data_count;
    ir.guest_instruction_count = program.instructions.len() as u32;
    ir.compute = config.compute;
    if config.stage == Stage::Mesh {
        // mesh stage (SHCMESH)
        let m = config.mesh.ok_or(SafeReason::UnsupportedStage(Stage::Mesh))?;
        mesh::check_supported(&m, config.wave_size)?;
        ir.mesh = Some(m);
    }
    if config.compute.lds_size_dwords > 0 {
        ir.resources.uses_shared_memory = true;
        ir.resources.shared_memory_bytes = config.compute.lds_size_dwords * 4;
    }

    // Pre-create one IR block per CFG basic block.
    let mut bb_ids = Vec::with_capacity(graph.blocks.len());
    for cfg_bb in &graph.blocks {
        let id = ir.add_block();
        ir.blocks[id.0 as usize].is_loop_header = cfg_bb.terminator.loop_header;
        ir.blocks[id.0 as usize].continue_bb = cfg_bb.terminator.continue_block.map(BlockId);
        ir.blocks[id.0 as usize].merge_bb = cfg_bb.terminator.merge_block.map(BlockId);
        bb_ids.push(id);
    }

    let entry = bb_ids[0];
    let zero_u32 = ir.emit(entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let true_val = ir.emit(entry, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(true));
    let false_val = ir.emit(entry, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false));
    // SHCWAVE: VGPR limit and spill lanes over the whole program (Translate.cpp:1043-1065)
    let mut vector_limit = 1u32;
    let mut lane_spills: HashMap<u32, (u32, u32)> = HashMap::new();
    for inst in &program.instructions {
        include_vector_registers(inst, &mut vector_limit);
        if inst.opcode == Opcode::VWritelaneB32 && inst.dst.kind == OperandKind::Vgpr {
            let e = lane_spills.entry(inst.dst.reg).or_insert((u32::MAX, 0));
            e.0 = e.0.min(inst.pc);
        } else if inst.opcode == Opcode::VReadlaneB32 && inst.src0.kind == OperandKind::Vgpr {
            let e = lane_spills.entry(inst.src0.reg).or_insert((u32::MAX, 0));
            e.1 = e.1.max(inst.pc);
        }
    }
    let written: Vec<(BTreeSet<u32>, BTreeSet<u32>)> = graph
        .blocks
        .iter()
        .map(|b| {
            let mut sg = BTreeSet::new();
            let mut vg = BTreeSet::new();
            for inst in program.instructions.get(b.inst_begin..b.inst_end).unwrap_or(&[]) {
                let n = inst_dst_regs(inst);
                for d in [&inst.dst, &inst.dst2] {
                    match d.kind {
                        OperandKind::Sgpr => sg.extend(d.reg..d.reg + n.max(2)),
                        OperandKind::Vgpr => vg.extend(d.reg..d.reg + n),
                        _ => {}
                    }
                }
                // SHCWAVE: V_MOVRELD may write any register from its base up to the limit
                if inst.opcode == Opcode::VMovreldB32 && inst.dst.kind == OperandKind::Vgpr {
                    vg.extend(inst.dst.reg..vector_limit.max(inst.dst.reg + 1));
                }
                // IMAGE_BVH8 also writes the origin and direction registers (Memory.cpp:931-937)
                if inst.opcode == Opcode::ImageBvh8IntersectRay {
                    vg.extend(bvh8_ray_registers(inst));
                }
            }
            (sg, vg)
        })
        .collect();

    let mut t = Translator {
        cfg: config,
        ir,
        cur_bb: entry,
        sgpr: HashMap::new(),
        vgpr: HashMap::new(),
        srt_origin: HashMap::new(),
        scc: true_val,
        vcc: false_val,
        exec: true_val,
        m0: zero_u32,
        zero_u32,
        true_val,
        false_val,
        masks: HashMap::new(),
        written,
        goto_vars: HashMap::new(),
        buffer_loaded: std::collections::HashSet::new(),
        smem_dynamic: HashMap::new(),
        writelanes: HashMap::new(),
        readlanes: Vec::new(),
        phis_complete: false,
        dpp_keep: None,
        vector_limit,
        lane_spills,
    };

    t.init_stage_inputs();
    // EXEC words start as the ballot of the initial EXEC (reference Translate.cpp:1167-1177).
    {
        let e = t.exec;
        let [lo, hi] = t.ballot_words(e);
        t.masks.insert(MaskKey::ExecLo, lo);
        t.masks.insert(MaskKey::ExecHi, hi);
        t.masks.insert(MaskKey::VccLo, zero_u32);
        t.masks.insert(MaskKey::VccHi, zero_u32);
    }
    // Every route variable starts false (ShaderCFG.cpp:1131, "SSA initializes route variables to
    // false"); defining all of them at the entry gives loop headers a phi for each.
    {
        let false_val = t.ir.emit(entry, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false));
        for b in &graph.blocks {
            for a in &b.assignments {
                t.goto_vars.insert(a.variable, false_val);
            }
        }
    }

    let mut exit_states: Vec<Option<RegState>> = vec![None; graph.blocks.len()];
    let mut pending_phis: Vec<PendingPhi> = Vec::new();

    for (bi, cfg_bb) in graph.blocks.iter().enumerate() {
        t.cur_bb = bb_ids[bi];
        if bi > 0 {
            let preds = &cfg_bb.predecessors;
            let ready_preds: Vec<u32> = preds
                .iter()
                .copied()
                .filter(|&p| exit_states[p as usize].is_some())
                .collect();
            let missing_preds: Vec<u32> = preds
                .iter()
                .copied()
                .filter(|&p| exit_states[p as usize].is_none())
                .collect();

            if ready_preds.len() == 1 && missing_preds.is_empty() {
                let st = exit_states[ready_preds[0] as usize].as_ref().unwrap();
                t.restore_state(st);
            } else if !ready_preds.is_empty() {
                let first_st = exit_states[ready_preds[0] as usize].as_ref().unwrap();
                let mut sgpr_keys = BTreeSet::new();
                let mut vgpr_keys = BTreeSet::new();
                for &p in &ready_preds {
                    let st = exit_states[p as usize].as_ref().unwrap();
                    sgpr_keys.extend(st.sgpr.keys().copied());
                    vgpr_keys.extend(st.vgpr.keys().copied());
                }

                // Restore SRT origins only where all ready predecessors agree.
                let mut merged_srt = HashMap::new();
                for (&k, origin) in &first_st.srt_origin {
                    if ready_preds.iter().all(|&p| {
                        exit_states[p as usize]
                            .as_ref()
                            .and_then(|s| s.srt_origin.get(&k))
                            == Some(origin)
                    }) {
                        merged_srt.insert(k, origin.clone());
                    }
                }
                t.sgpr.clear();
                t.vgpr.clear();
                t.srt_origin = merged_srt;

                let is_loop_or_incomplete = !missing_preds.is_empty();
                // A loop header also merges every register the loop body writes: a register
                // first written in the body is read here on the next iteration.
                let mut mask_keys = BTreeSet::new();
                for &p in &ready_preds {
                    mask_keys.extend(exit_states[p as usize].as_ref().unwrap().masks.keys().copied());
                }
                if is_loop_or_incomplete {
                    let last = missing_preds.iter().copied().max().unwrap_or(bi as u32) as usize;
                    for blk in t.written.get(bi..=last.min(t.written.len().saturating_sub(1))).unwrap_or(&[]) {
                        sgpr_keys.extend(blk.0.iter().copied());
                        vgpr_keys.extend(blk.1.iter().copied());
                        for &r in &blk.0 {
                            mask_keys.insert(MaskKey::Tb(r));
                            mask_keys.insert(MaskKey::Tag(r));
                        }
                    }
                }

                // Merge SGPRs
                for k in sgpr_keys {
                    let incoming: Vec<(BlockId, ValueId)> = ready_preds
                        .iter()
                        .map(|&p| {
                            let st = exit_states[p as usize].as_ref().unwrap();
                            (BlockId(p), st.sgpr.get(&k).copied().unwrap_or(t.zero_u32))
                        })
                        .collect();
                    let all_same = incoming.windows(2).all(|w| w[0].1 == w[1].1);
                    if !is_loop_or_incomplete && all_same {
                        t.sgpr.insert(k, incoming[0].1);
                    } else {
                        let inst_idx = t.ir.blocks[bi].insts.len();
                        let phi = t.ir.emit(
                            bb_ids[bi],
                            IrType::U32,
                            Uniformity::Uniform,
                            IrOp::Phi { incoming },
                        );
                        t.sgpr.insert(k, phi);
                        if is_loop_or_incomplete {
                            pending_phis.push(PendingPhi {
                                block_idx: bi,
                                inst_idx,
                                target: PhiTarget::Sgpr(k),
                                missing_preds: missing_preds.clone(),
                            });
                        }
                    }
                }

                // Merge VGPRs
                for k in vgpr_keys {
                    let incoming: Vec<(BlockId, ValueId)> = ready_preds
                        .iter()
                        .map(|&p| {
                            let st = exit_states[p as usize].as_ref().unwrap();
                            (BlockId(p), st.vgpr.get(&k).copied().unwrap_or(t.zero_u32))
                        })
                        .collect();
                    let all_same = incoming.windows(2).all(|w| w[0].1 == w[1].1);
                    if !is_loop_or_incomplete && all_same {
                        t.vgpr.insert(k, incoming[0].1);
                    } else {
                        let inst_idx = t.ir.blocks[bi].insts.len();
                        let phi = t.ir.emit(
                            bb_ids[bi],
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::Phi { incoming },
                        );
                        t.vgpr.insert(k, phi);
                        if is_loop_or_incomplete {
                            pending_phis.push(PendingPhi {
                                block_idx: bi,
                                inst_idx,
                                target: PhiTarget::Vgpr(k),
                                missing_preds: missing_preds.clone(),
                            });
                        }
                    }
                }

                // Merge wave-mask words and SGPR mask provenance
                t.masks.clear();
                for k in mask_keys {
                    let incoming: Vec<(BlockId, ValueId)> = ready_preds
                        .iter()
                        .map(|&p| {
                            let st = exit_states[p as usize].as_ref().unwrap();
                            (BlockId(p), st.masks.get(&k).copied().unwrap_or_else(|| t.mask_default(k)))
                        })
                        .collect();
                    let all_same = incoming.windows(2).all(|w| w[0].1 == w[1].1);
                    if !is_loop_or_incomplete && all_same {
                        t.masks.insert(k, incoming[0].1);
                    } else {
                        let inst_idx = t.ir.blocks[bi].insts.len();
                        let (ty, unif) = k.ty();
                        let phi = t.ir.emit(bb_ids[bi], ty, unif, IrOp::Phi { incoming });
                        t.masks.insert(k, phi);
                        if is_loop_or_incomplete {
                            pending_phis.push(PendingPhi {
                                block_idx: bi,
                                inst_idx,
                                target: PhiTarget::Mask(k),
                                missing_preds: missing_preds.clone(),
                            });
                        }
                    }
                }

                // Merge route variables
                let mut goto_keys = BTreeSet::new();
                for &p in &ready_preds {
                    goto_keys.extend(exit_states[p as usize].as_ref().unwrap().goto_vars.keys().copied());
                }
                t.goto_vars.clear();
                for k in goto_keys {
                    let incoming: Vec<(BlockId, ValueId)> = ready_preds
                        .iter()
                        .map(|&p| {
                            let st = exit_states[p as usize].as_ref().unwrap();
                            (BlockId(p), st.goto_vars.get(&k).copied().unwrap_or(t.true_val))
                        })
                        .collect();
                    let all_same = incoming.windows(2).all(|w| w[0].1 == w[1].1);
                    if !is_loop_or_incomplete && all_same {
                        t.goto_vars.insert(k, incoming[0].1);
                    } else {
                        let inst_idx = t.ir.blocks[bi].insts.len();
                        let phi = t.ir.emit(bb_ids[bi], IrType::Bool, Uniformity::Varying, IrOp::Phi { incoming });
                        t.goto_vars.insert(k, phi);
                        if is_loop_or_incomplete {
                            pending_phis.push(PendingPhi {
                                block_idx: bi,
                                inst_idx,
                                target: PhiTarget::Goto(k),
                                missing_preds: missing_preds.clone(),
                            });
                        }
                    }
                }

                // Merge flags (scc, vcc, exec, m0)
                let merge_flag = |t: &mut Translator<'_>,
                                  pending: &mut Vec<PendingPhi>,
                                  target: PhiTarget,
                                  ty: IrType,
                                  unif: Uniformity,
                                  extract: fn(&RegState) -> ValueId|
                 -> ValueId {
                    let incoming: Vec<(BlockId, ValueId)> = ready_preds
                        .iter()
                        .map(|&p| {
                            let st = exit_states[p as usize].as_ref().unwrap();
                            (BlockId(p), extract(st))
                        })
                        .collect();
                    let all_same = incoming.windows(2).all(|w| w[0].1 == w[1].1);
                    if !is_loop_or_incomplete && all_same {
                        incoming[0].1
                    } else {
                        let inst_idx = t.ir.blocks[bi].insts.len();
                        let phi = t.ir.emit(bb_ids[bi], ty, unif, IrOp::Phi { incoming });
                        if is_loop_or_incomplete {
                            pending.push(PendingPhi {
                                block_idx: bi,
                                inst_idx,
                                target,
                                missing_preds: missing_preds.clone(),
                            });
                        }
                        phi
                    }
                };
                t.scc = merge_flag(
                    &mut t,
                    &mut pending_phis,
                    PhiTarget::Scc,
                    IrType::Bool,
                    Uniformity::Uniform,
                    |s| s.scc,
                );
                t.vcc = merge_flag(
                    &mut t,
                    &mut pending_phis,
                    PhiTarget::Vcc,
                    IrType::Bool,
                    Uniformity::Varying,
                    |s| s.vcc,
                );
                t.exec = merge_flag(
                    &mut t,
                    &mut pending_phis,
                    PhiTarget::Exec,
                    IrType::Bool,
                    Uniformity::Varying,
                    |s| s.exec,
                );
                t.m0 = merge_flag(
                    &mut t,
                    &mut pending_phis,
                    PhiTarget::M0,
                    IrType::U32,
                    Uniformity::Uniform,
                    |s| s.m0,
                );
            }
        }

        for inst in program.instructions.get(cfg_bb.inst_begin..cfg_bb.inst_end).unwrap_or(&[]) {
            let exec_before = t.exec;
            let first = t.ir.blocks[bi].insts.len();
            t.translate_inst(inst)?;
            if exec_before != t.true_val {
                t.predicate_memory_writes(bi, first, exec_before);
            }
            // SHC6: the guest pc of every resource-bearing operation (pairs it with the
            // reference plan's memory entry, psvi_shc_ir::refplan)
            for i in t.ir.blocks[bi].insts.get(first..).unwrap_or(&[]) {
                if matches!(
                    i.op,
                    IrOp::BufferLoad { .. }
                        | IrOp::BufferStore { .. }
                        | IrOp::BufferAtomic { .. }
                        | IrOp::BufferAtomic64 { .. }
                        | IrOp::BufferLoadFormat { .. }
                        | IrOp::BufferStoreFormat { .. }
                        | IrOp::BufferStride { .. }
                        | IrOp::BufferAddress { .. }
                        | IrOp::ImageLoad { .. }
                        | IrOp::ImageStore { .. }
                        | IrOp::ImageAtomic { .. }
                        | IrOp::ImageQuerySize { .. }
                        | IrOp::ImageSample { .. }
                        | IrOp::ImageGather4 { .. }
                        | IrOp::ImageQueryLod { .. }
                        | IrOp::DeviceAddrLoad { .. }
                ) {
                    t.ir.mem_pc.insert(i.id.0, inst.pc);
                }
            }
            // SHC7: where the key of an indirect image / sampler selection would come from
            // (psvi_shc_ir::indirect materializes it once the specialization names the roots)
            if inst.family == psvi_shc_decode::Family::Mimg {
                let img = t.sgpr.get(&inst.src1.reg).copied().and_then(|v| t.key_source(v));
                let smp = t.sgpr.get(&inst.src2.reg).copied().and_then(|v| t.key_source(v));
                let n = t.ir.blocks[bi].insts.len();
                for k in first..n {
                    let i = &t.ir.blocks[bi].insts[k];
                    let sampled = matches!(i.op, IrOp::ImageSample { .. } | IrOp::ImageGather4 { .. } | IrOp::ImageQueryLod { .. });
                    let image = sampled
                        || matches!(i.op, IrOp::ImageLoad { .. } | IrOp::ImageStore { .. } | IrOp::ImageAtomic { .. } | IrOp::ImageQuerySize { .. });
                    if image && (img.is_some() || (sampled && smp.is_some())) {
                        let id = i.id.0;
                        t.ir.key_sources.insert(id, (img, if sampled { smp } else { None }));
                    }
                }
            }
        }
        // Route assignments after the block's instructions (reference Translate.cpp:778-780).
        for a in &cfg_bb.assignments {
            let v = t.eval_expression(&graph, a.expression, 0);
            t.goto_vars.insert(a.variable, v);
        }
        t.ir.blocks[bi].terminator = match cfg_bb.terminator.kind {
            TerminatorKind::Return => IrTerminator::Return,
            TerminatorKind::Branch => IrTerminator::Branch(BlockId(
                cfg_bb.terminator.true_block.unwrap_or(bi as u32),
            )),
            TerminatorKind::ConditionalBranch => {
                // Reference Translate.cpp:796-801: the structured expression, else the native one.
                let cond = match cfg_bb.terminator.expression {
                    Some(e) => t.eval_expression(&graph, e, 0),
                    None => t.eval_branch_condition(cfg_bb.terminator.condition),
                };
                IrTerminator::CondBranch {
                    cond,
                    true_bb: BlockId(cfg_bb.terminator.true_block.unwrap_or(bi as u32)),
                    false_bb: BlockId(cfg_bb.terminator.false_block.unwrap_or(bi as u32)),
                    merge_bb: cfg_bb.terminator.merge_block.map(BlockId),
                }
            }
            TerminatorKind::IndirectBranch => {
                return Err(SafeReason::IndirectBranch {
                    pc: cfg_bb.end_pc.saturating_sub(4),
                });
            }
            TerminatorKind::Unsupported => {
                return Err(SafeReason::IrreducibleCfg { block: cfg_bb.id });
            }
        };
        exit_states[bi] = Some(t.snapshot_state());
    }

    // Patch back-edge incoming values into loop header Phi instructions.
    for pending in pending_phis {
        if let IrOp::Phi { incoming } = &mut t.ir.blocks[pending.block_idx].insts[pending.inst_idx].op
        {
            for pred in pending.missing_preds {
                if let Some(st) = &exit_states[pred as usize] {
                    let val = match pending.target {
                        PhiTarget::Sgpr(k) => st.sgpr.get(&k).copied().unwrap_or(t.zero_u32),
                        PhiTarget::Vgpr(k) => st.vgpr.get(&k).copied().unwrap_or(t.zero_u32),
                        PhiTarget::Scc => st.scc,
                        PhiTarget::Vcc => st.vcc,
                        PhiTarget::Exec => st.exec,
                        PhiTarget::M0 => st.m0,
                        PhiTarget::Goto(k) => st.goto_vars.get(&k).copied().unwrap_or(t.true_val),
                        PhiTarget::Mask(k) => st.masks.get(&k).copied().unwrap_or(match k {
                            MaskKey::Tb(_) | MaskKey::Tag(_) => t.false_val,
                            _ => t.zero_u32,
                        }),
                    };
                    incoming.push((BlockId(pred), val));
                }
            }
        }
    }

    // V_READLANEs of lanes written in a loop: resolvable once the loop Phis are complete; the
    // read becomes the written value (`x | 0`, folded later)
    t.phis_complete = true;
    let readlanes = std::mem::take(&mut t.readlanes);
    if !readlanes.is_empty() {
        let idom = ir_idoms(&t.ir);
        let block_of: HashMap<ValueId, (usize, usize)> = t
            .ir
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, b)| b.insts.iter().enumerate().map(move |(ii, i)| (i.id, (bi, ii))))
            .collect();
        for (r, src, lane) in readlanes {
            let Some(v) = t.written_lane(src, lane, &mut HashMap::new(), 0) else { continue };
            // the written value must dominate the read (SSA)
            let (Some(&(vb, vi)), Some(&(rb, ri))) = (block_of.get(&v), block_of.get(&r)) else { continue };
            let dominates = if vb == rb { vi < ri } else { ir_dominates(&idom, vb, rb) };
            if !dominates {
                continue;
            }
            let zero = t.zero_u32;
            if let Some(i) = t.ir.blocks[rb].insts.get_mut(ri) {
                i.op = IrOp::BitOr(v, zero);
            }
        }
    }
    let fin = exit_states
        .last()
        .and_then(Option::as_ref)
        .map(|st| FinalState {
            sgpr: st.sgpr.clone(),
            vgpr: st.vgpr.clone(),
            scc: Some(st.scc),
            vcc: Some(st.vcc),
            exec: Some(st.exec),
        })
        .unwrap_or_default();
    let mut ir = t.ir;
    psvi_shc_ir::merge_equivalent_resources(&mut ir);
    if config.run_optimizations {
        if config.keep_scalar_reads_split {
            psvi_shc_ir::opt::optimize_with(&mut ir, false);
        } else {
            optimize(&mut ir);
        }
    }
    Ok((ir, fin))
}

/// Immediate dominators of the IR blocks (block 0 is the entry; Cooper-Harvey-Kennedy over a
/// reverse post-order); `usize::MAX` for unreachable blocks.
fn ir_idoms(ir: &IrProgram) -> Vec<usize> {
    let n = ir.blocks.len();
    let succ = |b: usize| -> Vec<usize> {
        match &ir.blocks[b].terminator {
            IrTerminator::Branch(t) => vec![t.0 as usize],
            IrTerminator::CondBranch { true_bb, false_bb, .. } => vec![true_bb.0 as usize, false_bb.0 as usize],
            IrTerminator::Return => vec![],
        }
        .into_iter()
        .filter(|&s| s < n)
        .collect()
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for s in succ(b) {
            preds[s].push(b);
        }
    }
    // reverse post-order
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    if n > 0 {
        seen[0] = true;
        stack.push((0, 0));
    }
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let ss = succ(b);
        if *i < ss.len() {
            let s = ss[*i];
            *i += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    let mut idom = vec![usize::MAX; n];
    if n > 0 {
        idom[0] = 0;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = idom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

fn ir_dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    for _ in 0..idom.len() + 1 {
        if a == b {
            return true;
        }
        let up = idom.get(b).copied().unwrap_or(usize::MAX);
        if up == usize::MAX || up == b {
            return false;
        }
        b = up;
    }
    false
}

impl Translator<'_> {
    fn snapshot_state(&self) -> RegState {
        RegState {
            sgpr: self.sgpr.clone(),
            vgpr: self.vgpr.clone(),
            srt_origin: self.srt_origin.clone(),
            scc: self.scc,
            vcc: self.vcc,
            exec: self.exec,
            m0: self.m0,
            goto_vars: self.goto_vars.clone(),
            masks: self.masks.clone(),
        }
    }

    /// Evaluates a structured-graph condition expression (reference Translate.cpp:765-777).
    fn eval_expression(&mut self, graph: &Graph, index: u32, depth: u32) -> ValueId {
        let Some(e) = graph.expressions.get(index as usize).copied() else { return self.true_val };
        if depth > 64 {
            return self.true_val;
        }
        let bb = self.cur_bb;
        match e.op {
            ExprOp::Constant => {
                if e.lhs != 0 {
                    self.true_val
                } else {
                    self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false))
                }
            }
            ExprOp::Variable => match self.goto_vars.get(&e.lhs) {
                Some(&v) => v,
                None => self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false)),
            },
            ExprOp::Native => self.eval_branch_condition(e.native),
            ExprOp::Not => {
                let v = self.eval_expression(graph, e.lhs, depth + 1);
                self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::BoolNot(v))
            }
            ExprOp::Or => {
                let a = self.eval_expression(graph, e.lhs, depth + 1);
                let b = self.eval_expression(graph, e.rhs, depth + 1);
                self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::BoolOr(a, b))
            }
        }
    }

    fn restore_state(&mut self, st: &RegState) {
        self.sgpr = st.sgpr.clone();
        self.vgpr = st.vgpr.clone();
        self.srt_origin = st.srt_origin.clone();
        self.scc = st.scc;
        self.vcc = st.vcc;
        self.exec = st.exec;
        self.m0 = st.m0;
        self.goto_vars = st.goto_vars.clone();
        self.masks = st.masks.clone();
    }

    fn init_stage_inputs(&mut self) {
        let bb = self.cur_bb;
        // user data starts at the stage's user-data base SGPR (reference Translate.cpp:1135-1143:
        // GetUserData(base + index) into s[base + index]); GetUserData carries the register
        let base = self.cfg.user_data_base;
        for i in 0..self.cfg.user_data_count.min(32) {
            let reg = base + i;
            if reg >= 106 {
                break;
            }
            let v = self
                .ir
                .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(reg));
            self.sgpr.insert(reg, v);
            self.srt_origin.insert(reg, SrtOrigin::UserData(reg));
        }
        match self.cfg.stage {
            Stage::Compute => self.init_compute_inputs(),
            Stage::Vertex | Stage::Local => {
                let vid = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetVertexId);
                let iid = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetInstanceId);
                self.vgpr.insert(0, vid);
                self.vgpr.insert(1, iid);
            }
            Stage::Pixel => {
                for axis in 0..4u8 {
                    let c = self.ir.emit(
                        bb,
                        IrType::F32,
                        Uniformity::Varying,
                        IrOp::GetFragCoord(axis),
                    );
                    let bits = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitcastF32ToU32(c),
                    );
                    self.vgpr.insert(u32::from(axis), bits);
                }
            }
            Stage::Mesh => self.init_mesh_inputs(), // mesh stage (SHCMESH)
            _ => {}
        }
    }

    fn eval_branch_condition(&mut self, cond: BranchCondition) -> ValueId {
        match cond {
            BranchCondition::Always => self.true_val,
            BranchCondition::SccNonZero => self.scc,
            BranchCondition::SccZero => self.ir.emit(
                self.cur_bb,
                IrType::Bool,
                Uniformity::Uniform,
                IrOp::BoolNot(self.scc),
            ),
            // wave votes (reference AddBranchCondition / ConditionRef, Translate.cpp:742-763):
            // nonzero = any lane, zero = not any lane
            BranchCondition::VccNonZero => self.wave_any(self.vcc),
            BranchCondition::VccZero => {
                let a = self.wave_any(self.vcc);
                self.bool_u(IrOp::BoolNot(a))
            }
            BranchCondition::ExecNonZero | BranchCondition::SubvectorLoopBegin => self.wave_any(self.exec),
            BranchCondition::ExecZero | BranchCondition::SubvectorLoopEnd => {
                let a = self.wave_any(self.exec);
                self.bool_u(IrOp::BoolNot(a))
            }
        }
    }

    fn emit_bool(&mut self, op: IrOp) -> ValueId {
        self.ir.emit(self.cur_bb, IrType::Bool, Uniformity::Varying, op)
    }

    fn emit_u32(&mut self, op: IrOp) -> ValueId {
        self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Varying, op)
    }

    /// This lane's bit of a wave mask held as two 32-bit words (reference `ThreadBit`).
    fn thread_bit(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        let lane = self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
        let c31 = self.const_u32(31);
        let word = if self.cfg.wave_size == 64 {
            let c32 = self.const_u32(32);
            let low = self.emit_bool(IrOp::CmpLtU(lane, c32));
            self.emit_u32(IrOp::Select { cond: low, if_true: lo, if_false: hi })
        } else {
            lo
        };
        let sh = self.emit_u32(IrOp::BitAnd(lane, c31));
        let shifted = self.emit_u32(IrOp::LShr(word, sh));
        let one = self.const_u32(1);
        let bit = self.emit_u32(IrOp::BitAnd(shifted, one));
        self.emit_bool(IrOp::CmpNe(bit, self.zero_u32))
    }

    fn mask_default(&self, k: MaskKey) -> ValueId {
        match k {
            MaskKey::Tb(_) | MaskKey::Tag(_) => self.false_val,
            _ => self.zero_u32,
        }
    }

    fn mget(&self, k: MaskKey) -> ValueId {
        self.masks.get(&k).copied().unwrap_or_else(|| self.mask_default(k))
    }

    fn mset(&mut self, k: MaskKey, v: ValueId) {
        self.masks.insert(k, v);
    }

    fn exec_operand() -> Operand {
        Operand { kind: OperandKind::ExecLo, ..Operand::default() }
    }

    /// Ballot of a per-lane Boolean as the two mask words (reference `BallotMask`,
    /// Translate.cpp:117-121; the high word is zero in wave32).
    /// Compute entry registers from the dispatch's input info (reference Translate.cpp:1146-1216):
    /// thread ids in v0.., the enabled workgroup ids consecutively from the workgroup register,
    /// then the thread-group size word; lanes past the dispatch extent start inactive. Without
    /// input info: three thread ids and all group ids after the user data.
    fn init_compute_inputs(&mut self) {
        let bb = self.cur_bb;
        let Some(ci) = self.cfg.compute.inputs else {
            let wg_base = self.cfg.user_data_base + self.cfg.user_data_count;
            for axis in 0..3u8 {
                let v = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetWorkgroupId(axis));
                self.sgpr.insert(wg_base + u32::from(axis), v);
            }
            for axis in 0..3u8 {
                let v = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(axis));
                self.vgpr.insert(u32::from(axis), v);
            }
            return;
        };
        let [sx, sy, sz] = self.cfg.compute.workgroup_size;
        let total = sx.max(1) * sy.max(1) * sz.max(1);
        let wave = if self.cfg.wave_size == 0 { 64 } else { self.cfg.wave_size };
        if ci.host_subgroup_size != 0 && ci.host_subgroup_size != wave {
            // the reference emits a wider guest wave as host-sized halves and numbers guest lanes
            // inside a wider host subgroup (EmitGuestLane, spirvEmitterHelpers.cpp:115-128): only
            // wave-level operations see the difference (the emitter checks for live ones)
            self.ir.host_subgroup_size = ci.host_subgroup_size;
        }
        for index in 0..ci.thread_ids_num {
            let v = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(index as u8));
            self.vgpr.insert(index, v);
        }
        let mut reg = ci.workgroup_register;
        for axis in 0..3u8 {
            if ci.group_id[usize::from(axis)] {
                let v = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetWorkgroupId(axis));
                self.sgpr.insert(reg, v);
                reg += 1;
            }
        }
        if ci.tg_size_en {
            // waves | wave id << 20 | (wave id == 0) << 31
            let waves = total.div_ceil(wave).min(0x3f);
            let lx = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
            let ly = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(1));
            let lz = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(2));
            let cx = self.const_u32(sx.max(1));
            let cxy = self.const_u32(sx.max(1) * sy.max(1));
            let yy = self.u32_op(IrOp::IMul(ly, cx));
            let zz = self.u32_op(IrOp::IMul(lz, cxy));
            let s0 = self.u32_op(IrOp::IAdd(lx, yy));
            let index = self.u32_op(IrOp::IAdd(s0, zz));
            let shift = self.const_u32(wave.trailing_zeros());
            let wave_id = self.u32_op(IrOp::LShr(index, shift));
            let c20 = self.const_u32(20);
            let bits = self.u32_op(IrOp::Shl(wave_id, c20));
            let cw = self.const_u32(waves);
            let w = self.u32_op(IrOp::BitOr(bits, cw));
            let first = self.bool_u(IrOp::CmpEq(wave_id, self.zero_u32));
            let top = self.const_u32(0x8000_0000);
            let fb = self.u32_op(IrOp::Select { cond: first, if_true: top, if_false: self.zero_u32 });
            let word = self.u32_op(IrOp::BitOr(w, fb));
            // a per-wave value: uniform within the wave
            self.sgpr.insert(reg, word);
        }
        // lanes of the last wave past the workgroup start inactive, but only when the guest
        // wave runs as 32-lane halves: a full-width host wave spawns exactly the workgroup's
        // threads (reference frontend Translate.cpp:1146-1157). The halves emitter lowers the
        // flattened index per half, so each half drops its own lanes past the end.
        if wave == 64 && ci.host_subgroup_size == 32 && total % 64 != 0 {
            let idx = self
                .ir
                .emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(3));
            let total_c = self.const_u32(total);
            let lt = self.bool_u(IrOp::CmpLtU(idx, total_c));
            let e = self.exec;
            self.exec = self.bool_u(IrOp::BoolAnd(e, lt));
        }
        if ci.dispatch_thread_dimensions {
            let mut exec = self.exec;
            for axis in 0..3u8 {
                let g = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetGlobalInvocationId(axis));
                let e = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetDispatchThreadExtent(axis));
                let lt = self.bool_u(IrOp::CmpLtU(g, e));
                exec = self.bool_u(IrOp::BoolAnd(exec, lt));
            }
            self.exec = exec;
        }
    }

    /// Whether lane `lane` (0..wave) runs in EXEC: the bit of the EXEC ballot (reference
    /// EmitSourceLaneActive, spirvEmitterFlow.cpp:120-129: OpGroupNonUniformBallot +
    /// BallotBitExtract). A shuffle of a per-lane flag from an inactive lane is undefined (F3).
    fn source_lane_active(&mut self, lane: ValueId) -> ValueId {
        let e = self.exec;
        let [lo, hi] = self.ballot_words(e);
        let m31 = self.const_u32(31);
        let thirty_two = self.const_u32(32);
        let one = self.const_u32(1);
        let upper = self.bool_u(IrOp::CmpGeU(lane, thirty_two));
        let word = self.u32_op(IrOp::Select { cond: upper, if_true: hi, if_false: lo });
        let sh = self.u32_op(IrOp::BitAnd(lane, m31));
        let shifted = self.u32_op(IrOp::LShr(word, sh));
        let bit = self.u32_op(IrOp::BitAnd(shifted, one));
        self.bool_u(IrOp::CmpNe(bit, self.zero_u32))
    }

    fn ballot_words(&mut self, b: ValueId) -> [ValueId; 2] {
        self.ir.resources.uses_subgroup_ops = true;
        let bal = self.ir.emit(self.cur_bb, IrType::Vec4U32, Uniformity::Uniform, IrOp::SubgroupBallot(b));
        let lo = self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: bal, index: 0 });
        let hi = if self.cfg.wave_size == 64 {
            self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: bal, index: 1 })
        } else {
            self.zero_u32
        };
        [lo, hi]
    }

    /// The ballot word of a per-lane Boolean for the calling lane's 32-lane half
    /// (reference EmitPermuteU32's ballot_word: ballot(p)[lane >> 5]).
    fn ballot_half_word(&mut self, b: ValueId, upper: ValueId) -> ValueId {
        let [lo, hi] = self.ballot_words(b);
        self.u32_op(IrOp::Select { cond: upper, if_true: hi, if_false: lo })
    }

    /// Mask words of a VALU mask result (reference `VectorMask`, Translate.cpp:127-134: pixel
    /// words exclude helper lanes by AND with the EXEC words).
    fn vector_mask(&mut self, b: ValueId) -> [ValueId; 2] {
        let mut m = self.ballot_words(b);
        if self.cfg.stage == Stage::Pixel {
            let (el, eh) = (self.mget(MaskKey::ExecLo), self.mget(MaskKey::ExecHi));
            m = [self.u32_op(IrOp::BitAnd(m[0], el)), self.u32_op(IrOp::BitAnd(m[1], eh))];
        }
        m
    }

    fn u32_op(&mut self, op: IrOp) -> ValueId {
        self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Uniform, op)
    }

    fn bool_u(&mut self, op: IrOp) -> ValueId {
        self.ir.emit(self.cur_bb, IrType::Bool, Uniformity::Uniform, op)
    }

    /// Wave vote: true when the Boolean holds in any active invocation (reference
    /// `ConditionRef`, spirvEmitterFlow.cpp:886-925: Ballot(p) != 0 over all words).
    fn wave_any(&mut self, b: ValueId) -> ValueId {
        if b == self.true_val || b == self.false_val {
            return b;
        }
        self.ir.resources.uses_subgroup_ops = true;
        let bal = self.ir.emit(self.cur_bb, IrType::Vec4U32, Uniformity::Uniform, IrOp::SubgroupBallot(b));
        let mut acc = None;
        for i in 0..4u8 {
            let w = self.u32_op(IrOp::ExtractElement { composite: bal, index: i });
            acc = Some(match acc {
                None => w,
                Some(a) => self.u32_op(IrOp::BitOr(a, w)),
            });
        }
        let acc = acc.unwrap_or(self.zero_u32);
        self.bool_u(IrOp::CmpNe(acc, self.zero_u32))
    }

    /// A 64-bit scalar operand as two words (reference `ReadU32Pair`, Translate.cpp:468-500).
    /// The (low, high) words of a double operand (reference ReadOperand F64, Translate.cpp:238-253):
    /// a literal constant fills the high word, absolute value and negation act on it.
    fn read_f64_words(&mut self, op: &Operand) -> [ValueId; 2] {
        let mut pair = if op.kind == OperandKind::LiteralConstant {
            [self.zero_u32, self.const_u32(op.value)]
        } else {
            self.read_pair(op)
        };
        if op.absolute {
            let m = self.const_u32(0x7fff_ffff);
            pair[1] = self.u32_op(IrOp::BitAnd(pair[1], m));
        }
        if op.negate {
            let m = self.const_u32(0x8000_0000);
            pair[1] = self.u32_op(IrOp::BitXor(pair[1], m));
        }
        pair
    }

    /// A double operation with a (low, high) word-pair result.
    fn f64_alu(&mut self, op: F64Op, args: Vec<ValueId>) -> [ValueId; 2] {
        let bb = self.cur_bb;
        self.ir.resources.uses_float64 = true;
        let v = self.ir.emit(bb, IrType::Vec2U32, Uniformity::Varying, IrOp::F64Alu { op, args });
        let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v, index: 0 });
        let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v, index: 1 });
        [lo, hi]
    }

    fn read_pair(&mut self, op: &Operand) -> [ValueId; 2] {
        match op.kind {
            OperandKind::Sgpr => [self.read_sgpr(op.reg), self.read_sgpr(op.reg + 1)],
            OperandKind::ExecLo => [self.mget(MaskKey::ExecLo), self.mget(MaskKey::ExecHi)],
            OperandKind::VccLo => [self.mget(MaskKey::VccLo), self.mget(MaskKey::VccHi)],
            OperandKind::IntegerInlineConstant => {
                let hi = if (op.value as i32) < 0 { u32::MAX } else { 0 };
                [self.const_u32(op.value), self.const_u32(hi)]
            }
            OperandKind::FloatInlineConstant => {
                // a float inline constant in a 64-bit integer context is its double conversion,
                // split into words (ReadU32Pair, Translate.cpp:477-483); 1/(2pi) carries the
                // precise double rather than the widened float
                let bits = if op.value == 0x3e22_f983 {
                    0x3fc4_5f30_6dc9_c882u64
                } else {
                    (f32::from_bits(op.value) as f64).to_bits()
                };
                [self.const_u32(bits as u32), self.const_u32((bits >> 32) as u32)]
            }
            OperandKind::LiteralConstant => [self.const_u32(op.value), self.zero_u32],
            // a VGPR pair's high word is the next register (ReadU32Pair, Translate.cpp:486-488)
            OperandKind::Vgpr => [self.read_vgpr(op.reg), self.read_vgpr(op.reg + 1)],
            // each aperture limit is its base plus 0xffffffff, with the aperture's high word
            // (ReadU32Pair, Translate.cpp:470-476; ShaderDecoder.h:14-15)
            OperandKind::SharedBase | OperandKind::SharedLimit => [self.read_u32(op), self.const_u32(0x8000_0000)],
            OperandKind::PrivateBase | OperandKind::PrivateLimit => [self.read_u32(op), self.const_u32(0x7000_0000)],
            _ => [self.read_u32(op), self.zero_u32],
        }
    }

    /// This lane's Boolean of a mask operand (reference `ReadMask`, Translate.cpp:625-653): an
    /// SGPR pair tagged as a lane mask yields its thread bit, otherwise its words are tested at
    /// the lane's bit.
    fn read_mask(&mut self, op: &Operand) -> ValueId {
        match op.kind {
            OperandKind::ExecLo | OperandKind::ExecHi => self.exec,
            OperandKind::VccLo => self.vcc,
            OperandKind::VccHi => {
                if self.cfg.wave_size == 32 {
                    let w = self.mget(MaskKey::VccHi);
                    self.thread_bit(w, self.zero_u32)
                } else {
                    self.vcc
                }
            }
            OperandKind::Scc => self.scc,
            OperandKind::VccZ => self.emit_bool(IrOp::BoolNot(self.vcc)),
            OperandKind::ExecZ => self.emit_bool(IrOp::BoolNot(self.exec)),
            OperandKind::Sgpr => {
                let lo = self.read_sgpr(op.reg);
                let hi = if self.cfg.wave_size == 64 { self.read_sgpr(op.reg + 1) } else { self.zero_u32 };
                let words_bit = self.thread_bit(lo, hi);
                let tag = self.mget(MaskKey::Tag(op.reg));
                if tag == self.false_val {
                    words_bit
                } else {
                    let tb = self.mget(MaskKey::Tb(op.reg));
                    if tag == self.true_val {
                        tb
                    } else {
                        self.emit_bool(IrOp::Select { cond: tag, if_true: tb, if_false: words_bit })
                    }
                }
            }
            OperandKind::LiteralConstant | OperandKind::IntegerInlineConstant | OperandKind::FloatInlineConstant => {
                let [lo, hi] = self.read_pair(op);
                self.thread_bit(lo, hi)
            }
            _ => {
                let v = self.read_u32(op);
                self.emit_bool(IrOp::CmpNe(v, self.zero_u32))
            }
        }
    }

    /// Whether a mask operand's per-lane Boolean is exact (reference `ReadMaskValid`,
    /// Translate.cpp:655-679).
    fn read_mask_valid(&mut self, op: &Operand) -> ValueId {
        match op.kind {
            OperandKind::LiteralConstant | OperandKind::IntegerInlineConstant | OperandKind::FloatInlineConstant => {
                let ones = op.value == u32::MAX && op.kind == OperandKind::IntegerInlineConstant;
                if op.value == 0 || ones { self.true_val } else { self.false_val }
            }
            OperandKind::Null => self.true_val,
            OperandKind::Sgpr => self.mget(MaskKey::Tag(op.reg)),
            OperandKind::ExecLo
            | OperandKind::ExecHi
            | OperandKind::VccLo
            | OperandKind::VccHi
            | OperandKind::VccZ
            | OperandKind::ExecZ
            | OperandKind::Scc => self.true_val,
            _ => self.false_val,
        }
    }

    /// Writes a lane mask: the per-lane Boolean and the words (reference `WriteMask`,
    /// Translate.cpp:681-730).
    fn write_mask(&mut self, dst: &Operand, value: ValueId, words: [ValueId; 2], write_64: bool) {
        match dst.kind {
            OperandKind::Sgpr => {
                let r = dst.reg;
                self.sgpr.insert(r, words[0]);
                self.srt_origin.remove(&r);
                self.mset(MaskKey::Tb(r), value);
                self.mset(MaskKey::Tag(r), self.true_val);
                if r > 0 {
                    self.mset(MaskKey::Tag(r - 1), self.false_val);
                }
                if write_64 || self.cfg.wave_size == 64 {
                    self.sgpr.insert(r + 1, words[1]);
                    self.srt_origin.remove(&(r + 1));
                    self.mset(MaskKey::Tb(r + 1), self.false_val);
                    self.mset(MaskKey::Tag(r + 1), self.false_val);
                }
            }
            OperandKind::ExecLo | OperandKind::ExecHi => {
                self.exec = value;
                self.mset(MaskKey::ExecLo, words[0]);
                self.mset(MaskKey::ExecHi, words[1]);
            }
            OperandKind::VccLo | OperandKind::VccHi => {
                if dst.kind == OperandKind::VccHi && !write_64 && self.cfg.wave_size == 32 {
                    self.write_raw_u32(dst, words[0]);
                    return;
                }
                self.vcc = value;
                self.mset(MaskKey::VccLo, words[0]);
                if write_64 || self.cfg.wave_size == 64 {
                    self.mset(MaskKey::VccHi, words[1]);
                }
            }
            OperandKind::Scc => self.scc = value,
            _ => {
                self.write_raw_u32(dst, words[0]);
                let hi = Operand { reg: dst.reg + 1, ..*dst };
                self.write_raw_u32(&hi, words[1]);
            }
        }
    }

    /// Writes a 64-bit scalar value (reference `WriteU32Pair`, Translate.cpp:587-609): EXEC and
    /// VCC also get the per-lane Boolean of the words.
    fn write_pair(&mut self, dst: &Operand, w: [ValueId; 2]) {
        match dst.kind {
            OperandKind::Null => {}
            OperandKind::ExecLo => {
                self.exec = self.thread_bit(w[0], w[1]);
                self.mset(MaskKey::ExecLo, w[0]);
                self.mset(MaskKey::ExecHi, w[1]);
            }
            OperandKind::VccLo => {
                self.vcc = self.thread_bit(w[0], w[1]);
                self.mset(MaskKey::VccLo, w[0]);
                self.mset(MaskKey::VccHi, w[1]);
            }
            _ => {
                self.write_raw_u32(dst, w[0]);
                let hi = Operand { reg: dst.reg + 1, ..*dst };
                self.write_raw_u32(&hi, w[1]);
            }
        }
    }

    /// A 32-bit scalar write (reference `WriteRawU32`, Translate.cpp:312-360): an SGPR loses
    /// its mask provenance; a half of EXEC/VCC updates the per-lane Boolean from the words.
    fn write_raw_u32(&mut self, dst: &Operand, val: ValueId) {
        match dst.kind {
            OperandKind::Sgpr => {
                self.sgpr.insert(dst.reg, val);
                self.srt_origin.remove(&dst.reg);
                if self.masks.contains_key(&MaskKey::Tag(dst.reg)) {
                    self.mset(MaskKey::Tag(dst.reg), self.false_val);
                }
                if dst.reg > 0 && self.masks.contains_key(&MaskKey::Tag(dst.reg - 1)) {
                    self.mset(MaskKey::Tag(dst.reg - 1), self.false_val);
                }
            }
            OperandKind::VccLo => {
                self.mset(MaskKey::VccLo, val);
                let hi = self.mget(MaskKey::VccHi);
                self.vcc = self.thread_bit(val, hi);
            }
            OperandKind::VccHi => {
                self.mset(MaskKey::VccHi, val);
                let lo = self.mget(MaskKey::VccLo);
                self.vcc = self.thread_bit(lo, val);
            }
            OperandKind::ExecLo => {
                self.mset(MaskKey::ExecLo, val);
                let hi = self.mget(MaskKey::ExecHi);
                self.exec = self.thread_bit(val, hi);
            }
            OperandKind::ExecHi => {
                self.mset(MaskKey::ExecHi, val);
                let lo = self.mget(MaskKey::ExecLo);
                self.exec = self.thread_bit(lo, val);
            }
            OperandKind::Scc => {
                self.scc = if self.ir.value_type(val) == Some(IrType::Bool) {
                    val
                } else {
                    self.bool_u(IrOp::CmpNe(val, self.zero_u32))
                };
            }
            OperandKind::M0 => self.m0 = val,
            _ => {}
        }
    }

    /// An operand's raw bits for a 16-bit read (reference `Read16LaneBits`, Translate.cpp:546-556):
    /// an inline float constant is encoded at the operand's 16-bit width (f16 bits in the low
    /// word, 1/(2*pi) as 0x3118) before OP_SEL or SDWA selects a lane; anything else is read as
    /// its 32 bits.
    fn read_16bit_source(&mut self, op: &Operand) -> ValueId {
        if op.kind == OperandKind::FloatInlineConstant {
            let v = op.value;
            let bits = if v == 0x3e22_f983 {
                0x3118
            } else {
                ((v >> 16) & 0x8000) | ((((v >> 23) & 0xff).wrapping_sub(112)) << 10)
            };
            return self.const_u32(bits);
        }
        self.read_u32(op)
    }

    /// A source of the scalar f16 ALU group: 16-bit (inline floats f16-encoded) except a
    /// V_MAD_MIX source whose OP_SEL_HI selects f32 (reference `ReadMixF32`, Translate.cpp:521-530).
    fn read_f16_source(&mut self, op: &Operand, opcode: Opcode) -> ValueId {
        if matches!(opcode, Opcode::VMadMixloF16 | Opcode::VMadMixhiF16) && !op.op_sel_hi {
            return self.read_u32(op);
        }
        self.read_16bit_source(op)
    }

    /// The operand's selected 16-bit lane as 32 bits, sign- or zero-extended (reference
    /// `ReadU16AsU32`/`ReadU16LaneAsU32`, Translate.cpp:363-400): byte lanes for SDWA
    /// selectors 0-3, the high word for selector 5 or an OP_SEL source, else the low word.
    fn read_u16_lane(&mut self, op: &Operand, sign: bool) -> ValueId {
        let raw = self.read_16bit_source(op);
        let bb = self.cur_bb;
        let (off, width) = if op.sdwa_sel <= 3 {
            (op.sdwa_sel * 8, 8)
        } else if op.sdwa_sel == 5 || (op.sdwa_sel == 6 && op.op_sel) {
            (16, 16)
        } else {
            (0, 16)
        };
        let offset = self.const_u32(off);
        let count = self.const_u32(width);
        if sign {
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldExtractS { base: raw, offset, count })
        } else {
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldExtractU { base: raw, offset, count })
        }
    }

    /// The operand's selected f16 lane widened to f32 (reference `ReadF16AsF32`): the high word
    /// for OP_SEL sources, with the operand's negate/absolute modifiers applied.
    fn read_f16_lane(&mut self, op: &Operand, high: bool) -> ValueId {
        let bb = self.cur_bb;
        let raw = self.read_16bit_source(op);
        let mut f = if high {
            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Hi(raw))
        } else {
            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(raw))
        };
        if op.absolute {
            f = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(f));
        }
        if op.negate {
            f = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(f));
        }
        f
    }

    /// An f16 result write (reference `WriteF16`): round to nearest even, merge into the
    /// destination's selected half.
    fn write_f16_lane(&mut self, dst: &Operand, val: ValueId) {
        let bits = self.f16_rte(val);
        self.write16_bits(dst, bits);
    }

    /// A 16-bit result write (reference `Write16Bits`, Translate.cpp:437-450): the destination's
    /// selected half is replaced and the other preserved; an explicit full-dword SDWA selector
    /// zero-extends instead.
    fn write16_bits(&mut self, dst: &Operand, val: ValueId) {
        let bb = self.cur_bb;
        if dst.explicit_sdwa_dst && dst.sdwa_sel == 6 {
            let m = self.const_u32(0xffff);
            let z = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(val, m));
            self.set_vgpr(dst.reg, z);
            return;
        }
        let bit_off = if dst.sdwa_sel == 5 { 16 } else { 0 };
        let off_v = self.const_u32(bit_off);
        let cnt_v = self.const_u32(16);
        let old = self.read_vgpr(dst.reg);
        let merged = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldInsert {
            base: old,
            insert: val,
            offset: off_v,
            count: cnt_v,
        });
        self.set_vgpr(dst.reg, merged);
    }

    /// `select(mask, 1, 0)` (reference `ConditionBit`, Translate.cpp:621-623).
    fn condition_bit(&mut self, op: &Operand) -> ValueId {
        let m = self.read_mask(op);
        let one = self.const_u32(1);
        self.emit_u32(IrOp::Select { cond: m, if_true: one, if_false: self.zero_u32 })
    }

    /// VALU mask results only set lanes enabled by the incoming EXEC (reference
    /// `WriteVectorMask`, Translate.cpp:732-738); for V_CMPX this makes EXEC = EXEC & result.
    fn write_vector_mask(&mut self, dst: &Operand, value: ValueId) {
        let active = self.emit_bool(IrOp::BoolAnd(self.exec, value));
        let words = self.vector_mask(active);
        self.write_mask(dst, active, words, false);
    }

    /// V_CMPX: EXEC &= result, per lane and in the words.
    fn write_cmpx(&mut self, value: ValueId) {
        self.write_vector_mask(&Self::exec_operand(), value);
    }

    /// 64-bit scalar mask instructions with the reference's word + per-lane model; returns
    /// false for any other opcode.
    fn translate_mask_inst(&mut self, inst: &Instruction) -> bool {
        use Opcode as O;
        #[derive(Clone, Copy)]
        enum L {
            And,
            Or,
            Xor,
        }
        let is_exec_or_vcc =
            |o: &Operand| matches!(o.kind, OperandKind::ExecLo | OperandKind::ExecHi | OperandKind::VccLo | OperandKind::VccHi);
        // (logical op, negate rhs, negate result, unary not)
        let u64_mask = match inst.opcode {
            O::SAndB64 => Some((L::And, false, false, false)),
            O::SAndn2B64 => Some((L::And, true, false, false)),
            O::SOrB64 => Some((L::Or, false, false, false)),
            O::SOrn2B64 => Some((L::Or, true, false, false)),
            O::SXorB64 => Some((L::Xor, false, false, false)),
            O::SNandB64 => Some((L::And, false, true, false)),
            O::SNorB64 => Some((L::Or, false, true, false)),
            O::SXnorB64 => Some((L::Xor, false, true, false)),
            O::SNotB64 => Some((L::And, false, false, true)),
            _ => None,
        };
        let lane_op = |t: &mut Self, l: L, a: ValueId, b: ValueId| -> ValueId {
            t.emit_bool(match l {
                L::And => IrOp::BoolAnd(a, b),
                L::Or => IrOp::BoolOr(a, b),
                L::Xor => IrOp::BoolXor(a, b),
            })
        };
        let word_op = |t: &mut Self, l: L, a: ValueId, b: ValueId| -> ValueId {
            t.u32_op(match l {
                L::And => IrOp::BitAnd(a, b),
                L::Or => IrOp::BitOr(a, b),
                L::Xor => IrOp::BitXor(a, b),
            })
        };
        if let Some((l, neg_rhs, neg_res, unary)) = u64_mask {
            // reference S_U64_MASK, Integer.cpp:73-129
            let lane = if unary {
                let m = self.read_mask(&inst.src0);
                self.emit_bool(IrOp::BoolNot(m))
            } else {
                let a = self.read_mask(&inst.src0);
                let mut b = self.read_mask(&inst.src1);
                if neg_rhs {
                    b = self.emit_bool(IrOp::BoolNot(b));
                }
                let r = lane_op(self, l, a, b);
                if neg_res { self.emit_bool(IrOp::BoolNot(r)) } else { r }
            };
            let lhs = self.read_pair(&inst.src0);
            let res = if unary {
                [self.u32_op(IrOp::BitNot(lhs[0])), self.u32_op(IrOp::BitNot(lhs[1]))]
            } else {
                let rhs = self.read_pair(&inst.src1);
                let mut out = [self.zero_u32; 2];
                for c in 0..2 {
                    let r = if neg_rhs { self.u32_op(IrOp::BitNot(rhs[c])) } else { rhs[c] };
                    let v = word_op(self, l, lhs[c], r);
                    out[c] = if neg_res { self.u32_op(IrOp::BitNot(v)) } else { v };
                }
                out
            };
            if is_exec_or_vcc(&inst.dst) || is_exec_or_vcc(&inst.src0) || (!unary && is_exec_or_vcc(&inst.src1)) {
                self.write_mask(&inst.dst, lane, res, true);
            } else {
                let mut valid = self.read_mask_valid(&inst.src0);
                if !unary {
                    let v1 = self.read_mask_valid(&inst.src1);
                    valid = if valid == self.false_val || v1 == self.false_val {
                        self.false_val
                    } else {
                        self.bool_u(IrOp::BoolAnd(valid, v1))
                    };
                }
                self.write_pair(&inst.dst, res);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.mset(MaskKey::Tb(inst.dst.reg), lane);
                    self.mset(MaskKey::Tag(inst.dst.reg), valid);
                }
            }
            let or = self.u32_op(IrOp::BitOr(res[0], res[1]));
            self.scc = self.bool_u(IrOp::CmpNe(or, self.zero_u32));
            return true;
        }
        // S_*_SAVEEXEC (reference S_SAVEEXEC, Control.cpp:35-88):
        // (logical op, negate source, negate exec, 64-bit, negate result). ANDN2/ORN2 negate EXEC
        // (EXEC = S0 op ~EXEC), ANDN1/ORN1 negate S0 (reference Scalar.cpp:45-63, 75-94 with
        // S_SAVEEXEC(op, negate_exec, negate_source, ...), Control.cpp:48-89)
        let save = match inst.opcode {
            O::SAndSaveexecB32 => Some((L::And, false, false, false, false)),
            O::SOrSaveexecB32 => Some((L::Or, false, false, false, false)),
            O::SXorSaveexecB32 => Some((L::Xor, false, false, false, false)),
            O::SAndn2SaveexecB32 => Some((L::And, false, true, false, false)),
            O::SOrn2SaveexecB32 => Some((L::Or, false, true, false, false)),
            O::SNandSaveexecB32 => Some((L::And, false, false, false, true)),
            O::SNorSaveexecB32 => Some((L::Or, false, false, false, true)),
            O::SXnorSaveexecB32 => Some((L::Xor, false, false, false, true)),
            O::SAndn1SaveexecB32 => Some((L::And, true, false, false, false)),
            O::SOrn1SaveexecB32 => Some((L::Or, true, false, false, false)),
            O::SAndSaveexecB64 => Some((L::And, false, false, true, false)),
            O::SOrSaveexecB64 => Some((L::Or, false, false, true, false)),
            O::SXorSaveexecB64 => Some((L::Xor, false, false, true, false)),
            O::SAndn2SaveexecB64 => Some((L::And, false, true, true, false)),
            O::SOrn2SaveexecB64 => Some((L::Or, false, true, true, false)),
            O::SNandSaveexecB64 => Some((L::And, false, false, true, true)),
            O::SNorSaveexecB64 => Some((L::Or, false, false, true, true)),
            O::SXnorSaveexecB64 => Some((L::Xor, false, false, true, true)),
            O::SAndn1SaveexecB64 => Some((L::And, true, false, true, false)),
            O::SOrn1SaveexecB64 => Some((L::Or, true, false, true, false)),
            _ => None,
        };
        if let Some((l, neg_src, neg_exec, wide, neg_res)) = save {
            let combine = |t: &mut Self, ex: ValueId, src: ValueId| -> ValueId {
                let a = if neg_exec { t.u32_op(IrOp::BitNot(ex)) } else { ex };
                let b = if neg_src { t.u32_op(IrOp::BitNot(src)) } else { src };
                let r = word_op(t, l, a, b);
                if neg_res { t.u32_op(IrOp::BitNot(r)) } else { r }
            };
            if !wide {
                let old = self.mget(MaskKey::ExecLo);
                let src = self.read_u32(&inst.src0);
                let res = combine(self, old, src);
                self.write_raw_u32(&inst.dst, old);
                self.write_raw_u32(&Self::exec_operand(), res);
                self.scc = self.bool_u(IrOp::CmpNe(res, self.zero_u32));
                return true;
            }
            let old = self.exec;
            let src = self.read_mask(&inst.src0);
            let lhs = if neg_exec { self.emit_bool(IrOp::BoolNot(old)) } else { old };
            let rhs = if neg_src { self.emit_bool(IrOp::BoolNot(src)) } else { src };
            let src_w = self.read_pair(&inst.src0);
            let old_w = [self.mget(MaskKey::ExecLo), self.mget(MaskKey::ExecHi)];
            let w = [combine(self, old_w[0], src_w[0]), combine(self, old_w[1], src_w[1])];
            self.write_mask(&inst.dst, old, old_w, true);
            let mut pred = lane_op(self, l, lhs, rhs);
            if neg_res {
                pred = self.emit_bool(IrOp::BoolNot(pred));
            }
            self.write_mask(&Self::exec_operand(), pred, w, false);
            let or = self.u32_op(IrOp::BitOr(w[0], w[1]));
            self.scc = self.bool_u(IrOp::CmpNe(or, self.zero_u32));
            return true;
        }
        match inst.opcode {
            O::SMovB64 => {
                // reference S_MOV_B64, Control.cpp:286-312
                let mask_source = matches!(inst.src0.kind, OperandKind::Sgpr | OperandKind::ExecLo | OperandKind::VccLo);
                let src_mask = if mask_source {
                    let m = if inst.src0.kind == OperandKind::VccLo { self.vcc } else { self.read_mask(&inst.src0) };
                    Some((m, self.read_mask_valid(&inst.src0)))
                } else {
                    None
                };
                let w = self.read_pair(&inst.src0);
                self.write_pair(&inst.dst, w);
                if let Some((m, valid)) = src_mask {
                    match inst.dst.kind {
                        OperandKind::ExecLo => self.exec = m,
                        OperandKind::VccLo => self.vcc = m,
                        OperandKind::Sgpr => {
                            self.mset(MaskKey::Tb(inst.dst.reg), m);
                            self.mset(MaskKey::Tag(inst.dst.reg), valid);
                        }
                        _ => {}
                    }
                }
                // keep SRT pointer provenance of a plain pair copy
                if inst.src0.kind == OperandKind::Sgpr && inst.dst.kind == OperandKind::Sgpr {
                    for i in 0..2 {
                        if let Some(o) = self.srt_origin.get(&(inst.src0.reg + i)).cloned() {
                            self.srt_origin.insert(inst.dst.reg + i, o);
                        }
                    }
                }
                true
            }
            O::SCselectB64 => {
                // reference ScalarSelect64, Control.cpp:255-282
                let c = self.scc;
                let lhs = self.read_pair(&inst.src0);
                let rhs = self.read_pair(&inst.src1);
                let ma = self.read_mask(&inst.src0);
                let mb = self.read_mask(&inst.src1);
                let sel_mask = self.emit_bool(IrOp::Select { cond: c, if_true: ma, if_false: mb });
                let va = self.read_mask_valid(&inst.src0);
                let vb = self.read_mask_valid(&inst.src1);
                let sel_valid = self.bool_u(IrOp::Select { cond: c, if_true: va, if_false: vb });
                let w = [
                    self.u32_op(IrOp::Select { cond: c, if_true: lhs[0], if_false: rhs[0] }),
                    self.u32_op(IrOp::Select { cond: c, if_true: lhs[1], if_false: rhs[1] }),
                ];
                self.write_pair(&inst.dst, w);
                match inst.dst.kind {
                    OperandKind::ExecLo => self.exec = sel_mask,
                    OperandKind::VccLo => self.vcc = sel_mask,
                    OperandKind::Sgpr => {
                        self.mset(MaskKey::Tb(inst.dst.reg), sel_mask);
                        self.mset(MaskKey::Tag(inst.dst.reg), sel_valid);
                    }
                    _ => {}
                }
                true
            }
            O::SBcnt1I32B64 | O::SBcnt0I32B64 => {
                // reference Scalar.cpp:240-252
                let mut v = self.read_pair(&inst.src0);
                if inst.opcode == O::SBcnt0I32B64 {
                    v = [self.u32_op(IrOp::BitNot(v[0])), self.u32_op(IrOp::BitNot(v[1]))];
                }
                let lo = self.u32_op(IrOp::BitCount(v[0]));
                let hi = self.u32_op(IrOp::BitCount(v[1]));
                let r = self.u32_op(IrOp::IAdd(lo, hi));
                self.write_raw_u32(&inst.dst, r);
                self.scc = self.bool_u(IrOp::CmpNe(r, self.zero_u32));
                true
            }
            O::SFf1I32B64 | O::SFf0I32B64 => {
                // first set (clear) bit of the 64-bit value, -1 if none
                let mut v = self.read_pair(&inst.src0);
                if inst.opcode == O::SFf0I32B64 {
                    v = [self.u32_op(IrOp::BitNot(v[0])), self.u32_op(IrOp::BitNot(v[1]))];
                }
                let lo_l = self.u32_op(IrOp::FindILsb(v[0]));
                let hi_l = self.u32_op(IrOp::FindILsb(v[1]));
                let c32 = self.const_u32(32);
                let hi_p = self.u32_op(IrOp::IAdd(hi_l, c32));
                let hi_nz = self.bool_u(IrOp::CmpNe(v[1], self.zero_u32));
                let none = self.const_u32(u32::MAX);
                let hi_r = self.u32_op(IrOp::Select { cond: hi_nz, if_true: hi_p, if_false: none });
                let lo_nz = self.bool_u(IrOp::CmpNe(v[0], self.zero_u32));
                let r = self.u32_op(IrOp::Select { cond: lo_nz, if_true: lo_l, if_false: hi_r });
                self.write_raw_u32(&inst.dst, r);
                true
            }
            O::SCmpEqU64 | O::SCmpLgU64 => {
                let a = self.read_pair(&inst.src0);
                let b = self.read_pair(&inst.src1);
                let e0 = self.bool_u(IrOp::CmpEq(a[0], b[0]));
                let e1 = self.bool_u(IrOp::CmpEq(a[1], b[1]));
                let eq = self.bool_u(IrOp::BoolAnd(e0, e1));
                self.scc = if inst.opcode == O::SCmpEqU64 { eq } else { self.bool_u(IrOp::BoolNot(eq)) };
                true
            }
            _ => false,
        }
    }

    /// Floating-point class test of `bits` against the class mask (reference
    /// `EmitClassMaskBits`, spirvEmitterAluHelpers.cpp:32-86).
    fn class_mask(&mut self, bits: ValueId, mask: ValueId, half: bool) -> ValueId {
        let (sign_m, exp_m, man_m, quiet_m) =
            if half { (0x8000u32, 0x7c00u32, 0x03ffu32, 0x0200u32) } else { (0x8000_0000, 0x7f80_0000, 0x007f_ffff, 0x0040_0000) };
        let c = |t: &mut Self, v: u32| t.const_u32(v);
        let and = |t: &mut Self, a: ValueId, m: u32| {
            let k = t.const_u32(m);
            t.emit_u32(IrOp::BitAnd(a, k))
        };
        let sign_bits = and(self, bits, sign_m);
        let abs_bits = and(self, bits, sign_m - 1);
        let exp_bits = and(self, abs_bits, exp_m);
        let man_bits = and(self, abs_bits, man_m);
        let quiet_bits = and(self, man_bits, quiet_m);
        let z = self.zero_u32;
        let sign = self.emit_bool(IrOp::CmpNe(sign_bits, z));
        let positive = self.emit_bool(IrOp::BoolNot(sign));
        let exp_zero = self.emit_bool(IrOp::CmpEq(exp_bits, z));
        let exp_nonzero = self.emit_bool(IrOp::BoolNot(exp_zero));
        let em = c(self, exp_m);
        let exp_inf = self.emit_bool(IrOp::CmpEq(exp_bits, em));
        let finite = self.emit_bool(IrOp::BoolNot(exp_inf));
        let man_zero = self.emit_bool(IrOp::CmpEq(man_bits, z));
        let man_nonzero = self.emit_bool(IrOp::BoolNot(man_zero));
        let quiet = self.emit_bool(IrOp::CmpNe(quiet_bits, z));
        let not_quiet = self.emit_bool(IrOp::BoolNot(quiet));
        let nan_common = self.emit_bool(IrOp::BoolAnd(exp_inf, man_nonzero));
        let snan = self.emit_bool(IrOp::BoolAnd(nan_common, not_quiet));
        let qnan = self.emit_bool(IrOp::BoolAnd(nan_common, quiet));
        let inf = self.emit_bool(IrOp::BoolAnd(exp_inf, man_zero));
        let normal = self.emit_bool(IrOp::BoolAnd(exp_nonzero, finite));
        let denorm = self.emit_bool(IrOp::BoolAnd(exp_zero, man_nonzero));
        let zero = self.emit_bool(IrOp::CmpEq(abs_bits, z));
        let classes = [
            (snan, None),
            (qnan, None),
            (inf, Some(true)),
            (normal, Some(true)),
            (denorm, Some(true)),
            (zero, Some(true)),
            (zero, Some(false)),
            (denorm, Some(false)),
            (normal, Some(false)),
            (inf, Some(false)),
        ];
        let mut result = None;
        for (bit, (cls, neg)) in classes.into_iter().enumerate() {
            let cond = match neg {
                None => cls,
                Some(true) => self.emit_bool(IrOp::BoolAnd(cls, sign)),
                Some(false) => self.emit_bool(IrOp::BoolAnd(cls, positive)),
            };
            let mb = and(self, mask, 1u32 << bit);
            let set = self.emit_bool(IrOp::CmpNe(mb, z));
            let m = self.emit_bool(IrOp::BoolAnd(set, cond));
            result = Some(match result {
                None => m,
                Some(r) => self.emit_bool(IrOp::BoolOr(r, m)),
            });
        }
        result.unwrap_or(self.true_val)
    }

    fn read_sgpr(&mut self, reg: u32) -> ValueId {
        if reg >= self.cfg.user_data_base && reg < self.cfg.user_data_base + self.cfg.user_data_count {
            self.ir.resources.record_user_data(reg);
        }
        *self.sgpr.entry(reg).or_insert(self.zero_u32)
    }

    /// Memory stores and atomics emitted for one guest instruction run only in the lanes EXEC
    /// enables (the reference passes EXEC to every memory op, Memory.cpp:409-954): each is
    /// bracketed by `PredBegin(exec)` / `PredEnd`.
    fn predicate_memory_writes(&mut self, bi: usize, first: usize, exec: ValueId) {
        let needs = |op: &IrOp| {
            matches!(
                op,
                IrOp::BufferStore { .. }
                    | IrOp::BufferStoreFormat { .. }
                    | IrOp::BufferAtomic { .. }
                    | IrOp::BufferAtomic64 { .. }
                    | IrOp::DeviceAddrStore { .. }
                    | IrOp::SharedStore { .. }
                    | IrOp::SharedAtomic { .. }
                    | IrOp::SharedAtomic64 { .. }
                    | IrOp::ImageStore { .. }
                    | IrOp::ImageAtomic { .. }
                    | IrOp::DsBvhStackPushPop { .. }
            )
        };
        // Vec2U32: the 64-bit LDS compare-swap result (SharedAtomic64) is a memory write too
        let predicable = |ty: IrType| matches!(ty, IrType::Void | IrType::U32 | IrType::I32 | IrType::F32 | IrType::Vec2U32);
        let blk = &self.ir.blocks[bi];
        if !blk.insts[first..].iter().any(|i| needs(&i.op) && predicable(i.ty)) {
            return;
        }
        let tail: Vec<IrInst> = self.ir.blocks[bi].insts.drain(first..).collect();
        let bb = self.cur_bb;
        // an instruction the translator already predicated (PredBegin, op, PredEnd) keeps its
        // own, narrower condition (DS_APPEND/DS_CONSUME: one elected EXEC lane)
        let mut own = 0usize;
        for inst in tail {
            if matches!(inst.op, IrOp::PredBegin(_)) {
                own = 3;
            }
            let wrap = own == 0 && needs(&inst.op) && predicable(inst.ty);
            own = own.saturating_sub(1);
            if wrap {
                self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredBegin(exec));
            }
            self.ir.blocks[bi].insts.push(inst);
            if wrap {
                self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredEnd);
            }
        }
    }

    /// A VALU register write: only lanes enabled by EXEC take the new value (reference
    /// `WriteRawU32`, Translate.cpp:325-338, `Select(exec, value, old)`).
    fn set_vgpr(&mut self, reg: u32, val: ValueId) {
        let v = if self.exec == self.true_val {
            val
        } else {
            let old = self.read_vgpr(reg);
            if old == val {
                val
            } else {
                self.emit_u32(IrOp::Select { cond: self.exec, if_true: val, if_false: old })
            }
        };
        self.vgpr.insert(reg, v);
    }

    fn read_vgpr(&mut self, reg: u32) -> ValueId {
        *self.vgpr.entry(reg).or_insert(self.zero_u32)
    }

    /// Dword `i` of a scalar memory destination that is not an SGPR (VCC, EXEC, M0): the
    /// reference writes every destination dword through its scalar-register path
    /// (Memory.cpp scalar loads write `dst + i`).
    fn write_scalar_dword(&mut self, dst: &Operand, i: u32, val: ValueId) {
        let kind = match (dst.kind, i) {
            (k, 0) => k,
            (OperandKind::VccLo, 1) => OperandKind::VccHi,
            (OperandKind::ExecLo, 1) => OperandKind::ExecHi,
            _ => return,
        };
        let op = Operand { kind, ..*dst };
        self.write_operand(&op, val);
    }

    fn write_operand(&mut self, dst: &Operand, val: ValueId) {
        let bb = self.cur_bb;
        let final_val = if dst.explicit_sdwa_dst && dst.sdwa_sel != 6 && dst.kind == OperandKind::Vgpr
        {
            let (bit_off, bit_cnt) = match dst.sdwa_sel {
                0..=3 => (dst.sdwa_sel * 8, 8u32),
                4 => (0, 16),
                5 => (16, 16),
                _ => (0, 32),
            };
            let off_v = self.const_u32(bit_off);
            let cnt_v = self.const_u32(bit_cnt);
            match dst.sdwa_dst_unused {
                0 => {
                    // UNUSED_PAD: zero-extend into target byte/word
                    self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitFieldInsert {
                            base: self.zero_u32,
                            insert: val,
                            offset: off_v,
                            count: cnt_v,
                        },
                    )
                }
                1 => {
                    // UNUSED_SEXT: sign-extend the selected sub-word
                    let zero = self.zero_u32;
                    let sext = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitFieldExtractS {
                            base: val,
                            offset: zero,
                            count: cnt_v,
                        },
                    );
                    if bit_off == 0 {
                        sext
                    } else {
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(sext, off_v))
                    }
                }
                _ => {
                    // UNUSED_PRESERVE: keep untouched bits of destination VGPR
                    let old = self.read_vgpr(dst.reg);
                    self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitFieldInsert {
                            base: old,
                            insert: val,
                            offset: off_v,
                            count: cnt_v,
                        },
                    )
                }
            }
        } else {
            val
        };

        let is_mask_dst = matches!(
            dst.kind,
            OperandKind::Sgpr | OperandKind::VccLo | OperandKind::VccHi | OperandKind::ExecLo | OperandKind::ExecHi
        );
        if is_mask_dst && self.ir.value_type(final_val) == Some(IrType::Bool) {
            // a per-lane Boolean written to a scalar destination is a lane mask
            let words = self.ballot_words(final_val);
            self.write_mask(dst, final_val, words, false);
            return;
        }
        match dst.kind {
            OperandKind::Vgpr => {
                // a DPP source that could not be fetched (and no BOUND_CTRL), or a masked
                // row/bank, keeps the old destination (reference DppUpdateU32,
                // spirvEmitterFlow.cpp:879-884)
                let v = match self.dpp_keep.take() {
                    Some(write) => {
                        let old = self.read_vgpr(dst.reg);
                        self.u32_op(IrOp::Select { cond: write, if_true: final_val, if_false: old })
                    }
                    None => final_val,
                };
                self.set_vgpr(dst.reg, v)
            }
            OperandKind::Null | OperandKind::Unknown => {}
            _ => self.write_raw_u32(dst, final_val),
        }
    }

    fn read_u32(&mut self, op: &Operand) -> ValueId {
        let bb = self.cur_bb;
        let mut v = match op.kind {
            OperandKind::Sgpr => self.read_sgpr(op.reg),
            OperandKind::Vgpr => self.read_vgpr(op.reg),
            OperandKind::LiteralConstant
            | OperandKind::IntegerInlineConstant
            | OperandKind::FloatInlineConstant => {
                self.ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(op.value))
            }
            OperandKind::M0 => self.m0,
            OperandKind::Null => self.zero_u32,
            OperandKind::SharedLimit | OperandKind::PrivateLimit => self.const_u32(u32::MAX),
            OperandKind::Scc => {
                let one = self.const_u32(1);
                self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.scc,
                        if_true: one,
                        if_false: self.zero_u32,
                    },
                )
            }
            // EXEC/VCC halves read their mask words (reference ReadRawU32, Translate.cpp:150-153)
            OperandKind::VccLo => self.mget(MaskKey::VccLo),
            OperandKind::VccHi => self.mget(MaskKey::VccHi),
            OperandKind::ExecLo => self.mget(MaskKey::ExecLo),
            OperandKind::ExecHi => self.mget(MaskKey::ExecHi),
            OperandKind::VccZ | OperandKind::ExecZ => {
                let (lo, hi) = if op.kind == OperandKind::VccZ {
                    (self.mget(MaskKey::VccLo), self.mget(MaskKey::VccHi))
                } else {
                    (self.mget(MaskKey::ExecLo), self.mget(MaskKey::ExecHi))
                };
                let m = self.u32_op(IrOp::BitOr(lo, hi));
                let z = self.bool_u(IrOp::CmpEq(m, self.zero_u32));
                let one = self.const_u32(1);
                self.u32_op(IrOp::Select { cond: z, if_true: one, if_false: self.zero_u32 })
            }
            _ => self.zero_u32,
        };

        // Apply SDWA source byte/word extraction when active (RDNA2 Â§9.3)
        if op.sdwa_sel != 6 {
            let (bit_off, bit_cnt) = match op.sdwa_sel {
                0..=3 => (op.sdwa_sel * 8, 8u32),
                4 => (0, 16),
                5 => (16, 16),
                _ => (0, 32),
            };
            let off_v = self.const_u32(bit_off);
            let cnt_v = self.const_u32(bit_cnt);
            let extract_op = if op.sdwa_sext {
                IrOp::BitFieldExtractS {
                    base: v,
                    offset: off_v,
                    count: cnt_v,
                }
            } else {
                IrOp::BitFieldExtractU {
                    base: v,
                    offset: off_v,
                    count: cnt_v,
                }
            };
            v = self.ir.emit(bb, IrType::U32, Uniformity::Varying, extract_op);
        }

        // Apply DPP / DPP8 cross-lane shuffle when active (RDNA2 Â§9.2)
        if op.dpp || op.dpp8 {
            v = self.apply_dpp(v, op);
        }

        v
    }

    /// DPP / DPP8: source lane (reference EmitDppTargetLane, spirvEmitterHelpers.cpp:5-100),
    /// value and write condition (EmitDppMoveU32 / EmitDppWriteCondition,
    /// spirvEmitterFlow.cpp:131-170, 858-877): rows of 16 lanes; a vacated (row shift) or
    /// EXEC-disabled source reads 0 with BOUND_CTRL and otherwise disables the write; row/bank
    /// masks disable writes. The write condition is applied in `write_operand`.
    fn apply_dpp(&mut self, val: ValueId, op: &Operand) -> ValueId {
        let bb = self.cur_bb;
        self.ir.resources.uses_subgroup_ops = true;
        let lane = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
        let ctrl = op.dpp_ctrl;
        let not15 = self.const_u32(!15u32);
        let m15 = self.const_u32(15);
        let row_base = self.u32_op(IrOp::BitAnd(lane, not15));
        let in_row = self.u32_op(IrOp::BitAnd(lane, m15));
        let mut valid: Option<ValueId> = None;
        let target = if op.dpp8 || ctrl <= 0xff {
            // DPP8: 3-bit selectors per 8 lanes; quad_perm: 2-bit selectors per 4 lanes
            let bits = if op.dpp8 { 3 } else { 2 };
            let group_mask = self.const_u32((1 << bits) - 1);
            let not_group = self.const_u32(!((1u32 << bits) - 1));
            let width = self.const_u32(bits);
            let ctrl_v = self.const_u32(ctrl);
            let base = self.u32_op(IrOp::BitAnd(lane, not_group));
            let idx = self.u32_op(IrOp::BitAnd(lane, group_mask));
            let shift = self.u32_op(IrOp::IMul(idx, width));
            let shifted = self.u32_op(IrOp::LShr(ctrl_v, shift));
            let sel = self.u32_op(IrOp::BitAnd(shifted, group_mask));
            self.u32_op(IrOp::BitOr(base, sel))
        } else if (0x101..=0x12f).contains(&ctrl) && ctrl & 15 != 0 {
            // row_shl / row_shr / row_ror by n inside the row
            let n = self.const_u32(ctrl & 15);
            let moved = if ctrl < 0x110 { self.u32_op(IrOp::IAdd(in_row, n)) } else { self.u32_op(IrOp::ISub(in_row, n)) };
            if ctrl < 0x110 {
                let lim = self.const_u32(16 - (ctrl & 15));
                valid = Some(self.bool_u(IrOp::CmpLtU(in_row, lim)));
            } else if ctrl < 0x120 {
                valid = Some(self.bool_u(IrOp::CmpGeU(in_row, n)));
            }
            let wrapped = self.u32_op(IrOp::BitAnd(moved, m15));
            self.u32_op(IrOp::BitOr(row_base, wrapped))
        } else if ctrl == 0x140 || ctrl == 0x141 {
            let m = self.const_u32(if ctrl == 0x140 { 15 } else { 7 });
            self.u32_op(IrOp::BitXor(lane, m))
        } else if (0x150..=0x15f).contains(&ctrl) {
            let n = self.const_u32(ctrl & 15);
            self.u32_op(IrOp::BitOr(row_base, n))
        } else if (0x160..=0x16f).contains(&ctrl) {
            let n = self.const_u32(ctrl & 15);
            self.u32_op(IrOp::BitXor(lane, n))
        } else {
            lane
        };
        let shuffled = self.u32_op(IrOp::SubgroupShuffle(val, target));
        let one = self.const_u32(1);
        let mut can = if op.dpp_fetch_inactive {
            self.true_val
        } else {
            self.source_lane_active(target)
        };
        if let Some(v) = valid {
            can = self.bool_u(IrOp::BoolAnd(can, v));
        }
        let value = self.u32_op(IrOp::Select { cond: can, if_true: shuffled, if_false: self.zero_u32 });
        let mut write = if op.dpp_bound_ctrl { self.true_val } else { can };
        for (mask, shift) in [(op.dpp_bank_mask, 2u32), (op.dpp_row_mask, 4u32)] {
            if mask & 0xf != 0xf {
                let s = self.const_u32(shift);
                let m3 = self.const_u32(3);
                let mk = self.const_u32(mask & 0xf);
                let g0 = self.u32_op(IrOp::LShr(lane, s));
                let g = self.u32_op(IrOp::BitAnd(g0, m3));
                let b0 = self.u32_op(IrOp::LShr(mk, g));
                let bit = self.u32_op(IrOp::BitAnd(b0, one));
                let en = self.bool_u(IrOp::CmpNe(bit, self.zero_u32));
                write = self.bool_u(IrOp::BoolAnd(write, en));
            }
        }
        if write != self.true_val {
            self.dpp_keep = Some(write);
        }
        value
    }

    fn read_pk_f16(&mut self, op: &Operand) -> (ValueId, ValueId) {
        let bb = self.cur_bb;
        let raw = self.read_16bit_source(op);
        let lo_raw = self
            .ir
            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(raw));
        let hi_raw = self
            .ir
            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Hi(raw));
        let mut a = if op.op_sel { hi_raw } else { lo_raw };
        let mut b = if op.op_sel_hi { hi_raw } else { lo_raw };
        if op.negate {
            a = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(a));
        }
        if op.negate_hi {
            b = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(b));
        }
        (a, b)
    }

    fn read_pk_16(&mut self, op: &Operand, signed: bool) -> (ValueId, ValueId) {
        let bb = self.cur_bb;
        let raw = self.read_16bit_source(op);
        let zero = self.zero_u32;
        let sixteen = self.const_u32(16);
        let lo_raw = self.ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            if signed {
                IrOp::BitFieldExtractS {
                    base: raw,
                    offset: zero,
                    count: sixteen,
                }
            } else {
                IrOp::BitFieldExtractU {
                    base: raw,
                    offset: zero,
                    count: sixteen,
                }
            },
        );
        let hi_raw = self.ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            if signed {
                IrOp::BitFieldExtractS {
                    base: raw,
                    offset: sixteen,
                    count: sixteen,
                }
            } else {
                IrOp::BitFieldExtractU {
                    base: raw,
                    offset: sixteen,
                    count: sixteen,
                }
            },
        );
        let a = if op.op_sel { hi_raw } else { lo_raw };
        let b = if op.op_sel_hi { hi_raw } else { lo_raw };
        (a, b)
    }

    fn read_f32(&mut self, op: &Operand) -> ValueId {
        let bb = self.cur_bb;
        let raw = self.read_u32(op);
        let mut f = self.ir.emit(
            bb,
            IrType::F32,
            Uniformity::Varying,
            IrOp::BitcastU32ToF32(raw),
        );
        if op.absolute {
            f = self
                .ir
                .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(f));
        }
        if op.negate {
            f = self
                .ir
                .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(f));
        }
        f
    }

    fn write_f32(&mut self, dst: &Operand, mut f: ValueId) {
        let bb = self.cur_bb;
        // the hardware ignores the output modifier in IEEE mode (LLVM AMDGPU: omod is not
        // applied when IEEE mode is enabled); the reference always applies it
        if dst.omod != 0 && self.cfg.mode == psvi_shc_ir::ModeSemantics::Reference {
            let scale_bits = match dst.omod {
                1 => 2.0_f32.to_bits(),
                2 => 4.0_f32.to_bits(),
                3 => 0.5_f32.to_bits(),
                _ => 1.0_f32.to_bits(),
            };
            let s = self
                .ir
                .emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(scale_bits));
            f = self
                .ir
                .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(f, s));
        }
        if dst.clamp {
            f = self
                .ir
                .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(f));
        }
        let bits = self.ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::BitcastF32ToU32(f),
        );
        self.write_operand(dst, bits);
    }

    /// The value lane `lane` of `v` holds when a chain of V_WRITELANEs (through Phis whose
    /// incoming chains all agree) wrote it; `None` when unknown.
    fn written_lane(&self, v: ValueId, lane: u32, memo: &mut HashMap<ValueId, Option<ValueId>>, depth: u32) -> Option<ValueId> {
        // SHCBIND (speed only): without any V_WRITELANE nothing resolves to a written lane; the
        // Phi search below scans the whole program per call (quadratic on large programs)
        if depth > 64 || self.writelanes.is_empty() {
            return None;
        }
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        memo.insert(v, None);
        let r = if let Some(&(l, val, old)) = self.writelanes.get(&v) {
            match l {
                Some(l) if l == lane => Some(val),
                Some(_) => self.written_lane(old, lane, memo, depth + 1),
                None => None,
            }
        } else {
            // loop-header Phis get their back-edge values only after translation: not followed
            let phi = self.ir.blocks.iter().filter(|b| self.phis_complete || !b.is_loop_header).find_map(|b| {
                // SHCBIND (speed only): Phis lead their block; search only that run
                b.insts.iter().take_while(|i| matches!(i.op, IrOp::Phi { .. })).find(|i| i.id == v).and_then(|i| match &i.op {
                    IrOp::Phi { incoming } => Some(incoming.clone()),
                    _ => None,
                })
            });
            match phi {
                Some(incoming) => {
                    let mut out: Option<ValueId> = None;
                    let mut ok = true;
                    for (_, x) in incoming {
                        if x == v {
                            continue;
                        }
                        match self.written_lane(x, lane, memo, depth + 1) {
                            Some(y) if out.is_none_or(|o| o == y) => out = Some(y),
                            // a cycle back to a Phi being resolved agrees with any value
                            None if memo.get(&x) == Some(&None) && self.is_phi(x) => {}
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok { out } else { None }
                }
                None => None,
            }
        };
        memo.insert(v, r);
        r
    }

    fn is_phi(&self, v: ValueId) -> bool {
        // SHCBIND (speed only): Phis lead their block
        self.ir.blocks.iter().any(|b| b.insts.iter().take_while(|i| matches!(i.op, IrOp::Phi { .. })).any(|i| i.id == v))
    }

    /// The constant a value is, when it is a `ConstU32` emitted so far.
    fn const_value(&self, v: ValueId) -> Option<u32> {
        // ids grow with emission, so a block's instructions are mostly sorted by id (predicated
        // writes insert later ids): binary search first, then a scan
        let of = |i: &psvi_shc_ir::IrInst| match i.op {
            IrOp::ConstU32(c) => Some(c),
            _ => None,
        };
        if let Some(r) = self.ir.blocks.iter().find_map(|b| b.insts.binary_search_by_key(&v.0, |i| i.id.0).ok().map(|i| of(&b.insts[i]))) {
            return r;
        }
        self.ir.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| i.id == v).and_then(of)
    }

    fn const_u32(&mut self, v: u32) -> ValueId {
        self.ir
            .emit(self.cur_bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v))
    }

    /// A 32-bit shift count: the guest uses its low five bits (reference SimpleInteger
    /// mask_shift_count, Integer.cpp:146-148; Integer3, Integer.cpp:199-209); SPIR-V shifts by 32
    /// or more are undefined.
    fn shift_count(&mut self, v: ValueId) -> ValueId {
        let m31 = self.const_u32(31);
        self.u32_op(IrOp::BitAnd(v, m31))
    }

    /// 64-bit shifts on word pairs, count & 63 (reference EmitShift64,
    /// spirvEmitterInstructions.h:76-87): no 32-bit shift by 32 or more is emitted.
    fn shift64(&mut self, lo: ValueId, hi: ValueId, s: ValueId, kind: u8) -> (ValueId, ValueId) {
        let m63 = self.const_u32(63);
        let m31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let s = self.u32_op(IrOp::BitAnd(s, m63));
        let s5 = self.u32_op(IrOp::BitAnd(s, m31));
        let big = self.bool_u(IrOp::CmpGeU(s, c32));
        let inv_raw = self.u32_op(IrOp::ISub(c32, s5));
        let inv = self.u32_op(IrOp::BitAnd(inv_raw, m31));
        let nz = self.bool_u(IrOp::CmpNe(s5, self.zero_u32));
        let sel = |t: &mut Self, c: ValueId, a: ValueId, b: ValueId| t.u32_op(IrOp::Select { cond: c, if_true: a, if_false: b });
        match kind {
            0 => {
                // shl
                let small_lo = self.u32_op(IrOp::Shl(lo, s5));
                let hs = self.u32_op(IrOp::Shl(hi, s5));
                let carry_raw = self.u32_op(IrOp::LShr(lo, inv));
                let carry = sel(self, nz, carry_raw, self.zero_u32);
                let small_hi = self.u32_op(IrOp::BitOr(hs, carry));
                let z = self.zero_u32;
                (sel(self, big, z, small_lo), sel(self, big, small_lo, small_hi))
            }
            _ => {
                // 1 = lshr, 2 = ashr
                let arith = kind == 2;
                let ls = self.u32_op(IrOp::LShr(lo, s5));
                let carry_raw = self.u32_op(IrOp::Shl(hi, inv));
                let carry = sel(self, nz, carry_raw, self.zero_u32);
                let small_lo = self.u32_op(IrOp::BitOr(ls, carry));
                let small_hi = if arith { self.u32_op(IrOp::AShr(hi, s5)) } else { self.u32_op(IrOp::LShr(hi, s5)) };
                let fill = if arith { self.u32_op(IrOp::AShr(hi, m31)) } else { self.zero_u32 };
                (sel(self, big, small_hi, small_lo), sel(self, big, fill, small_hi))
            }
        }
    }

    /// ~0 >> (32 - n) for n in 0..=32 (0 for n == 0; reference RightMask32, Integer.cpp:411-414).
    fn right_mask32(&mut self, n: ValueId) -> ValueId {
        let c32 = self.const_u32(32);
        let m31 = self.const_u32(31);
        let inv_raw = self.u32_op(IrOp::ISub(c32, n));
        let inv = self.u32_op(IrOp::BitAnd(inv_raw, m31));
        let ones = self.const_u32(u32::MAX);
        let m = self.u32_op(IrOp::LShr(ones, inv));
        let z = self.bool_u(IrOp::CmpEq(n, self.zero_u32));
        self.u32_op(IrOp::Select { cond: z, if_true: self.zero_u32, if_false: m })
    }

    /// f32 -> f16 bits, round to nearest even, half subnormals kept, overflow to infinity,
    /// quiet NaN (reference EmitF32BitsToF16RteBits, spirvEmitterAlu.cpp:120-183: the guest's f16
    /// ALU rounding; GLSL packHalf2x16 leaves rounding to the driver, RADV truncates).
    fn f16_rte(&mut self, f: ValueId) -> ValueId {
        let bits = self.u32_op(IrOp::BitcastF32ToU32(f));
        let k = |t: &mut Self, v: u32| t.const_u32(v);
        let c7f = k(self, 0x7fff_ffff);
        let abs = self.u32_op(IrOp::BitAnd(bits, c7f));
        let c16 = k(self, 16);
        let s16 = self.u32_op(IrOp::LShr(bits, c16));
        let c8000 = k(self, 0x8000);
        let sign = self.u32_op(IrOp::BitAnd(s16, c8000));
        let c23 = k(self, 23);
        let exp = self.u32_op(IrOp::LShr(abs, c23));
        let cm = k(self, 0x007f_ffff);
        let mant = self.u32_op(IrOp::BitAnd(abs, cm));
        let one = k(self, 1);
        let c13 = k(self, 13);
        let a13 = self.u32_op(IrOp::LShr(abs, c13));
        let odd = self.u32_op(IrOp::BitAnd(a13, one));
        let cfff = k(self, 0x0fff);
        let r0 = self.u32_op(IrOp::IAdd(abs, cfff));
        let r1 = self.u32_op(IrOp::IAdd(r0, odd));
        let rounded = self.u32_op(IrOp::LShr(r1, c13));
        let c1c = k(self, 0x1c000);
        let nb = self.u32_op(IrOp::ISub(rounded, c1c));
        let c7c00 = k(self, 0x7c00);
        let normal = self.u32_op(IrOp::UMin(nb, c7c00));
        let c800 = k(self, 0x0080_0000);
        let sig = self.u32_op(IrOp::BitOr(mant, c800));
        let c126 = k(self, 126);
        let c31 = k(self, 31);
        let sh0 = self.u32_op(IrOp::ISub(c126, exp));
        let shift = self.u32_op(IrOp::UMin(sh0, c31));
        let kept0 = self.u32_op(IrOp::LShr(sig, shift));
        let kept_odd = self.u32_op(IrOp::BitAnd(kept0, one));
        let shm1 = self.u32_op(IrOp::ISub(shift, one));
        let shm1 = self.u32_op(IrOp::UMin(shm1, c31));
        let hp = self.u32_op(IrOp::Shl(one, shm1));
        let half_minus_one = self.u32_op(IrOp::ISub(hp, one));
        let s0 = self.u32_op(IrOp::IAdd(sig, half_minus_one));
        let s1 = self.u32_op(IrOp::IAdd(s0, kept_odd));
        let sub = self.u32_op(IrOp::LShr(s1, shift));
        let c388 = k(self, 0x3880_0000);
        let is_sub = self.bool_u(IrOp::CmpLtU(abs, c388));
        let finite = self.u32_op(IrOp::Select { cond: is_sub, if_true: sub, if_false: normal });
        let c3ff = k(self, 0x03ff);
        let n0 = self.u32_op(IrOp::BitAnd(a13, c3ff));
        let c7e00 = k(self, 0x7e00);
        let nan = self.u32_op(IrOp::BitOr(n0, c7e00));
        let mz = self.bool_u(IrOp::CmpEq(mant, self.zero_u32));
        let special = self.u32_op(IrOp::Select { cond: mz, if_true: c7c00, if_false: nan });
        let c7f8 = k(self, 0x7f80_0000);
        let is_special = self.bool_u(IrOp::CmpGeU(abs, c7f8));
        let magnitude = self.u32_op(IrOp::Select { cond: is_special, if_true: special, if_false: finite });
        self.u32_op(IrOp::BitOr(sign, magnitude))
    }

    /// Two f32 as RTE halves in one dword (low, high).
    fn pack_half_rte(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        let l = self.f16_rte(lo);
        let h = self.f16_rte(hi);
        let c16 = self.const_u32(16);
        let hs = self.u32_op(IrOp::Shl(h, c16));
        self.u32_op(IrOp::BitOr(l, hs))
    }

    /// Low 24 bits, sign- or zero-extended (reference Integer24 extract24, Integer.cpp:257-261).
    fn extract24(&mut self, v: ValueId, signed: bool) -> ValueId {
        let c24 = self.const_u32(24);
        let zero = self.zero_u32;
        self.u32_op(if signed {
            IrOp::BitFieldExtractS { base: v, offset: zero, count: c24 }
        } else {
            IrOp::BitFieldExtractU { base: v, offset: zero, count: c24 }
        })
    }

    /// FLAT/GLOBAL address words: v[src0:src0+1], or with an SGPR base (GLOBAL saddr) the 64-bit
    /// s[saddr:saddr+1] plus the 32-bit v[src0] (decoder memory.rs:586-591 puts the SGPR in src1).
    fn flat_address(&mut self, inst: &Instruction) -> (ValueId, ValueId) {
        if inst.src1.kind == OperandKind::Sgpr {
            let base_lo = self.read_sgpr(inst.src1.reg);
            let base_hi = self.read_sgpr(inst.src1.reg + 1);
            let v = self.read_u32(&inst.src0);
            let lo = self.u32_op(IrOp::IAdd(base_lo, v));
            let carry = self.bool_u(IrOp::CmpLtU(lo, base_lo));
            let one = self.const_u32(1);
            let c = self.u32_op(IrOp::Select { cond: carry, if_true: one, if_false: self.zero_u32 });
            (lo, self.u32_op(IrOp::IAdd(base_hi, c)))
        } else {
            (self.read_u32(&inst.src0), self.read_u32(&inst.src1))
        }
    }

    /// SHC7: the dynamic offset and immediate of the scalar read that produced descriptor dword
    /// `v` (an s_buffer_load through a V# table, or an s_load with a register offset).
    fn key_source(&self, v: ValueId) -> Option<psvi_shc_ir::ir::KeySource> {
        if let Some(&(_, _, imm, soff)) = self.ir.scalar_buffer_reads.get(&v.0) {
            return Some(psvi_shc_ir::ir::KeySource { dynamic: soff.unwrap_or(self.zero_u32), immediate: imm, buffer_table: true });
        }
        self.smem_dynamic
            .get(&v)
            .map(|&(d, imm)| psvi_shc_ir::ir::KeySource { dynamic: d, immediate: imm, buffer_table: false })
    }

    /// The descriptor in `dwords` SGPRs from `base_sgpr`: walker source and value identity.
    fn resolve_resource_source(&mut self, base_sgpr: u32, dwords: u32) -> psvi_shc_ir::ResourceRef {
        let values: Vec<ValueId> = (0..dwords).map(|i| self.read_sgpr(base_sgpr + i)).collect();
        if values.iter().any(|v| self.buffer_loaded.contains(v)) {
            self.ir.emit(self.cur_bb, IrType::Void, Uniformity::Uniform, IrOp::DescriptorUse(values.clone()));
        }
        let identity = values.iter().map(|v| v.0).collect();
        psvi_shc_ir::ResourceRef { source: self.resolve_walk_source(base_sgpr, dwords), identity }
    }

    fn resolve_walk_source(&mut self, base_sgpr: u32, dwords: u32) -> ResourceSource {
        if let Some(origin) = self.srt_origin.get(&base_sgpr).cloned() {
            match origin {
                SrtOrigin::UserData(sgpr) => {
                    for i in 0..dwords {
                        self.ir.resources.record_user_data(sgpr + i);
                    }
                    ResourceSource::UserData {
                        start_sgpr: sgpr,
                        dwords,
                    }
                }
                SrtOrigin::SrtLoad {
                    base_user_sgpr,
                    offsets,
                } => ResourceSource::SrtChain {
                    base_user_sgpr,
                    offsets,
                    dwords,
                },
            }
        } else {
            for i in 0..dwords {
                if base_sgpr + i >= self.cfg.user_data_base && base_sgpr + i < self.cfg.user_data_base + self.cfg.user_data_count {
                    self.ir.resources.record_user_data(base_sgpr + i);
                }
            }
            ResourceSource::UserData {
                start_sgpr: base_sgpr,
                dwords,
            }
        }
    }

    fn translate_inst(&mut self, inst: &Instruction) -> Result<(), SafeReason> {
        self.dpp_keep = None;
        if self.cfg.stage == Stage::Mesh {
            // mesh stage (SHCMESH): exports and the allocation message
            if let Some(r) = self.translate_mesh_inst(inst) {
                return r;
            }
        }
        if self.translate_mask_inst(inst) {
            return Ok(());
        }
        let bb = self.cur_bb;
        match inst.opcode {
            // No-ops, waits, control-flow handled at CFG terminator
            Opcode::SNop
            | Opcode::VNop
            | Opcode::SWaitcnt
            | Opcode::SWaitcntDepctr
            | Opcode::SSleep
            | Opcode::SSetprio
            | Opcode::SInstPrefetch
            | Opcode::SSendmsg
            | Opcode::SClause
            | Opcode::SDcacheInv
            | Opcode::SEndpgm
            | Opcode::SBranch
            | Opcode::SSetpcB64
            | Opcode::SCbranchScc0
            | Opcode::SCbranchScc1
            | Opcode::SCbranchVccz
            | Opcode::SCbranchVccnz
            | Opcode::SCbranchExecz
            | Opcode::SCbranchExecnz
            | Opcode::SCbranchCdbgsys
            | Opcode::SCbranchCdbguser
            | Opcode::SCbranchCdbgsysOrUser
            | Opcode::SCbranchCdbgsysAndUser
            | Opcode::SSubvectorLoopBegin
            | Opcode::SSubvectorLoopEnd => Ok(()),
            // S_TTRACEDATA: Void trace-data op, no GPR/SCC/EXEC write (Control.cpp:195, ValueOpcodes.inc:370, spirvEmitterInstructions.h:214) -> no IR
            Opcode::STtracedata => Ok(()),

            // S_BFM_B32: D.u = ((1u << (S0 & 31)) - 1u) << (S1 & 31) (RDNA2 §8.2 / ScalarAluOps.cpp)
            Opcode::SBfmB32 => {
                let s0 = self.read_u32(&inst.src0);
                let s1 = self.read_u32(&inst.src1);
                let mask31 = self.const_u32(31);
                let one = self.const_u32(1);
                let w = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s0, mask31));
                let o = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s1, mask31));
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(one, w));
                let bits = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ISub(sh, one));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(bits, o));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // S_WQM_B32 / S_WQM_B64 / S_QUADMASK_B32 / S_QUADMASK_B64
            Opcode::SWqmB32 | Opcode::SWqmB64 | Opcode::SQuadmaskB32 | Opcode::SQuadmaskB64 => {
                let s0 = self.read_u32(&inst.src0);
                self.write_operand(&inst.dst, s0);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(s0, self.zero_u32),
                );
                Ok(())
            }
            // S_GETPC_B64; S_SWAPPC_B64 stores the same return PC to its destination pair
            // (Scalar.cpp:14 lowers SWAPPC as GETPC)
            Opcode::SGetpcB64 | Opcode::SSwappcB64 => {
                let pc_lo = self.const_u32(inst.pc.wrapping_add(inst.word_count * 4));
                self.write_operand(&inst.dst, pc_lo);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, self.zero_u32);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                Ok(())
            }
            Opcode::SSetregB32 | Opcode::STrap => Ok(()),
            // S_ANDN1_SAVEEXEC_B32 / B64: dst = exec; exec = !s0 & exec; scc = exec != 0
            Opcode::SAndn1SaveexecB32 | Opcode::SAndn1SaveexecB64 => {
                let old_exec = self.exec;
                let s0 = self.read_u32(&inst.src0);
                let s0_zero = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpEq(s0, self.zero_u32));
                let false_v = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false));
                let new_exec = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: s0_zero,
                        if_true: old_exec,
                        if_false: false_v,
                    },
                );
                let all_ones = self.const_u32(u32::MAX);
                let old_u = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: old_exec,
                        if_true: all_ones,
                        if_false: self.zero_u32,
                    },
                );
                self.write_operand(&inst.dst, old_u);
                self.exec = new_exec;
                self.scc = new_exec;
                Ok(())
            }
            // S_PACK_LL/LH/HH_B32_B16
            Opcode::SPackLlB32B16 | Opcode::SPackLhB32B16 | Opcode::SPackHhB32B16 => {
                let s0 = self.read_u32(&inst.src0);
                let s1 = self.read_u32(&inst.src1);
                let mask16 = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let lo = if inst.opcode == Opcode::SPackHhB32B16 {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(s0, c16))
                } else {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s0, mask16))
                };
                let hi_raw = if inst.opcode == Opcode::SPackLlB32B16 {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s1, mask16))
                } else {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(s1, c16))
                };
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(hi_raw, c16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(lo, hi));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // S_BCNT1_I32_B64 / S_FF1_I32_B64 / S_BITREPLICATE_B64_B32 / S_CMP_EQ_U64 / S_CMP_LG_U64
            Opcode::SBcnt1I32B64 => {
                let lo = self.read_u32(&inst.src0);
                let hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let c_lo = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitCount(lo));
                let c_hi = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitCount(hi));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(c_lo, c_hi));
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpNe(r, self.zero_u32));
                Ok(())
            }
            Opcode::SFf1I32B64 => {
                let lo = self.read_u32(&inst.src0);
                let hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let lo_lsb = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::FindILsb(lo));
                let hi_lsb = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::FindILsb(hi));
                let c32 = self.const_u32(32);
                let hi_pos = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(hi_lsb, c32));
                let lo_nz = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpNe(lo, self.zero_u32));
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: lo_nz,
                        if_true: lo_lsb,
                        if_false: hi_pos,
                    },
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SBitreplicateB64B32 => {
                let s0 = self.read_u32(&inst.src0);
                self.write_operand(&inst.dst, s0);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, s0);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                Ok(())
            }
            Opcode::SCmpEqU64 | Opcode::SCmpLgU64 => {
                let a_lo = self.read_u32(&inst.src0);
                let a_hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let b_lo = self.read_u32(&inst.src1);
                let b_hi = if inst.src1.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src1.reg + 1)
                } else {
                    self.zero_u32
                };
                let x_lo = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitXor(a_lo, b_lo));
                let x_hi = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitXor(a_hi, b_hi));
                let diff = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(x_lo, x_hi));
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    if inst.opcode == Opcode::SCmpEqU64 {
                        IrOp::CmpEq(diff, self.zero_u32)
                    } else {
                        IrOp::CmpNe(diff, self.zero_u32)
                    },
                );
                Ok(())
            }
            // V_CVT_F32_UBYTE0..3 / V_CVT_FLR_I32_F32 / V_XAD_U32 / V_MOVRELS_B32
            Opcode::VCvtF32Ubyte0
            | Opcode::VCvtF32Ubyte1
            | Opcode::VCvtF32Ubyte2
            | Opcode::VCvtF32Ubyte3 => {
                let raw = self.read_u32(&inst.src0);
                let shift_bits = match inst.opcode {
                    Opcode::VCvtF32Ubyte0 => 0u32,
                    Opcode::VCvtF32Ubyte1 => 8,
                    Opcode::VCvtF32Ubyte2 => 16,
                    _ => 24,
                };
                let off_v = self.const_u32(shift_bits);
                let cnt_v = self.const_u32(8);
                let byte_u = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitFieldExtractU {
                        base: raw,
                        offset: off_v,
                        count: cnt_v,
                    },
                );
                let f = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::U32ToF32(byte_u));
                self.write_f32(&inst.dst, f);
                Ok(())
            }
            Opcode::VCvtFlrI32F32 => {
                let a = self.read_f32(&inst.src0);
                let fl = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFloor(a));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToI32(fl));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VXadU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let x = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitXor(a, b));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(x, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // SHCWAVE: V_MOVRELS_B32 / V_MOVRELD_B32: dynamic VGPR indexing by M0 over every
            // register from the base to the program's VGPR limit (was: a 16-register window of
            // registers already written, so M0 >= 16 lost writes and read the base register)
            Opcode::VMovrelsB32 => {
                // reference V_MOVRELS_B32 (Control.cpp:410-441): candidates v[base..limit], then
                // v0 for an M0 past them (the binary search selects level[min(M0, n)])
                if inst.dst.kind != OperandKind::Vgpr || inst.src0.kind != OperandKind::Vgpr {
                    return Err(SafeReason::UnsupportedOpcode { pc: inst.pc, opcode: "VMovrelsB32 operands".into() });
                }
                let m0 = self.m0;
                let base_reg = inst.src0.reg;
                let limit = self.vector_limit.max(base_reg + 1);
                let mut acc = self.read_vgpr(0);
                for index in (base_reg..limit).rev() {
                    let cand = self.read_vgpr(index);
                    let c_off = self.const_u32(index - base_reg);
                    let is_match = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(m0, c_off));
                    acc = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::Select { cond: is_match, if_true: cand, if_false: acc },
                    );
                }
                self.write_operand(&inst.dst, acc);
                Ok(())
            }
            Opcode::VMovreldB32 => {
                // reference V_MOVRELD_B32 (Control.cpp:443-468): v[base + M0] = src in EXEC lanes;
                // the first VGPR above the base that holds spilled SGPRs at this pc ends the tuple
                if inst.dst.kind != OperandKind::Vgpr {
                    return Err(SafeReason::UnsupportedOpcode { pc: inst.pc, opcode: "VMovreldB32 operands".into() });
                }
                let m0 = self.m0;
                let val = self.read_u32(&inst.src0);
                let base_reg = inst.dst.reg;
                let limit = self.vector_limit.max(base_reg + 1);
                for index in base_reg..limit {
                    if index != base_reg {
                        if let Some(&(first_write, last_read)) = self.lane_spills.get(&index) {
                            if first_write < inst.pc && inst.pc < last_read {
                                break;
                            }
                        }
                    }
                    let old = self.read_vgpr(index);
                    let c_off = self.const_u32(index - base_reg);
                    let is_match = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(m0, c_off));
                    let updated = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::Select { cond: is_match, if_true: val, if_false: old },
                    );
                    self.set_vgpr(index, updated);
                }
                Ok(())
            }
            // Exact RDNA2 cubemap face/coord math (AMD RDNA2 ISA §9.4 / VectorAluOps.cpp)
            Opcode::VCubemaF32 => {
                let x = self.read_f32(&inst.src0);
                let y = self.read_f32(&inst.src1);
                let z = self.read_f32(&inst.src2);
                let ax = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(x));
                let ay = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(y));
                let az = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(z));
                let mxy = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(ax, ay));
                let ma = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(mxy, az));
                let two = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(2.0_f32.to_bits()));
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(ma, two));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VCubescF32 | Opcode::VCubetcF32 | Opcode::VCubeidF32 => {
                let x = self.read_f32(&inst.src0);
                let y = self.read_f32(&inst.src1);
                let z = self.read_f32(&inst.src2);
                let ax = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(x));
                let ay = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(y));
                let az = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(z));
                let f0 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.0_f32.to_bits()));
                let false_v = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false));
                let z_ge_x = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpGe(az, ax));
                let z_ge_y = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpGe(az, ay));
                let z_dom = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Varying,
                    IrOp::Select {
                        cond: z_ge_x,
                        if_true: z_ge_y,
                        if_false: false_v,
                    },
                );
                let y_dom = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpGe(ay, ax));
                let x_neg = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpLt(x, f0));
                let y_neg = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpLt(y, f0));
                let z_neg = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpLt(z, f0));
                let nx = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(x));
                let ny = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(y));
                let nz = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FNeg(z));

                let r = match inst.opcode {
                    Opcode::VCubescF32 => {
                        let z_sc = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z_neg, if_true: nx, if_false: x });
                        let x_sc = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: x_neg, if_true: z, if_false: nz });
                        let y_or_x = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: y_dom, if_true: x, if_false: x_sc });
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z_dom, if_true: z_sc, if_false: y_or_x })
                    }
                    Opcode::VCubetcF32 => {
                        let y_tc = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: y_neg, if_true: nz, if_false: z });
                        let y_or_x = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: y_dom, if_true: y_tc, if_false: ny });
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z_dom, if_true: ny, if_false: y_or_x })
                    }
                    _ => {
                        let f1 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(1.0_f32.to_bits()));
                        let f2 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(2.0_f32.to_bits()));
                        let f3 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(3.0_f32.to_bits()));
                        let f4 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(4.0_f32.to_bits()));
                        let f5 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(5.0_f32.to_bits()));
                        let x_id = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: x_neg, if_true: f1, if_false: f0 });
                        let y_id = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: y_neg, if_true: f3, if_false: f2 });
                        let z_id = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z_neg, if_true: f5, if_false: f4 });
                        let y_or_x = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: y_dom, if_true: y_id, if_false: x_id });
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z_dom, if_true: z_id, if_false: y_or_x })
                    }
                };
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            // Scalar FP16 ALU (V_ADD_F16 / V_SUB_F16 / V_MUL_F16 / V_MIN_F16 / V_MAX_F16 / V_FMA_F16 / V_MAD_MIX*_F16)
            Opcode::VAddF16
            | Opcode::VSubF16
            | Opcode::VSubrevF16
            | Opcode::VMulF16
            | Opcode::VMinF16
            | Opcode::VMaxF16
            | Opcode::VFmaF16
            | Opcode::VMadMixloF16
            | Opcode::VMadMixhiF16 => {
                let ra = self.read_f16_source(&inst.src0, inst.opcode);
                let rb = self.read_f16_source(&inst.src1, inst.opcode);
                let a = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(ra));
                let b = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(rb));
                let mut res = match inst.opcode {
                    Opcode::VAddF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(a, b)),
                    Opcode::VSubF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FSub(a, b)),
                    Opcode::VSubrevF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FSub(b, a)),
                    Opcode::VMulF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a, b)),
                    Opcode::VMinF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b)),
                    Opcode::VMaxF16 => self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b)),
                    _ => {
                        let rc = self.read_f16_source(&inst.src2, inst.opcode);
                        let c = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(rc));
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a, b, c))
                    }
                };
                if inst.dst.clamp {
                    res = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(res));
                }
                let f0 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
                let packed = if inst.opcode == Opcode::VMadMixhiF16 {
                    let old = self.read_u32(&inst.dst);
                    let old_lo = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(old));
                    self.pack_half_rte(old_lo, res)
                } else {
                    self.pack_half_rte(res, f0)
                };
                self.write_operand(&inst.dst, packed);
                Ok(())
            }
            // V_CVT_OFF_F32_I4: 4-bit signed offset [-8..7] * 0.0625
            Opcode::VCvtOffF32I4 => {
                let raw = self.read_u32(&inst.src0);
                let zero = self.zero_u32;
                let four = self.const_u32(4);
                let s4 = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitFieldExtractS {
                        base: raw,
                        offset: zero,
                        count: four,
                    },
                );
                let f = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::I32ToF32(s4));
                let scale = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.0625_f32.to_bits()));
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(f, scale));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            // V_CVT_RPI_I32_F32 / V_CVT_PK_U8_F32 / V_CVT_PKNORM_U16/I16_F32
            Opcode::VCvtRpiI32F32 => {
                let a = self.read_f32(&inst.src0);
                let half = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0.5_f32.to_bits()));
                let fl = if self.cfg.mode == psvi_shc_ir::ModeSemantics::Hardware {
                    // exact round-half-up: floor(x) + (x - floor(x) >= 0.5) (the reference's
                    // f32 floor(x + 0.5) rounds twice; XREF D2)
                    let f0 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFloor(a));
                    let frac = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FSub(a, f0));
                    let up = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::FCmpGe(frac, half));
                    let one = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(1.0_f32.to_bits()));
                    let f1 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(f0, one));
                    self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: up, if_true: f1, if_false: f0 })
                } else {
                    let sum = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(a, half));
                    self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFloor(sum))
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToI32(fl));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtPkU8F32 => {
                let f = self.read_f32(&inst.src0);
                let byte_idx = self.read_u32(&inst.src1);
                let old = self.read_u32(&inst.src2);
                // byte = min(cvt_u32(f), 255) into byte (src1 & 3) of src2 (reference
                // V_CVT_PK_U8_F32, Convert.cpp:114-124); needs the BitFieldInsert lowering (bug 12)
                // and the saturating conversion (bug 9)
                let conv = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToU32(f));
                let c255 = self.const_u32(255);
                let u = self.u32_op(IrOp::UMin(conv, c255));
                let three = self.const_u32(3);
                let eight = self.const_u32(8);
                let idx = self.u32_op(IrOp::BitAnd(byte_idx, three));
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(idx, three));
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitFieldInsert {
                        base: old,
                        insert: u,
                        offset: sh,
                        count: eight,
                    },
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtPknormU16F32 | Opcode::VCvtPknormI16F32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let scale_bits = if inst.opcode == Opcode::VCvtPknormU16F32 {
                    65535.0_f32.to_bits()
                } else {
                    32767.0_f32.to_bits()
                };
                let sc = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(scale_bits));
                let a_cl = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(a));
                let b_cl = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(b));
                let a_sc = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a_cl, sc));
                let b_sc = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(b_cl, sc));
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToU32(a_sc));
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToU32(b_sc));
                let m16 = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let lo_m = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lo, m16));
                let hi_s = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hi, c16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(lo_m, hi_s));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // V_ALIGNBIT_B32 / V_ALIGNBYTE_B32 / V_BFM_B32 / V_LDEXP_F32 / V_FFBH_I32 / S_FLBIT_I32_B64
            Opcode::VAlignbitB32 | Opcode::VAlignbyteB32 => {
                let hi = self.read_u32(&inst.src0);
                let lo = self.read_u32(&inst.src1);
                let raw_sh = self.read_u32(&inst.src2);
                let sh = if inst.opcode == Opcode::VAlignbyteB32 {
                    let three = self.const_u32(3);
                    let m3 = self.const_u32(3);
                    let b = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(raw_sh, m3));
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(b, three))
                } else {
                    let m31 = self.const_u32(31);
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(raw_sh, m31))
                };
                let c32 = self.const_u32(32);
                let inv_raw = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(c32, sh));
                let inv = self.shift_count(inv_raw);
                let p1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(lo, sh));
                let p2_raw = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hi, inv));
                let nz = self.bool_u(IrOp::CmpNe(sh, self.zero_u32));
                let p2 = self.u32_op(IrOp::Select { cond: nz, if_true: p2_raw, if_false: self.zero_u32 });
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(p1, p2));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VBfmB32 => {
                let s0 = self.read_u32(&inst.src0);
                let s1 = self.read_u32(&inst.src1);
                let mask31 = self.const_u32(31);
                let one = self.const_u32(1);
                let w = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(s0, mask31));
                let o = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(s1, mask31));
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(one, w));
                let bits = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(sh, one));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(bits, o));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLdexpF32 => {
                let a = self.read_f32(&inst.src0);
                let exp_i = self.read_u32(&inst.src1);
                // ldexp is exact (GLSL Ldexp, reference EmitFPLdexp spirvEmitterAlu.cpp:390-393);
                // x * exp2(e) overflows exp2 for e > 127 and gives 0 * inf = NaN. Without an IR
                // Ldexp op: scale in two steps of e/2 so each factor stays finite for |e| <= 254
                // (exponents clamped to +-300 first; results past that are already 0/inf).
                let lo_c = self.const_u32((-300i32) as u32);
                let hi_c = self.const_u32(300);
                let e1 = self.u32_op(IrOp::SMax(exp_i, lo_c));
                let e = self.u32_op(IrOp::SMin(e1, hi_c));
                let one = self.const_u32(1);
                let half = self.u32_op(IrOp::AShr(e, one));
                let rest = self.u32_op(IrOp::ISub(e, half));
                let fh = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::I32ToF32(half));
                let fr = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::I32ToF32(rest));
                let p1 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FExp2(fh));
                let p2 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FExp2(fr));
                let m1 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a, p1));
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(m1, p2));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VFfbhI32 => {
                // bits equal to the sign become zero, then the leading-zero count of the rest;
                // ~0 when every bit equals the sign (reference V_FFBH_32 signed, Integer.cpp:239-246)
                let a = self.read_u32(&inst.src0);
                let c31 = self.const_u32(31);
                let sign = self.u32_op(IrOp::AShr(a, c31));
                let bits = self.u32_op(IrOp::BitXor(a, sign));
                let rev = self.u32_op(IrOp::BitReverse(bits));
                let r = self.u32_op(IrOp::FindILsb(rev));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SFlbitI32B64 => {
                // leading-zero count of the 64-bit pair: FindILsb of the bit-reversed words,
                // high word first (reference S_FF_I32_B64 from_msb, Integer.cpp:211-235)
                let w = self.read_pair(&inst.src0);
                let rh = self.u32_op(IrOp::BitReverse(w[1]));
                let rl = self.u32_op(IrOp::BitReverse(w[0]));
                let low = self.u32_op(IrOp::FindILsb(rh));
                let hl = self.u32_op(IrOp::FindILsb(rl));
                let c32 = self.const_u32(32);
                let high = self.u32_op(IrOp::BitOr(hl, c32));
                let r = self.u32_op(IrOp::UMin(low, high));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // Unary FP16 transcendental/math (V_RCP/RSQ/SQRT/SIN/COS/EXP/LOG/FLOOR/CEIL/TRUNC/RNDNE/FRACT_F16)
            Opcode::VRcpF16
            | Opcode::VRsqF16
            | Opcode::VSqrtF16
            | Opcode::VSinF16
            | Opcode::VCosF16
            | Opcode::VExpF16
            | Opcode::VLogF16
            | Opcode::VFloorF16
            | Opcode::VCeilF16
            | Opcode::VTruncF16
            | Opcode::VRndneF16
            | Opcode::VFractF16 => {
                let raw = self.read_16bit_source(&inst.src0);
                let a = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(raw));
                let res = self.ir.emit(
                    bb,
                    IrType::F32,
                    Uniformity::Varying,
                    match inst.opcode {
                        Opcode::VRcpF16 => IrOp::FRcp(a),
                        Opcode::VRsqF16 => IrOp::FRsq(a),
                        Opcode::VSqrtF16 => IrOp::FSqrt(a),
                        Opcode::VSinF16 => IrOp::FSin(a),
                        Opcode::VCosF16 => IrOp::FCos(a),
                        Opcode::VExpF16 => IrOp::FExp2(a),
                        Opcode::VLogF16 => IrOp::FLog2(a),
                        Opcode::VFloorF16 => IrOp::FFloor(a),
                        Opcode::VCeilF16 => IrOp::FCeil(a),
                        Opcode::VTruncF16 => IrOp::FTrunc(a),
                        Opcode::VRndneF16 => IrOp::FRoundEven(a),
                        _ => IrOp::FFract(a),
                    },
                );
                let f0 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
                let packed = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(res, f0));
                self.write_operand(&inst.dst, packed);
                Ok(())
            }
            // SHCWAVE (GPU finding F7): 64-bit VALU shifts, count & 63, through `shift64` (was:
            // V_LSHRREV_B64 only, count & 31 and `hi << (32 - count)`, an undefined SPIR-V shift
            // by 32 for count 0; V_LSHLREV_B64 / V_ASHRREV_I64 were untranslated). Reference
            // Vector.cpp:590-598 (ShiftLeftLogical64 / ShiftRightLogical64 / ShiftRightArithmetic64,
            // reversed operands).
            Opcode::VLshrrevB64 | Opcode::VLshlrevB64 | Opcode::VAshrrevI64 => {
                let sh = self.read_u32(&inst.src0);
                let [lo, hi] = match inst.src1.kind {
                    OperandKind::Vgpr => [self.read_vgpr(inst.src1.reg), self.read_vgpr(inst.src1.reg + 1)],
                    _ => self.read_pair(&inst.src1),
                };
                let kind = match inst.opcode {
                    Opcode::VLshlrevB64 => 0,
                    Opcode::VLshrrevB64 => 1,
                    _ => 2,
                };
                let (res_lo, res_hi) = self.shift64(lo, hi, sh, kind);
                self.write_operand(&inst.dst, res_lo);
                if inst.dst.kind == OperandKind::Vgpr {
                    self.set_vgpr(inst.dst.reg + 1, res_hi);
                }
                Ok(())
            }
            Opcode::DsAppend | Opcode::DsConsume => {
                // DS_APPEND / DS_CONSUME on LDS (DS_APPEND_CONSUME Memory.cpp:840-846,
                // EmitAppendConsume spirvEmitterMemory.cpp:2152-2230): the first EXEC lane adds
                // (subtracts) the EXEC lane count to the dword at offset & 0xfffc with one
                // atomic, and every lane receives the counter's old value. GDS counters need
                // the GDS binding, which the emitter does not declare yet.
                if inst.gds {
                    return Err(SafeReason::UnsupportedOpcode { pc: inst.pc, opcode: format!("{:?} gds (no GDS binding)", inst.opcode) });
                }
                self.ir.resources.uses_shared_memory = true;
                let e = self.exec;
                let [lo, hi] = self.ballot_words(e);
                let n_lo = self.u32_op(IrOp::BitCount(lo));
                let n_hi = self.u32_op(IrOp::BitCount(hi));
                let count = self.u32_op(IrOp::IAdd(n_lo, n_hi));
                // first EXEC lane: the low word's lowest set bit, else 32 + the high word's
                let f_lo = self.u32_op(IrOp::FindILsb(lo));
                let f_hi = self.u32_op(IrOp::FindILsb(hi));
                let c32 = self.const_u32(32);
                let f_hi = self.u32_op(IrOp::IAdd(f_hi, c32));
                let lo_set = self.bool_u(IrOp::CmpNe(lo, self.zero_u32));
                let first = self.u32_op(IrOp::Select { cond: lo_set, if_true: f_lo, if_false: f_hi });
                let me = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
                let is_first = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(me, first));
                let any = self.bool_u(IrOp::CmpNe(count, self.zero_u32));
                let cond = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::BoolAnd(is_first, any));
                let byte_offset = self.const_u32(inst.offset & 0xfffc);
                let op = if inst.opcode == Opcode::DsAppend { AtomicOp::Add } else { AtomicOp::Sub };
                self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredBegin(cond));
                let old = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op, value: count, compare: None });
                self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredEnd);
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(old, first));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::DsSwizzleB32 => {
                // DS_SWIZZLE_B32 (Memory.cpp:864-868, EmitSwizzleU32 spirvEmitterMemory.cpp:2391-2398):
                // the offset field is a constant control word selecting the source lane
                // (EmitDsSwizzleTargetLane spirvEmitterMemoryHelpers.cpp:929-982); the value is
                // read like DS_BPERMUTE (EmitDsMaskedLaneRead :49-63): an EXEC-disabled source
                // reads 0. FFT mode (offset >= 0xe000) is refused by the decoder.
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                let control = inst.offset & 0xffff;
                let me = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
                let k = |t: &mut Self, v: u32| t.const_u32(v);
                let lane = if control & 0xc000 == 0xc000 {
                    // rotate: lanes outside the mask move by the rotate amount within 32 lanes
                    let mask = control & 0x1f;
                    let rotate = (control >> 5) & 0x1f;
                    let delta = if control & 0x400 != 0 { 32u32.wrapping_sub(rotate) & 0x1f } else { rotate };
                    let c31 = k(self, 31);
                    let l = self.u32_op(IrOp::BitAnd(me, c31));
                    let cd = k(self, delta);
                    let sum = self.u32_op(IrOp::IAdd(l, cd));
                    let rotated = self.u32_op(IrOp::BitAnd(sum, c31));
                    let cm = k(self, mask);
                    let kept = self.u32_op(IrOp::BitAnd(l, cm));
                    let cnm = k(self, !mask & 31);
                    let moved = self.u32_op(IrOp::BitAnd(rotated, cnm));
                    let combined = self.u32_op(IrOp::BitOr(kept, moved));
                    let chi = k(self, 0xffff_ffe0);
                    let base = self.u32_op(IrOp::BitAnd(me, chi));
                    self.u32_op(IrOp::BitOr(base, combined))
                } else if control & 0x8000 != 0 {
                    // quad permute: lane (l & 3) takes control bits [2*(l&3) +: 2]
                    let c3 = k(self, 3);
                    let q = self.u32_op(IrOp::BitAnd(me, c3));
                    let c1 = k(self, 1);
                    let sh = self.u32_op(IrOp::Shl(q, c1));
                    let cc = k(self, control);
                    let p0 = self.u32_op(IrOp::LShr(cc, sh));
                    let perm = self.u32_op(IrOp::BitAnd(p0, c3));
                    let cq = k(self, 0xffff_fffc);
                    let base = self.u32_op(IrOp::BitAnd(me, cq));
                    self.u32_op(IrOp::BitOr(base, perm))
                } else {
                    // bit mask: ((l & and_mask) | or_mask) ^ xor_mask within 32 lanes
                    let c31 = k(self, 31);
                    let l = self.u32_op(IrOp::BitAnd(me, c31));
                    let ca = k(self, control & 0x1f);
                    let masked = self.u32_op(IrOp::BitAnd(l, ca));
                    let co = k(self, (control >> 5) & 0x1f);
                    let ored = self.u32_op(IrOp::BitOr(masked, co));
                    let cx = k(self, (control >> 10) & 0x1f);
                    let xored = self.u32_op(IrOp::BitXor(ored, cx));
                    let chi = k(self, 0xffff_ffe0);
                    let base = self.u32_op(IrOp::BitAnd(me, chi));
                    self.u32_op(IrOp::BitOr(base, xored))
                };
                let shuffled = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(val, lane));
                let active = self.source_lane_active(lane);
                let r = self.u32_op(IrOp::Select { cond: active, if_true: shuffled, if_false: self.zero_u32 });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::DsPermuteB32 => {
                // DS_PERMUTE_B32: each lane reads src1 from the unique active lane whose
                // (address >> 2) & 31 equals this lane's index in its 32-lane half; 0 if none
                // (reference EmitPermuteU32, spirvEmitterMemory.cpp:2400-2444)
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src1);
                let a0 = self.read_u32(&inst.src0);
                let coff = self.const_u32(inst.offset);
                let address = self.u32_op(IrOp::IAdd(a0, coff));
                let lane = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
                let c32 = self.const_u32(32);
                let upper = self.bool_u(IrOp::CmpGeU(lane, c32));
                let zero = self.zero_u32;
                let exec = self.exec;
                let mut writers = self.ballot_half_word(exec, upper);
                for bit in 0..5u32 {
                    let cba = self.const_u32(1u32 << (bit + 2));
                    let address_bit = self.u32_op(IrOp::BitAnd(address, cba));
                    let pred = self.bool_u(IrOp::CmpNe(address_bit, zero));
                    let mask = self.ballot_half_word(pred, upper);
                    let cbl = self.const_u32(1u32 << bit);
                    let lane_bit = self.u32_op(IrOp::BitAnd(lane, cbl));
                    let nb = self.bool_u(IrOp::CmpNe(lane_bit, zero));
                    let notmask = self.u32_op(IrOp::BitNot(mask));
                    let selected = self.u32_op(IrOp::Select { cond: nb, if_true: mask, if_false: notmask });
                    writers = self.u32_op(IrOp::BitAnd(writers, selected));
                }
                let active = self.bool_u(IrOp::CmpNe(writers, zero));
                let not31 = self.const_u32(!31u32);
                let base = self.u32_op(IrOp::BitAnd(lane, not31));
                let msb = self.u32_op(IrOp::FindUMsb(writers));
                let srcmsb = self.u32_op(IrOp::BitOr(base, msb));
                let source = self.u32_op(IrOp::Select { cond: active, if_true: srcmsb, if_false: lane });
                let shuffled = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(val, source));
                let r = self.u32_op(IrOp::Select { cond: active, if_true: shuffled, if_false: zero });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::DsBpermuteB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                // the byte address includes the instruction offset (DS_PERMUTE, Memory.cpp:911-916)
                let addr = self.read_u32(&inst.src0);
                let addr = if inst.offset != 0 {
                    let off = self.const_u32(inst.offset);
                    self.u32_op(IrOp::IAdd(addr, off))
                } else {
                    addr
                };
                let val = self.read_u32(&inst.src1);
                // index (addr >> 2) & 31 within the lane's 32-lane half; an EXEC-disabled source
                // reads 0 (reference EmitBpermuteU32 / EmitDsMaskedLaneRead,
                // spirvEmitterMemory.cpp:2393-2404, 49-63)
                let two = self.const_u32(2);
                let idx = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(addr, two));
                let m31 = self.const_u32(31);
                let idx = self.u32_op(IrOp::BitAnd(idx, m31));
                let me = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetSubgroupLocalInvocationId);
                let not31 = self.const_u32(!31u32);
                let half = self.u32_op(IrOp::BitAnd(me, not31));
                let lane = self.u32_op(IrOp::BitOr(half, idx));
                let shuffled = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(val, lane));
                let active = self.source_lane_active(lane);
                let r = self.u32_op(IrOp::Select { cond: active, if_true: shuffled, if_false: self.zero_u32 });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::DsReadU16D16 | Opcode::DsReadU16D16Hi => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let raw = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::SharedLoad { byte_offset },
                );
                let zero = self.zero_u32;
                let c16 = self.const_u32(16);
                let val = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitFieldExtractU {
                        base: raw,
                        offset: zero,
                        count: c16,
                    },
                );
                let out_v = if inst.opcode == Opcode::DsReadU16D16Hi {
                    let old = self.read_u32(&inst.dst);
                    self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitFieldInsert {
                            base: old,
                            insert: val,
                            offset: c16,
                            count: c16,
                        },
                    )
                } else {
                    val
                };
                self.write_operand(&inst.dst, out_v);
                Ok(())
            }
            Opcode::BufferAtomicSwapX2 | Opcode::BufferAtomicOrX2 => {
                // these 64-bit buffer atomics have no lowering (bug 32): never a 32-bit
                // integer substitute
                Err(SafeReason::UnsupportedOpcode { pc: inst.pc, opcode: format!("{:?}", inst.opcode) })
            }
            // V_PACK_B32_F16 / V_MUL_LO_U16 / BUFFER_LOAD/STORE_FORMAT_D16_*
            Opcode::VPackB32F16 => {
                let ra = self.read_16bit_source(&inst.src0);
                let rb = self.read_16bit_source(&inst.src1);
                let m16 = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(ra, m16));
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(rb, c16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(lo, hi));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulLoU16 => {
                let a = self.read_16bit_source(&inst.src0);
                let b = self.read_16bit_source(&inst.src1);
                let m16 = self.const_u32(0xffff);
                let a16 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a, m16));
                let b16 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(b, m16));
                let p = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a16, b16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(p, m16));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMin3F16 | Opcode::VMax3F16 | Opcode::VMed3F16 => {
                let ra = self.read_16bit_source(&inst.src0);
                let rb = self.read_16bit_source(&inst.src1);
                let rc = self.read_16bit_source(&inst.src2);
                let a = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(ra));
                let b = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(rb));
                let c = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(rc));
                let res = match inst.opcode {
                    Opcode::VMin3F16 => {
                        let m = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b));
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(m, c))
                    }
                    Opcode::VMax3F16 => {
                        let m = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b));
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(m, c))
                    }
                    _ => {
                        let lo = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b));
                        let hi = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b));
                        let m = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(hi, c));
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(lo, m))
                    }
                };
                let f0 = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
                let packed = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(res, f0));
                self.write_operand(&inst.dst, packed);
                Ok(())
            }
            // Constant integer compares (reference EmitCompareConstant, Compare.cpp:14-18;
            // Vector.cpp:27-35, :79-87): F is false and T is true for the I32/U32/I64/U64
            // forms; the sources are not read.
            Opcode::VCmpFI32
            | Opcode::VCmpFU32
            | Opcode::VCmpFI64
            | Opcode::VCmpFU64
            | Opcode::VCmpTI32
            | Opcode::VCmpTU32
            | Opcode::VCmpTI64
            | Opcode::VCmpTU64
            | Opcode::VCmpxFI32
            | Opcode::VCmpxFU32
            | Opcode::VCmpxFI64
            | Opcode::VCmpxFU64
            | Opcode::VCmpxTI32
            | Opcode::VCmpxTU32
            | Opcode::VCmpxTI64
            | Opcode::VCmpxTU64 => {
                use Opcode as O;
                let c = if matches!(
                    inst.opcode,
                    O::VCmpTI32 | O::VCmpTU32 | O::VCmpTI64 | O::VCmpTU64 | O::VCmpxTI32 | O::VCmpxTU32 | O::VCmpxTI64 | O::VCmpxTU64
                ) {
                    self.true_val
                } else {
                    self.false_val
                };
                if matches!(
                    inst.opcode,
                    O::VCmpFI32 | O::VCmpFU32 | O::VCmpFI64 | O::VCmpFU64 | O::VCmpTI32 | O::VCmpTU32 | O::VCmpTI64 | O::VCmpTU64
                ) {
                    self.write_vector_mask(&inst.dst, c);
                } else {
                    self.write_cmpx(c);
                }
                Ok(())
            }
            // 64-bit integer vector compares (reference EmitIntegerCompare, Compare.cpp): the
            // words compare separately — the high word signed for the I64 forms — and combine as
            // lt = hi<hi | (hi==hi & lo<lo unsigned), le/ge via the strict form and equality.
            Opcode::VCmpLtI64
            | Opcode::VCmpEqI64
            | Opcode::VCmpLeI64
            | Opcode::VCmpGtI64
            | Opcode::VCmpNeI64
            | Opcode::VCmpGeI64
            | Opcode::VCmpLtU64
            | Opcode::VCmpEqU64
            | Opcode::VCmpLeU64
            | Opcode::VCmpGtU64
            | Opcode::VCmpNeU64
            | Opcode::VCmpGeU64
            | Opcode::VCmpxLtI64
            | Opcode::VCmpxEqI64
            | Opcode::VCmpxLeI64
            | Opcode::VCmpxGtI64
            | Opcode::VCmpxNeI64
            | Opcode::VCmpxGeI64
            | Opcode::VCmpxLtU64
            | Opcode::VCmpxEqU64
            | Opcode::VCmpxLeU64
            | Opcode::VCmpxGtU64
            | Opcode::VCmpxNeU64
            | Opcode::VCmpxGeU64 => {
                use Opcode as O;
                let signed = matches!(
                    inst.opcode,
                    O::VCmpLtI64 | O::VCmpEqI64 | O::VCmpLeI64 | O::VCmpGtI64 | O::VCmpNeI64 | O::VCmpGeI64
                        | O::VCmpxLtI64 | O::VCmpxEqI64 | O::VCmpxLeI64 | O::VCmpxGtI64 | O::VCmpxNeI64 | O::VCmpxGeI64
                );
                let pair = |t: &mut Self, op: &Operand| -> [ValueId; 2] {
                    if op.kind == OperandKind::Vgpr {
                        [t.read_vgpr(op.reg), t.read_vgpr(op.reg + 1)]
                    } else if signed && op.kind == OperandKind::LiteralConstant {
                        // RDNA2 expands signed 64-bit integer literals by sign extension
                        // (EmitIntegerCompare, Compare.cpp:25-29); the inline constants already
                        // sign-extend in read_pair
                        let hi = if (op.value as i32) < 0 { u32::MAX } else { 0 };
                        [t.const_u32(op.value), t.const_u32(hi)]
                    } else {
                        t.read_pair(op)
                    }
                };
                let [a_lo, a_hi] = pair(self, &inst.src0);
                let [b_lo, b_hi] = pair(self, &inst.src1);
                let eq_lo = self.bool_u(IrOp::CmpEq(a_lo, b_lo));
                let eq_hi = self.bool_u(IrOp::CmpEq(a_hi, b_hi));
                let eq = self.emit_bool(IrOp::BoolAnd(eq_lo, eq_hi));
                let lt = matches!(inst.opcode, O::VCmpLtI64 | O::VCmpLtU64 | O::VCmpxLtI64 | O::VCmpxLtU64);
                let le = matches!(inst.opcode, O::VCmpLeI64 | O::VCmpLeU64 | O::VCmpxLeI64 | O::VCmpxLeU64);
                let gt = matches!(inst.opcode, O::VCmpGtI64 | O::VCmpGtU64 | O::VCmpxGtI64 | O::VCmpxGtU64);
                let ge = matches!(inst.opcode, O::VCmpGeI64 | O::VCmpGeU64 | O::VCmpxGeI64 | O::VCmpxGeU64);
                let is_eq = matches!(inst.opcode, O::VCmpEqI64 | O::VCmpEqU64 | O::VCmpxEqI64 | O::VCmpxEqU64);
                let is_ne = matches!(inst.opcode, O::VCmpNeI64 | O::VCmpNeU64 | O::VCmpxNeI64 | O::VCmpxNeU64);
                let strict = if lt || le {
                    let hi = self.bool_u(if signed { IrOp::CmpLtS(a_hi, b_hi) } else { IrOp::CmpLtU(a_hi, b_hi) });
                    let lo = self.bool_u(IrOp::CmpLtU(a_lo, b_lo));
                    let both = self.emit_bool(IrOp::BoolAnd(eq_hi, lo));
                    Some(self.emit_bool(IrOp::BoolOr(hi, both)))
                } else if gt || ge {
                    let hi = self.bool_u(if signed { IrOp::CmpGtS(a_hi, b_hi) } else { IrOp::CmpGtU(a_hi, b_hi) });
                    let lo = self.bool_u(IrOp::CmpGtU(a_lo, b_lo));
                    let both = self.emit_bool(IrOp::BoolAnd(eq_hi, lo));
                    Some(self.emit_bool(IrOp::BoolOr(hi, both)))
                } else {
                    None
                };
                let c = if is_eq {
                    eq
                } else if is_ne {
                    let ne_lo = self.bool_u(IrOp::CmpNe(a_lo, b_lo));
                    let ne_hi = self.bool_u(IrOp::CmpNe(a_hi, b_hi));
                    self.emit_bool(IrOp::BoolOr(ne_lo, ne_hi))
                } else if lt || gt {
                    strict.unwrap()
                } else {
                    // le / ge = strict | equal
                    self.emit_bool(IrOp::BoolOr(strict.unwrap(), eq))
                };
                if matches!(
                    inst.opcode,
                    O::VCmpLtI64 | O::VCmpEqI64 | O::VCmpLeI64 | O::VCmpGtI64 | O::VCmpNeI64 | O::VCmpGeI64
                        | O::VCmpLtU64 | O::VCmpEqU64 | O::VCmpLeU64 | O::VCmpGtU64 | O::VCmpNeU64
                        | O::VCmpGeU64
                ) {
                    self.write_vector_mask(&inst.dst, c);
                } else {
                    self.write_cmpx(c);
                }
                Ok(())
            }
            // BufferAtomicCmpswap / DsCmpstRtnB32 / DsMinF32 / DsWriteB16 / ImageAtomic*
            Opcode::BufferAtomicCmpswap => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::ATOMIC,
                    false,
                    false,
                );
                let off = self.compute_mubuf_dword_offset(inst, buf);
                let val = self.read_vgpr(inst.dst.reg);
                let cmp = self.read_vgpr(inst.dst.reg + 1);
                let old = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BufferAtomic {
                        buffer: buf,
                        dword_offset: off,
                        op: AtomicOp::CmpSwap,
                        value: val,
                        compare: Some(cmp),
                    },
                );
                if inst.glc {
                    self.set_vgpr(inst.dst.reg, old);
                }
                Ok(())
            }
            // 64-bit LDS atomics through the u64 view (Memory.cpp:1065-1109): DS_ADD_U64 and
            // DS_OR_B64 discard the result, DS_MAX_RTN_U64 returns the old pair.
            Opcode::DsAddU64 | Opcode::DsOrB64 | Opcode::DsMaxRtnU64 => {
                self.ir.resources.uses_shared_memory = true;
                self.ir.resources.uses_int64_atomics = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let hi_op = Operand { reg: inst.src1.reg + 1, ..inst.src1 };
                let value_lo = self.read_u32(&inst.src1);
                let value_hi = self.read_u32(&hi_op);
                let op = match inst.opcode {
                    Opcode::DsAddU64 => AtomicOp::Add,
                    Opcode::DsOrB64 => AtomicOp::Or,
                    _ => AtomicOp::UMax,
                };
                let old = self.ir.emit(
                    bb,
                    IrType::Vec2U32,
                    Uniformity::Varying,
                    IrOp::SharedAtomic64 {
                        byte_offset,
                        op,
                        value_lo,
                        value_hi,
                        compare_lo: value_lo,
                        compare_hi: value_hi,
                    },
                );
                if inst.opcode == Opcode::DsMaxRtnU64 {
                    let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 0 });
                    let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 1 });
                    self.write_operand(&inst.dst, lo);
                    self.write_operand(&Operand { reg: inst.dst.reg + 1, ..inst.dst }, hi);
                }
                Ok(())
            }
            // DS_MSKOR_B32 (Memory.cpp:1117, SharedAtomicMaskedOr32): src1 is the mask, src2
            // the value bits; the emitter computes (old & ~mask) | value in a CAS loop.
            Opcode::DsMskorB32 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self.u32_op(IrOp::IAdd(addr, off));
                let mask = self.read_u32(&inst.src1);
                let value = self.read_u32(&inst.src2);
                self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::SharedAtomic { byte_offset, op: AtomicOp::MaskedOr, value, compare: Some(mask) },
                );
                Ok(())
            }
            Opcode::DsCmpstRtnB64 => {
                // SHC7: 64-bit LDS compare-and-swap through the u64 LDS view
                // (SharedAtomicCmpSwap64, Memory.cpp:1102; EmitSharedAtomic64
                // spirvEmitterMemory.cpp:2080-2121). DS_ATOMIC reads src1 as the
                // value and src2 as the comparator slot (Memory.cpp:549-556); the
                // emitter stores Arg2 and compares Arg1 because RDNA2 DS compares
                // DATA and stores DATA2, opposite to BUFFER atomics
                // (spirvEmitterMemory.cpp:2116-2119). Each operand is a VGPR pair.
                self.ir.resources.uses_shared_memory = true;
                self.ir.resources.uses_int64_atomics = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let pair = |t: &mut Self, op: &Operand| {
                    let hi = Operand { reg: op.reg + 1, ..*op };
                    (t.read_u32(op), t.read_u32(&hi))
                };
                let (compare_lo, compare_hi) = pair(self, &inst.src1);
                let (value_lo, value_hi) = pair(self, &inst.src2);
                let old = self.ir.emit(
                    bb,
                    IrType::Vec2U32,
                    Uniformity::Varying,
                    IrOp::SharedAtomic64 {
                        byte_offset,
                        op: AtomicOp::CmpSwap,
                        value_lo,
                        value_hi,
                        compare_lo,
                        compare_hi,
                    },
                );
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 0 });
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 1 });
                self.write_operand(&inst.dst, lo);
                self.write_operand(&Operand { reg: inst.dst.reg + 1, ..inst.dst }, hi);
                Ok(())
            }
            Opcode::DsCmpstRtnB32 | Opcode::DsMinF32 | Opcode::DsMaxF32 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let v0 = self.read_u32(&inst.src1);
                let v1 = self.read_u32(&inst.src2);
                let old = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::SharedAtomic {
                        byte_offset,
                        // SHC7: float order (SharedAtomicFMin32/FMax32, Memory.cpp:1181-1184; was
                        // UMin/UMax, wrong for negative values) with DATA0 as the value (DS_ATOMIC
                        // passes src1, Memory.cpp:543-558)
                        op: match inst.opcode {
                            Opcode::DsMinF32 => AtomicOp::FMin,
                            Opcode::DsMaxF32 => AtomicOp::FMax,
                            _ => AtomicOp::CmpSwap,
                        },
                        value: if matches!(inst.opcode, Opcode::DsMinF32 | Opcode::DsMaxF32) { v0 } else { v1 },
                        compare: if matches!(inst.opcode, Opcode::DsMinF32 | Opcode::DsMaxF32) {
                            None
                        } else {
                            Some(v0)
                        },
                    },
                );
                if inst.opcode == Opcode::DsCmpstRtnB32 {
                    self.write_operand(&inst.dst, old);
                }
                Ok(())
            }
            Opcode::DsWriteB16 | Opcode::DsWriteB16D16Hi => {
                // a 16-bit store into its dword: clear then set the half with two atomics so
                // lanes writing the other half of the same dword are not lost (reference stores
                // 16 bits, Memory.cpp:190-215)
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let raw = self.read_u32(&inst.src1);
                let c16 = self.const_u32(16);
                let value = if inst.opcode == Opcode::DsWriteB16D16Hi { self.u32_op(IrOp::LShr(raw, c16)) } else { raw };
                let m = self.const_u32(0xffff);
                let half = self.u32_op(IrOp::BitAnd(value, m));
                let two = self.const_u32(2);
                let c3 = self.const_u32(3);
                let half_idx = self.u32_op(IrOp::LShr(byte_offset, two));
                let _ = half_idx;
                let sub = self.u32_op(IrOp::BitAnd(byte_offset, two));
                let sh = self.u32_op(IrOp::Shl(sub, c3));
                let keep_bits = self.u32_op(IrOp::Shl(m, sh));
                let keep = self.u32_op(IrOp::BitNot(keep_bits));
                let set = self.u32_op(IrOp::Shl(half, sh));
                self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op: AtomicOp::And, value: keep, compare: None });
                self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op: AtomicOp::Or, value: set, compare: None });
                Ok(())
            }
            Opcode::ImageAtomicSwap
            | Opcode::ImageAtomicCmpswap
            | Opcode::ImageAtomicAdd
            | Opcode::ImageAtomicSmin
            | Opcode::ImageAtomicUmin
            | Opcode::ImageAtomicSmax
            | Opcode::ImageAtomicUmax
            | Opcode::ImageAtomicAnd
            | Opcode::ImageAtomicOr
            | Opcode::ImageAtomicXor
            | Opcode::ImageAtomicFmin
            | Opcode::ImageAtomicFmax => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let src = self.resolve_resource_source(inst.src1.reg, dwords);
                let img = self.ir.resources.get_or_insert_image(
                    src,
                    AccessFlags::ATOMIC,
                    inst.image_dimension,
                    false,
                    inst.image_cube,
                    false,
                    inst.image_r128,
                );
                let coords = self.mimg_texel_address(inst, false).coords; // SHCBIND
                let val = self.read_vgpr(inst.dst.reg);
                let cmp = if inst.opcode == Opcode::ImageAtomicCmpswap {
                    Some(self.read_vgpr(inst.dst.reg + 1))
                } else {
                    None
                };
                let op = match inst.opcode {
                    Opcode::ImageAtomicSwap => AtomicOp::Swap,
                    Opcode::ImageAtomicCmpswap => AtomicOp::CmpSwap,
                    Opcode::ImageAtomicAdd => AtomicOp::Add,
                    Opcode::ImageAtomicSmin => AtomicOp::SMin,
                    Opcode::ImageAtomicUmin => AtomicOp::UMin,
                    Opcode::ImageAtomicSmax => AtomicOp::SMax,
                    Opcode::ImageAtomicUmax => AtomicOp::UMax,
                    Opcode::ImageAtomicFmin => AtomicOp::FMin,
                    Opcode::ImageAtomicFmax => AtomicOp::FMax,
                    Opcode::ImageAtomicAnd => AtomicOp::And,
                    Opcode::ImageAtomicOr => AtomicOp::Or,
                    _ => AtomicOp::Xor,
                };
                let old = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::ImageAtomic {
                        image: img,
                        coords,
                        op,
                        value: val,
                        compare: cmp,
                    },
                );
                if inst.glc {
                    self.set_vgpr(inst.dst.reg, old);
                }
                Ok(())
            }
            // FP16 pixel interpolation (V_INTERP_P1LL_F16 / V_INTERP_P2_F16)
            Opcode::VInterpP1llF16 | Opcode::VInterpP2F16 => {
                let attr = self.ir.emit(
                    bb,
                    IrType::F32,
                    Uniformity::Varying,
                    IrOp::LoadInputAttr {
                        location: inst.src1.value,
                        component: inst.src2.value as u8,
                    },
                );
                let bits = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitcastF32ToU32(attr));
                self.write_operand(&inst.dst, bits);
                Ok(())
            }
            // Sub-dword MUBUF loads (BufferLoadUshort/Sshort/Ubyte/Sbyte and the D16 forms)
            Opcode::BufferLoadUbyte
            | Opcode::BufferLoadUbyteD16
            | Opcode::BufferLoadUbyteD16Hi
            | Opcode::BufferLoadSbyte
            | Opcode::BufferLoadSbyteD16
            | Opcode::BufferLoadSbyteD16Hi
            | Opcode::BufferLoadShortD16
            | Opcode::BufferLoadShortD16Hi
            | Opcode::BufferLoadUshort
            | Opcode::BufferLoadSshort => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::READ,
                    false,
                    false,
                );
                let byte = self.compute_mubuf_byte_address(inst, buf);
                let two = self.const_u32(2);
                let off = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(byte, two));
                let raw = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BufferLoad {
                        buffer: buf,
                        dword_offset: off,
                        count: 1,
                        unchecked_bounds: false,
                    },
                );
                // the byte within the dword (a 16-bit value crossing a dword is not modelled)
                let three = self.const_u32(3);
                let low = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(byte, three));
                let shift = self.const_u32(3);
                let bit = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(low, shift));
                let width = if matches!(
                    inst.opcode,
                    Opcode::BufferLoadUshort
                        | Opcode::BufferLoadSshort
                        | Opcode::BufferLoadShortD16
                        | Opcode::BufferLoadShortD16Hi
                ) {
                    16u32
                } else {
                    8u32
                };
                let signed = matches!(
                    inst.opcode,
                    Opcode::BufferLoadSbyte
                        | Opcode::BufferLoadSbyteD16
                        | Opcode::BufferLoadSbyteD16Hi
                        | Opcode::BufferLoadSshort
                );
                let cnt = self.const_u32(width);
                let val = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    if signed {
                        IrOp::BitFieldExtractS {
                            base: raw,
                            offset: bit,
                            count: cnt,
                        }
                    } else {
                        IrOp::BitFieldExtractU {
                            base: raw,
                            offset: bit,
                            count: cnt,
                        }
                    },
                );
                // the D16 forms write the widened value into the destination's selected 16-bit
                // half and preserve the other half (the decoder sets sdwa_sel 4/5 and the
                // default sdwa_dst_unused=2 merge, WriteRawU32 Translate.cpp:278-320)
                let d16 = matches!(
                    inst.opcode,
                    Opcode::BufferLoadUbyteD16
                        | Opcode::BufferLoadUbyteD16Hi
                        | Opcode::BufferLoadSbyteD16
                        | Opcode::BufferLoadSbyteD16Hi
                        | Opcode::BufferLoadShortD16
                        | Opcode::BufferLoadShortD16Hi
                );
                if d16 {
                    let bit_off = if inst.dst.sdwa_sel == 5 { 16 } else { 0 };
                    let off_v = self.const_u32(bit_off);
                    let cnt_v = self.const_u32(16);
                    let old = self.read_vgpr(inst.dst.reg);
                    let merged = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldInsert {
                        base: old,
                        insert: val,
                        offset: off_v,
                        count: cnt_v,
                    });
                    self.set_vgpr(inst.dst.reg, merged);
                } else {
                    self.set_vgpr(inst.dst.reg, val);
                }
                Ok(())
            }
            // S_NAND_B64, S_NOR_B64 (S_ORN2_* already handled below)
            Opcode::SNandB64 | Opcode::SNorB64 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = match inst.opcode {
                    Opcode::SNandB64 => {
                        let ab = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(a, b));
                        self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(ab))
                    }
                    _ => {
                        let ab = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(a, b));
                        self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(ab))
                    }
                };
                self.write_operand(&inst.dst, r);
                if inst.dst.kind == OperandKind::Sgpr {
                    let a_hi = if inst.src0.kind == OperandKind::Sgpr {
                        self.read_sgpr(inst.src0.reg + 1)
                    } else {
                        self.zero_u32
                    };
                    let b_hi = if inst.src1.kind == OperandKind::Sgpr {
                        self.read_sgpr(inst.src1.reg + 1)
                    } else {
                        self.zero_u32
                    };
                    let r_hi = match inst.opcode {
                        Opcode::SNandB64 => {
                            let ab = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(a_hi, b_hi));
                            self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(ab))
                        }
                        _ => {
                            let ab = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(a_hi, b_hi));
                            self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(ab))
                        }
                    };
                    self.sgpr.insert(inst.dst.reg + 1, r_hi);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                self.scc = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpNe(r, self.zero_u32));
                Ok(())
            }
            Opcode::SOrn2SaveexecB32 | Opcode::SOrn2SaveexecB64 => {
                let old_exec = self.exec;
                let s0 = self.read_u32(&inst.src0);
                let s0_nz = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpNe(s0, self.zero_u32));
                let false_v = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false));
                let not_exec = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: old_exec,
                        if_true: false_v,
                        if_false: self.true_val,
                    },
                );
                let new_exec = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: s0_nz,
                        if_true: self.true_val,
                        if_false: not_exec,
                    },
                );
                let all_ones = self.const_u32(u32::MAX);
                let old_u = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: old_exec,
                        if_true: all_ones,
                        if_false: self.zero_u32,
                    },
                );
                self.write_operand(&inst.dst, old_u);
                self.exec = new_exec;
                self.scc = new_exec;
                Ok(())
            }
            // S_BITCMP0 / S_BITCMP1 / S_BITSET0 / S_BITSET1 / S_BFM_B64
            Opcode::SBitcmp0B32 | Opcode::SBitcmp1B32 | Opcode::SBitcmp0B64 | Opcode::SBitcmp1B64 => {
                let s0 = self.read_u32(&inst.src0);
                let s1 = self.read_u32(&inst.src1);
                let mask31 = self.const_u32(31);
                let one = self.const_u32(1);
                let idx = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s1, mask31));
                let bit = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(s0, idx));
                let lsb = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(bit, one));
                let expect = if matches!(inst.opcode, Opcode::SBitcmp1B32 | Opcode::SBitcmp1B64) {
                    one
                } else {
                    self.zero_u32
                };
                self.scc = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpEq(lsb, expect));
                Ok(())
            }
            Opcode::SBitset0B32 | Opcode::SBitset1B32 | Opcode::SBitset0B64 | Opcode::SBitset1B64 => {
                let cur = self.read_u32(&inst.dst);
                let s0 = self.read_u32(&inst.src0);
                let mask31 = self.const_u32(31);
                let one = self.const_u32(1);
                let idx = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(s0, mask31));
                let bit = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(one, idx));
                let r = if matches!(inst.opcode, Opcode::SBitset1B32 | Opcode::SBitset1B64) {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(cur, bit))
                } else {
                    let nb = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(bit));
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(cur, nb))
                };
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SBfmB64 => {
                // ((1 << (s0 & 63)) - 1) << (s1 & 63) on 64 bits (reference S_BFM_B64,
                // Integer.cpp:416-424)
                let count = self.read_u32(&inst.src0);
                let offset = self.read_u32(&inst.src1);
                let one = self.const_u32(1);
                let (l, h) = self.shift64(one, self.zero_u32, count, 0);
                let ml = self.u32_op(IrOp::ISub(l, one));
                let borrow = self.bool_u(IrOp::CmpEq(l, self.zero_u32));
                let bv = self.u32_op(IrOp::Select { cond: borrow, if_true: one, if_false: self.zero_u32 });
                let mh = self.u32_op(IrOp::ISub(h, bv));
                let (rl, rh) = self.shift64(ml, mh, offset, 0);
                self.write_pair(&inst.dst, [rl, rh]);
                Ok(())
            }
            // V_WRITELANE_B32 / V_READLANE_B32 / V_PERMLANE16_B32 / V_PERMLANEX16_B32
            Opcode::VWritelaneB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                // the lane index wraps at the wave size (reference Control.cpp:482-490)
                let lane_raw = self.read_u32(&inst.src1);
                let lane_mask = self.const_u32(if self.cfg.wave_size == 32 { 31 } else { 63 });
                let target_lane = self.emit_u32(IrOp::BitAnd(lane_raw, lane_mask));
                let cur_lane = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::GetSubgroupLocalInvocationId,
                );
                let old = self.read_u32(&inst.dst);
                let is_target = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Varying,
                    IrOp::CmpEq(cur_lane, target_lane),
                );
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::Select {
                        cond: is_target,
                        if_true: val,
                        if_false: old,
                    },
                );
                let lane_const = self.const_value(lane_raw).map(|l| l & if self.cfg.wave_size == 32 { 31 } else { 63 });
                self.writelanes.insert(r, (lane_const, val, old));
                // V_WRITELANE writes its lane whatever EXEC says (reference Control.cpp:489,
                // SetVectorReg without the EXEC select)
                if inst.dst.kind == OperandKind::Vgpr {
                    self.vgpr.insert(inst.dst.reg, r);
                }
                Ok(())
            }
            Opcode::VReadlaneB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                let lane_raw = self.read_u32(&inst.src1);
                // lane & (wave size - 1) (reference V_READLANE_B32, Control.cpp:475-480)
                let m = self.const_u32(self.cfg.wave_size.max(1) - 1);
                // a lane an earlier V_WRITELANE wrote (an SGPR spilled to a VGPR lane) reads that
                // value (reference ReadLaneElimination.cpp:18-60)
                let lane = self.u32_op(IrOp::BitAnd(lane_raw, m));
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::SubgroupShuffle(val, lane),
                );
                if let Some(l) = self.const_value(lane_raw) {
                    self.readlanes.push((r, val, l & (self.cfg.wave_size.max(1) - 1)));
                }
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VPermlane16B32 | Opcode::VPermlanex16B32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                let cur_lane = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::GetSubgroupLocalInvocationId,
                );
                let target = if inst.opcode == Opcode::VPermlanex16B32 {
                    let c16 = self.const_u32(16);
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitXor(cur_lane, c16))
                } else {
                    cur_lane
                };
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::SubgroupShuffle(val, target),
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // V_MBCNT_LO_U32_B32 / V_MBCNT_HI_U32_B32
            Opcode::VMbcntLoU32B32 | Opcode::VMbcntHiU32B32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let mask = self.read_u32(&inst.src0);
                let acc = self.read_u32(&inst.src1);
                let lane = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::GetSubgroupLocalInvocationId,
                );
                // thread mask of the lanes below this one inside the 32-bit half the
                // instruction covers (reference V_MBCNT_U32_B32, Integer.cpp:347-358): LO counts
                // all bits for lanes >= 32, HI counts nothing for lanes < 32
                let one = self.const_u32(1);
                let m31 = self.const_u32(31);
                let local = self.u32_op(IrOp::BitAnd(lane, m31));
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(one, local));
                let below = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(sh, one));
                let c32 = self.const_u32(32);
                let high_lane = self.bool_u(IrOp::CmpGeU(lane, c32));
                let ones = self.const_u32(u32::MAX);
                let low_mask = if inst.opcode == Opcode::VMbcntLoU32B32 {
                    self.u32_op(IrOp::Select { cond: high_lane, if_true: ones, if_false: below })
                } else {
                    self.u32_op(IrOp::Select { cond: high_lane, if_true: below, if_false: self.zero_u32 })
                };
                let masked = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(mask, low_mask));
                let cnt = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitCount(masked));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(cnt, acc));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // V_MAD_U32_U24
            Opcode::VMadU32U24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let m24 = self.const_u32(0x00ff_ffff);
                let a24 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a, m24));
                let b24 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(b, m24));
                let p = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a24, b24));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(p, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // S_CSELECT_B64: 64-bit scalar select based on SCC (RDNA2 §8.2 / ScalarAluOps.cpp)
            Opcode::SCselectB64 => {
                let a_lo = self.read_u32(&inst.src0);
                let a_hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let b_lo = self.read_u32(&inst.src1);
                let b_hi = if inst.src1.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src1.reg + 1)
                } else {
                    self.zero_u32
                };
                let lo = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.scc,
                        if_true: a_lo,
                        if_false: b_lo,
                    },
                );
                let hi = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.scc,
                        if_true: a_hi,
                        if_false: b_hi,
                    },
                );
                self.write_operand(&inst.dst, lo);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, hi);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                Ok(())
            }
            // S_BFE_U64 / S_BFE_I64: 64-bit scalar bitfield extract (RDNA2 §8.2 / ScalarAluOps.cpp)
            Opcode::SBfeU64 => {
                // (src >> offset) & mask(count), offset = src1[5:0], count = src1[22:16]
                // (reference S_BFE_U64, Integer.cpp:442-458)
                let w = self.read_pair(&inst.src0);
                let field = self.read_u32(&inst.src1);
                let m63 = self.const_u32(63);
                let offset = self.u32_op(IrOp::BitAnd(field, m63));
                let c16 = self.const_u32(16);
                let m7f = self.const_u32(0x7f);
                let cs = self.u32_op(IrOp::LShr(field, c16));
                let count = self.u32_op(IrOp::BitAnd(cs, m7f));
                let c32 = self.const_u32(32);
                let low_count = self.u32_op(IrOp::UMin(count, c32));
                let rest = self.u32_op(IrOp::ISub(count, low_count));
                let high_count = self.u32_op(IrOp::UMin(rest, c32));
                let mask_lo = self.right_mask32(low_count);
                let mask_hi = self.right_mask32(high_count);
                let (sl, sh) = self.shift64(w[0], w[1], offset, 1);
                let rl = self.u32_op(IrOp::BitAnd(sl, mask_lo));
                let rh = self.u32_op(IrOp::BitAnd(sh, mask_hi));
                self.write_pair(&inst.dst, [rl, rh]);
                let or_all = self.u32_op(IrOp::BitOr(rl, rh));
                self.scc = self.bool_u(IrOp::CmpNe(or_all, self.zero_u32));
                Ok(())
            }
            Opcode::SBfeI64 => {
                let lo = self.read_u32(&inst.src0);
                let hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let ctrl = self.read_u32(&inst.src1);
                let mask31 = self.const_u32(31);
                let c16 = self.const_u32(16);
                let c32 = self.const_u32(32);
                let c127 = self.const_u32(0x7f);
                let off_lo = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(ctrl, mask31));
                let width_sh = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(ctrl, c16));
                let width = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(width_sh, c127));
                let w32 = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::UMin(width, c32));
                let res_lo = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    if inst.opcode == Opcode::SBfeI64 {
                        IrOp::BitFieldExtractS {
                            base: lo,
                            offset: off_lo,
                            count: w32,
                        }
                    } else {
                        IrOp::BitFieldExtractU {
                            base: lo,
                            offset: off_lo,
                            count: w32,
                        }
                    },
                );
                let res_hi = if inst.opcode == Opcode::SBfeI64 {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::AShr(hi, mask31))
                } else {
                    self.zero_u32
                };
                self.write_operand(&inst.dst, res_lo);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, res_hi);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(res_lo, self.zero_u32),
                );
                Ok(())
            }
            // 64-bit scalar shifts (RDNA2 §8.2 / ScalarAluOps.cpp)
            Opcode::SLshlB64 | Opcode::SLshrB64 | Opcode::SAshrI64 => {
                // 64-bit shift by src1 & 63; a signed literal sign-extends for S_ASHR_I64
                // (reference SimpleInteger / S_ASHR_I64, Integer.cpp:132-180)
                let w = self.read_pair(&inst.src0);
                let hi = if inst.opcode == Opcode::SAshrI64 && inst.src0.kind == OperandKind::LiteralConstant {
                    let c31 = self.const_u32(31);
                    self.u32_op(IrOp::AShr(w[0], c31))
                } else {
                    w[1]
                };
                let s = self.read_u32(&inst.src1);
                let kind = match inst.opcode {
                    Opcode::SLshlB64 => 0,
                    Opcode::SLshrB64 => 1,
                    _ => 2,
                };
                let (res_lo, res_hi) = self.shift64(w[0], hi, s, kind);
                self.write_pair(&inst.dst, [res_lo, res_hi]);
                let or_all = self.u32_op(IrOp::BitOr(res_lo, res_hi));
                self.scc = self.bool_u(IrOp::CmpNe(or_all, self.zero_u32));
                Ok(())
            }

            // SHCWAVE: memory ordering the reference emits (store completion: S_WAITCNT_VSCNT
            // null, 0, Control.cpp:184-190 -> spirvEmitterFlow.cpp:703-709; GL0/GL1 invalidate:
            // Memory.cpp:946-949 -> spirvEmitterFlow.cpp:711-717); see `IrOp::Barrier`
            Opcode::SWaitcntVscnt => {
                if inst.src0.kind == OperandKind::Null && inst.src1.value & 63 == 0 {
                    self.ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: false, memory: true });
                }
                Ok(())
            }
            Opcode::BufferGl0Inv | Opcode::BufferGl1Inv => {
                self.ir.emit(bb, IrType::Void, Uniformity::Uniform, IrOp::Barrier { workgroup: false, memory: false });
                Ok(())
            }
            Opcode::SBarrier => {
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Uniform,
                    IrOp::Barrier {
                        workgroup: true,
                        memory: true,
                    },
                );
                Ok(())
            }

            // Scalar moves & ALU
            Opcode::SMovB32 | Opcode::SMovkI32 => {
                let v = self.read_u32(&inst.src0);
                let src_origin = if inst.src0.kind == OperandKind::Sgpr {
                    self.srt_origin.get(&inst.src0.reg).cloned()
                } else {
                    None
                };
                self.write_operand(&inst.dst, v);
                if let (OperandKind::Sgpr, Some(orig)) = (inst.dst.kind, src_origin) {
                    self.srt_origin.insert(inst.dst.reg, orig);
                }
                Ok(())
            }
            Opcode::SMovB64 => {
                let lo = self.read_u32(&inst.src0);
                self.write_operand(&inst.dst, lo);
                if inst.dst.kind == OperandKind::Sgpr && inst.src0.kind == OperandKind::Sgpr {
                    let hi = self.read_sgpr(inst.src0.reg + 1);
                    self.sgpr.insert(inst.dst.reg + 1, hi);
                    if let Some(orig) = self.srt_origin.get(&inst.src0.reg).cloned() {
                        self.srt_origin.insert(inst.dst.reg, orig);
                    }
                }
                Ok(())
            }
            // S_BREV_B64 (Scalar.cpp:219-225): bit-reverse each word and write them swapped.
            Opcode::SBrevB64 => {
                let [lo, hi] = self.read_pair(&inst.src0);
                let rlo = self.u32_op(IrOp::BitReverse(lo));
                let rhi = self.u32_op(IrOp::BitReverse(hi));
                self.write_operand(&inst.dst, rhi);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, rlo);
                }
                Ok(())
            }
            // S_CMOV_B64 (ScalarSelect64, Control.cpp:255-262): per-word select on SCC, the
            // false source being the destination pair itself.
            // S_MEMREALTIME (Memory.cpp:972-973): the device clock as a scalar u32 pair.
            Opcode::SMemrealtime => {
                let clk = self.ir.emit(bb, IrType::Vec2U32, Uniformity::Uniform, IrOp::RealtimeClock);
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: clk, index: 0 });
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ExtractElement { composite: clk, index: 1 });
                self.write_operand(&inst.dst, lo);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, hi);
                }
                Ok(())
            }
            // S_GETREG_B32 (Scalar.cpp:23-32): only the compute HW_ID2 selectors — queue id 6
            // for 0x1818, zero for 0x0a18; anything else is unsupported.
            Opcode::SGetregB32 if self.cfg.stage == Stage::Compute && inst.src0.value == 0x1818 => {
                let v = self.const_u32(6);
                self.write_operand(&inst.dst, v);
                Ok(())
            }
            Opcode::SGetregB32 if self.cfg.stage == Stage::Compute && inst.src0.value == 0x0a18 => {
                let v = self.const_u32(0);
                self.write_operand(&inst.dst, v);
                Ok(())
            }
            Opcode::SCmovB64 => {
                let lhs = self.read_pair(&inst.src0);
                let rhs = self.read_pair(&inst.dst);
                for (w, (&t, &f)) in lhs.iter().zip(rhs.iter()).enumerate() {
                    let sel = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Uniform,
                        IrOp::Select { cond: self.scc, if_true: t, if_false: f },
                    );
                    if w == 0 {
                        self.write_operand(&inst.dst, sel);
                    } else if inst.dst.kind == OperandKind::Sgpr {
                        self.sgpr.insert(inst.dst.reg + 1, sel);
                    }
                }
                Ok(())
            }
            // S_FLBIT_I32_I64 = S_FF_I32_B64(find_zero=false, from_msb=true, sign=true)
            // (Scalar.cpp:290, Integer.cpp:211-234): bits equal to the sign become zero, the
            // leading bit index is the trailing index of the bit-reversed swapped words, and a
            // missing bit stays ~0 via the OR-ed 32.
            Opcode::SFlbitI32I64 => {
                let [mut lo, mut hi] = self.read_pair(&inst.src0);
                if inst.src0.kind == OperandKind::LiteralConstant {
                    let c31 = self.const_u32(31);
                    hi = self.u32_op(IrOp::AShr(lo, c31));
                }
                let c31 = self.const_u32(31);
                let mask = self.u32_op(IrOp::AShr(hi, c31));
                let xlo = self.u32_op(IrOp::BitXor(lo, mask));
                let xhi = self.u32_op(IrOp::BitXor(hi, mask));
                let rlo = self.u32_op(IrOp::BitReverse(xlo));
                let rhi = self.u32_op(IrOp::BitReverse(xhi));
                // after the swap, xhi's reversal is the low search word
                let low = self.u32_op(IrOp::FindILsb(rhi));
                let high_raw = self.u32_op(IrOp::FindILsb(rlo));
                let c32 = self.const_u32(32);
                let high = self.u32_op(IrOp::BitOr(high_raw, c32));
                let r = self.u32_op(IrOp::UMin(low, high));
                self.write_operand(&inst.dst, r);
                Ok(())
            }

            Opcode::SCmovB32 | Opcode::SCmovkI32 => {
                let a = self.read_u32(&inst.src0);
                let prev = self.read_u32(&inst.dst);
                let sel = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.scc,
                        if_true: a,
                        if_false: prev,
                    },
                );
                self.write_operand(&inst.dst, sel);
                Ok(())
            }
            Opcode::SCselectB32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let sel = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.scc,
                        if_true: a,
                        if_false: b,
                    },
                );
                self.write_operand(&inst.dst, sel);
                Ok(())
            }
            Opcode::SAddU32 | Opcode::SAddcU32 => {
                // Control.cpp:89-106: carry out; S_ADDC adds SCC (0/1) and carries again on wrap
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let partial = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(a, b));
                let mut r = partial;
                let mut carry = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(partial, a));
                if inst.opcode == Opcode::SAddcU32 {
                    let one = self.const_u32(1);
                    let cin = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Select { cond: self.scc, if_true: one, if_false: self.zero_u32 });
                    r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(partial, cin));
                    let c2 = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(r, partial));
                    carry = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::BoolOr(carry, c2));
                }
                self.write_operand(&inst.dst, r);
                self.scc = carry;
                Ok(())
            }
            Opcode::SSubU32 | Opcode::SSubbU32 => {
                // Control.cpp:108-139: borrow out; S_SUBB subtracts SCC (0/1)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let partial = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ISub(a, b));
                let mut r = partial;
                let mut borrow = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpGtU(b, a));
                if inst.opcode == Opcode::SSubbU32 {
                    let one = self.const_u32(1);
                    let bin = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Select { cond: self.scc, if_true: one, if_false: self.zero_u32 });
                    r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ISub(partial, bin));
                    let b2 = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpGtU(bin, partial));
                    borrow = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::BoolOr(borrow, b2));
                }
                self.write_operand(&inst.dst, r);
                self.scc = borrow;
                Ok(())
            }
            Opcode::SAddI32 | Opcode::SSubI32 => {
                // Scalar.cpp S_ADD_SUB_I32: SCC = signed overflow
                let sub = inst.opcode == Opcode::SSubI32;
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, if sub { IrOp::ISub(a, b) } else { IrOp::IAdd(a, b) });
                let moved = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, if sub { IrOp::CmpGeS(a, r) } else { IrOp::CmpGeS(r, a) });
                let b_nonneg = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpGeS(b, self.zero_u32));
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::BoolXor(moved, b_nonneg));
                Ok(())
            }
            Opcode::SMulI32 | Opcode::SMulkI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IMul(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SMulHiU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IMulHiU32(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SMulHiI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IMulHiI32(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SAndB32 | Opcode::SOrB32 | Opcode::SXorB32
            | Opcode::SAndB64 | Opcode::SOrB64 | Opcode::SXorB64 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::SAndB32 | Opcode::SAndB64 => IrOp::BitAnd(a, b),
                    Opcode::SOrB32 | Opcode::SOrB64 => IrOp::BitOr(a, b),
                    _ => IrOp::BitXor(a, b),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SAndn2B32 | Opcode::SAndn2B64 | Opcode::SOrn2B32 | Opcode::SOrn2B64 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let nb = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(b));
                let op = match inst.opcode {
                    Opcode::SAndn2B32 | Opcode::SAndn2B64 => IrOp::BitAnd(a, nb),
                    _ => IrOp::BitOr(a, nb),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SNandB32 | Opcode::SNorB32 | Opcode::SXnorB32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let inner = match inst.opcode {
                    Opcode::SNandB32 => IrOp::BitAnd(a, b),
                    Opcode::SNorB32 => IrOp::BitOr(a, b),
                    _ => IrOp::BitXor(a, b),
                };
                let t = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, inner);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(t));
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SNotB32 | Opcode::SNotB64 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitNot(a));
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SAbsI32 => {
                let a = self.read_u32(&inst.src0);
                let neg = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ISub(self.zero_u32, a));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::SMax(a, neg));
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SSextI32I8 | Opcode::SSextI32I16 => {
                let a = self.read_u32(&inst.src0);
                let bits = if inst.opcode == Opcode::SSextI32I8 { 8 } else { 16 };
                let cnt = self.const_u32(bits);
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::BitFieldExtractS {
                        base: a,
                        offset: self.zero_u32,
                        count: cnt,
                    },
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SBrevB32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitReverse(a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SBcnt1I32B32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitCount(a));
                self.write_operand(&inst.dst, r);
                // SCC = result != 0 (reference SimpleInteger update_scc, Scalar.cpp:237-239)
                self.scc = self.bool_u(IrOp::CmpNe(r, self.zero_u32));
                Ok(())
            }
            Opcode::SFf1I32B32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::FindILsb(a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SFlbitI32B32 => {
                // S_FLBIT_I32_B32 is V_FFBH_U32 (reference Scalar.cpp:287, Integer.cpp:248-253)
                let a = self.read_u32(&inst.src0);
                let msb = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::FindUMsb(a));
                let c31 = self.const_u32(31);
                let pos = self.u32_op(IrOp::ISub(c31, msb));
                let nz = self.bool_u(IrOp::CmpNe(a, self.zero_u32));
                let ones = self.const_u32(u32::MAX);
                let r = self.u32_op(IrOp::Select { cond: nz, if_true: pos, if_false: ones });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::SBfeU32 | Opcode::SBfeI32 => {
                let base = self.read_u32(&inst.src0);
                let packed = self.read_u32(&inst.src1);
                let m31 = self.const_u32(31);
                let m7f = self.const_u32(0x7f);
                let c16 = self.const_u32(16);
                let offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(packed, m31));
                let shifted = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(packed, c16));
                let count_raw = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(shifted, m7f));
                // count = min(src1[22:16], 32 - offset) (reference S_BFE_U32, Integer.cpp:426-440)
                let c32 = self.const_u32(32);
                let room = self.u32_op(IrOp::ISub(c32, offset));
                let count = self.u32_op(IrOp::UMin(count_raw, room));
                let op = if inst.opcode == Opcode::SBfeU32 {
                    IrOp::BitFieldExtractU {
                        base,
                        offset,
                        count,
                    }
                } else {
                    IrOp::BitFieldExtractS {
                        base,
                        offset,
                        count,
                    }
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
                self.scc = self.bool_u(IrOp::CmpNe(r, self.zero_u32));
                Ok(())
            }
            Opcode::SLshlB32 | Opcode::SLshrB32 | Opcode::SAshrI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let b = self.shift_count(b);
                let op = match inst.opcode {
                    Opcode::SLshlB32 => IrOp::Shl(a, b),
                    Opcode::SLshrB32 => IrOp::LShr(a, b),
                    _ => IrOp::AShr(a, b),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(r, self.zero_u32),
                );
                Ok(())
            }
            Opcode::SLshl1AddU32
            | Opcode::SLshl2AddU32
            | Opcode::SLshl3AddU32
            | Opcode::SLshl4AddU32 => {
                let shift = match inst.opcode {
                    Opcode::SLshl1AddU32 => 1,
                    Opcode::SLshl2AddU32 => 2,
                    Opcode::SLshl3AddU32 => 3,
                    _ => 4,
                };
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let sh = self.const_u32(shift);
                let shifted = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(a, sh));
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::IAdd(shifted, b),
                );
                self.write_operand(&inst.dst, r);
                // SCC = carry out of the add or of the shift (reference S_LSHL_ADD_U32,
                // Control.cpp:162-171)
                let add_carry = self.bool_u(IrOp::CmpLtU(r, shifted));
                let lim = self.const_u32(u32::MAX >> shift);
                let shift_carry = self.bool_u(IrOp::CmpGtU(a, lim));
                self.scc = self.bool_u(IrOp::BoolOr(add_carry, shift_carry));
                Ok(())
            }
            Opcode::SMinI32 | Opcode::SMaxI32 | Opcode::SMinU32 | Opcode::SMaxU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::SMinI32 => IrOp::SMin(a, b),
                    Opcode::SMaxI32 => IrOp::SMax(a, b),
                    Opcode::SMinU32 => IrOp::UMin(a, b),
                    _ => IrOp::UMax(a, b),
                };
                // SCC = the compare that picked the result (reference ScalarMinMax32,
                // Control.cpp:173-179, Scalar.cpp:107-118)
                let cmp = match inst.opcode {
                    Opcode::SMinI32 => IrOp::CmpLtS(a, b),
                    Opcode::SMaxI32 => IrOp::CmpGtS(a, b),
                    Opcode::SMinU32 => IrOp::CmpLtU(a, b),
                    _ => IrOp::CmpGtU(a, b),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
                self.scc = self.bool_u(cmp);
                Ok(())
            }
            Opcode::SCmpEqI32
            | Opcode::SCmpLgI32
            | Opcode::SCmpGtI32
            | Opcode::SCmpGeI32
            | Opcode::SCmpLtI32
            | Opcode::SCmpLeI32
            | Opcode::SCmpEqU32
            | Opcode::SCmpLgU32
            | Opcode::SCmpGtU32
            | Opcode::SCmpGeU32
            | Opcode::SCmpLtU32
            | Opcode::SCmpLeU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::SCmpEqI32 | Opcode::SCmpEqU32 => IrOp::CmpEq(a, b),
                    Opcode::SCmpLgI32 | Opcode::SCmpLgU32 => IrOp::CmpNe(a, b),
                    Opcode::SCmpGtI32 => IrOp::CmpGtS(a, b),
                    Opcode::SCmpGeI32 => IrOp::CmpGeS(a, b),
                    Opcode::SCmpLtI32 => IrOp::CmpLtS(a, b),
                    Opcode::SCmpLeI32 => IrOp::CmpLeS(a, b),
                    Opcode::SCmpGtU32 => IrOp::CmpGtU(a, b),
                    Opcode::SCmpGeU32 => IrOp::CmpGeU(a, b),
                    Opcode::SCmpLtU32 => IrOp::CmpLtU(a, b),
                    _ => IrOp::CmpLeU(a, b),
                };
                self.scc = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, op);
                Ok(())
            }
            Opcode::SAndSaveexecB32
            | Opcode::SAndSaveexecB64
            | Opcode::SOrSaveexecB32
            | Opcode::SOrSaveexecB64
            | Opcode::SXorSaveexecB32
            | Opcode::SXorSaveexecB64 => {
                let old_exec = self.exec;
                self.write_operand(&inst.dst, old_exec);
                let src_u = self.read_u32(&inst.src0);
                let src_b = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(src_u, self.zero_u32),
                );
                self.exec = match inst.opcode {
                    Opcode::SAndSaveexecB32 | Opcode::SAndSaveexecB64 => self.ir.emit(
                        bb,
                        IrType::Bool,
                        Uniformity::Uniform,
                        IrOp::BoolAnd(old_exec, src_b),
                    ),
                    Opcode::SOrSaveexecB32 | Opcode::SOrSaveexecB64 => self.ir.emit(
                        bb,
                        IrType::Bool,
                        Uniformity::Uniform,
                        IrOp::BoolOr(old_exec, src_b),
                    ),
                    _ => self.ir.emit(
                        bb,
                        IrType::Bool,
                        Uniformity::Uniform,
                        IrOp::BoolXor(old_exec, src_b),
                    ),
                };
                self.scc = self.exec;
                Ok(())
            }

            // Vector ALU (move, integer, float, conversions, compares)
            // V_CVT_PK_U16_U32: D = sat_u16(S0) | sat_u16(S1) << 16 (unsigned saturation)
            Opcode::VCvtPkU16U32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let max16 = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMin(a, max16));
                let hs = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMin(b, max16));
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hs, c16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(lo, hi));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMovB32 => {
                // SHCWAVE: VOP3 neg/abs make the move a float move (FNegate/FAbs, then the
                // float result modifiers); without them the bits move unchanged (reference
                // MOV_B32 apply_float_modifiers, Control.cpp:280-286; WriteOperand F32 path
                // Translate.cpp:381-389)
                if inst.src0.negate || inst.src0.absolute {
                    let f = self.read_f32(&inst.src0);
                    self.write_f32(&inst.dst, f);
                    return Ok(());
                }
                let v = self.read_u32(&inst.src0);
                self.write_operand(&inst.dst, v);
                Ok(())
            }
            Opcode::VReadfirstlaneB32 => {
                // the first lane EXEC enables, not the first host invocation (reference
                // V_READFIRSTLANE_B32 takes EXEC, Control.cpp:470-473; spirvEmitterFlow.cpp:933-937)
                self.ir.resources.uses_subgroup_ops = true;
                let a = self.read_u32(&inst.src0);
                let lo = self.mget(MaskKey::ExecLo);
                let hi = self.mget(MaskKey::ExecHi);
                let l0 = self.u32_op(IrOp::FindILsb(lo));
                let h0 = self.u32_op(IrOp::FindILsb(hi));
                let c32 = self.const_u32(32);
                let h32 = self.u32_op(IrOp::BitOr(h0, c32));
                let first = self.u32_op(IrOp::UMin(l0, h32));
                let m63 = self.const_u32(63);
                let lane = self.u32_op(IrOp::BitAnd(first, m63));
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::SubgroupShuffle(a, lane),
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCndmaskB32 => {
                // neg/abs make the sources floats (reference V_CNDMASK_B32 SelectF32,
                // Integer.cpp:580-583)
                let float_mods = inst.src0.negate || inst.src0.absolute || inst.src1.negate || inst.src1.absolute;
                let (a, b) = if float_mods {
                    let fa = self.read_f32(&inst.src0);
                    let fb = self.read_f32(&inst.src1);
                    (self.u32_op(IrOp::BitcastF32ToU32(fa)), self.u32_op(IrOp::BitcastF32ToU32(fb)))
                } else {
                    (self.read_u32(&inst.src0), self.read_u32(&inst.src1))
                };
                // the condition register the instruction names (Integer.cpp:576-588)
                let cond = if inst.src_count >= 3 { self.read_mask(&inst.src2) } else { self.vcc };
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::Select {
                        cond,
                        if_true: b,
                        if_false: a,
                    },
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VAddNcU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VAddI32 | Opcode::VAddcU32 => {
                // V_ADD_CO_U32 / V_ADDC_CO_U32 (Control.cpp:89-106): carry out to dst2 (exec-masked),
                // carry in from src2 (VCC for the VOP2 form)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let partial = self.emit_u32(IrOp::IAdd(a, b));
                let mut r = partial;
                let mut carry = self.emit_bool(IrOp::CmpLtU(partial, a));
                if inst.opcode == Opcode::VAddcU32 {
                    let cin = self.condition_bit(&inst.src2);
                    r = self.emit_u32(IrOp::IAdd(partial, cin));
                    let c2 = self.emit_bool(IrOp::CmpLtU(r, partial));
                    carry = self.emit_bool(IrOp::BoolOr(carry, c2));
                }
                self.write_operand(&inst.dst, r);
                let dst2 = inst.dst2;
                self.write_vector_mask(&dst2, carry);
                Ok(())
            }
            Opcode::VSubNcU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self.emit_u32(IrOp::ISub(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VSubI32 | Opcode::VSubCoCiU32 => {
                // V_SUB_CO_U32 / V_SUB_CO_CI_U32 (Control.cpp:108-139)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let partial = self.emit_u32(IrOp::ISub(a, b));
                let mut r = partial;
                let mut borrow = self.emit_bool(IrOp::CmpGtU(b, a));
                if inst.opcode == Opcode::VSubCoCiU32 {
                    let bin = self.condition_bit(&inst.src2);
                    r = self.emit_u32(IrOp::ISub(partial, bin));
                    let b2 = self.emit_bool(IrOp::CmpGtU(bin, partial));
                    borrow = self.emit_bool(IrOp::BoolOr(borrow, b2));
                }
                self.write_operand(&inst.dst, r);
                let dst2 = inst.dst2;
                self.write_vector_mask(&dst2, borrow);
                Ok(())
            }
            Opcode::VSubrevNcU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self.emit_u32(IrOp::ISub(b, a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VSubrevI32 | Opcode::VSubrevCoCiU32 => {
                // reversed V_SUB_CO(_CI)_U32 (Control.cpp:108-139, reverse)
                let a = self.read_u32(&inst.src1);
                let b = self.read_u32(&inst.src0);
                let partial = self.emit_u32(IrOp::ISub(a, b));
                let mut r = partial;
                let mut borrow = self.emit_bool(IrOp::CmpGtU(b, a));
                if inst.opcode == Opcode::VSubrevCoCiU32 {
                    let bin = self.condition_bit(&inst.src2);
                    r = self.emit_u32(IrOp::ISub(partial, bin));
                    let b2 = self.emit_bool(IrOp::CmpGtU(bin, partial));
                    borrow = self.emit_bool(IrOp::BoolOr(borrow, b2));
                }
                self.write_operand(&inst.dst, r);
                let dst2 = inst.dst2;
                self.write_vector_mask(&dst2, borrow);
                Ok(())
            }
            Opcode::VMulLoU32 | Opcode::VMulLoI32 | Opcode::VMulI32I24 | Opcode::VMulU32U24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                // 24-bit forms multiply the (sign/zero-extended) low 24 bits (reference Integer24,
                // Integer.cpp:256-271)
                let (a, b) = match inst.opcode {
                    Opcode::VMulI32I24 | Opcode::VMulU32U24 => {
                        let signed = inst.opcode == Opcode::VMulI32I24;
                        (self.extract24(a, signed), self.extract24(b, signed))
                    }
                    _ => (a, b),
                };
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulHiU32 | Opcode::VMulHiU32U24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let (a, b) = if inst.opcode == Opcode::VMulHiU32U24 { (self.extract24(a, false), self.extract24(b, false)) } else { (a, b) };
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMulHiU32(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulHiI32 | Opcode::VMulHiI32I24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let (a, b) = if inst.opcode == Opcode::VMulHiI32I24 { (self.extract24(a, true), self.extract24(b, true)) } else { (a, b) };
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMulHiI32(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VAdd3U32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let ab = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(a, b));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(ab, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshlAddU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let b = self.shift_count(b);
                let c = self.read_u32(&inst.src2);
                let s = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(a, b));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(s, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VAndB32 | Opcode::VOrB32 | Opcode::VXorB32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::VAndB32 => IrOp::BitAnd(a, b),
                    Opcode::VOrB32 => IrOp::BitOr(a, b),
                    _ => IrOp::BitXor(a, b),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VXnorB32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let x = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitXor(a, b));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitNot(x));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshlOrB32 | Opcode::VAndOrB32 | Opcode::VOr3B32 | Opcode::VXor3B32
            | Opcode::VAddLshlU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let r = match inst.opcode {
                    Opcode::VLshlOrB32 => {
                        let b = self.shift_count(b);
                        let s = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(a, b));
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(s, c))
                    }
                    Opcode::VAndOrB32 => {
                        let s = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a, b));
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(s, c))
                    }
                    Opcode::VOr3B32 => {
                        let s = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(a, b));
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(s, c))
                    }
                    Opcode::VXor3B32 => {
                        let s = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitXor(a, b));
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitXor(s, c))
                    }
                    _ => {
                        let c = self.shift_count(c);
                        let s = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(a, b));
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(s, c))
                    }
                };
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VBfiB32 => {
                let mask = self.read_u32(&inst.src0);
                let a = self.read_u32(&inst.src1);
                let b = self.read_u32(&inst.src2);
                let nmask = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitNot(mask));
                let ma = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(mask, a));
                let mb = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(nmask, b));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(ma, mb));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VBfrevB32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitReverse(a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VBcntU32B32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let cnt = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitCount(a));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(cnt, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VFfblB32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::FindILsb(a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VFfbhU32 => {
                // leading-zero count, ~0 for 0 (reference V_FFBH_32, Integer.cpp:248-253)
                let a = self.read_u32(&inst.src0);
                let msb = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::FindUMsb(a));
                let c31 = self.const_u32(31);
                let pos = self.u32_op(IrOp::ISub(c31, msb));
                let nz = self.bool_u(IrOp::CmpNe(a, self.zero_u32));
                let ones = self.const_u32(u32::MAX);
                let r = self.u32_op(IrOp::Select { cond: nz, if_true: pos, if_false: ones });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMin3F32 | Opcode::VMax3F32 | Opcode::VMed3F32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let c = self.read_f32(&inst.src2);
                let r = match inst.opcode {
                    Opcode::VMin3F32 => {
                        let m = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b));
                        self.ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(m, c))
                    }
                    Opcode::VMax3F32 => {
                        let m = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b));
                        self.ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(m, c))
                    }
                    _ => {
                        // median with the guest min/max; a NaN source gives MIN3 in source order
                        // (reference EmitFPMedTri32, spirvEmitterAluHelpers.cpp:144-160)
                        let lo = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b));
                        let hi = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b));
                        let m = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(hi, c));
                        let median = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(lo, m));
                        let min3 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(lo, c));
                        let na = self.emit_bool(IrOp::FCmpNe(a, a));
                        let nb = self.emit_bool(IrOp::FCmpNe(b, b));
                        let nc = self.emit_bool(IrOp::FCmpNe(c, c));
                        let nab = self.emit_bool(IrOp::BoolOr(na, nb));
                        let any = self.emit_bool(IrOp::BoolOr(nab, nc));
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: any, if_true: min3, if_false: median })
                    }
                };
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VMin3I32
            | Opcode::VMax3I32
            | Opcode::VMed3I32
            | Opcode::VMin3U32
            | Opcode::VMax3U32
            | Opcode::VMed3U32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let signed = matches!(
                    inst.opcode,
                    Opcode::VMin3I32 | Opcode::VMax3I32 | Opcode::VMed3I32
                );
                let min_op = |x, y| if signed { IrOp::SMin(x, y) } else { IrOp::UMin(x, y) };
                let max_op = |x, y| if signed { IrOp::SMax(x, y) } else { IrOp::UMax(x, y) };
                let r = match inst.opcode {
                    Opcode::VMin3I32 | Opcode::VMin3U32 => {
                        let m = self.ir.emit(bb, IrType::U32, Uniformity::Varying, min_op(a, b));
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, min_op(m, c))
                    }
                    Opcode::VMax3I32 | Opcode::VMax3U32 => {
                        let m = self.ir.emit(bb, IrType::U32, Uniformity::Varying, max_op(a, b));
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, max_op(m, c))
                    }
                    _ => {
                        let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, min_op(a, b));
                        let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, max_op(a, b));
                        let m = self.ir.emit(bb, IrType::U32, Uniformity::Varying, min_op(hi, c));
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, max_op(lo, m))
                    }
                };
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtPkrtzF16F32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtF32F16 => {
                let a = self.read_16bit_source(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(a));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtF16F32 => {
                // RTE half into the low 16 bits; GFX10 native 16-bit results preserve the high
                // half (reference V_CVT_F16_F32 / Write16Bits, Convert.cpp:36-38,
                // Translate.cpp:437-462)
                let a = self.read_f32(&inst.src0);
                let a = if inst.dst.clamp { self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(a)) } else { a };
                let half = self.f16_rte(a);
                let old = self.read_vgpr(inst.dst.reg);
                let keep = self.const_u32(0xffff_0000);
                let hi = self.u32_op(IrOp::BitAnd(old, keep));
                let r = self.u32_op(IrOp::BitOr(hi, half));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // VOP3P packed FP16 arithmetic (RDNA2 Â§9.4 / KytyPS5 VectorAluOps.cpp)
            Opcode::VPkAddF16
            | Opcode::VPkMulF16
            | Opcode::VPkMinF16
            | Opcode::VPkMaxF16
            | Opcode::VPkFmaF16
            | Opcode::VPkFmacF16 => {
                let (a0, a1) = self.read_pk_f16(&inst.src0);
                let (b0, b1) = self.read_pk_f16(&inst.src1);
                let (mut r0, mut r1) = match inst.opcode {
                    Opcode::VPkAddF16 => (
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(a0, b0)),
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(a1, b1)),
                    ),
                    Opcode::VPkMulF16 => (
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a0, b0)),
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a1, b1)),
                    ),
                    Opcode::VPkMinF16 => (
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a0, b0)),
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a1, b1)),
                    ),
                    Opcode::VPkMaxF16 => (
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a0, b0)),
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a1, b1)),
                    ),
                    Opcode::VPkFmaF16 => {
                        let (c0, c1) = self.read_pk_f16(&inst.src2);
                        (
                            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a0, b0, c0)),
                            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a1, b1, c1)),
                        )
                    }
                    _ => {
                        let (c0, c1) = self.read_pk_f16(&inst.dst);
                        (
                            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a0, b0, c0)),
                            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a1, b1, c1)),
                        )
                    }
                };
                if inst.dst.clamp {
                    r0 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(r0));
                    r1 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(r1));
                }
                let packed = self.pack_half_rte(r0, r1);
                self.write_operand(&inst.dst, packed);
                Ok(())
            }
            // VOP3P packed 16-bit integer arithmetic (RDNA2 Â§9.4)
            Opcode::VPkAddI16
            | Opcode::VPkSubI16
            | Opcode::VPkAddU16
            | Opcode::VPkSubU16
            | Opcode::VPkMulLoU16
            | Opcode::VPkMadI16
            | Opcode::VPkMadU16
            | Opcode::VPkMinI16
            | Opcode::VPkMaxI16
            | Opcode::VPkMinU16
            | Opcode::VPkMaxU16
            | Opcode::VPkLshlrevB16
            | Opcode::VPkLshrrevB16
            | Opcode::VPkAshrrevI16 => {
                let signed = matches!(
                    inst.opcode,
                    Opcode::VPkAddI16
                        | Opcode::VPkSubI16
                        | Opcode::VPkMadI16
                        | Opcode::VPkMinI16
                        | Opcode::VPkMaxI16
                        | Opcode::VPkAshrrevI16
                );
                let (a0, a1) = self.read_pk_16(&inst.src0, signed);
                let (b0, b1) = self.read_pk_16(&inst.src1, signed);
                let (r0, r1) = match inst.opcode {
                    Opcode::VPkAddI16 | Opcode::VPkAddU16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(a1, b1)),
                    ),
                    Opcode::VPkSubI16 | Opcode::VPkSubU16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(a1, b1)),
                    ),
                    Opcode::VPkMulLoU16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a1, b1)),
                    ),
                    Opcode::VPkMadI16 | Opcode::VPkMadU16 => {
                        let (c0, c1) = self.read_pk_16(&inst.src2, signed);
                        let p0 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a0, b0));
                        let p1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a1, b1));
                        (
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(p0, c0)),
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(p1, c1)),
                        )
                    }
                    Opcode::VPkMinI16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SMin(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SMin(a1, b1)),
                    ),
                    Opcode::VPkMaxI16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SMax(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SMax(a1, b1)),
                    ),
                    Opcode::VPkMinU16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMin(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMin(a1, b1)),
                    ),
                    Opcode::VPkMaxU16 => (
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMax(a0, b0)),
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::UMax(a1, b1)),
                    ),
                    Opcode::VPkLshlrevB16 => {
                        let m = self.const_u32(15);
                        let s0 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a0, m));
                        let s1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a1, m));
                        (
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(b0, s0)),
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(b1, s1)),
                        )
                    }
                    Opcode::VPkLshrrevB16 => {
                        let m = self.const_u32(15);
                        let s0 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a0, m));
                        let s1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a1, m));
                        (
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(b0, s0)),
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(b1, s1)),
                        )
                    }
                    _ => {
                        let m = self.const_u32(15);
                        let s0 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a0, m));
                        let s1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a1, m));
                        (
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::AShr(b0, s0)),
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::AShr(b1, s1)),
                        )
                    }
                };
                let mask16 = self.const_u32(0xffff);
                let shift16 = self.const_u32(16);
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(r0, mask16));
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(r1, mask16));
                let hi_sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hi, shift16));
                let packed = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(lo, hi_sh));
                self.write_operand(&inst.dst, packed);
                Ok(())
            }
            Opcode::VNotB32 => {
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitNot(a));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshlrevB32 | Opcode::VLshrrevB32 | Opcode::VAshrrevI32 => {
                let shift = self.read_u32(&inst.src0);
                let shift = self.shift_count(shift);
                let val = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::VLshlrevB32 => IrOp::Shl(val, shift),
                    Opcode::VLshrrevB32 => IrOp::LShr(val, shift),
                    _ => IrOp::AShr(val, shift),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshlB32 | Opcode::VLshrB32 | Opcode::VAshrI32 => {
                let val = self.read_u32(&inst.src0);
                let shift = self.read_u32(&inst.src1);
                let shift = self.shift_count(shift);
                let op = match inst.opcode {
                    Opcode::VLshlB32 => IrOp::Shl(val, shift),
                    Opcode::VLshrB32 => IrOp::LShr(val, shift),
                    _ => IrOp::AShr(val, shift),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMinI32 | Opcode::VMaxI32 | Opcode::VMinU32 | Opcode::VMaxU32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::VMinI32 => IrOp::SMin(a, b),
                    Opcode::VMaxI32 => IrOp::SMax(a, b),
                    Opcode::VMinU32 => IrOp::UMin(a, b),
                    _ => IrOp::UMax(a, b),
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VBfeU32 | Opcode::VBfeI32 => {
                // offset = src1 & 31, count = min(src2 & 31, 32 - offset) (reference V_BFE_U32,
                // Integer.cpp:492-501); SPIR-V bit-field ranges past 32 are undefined
                let base = self.read_u32(&inst.src0);
                let offset_raw = self.read_u32(&inst.src1);
                let offset = self.shift_count(offset_raw);
                let count_raw = self.read_u32(&inst.src2);
                let count_m = self.shift_count(count_raw);
                let c32 = self.const_u32(32);
                let room = self.u32_op(IrOp::ISub(c32, offset));
                let count = self.u32_op(IrOp::UMin(count_m, room));
                let op = if inst.opcode == Opcode::VBfeU32 {
                    IrOp::BitFieldExtractU {
                        base,
                        offset,
                        count,
                    }
                } else {
                    IrOp::BitFieldExtractS {
                        base,
                        offset,
                        count,
                    }
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VAddF32
            | Opcode::VSubF32
            | Opcode::VSubrevF32
            | Opcode::VMulF32
            | Opcode::VMinF32
            | Opcode::VMaxF32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::VAddF32 => IrOp::FAdd(a, b),
                    Opcode::VSubF32 => IrOp::FSub(a, b),
                    Opcode::VSubrevF32 => IrOp::FSub(b, a),
                    Opcode::VMulF32 => IrOp::FMul(a, b),
                    Opcode::VMinF32 => IrOp::FMin(a, b),
                    _ => IrOp::FMax(a, b),
                };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VFmaF32 | Opcode::VMadF32 | Opcode::VMadmkF32 | Opcode::VMadakF32
            | Opcode::VFmamkF32 | Opcode::VFmaakF32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let c = self.read_f32(&inst.src2);
                // V_MAD* round twice, V_FMA* once (reference Vector.cpp:497-504, FPMad32 / FPFma32)
                let op = if matches!(inst.opcode, Opcode::VMadF32 | Opcode::VMadmkF32 | Opcode::VMadakF32) {
                    IrOp::FMad(a, b, c)
                } else {
                    IrOp::FFma(a, b, c)
                };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VFmacF32 | Opcode::VMacF32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let c = self.read_f32(&inst.dst);
                let op = if inst.opcode == Opcode::VMacF32 { IrOp::FMad(a, b, c) } else { IrOp::FFma(a, b, c) };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VRcpF32
            | Opcode::VRcpIflagF32
            | Opcode::VSqrtF32
            | Opcode::VRsqF32
            | Opcode::VExpF32
            | Opcode::VLogF32
            | Opcode::VSinF32
            | Opcode::VCosF32
            | Opcode::VFloorF32
            | Opcode::VCeilF32
            | Opcode::VTruncF32
            | Opcode::VRndneF32
            | Opcode::VFractF32 => {
                let a = self.read_f32(&inst.src0);
                // V_RCP / V_RSQ / V_SQRT / V_LOG flush denormal inputs to signed zero (reference
                // EmitFlushF32DenormToSignedZero, spirvEmitterAlu.cpp:355-388); V_RCP_IFLAG does not
                let a = if matches!(inst.opcode, Opcode::VRcpF32 | Opcode::VRsqF32 | Opcode::VSqrtF32 | Opcode::VLogF32) {
                    let abs = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAbs(a));
                    let min_normal = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x0080_0000));
                    let den = self.emit_bool(IrOp::FCmpLt(abs, min_normal));
                    let zero = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
                    let signed_zero = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a, zero));
                    self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: den, if_true: signed_zero, if_false: a })
                } else {
                    a
                };
                let op = match inst.opcode {
                    Opcode::VRcpF32 | Opcode::VRcpIflagF32 => IrOp::FRcp(a),
                    Opcode::VSqrtF32 => IrOp::FSqrt(a),
                    Opcode::VRsqF32 => IrOp::FRsq(a),
                    Opcode::VExpF32 => IrOp::FExp2(a),
                    Opcode::VLogF32 => IrOp::FLog2(a),
                    // the input is in revolutions: sin(fract(x) * 2pi), +-0 kept for sin
                    // (reference EmitFPSin/EmitFPCos, spirvEmitterAlu.cpp:395-405,
                    // EmitTrigCycleF32 spirvEmitterAluHelpers.cpp:177-191)
                    Opcode::VSinF32 | Opcode::VCosF32 => {
                        let fr = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFract(a));
                        let src = if inst.opcode == Opcode::VSinF32 {
                            let bits = self.u32_op(IrOp::BitcastF32ToU32(a));
                            let m = self.const_u32(0x7fff_ffff);
                            let mag = self.u32_op(IrOp::BitAnd(bits, m));
                            let z = self.bool_u(IrOp::CmpEq(mag, self.zero_u32));
                            self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: z, if_true: a, if_false: fr })
                        } else {
                            fr
                        };
                        let two_pi = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x40c9_0fdb));
                        let rad = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(src, two_pi));
                        if inst.opcode == Opcode::VSinF32 { IrOp::FSin(rad) } else { IrOp::FCos(rad) }
                    }
                    Opcode::VFloorF32 => IrOp::FFloor(a),
                    Opcode::VCeilF32 => IrOp::FCeil(a),
                    Opcode::VTruncF32 => IrOp::FTrunc(a),
                    Opcode::VRndneF32 => IrOp::FRoundEven(a),
                    _ => IrOp::FFract(a),
                };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
                // V_FRACT: x - floor(x) rounds to 1.0 for a tiny negative x; the guest returns the
                // largest float below one (reference V_FRACT, Float.cpp:122-147)
                let r = if inst.opcode == Opcode::VFractF32 {
                    let below = self.ir.emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0x3f7f_ffff));
                    let above = self.emit_bool(IrOp::FCmpGt(r, below));
                    self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::Select { cond: above, if_true: below, if_false: r })
                } else {
                    r
                };
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtF32I32 | Opcode::VCvtF32U32 => {
                let a = self.read_u32(&inst.src0);
                let op = if inst.opcode == Opcode::VCvtF32I32 {
                    IrOp::I32ToF32(a)
                } else {
                    IrOp::U32ToF32(a)
                };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtI32F32 | Opcode::VCvtU32F32 => {
                let a = self.read_f32(&inst.src0);
                let op = if inst.opcode == Opcode::VCvtI32F32 {
                    IrOp::F32ToI32(a)
                } else {
                    IrOp::F32ToU32(a)
                };
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, op);
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCmpLtF32
            | Opcode::VCmpEqF32
            | Opcode::VCmpLeF32
            | Opcode::VCmpGtF32
            | Opcode::VCmpGeF32
            | Opcode::VCmpNeqF32
            | Opcode::VCmpNltF32
            | Opcode::VCmpNleF32
            | Opcode::VCmpNgtF32
            | Opcode::VCmpNgeF32
            | Opcode::VCmpLgF32
            | Opcode::VCmpNlgF32
            | Opcode::VCmpOF32
            | Opcode::VCmpUF32
            | Opcode::VCmpFF32
            | Opcode::VCmpTruF32
            | Opcode::VCmpLtF16
            | Opcode::VCmpEqF16
            | Opcode::VCmpLeF16
            | Opcode::VCmpGtF16
            | Opcode::VCmpGeF16
            | Opcode::VCmpNeqF16
            | Opcode::VCmpNltF16
            | Opcode::VCmpNleF16
            | Opcode::VCmpNgtF16
            | Opcode::VCmpNgeF16
            | Opcode::VCmpLgF16
            | Opcode::VCmpNlgF16
            | Opcode::VCmpOF16
            | Opcode::VCmpUF16
            | Opcode::VCmpFF16
            | Opcode::VCmpTruF16
            | Opcode::VCmpxLtF32
            | Opcode::VCmpxEqF32
            | Opcode::VCmpxLeF32
            | Opcode::VCmpxGtF32
            | Opcode::VCmpxGeF32
            | Opcode::VCmpxNeqF32
            | Opcode::VCmpxNltF32
            | Opcode::VCmpxNleF32
            | Opcode::VCmpxNgtF32
            | Opcode::VCmpxNgeF32
            | Opcode::VCmpxLgF32
            | Opcode::VCmpxNlgF32
            | Opcode::VCmpxOF32
            | Opcode::VCmpxUF32
            | Opcode::VCmpxFF32
            | Opcode::VCmpxTruF32
            | Opcode::VCmpxLtF16
            | Opcode::VCmpxEqF16
            | Opcode::VCmpxLeF16
            | Opcode::VCmpxGtF16
            | Opcode::VCmpxGeF16
            | Opcode::VCmpxNeqF16
            | Opcode::VCmpxNltF16
            | Opcode::VCmpxNleF16
            | Opcode::VCmpxNgtF16
            | Opcode::VCmpxNgeF16
            | Opcode::VCmpxLgF16
            | Opcode::VCmpxNlgF16
            | Opcode::VCmpxOF16
            | Opcode::VCmpxUF16
            | Opcode::VCmpxFF16
            | Opcode::VCmpxTruF16 => {
                let is_f16 = matches!(
                    inst.opcode,
                    Opcode::VCmpLtF16
                        | Opcode::VCmpEqF16
                        | Opcode::VCmpLeF16
                        | Opcode::VCmpGtF16
                        | Opcode::VCmpGeF16
                        | Opcode::VCmpNeqF16
                        | Opcode::VCmpNltF16
                        | Opcode::VCmpNleF16
                        | Opcode::VCmpNgtF16
                        | Opcode::VCmpNgeF16
                        | Opcode::VCmpLgF16
                        | Opcode::VCmpNlgF16
                        | Opcode::VCmpOF16
                        | Opcode::VCmpUF16
                        | Opcode::VCmpFF16
                        | Opcode::VCmpTruF16
                        | Opcode::VCmpxLtF16
                        | Opcode::VCmpxEqF16
                        | Opcode::VCmpxLeF16
                        | Opcode::VCmpxGtF16
                        | Opcode::VCmpxGeF16
                        | Opcode::VCmpxNeqF16
                        | Opcode::VCmpxNltF16
                        | Opcode::VCmpxNleF16
                        | Opcode::VCmpxNgtF16
                        | Opcode::VCmpxNgeF16
                        | Opcode::VCmpxLgF16
                        | Opcode::VCmpxNlgF16
                        | Opcode::VCmpxOF16
                        | Opcode::VCmpxUF16
                        | Opcode::VCmpxFF16
                        | Opcode::VCmpxTruF16
                );
                let (a, b) = if is_f16 {
                    // 16-bit lane bits: an inline float constant is f16-encoded before the
                    // compare (Read16LaneBits, Translate.cpp:546-556).
                    let ra = self.read_16bit_source(&inst.src0);
                    let rb = self.read_16bit_source(&inst.src1);
                    (
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(ra)),
                        self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(rb)),
                    )
                } else {
                    (self.read_f32(&inst.src0), self.read_f32(&inst.src1))
                };
                let c = match inst.opcode {
                    Opcode::VCmpFF32 | Opcode::VCmpFF16 | Opcode::VCmpxFF32 | Opcode::VCmpxFF16 => {
                        self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false))
                    }
                    Opcode::VCmpTruF32
                    | Opcode::VCmpTruF16
                    | Opcode::VCmpxTruF32
                    | Opcode::VCmpxTruF16 => self.true_val,
                    _ => {
                        let op = match inst.opcode {
                            Opcode::VCmpLtF32 | Opcode::VCmpLtF16 | Opcode::VCmpxLtF32 | Opcode::VCmpxLtF16 => IrOp::FCmpLt(a, b),
                            Opcode::VCmpEqF32 | Opcode::VCmpEqF16 | Opcode::VCmpxEqF32 | Opcode::VCmpxEqF16 => IrOp::FCmpEq(a, b),
                            Opcode::VCmpLeF32 | Opcode::VCmpLeF16 | Opcode::VCmpxLeF32 | Opcode::VCmpxLeF16 => IrOp::FCmpLe(a, b),
                            Opcode::VCmpGtF32 | Opcode::VCmpGtF16 | Opcode::VCmpxGtF32 | Opcode::VCmpxGtF16 => IrOp::FCmpGt(a, b),
                            Opcode::VCmpGeF32 | Opcode::VCmpGeF16 | Opcode::VCmpxGeF32 | Opcode::VCmpxGeF16 => IrOp::FCmpGe(a, b),
                            // the negated (N*) kinds are unordered: true when either is NaN
                            // (reference Vector.cpp:267-290: FPUnord*)
                            Opcode::VCmpNgeF32 | Opcode::VCmpNgeF16 | Opcode::VCmpxNgeF32 | Opcode::VCmpxNgeF16 => IrOp::FCmpGe(a, b),
                            Opcode::VCmpNgtF32 | Opcode::VCmpNgtF16 | Opcode::VCmpxNgtF32 | Opcode::VCmpxNgtF16 => IrOp::FCmpGt(a, b),
                            Opcode::VCmpNleF32 | Opcode::VCmpNleF16 | Opcode::VCmpxNleF32 | Opcode::VCmpxNleF16 => IrOp::FCmpLe(a, b),
                            Opcode::VCmpNltF32 | Opcode::VCmpNltF16 | Opcode::VCmpxNltF32 | Opcode::VCmpxNltF16 => IrOp::FCmpLt(a, b),
                            // NLG = unordered equal = !(ordered not-equal); LG = ordered not-equal
                            Opcode::VCmpNlgF32 | Opcode::VCmpNlgF16 | Opcode::VCmpxNlgF32 | Opcode::VCmpxNlgF16
                            | Opcode::VCmpLgF32 | Opcode::VCmpLgF16 | Opcode::VCmpxLgF32 | Opcode::VCmpxLgF16 => {
                                let lt = self.emit_bool(IrOp::FCmpLt(a, b));
                                let gt = self.emit_bool(IrOp::FCmpGt(a, b));
                                IrOp::BoolOr(lt, gt)
                            }
                            // O / U test both operands (reference Compare.cpp:66-78)
                            Opcode::VCmpOF32 | Opcode::VCmpOF16 | Opcode::VCmpxOF32 | Opcode::VCmpxOF16
                            | Opcode::VCmpUF32 | Opcode::VCmpUF16 | Opcode::VCmpxUF32 | Opcode::VCmpxUF16 => {
                                let oa = self.emit_bool(IrOp::FCmpEq(a, a));
                                let ob = self.emit_bool(IrOp::FCmpEq(b, b));
                                IrOp::BoolAnd(oa, ob)
                            }
                            _ => IrOp::FCmpNe(a, b),
                        };
                        let r = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, op);
                        let negate = matches!(
                            inst.opcode,
                            Opcode::VCmpNgeF32 | Opcode::VCmpNgeF16 | Opcode::VCmpxNgeF32 | Opcode::VCmpxNgeF16
                                | Opcode::VCmpNgtF32 | Opcode::VCmpNgtF16 | Opcode::VCmpxNgtF32 | Opcode::VCmpxNgtF16
                                | Opcode::VCmpNleF32 | Opcode::VCmpNleF16 | Opcode::VCmpxNleF32 | Opcode::VCmpxNleF16
                                | Opcode::VCmpNltF32 | Opcode::VCmpNltF16 | Opcode::VCmpxNltF32 | Opcode::VCmpxNltF16
                                | Opcode::VCmpNlgF32 | Opcode::VCmpNlgF16 | Opcode::VCmpxNlgF32 | Opcode::VCmpxNlgF16
                                | Opcode::VCmpUF32 | Opcode::VCmpUF16 | Opcode::VCmpxUF32 | Opcode::VCmpxUF16
                        );
                        if negate { self.emit_bool(IrOp::BoolNot(r)) } else { r }
                    }
                };
                let is_cmpx = matches!(
                    inst.opcode,
                    Opcode::VCmpxLtF32
                        | Opcode::VCmpxEqF32
                        | Opcode::VCmpxLeF32
                        | Opcode::VCmpxGtF32
                        | Opcode::VCmpxGeF32
                        | Opcode::VCmpxNeqF32
                        | Opcode::VCmpxNltF32
                        | Opcode::VCmpxNleF32
                        | Opcode::VCmpxNgtF32
                        | Opcode::VCmpxNgeF32
                        | Opcode::VCmpxLgF32
                        | Opcode::VCmpxNlgF32
                        | Opcode::VCmpxOF32
                        | Opcode::VCmpxUF32
                        | Opcode::VCmpxFF32
                        | Opcode::VCmpxTruF32
                        | Opcode::VCmpxLtF16
                        | Opcode::VCmpxEqF16
                        | Opcode::VCmpxLeF16
                        | Opcode::VCmpxGtF16
                        | Opcode::VCmpxGeF16
                        | Opcode::VCmpxNeqF16
                        | Opcode::VCmpxNltF16
                        | Opcode::VCmpxNleF16
                        | Opcode::VCmpxNgtF16
                        | Opcode::VCmpxNgeF16
                        | Opcode::VCmpxLgF16
                        | Opcode::VCmpxNlgF16
                        | Opcode::VCmpxOF16
                        | Opcode::VCmpxUF16
                        | Opcode::VCmpxFF16
                        | Opcode::VCmpxTruF16
                );
                if is_cmpx {
                    self.write_cmpx(c);
                } else {
                    self.write_vector_mask(&inst.dst, c);
                }
                Ok(())
            }
            Opcode::VCmpClassF32 | Opcode::VCmpxClassF32 | Opcode::VCmpClassF16 | Opcode::VCmpxClassF16 => {
                // Compare.cpp:80-87 + EmitClassMaskBits: every class bit of the mask is tested
                let half = matches!(inst.opcode, Opcode::VCmpClassF16 | Opcode::VCmpxClassF16);
                // the F16 forms read both sources as 16-bit lanes (Read16LaneBits, Compare.cpp:81-83)
                let raw = if half { self.read_16bit_source(&inst.src0) } else { self.read_u32(&inst.src0) };
                let bits = if half {
                    let m = self.const_u32(0xffff);
                    self.emit_u32(IrOp::BitAnd(raw, m))
                } else {
                    raw
                };
                let mask = if half { self.read_16bit_source(&inst.src1) } else { self.read_u32(&inst.src1) };
                let c = self.class_mask(bits, mask, half);
                if matches!(inst.opcode, Opcode::VCmpClassF32 | Opcode::VCmpClassF16) {
                    self.write_vector_mask(&inst.dst, c);
                } else {
                    self.write_cmpx(c);
                }
                Ok(())
            }
            Opcode::VCmpLtU32
            | Opcode::VCmpEqU32
            | Opcode::VCmpLeU32
            | Opcode::VCmpGtU32
            | Opcode::VCmpGeU32
            | Opcode::VCmpNeU32
            | Opcode::VCmpLtI32
            | Opcode::VCmpEqI32
            | Opcode::VCmpLeI32
            | Opcode::VCmpGtI32
            | Opcode::VCmpGeI32
            | Opcode::VCmpNeI32
            | Opcode::VCmpxLtU32
            | Opcode::VCmpxEqU32
            | Opcode::VCmpxLeU32
            | Opcode::VCmpxGtU32
            | Opcode::VCmpxGeU32
            | Opcode::VCmpxNeU32
            | Opcode::VCmpxLtI32
            | Opcode::VCmpxEqI32
            | Opcode::VCmpxLeI32
            | Opcode::VCmpxGtI32
            | Opcode::VCmpxGeI32
            | Opcode::VCmpxNeI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = {
                    let op = match inst.opcode {
                        Opcode::VCmpLtU32 | Opcode::VCmpxLtU32 => IrOp::CmpLtU(a, b),
                        Opcode::VCmpEqU32 | Opcode::VCmpEqI32 | Opcode::VCmpxEqU32 | Opcode::VCmpxEqI32 => IrOp::CmpEq(a, b),
                        Opcode::VCmpLeU32 | Opcode::VCmpxLeU32 => IrOp::CmpLeU(a, b),
                        Opcode::VCmpGtU32 | Opcode::VCmpxGtU32 => IrOp::CmpGtU(a, b),
                        Opcode::VCmpGeU32 | Opcode::VCmpxGeU32 => IrOp::CmpGeU(a, b),
                        Opcode::VCmpNeU32 | Opcode::VCmpNeI32 | Opcode::VCmpxNeU32 | Opcode::VCmpxNeI32 => IrOp::CmpNe(a, b),
                        Opcode::VCmpLtI32 | Opcode::VCmpxLtI32 => IrOp::CmpLtS(a, b),
                        Opcode::VCmpLeI32 | Opcode::VCmpxLeI32 => IrOp::CmpLeS(a, b),
                        Opcode::VCmpGtI32 | Opcode::VCmpxGtI32 => IrOp::CmpGtS(a, b),
                        _ => IrOp::CmpGeS(a, b),
                    };
                    self.ir.emit(bb, IrType::Bool, Uniformity::Varying, op)
                };
                if matches!(
                    inst.opcode,
                    Opcode::VCmpLtU32
                        | Opcode::VCmpEqU32
                        | Opcode::VCmpLeU32
                        | Opcode::VCmpGtU32
                        | Opcode::VCmpGeU32
                        | Opcode::VCmpNeU32
                        | Opcode::VCmpLtI32
                        | Opcode::VCmpEqI32
                        | Opcode::VCmpLeI32
                        | Opcode::VCmpGtI32
                        | Opcode::VCmpGeI32
                        | Opcode::VCmpNeI32
                ) {
                    self.write_vector_mask(&inst.dst, c);
                } else {
                    self.write_cmpx(c);
                }
                Ok(())
            }

            // ---- 16-bit integer vector ALU ops (Vector.cpp:134-410, Integer.cpp:15-51): the
            // operands' selected 16-bit lanes are sign/zero extended, the math runs in 32 bits,
            // the result writes the destination's half preserving the other ----
            Opcode::VCmpLtI16
            | Opcode::VCmpEqI16
            | Opcode::VCmpLeI16
            | Opcode::VCmpGtI16
            | Opcode::VCmpNeI16
            | Opcode::VCmpGeI16
            | Opcode::VCmpLtU16
            | Opcode::VCmpEqU16
            | Opcode::VCmpLeU16
            | Opcode::VCmpGtU16
            | Opcode::VCmpNeU16
            | Opcode::VCmpGeU16
            | Opcode::VCmpxLtI16
            | Opcode::VCmpxEqI16
            | Opcode::VCmpxLeI16
            | Opcode::VCmpxGtI16
            | Opcode::VCmpxNeI16
            | Opcode::VCmpxGeI16
            | Opcode::VCmpxLtU16
            | Opcode::VCmpxEqU16
            | Opcode::VCmpxLeU16
            | Opcode::VCmpxGtU16
            | Opcode::VCmpxNeU16
            | Opcode::VCmpxGeU16 => {
                use Opcode as O;
                let signed = matches!(
                    inst.opcode,
                    O::VCmpLtI16 | O::VCmpEqI16 | O::VCmpLeI16 | O::VCmpGtI16 | O::VCmpNeI16 | O::VCmpGeI16
                        | O::VCmpxLtI16 | O::VCmpxEqI16 | O::VCmpxLeI16 | O::VCmpxGtI16 | O::VCmpxNeI16 | O::VCmpxGeI16
                );
                let a = self.read_u16_lane(&inst.src0, signed);
                let b = self.read_u16_lane(&inst.src1, signed);
                let lt = matches!(inst.opcode, O::VCmpLtI16 | O::VCmpLtU16 | O::VCmpxLtI16 | O::VCmpxLtU16);
                let le = matches!(inst.opcode, O::VCmpLeI16 | O::VCmpLeU16 | O::VCmpxLeI16 | O::VCmpxLeU16);
                let gt = matches!(inst.opcode, O::VCmpGtI16 | O::VCmpGtU16 | O::VCmpxGtI16 | O::VCmpxGtU16);
                let ge = matches!(inst.opcode, O::VCmpGeI16 | O::VCmpGeU16 | O::VCmpxGeI16 | O::VCmpxGeU16);
                let eq = matches!(inst.opcode, O::VCmpEqI16 | O::VCmpEqU16 | O::VCmpxEqI16 | O::VCmpxEqU16);
                let ne = matches!(inst.opcode, O::VCmpNeI16 | O::VCmpNeU16 | O::VCmpxNeI16 | O::VCmpxNeU16);
                let c = if eq {
                    self.bool_u(IrOp::CmpEq(a, b))
                } else if ne {
                    self.bool_u(IrOp::CmpNe(a, b))
                } else if lt {
                    self.bool_u(if signed { IrOp::CmpLtS(a, b) } else { IrOp::CmpLtU(a, b) })
                } else if le {
                    self.bool_u(if signed { IrOp::CmpLeS(a, b) } else { IrOp::CmpLeU(a, b) })
                } else if gt {
                    self.bool_u(if signed { IrOp::CmpGtS(a, b) } else { IrOp::CmpGtU(a, b) })
                } else if ge {
                    self.bool_u(if signed { IrOp::CmpGeS(a, b) } else { IrOp::CmpGeU(a, b) })
                } else {
                    unreachable!()
                };
                if matches!(
                    inst.opcode,
                    O::VCmpxLtI16 | O::VCmpxEqI16 | O::VCmpxLeI16 | O::VCmpxGtI16 | O::VCmpxNeI16 | O::VCmpxGeI16
                        | O::VCmpxLtU16 | O::VCmpxEqU16 | O::VCmpxLeU16 | O::VCmpxGtU16 | O::VCmpxNeU16 | O::VCmpxGeU16
                ) {
                    self.write_cmpx(c);
                } else {
                    self.write_vector_mask(&inst.dst, c);
                }
                Ok(())
            }
            Opcode::VMinI16
            | Opcode::VMaxI16
            | Opcode::VMinU16
            | Opcode::VMaxU16
            | Opcode::VAddNcU16
            | Opcode::VAddNcI16
            | Opcode::VSubNcU16
            | Opcode::VSubNcI16 => {
                use Opcode as O;
                let signed = matches!(inst.opcode, O::VMinI16 | O::VMaxI16);
                let a = self.read_u16_lane(&inst.src0, signed);
                let b = self.read_u16_lane(&inst.src1, signed);
                let r = match inst.opcode {
                    O::VMinI16 => self.u32_op(IrOp::SMin(a, b)),
                    O::VMaxI16 => self.u32_op(IrOp::SMax(a, b)),
                    O::VMinU16 => self.u32_op(IrOp::UMin(a, b)),
                    O::VMaxU16 => self.u32_op(IrOp::UMax(a, b)),
                    O::VAddNcU16 | O::VAddNcI16 => self.u32_op(IrOp::IAdd(a, b)),
                    _ => self.u32_op(IrOp::ISub(a, b)),
                };
                self.write16_bits(&inst.dst, r);
                Ok(())
            }
            Opcode::VMadI16 | Opcode::VMadU16 => {
                let signed = inst.opcode == Opcode::VMadI16;
                let a = self.read_u16_lane(&inst.src0, signed);
                let b = self.read_u16_lane(&inst.src1, signed);
                let c = self.read_u16_lane(&inst.src2, signed);
                let prod = self.u32_op(IrOp::IMul(a, b));
                let r = self.u32_op(IrOp::IAdd(prod, c));
                self.write16_bits(&inst.dst, r);
                Ok(())
            }
            Opcode::VMin3I16
            | Opcode::VMin3U16
            | Opcode::VMax3I16
            | Opcode::VMax3U16
            | Opcode::VMed3I16
            | Opcode::VMed3U16 => {
                use Opcode as O;
                let signed = matches!(inst.opcode, O::VMin3I16 | O::VMax3I16 | O::VMed3I16);
                let a = self.read_u16_lane(&inst.src0, signed);
                let b = self.read_u16_lane(&inst.src1, signed);
                let c = self.read_u16_lane(&inst.src2, signed);
                let r = match inst.opcode {
                    O::VMin3I16 | O::VMin3U16 => {
                        let ab = if signed { self.u32_op(IrOp::SMin(a, b)) } else { self.u32_op(IrOp::UMin(a, b)) };
                        if signed { self.u32_op(IrOp::SMin(ab, c)) } else { self.u32_op(IrOp::UMin(ab, c)) }
                    }
                    O::VMax3I16 | O::VMax3U16 => {
                        let ab = if signed { self.u32_op(IrOp::SMax(a, b)) } else { self.u32_op(IrOp::UMax(a, b)) };
                        if signed { self.u32_op(IrOp::SMax(ab, c)) } else { self.u32_op(IrOp::UMax(ab, c)) }
                    }
                    _ => {
                        // med3 = max(min(a, b), min(max(a, b), c))
                        let (lo, hi) = if signed {
                            (self.u32_op(IrOp::SMin(a, b)), self.u32_op(IrOp::SMax(a, b)))
                        } else {
                            (self.u32_op(IrOp::UMin(a, b)), self.u32_op(IrOp::UMax(a, b)))
                        };
                        let hi_c = if signed { self.u32_op(IrOp::SMin(hi, c)) } else { self.u32_op(IrOp::UMin(hi, c)) };
                        if signed { self.u32_op(IrOp::SMax(lo, hi_c)) } else { self.u32_op(IrOp::UMax(lo, hi_c)) }
                    }
                };
                self.write16_bits(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshlrevB16 | Opcode::VLshrrevB16 | Opcode::VAshrrevI16 => {
                use Opcode as O;
                let arithmetic = inst.opcode == O::VAshrrevI16;
                // rev forms: src0 is the shift count (& 15), src1 the value (Vector.cpp:390-395)
                let value = self.read_u16_lane(&inst.src1, arithmetic);
                let raw_count = self.read_u16_lane(&inst.src0, false);
                let c15 = self.const_u32(15);
                let count = self.u32_op(IrOp::BitAnd(raw_count, c15));
                let r = match inst.opcode {
                    O::VLshlrevB16 => self.u32_op(IrOp::Shl(value, count)),
                    O::VLshrrevB16 => self.u32_op(IrOp::LShr(value, count)),
                    _ => self.u32_op(IrOp::AShr(value, count)),
                };
                self.write16_bits(&inst.dst, r);
                Ok(())
            }

            // V_CVT_F16_I16/U16 (Convert.cpp:44-50)
            Opcode::VCvtF16I16 | Opcode::VCvtF16U16 => {
                let signed = inst.opcode == Opcode::VCvtF16I16;
                let v = self.read_u16_lane(&inst.src0, signed);
                let f = self.ir.emit(
                    self.cur_bb,
                    IrType::F32,
                    Uniformity::Varying,
                    if signed { IrOp::I32ToF32(v) } else { IrOp::U32ToF32(v) },
                );
                self.write_f16_lane(&inst.dst, f);
                Ok(())
            }
            // V_CVT_I16_F16/U16_F16 (Convert.cpp:51-58): the 32-bit conversion saturates and
            // maps NaN to zero; the result is then clamped to the 16-bit range.
            Opcode::VCvtI16F16 | Opcode::VCvtU16F16 => {
                let signed = inst.opcode == Opcode::VCvtI16F16;
                let f = self.read_f16_lane(&inst.src0, inst.src0.op_sel);
                let conv = self.u32_op(if signed { IrOp::F32ToI32(f) } else { IrOp::F32ToU32(f) });
                let r = if signed {
                    let lo = self.const_u32(-32768i32 as u32);
                    let hi = self.const_u32(32767);
                    let m = self.u32_op(IrOp::SMax(conv, lo));
                    self.u32_op(IrOp::SMin(m, hi))
                } else {
                    let hi = self.const_u32(65535);
                    self.u32_op(IrOp::UMin(conv, hi))
                };
                self.write16_bits(&inst.dst, r);
                Ok(())
            }
            // V_FMAC_F16 (Float16Ternary with accumulator, Float.cpp:107-115): dst is the addend.
            Opcode::VFmacF16 => {
                let a = self.read_f16_lane(&inst.src0, inst.src0.op_sel);
                let b = self.read_f16_lane(&inst.src1, inst.src1.op_sel);
                let c = self.read_f16_lane(&inst.dst, false);
                let mut r = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a, b, c));
                if inst.dst.clamp {
                    r = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(r));
                }
                self.write_f16_lane(&inst.dst, r);
                Ok(())
            }
            // V_FMAAK_F16 / V_FMAMK_F16 share V_FMA_F16's ternary form (Vector.cpp:447-449).
            Opcode::VFmaakF16 | Opcode::VFmamkF16 => {
                let a = self.read_f16_lane(&inst.src0, inst.src0.op_sel);
                let b = self.read_f16_lane(&inst.src1, inst.src1.op_sel);
                let c = self.read_f16_lane(&inst.src2, inst.src2.op_sel);
                let mut r = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a, b, c));
                if inst.dst.clamp {
                    r = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FClamp(r));
                }
                self.write_f16_lane(&inst.dst, r);
                Ok(())
            }
            // V_DOT2C_F32_F16 (Float.cpp:191-204): fma(a.hi, b.hi, fma(a.lo, b.lo, acc)).
            Opcode::VDot2cF32F16 => {
                let a_lo = self.read_f16_lane(&inst.src0, false);
                let a_hi = self.read_f16_lane(&inst.src0, true);
                let b_lo = self.read_f16_lane(&inst.src1, false);
                let b_hi = self.read_f16_lane(&inst.src1, true);
                let acc = self.read_f32(&inst.dst);
                let lo = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a_lo, b_lo, acc));
                let r = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a_hi, b_hi, lo));
                self.write_f32(&inst.dst, r);
                Ok(())
            }

            // Constant vector compares (EmitCompareConstant, Compare.cpp): no operand reads,
            // the mask becomes all-false or all-true.
            Opcode::VCmpFI32
            | Opcode::VCmpTI32
            | Opcode::VCmpFU32
            | Opcode::VCmpTU32
            | Opcode::VCmpFI64
            | Opcode::VCmpTI64
            | Opcode::VCmpxFI64
            | Opcode::VCmpxTI64 => {
                use Opcode as O;
                let is_true = matches!(inst.opcode, O::VCmpTI32 | O::VCmpTU32 | O::VCmpTI64 | O::VCmpxTI64);
                let c = if is_true { self.true_val } else { self.false_val };
                if matches!(inst.opcode, O::VCmpxFI64 | O::VCmpxTI64) {
                    self.write_cmpx(c);
                } else {
                    self.write_vector_mask(&inst.dst, c);
                }
                Ok(())
            }

            // V_MSAD_U8 (Integer.cpp:299-315): per-byte absolute differences of src0/src1,
            // zeroed where the src1 reference byte is zero, accumulated onto src2.
            Opcode::VMsadU8 => {
                let lhs = self.read_u32(&inst.src0);
                let rhs = self.read_u32(&inst.src1);
                let mut result = self.read_u32(&inst.src2);
                for offset in [0u32, 8, 16, 24] {
                    let off = self.const_u32(offset);
                    let eight = self.const_u32(8);
                    let lb = self.u32_op(IrOp::BitFieldExtractU { base: lhs, offset: off, count: eight });
                    let rb = self.u32_op(IrOp::BitFieldExtractU { base: rhs, offset: off, count: eight });
                    let diff = self.u32_op(IrOp::ISub(lb, rb));
                    // abs(diff): the values fit in 8 bits, so max(d, -d) cannot overflow
                    let neg = self.u32_op(IrOp::ISub(self.zero_u32, diff));
                    let abs = self.u32_op(IrOp::SMax(diff, neg));
                    let nonzero = self.bool_u(IrOp::CmpNe(rb, self.zero_u32));
                    let masked = self.u32_op(IrOp::Select { cond: nonzero, if_true: abs, if_false: self.zero_u32 });
                    result = self.u32_op(IrOp::IAdd(result, masked));
                }
                self.write_operand(&inst.dst, result);
                Ok(())
            }

            // SMEM: scalar constant buffer loads & SRT pointer/descriptor loads
            Opcode::SBufferLoadDword
            | Opcode::SBufferLoadDwordx2
            | Opcode::SBufferLoadDwordx4
            | Opcode::SBufferLoadDwordx8
            | Opcode::SBufferLoadDwordx16 => {
                let base_sgpr = inst.src0.reg;
                let source = self.resolve_resource_source(base_sgpr, 4);
                let buf = self
                    .ir
                    .resources
                    .get_or_insert_buffer(source, AccessFlags::READ, true, false);
                let base_dword = inst.offset / 4;
                let mut soffset = None;
                let dyn_off = if inst.src1.kind == OperandKind::Null {
                    None
                } else {
                    let s = self.read_u32(&inst.src1);
                    soffset = Some(s);
                    let two = self.const_u32(2);
                    Some(self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(s, two)))
                };
                let count = inst.data_dwords;
                let mut offsets = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let c = self.const_u32(base_dword + i);
                    let off = match dyn_off {
                        Some(d) => {
                            self.ir
                                .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(d, c))
                        }
                        None => c,
                    };
                    offsets.push(off);
                }
                for (i, off) in offsets.into_iter().enumerate() {
                    let val = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Uniform,
                        IrOp::BufferLoad {
                            buffer: buf,
                            dword_offset: off,
                            count: 1,
                            unchecked_bounds: false, // past the bound range reads 0 (ReadConstBuffer, spirvEmitterMemory.cpp:2232-2237)
                        },
                    );
                    self.buffer_loaded.insert(val);
                    // SHC6: a scalar buffer read the flattened-SRT plan may take (ReadConstBuffer)
                    self.ir.scalar_buffer_reads.insert(val.0, (i as u32, base_sgpr, inst.offset + 4 * i as u32, soffset));
                    if inst.dst.kind == OperandKind::Sgpr {
                        self.sgpr.insert(inst.dst.reg + i as u32, val);
                        self.srt_origin.remove(&(inst.dst.reg + i as u32));
                    } else {
                        self.write_scalar_dword(&inst.dst, i as u32, val);
                    }
                }
                Ok(())
            }
            Opcode::SLoadDword
            | Opcode::SLoadDwordx2
            | Opcode::SLoadDwordx4
            | Opcode::SLoadDwordx8
            | Opcode::SLoadDwordx16 => {
                // Propagate SRT chain origin if loading from a user-data / SRT pointer!
                let base_sgpr = inst.src0.reg;
                let origin = if inst.src0.kind == OperandKind::Sgpr { self.srt_origin.get(&base_sgpr).cloned() } else { None };
                let new_origin = match origin {
                    Some(SrtOrigin::UserData(u)) => Some(SrtOrigin::SrtLoad {
                        base_user_sgpr: u,
                        offsets: vec![inst.offset],
                    }),
                    Some(SrtOrigin::SrtLoad {
                        base_user_sgpr,
                        mut offsets,
                    }) => {
                        offsets.push(inst.offset);
                        Some(SrtOrigin::SrtLoad {
                            base_user_sgpr,
                            offsets,
                        })
                    }
                    None => None,
                };
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                // the base pair may be VCC or EXEC (their mask words), not only SGPRs
                let (mut lo, mut hi) = match inst.src0.kind {
                    OperandKind::VccLo => (self.mget(MaskKey::VccLo), self.mget(MaskKey::VccHi)),
                    OperandKind::ExecLo => (self.mget(MaskKey::ExecLo), self.mget(MaskKey::ExecHi)),
                    _ => (self.read_sgpr(base_sgpr), self.read_sgpr(base_sgpr + 1)),
                };
                // The SGPR offset (soffset) adds to the immediate one (reference S_LOAD passes
                // it as the read's offset operand, Memory.cpp S_LOAD; was ignored, bug 15). A
                // constant one folds into the immediate; a register one is added to the 64-bit
                // address (the reference then cannot plan the read: a device-address load).
                let soff = self.read_u32(&inst.src1);
                let mut imm = inst.offset;
                let mut soff_const = 0;
                let mut dynamic = None;
                let known = match inst.src1.kind {
                    OperandKind::Null => Some(0),
                    OperandKind::LiteralConstant | OperandKind::IntegerInlineConstant => Some(inst.src1.value),
                    _ => self.const_value(soff),
                };
                match known {
                    Some(c) => {
                        imm = imm.wrapping_add(c);
                        soff_const = c;
                    }
                    None => {
                        dynamic = Some(soff);
                        let sum = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(lo, soff));
                        let carry = self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(sum, lo));
                        let one = self.const_u32(1);
                        let c = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Uniform,
                            IrOp::Select { cond: carry, if_true: one, if_false: self.zero_u32 },
                        );
                        hi = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::IAdd(hi, c));
                        lo = sum;
                    }
                }
                for i in 0..inst.data_dwords {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Uniform,
                        IrOp::DeviceAddrLoad {
                            addr_lo: lo,
                            addr_hi: hi,
                            byte_offset: imm.wrapping_add(i * 4) as i32,
                            count: 1,
                        },
                    );
                    self.ir.scalar_reads.insert(v.0, (i, inst.glc, soff_const));
                    if let Some(d) = dynamic {
                        self.smem_dynamic.insert(v, (d, imm.wrapping_add(i * 4)));
                    }
                    if inst.dst.kind == OperandKind::Sgpr {
                        self.sgpr.insert(inst.dst.reg + i, v);
                        if let Some(ref orig) = new_origin {
                            let mut lane_orig = orig.clone();
                            if i > 0 {
                                if let SrtOrigin::SrtLoad { offsets, .. } = &mut lane_orig {
                                    if let Some(last) = offsets.last_mut() {
                                        *last += i * 4;
                                    }
                                }
                            }
                            self.srt_origin.insert(inst.dst.reg + i, lane_orig);
                        }
                    } else {
                        self.write_scalar_dword(&inst.dst, i, v);
                    }
                }
                Ok(())
            }

            // MUBUF / MTBUF loads, stores, atomics
            Opcode::BufferLoadDword
            | Opcode::BufferLoadDwordx2
            | Opcode::BufferLoadDwordx3
            | Opcode::BufferLoadDwordx4
            | Opcode::BufferLoadFormatX
            | Opcode::BufferLoadFormatXy
            | Opcode::BufferLoadFormatXyz
            | Opcode::BufferLoadFormatXyzw
            | Opcode::BufferLoadFormatD16X
            | Opcode::BufferLoadFormatD16HiX
            | Opcode::BufferLoadFormatD16Xy
            | Opcode::BufferLoadFormatD16Xyz
            | Opcode::BufferLoadFormatD16Xyzw
            | Opcode::TbufferLoadFormatX
            | Opcode::TbufferLoadFormatXy
            | Opcode::TbufferLoadFormatXyz
            | Opcode::TbufferLoadFormatXyzw => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::READ,
                    false,
                    inst.formatted,
                );
                if inst.formatted {
                    // decoded by the emitter from the format (reference LoadBuffer)
                    let addr = self.compute_mubuf_byte_address(inst, buf);
                    let n = inst.data_dwords.clamp(1, 4);
                    let typed_format = if inst.typed { ((inst.number_format & 7) << 4) | (inst.data_format & 0xf) } else { 0 };
                    // D16 forms pack two 16-bit components per dword; component_count is the
                    // instruction's component count (MemoryInfo.component_count, Memory.cpp:72-73)
                    let component_count = if inst.data_components != 0 { inst.data_components } else { inst.data_dwords };
                    let data_bits = inst.data_bits as u8;
                    let ty = if n == 1 { IrType::U32 } else { IrType::Vec4U32 };
                    let v = self.ir.emit(
                        bb,
                        ty,
                        Uniformity::Varying,
                        IrOp::BufferLoadFormat { buffer: buf, byte_address: addr, components: n as u8, typed_format, data_bits, component_count: component_count as u8 },
                    );
                    for i in 0..n {
                        let x = if n == 1 {
                            v
                        } else {
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v, index: i as u8 })
                        };
                        // D16 formats with an odd component count keep the unselected half of
                        // their final VGPR (Write16Bits, Translate.cpp:437-455): the low or high
                        // 16 bits land per the destination's sdwa selector, the rest is preserved
                        let x = if data_bits == 16 && component_count % 2 == 1 && i == n - 1 && !inst.dst.explicit_sdwa_dst {
                            let bit_off = if inst.dst.sdwa_sel == 5 { 16 } else { 0 };
                            let off_v = self.const_u32(bit_off);
                            let cnt_v = self.const_u32(16);
                            let old = self.read_vgpr(inst.dst.reg + i);
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldInsert {
                                base: old,
                                insert: x,
                                offset: off_v,
                                count: cnt_v,
                            })
                        } else {
                            x
                        };
                        self.set_vgpr(inst.dst.reg + i, x);
                    }
                    return Ok(());
                }
                let base_off = self.compute_mubuf_dword_offset(inst, buf);
                for i in 0..inst.data_dwords {
                    let off = if i == 0 {
                        base_off
                    } else {
                        let c = self.const_u32(i);
                        self.ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_off, c))
                    };
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BufferLoad {
                            buffer: buf,
                            dword_offset: off,
                            count: 1,
                            unchecked_bounds: false,
                        },
                    );
                    self.set_vgpr(inst.dst.reg + i, v);
                }
                Ok(())
            }
            // raw sub-dword stores (BUFFER_STORE_BYTE/SHORT and the D16_HI forms): the source
            // lane is extracted per the decoder's sdwa select (byte-D16_HI bits [16:24),
            // short-D16_HI the high half, plain forms the low bits, MemoryOps.cpp:346-352) and
            // the extraction is the narrowing (NarrowSubdword, Memory.cpp:352-356)
            Opcode::BufferStoreByte | Opcode::BufferStoreByteD16Hi | Opcode::BufferStoreShort | Opcode::BufferStoreShortD16Hi => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(source, AccessFlags::WRITE, false, false);
                let addr = self.compute_mubuf_byte_address(inst, buf);
                let bits = inst.data_bits;
                let bit_off = match inst.dst.sdwa_sel {
                    0..=3 => inst.dst.sdwa_sel * 8,
                    5 => 16,
                    _ => 0,
                };
                let v = self.read_vgpr(inst.dst.reg);
                let value = if bit_off == 0 && bits == 32 {
                    v
                } else {
                    let off_v = self.const_u32(bit_off);
                    let cnt_v = self.const_u32(bits);
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldExtractU { base: v, offset: off_v, count: cnt_v })
                };
                self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStoreSubword { buffer: buf, byte_address: addr, value, bits: bits as u8 });
                return Ok(());
            }
            Opcode::BufferStoreDword
            | Opcode::BufferStoreDwordx2
            | Opcode::BufferStoreDwordx3
            | Opcode::BufferStoreDwordx4
            | Opcode::BufferStoreFormatX
            | Opcode::BufferStoreFormatXy
            | Opcode::BufferStoreFormatXyz
            | Opcode::BufferStoreFormatXyzw
            | Opcode::BufferStoreFormatD16X
            | Opcode::BufferStoreFormatD16HiX
            | Opcode::BufferStoreFormatD16Xy
            | Opcode::BufferStoreFormatD16Xyz
            | Opcode::BufferStoreFormatD16Xyzw
            | Opcode::TbufferStoreFormatX
            | Opcode::TbufferStoreFormatXy
            | Opcode::TbufferStoreFormatXyz
            | Opcode::TbufferStoreFormatXyzw => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::WRITE,
                    false,
                    inst.formatted,
                );
                if inst.formatted {
                    let addr = self.compute_mubuf_byte_address(inst, buf);
                    let n = inst.data_dwords.clamp(1, 4);
                    let typed_format = if inst.typed { ((inst.number_format & 7) << 4) | (inst.data_format & 0xf) } else { 0 };
                    let component_count = if inst.data_components != 0 { inst.data_components } else { inst.data_dwords };
                    // the *_D16_HI_* forms take their 16-bit component from the high half of the
                    // source VGPR (the decoder's sdwa_sel = 5, MemoryOps.cpp:346-352)
                    let sdwa = inst.dst.sdwa_sel != 6;
                    let values = (0..n)
                        .map(|i| {
                            let v = self.read_vgpr(inst.dst.reg + i);
                            if !sdwa {
                                return v;
                            }
                            let (bit_off, bit_cnt) = match inst.dst.sdwa_sel {
                                0..=3 => (inst.dst.sdwa_sel * 8, 8u32),
                                4 => (0, 16),
                                5 => (16, 16),
                                _ => (0, 32),
                            };
                            let off_v = self.const_u32(bit_off);
                            let cnt_v = self.const_u32(bit_cnt);
                            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitFieldExtractU {
                                base: v,
                                offset: off_v,
                                count: cnt_v,
                            })
                        })
                        .collect();
                    self.ir.emit(
                        bb,
                        IrType::Void,
                        Uniformity::Varying,
                        IrOp::BufferStoreFormat { buffer: buf, byte_address: addr, values, typed_format, data_bits: inst.data_bits as u8, component_count: component_count as u8 },
                    );
                    return Ok(());
                }
                let off = self.compute_mubuf_dword_offset(inst, buf);
                let mut vals = Vec::with_capacity(inst.data_dwords as usize);
                for i in 0..inst.data_dwords {
                    vals.push(self.read_vgpr(inst.dst.reg + i));
                }
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::BufferStore {
                        buffer: buf,
                        dword_offset: off,
                        values: vals,
                    },
                );
                Ok(())
            }
            Opcode::BufferAtomicAdd
            | Opcode::BufferAtomicSub
            | Opcode::BufferAtomicSwap
            | Opcode::BufferAtomicSmin
            | Opcode::BufferAtomicUmin
            | Opcode::BufferAtomicSmax
            | Opcode::BufferAtomicUmax
            | Opcode::BufferAtomicAnd
            | Opcode::BufferAtomicOr
            | Opcode::BufferAtomicXor
            | Opcode::BufferAtomicFmin
            | Opcode::BufferAtomicFmax => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::ATOMIC,
                    false,
                    false,
                );
                let off = self.compute_mubuf_dword_offset(inst, buf);
                let val = self.read_vgpr(inst.dst.reg);
                let op = match inst.opcode {
                    Opcode::BufferAtomicAdd => AtomicOp::Add,
                    Opcode::BufferAtomicSub => AtomicOp::Sub,
                    Opcode::BufferAtomicSwap => AtomicOp::Swap,
                    Opcode::BufferAtomicSmin => AtomicOp::SMin,
                    Opcode::BufferAtomicUmin => AtomicOp::UMin,
                    Opcode::BufferAtomicSmax => AtomicOp::SMax,
                    Opcode::BufferAtomicUmax => AtomicOp::UMax,
                    Opcode::BufferAtomicAnd => AtomicOp::And,
                    Opcode::BufferAtomicOr => AtomicOp::Or,
                    // BufferAtomicFMin32/FMax32 (Memory.cpp:1056-1059): a compare-exchange
                    // loop in the emitter, never an integer min/max
                    Opcode::BufferAtomicFmin => AtomicOp::FMin,
                    Opcode::BufferAtomicFmax => AtomicOp::FMax,
                    _ => AtomicOp::Xor,
                };
                let old = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BufferAtomic {
                        buffer: buf,
                        dword_offset: off,
                        op,
                        value: val,
                        compare: None,
                    },
                );
                if inst.glc {
                    self.set_vgpr(inst.dst.reg, old);
                }
                Ok(())
            }

            // 64-bit buffer atomics (BUFFER_ATOMIC_ADD/UMIN/AND_X2): the value is a VGPR pair
            // and the old qword returns as a pair when glc (BufferAtomicIAdd64/UMin64/And64,
            // Memory.cpp:484-509 with data_dwords == 2)
            Opcode::BufferAtomicAddX2 | Opcode::BufferAtomicUminX2 | Opcode::BufferAtomicAndX2 => {
                self.ir.resources.uses_int64_atomics = true;
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::ATOMIC,
                    false,
                    false,
                );
                let byte = self.compute_mubuf_byte_address(inst, buf);
                let value_lo = self.read_vgpr(inst.dst.reg);
                let value_hi = self.read_vgpr(inst.dst.reg + 1);
                let op = match inst.opcode {
                    Opcode::BufferAtomicAddX2 => AtomicOp::Add,
                    Opcode::BufferAtomicUminX2 => AtomicOp::UMin,
                    _ => AtomicOp::And,
                };
                let old = self.ir.emit(
                    bb,
                    IrType::Vec2U32,
                    Uniformity::Varying,
                    IrOp::BufferAtomic64 {
                        buffer: buf,
                        byte_offset: byte,
                        op,
                        value_lo,
                        value_hi,
                    },
                );
                if inst.glc {
                    let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 0 });
                    let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: old, index: 1 });
                    self.write_operand(&inst.dst, lo);
                    let hi_dst = Operand { reg: inst.dst.reg + 1, ..inst.dst.clone() };
                    self.write_operand(&hi_dst, hi);
                }
                Ok(())
            }

            // FLAT global loads / stores
            Opcode::FlatLoadDword
            | Opcode::FlatLoadDwordx2
            | Opcode::FlatLoadDwordx3
            | Opcode::FlatLoadDwordx4 => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                let (lo, hi) = self.flat_address(inst);
                for i in 0..inst.data_dwords {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::DeviceAddrLoad {
                            addr_lo: lo,
                            addr_hi: hi,
                            byte_offset: inst.offset as i32 + (i * 4) as i32,
                            count: 1,
                        },
                    );
                    self.set_vgpr(inst.dst.reg + i, v);
                }
                Ok(())
            }
            // flat sub-dword loads (FLAT_LOAD_UBYTE/SBYTE/USHORT/SSHORT and the SHORT_D16 forms):
            // byte-granular loads widened per the sign (LoadAddressU8/U16 + WidenSubdword,
            // Memory.cpp:1153-1181); the D16 forms merge into the selected VGPR half like the
            // buffer forms (WriteRawU32, Translate.cpp:278-320)
            Opcode::FlatLoadUbyte
            | Opcode::FlatLoadSbyte
            | Opcode::FlatLoadUshort
            | Opcode::FlatLoadSshort
            | Opcode::FlatLoadShortD16
            | Opcode::FlatLoadShortD16Hi => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                let (lo, hi) = self.flat_address(inst);
                let bits = if matches!(inst.opcode, Opcode::FlatLoadUbyte | Opcode::FlatLoadSbyte) { 8u8 } else { 16u8 };
                let sign_extend = matches!(inst.opcode, Opcode::FlatLoadSbyte | Opcode::FlatLoadSshort);
                let val = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::DeviceAddrLoadSubword {
                        addr_lo: lo,
                        addr_hi: hi,
                        byte_offset: inst.offset as i32,
                        bits,
                        sign_extend,
                    },
                );
                let d16_hi = inst.opcode == Opcode::FlatLoadShortD16Hi;
                if matches!(inst.opcode, Opcode::FlatLoadShortD16 | Opcode::FlatLoadShortD16Hi) {
                    // merge the widened short into the destination's selected half, preserving
                    // the other half (the decoder's sdwa_sel 4/5)
                    let old = self.read_vgpr(inst.dst.reg);
                    let off_v = self.const_u32(if d16_hi { 16 } else { 0 });
                    let cnt_v = self.const_u32(16);
                    let merged = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::BitFieldInsert { base: old, insert: val, offset: off_v, count: cnt_v },
                    );
                    self.set_vgpr(inst.dst.reg, merged);
                } else {
                    self.set_vgpr(inst.dst.reg, val);
                }
                Ok(())
            }
            // flat sub-dword stores (FLAT_STORE_BYTE/SHORT): the source lane is narrowed per the
            // decoder's sdwa select like the buffer forms, then stored at byte granularity
            // (StoreAddressU8/U16 + NarrowSubdword, Memory.cpp:1183-1216)
            Opcode::FlatStoreByte | Opcode::FlatStoreShort => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadWrite);
                let (lo, hi) = self.flat_address(inst);
                let bits = if inst.opcode == Opcode::FlatStoreByte { 8u8 } else { 16u8 };
                let v = self.read_vgpr(inst.dst.reg);
                let cnt = self.const_u32(u32::from(bits));
                let zero = self.const_u32(0);
                let value = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitFieldExtractU { base: v, offset: zero, count: cnt },
                );
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::DeviceAddrStoreSubword {
                        addr_lo: lo,
                        addr_hi: hi,
                        byte_offset: inst.offset as i32,
                        bits,
                        value,
                    },
                );
                Ok(())
            }
            Opcode::FlatStoreDword
            | Opcode::FlatStoreDwordx2
            | Opcode::FlatStoreDwordx3
            | Opcode::FlatStoreDwordx4 => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadWrite);
                let (lo, hi) = self.flat_address(inst);
                let mut vals = Vec::with_capacity(inst.data_dwords as usize);
                for i in 0..inst.data_dwords {
                    vals.push(self.read_vgpr(inst.dst.reg + i));
                }
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::DeviceAddrStore {
                        addr_lo: lo,
                        addr_hi: hi,
                        byte_offset: inst.offset as i32,
                        values: vals,
                    },
                );
                Ok(())
            }

            // DS (LDS) reads / writes / atomics
            Opcode::DsAddU32
            | Opcode::DsAddRtnU32
            | Opcode::DsSubU32
            | Opcode::DsSubRtnU32
            | Opcode::DsMinU32
            | Opcode::DsMinRtnU32
            | Opcode::DsMaxU32
            | Opcode::DsMaxRtnU32
            | Opcode::DsMinI32
            | Opcode::DsMinRtnI32
            | Opcode::DsMaxI32
            | Opcode::DsMaxRtnI32
            | Opcode::DsAndB32
            | Opcode::DsAndRtnB32
            | Opcode::DsOrB32
            | Opcode::DsOrRtnB32
            | Opcode::DsXorB32
            | Opcode::DsXorRtnB32
            | Opcode::DsIncU32
            | Opcode::DsIncRtnU32
            | Opcode::DsDecU32
            | Opcode::DsDecRtnU32 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let value = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::DsAddU32 | Opcode::DsAddRtnU32 => AtomicOp::Add,
                    Opcode::DsSubU32 | Opcode::DsSubRtnU32 => AtomicOp::Sub,
                    Opcode::DsMinU32 | Opcode::DsMinRtnU32 => AtomicOp::UMin,
                    Opcode::DsMaxU32 | Opcode::DsMaxRtnU32 => AtomicOp::UMax,
                    Opcode::DsMinI32 | Opcode::DsMinRtnI32 => AtomicOp::SMin,
                    Opcode::DsMaxI32 | Opcode::DsMaxRtnI32 => AtomicOp::SMax,
                    Opcode::DsAndB32 | Opcode::DsAndRtnB32 => AtomicOp::And,
                    Opcode::DsOrB32 | Opcode::DsOrRtnB32 => AtomicOp::Or,
                    Opcode::DsIncU32 | Opcode::DsIncRtnU32 => AtomicOp::Inc,
                    Opcode::DsDecU32 | Opcode::DsDecRtnU32 => AtomicOp::Dec,
                    _ => AtomicOp::Xor,
                };
                let old = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::SharedAtomic {
                        byte_offset,
                        op,
                        value,
                        compare: None,
                    },
                );
                if matches!(
                    inst.opcode,
                    Opcode::DsAddRtnU32
                        | Opcode::DsSubRtnU32
                        | Opcode::DsMinRtnU32
                        | Opcode::DsMaxRtnU32
                        | Opcode::DsMinRtnI32
                        | Opcode::DsMaxRtnI32
                        | Opcode::DsAndRtnB32
                        | Opcode::DsOrRtnB32
                        | Opcode::DsXorRtnB32
                        | Opcode::DsIncRtnU32
                        | Opcode::DsDecRtnU32
                ) {
                    self.write_operand(&inst.dst, old);
                }
                Ok(())
            }
            Opcode::DsReadB32 | Opcode::DsReadB64 | Opcode::DsReadB96 | Opcode::DsReadB128 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                for i in 0..inst.data_dwords {
                    let off = self.const_u32(inst.offset + i * 4);
                    let byte_offset = self
                        .ir
                        .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::SharedLoad { byte_offset },
                    );
                    self.set_vgpr(inst.dst.reg + i, v);
                }
                Ok(())
            }
            Opcode::DsWriteB32 | Opcode::DsWriteB64 | Opcode::DsWriteB96 | Opcode::DsWriteB128 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                for i in 0..inst.data_dwords {
                    let off = self.const_u32(inst.offset + i * 4);
                    let byte_offset = self
                        .ir
                        .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                    let value = self.read_vgpr(inst.src1.reg + i);
                    self.ir.emit(
                        bb,
                        IrType::Void,
                        Uniformity::Varying,
                        IrOp::SharedStore { byte_offset, value },
                    );
                }
                Ok(())
            }
            Opcode::DsRead2B32
            | Opcode::DsRead2St64B32
            | Opcode::DsRead2B64
            | Opcode::DsRead2St64B64 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let is_b64 = matches!(inst.opcode, Opcode::DsRead2B64 | Opcode::DsRead2St64B64);
                // the decoder already scales: offset = offset0 * size, secondary_offset =
                // offset1 * size (psvi-shc-decode memory.rs:707-722)
                let off0 = inst.offset;
                let off1 = inst.secondary_offset;
                let dwords_each = if is_b64 { 2u32 } else { 1u32 };
                for (slot, base_off) in [off0, off1].into_iter().enumerate() {
                    for i in 0..dwords_each {
                        let off = self.const_u32(base_off + i * 4);
                        let byte_offset = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                        let v = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::SharedLoad { byte_offset },
                        );
                        // EXEC-masked like every VALU-visible write (Translate.cpp:325-338)
                        self.set_vgpr(inst.dst.reg + slot as u32 * dwords_each + i, v);
                    }
                }
                Ok(())
            }
            Opcode::DsWrite2B32
            | Opcode::DsWrite2St64B32
            | Opcode::DsWrite2B64
            | Opcode::DsWrite2St64B64 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let is_b64 = matches!(inst.opcode, Opcode::DsWrite2B64 | Opcode::DsWrite2St64B64);
                let off0 = inst.offset;
                let off1 = inst.secondary_offset;
                let dwords_each = if is_b64 { 2u32 } else { 1u32 };
                for (slot, base_off) in [off0, off1].into_iter().enumerate() {
                    let src_reg = if slot == 0 {
                        inst.src1.reg
                    } else {
                        inst.src2.reg
                    };
                    for i in 0..dwords_each {
                        let off = self.const_u32(base_off + i * 4);
                        let byte_offset = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                        let value = self.read_vgpr(src_reg + i);
                        self.ir.emit(
                            bb,
                            IrType::Void,
                            Uniformity::Varying,
                            IrOp::SharedStore { byte_offset, value },
                        );
                    }
                }
                Ok(())
            }
            Opcode::DsWriteAddtidB32 | Opcode::DsReadAddtidB32 => {
                self.ir.resources.uses_shared_memory = true;
                self.ir.resources.uses_subgroup_ops = true;
                let lane = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::GetSubgroupLocalInvocationId,
                );
                let two = self.const_u32(2);
                let lane_bytes = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(lane, two));
                // address = (M0 & 0xffff) + offset + lane * 4 (reference DS_ADDTID,
                // Memory.cpp:848-860)
                let mffff = self.const_u32(0xffff);
                let base = self.u32_op(IrOp::BitAnd(self.m0, mffff));
                let off = self.const_u32(inst.offset);
                let based = self.u32_op(IrOp::IAdd(base, off));
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(lane_bytes, based));
                if inst.opcode == Opcode::DsWriteAddtidB32 {
                    let value = self.read_u32(&inst.src1);
                    self.ir.emit(
                        bb,
                        IrType::Void,
                        Uniformity::Varying,
                        IrOp::SharedStore { byte_offset, value },
                    );
                } else {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::SharedLoad { byte_offset },
                    );
                    self.write_operand(&inst.dst, v);
                }
                Ok(())
            }

            // MIMG (Image load / store / sample)
            Opcode::ImageLoad | Opcode::ImageLoadMip => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let src = self.resolve_resource_source(inst.src1.reg, dwords);
                let img = self.ir.resources.get_or_insert_image(
                    src,
                    AccessFlags::READ,
                    inst.image_dimension,
                    false,
                    inst.image_cube,
                    false,
                    inst.image_r128,
                );
                let addr = self.mimg_texel_address(inst, inst.opcode == Opcode::ImageLoadMip); // SHCBIND
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageLoad {
                        image: img,
                        coords: addr.coords,
                        lod: addr.lod,
                    },
                );
                self.write_image_result(inst, img, res, false);
                Ok(())
            }
            Opcode::ImageStore | Opcode::ImageStoreMip => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let src = self.resolve_resource_source(inst.src1.reg, dwords);
                let img = self.ir.resources.get_or_insert_image(
                    src,
                    AccessFlags::WRITE,
                    inst.image_dimension,
                    false,
                    inst.image_cube,
                    inst.opcode == Opcode::ImageStoreMip,
                    inst.image_r128,
                );
                let addr = self.mimg_texel_address(inst, inst.opcode == Opcode::ImageStoreMip); // SHCBIND
                let mut values = Vec::new();
                if inst.data_bits == 16 {
                    // D16 texels pack two 16-bit lanes per source dword; each widens per the
                    // texture class in the emitter (StoreTexel, spirvEmitterImage.cpp:621-656)
                    for c in 0..inst.data_components.max(1) {
                        let word = self.read_vgpr(inst.dst.reg + c / 2);
                        values.push(self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::UnpackImageD16 { source: word, image: img, lane: (c % 2) as u8 },
                        ));
                    }
                } else {
                    for i in 0..inst.data_dwords {
                        values.push(self.read_vgpr(inst.dst.reg + i));
                    }
                }
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::ImageStore {
                        image: img,
                        coords: addr.coords,
                        lod: addr.lod,
                        values,
                    },
                );
                Ok(())
            }
            Opcode::ImageSample => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let is_cmp = (inst.image_sample_flags & image_sample_flag::COMPARE) != 0;
                let img_src = self.resolve_resource_source(inst.src1.reg, dwords);
                let samp_src = self.resolve_resource_source(inst.src2.reg, 4);
                let img = self.ir.resources.get_or_insert_image(
                    img_src,
                    AccessFlags::READ,
                    inst.image_dimension,
                    is_cmp,
                    inst.image_cube,
                    false,
                    inst.image_r128,
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, is_cmp);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let addr = self.mimg_sample_address(inst); // SHCBIND
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageSample {
                        image: img,
                        sampler: samp,
                        coords: addr.coords,
                        lod: addr.lod,
                        bias: addr.bias,
                        dref: addr.dref,
                        offset: addr.offset,
                        grad: addr.grad,
                        clamp: addr.clamp,
                    },
                );
                self.write_image_result(inst, img, res, false);
                Ok(())
            }
            Opcode::ImageGather4 => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let is_cmp = (inst.image_sample_flags & image_sample_flag::COMPARE) != 0;
                let img_src = self.resolve_resource_source(inst.src1.reg, dwords);
                let samp_src = self.resolve_resource_source(inst.src2.reg, 4);
                let img = self.ir.resources.get_or_insert_image(
                    img_src,
                    AccessFlags::READ,
                    inst.image_dimension,
                    is_cmp,
                    inst.image_cube,
                    (inst.image_sample_flags & image_sample_flag::LOD) != 0,
                    inst.image_r128,
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, is_cmp);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let addr = self.mimg_sample_address(inst); // SHCBIND
                let component = inst.dmask.trailing_zeros().min(3) as u8;
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageGather4 {
                        image: img,
                        sampler: samp,
                        coords: addr.coords,
                        component,
                        dref: addr.dref,
                        offset: addr.offset,
                        lod: addr.lod,
                        horizontal: (inst.image_sample_flags & image_sample_flag::GATHER_HORIZONTAL) != 0,
                    },
                );
                self.write_image_result(inst, img, res, true);
                Ok(())
            }
            Opcode::ImageGetResinfo => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let img_src = self.resolve_resource_source(inst.src1.reg, dwords);
                let img = self.ir.resources.get_or_insert_image(
                    img_src,
                    AccessFlags::READ,
                    inst.image_dimension,
                    false,
                    inst.image_cube,
                    false,
                    inst.image_r128,
                );
                let lod = self.read_vgpr(inst.src0.reg);
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4U32,
                    Uniformity::Varying,
                    IrOp::ImageQuerySize { image: img, lod },
                );
                let mut reg_off = 0u32;
                for ch in 0..4u8 {
                    if (inst.dmask & (1 << ch)) != 0 {
                        let elem = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::ExtractElement {
                                composite: res,
                                index: ch,
                            },
                        );
                        self.set_vgpr(inst.dst.reg + reg_off, elem);
                        reg_off += 1;
                    }
                }
                Ok(())
            }
            Opcode::ImageGetLod => {
                let dwords = if inst.image_r128 { 4 } else { 8 };
                let img_src = self.resolve_resource_source(inst.src1.reg, dwords);
                let samp_src = self.resolve_resource_source(inst.src2.reg, 4);
                let img = self.ir.resources.get_or_insert_image(
                    img_src,
                    AccessFlags::READ,
                    inst.image_dimension,
                    false,
                    inst.image_cube,
                    false,
                    inst.image_r128,
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, false);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let coords = self.mimg_sample_address(inst).coords; // SHCBIND
                let res = self.ir.emit(
                    bb,
                    IrType::Vec2U32,
                    Uniformity::Varying,
                    IrOp::ImageQueryLod {
                        image: img,
                        sampler: samp,
                        coords,
                    },
                );
                let mut reg_off = 0u32;
                for ch in 0..2u8 {
                    if (inst.dmask & (1 << ch)) != 0 {
                        let elem = self.ir.emit(
                            bb,
                            IrType::F32,
                            Uniformity::Varying,
                            IrOp::ExtractElement {
                                composite: res,
                                index: ch,
                            },
                        );
                        let bits = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::BitcastF32ToU32(elem),
                        );
                        self.set_vgpr(inst.dst.reg + reg_off, bits);
                        reg_off += 1;
                    }
                }
                Ok(())
            }
            Opcode::ImageBvh8IntersectRay => {
                // IMAGE_BVH8 (Memory.cpp:918-938): the reference marks the program as using
                // device memory (ShaderInfoCollection.cpp:526).
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                // Address dword i (0..=10): NSA address i-1 for i in 1..=10 when encoded (BVH8
                // uses 10 NSA addresses, the decoder spreads origin, direction and node over
                // 3..=9; Memory.cpp:285-286, ImageOps.cpp:440-450), else vaddr + i.
                let nsa = inst.image_nsa_dwords != 0;
                let addr = |i: u32| -> u32 {
                    if nsa && i != 0 && i <= 10 {
                        inst.image_nsa_addr[i as usize - 1]
                    } else {
                        inst.src0.reg + i
                    }
                };
                // previous destination values, read before anything is written (:919-921)
                let previous: Vec<ValueId> = (0..10).map(|i| self.read_vgpr(inst.dst.reg + i)).collect();
                // ConstructU32x4(src1, 4): the T# dwords
                let descriptor = [0u32, 1, 2, 3].map(|i| self.read_u32(&Operand { reg: inst.src1.reg + i, ..inst.src1 }));
                let a: Vec<ValueId> = (0..11).map(|i| self.read_vgpr(addr(i))).collect();
                let exec = self.exec;
                let result = self.ir.emit(
                    bb,
                    IrType::Bvh8Result,
                    Uniformity::Varying,
                    IrOp::Bvh8IntersectRay {
                        descriptor,
                        base: [a[0], a[1]],
                        extent: a[2],
                        mask: a[3],
                        origin: [a[4], a[5], a[6]],
                        dir: [a[7], a[8], a[9]],
                        node: a[10],
                        exec,
                    },
                );
                let get = |t: &mut Self, index: u8| t.emit_u32(IrOp::Bvh8Extract { result, index });
                let flag = get(self, 16);
                let zero = self.const_u32(0);
                let instance = self.emit_bool(IrOp::CmpNe(flag, zero));
                for i in 0..10u32 {
                    let mut value = get(self, i as u8);
                    // an instance node keeps the previous dwords 0, 1, 4, 5, 8, 9 (:927-930)
                    if matches!(i, 0 | 1 | 4 | 5 | 8 | 9) {
                        value = self.emit_u32(IrOp::Select { cond: instance, if_true: previous[i as usize], if_false: value });
                    }
                    self.set_vgpr(inst.dst.reg + i, value);
                }
                // an instance node rewrites the ray (object space) in its own registers; the
                // other nodes leave them as they are (:931-937)
                for (i, reg) in (0u8..).zip(bvh8_ray_registers(inst)) {
                    let ray = get(self, 10 + i);
                    let old = self.read_vgpr(reg);
                    let value = self.emit_u32(IrOp::Select { cond: instance, if_true: ray, if_false: old });
                    self.set_vgpr(reg, value);
                }
                Ok(())
            }
            Opcode::ImageBvhIntersectRay => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                let base_v = inst.src0.reg;
                // Address dword i: NSA byte i-1 when encoded, else vaddr + i (MakeImageAddress,
                // Memory.cpp:277-299). The node pointer takes `components - 10` words (1 for
                // op 0xe6, 2 for 0xe7; Memory.cpp:952-955); a 1-word node is zero-extended and
                // the ray follows the node words (spirvEmitterBvh.cpp:358-373).
                let nsa = (inst.image_nsa_dwords as usize * 4).min(inst.image_nsa_addr.len());
                let addr = |i: u32| -> u32 {
                    if i != 0 && (i as usize - 1) < nsa {
                        inst.image_nsa_addr[i as usize - 1]
                    } else {
                        base_v + i
                    }
                };
                let node_words = inst.image_address_components.saturating_sub(10).clamp(1, 2);
                let node_ptr_lo = self.read_vgpr(addr(0));
                let node_ptr_hi = if node_words == 2 {
                    self.read_vgpr(addr(1))
                } else {
                    self.ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0))
                };
                let r = node_words;
                let ray_extent = self.read_vgpr(addr(r));
                let ray_origin = [
                    self.read_vgpr(addr(r + 1)),
                    self.read_vgpr(addr(r + 2)),
                    self.read_vgpr(addr(r + 3)),
                ];
                let ray_dir = [
                    self.read_vgpr(addr(r + 4)),
                    self.read_vgpr(addr(r + 5)),
                    self.read_vgpr(addr(r + 6)),
                ];
                let ray_inv_dir = [
                    self.read_vgpr(addr(r + 7)),
                    self.read_vgpr(addr(r + 8)),
                    self.read_vgpr(addr(r + 9)),
                ];
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4U32,
                    Uniformity::Varying,
                    IrOp::BvhIntersectRay {
                        node_ptr_lo,
                        node_ptr_hi,
                        ray_extent,
                        ray_origin,
                        ray_dir,
                        ray_inv_dir,
                    },
                );
                for ch in 0..4u8 {
                    let elem = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::ExtractElement {
                            composite: res,
                            index: ch,
                        },
                    );
                    self.set_vgpr(inst.dst.reg + u32::from(ch), elem);
                }
                Ok(())
            }
            Opcode::DsBvhStackPush8Pop1RtnB32 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let data0 = self.read_u32(&inst.src1);
                let data1 = self.read_u32(&inst.src2);
                let popped = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::DsBvhStackPushPop {
                        addr,
                        data0,
                        data1,
                        offset: inst.offset,
                    },
                );
                self.write_operand(&inst.dst, popped);
                Ok(())
            }

            // Graphics interpolation & exports
            Opcode::VInterpP1F32 | Opcode::VInterpP2F32 | Opcode::VInterpMovF32 => {
                let attr = inst.src1.value;
                let chan = inst.src2.value as u8;
                let f = self.ir.emit(
                    bb,
                    IrType::F32,
                    Uniformity::Varying,
                    IrOp::LoadInputAttr {
                        location: attr,
                        component: chan,
                    },
                );
                self.write_f32(&inst.dst, f);
                Ok(())
            }
            Opcode::Exp => {
                let target = inst.exp.target;
                let v0 = self.read_f32(&inst.src0);
                let v1 = self.read_f32(&inst.src1);
                let v2 = self.read_f32(&inst.src2);
                let v3 = self.read_f32(&inst.src3);
                match target {
                    0..=7 => {
                        self.ir.emit(
                            bb,
                            IrType::Void,
                            Uniformity::Varying,
                            IrOp::ExportColor {
                                target,
                                values: [v0, v1, v2, v3],
                                en: inst.exp.en,
                                compr: inst.exp.compr,
                            },
                        );
                    }
                    8 => {
                        self.ir.emit(
                            bb,
                            IrType::Void,
                            Uniformity::Varying,
                            IrOp::ExportDepth(v0),
                        );
                    }
                    12 => {
                        self.ir.emit(
                            bb,
                            IrType::Void,
                            Uniformity::Varying,
                            IrOp::ExportPosition([v0, v1, v2, v3]),
                        );
                    }
                    32..=63 => {
                        self.ir.emit(
                            bb,
                            IrType::Void,
                            Uniformity::Varying,
                            IrOp::ExportParam {
                                location: target - 32,
                                values: [v0, v1, v2, v3],
                            },
                        );
                    }
                    _ => {}
                }
                Ok(())
            }

            // double-precision vector ALU and conversions (reference Vector.cpp:362-365, :469-505,
            // Float.cpp:149-170, :124-132): operands are register pairs (a literal fills the high
            // word, abs/neg act on it), results are written as pairs; F64 results take no
            // omod/clamp
            Opcode::VAddF64
            | Opcode::VMulF64
            | Opcode::VMinF64
            | Opcode::VMaxF64
            | Opcode::VFmaF64
            | Opcode::VRcpF64
            | Opcode::VFractF64
            | Opcode::VTruncF64
            | Opcode::VCeilF64
            | Opcode::VFloorF64 => {
                let (f64op, n) = match inst.opcode {
                    Opcode::VAddF64 => (F64Op::Add, 2),
                    Opcode::VMulF64 => (F64Op::Mul, 2),
                    Opcode::VMinF64 => (F64Op::Min, 2),
                    Opcode::VMaxF64 => (F64Op::Max, 2),
                    Opcode::VFmaF64 => (F64Op::Fma, 3),
                    Opcode::VRcpF64 => (F64Op::Rcp, 1),
                    Opcode::VFractF64 => (F64Op::Fract, 1),
                    Opcode::VTruncF64 => (F64Op::Trunc, 1),
                    Opcode::VCeilF64 => (F64Op::Ceil, 1),
                    _ => (F64Op::Floor, 1),
                };
                let mut args = Vec::with_capacity(2 * n);
                for src in [&inst.src0, &inst.src1, &inst.src2].into_iter().take(n) {
                    args.extend(self.read_f64_words(src));
                }
                let words = self.f64_alu(f64op, args);
                self.write_pair(&inst.dst, words);
                Ok(())
            }
            Opcode::VCvtF64I32 | Opcode::VCvtF64U32 => {
                let a = self.read_u32(&inst.src0);
                let op = if inst.opcode == Opcode::VCvtF64I32 { F64Op::FromI32 } else { F64Op::FromU32 };
                let words = self.f64_alu(op, vec![a]);
                self.write_pair(&inst.dst, words);
                Ok(())
            }
            Opcode::VCvtF64F32 => {
                let a = self.read_f32(&inst.src0);
                let words = self.f64_alu(F64Op::FromF32, vec![a]);
                self.write_pair(&inst.dst, words);
                Ok(())
            }
            Opcode::VCvtF32F64 => {
                let bb = self.cur_bb;
                let args = self.read_f64_words(&inst.src0).to_vec();
                self.ir.resources.uses_float64 = true;
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F64Alu { op: F64Op::ToF32, args });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // double-precision vector compares (reference Vector.cpp:191-246, Compare.cpp:63-77): the
            // predicate runs on the packed doubles; F/TRU are constants that read no source
            // (EmitCompareConstant)
            Opcode::VCmpEqF64
            | Opcode::VCmpLeF64
            | Opcode::VCmpGeF64
            | Opcode::VCmpLtF64
            | Opcode::VCmpGtF64
            | Opcode::VCmpLgF64
            | Opcode::VCmpNlgF64
            | Opcode::VCmpNeqF64
            | Opcode::VCmpNleF64
            | Opcode::VCmpNltF64
            | Opcode::VCmpNgeF64
            | Opcode::VCmpNgtF64
            | Opcode::VCmpOF64
            | Opcode::VCmpUF64
            | Opcode::VCmpFF64
            | Opcode::VCmpTruF64
            | Opcode::VCmpxEqF64
            | Opcode::VCmpxLeF64
            | Opcode::VCmpxGeF64
            | Opcode::VCmpxLtF64
            | Opcode::VCmpxGtF64
            | Opcode::VCmpxLgF64
            | Opcode::VCmpxNlgF64
            | Opcode::VCmpxNeqF64
            | Opcode::VCmpxNleF64
            | Opcode::VCmpxNltF64
            | Opcode::VCmpxNgeF64
            | Opcode::VCmpxNgtF64
            | Opcode::VCmpxOF64
            | Opcode::VCmpxUF64
            | Opcode::VCmpxFF64
            | Opcode::VCmpxTruF64 => {
                let cmpx = matches!(inst.opcode, Opcode::VCmpxEqF64 | Opcode::VCmpxLeF64 | Opcode::VCmpxGeF64 | Opcode::VCmpxLtF64 | Opcode::VCmpxGtF64 | Opcode::VCmpxLgF64 | Opcode::VCmpxNlgF64 | Opcode::VCmpxNeqF64 | Opcode::VCmpxNleF64 | Opcode::VCmpxNltF64 | Opcode::VCmpxNgeF64 | Opcode::VCmpxNgtF64 | Opcode::VCmpxOF64 | Opcode::VCmpxUF64 | Opcode::VCmpxFF64 | Opcode::VCmpxTruF64);
                let c = match inst.opcode {
                    Opcode::VCmpFF64 | Opcode::VCmpxFF64 => self.false_val,
                    Opcode::VCmpTruF64 | Opcode::VCmpxTruF64 => self.true_val,
                    _ => {
                        let pred = match inst.opcode {
                            Opcode::VCmpEqF64 | Opcode::VCmpxEqF64 => F64Cmp::OrdEq,
                            Opcode::VCmpLeF64 | Opcode::VCmpxLeF64 => F64Cmp::OrdLe,
                            Opcode::VCmpGeF64 | Opcode::VCmpxGeF64 => F64Cmp::OrdGe,
                            Opcode::VCmpLtF64 | Opcode::VCmpxLtF64 => F64Cmp::OrdLt,
                            Opcode::VCmpGtF64 | Opcode::VCmpxGtF64 => F64Cmp::OrdGt,
                            Opcode::VCmpLgF64 | Opcode::VCmpxLgF64 => F64Cmp::OrdNe,
                            Opcode::VCmpNlgF64 | Opcode::VCmpxNlgF64 => F64Cmp::UnordEq,
                            Opcode::VCmpNeqF64 | Opcode::VCmpxNeqF64 => F64Cmp::UnordNe,
                            Opcode::VCmpNleF64 | Opcode::VCmpxNleF64 => F64Cmp::UnordGt,
                            Opcode::VCmpNltF64 | Opcode::VCmpxNltF64 => F64Cmp::UnordGe,
                            Opcode::VCmpNgeF64 | Opcode::VCmpxNgeF64 => F64Cmp::UnordLt,
                            Opcode::VCmpNgtF64 | Opcode::VCmpxNgtF64 => F64Cmp::UnordLe,
                            Opcode::VCmpOF64 | Opcode::VCmpxOF64 => F64Cmp::Ordered,
                            Opcode::VCmpUF64 | Opcode::VCmpxUF64 => F64Cmp::Unordered,
                            _ => unreachable!(),
                        };
                        self.ir.resources.uses_float64 = true;
                        let a = self.read_f64_words(&inst.src0);
                        let b = self.read_f64_words(&inst.src1);
                        self.emit_bool(IrOp::F64Compare { pred, a, b })
                    }
                };
                if cmpx {
                    self.write_cmpx(c);
                } else {
                    self.write_vector_mask(&inst.dst, c);
                }
                Ok(())
            }

            // ---- opcodes the semantic suite found unsupported (reference Scalar.cpp,
            // Integer.cpp, Convert.cpp, Memory.cpp) ----
            Opcode::SAbsdiffI32 => {
                // |s0 - s1|, SCC = result != 0 (Control.cpp:142-147)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let d = self.u32_op(IrOp::ISub(a, b));
                let n = self.u32_op(IrOp::ISub(self.zero_u32, d));
                let neg = self.bool_u(IrOp::CmpLtS(d, self.zero_u32));
                let r = self.u32_op(IrOp::Select { cond: neg, if_true: n, if_false: d });
                self.write_operand(&inst.dst, r);
                self.scc = self.bool_u(IrOp::CmpNe(r, self.zero_u32));
                Ok(())
            }
            Opcode::SBcnt0I32B32 | Opcode::SFf0I32B32 => {
                // count / find of zero bits (Scalar.cpp:225-236); SCC only for BCNT0
                let a = self.read_u32(&inst.src0);
                let na = self.u32_op(IrOp::BitNot(a));
                let r = if inst.opcode == Opcode::SBcnt0I32B32 { self.u32_op(IrOp::BitCount(na)) } else { self.u32_op(IrOp::FindILsb(na)) };
                self.write_operand(&inst.dst, r);
                if inst.opcode == Opcode::SBcnt0I32B32 {
                    self.scc = self.bool_u(IrOp::CmpNe(r, self.zero_u32));
                }
                Ok(())
            }
            Opcode::SFlbitI32 => {
                // V_FFBH_32 signed (Scalar.cpp:289, Integer.cpp:239-246)
                let a = self.read_u32(&inst.src0);
                let c31 = self.const_u32(31);
                let sign = self.u32_op(IrOp::AShr(a, c31));
                let bits = self.u32_op(IrOp::BitXor(a, sign));
                let rev = self.u32_op(IrOp::BitReverse(bits));
                let r = self.u32_op(IrOp::FindILsb(rev));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            // SHC7: the open bug-33 opcodes (reference Float.cpp:171-189, Convert.cpp:72-87,
            // Integer.cpp:273-288, :545-575)
            Opcode::VFrexpMantF32 => {
                let bits = self.read_u32(&inst.src0);
                let (c23, c8) = (self.const_u32(23), self.const_u32(8));
                let exponent = self.u32_op(IrOp::BitFieldExtractU { base: bits, offset: c23, count: c8 });
                let mm = self.const_u32(0x007f_ffff);
                let mantissa = self.u32_op(IrOp::BitAnd(bits, mm));
                let sm = self.const_u32(0x8000_0000);
                let sign = self.u32_op(IrOp::BitAnd(bits, sm));
                let half = self.const_u32(0x3f00_0000);
                let base = self.u32_op(IrOp::BitOr(sign, half));
                let normal = self.u32_op(IrOp::BitOr(base, mantissa));
                let msb = self.u32_op(IrOp::FindUMsb(mantissa));
                let shift = self.u32_op(IrOp::ISub(c23, msb));
                let sh = self.u32_op(IrOp::Shl(mantissa, shift));
                let fraction = self.u32_op(IrOp::BitAnd(sh, mm));
                let subnormal = self.u32_op(IrOp::BitOr(base, fraction));
                let zero = self.bool_u(IrOp::CmpEq(mantissa, self.zero_u32));
                let sub_or_zero = self.u32_op(IrOp::Select { cond: zero, if_true: bits, if_false: subnormal });
                let is_norm = self.bool_u(IrOp::CmpNe(exponent, self.zero_u32));
                let finite = self.u32_op(IrOp::Select { cond: is_norm, if_true: normal, if_false: sub_or_zero });
                let ff = self.const_u32(0xff);
                let special = self.bool_u(IrOp::CmpEq(exponent, ff));
                let r = self.u32_op(IrOp::Select { cond: special, if_true: bits, if_false: finite });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VFrexpExpI32F32 => {
                let bits = self.read_u32(&inst.src0);
                let (c23, c8) = (self.const_u32(23), self.const_u32(8));
                let exponent = self.u32_op(IrOp::BitFieldExtractU { base: bits, offset: c23, count: c8 });
                let mm = self.const_u32(0x007f_ffff);
                let mantissa = self.u32_op(IrOp::BitAnd(bits, mm));
                let c126 = self.const_u32(126);
                let normal = self.u32_op(IrOp::ISub(exponent, c126));
                let msb = self.u32_op(IrOp::FindUMsb(mantissa));
                let c148 = self.const_u32(148);
                let subnormal = self.u32_op(IrOp::ISub(msb, c148));
                let nz = self.bool_u(IrOp::CmpNe(mantissa, self.zero_u32));
                let denormal = self.u32_op(IrOp::Select { cond: nz, if_true: subnormal, if_false: self.zero_u32 });
                let is_norm = self.bool_u(IrOp::CmpNe(exponent, self.zero_u32));
                let fin = self.u32_op(IrOp::Select { cond: is_norm, if_true: normal, if_false: denormal });
                let ff = self.const_u32(0xff);
                let not_special = self.bool_u(IrOp::CmpNe(exponent, ff));
                let r = self.u32_op(IrOp::Select { cond: not_special, if_true: fin, if_false: self.zero_u32 });
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMadU64U32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let [c_lo, c_hi] = match inst.src2.kind {
                    OperandKind::Vgpr => [self.read_vgpr(inst.src2.reg), self.read_vgpr(inst.src2.reg + 1)],
                    _ => self.read_pair(&inst.src2),
                };
                let p_lo = self.u32_op(IrOp::IMul(a, b));
                let p_hi = self.u32_op(IrOp::IMulHiU32(a, b));
                // 64-bit add in words; the 32x32 product fits, so only the add carries
                let lo = self.u32_op(IrOp::IAdd(p_lo, c_lo));
                let c0 = self.bool_u(IrOp::CmpLtU(lo, p_lo));
                let one = self.const_u32(1);
                let c0u = self.u32_op(IrOp::Select { cond: c0, if_true: one, if_false: self.zero_u32 });
                let hi0 = self.u32_op(IrOp::IAdd(p_hi, c_hi));
                let hi = self.u32_op(IrOp::IAdd(hi0, c0u));
                // carry = result < product (ULessThan64)
                let hlt = self.bool_u(IrOp::CmpLtU(hi, p_hi));
                let heq = self.bool_u(IrOp::CmpEq(hi, p_hi));
                let llt = self.bool_u(IrOp::CmpLtU(lo, p_lo));
                let eq_lt = self.bool_u(IrOp::BoolAnd(heq, llt));
                let carry = self.bool_u(IrOp::BoolOr(hlt, eq_lt));
                self.write_operand(&inst.dst, lo);
                if inst.dst.kind == OperandKind::Vgpr {
                    self.set_vgpr(inst.dst.reg + 1, hi);
                }
                if !matches!(inst.dst2.kind, OperandKind::Null | OperandKind::Unknown) {
                    let dst2 = inst.dst2;
                    self.write_vector_mask(&dst2, carry);
                }
                Ok(())
            }
            Opcode::VPermB32 => {
                let high = self.read_u32(&inst.src0);
                let low = self.read_u32(&inst.src1);
                let selectors = self.read_u32(&inst.src2);
                let mut result = self.zero_u32;
                for i in 0..4u32 {
                    let (ci, c8) = (self.const_u32(i * 8), self.const_u32(8));
                    let sel = self.u32_op(IrOp::BitFieldExtractU { base: selectors, offset: ci, count: c8 });
                    let (c4, c3, c10, c1, c15, sh4, c12) =
                        (self.const_u32(4), self.const_u32(3), self.const_u32(10), self.const_u32(1), self.const_u32(15), self.const_u32(4), self.const_u32(12));
                    let lt4 = self.bool_u(IrOp::CmpLtU(sel, c4));
                    let src = self.u32_op(IrOp::Select { cond: lt4, if_true: low, if_false: high });
                    let s3 = self.u32_op(IrOp::BitAnd(sel, c3));
                    let off = self.u32_op(IrOp::Shl(s3, c3));
                    let byte = self.u32_op(IrOp::BitFieldExtractU { base: src, offset: off, count: c8 });
                    let lt10 = self.bool_u(IrOp::CmpLtU(sel, c10));
                    let ssrc = self.u32_op(IrOp::Select { cond: lt10, if_true: low, if_false: high });
                    let s1 = self.u32_op(IrOp::BitAnd(sel, c1));
                    let s1s = self.u32_op(IrOp::Shl(s1, sh4));
                    let soff = self.u32_op(IrOp::IAdd(s1s, c15));
                    let sign = self.u32_op(IrOp::BitFieldExtractS { base: ssrc, offset: soff, count: c1 });
                    let eq12 = self.bool_u(IrOp::CmpEq(sel, c12));
                    let ffc = self.const_u32(0xff);
                    let fill = self.u32_op(IrOp::Select { cond: eq12, if_true: self.zero_u32, if_false: ffc });
                    let lt12 = self.bool_u(IrOp::CmpLtU(sel, c12));
                    let rest = self.u32_op(IrOp::Select { cond: lt12, if_true: sign, if_false: fill });
                    let c8b = self.const_u32(8);
                    let lt8 = self.bool_u(IrOp::CmpLtU(sel, c8b));
                    let b = self.u32_op(IrOp::Select { cond: lt8, if_true: byte, if_false: rest });
                    result = if i == 0 {
                        b
                    } else {
                        self.u32_op(IrOp::BitFieldInsert { base: result, insert: b, offset: ci, count: c8 })
                    };
                }
                self.write_operand(&inst.dst, result);
                Ok(())
            }
            Opcode::VSadU32 => {
                // max - min + s2 (Integer.cpp:290-297)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let hi = self.u32_op(IrOp::UMax(a, b));
                let lo = self.u32_op(IrOp::UMin(a, b));
                let d = self.u32_op(IrOp::ISub(hi, lo));
                let r = self.u32_op(IrOp::IAdd(d, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMadI32I24 => {
                // sext24(s0) * sext24(s1) + s2 (Integer.cpp:256-271)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = self.read_u32(&inst.src2);
                let c24 = self.const_u32(24);
                let z = self.zero_u32;
                let ea = self.u32_op(IrOp::BitFieldExtractS { base: a, offset: z, count: c24 });
                let eb = self.u32_op(IrOp::BitFieldExtractS { base: b, offset: z, count: c24 });
                let p = self.u32_op(IrOp::IMul(ea, eb));
                let r = self.u32_op(IrOp::IAdd(p, c));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtPkI16I32 => {
                // signed saturation of both halves (Convert.cpp:126-150)
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let lo_c = self.const_u32(0xffff_8000);
                let hi_c = self.const_u32(0x7fff);
                let m = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let a1 = self.u32_op(IrOp::SMax(a, lo_c));
                let a2 = self.u32_op(IrOp::SMin(a1, hi_c));
                let b1 = self.u32_op(IrOp::SMax(b, lo_c));
                let b2 = self.u32_op(IrOp::SMin(b1, hi_c));
                let al = self.u32_op(IrOp::BitAnd(a2, m));
                let bh = self.u32_op(IrOp::Shl(b2, c16));
                let r = self.u32_op(IrOp::BitOr(al, bh));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::DsReadU8 | Opcode::DsReadI8 | Opcode::DsReadU16 | Opcode::DsReadI16 => {
                // the byte / aligned half of its dword, zero or sign extended (Memory.cpp:760-776)
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self.u32_op(IrOp::IAdd(addr, off));
                let word = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedLoad { byte_offset });
                let m3 = self.const_u32(3);
                let c3 = self.const_u32(3);
                let sub = self.u32_op(IrOp::BitAnd(byte_offset, m3));
                let sh = self.u32_op(IrOp::Shl(sub, c3));
                let width = self.const_u32(if matches!(inst.opcode, Opcode::DsReadU8 | Opcode::DsReadI8) { 8 } else { 16 });
                let z = self.zero_u32;
                let v = self.u32_op(IrOp::LShr(word, sh));
                let r = if matches!(inst.opcode, Opcode::DsReadI8 | Opcode::DsReadI16) {
                    self.u32_op(IrOp::BitFieldExtractS { base: v, offset: z, count: width })
                } else {
                    self.u32_op(IrOp::BitFieldExtractU { base: v, offset: z, count: width })
                };
                self.set_vgpr(inst.dst.reg, r);
                Ok(())
            }
            Opcode::DsWriteB8 | Opcode::DsWriteB8D16Hi => {
                // clear and set the byte with two atomics (see DS_WRITE_B16); the D16_HI form
                // takes the source register's high half (Memory.cpp:196-199)
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self.u32_op(IrOp::IAdd(addr, off));
                let raw = self.read_u32(&inst.src1);
                let c16 = self.const_u32(16);
                let value = if inst.opcode == Opcode::DsWriteB8D16Hi { self.u32_op(IrOp::LShr(raw, c16)) } else { raw };
                let mff = self.const_u32(0xff);
                let byte = self.u32_op(IrOp::BitAnd(value, mff));
                let m3 = self.const_u32(3);
                let c3 = self.const_u32(3);
                let sub = self.u32_op(IrOp::BitAnd(byte_offset, m3));
                let sh = self.u32_op(IrOp::Shl(sub, c3));
                let keep_bits = self.u32_op(IrOp::Shl(mff, sh));
                let keep = self.u32_op(IrOp::BitNot(keep_bits));
                let set = self.u32_op(IrOp::Shl(byte, sh));
                self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op: AtomicOp::And, value: keep, compare: None });
                self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op: AtomicOp::Or, value: set, compare: None });
                Ok(())
            }
            Opcode::DsWrxchgRtnB32 => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self.u32_op(IrOp::IAdd(addr, off));
                let value = self.read_u32(&inst.src1);
                let old = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::SharedAtomic { byte_offset, op: AtomicOp::Swap, value, compare: None });
                self.set_vgpr(inst.dst.reg, old);
                Ok(())
            }
            other => Err(SafeReason::UnsupportedOpcode {
                pc: inst.pc,
                opcode: format!("{other:?}"),
            }),
        }
    }

    /// The guest byte address of a MUBUF/MTBUF access within its buffer (reference
    /// ReadBufferAddress, Memory.cpp, and CalculateBufferAddress / BufferByteAddress,
    /// spirvEmitterMemory.cpp:72-133): `index * stride + offset + soffset + imm`, where the
    /// index is the first address VGPR with `idxen`, the offset the next one with `offen`.
    /// The decomposition is one IR op so the emitter applies the stride's swizzled and
    /// ADD_TID addressing of the specialization.
    fn compute_mubuf_byte_address(&mut self, inst: &Instruction, buf: psvi_shc_ir::BufferId) -> ValueId {
        let bb = self.cur_bb;
        let mut vreg = inst.src0.reg;
        let index = if inst.idxen {
            let i = self.read_vgpr(vreg);
            vreg += 1;
            Some(i)
        } else {
            None
        };
        let mut offset = self.const_u32(inst.offset);
        if inst.offen {
            let off = self.read_vgpr(vreg);
            offset = if inst.offset == 0 {
                off
            } else {
                self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(offset, off))
            };
        }
        let soffset = (inst.src2.kind != OperandKind::Null).then(|| self.read_u32(&inst.src2));
        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferAddress { buffer: buf, index, offset, soffset })
    }

    /// The dword offset of a MUBUF access: its byte address `>> 2` (the emitter recognises the
    /// shift and adds the binding prefix to the byte address).
    fn compute_mubuf_dword_offset(&mut self, inst: &Instruction, buf: psvi_shc_ir::BufferId) -> ValueId {
        let byte = self.compute_mubuf_byte_address(inst, buf);
        let two = self.const_u32(2);
        self.ir.emit(self.cur_bb, IrType::U32, Uniformity::Varying, IrOp::LShr(byte, two))
    }

    /// Writes an image load/sample/gather result to the destination VGPRs: the wide lane form
    /// component-per-dword, or — for D16 instructions — packed two 16-bit lanes per dword
    /// through [`IrOp::PackImageD16`] (ResultVector, spirvEmitterImage.cpp:228-282).
    #[allow(clippy::too_many_arguments)]
    fn write_image_result(&mut self, inst: &Instruction, img: psvi_shc_ir::ImageId, res: ValueId, gather: bool) {
        let bb = self.cur_bb;
        if inst.data_bits != 16 {
            let dmask = if gather { 0xf } else { inst.dmask };
            self.unpack_vec4_to_vgprs(inst.dst.reg, dmask, res);
            return;
        }
        let dmask = if gather { 0xf } else { inst.dmask };
        let packed = self.ir.emit(
            bb,
            IrType::Vec4U32,
            Uniformity::Varying,
            IrOp::PackImageD16 {
                source: res,
                image: img,
                dmask: dmask as u8,
                component_count: inst.data_components as u8,
            },
        );
        for i in 0..inst.data_dwords.max(1) {
            let x = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: packed, index: i as u8 });
            self.set_vgpr(inst.dst.reg + i, x);
        }
    }

    fn unpack_vec4_to_vgprs(&mut self, dst_base: u32, dmask: u32, vec: ValueId) {
        let bb = self.cur_bb;
        let mut reg_off = 0u32;
        for ch in 0..4u8 {
            if (dmask & (1 << ch)) != 0 {
                let elem = self.ir.emit(
                    bb,
                    IrType::F32,
                    Uniformity::Varying,
                    IrOp::ExtractElement {
                        composite: vec,
                        index: ch,
                    },
                );
                let bits = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    IrOp::BitcastF32ToU32(elem),
                );
                self.set_vgpr(dst_base + reg_off, bits);
                reg_off += 1;
            }
        }
    }
}


/// The origin and direction registers IMAGE_BVH8_INTERSECT_RAY rewrites for an instance node:
/// NSA addresses 3..=8 (spread by the decoder), else vaddr + 4..=9 (Memory.cpp:931-933).
fn bvh8_ray_registers(inst: &Instruction) -> [u32; 6] {
    std::array::from_fn(|i| if inst.image_nsa_dwords != 0 { inst.image_nsa_addr[3 + i] } else { inst.src0.reg + 4 + i as u32 })
}

/// Registers an instruction may write at its destination (an over-approximation used to find
/// the registers a loop body writes).
fn inst_dst_regs(inst: &Instruction) -> u32 {
    inst.data_dwords.clamp(2, 16)
}
