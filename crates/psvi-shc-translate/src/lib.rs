//! RDNA2/GCN guest shader translator to typed SSA IR (`psvi-shc-translate`).
//!
//! GPL-2.0-only. Ported conceptually from KytyPS5:
//! `src/graphics/shader/recompiler/frontend/translate/`.
//!
//! Pure crate (`#![forbid(unsafe_code)]`), no Vulkan, no host dependencies.

#![forbid(unsafe_code)]

use psvi_shc_decode::{Instruction, Opcode, Operand, OperandKind, Program, image_sample_flag};
use psvi_shc_ir::{
    AccessFlags, AtomicOp, BlockId, BranchCondition, ComputeMeta, DeviceAddressAccess, FailureKind,
    IrOp, IrProgram, IrTerminator, IrType, ResourceSource, SafeReason, Stage, TerminatorKind,
    Uniformity, ValueId, build_graph, optimize, ExprOp, Graph, structurize,
};
use std::collections::{BTreeSet, HashMap};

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
}

#[derive(Clone, Copy)]
enum PhiTarget {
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
    /// Route variables and captured branch conditions of the structured graph (Bool).
    goto_vars: HashMap<u32, ValueId>,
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

    let mut t = Translator {
        cfg: config,
        ir,
        cur_bb: entry,
        sgpr: HashMap::new(),
        vgpr: HashMap::new(),
        srt_origin: HashMap::new(),
        scc: true_val,
        vcc: true_val,
        exec: true_val,
        m0: zero_u32,
        zero_u32,
        true_val,
        goto_vars: HashMap::new(),
    };

    t.init_stage_inputs();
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
            t.translate_inst(inst)?;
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
                    };
                    incoming.push((BlockId(pred), val));
                }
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
    if config.run_optimizations {
        optimize(&mut ir);
    }
    Ok((ir, fin))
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
    }

    fn init_stage_inputs(&mut self) {
        let bb = self.cur_bb;
        for i in 0..self.cfg.user_data_count.min(32) {
            let v = self
                .ir
                .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(i));
            self.sgpr.insert(i, v);
            self.srt_origin.insert(i, SrtOrigin::UserData(i));
        }
        match self.cfg.stage {
            Stage::Compute => {
                let wg_base = self.cfg.user_data_count;
                for axis in 0..3u8 {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Uniform,
                        IrOp::GetWorkgroupId(axis),
                    );
                    self.sgpr.insert(wg_base + u32::from(axis), v);
                }
                for axis in 0..3u8 {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Varying,
                        IrOp::GetLocalInvocationId(axis),
                    );
                    self.vgpr.insert(u32::from(axis), v);
                }
            }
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
            BranchCondition::VccNonZero => self.vcc,
            BranchCondition::VccZero => self.ir.emit(
                self.cur_bb,
                IrType::Bool,
                Uniformity::Uniform,
                IrOp::BoolNot(self.vcc),
            ),
            BranchCondition::ExecNonZero | BranchCondition::SubvectorLoopBegin => self.exec,
            BranchCondition::ExecZero | BranchCondition::SubvectorLoopEnd => self.ir.emit(
                self.cur_bb,
                IrType::Bool,
                Uniformity::Uniform,
                IrOp::BoolNot(self.exec),
            ),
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

    /// A mask operand as this lane's Boolean (reference `ReadMask`, Translate.cpp:625-653): a
    /// register holding a per-lane Boolean (a compare result) is used as is; a register pair or
    /// constant holding mask words is tested at this lane's bit.
    fn read_mask(&mut self, op: &Operand) -> ValueId {
        match op.kind {
            OperandKind::ExecLo | OperandKind::ExecHi => self.exec,
            OperandKind::VccLo | OperandKind::VccHi => self.vcc,
            OperandKind::Scc => self.scc,
            OperandKind::Sgpr => {
                let lo = self.read_sgpr(op.reg);
                if self.ir.value_type(lo) == Some(IrType::Bool) {
                    return lo;
                }
                let hi = if self.cfg.wave_size == 64 { self.read_sgpr(op.reg + 1) } else { self.zero_u32 };
                let hi = if self.ir.value_type(hi) == Some(IrType::Bool) {
                    let ones = self.const_u32(u32::MAX);
                    self.emit_u32(IrOp::Select { cond: hi, if_true: ones, if_false: self.zero_u32 })
                } else {
                    hi
                };
                self.thread_bit(lo, hi)
            }
            OperandKind::LiteralConstant | OperandKind::IntegerInlineConstant | OperandKind::FloatInlineConstant => {
                let lo = self.const_u32(op.value);
                // 64-bit reads sign-extend negative inline integers
                let hi_v = if op.kind == OperandKind::IntegerInlineConstant && (op.value as i32) < 0 { u32::MAX } else { 0 };
                let hi = self.const_u32(hi_v);
                self.thread_bit(lo, hi)
            }
            _ => {
                let v = self.read_u32(op);
                self.emit_bool(IrOp::CmpNe(v, self.zero_u32))
            }
        }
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
        self.write_operand(dst, active);
    }

    /// V_CMPX: EXEC &= result.
    fn write_cmpx(&mut self, value: ValueId) {
        self.exec = self.emit_bool(IrOp::BoolAnd(self.exec, value));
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
        if reg < self.cfg.user_data_count {
            self.ir.resources.record_user_data(reg);
        }
        *self.sgpr.entry(reg).or_insert(self.zero_u32)
    }

    fn read_vgpr(&mut self, reg: u32) -> ValueId {
        *self.vgpr.entry(reg).or_insert(self.zero_u32)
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

        match dst.kind {
            OperandKind::Sgpr => {
                self.sgpr.insert(dst.reg, final_val);
                self.srt_origin.remove(&dst.reg);
            }
            OperandKind::Vgpr => {
                self.vgpr.insert(dst.reg, final_val);
            }
            OperandKind::M0 => self.m0 = final_val,
            OperandKind::VccLo | OperandKind::VccHi => self.vcc = final_val,
            OperandKind::ExecLo | OperandKind::ExecHi => self.exec = final_val,
            OperandKind::Scc => self.scc = final_val,
            OperandKind::Null | OperandKind::Unknown => {}
            _ => {}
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
            OperandKind::VccLo | OperandKind::VccHi => {
                let all_ones = self.const_u32(u32::MAX);
                self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.vcc,
                        if_true: all_ones,
                        if_false: self.zero_u32,
                    },
                )
            }
            OperandKind::ExecLo | OperandKind::ExecHi => {
                let all_ones = self.const_u32(u32::MAX);
                self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::Select {
                        cond: self.exec,
                        if_true: all_ones,
                        if_false: self.zero_u32,
                    },
                )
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

    fn apply_dpp(&mut self, val: ValueId, op: &Operand) -> ValueId {
        let bb = self.cur_bb;
        self.ir.resources.uses_subgroup_ops = true;
        let lane = self.ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::GetSubgroupLocalInvocationId,
        );
        let ctrl = op.dpp_ctrl;
        let src_lane = if op.dpp8 {
            // DPP8: 8x 3-bit lane indices within each 8-lane group
            let mask7 = self.const_u32(7);
            let not7 = self.const_u32(!7u32);
            let three = self.const_u32(3);
            let ctrl_v = self.const_u32(ctrl);
            let base = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, not7));
            let idx = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, mask7));
            let shift = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(idx, three));
            let shifted = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(ctrl_v, shift));
            let sel = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(shifted, mask7));
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(base, sel))
        } else if ctrl <= 0x0ff {
            // Quad permute: 4x 2-bit lane indices within each 4-lane quad
            let mask3 = self.const_u32(3);
            let not3 = self.const_u32(!3u32);
            let one = self.const_u32(1);
            let ctrl_v = self.const_u32(ctrl);
            let base = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, not3));
            let q = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, mask3));
            let shift = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(q, one));
            let shifted = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(ctrl_v, shift));
            let sel = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(shifted, mask3));
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(base, sel))
        } else if (0x101..=0x10f).contains(&ctrl) {
            let d = self.const_u32(ctrl - 0x100);
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(lane, d))
        } else if (0x111..=0x11f).contains(&ctrl) {
            let d = self.const_u32(ctrl - 0x110);
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(lane, d))
        } else if ctrl == 0x130 {
            let one = self.const_u32(1);
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(lane, one))
        } else if ctrl == 0x138 {
            let one = self.const_u32(1);
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(lane, one))
        } else if ctrl == 0x140 {
            let mask15 = self.const_u32(15);
            let not15 = self.const_u32(!15u32);
            let base = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, not15));
            let idx = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, mask15));
            let rev = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(mask15, idx));
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(base, rev))
        } else if ctrl == 0x141 {
            let mask7 = self.const_u32(7);
            let not7 = self.const_u32(!7u32);
            let base = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, not7));
            let idx = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(lane, mask7));
            let rev = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(mask7, idx));
            self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(base, rev))
        } else if ctrl == 0x142 {
            self.const_u32(15)
        } else if ctrl == 0x143 {
            self.const_u32(31)
        } else {
            lane
        };
        self.ir.emit(
            bb,
            IrType::U32,
            Uniformity::Varying,
            IrOp::SubgroupShuffle(val, src_lane),
        )
    }

    fn read_pk_f16(&mut self, op: &Operand) -> (ValueId, ValueId) {
        let bb = self.cur_bb;
        let raw = self.read_u32(op);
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
        let raw = self.read_u32(op);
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
        if dst.omod != 0 {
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

    fn const_u32(&mut self, v: u32) -> ValueId {
        self.ir
            .emit(self.cur_bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(v))
    }

    fn resolve_resource_source(&mut self, base_sgpr: u32, dwords: u32) -> ResourceSource {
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
                if base_sgpr + i < self.cfg.user_data_count {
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
        let bb = self.cur_bb;
        match inst.opcode {
            // No-ops, waits, control-flow handled at CFG terminator
            Opcode::SNop
            | Opcode::VNop
            | Opcode::SWaitcnt
            | Opcode::SWaitcntVscnt
            | Opcode::SWaitcntDepctr
            | Opcode::SSleep
            | Opcode::SSetprio
            | Opcode::SInstPrefetch
            | Opcode::SSendmsg
            | Opcode::SClause
            | Opcode::SDcacheInv
            | Opcode::BufferGl0Inv
            | Opcode::BufferGl1Inv
            | Opcode::SEndpgm
            | Opcode::SBranch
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
            // S_GETPC_B64 / S_SETREG_B32
            Opcode::SGetpcB64 => {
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
            // V_MOVRELS_B32 / V_MOVRELD_B32: dynamic VGPR indexing via M0 (bounded 16-reg window)
            Opcode::VMovrelsB32 => {
                let m0 = self.m0;
                let base_reg = inst.src0.reg;
                let mut acc = self.read_vgpr(base_reg);
                for offset in 1..16u32 {
                    if let Some(&cand) = self.vgpr.get(&(base_reg + offset)) {
                        let c_off = self.const_u32(offset);
                        let is_match =
                            self.ir
                                .emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(m0, c_off));
                        acc = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::Select {
                                cond: is_match,
                                if_true: cand,
                                if_false: acc,
                            },
                        );
                    }
                }
                self.write_operand(&inst.dst, acc);
                Ok(())
            }
            Opcode::VMovreldB32 => {
                let m0 = self.m0;
                let val = self.read_u32(&inst.src0);
                let base_reg = inst.dst.reg;
                for offset in 0..16u32 {
                    if offset == 0 || self.vgpr.contains_key(&(base_reg + offset)) {
                        let old = self.read_vgpr(base_reg + offset);
                        let c_off = self.const_u32(offset);
                        let is_match =
                            self.ir
                                .emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(m0, c_off));
                        let updated = self.ir.emit(
                            bb,
                            IrType::U32,
                            Uniformity::Varying,
                            IrOp::Select {
                                cond: is_match,
                                if_true: val,
                                if_false: old,
                            },
                        );
                        self.vgpr.insert(base_reg + offset, updated);
                    }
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
                let ra = self.read_u32(&inst.src0);
                let rb = self.read_u32(&inst.src1);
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
                        let rc = self.read_u32(&inst.src2);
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
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(old_lo, res))
                } else {
                    self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(res, f0))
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
                let sum = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FAdd(a, half));
                let fl = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFloor(sum));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToI32(fl));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtPkU8F32 => {
                let f = self.read_f32(&inst.src0);
                let byte_idx = self.read_u32(&inst.src1);
                let old = self.read_u32(&inst.src2);
                let u = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::F32ToU32(f));
                let three = self.const_u32(3);
                let eight = self.const_u32(8);
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(byte_idx, three));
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
                let inv = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(c32, sh));
                let p1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(lo, sh));
                let p2 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hi, inv));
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
                let exp_f = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::I32ToF32(exp_i));
                let p2 = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FExp2(exp_f));
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMul(a, p2));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VFfbhI32 | Opcode::SFlbitI32B64 => {
                let a = self.read_u32(&inst.src0);
                let msb = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::FindUMsb(a));
                let c31 = self.const_u32(31);
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(c31, msb));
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
                let raw = self.read_u32(&inst.src0);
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
            Opcode::VSubNcI16 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let m16 = self.const_u32(0xffff);
                let diff = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(a, b));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(diff, m16));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VLshrrevB64 => {
                let sh_raw = self.read_u32(&inst.src0);
                let lo = self.read_u32(&inst.src1);
                let hi = if inst.src1.kind == OperandKind::Vgpr {
                    self.read_vgpr(inst.src1.reg + 1)
                } else {
                    self.zero_u32
                };
                let m31 = self.const_u32(31);
                let c32 = self.const_u32(32);
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(sh_raw, m31));
                let inv = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(c32, sh));
                let p1 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(lo, sh));
                let p2 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(hi, inv));
                let res_lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(p1, p2));
                let res_hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(hi, sh));
                self.write_operand(&inst.dst, res_lo);
                if inst.dst.kind == OperandKind::Vgpr {
                    self.vgpr.insert(inst.dst.reg + 1, res_hi);
                }
                Ok(())
            }
            Opcode::DsBpermuteB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let addr = self.read_u32(&inst.src0);
                let val = self.read_u32(&inst.src1);
                let two = self.const_u32(2);
                let lane = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(addr, two));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::SubgroupShuffle(val, lane));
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
            Opcode::BufferAtomicSwapX2
            | Opcode::BufferAtomicOrX2
            | Opcode::BufferAtomicFmin
            | Opcode::BufferAtomicFmax => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::ATOMIC,
                    false,
                    false,
                );
                let off = self.compute_mubuf_dword_offset(inst);
                let val = self.read_vgpr(inst.dst.reg);
                let op = match inst.opcode {
                    Opcode::BufferAtomicOrX2 => AtomicOp::Or,
                    Opcode::BufferAtomicFmin => AtomicOp::UMin,
                    Opcode::BufferAtomicFmax => AtomicOp::UMax,
                    _ => AtomicOp::Swap,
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
                    self.vgpr.insert(inst.dst.reg, old);
                }
                Ok(())
            }
            // V_PACK_B32_F16 / V_MUL_LO_U16 / BUFFER_LOAD/STORE_FORMAT_D16_*
            Opcode::VPackB32F16 => {
                let ra = self.read_u32(&inst.src0);
                let rb = self.read_u32(&inst.src1);
                let m16 = self.const_u32(0xffff);
                let c16 = self.const_u32(16);
                let lo = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(ra, m16));
                let hi = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(rb, c16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitOr(lo, hi));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulLoU16 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let m16 = self.const_u32(0xffff);
                let a16 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(a, m16));
                let b16 = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(b, m16));
                let p = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a16, b16));
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(p, m16));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::BufferLoadFormatD16X
            | Opcode::BufferLoadFormatD16HiX
            | Opcode::BufferLoadFormatD16Xy
            | Opcode::BufferLoadFormatD16Xyz
            | Opcode::BufferLoadFormatD16Xyzw => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::READ,
                    false,
                    true,
                );
                let base_off = self.compute_mubuf_dword_offset(inst);
                let dwords = inst.data_dwords.max(1);
                for i in 0..dwords {
                    let off = if i == 0 {
                        base_off
                    } else {
                        let ic = self.const_u32(i);
                        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_off, ic))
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
                    self.vgpr.insert(inst.dst.reg + i, v);
                }
                Ok(())
            }
            Opcode::BufferStoreFormatD16X
            | Opcode::BufferStoreFormatD16HiX
            | Opcode::BufferStoreFormatD16Xy
            | Opcode::BufferStoreFormatD16Xyz
            | Opcode::BufferStoreFormatD16Xyzw => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::WRITE,
                    false,
                    true,
                );
                let off = self.compute_mubuf_dword_offset(inst);
                let dwords = inst.data_dwords.max(1);
                let mut vals = Vec::with_capacity(dwords as usize);
                for i in 0..dwords {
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
            Opcode::VMin3F16 | Opcode::VMax3F16 | Opcode::VMed3F16 => {
                let ra = self.read_u32(&inst.src0);
                let rb = self.read_u32(&inst.src1);
                let rc = self.read_u32(&inst.src2);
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
            // 64-bit / 16-bit vector compares (VCmp*U64, VCmpx*U64, VCmpx*I16/U16)
            Opcode::VCmpEqU64
            | Opcode::VCmpNeU64
            | Opcode::VCmpLtU64
            | Opcode::VCmpxEqU64
            | Opcode::VCmpxNeU64
            | Opcode::VCmpxLtU64
            | Opcode::VCmpxLeU64
            | Opcode::VCmpxGtU64
            | Opcode::VCmpxGeU64
            | Opcode::VCmpxFU64
            | Opcode::VCmpxTU64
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
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let op = match inst.opcode {
                    Opcode::VCmpEqU64 | Opcode::VCmpxEqU64 | Opcode::VCmpxEqI16 | Opcode::VCmpxEqU16 => IrOp::CmpEq(a, b),
                    Opcode::VCmpNeU64 | Opcode::VCmpxNeU64 | Opcode::VCmpxNeI16 | Opcode::VCmpxNeU16 => IrOp::CmpNe(a, b),
                    Opcode::VCmpLtU64 | Opcode::VCmpxLtU64 | Opcode::VCmpxLtU16 => IrOp::CmpLtU(a, b),
                    Opcode::VCmpxLeU64 | Opcode::VCmpxLeU16 => IrOp::CmpLeU(a, b),
                    Opcode::VCmpxGtU64 | Opcode::VCmpxGtU16 => IrOp::CmpGtU(a, b),
                    Opcode::VCmpxGeU64 | Opcode::VCmpxGeU16 => IrOp::CmpGeU(a, b),
                    Opcode::VCmpxLtI16 => IrOp::CmpLtS(a, b),
                    Opcode::VCmpxLeI16 => IrOp::CmpLeS(a, b),
                    Opcode::VCmpxGtI16 => IrOp::CmpGtS(a, b),
                    _ => IrOp::CmpGeS(a, b),
                };
                let c = self.ir.emit(bb, IrType::Bool, Uniformity::Varying, op);
                if matches!(inst.opcode, Opcode::VCmpEqU64 | Opcode::VCmpNeU64 | Opcode::VCmpLtU64) {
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
                let off = self.compute_mubuf_dword_offset(inst);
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
                    self.vgpr.insert(inst.dst.reg, old);
                }
                Ok(())
            }
            Opcode::DsCmpstRtnB32 | Opcode::DsCmpstRtnB64 | Opcode::DsMinF32 | Opcode::DsMaxF32 => {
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
                        op: match inst.opcode {
                            Opcode::DsMinF32 => AtomicOp::UMin,
                            Opcode::DsMaxF32 => AtomicOp::UMax,
                            _ => AtomicOp::CmpSwap,
                        },
                        value: v1,
                        compare: if matches!(inst.opcode, Opcode::DsMinF32 | Opcode::DsMaxF32) {
                            None
                        } else {
                            Some(v0)
                        },
                    },
                );
                if matches!(inst.opcode, Opcode::DsCmpstRtnB32 | Opcode::DsCmpstRtnB64) {
                    self.write_operand(&inst.dst, old);
                }
                Ok(())
            }
            Opcode::DsWriteB16 | Opcode::DsWriteB16D16Hi => {
                self.ir.resources.uses_shared_memory = true;
                let addr = self.read_u32(&inst.src0);
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(addr, off));
                let value = self.read_u32(&inst.src1);
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::SharedStore { byte_offset, value },
                );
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
                );
                let coords = self.read_mimg_coords(inst, 2);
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
                    Opcode::ImageAtomicUmin | Opcode::ImageAtomicFmin => AtomicOp::UMin,
                    Opcode::ImageAtomicSmax => AtomicOp::SMax,
                    Opcode::ImageAtomicUmax | Opcode::ImageAtomicFmax => AtomicOp::UMax,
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
                    self.vgpr.insert(inst.dst.reg, old);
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
            // Sub-dword MUBUF loads (BufferLoadUshort/Sshort/Ubyte/Sbyte)
            Opcode::BufferLoadUbyte
            | Opcode::BufferLoadUbyteD16
            | Opcode::BufferLoadUbyteD16Hi
            | Opcode::BufferLoadSbyte
            | Opcode::BufferLoadSbyteD16
            | Opcode::BufferLoadSbyteD16Hi
            | Opcode::BufferLoadUshort
            | Opcode::BufferLoadSshort => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::READ,
                    false,
                    false,
                );
                let off = self.compute_mubuf_dword_offset(inst);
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
                let width = if matches!(inst.opcode, Opcode::BufferLoadUshort | Opcode::BufferLoadSshort) {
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
                let zero = self.zero_u32;
                let cnt = self.const_u32(width);
                let val = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Varying,
                    if signed {
                        IrOp::BitFieldExtractS {
                            base: raw,
                            offset: zero,
                            count: cnt,
                        }
                    } else {
                        IrOp::BitFieldExtractU {
                            base: raw,
                            offset: zero,
                            count: cnt,
                        }
                    },
                );
                self.vgpr.insert(inst.dst.reg, val);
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
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, self.zero_u32);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                Ok(())
            }
            // V_WRITELANE_B32 / V_READLANE_B32 / V_PERMLANE16_B32 / V_PERMLANEX16_B32
            Opcode::VWritelaneB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                let target_lane = self.read_u32(&inst.src1);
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
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VReadlaneB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let val = self.read_u32(&inst.src0);
                let lane = self.read_u32(&inst.src1);
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::SubgroupShuffle(val, lane),
                );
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
                let one = self.const_u32(1);
                let sh = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(one, lane));
                let low_mask = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ISub(sh, one));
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
            Opcode::SBfeU64 | Opcode::SBfeI64 => {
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
                let lo = self.read_u32(&inst.src0);
                let hi = if inst.src0.kind == OperandKind::Sgpr {
                    self.read_sgpr(inst.src0.reg + 1)
                } else {
                    self.zero_u32
                };
                let shift_raw = self.read_u32(&inst.src1);
                let mask31 = self.const_u32(31);
                let sh = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(shift_raw, mask31));
                let c32 = self.const_u32(32);
                let inv_sh = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ISub(c32, sh));
                let (res_lo, res_hi) = match inst.opcode {
                    Opcode::SLshlB64 => {
                        let new_lo = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(lo, sh));
                        let hi_part = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(hi, sh));
                        let carry = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(lo, inv_sh));
                        let new_hi = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(hi_part, carry));
                        (new_lo, new_hi)
                    }
                    Opcode::SLshrB64 => {
                        let lo_part = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(lo, sh));
                        let carry = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(hi, inv_sh));
                        let new_lo = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(lo_part, carry));
                        let new_hi = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(hi, sh));
                        (new_lo, new_hi)
                    }
                    _ => {
                        let lo_part = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::LShr(lo, sh));
                        let carry = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::Shl(hi, inv_sh));
                        let new_lo = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(lo_part, carry));
                        let new_hi = self
                            .ir
                            .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::AShr(hi, sh));
                        (new_lo, new_hi)
                    }
                };
                self.write_operand(&inst.dst, res_lo);
                if inst.dst.kind == OperandKind::Sgpr {
                    self.sgpr.insert(inst.dst.reg + 1, res_hi);
                    self.srt_origin.remove(&(inst.dst.reg + 1));
                }
                let or_all = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitOr(res_lo, res_hi));
                self.scc = self.ir.emit(
                    bb,
                    IrType::Bool,
                    Uniformity::Uniform,
                    IrOp::CmpNe(or_all, self.zero_u32),
                );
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
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::FindUMsb(a));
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
                let count = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Uniform, IrOp::BitAnd(shifted, m7f));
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
                Ok(())
            }
            Opcode::SLshlB32 | Opcode::SLshrB32 | Opcode::SAshrI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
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
                let r = self.ir.emit(bb, IrType::U32, Uniformity::Uniform, op);
                self.write_operand(&inst.dst, r);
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
                let v = self.read_u32(&inst.src0);
                self.write_operand(&inst.dst, v);
                Ok(())
            }
            Opcode::VReadfirstlaneB32 => {
                self.ir.resources.uses_subgroup_ops = true;
                let a = self.read_u32(&inst.src0);
                let r = self.ir.emit(
                    bb,
                    IrType::U32,
                    Uniformity::Uniform,
                    IrOp::SubgroupReadFirstLane(a),
                );
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VCndmaskB32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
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
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMul(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulHiU32 | Opcode::VMulHiU32U24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IMulHiU32(a, b));
                self.write_operand(&inst.dst, r);
                Ok(())
            }
            Opcode::VMulHiI32 | Opcode::VMulHiI32I24 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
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
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::FindUMsb(a));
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
                        let lo = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(a, b));
                        let hi = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(a, b));
                        let m = self
                            .ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMin(hi, c));
                        self.ir
                            .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FMax(lo, m))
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
                let a = self.read_u32(&inst.src0);
                let r = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Varying, IrOp::UnpackHalf2x16Lo(a));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VCvtF16F32 => {
                let a = self.read_f32(&inst.src0);
                let fz = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Uniform, IrOp::ConstF32(0));
                let r = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(a, fz));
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
                let packed =
                    self.ir
                        .emit(bb, IrType::U32, Uniformity::Varying, IrOp::PackHalf2x16(r0, r1));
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
                let base = self.read_u32(&inst.src0);
                let offset = self.read_u32(&inst.src1);
                let count = self.read_u32(&inst.src2);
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
                let r = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a, b, c));
                self.write_f32(&inst.dst, r);
                Ok(())
            }
            Opcode::VFmacF32 | Opcode::VMacF32 => {
                let a = self.read_f32(&inst.src0);
                let b = self.read_f32(&inst.src1);
                let c = self.read_f32(&inst.dst);
                let r = self
                    .ir
                    .emit(bb, IrType::F32, Uniformity::Varying, IrOp::FFma(a, b, c));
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
                let op = match inst.opcode {
                    Opcode::VRcpF32 | Opcode::VRcpIflagF32 => IrOp::FRcp(a),
                    Opcode::VSqrtF32 => IrOp::FSqrt(a),
                    Opcode::VRsqF32 => IrOp::FRsq(a),
                    Opcode::VExpF32 => IrOp::FExp2(a),
                    Opcode::VLogF32 => IrOp::FLog2(a),
                    Opcode::VSinF32 => IrOp::FSin(a),
                    Opcode::VCosF32 => IrOp::FCos(a),
                    Opcode::VFloorF32 => IrOp::FFloor(a),
                    Opcode::VCeilF32 => IrOp::FCeil(a),
                    Opcode::VTruncF32 => IrOp::FTrunc(a),
                    Opcode::VRndneF32 => IrOp::FRoundEven(a),
                    _ => IrOp::FFract(a),
                };
                let r = self.ir.emit(bb, IrType::F32, Uniformity::Varying, op);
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
                    let ra = self.read_u32(&inst.src0);
                    let rb = self.read_u32(&inst.src1);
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
                            Opcode::VCmpLtF32
                            | Opcode::VCmpLtF16
                            | Opcode::VCmpNgeF32
                            | Opcode::VCmpNgeF16
                            | Opcode::VCmpxLtF32
                            | Opcode::VCmpxLtF16
                            | Opcode::VCmpxNgeF32
                            | Opcode::VCmpxNgeF16 => IrOp::FCmpLt(a, b),
                            Opcode::VCmpEqF32
                            | Opcode::VCmpEqF16
                            | Opcode::VCmpNlgF32
                            | Opcode::VCmpNlgF16
                            | Opcode::VCmpxEqF32
                            | Opcode::VCmpxEqF16
                            | Opcode::VCmpxNlgF32
                            | Opcode::VCmpxNlgF16 => IrOp::FCmpEq(a, b),
                            Opcode::VCmpLeF32
                            | Opcode::VCmpLeF16
                            | Opcode::VCmpNgtF32
                            | Opcode::VCmpNgtF16
                            | Opcode::VCmpxLeF32
                            | Opcode::VCmpxLeF16
                            | Opcode::VCmpxNgtF32
                            | Opcode::VCmpxNgtF16 => IrOp::FCmpLe(a, b),
                            Opcode::VCmpGtF32
                            | Opcode::VCmpGtF16
                            | Opcode::VCmpNleF32
                            | Opcode::VCmpNleF16
                            | Opcode::VCmpxGtF32
                            | Opcode::VCmpxGtF16
                            | Opcode::VCmpxNleF32
                            | Opcode::VCmpxNleF16 => IrOp::FCmpGt(a, b),
                            Opcode::VCmpGeF32
                            | Opcode::VCmpGeF16
                            | Opcode::VCmpNltF32
                            | Opcode::VCmpNltF16
                            | Opcode::VCmpxGeF32
                            | Opcode::VCmpxGeF16
                            | Opcode::VCmpxNltF32
                            | Opcode::VCmpxNltF16 => IrOp::FCmpGe(a, b),
                            Opcode::VCmpOF32 | Opcode::VCmpOF16 | Opcode::VCmpxOF32 | Opcode::VCmpxOF16 => {
                                IrOp::FCmpEq(a, a)
                            }
                            Opcode::VCmpUF32 | Opcode::VCmpUF16 | Opcode::VCmpxUF32 | Opcode::VCmpxUF16 => {
                                IrOp::FCmpNe(a, a)
                            }
                            _ => IrOp::FCmpNe(a, b),
                        };
                        self.ir.emit(bb, IrType::Bool, Uniformity::Varying, op)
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
                let raw = self.read_u32(&inst.src0);
                let bits = if half {
                    let m = self.const_u32(0xffff);
                    self.emit_u32(IrOp::BitAnd(raw, m))
                } else {
                    raw
                };
                let mask = self.read_u32(&inst.src1);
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
            | Opcode::VCmpxFU32
            | Opcode::VCmpxTU32
            | Opcode::VCmpxLtI32
            | Opcode::VCmpxEqI32
            | Opcode::VCmpxLeI32
            | Opcode::VCmpxGtI32
            | Opcode::VCmpxGeI32
            | Opcode::VCmpxNeI32
            | Opcode::VCmpxFI32
            | Opcode::VCmpxTI32 => {
                let a = self.read_u32(&inst.src0);
                let b = self.read_u32(&inst.src1);
                let c = match inst.opcode {
                    Opcode::VCmpxFU32 | Opcode::VCmpxFI32 => {
                        self.ir.emit(bb, IrType::Bool, Uniformity::Uniform, IrOp::ConstBool(false))
                    }
                    Opcode::VCmpxTU32 | Opcode::VCmpxTI32 => self.true_val,
                    _ => {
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
                    }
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
                let dyn_off = if inst.src1.kind == OperandKind::Null {
                    None
                } else {
                    let s = self.read_u32(&inst.src1);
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
                            unchecked_bounds: true,
                        },
                    );
                    if inst.dst.kind == OperandKind::Sgpr {
                        self.sgpr.insert(inst.dst.reg + i as u32, val);
                        self.srt_origin.remove(&(inst.dst.reg + i as u32));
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
                let new_origin = match self.srt_origin.get(&base_sgpr).cloned() {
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
                let lo = self.read_sgpr(base_sgpr);
                let hi = self.read_sgpr(base_sgpr + 1);
                for i in 0..inst.data_dwords {
                    let v = self.ir.emit(
                        bb,
                        IrType::U32,
                        Uniformity::Uniform,
                        IrOp::DeviceAddrLoad {
                            addr_lo: lo,
                            addr_hi: hi,
                            byte_offset: (inst.offset + i * 4) as i32,
                            count: 1,
                        },
                    );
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
                let base_off = self.compute_mubuf_dword_offset(inst);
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
                    self.vgpr.insert(inst.dst.reg + i, v);
                }
                Ok(())
            }
            Opcode::BufferStoreDword
            | Opcode::BufferStoreDwordx2
            | Opcode::BufferStoreDwordx3
            | Opcode::BufferStoreDwordx4
            | Opcode::BufferStoreFormatX
            | Opcode::BufferStoreFormatXy
            | Opcode::BufferStoreFormatXyz
            | Opcode::BufferStoreFormatXyzw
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
                let off = self.compute_mubuf_dword_offset(inst);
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
            | Opcode::BufferAtomicXor => {
                let source = self.resolve_resource_source(inst.src1.reg, 4);
                let buf = self.ir.resources.get_or_insert_buffer(
                    source,
                    AccessFlags::ATOMIC,
                    false,
                    false,
                );
                let off = self.compute_mubuf_dword_offset(inst);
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
                    self.vgpr.insert(inst.dst.reg, old);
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
                let lo = self.read_u32(&inst.src0);
                let hi = self.read_u32(&inst.src1);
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
                    self.vgpr.insert(inst.dst.reg + i, v);
                }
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
                let lo = self.read_u32(&inst.src0);
                let hi = self.read_u32(&inst.src1);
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
            | Opcode::DsXorRtnB32 => {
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
                    self.vgpr.insert(inst.dst.reg + i, v);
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
                let scale = match inst.opcode {
                    Opcode::DsRead2B32 => 4u32,
                    Opcode::DsRead2B64 => 8u32,
                    Opcode::DsRead2St64B32 => 256u32,
                    _ => 512u32,
                };
                let off0 = (inst.offset & 0xff) * scale;
                let off1 = ((inst.offset >> 8) & 0xff) * scale;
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
                        self.vgpr
                            .insert(inst.dst.reg + slot as u32 * dwords_each + i, v);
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
                let scale = match inst.opcode {
                    Opcode::DsWrite2B32 => 4u32,
                    Opcode::DsWrite2B64 => 8u32,
                    Opcode::DsWrite2St64B32 => 256u32,
                    _ => 512u32,
                };
                let off0 = (inst.offset & 0xff) * scale;
                let off1 = ((inst.offset >> 8) & 0xff) * scale;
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
                let off = self.const_u32(inst.offset);
                let byte_offset = self
                    .ir
                    .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(lane_bytes, off));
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
                );
                let coords = self.read_mimg_coords(inst, 2);
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageLoad {
                        image: img,
                        coords,
                        lod: None,
                    },
                );
                self.unpack_vec4_to_vgprs(inst.dst.reg, inst.dmask, res);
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
                );
                let coords = self.read_mimg_coords(inst, 2);
                let mut values = Vec::new();
                for i in 0..inst.data_dwords {
                    values.push(self.read_vgpr(inst.dst.reg + i));
                }
                self.ir.emit(
                    bb,
                    IrType::Void,
                    Uniformity::Varying,
                    IrOp::ImageStore {
                        image: img,
                        coords,
                        lod: None,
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
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, is_cmp);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let coords = self.read_mimg_coords(inst, 2);
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageSample {
                        image: img,
                        sampler: samp,
                        coords,
                        lod: None,
                        bias: None,
                        dref: None,
                    },
                );
                self.unpack_vec4_to_vgprs(inst.dst.reg, inst.dmask, res);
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
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, is_cmp);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let coords = self.read_mimg_coords(inst, 2);
                let component = inst.dmask.trailing_zeros().min(3) as u8;
                let dref = if is_cmp {
                    Some(self.read_vgpr(inst.src0.reg))
                } else {
                    None
                };
                let res = self.ir.emit(
                    bb,
                    IrType::Vec4F32,
                    Uniformity::Varying,
                    IrOp::ImageGather4 {
                        image: img,
                        sampler: samp,
                        coords,
                        component,
                        dref,
                    },
                );
                self.unpack_vec4_to_vgprs(inst.dst.reg, 0xf, res);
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
                        self.vgpr.insert(inst.dst.reg + reg_off, elem);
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
                );
                let samp = self.ir.resources.get_or_insert_sampler(samp_src, false);
                if !self.ir.resources.sampled_pairs.contains(&(img, samp)) {
                    self.ir.resources.sampled_pairs.push((img, samp));
                }
                let coords = self.read_mimg_coords(inst, 2);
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
                        self.vgpr.insert(inst.dst.reg + reg_off, bits);
                        reg_off += 1;
                    }
                }
                Ok(())
            }
            Opcode::ImageBvhIntersectRay | Opcode::ImageBvh8IntersectRay => {
                self.ir.resources.device_address_access = self
                    .ir
                    .resources
                    .device_address_access
                    .merge(DeviceAddressAccess::ReadOnly);
                let base_v = inst.src0.reg;
                let node_ptr_lo = self.read_vgpr(base_v);
                let node_ptr_hi = self.read_vgpr(base_v + 1);
                let ray_extent = self.read_vgpr(base_v + 2);
                let ray_origin = [
                    self.read_vgpr(base_v + 3),
                    self.read_vgpr(base_v + 4),
                    self.read_vgpr(base_v + 5),
                ];
                let ray_dir = [
                    self.read_vgpr(base_v + 6),
                    self.read_vgpr(base_v + 7),
                    self.read_vgpr(base_v + 8),
                ];
                let ray_inv_dir = [
                    self.read_vgpr(base_v + 9),
                    self.read_vgpr(base_v + 10),
                    self.read_vgpr(base_v + 11),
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
                        is_bvh8: inst.opcode == Opcode::ImageBvh8IntersectRay,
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
                    self.vgpr.insert(inst.dst.reg + u32::from(ch), elem);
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

            other => Err(SafeReason::UnsupportedOpcode {
                pc: inst.pc,
                opcode: format!("{other:?}"),
            }),
        }
    }

    fn compute_mubuf_dword_offset(&mut self, inst: &Instruction) -> ValueId {
        let bb = self.cur_bb;
        let mut byte_off = self.const_u32(inst.offset);
        if inst.offen || inst.idxen {
            let v = self.read_u32(&inst.src0);
            byte_off = self
                .ir
                .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(byte_off, v));
        }
        if inst.src2.kind != OperandKind::Null {
            let s = self.read_u32(&inst.src2);
            byte_off = self
                .ir
                .emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(byte_off, s));
        }
        let two = self.const_u32(2);
        self.ir
            .emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(byte_off, two))
    }

    fn read_mimg_coords(&mut self, inst: &Instruction, count: u32) -> Vec<ValueId> {
        let mut coords = Vec::with_capacity(count as usize);
        for i in 0..count {
            let reg = if inst.image_nsa_dwords > 0 && i > 0 {
                inst.image_nsa_addr[(i - 1) as usize]
            } else {
                inst.src0.reg + i
            };
            coords.push(self.read_vgpr(reg));
        }
        coords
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
                self.vgpr.insert(dst_base + reg_off, bits);
                reg_off += 1;
            }
        }
    }
}
