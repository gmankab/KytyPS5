// GPL-2.0-only. Control-flow graph construction and analysis.
// Ported from KytyPS5: src/graphics/shader/recompiler/frontend/cfg/ShaderCFG.{h,cpp}.

use psvi_shc_decode::{Opcode, Program, is_conditional_branch, is_direct_branch};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Branch condition on a CFG block terminator.
/// Ref: `ShaderCFG.h:L13-L24`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BranchCondition {
    #[default]
    Always,
    SccZero,
    SccNonZero,
    VccZero,
    VccNonZero,
    ExecZero,
    ExecNonZero,
    SubvectorLoopBegin,
    SubvectorLoopEnd,
}

/// CFG terminator kind.
/// Ref: `ShaderCFG.h:L33`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerminatorKind {
    Branch,
    ConditionalBranch,
    IndirectBranch,
    #[default]
    Return,
    Unsupported,
}

/// Block terminator metadata including structured merge/continue targets.
/// Ref: `ShaderCFG.h:L46-L61`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Terminator {
    pub kind: TerminatorKind,
    pub condition: BranchCondition,
    pub true_block: Option<u32>,
    pub false_block: Option<u32>,
    pub merge_block: Option<u32>,
    pub continue_block: Option<u32>,
    pub loop_header: bool,
}

/// One basic block in the guest shader CFG.
/// Ref: `ShaderCFG.h:L63-L75`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasicBlock {
    pub id: u32,
    pub start_pc: u32,
    pub end_pc: u32,
    pub inst_begin: usize,
    pub inst_end: usize,
    pub predecessors: Vec<u32>,
    pub successors: Vec<u32>,
    pub dominators: Vec<u32>,
    pub terminator: Terminator,
}

/// A back-edge `from -> to` in the CFG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BackEdge {
    pub from: u32,
    pub to: u32,
    pub natural: bool,
}

/// Natural loop identified by a dominating back-edge target (`header`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NaturalLoop {
    pub header: u32,
    pub latch: u32,
    pub body_blocks: Vec<u32>,
}

/// CFG build failure kind.
/// Ref: `ShaderCFG.h:L35-L44`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FailureKind {
    #[default]
    None,
    InvalidInput,
    InvalidBranchTarget,
    MissingFallthrough,
    IrreducibleControlFlow,
}

/// Guest shader control-flow graph.
/// Ref: `ShaderCFG.h:L95-L114`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Graph {
    pub blocks: Vec<BasicBlock>,
    pub back_edges: Vec<BackEdge>,
    pub natural_loops: Vec<NaturalLoop>,
    pub entry_block: u32,
    pub irreducible: bool,
    pub failure_kind: FailureKind,
    pub failure_block: Option<u32>,
    pub failure_reason: String,
}

impl Graph {
    pub fn find_block(&self, id: u32) -> Option<&BasicBlock> {
        self.blocks.get(id as usize)
    }

    pub fn find_block_by_pc(&self, pc: u32) -> Option<&BasicBlock> {
        self.blocks.iter().find(|b| b.start_pc == pc)
    }

    pub fn dominates(&self, dominator: u32, block: u32) -> bool {
        self.find_block(block)
            .is_some_and(|b| b.dominators.binary_search(&dominator).is_ok())
    }
}

const fn branch_condition(opcode: Opcode) -> BranchCondition {
    match opcode {
        Opcode::SCbranchScc0 => BranchCondition::SccZero,
        Opcode::SCbranchScc1 => BranchCondition::SccNonZero,
        Opcode::SCbranchVccz => BranchCondition::VccZero,
        Opcode::SCbranchVccnz => BranchCondition::VccNonZero,
        Opcode::SCbranchExecz => BranchCondition::ExecZero,
        Opcode::SCbranchExecnz => BranchCondition::ExecNonZero,
        Opcode::SSubvectorLoopBegin => BranchCondition::SubvectorLoopBegin,
        Opcode::SSubvectorLoopEnd => BranchCondition::SubvectorLoopEnd,
        _ => BranchCondition::Always,
    }
}

/// Builds a CFG with dominators, back-edges, natural loops, and structured merge hints
/// from a decoded guest [`Program`].
/// Ref: `ShaderCFG.cpp` (`BuildGraph`).
pub fn build_graph(program: &Program) -> Graph {
    let mut graph = Graph::default();
    if program.instructions.is_empty() {
        graph.failure_kind = FailureKind::InvalidInput;
        graph.failure_reason = "empty program".to_owned();
        return graph;
    }

    // Map PC -> instruction index.
    let mut pc_to_inst: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, inst) in program.instructions.iter().enumerate() {
        pc_to_inst.insert(inst.pc, i);
    }

    // Collect block leader instruction indices.
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    leaders.insert(0);

    for (i, inst) in program.instructions.iter().enumerate() {
        let is_term = is_direct_branch(inst.opcode)
            || matches!(
                inst.opcode,
                Opcode::SEndpgm | Opcode::SSetpcB64 | Opcode::SSwappcB64
            );
        if is_direct_branch(inst.opcode) {
            if let Some(&target_idx) = pc_to_inst.get(&inst.branch_target) {
                leaders.insert(target_idx);
            } else {
                graph.failure_kind = FailureKind::InvalidBranchTarget;
                graph.failure_reason = format!(
                    "branch at pc {:#x} targets invalid pc {:#x}",
                    inst.pc, inst.branch_target
                );
                return graph;
            }
        }
        if is_term && i + 1 < program.instructions.len() {
            leaders.insert(i + 1);
        }
    }

    let leader_vec: Vec<usize> = leaders.into_iter().collect();
    let mut inst_to_block: BTreeMap<usize, u32> = BTreeMap::new();
    for (block_idx, &inst_begin) in leader_vec.iter().enumerate() {
        inst_to_block.insert(inst_begin, block_idx as u32);
    }

    // Create basic blocks and wire edges.
    for (block_idx, &inst_begin) in leader_vec.iter().enumerate() {
        let inst_end = leader_vec
            .get(block_idx + 1)
            .copied()
            .unwrap_or(program.instructions.len());
        let first = &program.instructions[inst_begin];
        let last = &program.instructions[inst_end - 1];
        let fallthrough = leader_vec
            .get(block_idx + 1)
            .and_then(|next_i| inst_to_block.get(next_i).copied());

        let mut term = Terminator::default();
        let mut succs = Vec::new();

        if last.opcode == Opcode::SEndpgm {
            term.kind = TerminatorKind::Return;
        } else if last.opcode == Opcode::SBranch {
            let target_bb = inst_to_block[&pc_to_inst[&last.branch_target]];
            term.kind = TerminatorKind::Branch;
            term.condition = BranchCondition::Always;
            term.true_block = Some(target_bb);
            succs.push(target_bb);
        } else if is_conditional_branch(last.opcode) {
            let target_bb = inst_to_block[&pc_to_inst[&last.branch_target]];
            let Some(ft_bb) = fallthrough else {
                graph.failure_kind = FailureKind::MissingFallthrough;
                graph.failure_block = Some(block_idx as u32);
                graph.failure_reason =
                    format!("conditional branch at pc {:#x} has no fallthrough", last.pc);
                return graph;
            };
            term.kind = TerminatorKind::ConditionalBranch;
            term.condition = branch_condition(last.opcode);
            term.true_block = Some(target_bb);
            term.false_block = Some(ft_bb);
            succs.push(target_bb);
            if ft_bb != target_bb {
                succs.push(ft_bb);
            }
        } else if matches!(last.opcode, Opcode::SSetpcB64 | Opcode::SSwappcB64) {
            term.kind = TerminatorKind::IndirectBranch;
        } else if let Some(ft_bb) = fallthrough {
            term.kind = TerminatorKind::Branch;
            term.condition = BranchCondition::Always;
            term.true_block = Some(ft_bb);
            succs.push(ft_bb);
        } else {
            term.kind = TerminatorKind::Return;
        }

        graph.blocks.push(BasicBlock {
            id: block_idx as u32,
            start_pc: first.pc,
            end_pc: last.pc.wrapping_add(last.word_count * 4),
            inst_begin,
            inst_end,
            predecessors: Vec::new(),
            successors: succs,
            dominators: Vec::new(),
            terminator: term,
        });
    }

    // Populate predecessors.
    let n = graph.blocks.len();
    let mut preds = vec![Vec::<u32>::new(); n];
    for bb in &graph.blocks {
        for &s in &bb.successors {
            preds[s as usize].push(bb.id);
        }
    }
    for (i, p) in preds.into_iter().enumerate() {
        graph.blocks[i].predecessors = p;
    }

    compute_dominators(&mut graph);
    compute_loops_and_merges(&mut graph);
    graph
}

fn compute_dominators(graph: &mut Graph) {
    let n = graph.blocks.len();
    if n == 0 {
        return;
    }
    let all: Vec<u32> = (0..n as u32).collect();
    let mut doms: Vec<Vec<u32>> = vec![all; n];
    doms[0] = vec![0];

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let preds = &graph.blocks[b].predecessors;
            if preds.is_empty() {
                let single = vec![b as u32];
                if doms[b] != single {
                    doms[b] = single;
                    changed = true;
                }
                continue;
            }
            let mut inter = doms[preds[0] as usize].clone();
            for &p in &preds[1..] {
                let p_dom = &doms[p as usize];
                inter.retain(|x| p_dom.binary_search(x).is_ok());
            }
            if inter.binary_search(&(b as u32)).is_err() {
                inter.push(b as u32);
                inter.sort_unstable();
            }
            if doms[b] != inter {
                doms[b] = inter;
                changed = true;
            }
        }
    }

    for (i, d) in doms.into_iter().enumerate() {
        graph.blocks[i].dominators = d;
    }
}

fn compute_loops_and_merges(graph: &mut Graph) {
    let n = graph.blocks.len();
    // Identify back-edges (u -> v where v dominates u).
    for b in 0..n {
        let succs = graph.blocks[b].successors.clone();
        for s in succs {
            if graph.dominates(s, b as u32) {
                graph.back_edges.push(BackEdge {
                    from: b as u32,
                    to: s,
                    natural: true,
                });
                graph.blocks[s as usize].terminator.loop_header = true;
                graph.blocks[s as usize].terminator.continue_block = Some(b as u32);

                // Collect natural loop body by reverse DFS from latch `b` to header `s`.
                let mut body = BTreeSet::new();
                body.insert(s);
                body.insert(b as u32);
                let mut work = vec![b as u32];
                while let Some(cur) = work.pop() {
                    if cur == s {
                        continue;
                    }
                    for &p in &graph.blocks[cur as usize].predecessors {
                        if body.insert(p) {
                            work.push(p);
                        }
                    }
                }
                graph.natural_loops.push(NaturalLoop {
                    header: s,
                    latch: b as u32,
                    body_blocks: body.into_iter().collect(),
                });
            }
        }
    }

    // Compute simple post-dominator merge targets for conditional branches (used by SPIR-V
    // OpSelectionMerge).
    let mut postdoms: Vec<Vec<u32>> = vec![(0..n as u32).collect(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let succs = &graph.blocks[b].successors;
            if succs.is_empty() {
                let single = vec![b as u32];
                if postdoms[b] != single {
                    postdoms[b] = single;
                    changed = true;
                }
                continue;
            }
            let mut inter = postdoms[succs[0] as usize].clone();
            for &s in &succs[1..] {
                let s_pd = &postdoms[s as usize];
                inter.retain(|x| s_pd.binary_search(x).is_ok());
            }
            if inter.binary_search(&(b as u32)).is_err() {
                inter.push(b as u32);
                inter.sort_unstable();
            }
            if postdoms[b] != inter {
                postdoms[b] = inter;
                changed = true;
            }
        }
    }

    for b in 0..n {
        if graph.blocks[b].terminator.kind == TerminatorKind::ConditionalBranch {
            // Immediate post-dominator: strict post-dominator with largest postdom set (closest).
            let ipdom = postdoms[b]
                .iter()
                .copied()
                .filter(|&cand| cand != b as u32)
                .max_by_key(|&cand| postdoms[cand as usize].len());
            graph.blocks[b].terminator.merge_block = ipdom;
        }
    }
}
