// GPL-2.0-only. Goto-eliminating structurizer.
//
// Port of the reference translator's `GotoStructurizer` (KytyPS5
// src/graphics/shader/recompiler/frontend/cfg/ShaderCFG.cpp:972-1460, `Structurize` :1708-1715,
// analyses :584-922). The native CFG is turned into a statement tree of labels, code, gotos,
// selections, loops, breaks, returns and route-variable assignments; every goto is eliminated by
// the outward-movement, inward-movement and lifting transformations; the tree is then emitted as a
// new graph whose selections and loops carry their merge and continue blocks, so that a structured
// SPIR-V emitter can declare OpSelectionMerge / OpLoopMerge directly. Every Code node keeps exactly
// one guest block; only Boolean route values cross construct boundaries.
//
// The tree is an arena (`Vec<Node>`) with child vectors instead of the reference's linked lists;
// positions are looked up when needed, so each operation is O(siblings).

use crate::cfg::{BasicBlock, BranchCondition, Graph, TerminatorKind};
use serde::{Deserialize, Serialize};

/// Operator of a route/branch condition expression (reference `ConditionExpression::Op`,
/// ShaderCFG.h:27-32).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExprOp {
    /// `lhs != 0`
    Constant,
    /// the Boolean variable `lhs` (route variable, or a captured native branch condition)
    Variable,
    /// the native branch condition `native` of the guest block, evaluated where it is assigned
    Native,
    /// `!expr[lhs]`
    Not,
    /// `expr[lhs] || expr[rhs]`
    Or,
}

/// One condition expression of a structured graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConditionExpression {
    pub op: ExprOp,
    pub lhs: u32,
    pub rhs: u32,
    pub native: BranchCondition,
}

/// `variable = expression`, evaluated at the end of a structured block (after its instructions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Assignment {
    pub variable: u32,
    pub expression: u32,
}

const NONE: usize = usize::MAX;
const FALSE: u32 = 0;
const TRUE: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Root,
    Code,
    Label,
    Goto,
    If,
    Loop,
    Break,
    Return,
    Set,
}

#[derive(Clone, Debug)]
struct Node {
    kind: Kind,
    parent: usize,
    target: usize,
    children: Vec<usize>,
    condition: u32,
    id: u32,
}

/// Structured block under construction.
#[derive(Clone, Debug, Default)]
struct SBlock {
    start_pc: u32,
    end_pc: u32,
    inst_begin: usize,
    inst_end: usize,
    assignments: Vec<Assignment>,
    kind: TerminatorKind,
    true_block: Option<u32>,
    false_block: Option<u32>,
    merge_block: Option<u32>,
    continue_block: Option<u32>,
    loop_header: bool,
    expression: Option<u32>,
    successors: Vec<u32>,
}

struct Structurizer<'a> {
    source: &'a Graph,
    nodes: Vec<Node>,
    root: usize,
    gotos: Vec<usize>,
    route_expressions: Vec<u32>,
    expressions: Vec<ConditionExpression>,
    blocks: Vec<SBlock>,
    order: Vec<u32>,
    failure: Option<&'static str>,
}

impl<'a> Structurizer<'a> {
    // ShaderCFG.cpp:993-1060
    fn new(source: &'a Graph, reachable: &[bool]) -> Self {
        let c = |v: u32| ConditionExpression { op: ExprOp::Constant, lhs: v, rhs: u32::MAX, native: BranchCondition::Always };
        let mut s = Self {
            source,
            nodes: Vec::new(),
            root: 0,
            gotos: Vec::new(),
            route_expressions: Vec::new(),
            expressions: vec![c(0), c(1)],
            blocks: Vec::new(),
            order: Vec::new(),
            failure: None,
        };
        s.root = s.new_node(Kind::Root);
        let mut labels: Vec<usize> = Vec::with_capacity(source.blocks.len());
        for block in &source.blocks {
            let label = s.new_node(Kind::Label);
            s.nodes[label].id = block.id;
            if reachable[block.id as usize] {
                let end = s.nodes[s.root].children.len();
                s.insert_at(s.root, end, label);
            }
            labels.push(label);
        }
        // Give every natural loop one backedge before eliminating gotos (ShaderCFG.cpp:1004-1027).
        struct Continue {
            header: u32,
            after: u32,
            body_size: usize,
            label: usize,
        }
        let mut continues: Vec<Continue> = Vec::new();
        for lp in &source.natural_loops {
            if continues.iter().any(|v| v.header == lp.header)
                || source.natural_loops.iter().filter(|l| l.header == lp.header).count() < 2
            {
                continue;
            }
            let mut body: Vec<u32> = Vec::new();
            for m in source.natural_loops.iter().filter(|m| m.header == lp.header) {
                body.extend_from_slice(&m.body_blocks);
            }
            body.sort_unstable();
            body.dedup();
            let label = s.new_node(Kind::Label);
            s.nodes[label].id = labels.len() as u32;
            labels.push(label);
            continues.push(Continue { header: lp.header, after: *body.last().unwrap_or(&lp.header), body_size: body.len(), label });
        }
        continues.sort_by(|a, b| if a.after != b.after { a.after.cmp(&b.after) } else { a.body_size.cmp(&b.body_size) });
        s.route_expressions = vec![u32::MAX; labels.len()];
        for block in &source.blocks {
            if !reachable[block.id as usize] {
                continue;
            }
            let label = labels[block.id as usize];
            let mut end = s.position(label) + 1;
            let code = s.new_node(Kind::Code);
            s.nodes[code].id = block.id;
            s.insert_at(s.root, end, code);
            end += 1;
            let add_goto = |s: &mut Self, end: &mut usize, condition: u32, target: u32| {
                let node = s.new_node(Kind::Goto);
                s.nodes[node].condition = condition;
                s.nodes[node].target = labels[target as usize];
                for v in &continues {
                    if v.header == target && source.dominates(target, block.id) {
                        s.nodes[node].target = v.label;
                    }
                }
                s.insert_at(s.root, *end, node);
                *end += 1;
                s.gotos.push(node);
            };
            let term = &block.terminator;
            match term.kind {
                TerminatorKind::ConditionalBranch => {
                    // Capture at the semantic block, before movement can pass an SCC/EXEC write.
                    let var = s.capture_variable(block.id);
                    let condition = s.expression(ExprOp::Variable, var, u32::MAX);
                    add_goto(&mut s, &mut end, condition, term.true_block.unwrap_or(block.id));
                    add_goto(&mut s, &mut end, TRUE, term.false_block.unwrap_or(block.id));
                }
                TerminatorKind::Branch => add_goto(&mut s, &mut end, TRUE, term.true_block.unwrap_or(block.id)),
                TerminatorKind::Return => {
                    let r = s.new_node(Kind::Return);
                    s.insert_at(s.root, end, r);
                    end += 1;
                }
                _ => s.fail("indirect control flow requires dispatcher lowering"),
            }
            for v in &continues {
                if v.after != block.id {
                    continue;
                }
                s.insert_at(s.root, end, v.label);
                end += 1;
                let repeat = s.new_node(Kind::Goto);
                s.nodes[repeat].target = labels[v.header as usize];
                s.insert_at(s.root, end, repeat);
                end += 1;
                s.gotos.push(repeat);
            }
        }
        s
    }

    fn fail(&mut self, reason: &'static str) {
        if self.failure.is_none() {
            self.failure = Some(reason);
        }
    }

    fn capture_variable(&self, block: u32) -> u32 {
        self.route_expressions.len() as u32 + block
    }

    fn new_node(&mut self, kind: Kind) -> usize {
        self.nodes.push(Node { kind, parent: NONE, target: NONE, children: Vec::new(), condition: TRUE, id: u32::MAX });
        self.nodes.len() - 1
    }

    fn insert_at(&mut self, parent: usize, index: usize, node: usize) {
        self.nodes[node].parent = parent;
        let ch = &mut self.nodes[parent].children;
        let index = index.min(ch.len());
        ch.insert(index, node);
    }

    fn insert(&mut self, parent: usize, index: usize, kind: Kind) -> usize {
        let n = self.new_node(kind);
        self.insert_at(parent, index, n);
        n
    }

    fn position(&self, node: usize) -> usize {
        let p = self.nodes[node].parent;
        if p == NONE {
            return 0;
        }
        self.nodes[p].children.iter().position(|&c| c == node).unwrap_or(0)
    }

    fn erase(&mut self, node: usize) {
        let p = self.nodes[node].parent;
        if p != NONE {
            let i = self.position(node);
            self.nodes[p].children.remove(i);
        }
    }

    /// Moves children `[from, to)` of `parent` to the end of `into` (and adopts them).
    fn splice(&mut self, into: usize, parent: usize, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let moved: Vec<usize> = self.nodes[parent].children.drain(from..to).collect();
        for &m in &moved {
            self.nodes[m].parent = into;
        }
        self.nodes[into].children.extend(moved);
    }

    // ShaderCFG.cpp:1112-1127
    fn expression(&mut self, op: ExprOp, lhs: u32, rhs: u32) -> u32 {
        if op == ExprOp::Not {
            let inner = self.expressions[lhs as usize];
            if inner.op == ExprOp::Constant {
                return if inner.lhs != 0 { FALSE } else { TRUE };
            }
            if inner.op == ExprOp::Not {
                return inner.lhs;
            }
        }
        if op == ExprOp::Or {
            if lhs == TRUE || rhs == TRUE {
                return TRUE;
            }
            if lhs == FALSE || lhs == rhs {
                return rhs;
            }
            if rhs == FALSE {
                return lhs;
            }
        }
        self.expressions.push(ConditionExpression { op, lhs, rhs, native: BranchCondition::Always });
        (self.expressions.len() - 1) as u32
    }

    // ShaderCFG.cpp:1128-1138
    fn route_variable(&mut self, label: usize) -> u32 {
        let id = self.nodes[label].id as usize;
        if self.route_expressions[id] == u32::MAX {
            let e = self.expression(ExprOp::Variable, id as u32, u32::MAX);
            self.route_expressions[id] = e;
            // SSA initializes route variables to false; clear them again on each label visit.
            let parent = self.nodes[label].parent;
            let at = self.position(label) + 1;
            let reset = self.insert(parent, at, Kind::Set);
            self.nodes[reset].id = id as u32;
            self.nodes[reset].condition = FALSE;
        }
        self.route_expressions[id]
    }

    fn depth(&self, mut node: usize) -> usize {
        let mut d = 0;
        while self.nodes[node].parent != NONE {
            node = self.nodes[node].parent;
            d += 1;
        }
        d
    }

    fn related(&self, mut a: usize, mut b: usize) -> bool {
        let mut ad = self.depth(a);
        let mut bd = self.depth(b);
        while ad > bd {
            a = self.nodes[a].parent;
            ad -= 1;
        }
        while bd > ad {
            b = self.nodes[b].parent;
            bd -= 1;
        }
        self.nodes[a].parent == self.nodes[b].parent
    }

    /// `b` is at or after `a` among `a`'s siblings.
    fn ordered(&self, a: usize, b: usize) -> bool {
        let p = self.nodes[a].parent;
        if p == NONE {
            return false;
        }
        let pos = self.position(a);
        self.nodes[p].children[pos..].contains(&b)
    }

    fn sibling(&self, uncle: usize, mut nephew: usize) -> usize {
        while self.nodes[nephew].parent != self.nodes[uncle].parent && self.nodes[nephew].parent != NONE {
            nephew = self.nodes[nephew].parent;
        }
        nephew
    }

    fn set_before(&mut self, node: usize, id: u32, expression: u32) {
        let p = self.nodes[node].parent;
        let at = self.position(node);
        let set = self.insert(p, at, Kind::Set);
        self.nodes[set].id = id;
        self.nodes[set].condition = expression;
    }

    fn goto_after(&mut self, construct: usize, label: usize, condition: u32) -> usize {
        let p = self.nodes[construct].parent;
        let at = self.position(construct) + 1;
        let node = self.insert(p, at, Kind::Goto);
        self.nodes[node].target = label;
        self.nodes[node].condition = condition;
        node
    }

    // ShaderCFG.cpp:1181-1201
    fn outward(&mut self, node: usize) -> usize {
        let parent = self.nodes[node].parent;
        let target = self.nodes[node].target;
        let variable = self.route_variable(target);
        let (tid, cond) = (self.nodes[target].id, self.nodes[node].condition);
        self.set_before(node, tid, cond);
        match self.nodes[parent].kind {
            Kind::If => {
                let at = self.position(node);
                let rest = self.insert(parent, at, Kind::If);
                self.nodes[rest].condition = self.expression(ExprOp::Not, variable, u32::MAX);
                let from = self.position(node) + 1;
                let to = self.nodes[parent].children.len();
                self.splice(rest, parent, from, to);
            }
            Kind::Loop => {
                let at = self.position(node);
                let stop = self.insert(parent, at, Kind::Break);
                self.nodes[stop].condition = variable;
            }
            _ => {
                self.fail("goto has no enclosing selection or loop");
                return node;
            }
        }
        self.erase(node);
        self.goto_after(parent, target, variable)
    }

    // ShaderCFG.cpp:1202-1224
    fn inward(&mut self, node: usize) -> usize {
        let parent = self.nodes[node].parent;
        let target = self.nodes[node].target;
        let nested = self.sibling(node, target);
        let variable = self.route_variable(target);
        let (tid, cond) = (self.nodes[target].id, self.nodes[node].condition);
        self.set_before(node, tid, cond);
        let at = self.position(node);
        let rest = self.insert(parent, at, Kind::If);
        self.nodes[rest].condition = self.expression(ExprOp::Not, variable, u32::MAX);
        let from = self.position(node) + 1;
        let to = self.position(nested);
        self.splice(rest, parent, from, to);
        self.erase(node);
        match self.nodes[nested].kind {
            Kind::If => {
                let nc = self.nodes[nested].condition;
                self.nodes[nested].condition = self.expression(ExprOp::Or, variable, nc);
            }
            Kind::Loop => {}
            _ => {
                self.fail("goto target has no enclosing construct");
                return node;
            }
        }
        let moved = self.insert(nested, 0, Kind::Goto);
        self.nodes[moved].target = target;
        self.nodes[moved].condition = variable;
        moved
    }

    // ShaderCFG.cpp:1225-1246
    fn lift(&mut self, node: usize) -> usize {
        let parent = self.nodes[node].parent;
        let target = self.nodes[node].target;
        let nested = self.sibling(node, target);
        let variable = self.route_variable(target);
        let at = self.position(node);
        let lp = self.insert(parent, at, Kind::Loop);
        self.nodes[lp].condition = variable;
        let from = self.position(nested);
        let to = self.position(lp);
        self.splice(lp, parent, from, to);
        if self.nodes[lp].children.iter().any(|&c| self.nodes[c].kind == Kind::Break) {
            self.fail("goto lifting would capture an enclosing loop exit");
            return node;
        }
        let moved = self.insert(lp, 0, Kind::Goto);
        self.nodes[moved].target = target;
        self.nodes[moved].condition = variable;
        let end = self.nodes[lp].children.len();
        let set = self.insert(lp, end, Kind::Set);
        self.nodes[set].id = self.nodes[target].id;
        self.nodes[set].condition = self.nodes[node].condition;
        self.erase(node);
        moved
    }

    // ShaderCFG.cpp:1247-1279
    fn eliminate(&mut self, mut node: usize) {
        let target = self.nodes[node].target;
        let mut guard = 0usize;
        while self.nodes[node].parent != self.nodes[target].parent && self.failure.is_none() {
            guard += 1;
            if guard > 1_000_000 {
                self.fail("goto elimination did not converge");
                return;
            }
            if !self.related(node, target) || self.depth(node) > self.depth(target) {
                node = self.outward(node);
            } else if self.ordered(self.sibling(node, target), node) {
                node = self.lift(node);
            } else {
                node = self.inward(node);
            }
        }
        if self.failure.is_some() {
            return;
        }
        let parent = self.nodes[node].parent;
        let pos = self.position(node);
        if self.nodes[parent].children.get(pos + 1) == Some(&target) {
            self.erase(node);
            return;
        }
        let cond = self.nodes[node].condition;
        if self.ordered(node, target) {
            let selection = self.insert(parent, pos, Kind::If);
            self.nodes[selection].condition = self.expression(ExprOp::Not, cond, u32::MAX);
            let from = self.position(node) + 1;
            let to = self.position(target);
            self.splice(selection, parent, from, to);
        } else {
            let lp = self.insert(parent, pos, Kind::Loop);
            self.nodes[lp].condition = cond;
            let from = self.position(target);
            let to = self.position(lp);
            self.splice(lp, parent, from, to);
        }
        self.erase(node);
    }

    fn allocate(&mut self) -> u32 {
        self.blocks.push(SBlock::default());
        (self.blocks.len() - 1) as u32
    }

    fn place(&mut self, b: u32) {
        self.order.push(b);
    }

    fn branch(&mut self, from: u32, to: u32) {
        if from == u32::MAX {
            return;
        }
        let b = &mut self.blocks[from as usize];
        if to == u32::MAX {
            b.kind = TerminatorKind::Return;
            b.true_block = None;
            b.successors.clear();
        } else {
            b.kind = TerminatorKind::Branch;
            b.true_block = Some(to);
            b.successors = vec![to];
        }
    }

    fn conditional(&mut self, block: u32, condition: u32, yes: u32, no: u32, merge: Option<u32>) {
        let b = &mut self.blocks[block as usize];
        b.kind = TerminatorKind::ConditionalBranch;
        b.expression = Some(condition);
        b.true_block = Some(yes);
        b.false_block = Some(no);
        b.merge_block = merge;
        b.successors = vec![yes, no];
    }

    fn advance(&mut self, current: u32) -> u32 {
        let next = self.allocate();
        self.branch(current, next);
        self.place(next);
        next
    }

    fn refers_to(&self, expression: u32, variable: u32) -> bool {
        let v = self.expressions[expression as usize];
        match v.op {
            ExprOp::Variable => v.lhs == variable,
            ExprOp::Not => self.refers_to(v.lhs, variable),
            ExprOp::Or => self.refers_to(v.lhs, variable) || self.refers_to(v.rhs, variable),
            _ => false,
        }
    }

    fn modifies(&self, node: usize, expression: u32) -> bool {
        let n = &self.nodes[node];
        if n.kind == Kind::Set && self.refers_to(expression, n.id) {
            return true;
        }
        if n.kind == Kind::Code
            && self.source.blocks[n.id as usize].terminator.kind == TerminatorKind::ConditionalBranch
            && self.refers_to(expression, self.capture_variable(n.id))
        {
            return true;
        }
        n.children.iter().any(|&c| self.modifies(c, expression))
    }

    fn complements(&self, first: u32, second: u32) -> bool {
        let a = self.expressions[first as usize];
        let b = self.expressions[second as usize];
        (a.op == ExprOp::Not && a.lhs == second) || (b.op == ExprOp::Not && b.lhs == first)
    }

    // ShaderCFG.cpp:1338-1450
    fn visit(&mut self, parent: usize, mut current: u32, break_block: u32) -> u32 {
        let children = self.nodes[parent].children.clone();
        let mut i = 0;
        while i < children.len() {
            let node = children[i];
            let kind = self.nodes[node].kind;
            if kind == Kind::Label {
                i += 1;
                continue;
            }
            if current == u32::MAX {
                current = self.allocate();
                self.place(current);
            }
            match kind {
                Kind::Code => {
                    let src: &BasicBlock = &self.source.blocks[self.nodes[node].id as usize];
                    let prev = &self.blocks[current as usize];
                    let captures_native =
                        prev.assignments.iter().any(|a| self.expressions[a.expression as usize].op == ExprOp::Native);
                    if captures_native || (prev.inst_begin != prev.inst_end && prev.inst_end != src.inst_begin) {
                        current = self.advance(current);
                    }
                    let (sp, ep, ib, ie, term) =
                        (src.start_pc, src.end_pc, src.inst_begin, src.inst_end, src.terminator.clone());
                    let sid = src.id;
                    let b = &mut self.blocks[current as usize];
                    if b.inst_begin == b.inst_end {
                        b.start_pc = sp;
                        b.inst_begin = ib;
                    }
                    b.end_pc = ep;
                    b.inst_end = ie;
                    if term.kind == TerminatorKind::ConditionalBranch {
                        let var = self.capture_variable(sid);
                        self.expressions.push(ConditionExpression {
                            op: ExprOp::Native,
                            lhs: 0,
                            rhs: u32::MAX,
                            native: term.condition,
                        });
                        let e = (self.expressions.len() - 1) as u32;
                        self.blocks[current as usize].assignments.push(Assignment { variable: var, expression: e });
                    }
                }
                Kind::Set => {
                    let (id, c) = (self.nodes[node].id, self.nodes[node].condition);
                    self.blocks[current as usize].assignments.push(Assignment { variable: id, expression: c });
                }
                Kind::If => {
                    let cond = self.nodes[node].condition;
                    if cond == FALSE || self.nodes[node].children.is_empty() {
                    } else if cond == TRUE {
                        current = self.visit(node, current, break_block);
                    } else {
                        let mut next = i + 1;
                        while next < children.len() && self.nodes[children[next]].kind == Kind::Label {
                            next += 1;
                        }
                        let other = children.get(next).copied();
                        let paired = other.is_some_and(|o| {
                            self.nodes[o].kind == Kind::If
                                && self.complements(cond, self.nodes[o].condition)
                                && !self.modifies(node, cond)
                        });
                        let body = self.allocate();
                        let merge = self.allocate();
                        let alternative = if paired { self.allocate() } else { merge };
                        self.conditional(current, cond, body, alternative, Some(merge));
                        self.place(body);
                        let end = self.visit(node, body, break_block);
                        self.branch(end, merge);
                        if paired {
                            self.place(alternative);
                            let o = other.unwrap_or(node);
                            let end = self.visit(o, alternative, break_block);
                            self.branch(end, merge);
                            i = next;
                        }
                        self.place(merge);
                        current = merge;
                    }
                }
                Kind::Loop => {
                    let prev = &self.blocks[current as usize];
                    let empty = prev.inst_begin == prev.inst_end && prev.assignments.is_empty();
                    let header = if empty { current } else { self.advance(current) };
                    let body = self.allocate();
                    let merge = self.allocate();
                    self.branch(header, body);
                    self.place(body);
                    let mut repeat = self.visit(node, body, merge);
                    // A construct merge belongs to the loop body, not its continue construct.
                    if repeat == u32::MAX || self.blocks.iter().any(|b| b.merge_block == Some(repeat)) {
                        repeat = self.advance(repeat);
                    }
                    let h = &mut self.blocks[header as usize];
                    h.loop_header = true;
                    h.merge_block = Some(merge);
                    h.continue_block = Some(repeat);
                    let cond = self.nodes[node].condition;
                    if cond <= TRUE {
                        self.branch(repeat, if cond == TRUE { header } else { merge });
                    } else {
                        self.conditional(repeat, cond, header, merge, None);
                    }
                    self.place(merge);
                    current = merge;
                }
                Kind::Break => {
                    if break_block == u32::MAX {
                        self.fail("break outside a loop");
                        return u32::MAX;
                    }
                    let cond = self.nodes[node].condition;
                    if cond == FALSE {
                    } else if cond == TRUE {
                        self.branch(current, break_block);
                        current = u32::MAX;
                    } else {
                        let next = self.allocate();
                        self.conditional(current, cond, break_block, next, None);
                        self.place(next);
                        current = next;
                    }
                }
                Kind::Return => {
                    self.branch(current, u32::MAX);
                    current = u32::MAX;
                }
                _ => {
                    self.fail("uneliminated control-flow statement");
                    return u32::MAX;
                }
            }
            if self.failure.is_some() {
                return u32::MAX;
            }
            i += 1;
        }
        current
    }

    // ShaderCFG.cpp:1062-1090
    fn run(mut self) -> Result<Graph, &'static str> {
        let gotos = std::mem::take(&mut self.gotos);
        for &g in gotos.iter().rev() {
            if self.failure.is_some() {
                break;
            }
            self.eliminate(g);
        }
        if let Some(f) = self.failure {
            return Err(f);
        }
        let entry = self.allocate();
        self.place(entry);
        let root = self.root;
        let end = self.visit(root, entry, u32::MAX);
        self.branch(end, u32::MAX);
        if let Some(f) = self.failure {
            return Err(f);
        }
        // ApplyBlockOrder (ShaderCFG.cpp:903-922): ids become placement positions.
        let mut id_map = vec![u32::MAX; self.blocks.len()];
        for (i, &b) in self.order.iter().enumerate() {
            id_map[b as usize] = i as u32;
        }
        let remap = |x: Option<u32>| x.and_then(|v| id_map.get(v as usize).copied()).filter(|&v| v != u32::MAX);
        let mut g = Graph { expressions: self.expressions, ..Graph::default() };
        for (i, &b) in self.order.iter().enumerate() {
            let s = &self.blocks[b as usize];
            let mut succ: Vec<u32> = s.successors.iter().filter_map(|&x| remap(Some(x))).collect();
            succ.sort_unstable();
            succ.dedup();
            let mut bb = BasicBlock {
                id: i as u32,
                start_pc: s.start_pc,
                end_pc: s.end_pc,
                inst_begin: s.inst_begin,
                inst_end: s.inst_end,
                successors: succ,
                assignments: s.assignments.clone(),
                ..BasicBlock::default()
            };
            bb.terminator.kind = s.kind;
            bb.terminator.true_block = remap(s.true_block);
            bb.terminator.false_block = remap(s.false_block);
            bb.terminator.merge_block = remap(s.merge_block);
            bb.terminator.continue_block = remap(s.continue_block);
            bb.terminator.loop_header = s.loop_header;
            bb.terminator.expression = s.expression;
            g.blocks.push(bb);
        }
        g.entry_block = 0;
        crate::cfg::rebuild_predecessors(&mut g);
        if g.blocks.iter().any(|b| b.id != g.entry_block && b.predecessors.is_empty()) {
            return Err("structured control flow requires an unreachable merge");
        }
        crate::cfg::recompute_analyses(&mut g);
        if g.irreducible {
            return Err("goto elimination produced irreducible control flow");
        }
        Ok(g)
    }
}

/// Returns the structured control flow of a native graph, or the reason it cannot be structured
/// (reference `Structurize`, ShaderCFG.cpp:1708-1715). Unreachable native blocks are dropped
/// (the reference prunes them while building the native graph, ShaderCFG.cpp:595-646).
pub fn structurize(graph: &Graph) -> Result<Graph, &'static str> {
    if graph.irreducible {
        return Err("irreducible CFG: cyclic component has multiple entries");
    }
    if graph.blocks.is_empty() {
        return Err("empty graph");
    }
    let reachable = crate::cfg::reachable_blocks(graph);
    Structurizer::new(graph, &reachable).run()
}
