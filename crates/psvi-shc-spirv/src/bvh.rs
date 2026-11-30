// GPL-2.0-only. Lowering of the 4-wide BVH node intersection (IMAGE_BVH_INTERSECT_RAY op 0xe6,
// IMAGE_BVH64_INTERSECT_RAY op 0xe7; `IrOp::BvhIntersectRay`): a port of the reference's
// `DefineBvhIntersect`, `Boxes`, `Box`, `Triangle` and `EmitBvhTriangle`
// (src/graphics/shader/recompiler/backend/spirv/spirvEmitterBvh.cpp; line numbers below are of
// that file). The reference emits one shared function and calls it; this emitter has a single
// function and emits the body inline at each intersect (the page-table lookups are inline too),
// with the same operations in the same order, so results are the same bit for bit.
// `psvi_shc_ir::bvh_model` is the CPU model of the same code.

use std::collections::HashMap;

use crate::builder::{SpirvBuilder, deco, glsl, op};
use crate::page_table::PageTableDecls;

/// Type ids the lowering uses.
pub(crate) struct Types {
    pub ty_bool: u32,
    pub ty_u32: u32,
    pub ty_f32: u32,
    pub ty_u64: u32,
    pub ty_v2f32: u32,
    pub ty_v4u32: u32,
    pub ty_ptr_psb_u32: u32,
    pub ty_ptr_psb_elem_u32: u32,
    pub glsl: u32,
    pub c_false: u32,
}

/// Constant caches shared with the rest of the emitter (u32 and f32 by bit pattern).
pub(crate) struct Consts<'a> {
    pub u32c: &'a mut HashMap<u32, u32>,
    pub f32c: &'a mut HashMap<u32, u32>,
    pub u64c: &'a mut HashMap<u64, u32>,
}

/// How a guest address becomes a device address (the reference's `GetBdaPointer`,
/// spirvEmitterMemory.cpp:1806-1811, 1877-1939).
pub(crate) enum Mem<'a> {
    /// Layout v0: the inline page-table lookup; an unmapped in-range page records a fault and
    /// gives 0. `usize` is the IR block (for the lookup's bookkeeping).
    PageTable(&'a PageTableDecls, usize),
    /// Layout v1: guest addresses are device addresses.
    Direct,
}

/// The intersect operands as SPIR-V ids: T# dwords, node dwords (u32), ray (f32).
pub(crate) struct Inputs {
    pub descriptor: [u32; 4],
    pub node_lo: u32,
    pub node_hi: u32,
    pub extent: u32,
    pub origin: [u32; 3],
    pub dir: [u32; 3],
    pub inv: [u32; 3],
}

struct Em<'a, 'k> {
    b: &'a mut SpirvBuilder,
    t: &'a Types,
    k: &'a mut Consts<'k>,
    cur: &'a mut u32,
}

impl Em<'_, '_> {
    fn op(&mut self, code: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.b.alloc_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.extend([ty, id]);
        ops.extend_from_slice(args);
        SpirvBuilder::emit_into(&mut self.b.functions, code, &ops);
        id
    }
    fn u(&mut self, code: u16, args: &[u32]) -> u32 {
        let t = self.t.ty_u32;
        self.op(code, t, args)
    }
    fn w(&mut self, code: u16, args: &[u32]) -> u32 {
        let t = self.t.ty_u64;
        self.op(code, t, args)
    }
    fn bo(&mut self, code: u16, args: &[u32]) -> u32 {
        let t = self.t.ty_bool;
        self.op(code, t, args)
    }
    fn f(&mut self, code: u16, args: &[u32]) -> u32 {
        let t = self.t.ty_f32;
        self.op(code, t, args)
    }
    /// An f32 operation decorated NoContraction (EmitBvhTriangle's `op`, :69-73).
    fn nc(&mut self, code: u16, x: u32, y: u32) -> u32 {
        let id = self.f(code, &[x, y]);
        self.b.decorate(id, deco::NO_CONTRACTION, &[]);
        id
    }
    fn and(&mut self, x: u32, y: u32) -> u32 {
        self.bo(op::LOGICAL_AND, &[x, y])
    }
    fn or(&mut self, x: u32, y: u32) -> u32 {
        self.bo(op::LOGICAL_OR, &[x, y])
    }
    fn not(&mut self, x: u32) -> u32 {
        self.bo(op::LOGICAL_NOT, &[x])
    }
    fn sel(&mut self, ty: u32, c: u32, x: u32, y: u32) -> u32 {
        self.op(op::SELECT, ty, &[c, x, y])
    }
    fn ext(&mut self, ty: u32, inst: u32, args: &[u32]) -> u32 {
        let mut a = vec![self.t.glsl, inst];
        a.extend_from_slice(args);
        self.op(op::EXT_INST, ty, &a)
    }
    fn ku(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.k.u32c.get(&v) {
            return id;
        }
        let id = self.b.alloc_id();
        SpirvBuilder::emit_into(&mut self.b.types_globals, op::CONSTANT, &[self.t.ty_u32, id, v]);
        self.k.u32c.insert(v, id);
        id
    }
    fn kf(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.k.f32c.get(&bits) {
            return id;
        }
        let id = self.b.alloc_id();
        SpirvBuilder::emit_into(&mut self.b.types_globals, op::CONSTANT, &[self.t.ty_f32, id, bits]);
        self.k.f32c.insert(bits, id);
        id
    }
    fn k64(&mut self, v: u64) -> u32 {
        if let Some(&id) = self.k.u64c.get(&v) {
            return id;
        }
        let id = self.b.alloc_id();
        SpirvBuilder::emit_into(&mut self.b.types_globals, op::CONSTANT, &[self.t.ty_u64, id, v as u32, (v >> 32) as u32]);
        self.k.u64c.insert(v, id);
        id
    }
    /// PackU64 (spirvEmitterInternal.h:272-276): `lo | hi << 32`.
    fn pack(&mut self, lo: u32, hi: u32) -> u32 {
        let lo64 = self.w(op::U_CONVERT, &[lo]);
        let hi64 = self.w(op::U_CONVERT, &[hi]);
        let c32 = self.ku(32);
        let sh = self.w(op::SHIFT_LEFT_LOGICAL, &[hi64, c32]);
        self.w(op::BITWISE_OR, &[lo64, sh])
    }
    fn label(&mut self, l: u32) {
        SpirvBuilder::emit_into(&mut self.b.functions, op::LABEL, &[l]);
        *self.cur = l;
    }
    fn branch(&mut self, l: u32) {
        SpirvBuilder::emit_into(&mut self.b.functions, op::BRANCH, &[l]);
    }
    /// EmitValueOrDefaultIfCondition (spirvEmitterInternal.h:691-708): `fn` runs only when
    /// `cond` holds; the merge takes `default` from the header.
    fn value_if(&mut self, cond: u32, ty: u32, default: u32, body: impl FnOnce(&mut Self) -> u32) -> u32 {
        let header = *self.cur;
        let then_l = self.b.alloc_id();
        let merge_l = self.b.alloc_id();
        SpirvBuilder::emit_into(&mut self.b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
        SpirvBuilder::emit_into(&mut self.b.functions, op::BRANCH_CONDITIONAL, &[cond, then_l, merge_l]);
        self.label(then_l);
        let value = body(self);
        let exit = *self.cur;
        self.branch(merge_l);
        self.label(merge_l);
        self.op(op::PHI, ty, &[value, exit, default, header])
    }
    /// GetBdaPointer: the device address of `addr`, 0 when it is not mapped.
    fn bda(&mut self, mem: &Mem<'_>, addr: u32) -> u32 {
        match *mem {
            Mem::Direct => addr,
            Mem::PageTable(pt, bi) => {
                let lookup = pt.emit_pure_lookup(self.b, addr, false, bi, self.cur);
                // an unmapped page in range records a fault (DefineGetBdaPointer :1919-1931)
                let unmapped = self.not(lookup.mapped);
                let then_l = self.b.alloc_id();
                let merge_l = self.b.alloc_id();
                SpirvBuilder::emit_into(&mut self.b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
                SpirvBuilder::emit_into(&mut self.b.functions, op::BRANCH_CONDITIONAL, &[unmapped, then_l, merge_l]);
                self.label(then_l);
                pt.emit_fault_if_in_range(self.b, lookup, self.cur);
                self.branch(merge_l);
                self.label(merge_l);
                lookup.bda
            }
        }
    }
    /// BvhNodeWord (:54-62): dword `word` (a u32 id) of the block at device address `block`.
    fn word(&mut self, block: u32, word: u32) -> u32 {
        let w64 = self.w(op::U_CONVERT, &[word]);
        let c2 = self.ku(2);
        let off = self.w(op::SHIFT_LEFT_LOGICAL, &[w64, c2]);
        let addr = self.w(op::I_ADD, &[block, off]);
        self.load(addr)
    }
    /// Dword `word` (a constant) of the block at `block`.
    fn word_k(&mut self, block: u32, word: u32) -> u32 {
        let addr = if word == 0 {
            block
        } else {
            let off = self.k64(u64::from(word) * 4);
            self.w(op::I_ADD, &[block, off])
        };
        self.load(addr)
    }
    fn load(&mut self, addr: u32) -> u32 {
        let ptr = self.op(op::CONVERT_U_TO_PTR, self.t.ty_ptr_psb_u32, &[addr]);
        let c0 = self.ku(0);
        let elem = self.op(op::ACCESS_CHAIN, self.t.ty_ptr_psb_elem_u32, &[ptr, c0]);
        self.u(op::LOAD, &[elem, 0x2, 4])
    }
    fn bitcast_f(&mut self, x: u32) -> u32 {
        self.f(op::BITCAST, &[x])
    }
    fn bitcast_u(&mut self, x: u32) -> u32 {
        self.u(op::BITCAST, &[x])
    }
}

/// The intersection of one lane inside EXEC (DefineBvhIntersect :261-351). Leaves `cur` at the
/// label that ends the emitted code and returns the uvec4 result.
pub(crate) fn emit_intersect(
    b: &mut SpirvBuilder,
    t: &Types,
    k: &mut Consts<'_>,
    mem: &Mem<'_>,
    inp: &Inputs,
    cur: &mut u32,
) -> u32 {
    let mut e = Em { b, t, k, cur };
    let e = &mut e;
    let (u, w) = (t.ty_u32, t.ty_u64);
    let words = inp.descriptor;
    let node = e.pack(inp.node_lo, inp.node_hi);
    let (origin, direction, inverse) = (inp.origin, inp.dir, inp.inv);
    // :276-292
    let c7 = e.ku(7);
    let kind = e.u(op::BITWISE_AND, &[inp.node_lo, c7]);
    let c4 = e.ku(4);
    let c5 = e.ku(5);
    let triangle = e.bo(op::U_LESS_THAN, &[kind, c4]);
    let full = e.bo(op::I_EQUAL, &[kind, c5]);
    let half = e.bo(op::I_EQUAL, &[kind, c4]);
    let c0 = e.ku(0);
    let bary_mask = e.ku(0x0100_0000);
    let bary_bits = e.u(op::BITWISE_AND, &[words[3], bary_mask]);
    let bary = e.bo(op::I_NOT_EQUAL, &[bary_bits, c0]);
    let sort_mask = e.ku(0x8000_0000);
    let sort_bits = e.u(op::BITWISE_AND, &[words[1], sort_mask]);
    let sort = e.bo(op::I_NOT_EQUAL, &[sort_bits, c0]);
    let c23 = e.ku(23);
    let cff = e.ku(0xff);
    let grow_sh = e.u(op::SHIFT_RIGHT_LOGICAL, &[words[1], c23]);
    let grow = e.u(op::BITWISE_AND, &[grow_sh, cff]);
    let base_hi = e.u(op::BITWISE_AND, &[words[1], cff]);
    let base_raw = e.pack(words[0], base_hi);
    let c8 = e.ku(8);
    let base = e.w(op::SHIFT_LEFT_LOGICAL, &[base_raw, c8]);
    let c3 = e.ku(3);
    let index = e.w(op::SHIFT_RIGHT_LOGICAL, &[node, c3]);
    let one64 = e.k64(1);
    let zero64 = e.k64(0);
    let inc = e.sel(w, full, one64, zero64);
    let last_index = e.w(op::I_ADD, &[index, inc]);
    let c6 = e.ku(6);
    let index_off = e.w(op::SHIFT_LEFT_LOGICAL, &[index, c6]);
    let address = e.w(op::I_ADD, &[base, index_off]);
    let last_off = e.w(op::SHIFT_LEFT_LOGICAL, &[last_index, c6]);
    let last_address = e.w(op::I_ADD, &[base, last_off]);
    // :293-306
    let c28 = e.ku(28);
    let ty_field = e.u(op::SHIFT_RIGHT_LOGICAL, &[words[3], c28]);
    let mut valid = e.bo(op::I_EQUAL, &[ty_field, c8]);
    let kind_ok = e.bo(op::U_LESS_THAN_EQUAL, &[kind, c5]);
    valid = e.and(valid, kind_ok);
    let c3ff = e.ku(0x3ff);
    let size_hi = e.u(op::BITWISE_AND, &[words[3], c3ff]);
    let size = e.pack(words[2], size_hi);
    let size_ok = e.bo(op::U_LESS_THAN_EQUAL, &[last_index, size]);
    valid = e.and(valid, size_ok);
    let limit = e.k64(1u64 << 48);
    let addr_ok = e.bo(op::U_LESS_THAN, &[last_address, limit]);
    valid = e.and(valid, addr_ok);
    let not_nan = |e: &mut Em<'_, '_>, v: u32| {
        let n = e.bo(op::IS_NAN, &[v]);
        e.not(n)
    };
    let x = not_nan(e, inp.extent);
    valid = e.and(valid, x);
    for i in 0..3 {
        for v in [origin[i], direction[i], inverse[i]] {
            let x = not_nan(e, v);
            valid = e.and(valid, x);
        }
        let inf = e.bo(op::IS_INF, &[origin[i]]);
        let x = e.not(inf);
        valid = e.and(valid, x);
    }
    // :307-314
    let all = e.ku(u32::MAX);
    let tri_invalid = [0x7f80_0000, 0x3f80_0000, u32::MAX, 0].map(|v| e.ku(v));
    let invalid_words: [u32; 4] = std::array::from_fn(|i| e.sel(u, triangle, tri_invalid[i], all));
    let invalid = e.op(op::COMPOSITE_CONSTRUCT, t.ty_v4u32, &invalid_words);
    // :321-350
    e.value_if(valid, t.ty_v4u32, invalid, |e| {
        let first = e.bda(mem, address);
        let second = e.value_if(full, w, zero64, |e| {
            let off = e.k64(64);
            let a = e.w(op::I_ADD, &[address, off]);
            e.bda(mem, a)
        });
        let first_ok = e.bo(op::I_NOT_EQUAL, &[first, zero64]);
        let second_ok = e.bo(op::I_NOT_EQUAL, &[second, zero64]);
        let not_full = e.not(full);
        let either = e.or(not_full, second_ok);
        let present = e.and(first_ok, either);
        e.value_if(present, t.ty_v4u32, invalid, |e| {
            let tri_l = e.b.alloc_id();
            let box_l = e.b.alloc_id();
            let merge = e.b.alloc_id();
            SpirvBuilder::emit_into(&mut e.b.functions, op::SELECTION_MERGE, &[merge, 0]);
            SpirvBuilder::emit_into(&mut e.b.functions, op::BRANCH_CONDITIONAL, &[triangle, tri_l, box_l]);
            e.label(tri_l);
            let tri_value = triangle_node(e, first, kind, bary, origin, direction);
            let tri_exit = *e.cur;
            e.branch(merge);
            e.label(box_l);
            let box_value = boxes(e, first, second, half, grow, sort, inp.extent, origin, inverse);
            let box_exit = *e.cur;
            e.branch(merge);
            e.label(merge);
            e.op(op::PHI, t.ty_v4u32, &[tri_value, tri_exit, box_value, box_exit])
        })
    })
}

/// Triangle (:22-46).
fn triangle_node(e: &mut Em<'_, '_>, block: u32, kind: u32, bary: u32, origin: [u32; 3], direction: [u32; 3]) -> u32 {
    let u = e.t.ty_u32;
    let is_kind = |e: &mut Em<'_, '_>, n: u32| {
        let c = e.ku(n);
        e.bo(op::I_EQUAL, &[kind, c])
    };
    // :27-33: the four triangles are (0,1,2), (1,3,2), (2,3,4), (2,4,0)
    let c1 = e.ku(1);
    let c2 = e.ku(2);
    let c3 = e.ku(3);
    let c4 = e.ku(4);
    let c0 = e.ku(0);
    let v0 = e.ext(u, glsl::U_MIN, &[kind, c2]);
    let k0 = is_kind(e, 0);
    let k3 = is_kind(e, 3);
    let inner = e.sel(u, k3, c4, c3);
    let v1 = e.sel(u, k0, c1, inner);
    let k2 = is_kind(e, 2);
    let k3b = is_kind(e, 3);
    let inner = e.sel(u, k3b, c0, c2);
    let v2 = e.sel(u, k2, c4, inner);
    let mut positions = [[0u32; 3]; 3];
    for (i, v) in [v0, v1, v2].into_iter().enumerate() {
        let first = e.u(op::I_MUL, &[v, c3]);
        for axis in 0..3u32 {
            let ca = e.ku(axis);
            let idx = e.u(op::I_ADD, &[first, ca]);
            let word = e.word(block, idx);
            positions[i][axis as usize] = e.bitcast_f(word);
        }
    }
    let flag = e.word_k(block, 15);
    let c8 = e.ku(8);
    let shift = e.u(op::I_MUL, &[kind, c8]);
    let remap = e.u(op::SHIFT_RIGHT_LOGICAL, &[flag, shift]);
    let id = e.u(op::I_ADD, &[flag, kind]);
    emit_triangle(e, positions, origin, direction, remap, id, bary)
}

/// EmitBvhTriangle (:64-147).
fn emit_triangle(
    e: &mut Em<'_, '_>,
    positions: [[u32; 3]; 3],
    origin: [u32; 3],
    direction: [u32; 3],
    remap: u32,
    triangle_id: u32,
    bary: u32,
) -> u32 {
    let (f, u) = (e.t.ty_f32, e.t.ty_u32);
    let zero = e.kf(0);
    let abs = |e: &mut Em<'_, '_>, x: u32| e.ext(f, glsl::F_ABS, &[x]);
    let a0 = abs(e, direction[0]);
    let a1 = abs(e, direction[1]);
    let y_largest = e.bo(op::F_ORD_LESS_THAN, &[a0, a1]);
    let a1b = abs(e, direction[1]);
    let a0b = abs(e, direction[0]);
    let larger = e.sel(f, y_largest, a1b, a0b);
    let a2 = abs(e, direction[2]);
    let z_largest = e.bo(op::F_ORD_LESS_THAN, &[larger, a2]);
    let rotate = |e: &mut Em<'_, '_>, v: [u32; 3]| -> [u32; 3] {
        std::array::from_fn(|i| {
            let inner = e.sel(f, y_largest, v[(i + 2) % 3], v[(i + 1) % 3]);
            e.sel(f, z_largest, v[i], inner)
        })
    };
    let origin = rotate(e, origin);
    let direction = rotate(e, direction);
    let mut projected = [[0u32; 3]; 3];
    for i in 0..3 {
        let position = rotate(e, positions[i]);
        let relative: [u32; 3] = std::array::from_fn(|axis| e.nc(op::F_SUB, position[axis], origin[axis]));
        let a = e.nc(op::F_MUL, relative[0], direction[2]);
        let bb = e.nc(op::F_MUL, direction[0], relative[2]);
        let px = e.nc(op::F_SUB, a, bb);
        let c = e.nc(op::F_MUL, relative[1], direction[2]);
        let d = e.nc(op::F_MUL, direction[1], relative[2]);
        let py = e.nc(op::F_SUB, c, d);
        projected[i] = [px, py, relative[2]];
    }
    let mut edge = [0u32; 3];
    let mut weighted = [0u32; 3];
    for i in 0..3 {
        let first = projected[(i + 1) % 3];
        let second = projected[(i + 2) % 3];
        let a = e.nc(op::F_MUL, second[0], first[1]);
        let bb = e.nc(op::F_MUL, second[1], first[0]);
        edge[i] = e.nc(op::F_SUB, a, bb);
        weighted[i] = e.nc(op::F_MUL, edge[i], direction[2]);
    }
    let n0 = e.nc(op::F_MUL, edge[0], projected[0][2]);
    let n1 = e.nc(op::F_MUL, edge[1], projected[1][2]);
    let n01 = e.nc(op::F_ADD, n0, n1);
    let n2 = e.nc(op::F_MUL, edge[2], projected[2][2]);
    let numerator = e.nc(op::F_ADD, n01, n2);
    let d01 = e.nc(op::F_ADD, weighted[0], weighted[1]);
    let denominator = e.nc(op::F_ADD, d01, weighted[2]);
    let mut negative = e.t.c_false;
    let mut positive = e.t.c_false;
    for value in edge {
        let lt = e.bo(op::F_ORD_LESS_THAN, &[value, zero]);
        negative = e.or(negative, lt);
        let gt = e.bo(op::F_ORD_GREATER_THAN, &[value, zero]);
        positive = e.or(positive, gt);
    }
    let winding = e.bo(op::F_ORD_GREATER_THAN, &[denominator, zero]);
    let mixed = e.and(negative, positive);
    let flat = e.bo(op::F_ORD_EQUAL, &[denominator, zero]);
    let mut missed = e.or(mixed, flat);
    let nan = e.bo(op::IS_NAN, &[numerator]);
    missed = e.or(missed, nan);
    let neg = e.f(op::F_NEGATE, &[numerator]);
    let signed = e.sel(f, winding, numerator, neg);
    let behind = e.bo(op::F_ORD_LESS_THAN, &[signed, zero]);
    missed = e.or(missed, behind);
    for i in 0..3 {
        let first = projected[(i + 1) % 3][1];
        let second = projected[(i + 2) % 3][1];
        let first_zero = e.bo(op::F_ORD_EQUAL, &[first, zero]);
        let second_zero = e.bo(op::F_ORD_EQUAL, &[second, zero]);
        let horizontal = e.and(first_zero, second_zero);
        let first_neg = e.bo(op::F_ORD_LESS_THAN, &[first, zero]);
        let second_pos = e.bo(op::F_ORD_GREATER_THAN, &[second, zero]);
        let up = e.and(first_zero, second_pos);
        let below = e.or(first_neg, up);
        let right = e.bo(op::LOGICAL_NOT_EQUAL, &[below, winding]);
        let above = e.bo(op::F_ORD_GREATER_THAN, &[projected[i][1], zero]);
        let excluded = e.sel(e.t.ty_bool, horizontal, above, right);
        let on_edge = e.bo(op::F_ORD_EQUAL, &[edge[i], zero]);
        let x = e.and(on_edge, excluded);
        missed = e.or(missed, x);
    }
    let coordinate = |e: &mut Em<'_, '_>, shift: u32| {
        let s = e.ku(shift);
        let sh = e.u(op::SHIFT_RIGHT_LOGICAL, &[remap, s]);
        let c3 = e.ku(3);
        let index = e.u(op::BITWISE_AND, &[sh, c3]);
        let c1 = e.ku(1);
        let c2 = e.ku(2);
        let is1 = e.bo(op::I_EQUAL, &[index, c1]);
        let is2 = e.bo(op::I_EQUAL, &[index, c2]);
        let inner = e.sel(f, is2, weighted[2], weighted[0]);
        let v = e.sel(f, is1, weighted[1], inner);
        e.bitcast_u(v)
    };
    let inf = e.kf(0x7f80_0000);
    let one = e.kf(1.0f32.to_bits());
    let t_num = e.sel(f, missed, inf, numerator);
    let r0 = e.bitcast_u(t_num);
    let t_den = e.sel(f, missed, one, denominator);
    let r1 = e.bitcast_u(t_den);
    let coord0 = coordinate(e, 0);
    let r2 = e.sel(u, bary, coord0, triangle_id);
    let coord2 = coordinate(e, 2);
    let c0 = e.ku(0);
    let c1 = e.ku(1);
    let hit = e.sel(u, missed, c0, c1);
    let r3 = e.sel(u, bary, coord2, hit);
    e.op(op::COMPOSITE_CONSTRUCT, e.t.ty_v4u32, &[r0, r1, r2, r3])
}

/// Boxes (:183-241) with Box (:151-181). The reference branches on `half` once per child; the
/// bounds of all four children are fetched here in one branch (same loads, same values).
#[allow(clippy::too_many_arguments)]
fn boxes(
    e: &mut Em<'_, '_>,
    first: u32,
    second: u32,
    half: u32,
    grow: u32,
    sort: u32,
    extent: u32,
    origin: [u32; 3],
    inverse: [u32; 3],
) -> u32 {
    let (f, u) = (e.t.ty_f32, e.t.ty_u32);
    let zero = e.kf(0);
    // Box (:154-180): half-precision bounds from the first block, or full bounds over both
    let half_l = e.b.alloc_id();
    let full_l = e.b.alloc_id();
    let merge = e.b.alloc_id();
    SpirvBuilder::emit_into(&mut e.b.functions, op::SELECTION_MERGE, &[merge, 0]);
    SpirvBuilder::emit_into(&mut e.b.functions, op::BRANCH_CONDITIONAL, &[half, half_l, full_l]);
    e.label(half_l);
    let mut packed = [[0u32; 6]; 4];
    for (child, p) in packed.iter_mut().enumerate() {
        for pair in 0..3u32 {
            let word = e.word_k(first, 4 + child as u32 * 3 + pair);
            let unpacked = e.ext(e.t.ty_v2f32, glsl::UNPACK_HALF_2X16, &[word]);
            p[pair as usize * 2] = e.f(op::COMPOSITE_EXTRACT, &[unpacked, 0]);
            p[pair as usize * 2 + 1] = e.f(op::COMPOSITE_EXTRACT, &[unpacked, 1]);
        }
    }
    e.branch(merge);
    e.label(full_l);
    let mut full = [[0u32; 6]; 4];
    for (child, fl) in full.iter_mut().enumerate() {
        for (component, x) in fl.iter_mut().enumerate() {
            let word = 4 + child as u32 * 6 + component as u32;
            let raw = e.word_k(if word < 16 { first } else { second }, word % 16);
            *x = e.bitcast_f(raw);
        }
    }
    e.branch(merge);
    e.label(merge);
    let mut bounds = [[0u32; 6]; 4];
    for child in 0..4 {
        for c in 0..6 {
            bounds[child][c] = e.op(op::PHI, f, &[packed[child][c], half_l, full[child][c], full_l]);
        }
    }
    // Boxes (:189-221)
    let forward: [u32; 3] = std::array::from_fn(|axis| e.bo(op::F_ORD_GREATER_THAN_EQUAL, &[inverse[axis], zero]));
    let mut depths = [0u32; 4];
    let mut indices = [0u32; 4];
    let inf = e.kf(0x7f80_0000);
    for child in 0..4 {
        let bx = bounds[child];
        let mut near = [0u32; 3];
        let mut far = [0u32; 3];
        for axis in 0..3 {
            let d_lo = e.f(op::F_SUB, &[bx[axis], origin[axis]]);
            let lo = e.f(op::F_MUL, &[d_lo, inverse[axis]]);
            let d_hi = e.f(op::F_SUB, &[bx[axis + 3], origin[axis]]);
            let hi = e.f(op::F_MUL, &[d_hi, inverse[axis]]);
            near[axis] = e.sel(f, forward[axis], lo, hi);
            far[axis] = e.sel(f, forward[axis], hi, lo);
        }
        let m01 = e.ext(f, glsl::F_MAX, &[near[0], near[1]]);
        let entry = e.ext(f, glsl::F_MAX, &[m01, near[2]]);
        let n01 = e.ext(f, glsl::F_MIN, &[far[0], far[1]]);
        let exit = e.ext(f, glsl::F_MIN, &[n01, far[2]]);
        // :206-211
        let exit_zero = e.bo(op::F_ORD_EQUAL, &[exit, zero]);
        let exit_pos = e.sel(f, exit_zero, zero, exit);
        let bits = e.bitcast_u(exit_pos);
        let sum = e.u(op::I_ADD, &[bits, grow]);
        let cap = e.ku(0x7f80_0000);
        let grown_bits = e.ext(u, glsl::U_MIN, &[sum, cap]);
        let grown = e.bitcast_f(grown_bits);
        // :212-221
        let ahead = e.bo(op::F_ORD_GREATER_THAN_EQUAL, &[exit, zero]);
        let within = e.bo(op::F_ORD_LESS_THAN, &[entry, extent]);
        let mut hit = e.and(ahead, within);
        let overlap = e.bo(op::F_ORD_LESS_THAN_EQUAL, &[entry, grown]);
        hit = e.and(hit, overlap);
        let entry_pos = e.bo(op::F_ORD_GREATER_THAN, &[entry, zero]);
        let clamped = e.sel(f, entry_pos, entry, zero);
        let depth = e.sel(f, hit, clamped, inf);
        depths[child] = e.bitcast_u(depth);
        let ck = child as u32;
        let child_word = e.word_k(first, ck);
        let none = e.ku(u32::MAX);
        indices[child] = e.sel(u, hit, child_word, none);
    }
    // :223-239
    const NETWORK: [(usize, usize); 5] = [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)];
    for (step, &(a, c)) in NETWORK.iter().enumerate() {
        let greater = e.bo(op::U_GREATER_THAN, &[depths[a], depths[c]]);
        let swap = e.and(sort, greater);
        let (depth, index) = (depths[a], indices[a]);
        let later = |p: usize| NETWORK[step + 1..].iter().any(|&(x, y)| x == p || y == p);
        if later(a) {
            depths[a] = e.sel(u, swap, depths[c], depth);
        }
        if later(c) {
            depths[c] = e.sel(u, swap, depth, depths[c]);
        }
        indices[a] = e.sel(u, swap, indices[c], index);
        indices[c] = e.sel(u, swap, index, indices[c]);
    }
    e.op(op::COMPOSITE_CONSTRUCT, e.t.ty_v4u32, &indices)
}
