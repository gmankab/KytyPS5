//! Generated tessellation stages for rectangle lists (the renderer's `rectListShader.cpp`,
//! `BuildRectListShaders`): a 3-vertex patch becomes a 4-vertex quad. The control stage finds
//! the corner opposite the hypotenuse and synthesises the fourth vertex (`v0 + v1 + v2` weighted
//! +-1); the evaluation stage picks the corner by tess coordinate. Pixel parameters are forwarded
//! (interpolated the same way unless flat).
//!
//! Pure Rust SPIR-V 1.5 emission; semantically the same program as the renderer's, not byte
//! identical (ids differ), so driver cache entries of the renderer are not shared.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// `RectListParameter`: forward vertex export `input_location` to `output_location`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RectListParameter {
    pub input_location: u32,
    pub output_location: u32,
    pub flat: bool,
}

/// Control + evaluation SPIR-V words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RectListShaders {
    pub control: Vec<u32>,
    pub evaluation: Vec<u32>,
}

/// `BuildRectListShaders`: keeps parameters the vertex stage exports, one per output location.
#[must_use]
pub fn build_rect_list_shaders(
    parameters: &[RectListParameter],
    param_export_mask: u32,
) -> RectListShaders {
    let mut exported = Vec::new();
    let mut taken = [false; 32];
    for p in parameters {
        if p.input_location >= 32 || p.output_location >= 32 {
            continue;
        }
        if param_export_mask & (1 << p.input_location) != 0 && !taken[p.output_location as usize] {
            exported.push(*p);
            taken[p.output_location as usize] = true;
        }
    }
    RectListShaders {
        control: Emitter::new(&exported, true).emit_control(),
        evaluation: Emitter::new(&exported, false).emit_evaluation(),
    }
}

mod op {
    pub const CAPABILITY: u32 = 17;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const VARIABLE: u32 = 59;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const LABEL: u32 = 248;
    pub const RETURN: u32 = 253;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const VECTOR_SHUFFLE: u32 = 79;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_MUL: u32 = 132;
    pub const S_MOD: u32 = 139;
    pub const VECTOR_TIMES_SCALAR: u32 = 142;
    pub const LOGICAL_OR: u32 = 166;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const I_EQUAL: u32 = 170;
    pub const F_ORD_EQUAL: u32 = 180;
}

const INPUT: u32 = 1;
const OUTPUT: u32 = 3;

struct Emitter<'a> {
    params: &'a [RectListParameter],
    control: bool,
    next_id: u32,
    caps: Vec<u32>,
    modes: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
    dedup: HashMap<Vec<u32>, u32>,
    interfaces: Vec<u32>,
    t_void: u32,
    t_bool: u32,
    t_int: u32,
    t_uint: u32,
    t_float: u32,
    t_vec4: u32,
    t_bvec2: u32,
    t_vec2: u32,
    t_vec3: u32,
    t_fn: u32,
    t_per_vertex: u32,
    p_in_vec4: u32,
    p_out_vec4: u32,
    p_out_float: u32,
    p_in_float: u32,
}

fn inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl<'a> Emitter<'a> {
    fn new(params: &'a [RectListParameter], control: bool) -> Self {
        let mut e = Self {
            params,
            control,
            next_id: 1,
            caps: vec![],
            modes: vec![],
            annotations: vec![],
            globals: vec![],
            body: vec![],
            dedup: HashMap::new(),
            interfaces: vec![],
            t_void: 0,
            t_bool: 0,
            t_int: 0,
            t_uint: 0,
            t_float: 0,
            t_vec4: 0,
            t_bvec2: 0,
            t_vec2: 0,
            t_vec3: 0,
            t_fn: 0,
            t_per_vertex: 0,
            p_in_vec4: 0,
            p_out_vec4: 0,
            p_out_float: 0,
            p_in_float: 0,
        };
        inst(&mut e.caps, op::CAPABILITY, &[1]); // Shader
        inst(&mut e.caps, op::CAPABILITY, &[3]); // Tessellation
        e.t_void = e.ty(op::TYPE_VOID, &[]);
        e.t_uint = e.ty(op::TYPE_INT, &[32, 0]);
        e.t_int = e.ty(op::TYPE_INT, &[32, 1]);
        e.t_float = e.ty(op::TYPE_FLOAT, &[32]);
        e.t_vec4 = e.ty(op::TYPE_VECTOR, &[e.t_float, 4]);
        e.t_fn = e.ty(op::TYPE_FUNCTION, &[e.t_void]);
        e.t_per_vertex = e.id();
        inst(&mut e.globals, op::TYPE_STRUCT, &[e.t_per_vertex, e.t_vec4]);
        inst(
            &mut e.annotations,
            op::MEMBER_DECORATE,
            &[e.t_per_vertex, 0, 11, 0],
        ); // BuiltIn Position
        inst(&mut e.annotations, op::DECORATE, &[e.t_per_vertex, 2]); // Block
        e.p_in_vec4 = e.ty(op::TYPE_POINTER, &[INPUT, e.t_vec4]);
        e.p_out_vec4 = e.ty(op::TYPE_POINTER, &[OUTPUT, e.t_vec4]);
        if control {
            e.t_bool = e.ty(op::TYPE_BOOL, &[]);
            e.t_bvec2 = e.ty(op::TYPE_VECTOR, &[e.t_bool, 2]);
            e.t_vec2 = e.ty(op::TYPE_VECTOR, &[e.t_float, 2]);
            e.p_out_float = e.ty(op::TYPE_POINTER, &[OUTPUT, e.t_float]);
        } else {
            e.t_vec3 = e.ty(op::TYPE_VECTOR, &[e.t_float, 3]);
            e.p_in_float = e.ty(op::TYPE_POINTER, &[INPUT, e.t_float]);
        }
        e
    }

    fn id(&mut self) -> u32 {
        let i = self.next_id;
        self.next_id += 1;
        i
    }

    /// A deduplicated type or constant: `opcode result operands...`.
    fn ty(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let mut k = vec![opcode];
        k.extend_from_slice(operands);
        if let Some(&i) = self.dedup.get(&k) {
            return i;
        }
        let i = self.id();
        let mut ops = vec![i];
        ops.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &ops);
        self.dedup.insert(k, i);
        i
    }

    fn constant(&mut self, ty: u32, v: u32) -> u32 {
        let mut k = vec![op::CONSTANT, ty, v];
        k.insert(0, u32::MAX);
        if let Some(&i) = self.dedup.get(&k) {
            return i;
        }
        let i = self.id();
        inst(&mut self.globals, op::CONSTANT, &[ty, i, v]);
        self.dedup.insert(k, i);
        i
    }

    fn int(&mut self, v: i32) -> u32 {
        self.constant(self.t_int, v as u32)
    }
    fn uint(&mut self, v: u32) -> u32 {
        self.constant(self.t_uint, v)
    }
    fn float(&mut self, v: f32) -> u32 {
        self.constant(self.t_float, v.to_bits())
    }
    fn array(&mut self, t: u32, n: u32) -> u32 {
        let len = self.uint(n);
        self.ty(op::TYPE_ARRAY, &[t, len])
    }

    fn var(&mut self, storage: u32, ty: u32) -> u32 {
        let p = self.ty(op::TYPE_POINTER, &[storage, ty]);
        let v = self.id();
        inst(&mut self.globals, op::VARIABLE, &[p, v, storage]);
        self.interfaces.push(v);
        v
    }

    fn decorate(&mut self, target: u32, decoration: &[u32]) {
        let mut ops = vec![target];
        ops.extend_from_slice(decoration);
        inst(&mut self.annotations, op::DECORATE, &ops);
    }

    fn r(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let i = self.id();
        let mut ops = vec![ty, i];
        ops.extend_from_slice(operands);
        inst(&mut self.body, opcode, &ops);
        i
    }

    fn access(&mut self, ptr_ty: u32, base: u32, idx: &[u32]) -> u32 {
        let mut ops = vec![base];
        ops.extend_from_slice(idx);
        self.r(op::ACCESS_CHAIN, ptr_ty, &ops)
    }

    fn load(&mut self, ty: u32, p: u32) -> u32 {
        self.r(op::LOAD, ty, &[p])
    }

    fn store(&mut self, p: u32, v: u32) {
        inst(&mut self.body, op::STORE, &[p, v]);
    }

    fn interpolate(&mut self, v: [u32; 3], b: [u32; 3]) -> u32 {
        let p0 = self.r(op::VECTOR_TIMES_SCALAR, self.t_vec4, &[v[0], b[0]]);
        let p1 = self.r(op::VECTOR_TIMES_SCALAR, self.t_vec4, &[v[1], b[1]]);
        let p2 = self.r(op::VECTOR_TIMES_SCALAR, self.t_vec4, &[v[2], b[2]]);
        let s = self.r(op::F_ADD, self.t_vec4, &[p1, p2]);
        self.r(op::F_ADD, self.t_vec4, &[p0, s])
    }

    /// Interface variables; returns (main, gl_in, gl_out, inputs, outputs, extra builtins).
    fn define(&mut self) -> Defs {
        let main = self.id();
        let model = if self.control { 1 } else { 2 };
        if self.control {
            inst(&mut self.modes, op::EXECUTION_MODE, &[main, 26, 4]); // OutputVertices 4
        } else {
            inst(&mut self.modes, op::EXECUTION_MODE, &[main, 24]); // Quads
            inst(&mut self.modes, op::EXECUTION_MODE, &[main, 1]); // SpacingEqual
            inst(&mut self.modes, op::EXECUTION_MODE, &[main, 4]); // VertexOrderCw
        }
        let (builtin_in, n_in) = if self.control {
            let v = self.var(INPUT, self.t_int);
            self.decorate(v, &[11, 8]); // InvocationId
            (v, 3)
        } else {
            let v = self.var(INPUT, self.t_vec3);
            self.decorate(v, &[11, 13]); // TessCoord
            (v, 4)
        };
        let a_in = self.array(self.t_per_vertex, n_in);
        let gl_in = self.var(INPUT, a_in);
        let mut inputs = Vec::new();
        let mut by_loc: HashMap<u32, u32> = HashMap::new();
        for p in self.params {
            let loc = if self.control {
                p.input_location
            } else {
                p.output_location
            };
            if self.control
                && let Some(&v) = by_loc.get(&loc)
            {
                inputs.push(v);
                continue;
            }
            let t = self.array(self.t_vec4, n_in);
            let v = self.var(INPUT, t);
            self.decorate(v, &[30, loc]);
            by_loc.insert(loc, v);
            inputs.push(v);
        }
        let (gl_out, inner, outer) = if self.control {
            let a = self.array(self.t_per_vertex, 4);
            let gl_out = self.var(OUTPUT, a);
            let a2 = self.array(self.t_float, 2);
            let inner = self.var(OUTPUT, a2);
            self.decorate(inner, &[11, 12]);
            self.decorate(inner, &[15]);
            let a4 = self.array(self.t_float, 4);
            let outer = self.var(OUTPUT, a4);
            self.decorate(outer, &[11, 11]);
            self.decorate(outer, &[15]);
            (gl_out, inner, outer)
        } else {
            (self.var(OUTPUT, self.t_per_vertex), 0, 0)
        };
        let mut outputs = Vec::new();
        for p in self.params {
            let t = if self.control {
                self.array(self.t_vec4, 4)
            } else {
                self.t_vec4
            };
            let v = self.var(OUTPUT, t);
            self.decorate(v, &[30, p.output_location]);
            outputs.push(v);
        }
        let mut ep = vec![model, main];
        ep.extend(string_words("main"));
        ep.extend_from_slice(&self.interfaces);
        let mut entry = Vec::new();
        inst(&mut entry, op::ENTRY_POINT, &ep);
        inst(
            &mut self.body,
            op::FUNCTION,
            &[self.t_void, main, 0, self.t_fn],
        );
        let label = self.id();
        inst(&mut self.body, op::LABEL, &[label]);
        Defs {
            entry,
            builtin_in,
            gl_in,
            gl_out,
            inner,
            outer,
            inputs,
            outputs,
        }
    }

    fn finish(mut self, entry: Vec<u32>) -> Vec<u32> {
        inst(&mut self.body, op::RETURN, &[]);
        inst(&mut self.body, op::FUNCTION_END, &[]);
        let mut out = vec![0x0723_0203, 0x0001_0500, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        inst(&mut out, op::MEMORY_MODEL, &[0, 1]);
        out.extend_from_slice(&entry);
        out.extend_from_slice(&self.modes);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }

    fn emit_control(mut self) -> Vec<u32> {
        let d = self.define();
        let one = self.float(1.0);
        let minus_one = self.float(-1.0);
        for i in 0..4 {
            let c = self.int(i);
            let p = self.access(self.p_out_float, d.outer, &[c]);
            self.store(p, one);
        }
        for i in 0..2 {
            let c = self.int(i);
            let p = self.access(self.p_out_float, d.inner, &[c]);
            self.store(p, one);
        }
        let zero = self.int(0);
        let mut pos = [0u32; 3];
        for (i, slot) in pos.iter_mut().enumerate() {
            let c = self.int(i as i32);
            let p = self.access(self.p_in_vec4, d.gl_in, &[c, zero]);
            *slot = self.load(self.t_vec4, p);
        }
        let mut eq = [0u32; 3];
        for i in 0..3 {
            let l = self.r(op::VECTOR_SHUFFLE, self.t_vec2, &[pos[i], pos[i], 0, 1]);
            let n = pos[(i + 1) % 3];
            let r = self.r(op::VECTOR_SHUFFLE, self.t_vec2, &[n, n, 0, 1]);
            eq[i] = self.r(op::F_ORD_EQUAL, self.t_bvec2, &[l, r]);
        }
        let mut bary = [0u32; 3];
        let mut edge = [0u32; 3];
        for i in 0..3 {
            let prev = (i + 2) % 3;
            let a0 = self.r(op::COMPOSITE_EXTRACT, self.t_bool, &[eq[i], 0]);
            let b1 = self.r(op::COMPOSITE_EXTRACT, self.t_bool, &[eq[prev], 1]);
            let xy = self.r(op::LOGICAL_AND, self.t_bool, &[a0, b1]);
            let a1 = self.r(op::COMPOSITE_EXTRACT, self.t_bool, &[eq[i], 1]);
            let b0 = self.r(op::COMPOSITE_EXTRACT, self.t_bool, &[eq[prev], 0]);
            let yx = self.r(op::LOGICAL_AND, self.t_bool, &[a1, b0]);
            edge[i] = self.r(op::LOGICAL_OR, self.t_bool, &[xy, yx]);
            bary[i] = self.r(op::SELECT, self.t_float, &[edge[i], minus_one, one]);
        }
        let (i0, i1, i2, i3) = (self.int(0), self.int(1), self.int(2), self.int(3));
        let vi = self.r(op::SELECT, self.t_int, &[edge[2], i2, i0]);
        let vi = self.r(op::SELECT, self.t_int, &[edge[1], i1, vi]);
        let inv = self.load(self.t_int, d.builtin_in);
        let fourth = self.r(op::I_EQUAL, self.t_bool, &[inv, i3]);
        let sum = self.r(op::I_ADD, self.t_int, &[vi, inv]);
        let index = self.r(op::S_MOD, self.t_int, &[sum, i3]);
        let p3 = self.interpolate(pos, bary);
        let pi = self.access(self.p_in_vec4, d.gl_in, &[index, zero]);
        let pl = self.load(self.t_vec4, pi);
        let position = self.r(op::SELECT, self.t_vec4, &[fourth, p3, pl]);
        let po = self.access(self.p_out_vec4, d.gl_out, &[inv, zero]);
        self.store(po, position);
        for (k, p) in self.params.iter().enumerate() {
            let pa = self.access(self.p_in_vec4, d.inputs[k], &[i0]);
            let in0 = self.load(self.t_vec4, pa);
            if p.flat {
                let o = self.access(self.p_out_vec4, d.outputs[k], &[inv]);
                self.store(o, in0);
                continue;
            }
            let pb = self.access(self.p_in_vec4, d.inputs[k], &[i1]);
            let in1 = self.load(self.t_vec4, pb);
            let pc = self.access(self.p_in_vec4, d.inputs[k], &[i2]);
            let in2 = self.load(self.t_vec4, pc);
            let in3 = self.interpolate([in0, in1, in2], bary);
            let pd = self.access(self.p_in_vec4, d.inputs[k], &[index]);
            let inx = self.load(self.t_vec4, pd);
            let v = self.r(op::SELECT, self.t_vec4, &[fourth, in3, inx]);
            let o = self.access(self.p_out_vec4, d.outputs[k], &[inv]);
            self.store(o, v);
        }
        self.finish(d.entry)
    }

    fn emit_evaluation(mut self) -> Vec<u32> {
        let d = self.define();
        let (i0, i1, i2) = (self.int(0), self.int(1), self.int(2));
        let px = self.access(self.p_in_float, d.builtin_in, &[i0]);
        let x = self.load(self.t_float, px);
        let py = self.access(self.p_in_float, d.builtin_in, &[i1]);
        let y = self.load(self.t_float, py);
        let yi = self.r(op::CONVERT_F_TO_S, self.t_int, &[y]);
        let y2 = self.r(op::I_MUL, self.t_int, &[yi, i2]);
        let xi = self.r(op::CONVERT_F_TO_S, self.t_int, &[x]);
        let index = self.r(op::I_ADD, self.t_int, &[y2, xi]);
        let pp = self.access(self.p_in_vec4, d.gl_in, &[index, i0]);
        let position = self.load(self.t_vec4, pp);
        let po = self.access(self.p_out_vec4, d.gl_out, &[i0]);
        self.store(po, position);
        for k in 0..self.params.len() {
            let pa = self.access(self.p_in_vec4, d.inputs[k], &[index]);
            let v = self.load(self.t_vec4, pa);
            self.store(d.outputs[k], v);
        }
        self.finish(d.entry)
    }
}

struct Defs {
    entry: Vec<u32>,
    builtin_in: u32,
    gl_in: u32,
    gl_out: u32,
    inner: u32,
    outer: u32,
    inputs: Vec<u32>,
    outputs: Vec<u32>,
}

/// Interface locations of a SPIR-V module's `Input` / `Output` variables (non-builtin), with
/// their Flat decoration. Used to derive rect-list parameters from the stage modules when the
/// stored parameters are not available.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InterfaceLocations {
    /// (location, flat)
    pub inputs: Vec<(u32, bool)>,
    pub outputs: Vec<u32>,
}

/// Scans SPIR-V for decorated interface variables. Malformed input yields what was read so far.
#[must_use]
pub fn interface_locations(spirv: &[u32]) -> InterfaceLocations {
    let mut loc: HashMap<u32, u32> = HashMap::new();
    let mut flat: Vec<u32> = Vec::new();
    let mut builtin: Vec<u32> = Vec::new();
    let mut vars: Vec<(u32, u32)> = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let w = spirv[i];
        let n = (w >> 16) as usize;
        let opc = w & 0xffff;
        if n == 0 || i + n > spirv.len() {
            break;
        }
        let ops = &spirv[i + 1..i + n];
        match opc {
            op::DECORATE if ops.len() >= 2 => match ops[1] {
                30 if ops.len() >= 3 => {
                    loc.insert(ops[0], ops[2]);
                }
                14 => flat.push(ops[0]),
                11 => builtin.push(ops[0]),
                _ => {}
            },
            op::VARIABLE if ops.len() >= 3 && (ops[2] == INPUT || ops[2] == OUTPUT) => {
                vars.push((ops[1], ops[2]))
            }
            op::FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    let mut out = InterfaceLocations::default();
    for (v, sc) in vars {
        if builtin.contains(&v) {
            continue;
        }
        let Some(&l) = loc.get(&v) else { continue };
        if sc == INPUT {
            out.inputs.push((l, flat.contains(&v)));
        } else {
            out.outputs.push(l);
        }
    }
    out.inputs.sort_unstable();
    out.outputs.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_well_formed_modules() {
        let params = [
            RectListParameter {
                input_location: 0,
                output_location: 0,
                flat: false,
            },
            RectListParameter {
                input_location: 1,
                output_location: 1,
                flat: true,
            },
            RectListParameter {
                input_location: 5,
                output_location: 2,
                flat: false,
            }, // not exported
        ];
        let s = build_rect_list_shaders(&params, 0b11);
        for m in [&s.control, &s.evaluation] {
            assert_eq!(m[0], 0x0723_0203);
            // Every instruction length stays within the module.
            let mut i = 5;
            while i < m.len() {
                let n = (m[i] >> 16) as usize;
                assert!(n > 0);
                i += n;
            }
            assert_eq!(i, m.len());
        }
        let c = interface_locations(&s.control);
        assert_eq!(c.inputs, vec![(0, false), (1, false)]);
        assert_eq!(c.outputs, vec![0, 1]);
        let e = interface_locations(&s.evaluation);
        assert_eq!(e.outputs, vec![0, 1]);
    }
}
