// GPL-2.0-only. Mesh/primitive-stage semantic cases (SHCMESH). A guest NGG program is translated
// as `Stage::Mesh`, its IR runs on the CPU wave by wave (`interp`, one 64-lane wave per run with
// its workgroup position), and every invocation's mesh output slots (`IrOp::MeshExport`, last
// write wins, initial zero: what psvi-shc-spirv's mesh.rs emits) are compared with values from
// independent models of the reference's definitions:
// - entry registers: Translate.cpp:1214-1338 ([`entry`]);
// - exports: Attribute.cpp:97-117, spirvEmitterFlow.cpp:294-372 (vector), :384-445 (aux
//   positions, ShaderIR.h:438-478), :534 (EXEC);
// - the module epilogue: spirvEmitterMesh.cpp:132-252 ([`epilogue`]).
// Guest code is hand-encoded ([`enc`]); the encodings are pinned to llvm-mc's output in the unit
// test below. CPU only.

use crate::interp::{Env, Space, Wave};
use psvi_shc_decode::decode_program;
use psvi_shc_ir::mesh::{MeshInputInfo, slot};
use psvi_shc_ir::{ComputeMeta, Stage};
use psvi_shc_translate::{TranslateConfig, translate_program};
use std::collections::BTreeMap;

pub const LANES: u32 = 64;

/// Hand encodings of the few instructions the cases use (RDNA, wave64).
pub mod enc {
    /// `v_mov_b32 vD, src` (VOP1; src: SGPR n = n, VGPR n = 256 + n)
    pub fn v_mov(d: u32, src: u32) -> Vec<u32> {
        vec![0x7e00_0000 | (d << 17) | (1 << 9) | src]
    }
    /// `s_mov_b32 m0, literal`
    pub fn s_mov_m0(v: u32) -> Vec<u32> {
        vec![0xbefc_03ff, v]
    }
    /// `s_mov_b64 exec, s[n:n+1]`
    pub fn s_mov_exec(n: u32) -> Vec<u32> {
        vec![0xbefe_0400 | n]
    }
    /// `s_sendmsg sendmsg(msg)`
    pub fn s_sendmsg(msg: u32) -> Vec<u32> {
        vec![0xbf90_0000 | msg]
    }
    /// `exp target, vA, vB, vC, vD` with enable mask `en` (+ `done`, `compr`)
    pub fn exp(target: u32, en: u32, srcs: [u32; 4], done: bool, compr: bool) -> Vec<u32> {
        vec![
            0xf800_0000 | (u32::from(done) << 11) | (u32::from(compr) << 10) | (target << 4) | en,
            srcs[0] | (srcs[1] << 8) | (srcs[2] << 16) | (srcs[3] << 24),
        ]
    }
    pub const S_ENDPGM: u32 = 0xbf81_0000;
    pub const MSG_GS_ALLOC_REQ: u32 = 9;
    pub const POS0: u32 = 12;
    pub const POS1: u32 = 13;
    pub const PRIM: u32 = 20;
    pub const PARAM0: u32 = 32;
}

/// The draw a mesh workgroup belongs to: push dwords 0..4 (or the indirect block) and guest memory.
#[derive(Clone, Debug, Default)]
pub struct Draw {
    /// push dwords: vertices, base vertex, index bytes, index address lo, hi (+ first instance)
    pub push: Vec<u32>,
    /// guest memory (address, dwords): index buffers, indirect parameter blocks
    pub mem: Vec<(u64, Vec<u32>)>,
    pub user: Vec<(u32, u32)>,
}

impl Draw {
    fn read(&self, addr: u64) -> Option<u32> {
        // byte-addressed little-endian view of the dword lists
        let mut out = [0u8; 4];
        for (i, o) in out.iter_mut().enumerate() {
            let a = addr + i as u64;
            let (base, words) = self.mem.iter().find(|(b, w)| a >= *b && a < b + 4 * w.len() as u64)?;
            let off = a - base;
            *o = words[(off / 4) as usize].to_le_bytes()[(off % 4) as usize];
        }
        Some(u32::from_le_bytes(out))
    }
}

/// Registers the reference sets at the entry of a mesh program for one invocation
/// (Translate.cpp:1214-1338), written independently of the compiler.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub s2: u32,
    pub s3: u32,
    pub v: BTreeMap<u32, u32>,
    pub s_patched: BTreeMap<u32, u32>,
}

pub fn entry(m: &MeshInputInfo, d: &Draw, user_data_count: u32, group: [u32; 2], local: u32) -> Entry {
    let block = m.indirect_draw && m.indirect_buffer;
    let draw = |i: u32| -> u32 {
        if block {
            let addr = u64::from(d.push[0]) | u64::from(d.push[1]) << 32;
            d.read(addr + 4 * u64::from(i)).unwrap_or(0)
        } else {
            d.push.get(i as usize).copied().unwrap_or(0)
        }
    };
    let size = match m.input_primitive {
        1 => 1,
        2 => 2,
        _ => 3,
    };
    let step = if matches!(m.input_primitive, 5 | 6) { 1 } else { size };
    let sat = |a: u32, b: u32| a - a.min(b);
    let pchunk = if m.fast_launch { group[0] } else { group[0].wrapping_mul(m.primitives_per_group) };
    let chunk = if m.fast_launch { group[0] } else { pchunk.wrapping_mul(step) };
    let vertices = if m.fast_launch { m.vertices_per_group } else { sat(draw(0), chunk).min(m.vertices_per_group) };
    let primitives = if vertices < size { 0 } else { (vertices - size) / step + 1 };
    let wave = m.wave_size;
    let wave_id = local / wave;
    let wave_base = local / wave * wave;
    let threads = m.threads[0];
    let s3 = (wave_id << 24)
        | (threads.div_ceil(wave) << 28)
        | (sat(primitives, wave_base).min(wave) << 8)
        | sat(vertices, wave_base).min(wave);
    let mut e = Entry { s2: (vertices << 12) | (primitives << 22), s3, ..Entry::default() };
    for (slot_index, param) in [(m.indirect_vertex_slot, 1), (m.indirect_instance_slot, 5)] {
        let reg = 8 + u32::from(slot_index);
        if m.indirect_draw && reg < user_data_count {
            e.s_patched.insert(reg, draw(param));
        }
    }
    let vertex_index = |i: u32| if m.indirect_draw { i } else { draw(1).wrapping_add(i) };
    if m.fast_launch {
        e.v.insert(5, vertex_index(group[0]));
        e.v.insert(6, group[1]);
        return e;
    }
    let vtx = local * step;
    let (mut first, mut second, third) =
        (vtx, if size >= 2 { vtx + 1 } else { 0 }, if size == 3 { vtx + 2 } else { 0 });
    let mut input_vertex = chunk.wrapping_add(local);
    if m.input_primitive == 5 {
        first = 0;
        if local == 0 {
            input_vertex = 0;
        }
    }
    if m.input_primitive == 6 || m.input_primitive_id {
        let pid = pchunk.wrapping_add(local);
        if m.input_primitive == 6 {
            first += pid & 1;
            second = second.wrapping_sub(pid & 1);
        }
        if m.input_primitive_id {
            e.v.insert(2, pid);
        }
    }
    e.v.insert(0, (first << 2) | (second << 18));
    e.v.insert(1, third << 2);
    let bytes = draw(2);
    let indexed = bytes != 0;
    let lo = draw(3);
    let byte_offset = (lo & 3).wrapping_add(input_vertex.wrapping_mul(bytes));
    let addr = (u64::from(draw(4)) << 32 | u64::from(lo & !3)).wrapping_add(u64::from(byte_offset & !3));
    let word = if indexed && local < vertices { d.read(addr).unwrap_or(0xdead_beef) } else { 0 };
    // IR BitFieldUExtract = OpBitFieldUExtract: a 32-bit count takes the whole word (unlike the
    // guest's V_BFE, which masks the count to 5 bits)
    let (off, bits) = ((byte_offset & 3) * 8, bytes * 8);
    let index = if bits >= 32 { word >> off } else { (word >> off) & ((1u32 << bits) - 1) };
    e.v.insert(5, vertex_index(if indexed { index } else { input_vertex }));
    e.v.insert(8, group[1]);
    e
}

/// Per-invocation slot contents: slot -> four dwords.
pub type Slots = BTreeMap<u32, [u32; 4]>;

/// What the module writes for a workgroup (spirvEmitterMesh.cpp:132-252): invocation 0's
/// allocation (vertices in bits 0..9, primitives in bits 12..22, clamped to the maxima), vertex
/// i = invocation i's vertex slots, primitive i = invocation i's indices (3 x 9 bits at a 10-bit
/// stride) and cull flag (bit 31).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub vertices: Vec<Slots>,
    pub primitives: Vec<([u32; 3], bool)>,
}

pub fn epilogue(m: &MeshInputInfo, inv: &[Slots]) -> Outputs {
    let alloc = inv.first().and_then(|s| s.get(&slot::ALLOC)).map_or(0, |a| a[0]);
    let nv = (alloc & 0x3ff).min(m.max_vertices) as usize;
    let np = ((alloc >> 12) & 0x7ff).min(m.max_primitives) as usize;
    let vertices = (0..nv.min(inv.len()))
        .map(|i| inv[i].iter().filter(|(s, _)| **s < slot::PRIMITIVE).map(|(s, v)| (*s, *v)).collect())
        .collect();
    let primitives = (0..np.min(inv.len()))
        .map(|i| {
            let p = inv[i].get(&slot::PRIMITIVE).map_or(0, |v| v[0]);
            let mut idx = [0u32; 3];
            for (k, x) in idx.iter_mut().enumerate().take(m.output_primitive_size as usize) {
                *x = (p >> (10 * k)) & 0x1ff;
            }
            (idx, p & 0x8000_0000 != 0)
        })
        .collect();
    Outputs { vertices, primitives }
}

/// Expected slots of invocation `i` of workgroup `g`.
pub type SlotModel = Box<dyn Fn([u32; 2], u32) -> Slots>;
/// Expected module outputs of workgroup `g`.
pub type OutputModel = Box<dyn Fn([u32; 2]) -> Outputs>;

/// One mesh case.
pub struct MeshCase {
    pub name: String,
    pub cite: &'static str,
    pub info: MeshInputInfo,
    pub user_data_count: u32,
    pub draw: Draw,
    /// guest code (without s_endpgm)
    pub code: Vec<u32>,
    /// workgroups to run: (group x, group y); every wave of each is run
    pub groups: Vec<[u32; 2]>,
    /// expected slots of every invocation of a workgroup (None: the compiler must refuse)
    pub expect: Option<SlotModel>,
    /// expected outputs per workgroup (checked when given)
    pub outputs: Option<OutputModel>,
}

/// Runs a case: Ok(()) or the mismatches.
pub fn run(c: &MeshCase) -> Result<(), Vec<String>> {
    let mut words = c.code.clone();
    words.push(enc::S_ENDPGM);
    let prog = decode_program(&words).map_err(|e| vec![format!("decode: {e:?}")])?;
    let cfg = TranslateConfig {
        stage: Stage::Mesh,
        wave_size: c.info.wave_size,
        user_data_count: c.user_data_count,
        compute: ComputeMeta { workgroup_size: c.info.threads, lds_size_dwords: c.info.lds_size_dwords, ..ComputeMeta::default() },
        run_optimizations: false,
        mesh: Some(c.info),
        ..TranslateConfig::default()
    };
    let ir = match translate_program(&prog, &cfg) {
        Ok(ir) => ir,
        Err(e) => {
            return if c.expect.is_none() { Ok(()) } else { Err(vec![format!("not translated: {e}")]) };
        }
    };
    let Some(expect) = &c.expect else { return Err(vec!["translated, but the reference refuses / the case expects a refusal".into()]) };
    let mut mism = Vec::new();
    for &g in &c.groups {
        let mut inv: Vec<Slots> = Vec::new();
        for wave in 0..c.info.threads[0] / LANES {
            let mut user = vec![0u32; c.user_data_count as usize];
            for &(r, v) in &c.draw.user {
                user[r as usize] = v;
            }
            let mut env = Env::new(user);
            env.push = c.draw.push.clone();
            env.workgroup_id = [g[0], g[1], 0];
            env.local_base = wave * LANES;
            for (a, ws) in &c.draw.mem {
                for (i, w) in ws.iter().enumerate() {
                    env.mem.write_u32(a + 4 * i as u64, *w);
                }
            }
            let mut w = Wave::new(&ir, env);
            if let Err(t) = w.run() {
                mism.push(format!("group {g:?} wave {wave}: trap {}", t.0));
                continue;
            }
            let mut lanes = vec![Slots::new(); LANES as usize];
            for wr in w.writes.iter().filter(|x| x.space == Space::Mesh) {
                let (s, comp) = ((wr.addr / 4) as u32, (wr.addr % 4) as usize);
                lanes[wr.lane].entry(s).or_insert([0; 4])[comp] = wr.value;
            }
            inv.extend(lanes);
        }
        for (i, got) in inv.iter().enumerate() {
            let want = expect(g, i as u32);
            if *got != want {
                mism.push(format!("group {g:?} invocation {i}: expected {want:x?} got {got:x?}"));
            }
        }
        if let Some(o) = &c.outputs {
            let want = o(g);
            let got = epilogue(&c.info, &inv);
            if got != want {
                mism.push(format!("group {g:?}: outputs differ: {} / {} vertices, {} / {} primitives", got.vertices.len(), want.vertices.len(), got.primitives.len(), want.primitives.len()));
            }
        }
    }
    if mism.is_empty() { Ok(()) } else { Err(mism) }
}

/// The corpus configuration (every stored mesh module, `shc-mesh` survey): 128 threads, wave64,
/// point-list input, fast launch, triangles, 128 / 128.
pub fn corpus_info() -> MeshInputInfo {
    MeshInputInfo {
        threads: [128, 1, 1],
        lds_size_dwords: 128,
        host_subgroup_size: 64,
        wave_size: 64,
        input_primitive: 1,
        output_primitive_size: 3,
        primitives_per_group: 1,
        vertices_per_group: 1,
        max_vertices: 128,
        max_primitives: 128,
        fast_launch: true,
        indirect_vertex_slot: 0xff,
        indirect_instance_slot: 0xff,
        ..MeshInputInfo::default()
    }
}

/// A non-fast-launch configuration with index fetch (the reference's general path).
pub fn general_info(input_primitive: u32, ppg: u32) -> MeshInputInfo {
    let size = match input_primitive {
        1 => 1,
        2 => 2,
        _ => 3,
    };
    let step = if matches!(input_primitive, 5 | 6) { 1 } else { size };
    MeshInputInfo {
        threads: [64, 1, 1],
        lds_size_dwords: 1024,
        host_subgroup_size: 64,
        wave_size: 64,
        input_primitive,
        output_primitive_size: 3,
        primitives_per_group: ppg,
        vertices_per_group: (ppg - 1) * step + size,
        max_vertices: 64,
        max_primitives: 64,
        indirect_vertex_slot: 0xff,
        indirect_instance_slot: 0xff,
        ..MeshInputInfo::default()
    }
}

const ONE_F: u32 = 0x3f80_0000;

/// `exp param0 v0, v1, v5, v8` (all entry VGPRs of the general path) as slot contents.
fn entry_slots(e: &Entry) -> [u32; 4] {
    let g = |r: u32| e.v.get(&r).copied().unwrap_or(0);
    [g(0), g(1), g(5), g(8)]
}

/// Every case.
pub fn cases() -> Vec<MeshCase> {
    use enc::*;
    let mut v: Vec<MeshCase> = Vec::new();
    let cm = corpus_info();

    // --- entry registers, corpus configuration: v5 = base + group, v6 = group.y, s2, s3 ---
    let mut code = Vec::new();
    code.extend(v_mov(10, 2));
    code.extend(v_mov(11, 3));
    code.extend(exp(PARAM0, 0xf, [10, 11, 5, 6], false, false));
    let d = Draw { push: vec![37, 1000, 0, 0, 0], ..Draw::default() };
    let (dc, mc) = (d.clone(), cm);
    v.push(MeshCase {
        name: "entry: fast launch s2/s3/v5/v6".into(),
        cite: "Translate.cpp:1250-1281, :1294-1299",
        info: cm,
        user_data_count: 18,
        draw: d,
        code,
        groups: vec![[0, 0], [7, 3]],
        expect: Some(Box::new(move |g, i| {
            let e = entry(&mc, &dc, 18, g, i);
            Slots::from([(slot::PARAM, [e.s2, e.s3, e.v[&5], e.v[&6]])])
        })),
        outputs: None,
    });

    // --- indirect draw with a parameter block: v5 = group, s[8+slot] patched from the block ---
    let mut mi = cm;
    mi.indirect_draw = true;
    mi.indirect_buffer = true;
    mi.indirect_vertex_slot = 2;
    mi.indirect_instance_slot = 3;
    let block: u64 = 0x0001_2345_6000;
    let d = Draw {
        push: vec![block as u32, (block >> 32) as u32, 0, 0, 0],
        mem: vec![(block, vec![99, 4000, 0, 0, 0, 77])],
        ..Draw::default()
    };
    let mut code = Vec::new();
    code.extend(v_mov(10, 10));
    code.extend(v_mov(11, 11));
    code.extend(exp(PARAM0 + 1, 0xf, [10, 11, 5, 6], false, false));
    let dc = d.clone();
    v.push(MeshCase {
        name: "entry: indirect parameter block patches s10/s11, v5 = group".into(),
        cite: "Translate.cpp:1225-1243, :1282-1296",
        info: mi,
        user_data_count: 18,
        draw: d,
        code,
        groups: vec![[5, 0]],
        expect: Some(Box::new(move |g, i| {
            let e = entry(&mi, &dc, 18, g, i);
            Slots::from([(slot::PARAM + 1, [e.s_patched[&10], e.s_patched[&11], e.v[&5], e.v[&6]])])
        })),
        outputs: None,
    });

    // --- general path: index fetch from a host index buffer, partial last workgroup ---
    for (name, prim, ppg, bytes, lo_off) in [
        ("tri list, 16-bit indices at a 2-byte offset", 4u32, 2u32, 2u32, 2u32),
        ("tri list, 32-bit indices", 4, 2, 4, 0),
        ("tri list, not indexed", 4, 2, 0, 0),
        ("tri strip, 16-bit indices (winding parity)", 6, 4, 2, 0),
        ("tri fan, 8-bit indices (fan centre)", 5, 4, 1, 1),
        ("point list, 16-bit indices", 1, 8, 2, 2),
    ] {
        let mut m = general_info(prim, ppg);
        m.input_primitive_id = prim == 4;
        let base: u64 = 0x2_0000_1000;
        let idx: Vec<u32> = (0..64u32).map(|k| k.wrapping_mul(0x9e37_79b9) ^ 0x0102_0304).collect();
        let lo = (base as u32) | lo_off;
        let d = Draw { push: vec![16, 1000, bytes, lo, (base >> 32) as u32], mem: vec![(base, idx)], ..Draw::default() };
        let mut code = Vec::new();
        code.extend(exp(PARAM0, 0xf, [0, 1, 5, 8], false, false));
        if m.input_primitive_id {
            code.extend(exp(PARAM0 + 1, 0x1, [2, 0, 0, 0], false, false));
        }
        code.extend(v_mov(10, 2));
        code.extend(v_mov(11, 3));
        code.extend(exp(PARAM0 + 2, 0x3, [10, 11, 0, 0], false, false));
        let dc = d.clone();
        v.push(MeshCase {
            name: format!("entry: general path, {name}"),
            cite: "Translate.cpp:1250-1281, :1300-1336",
            info: m,
            user_data_count: 16,
            draw: d,
            code,
            groups: vec![[0, 0], [2, 1], [3, 0]],
            expect: Some(Box::new(move |g, i| {
                let e = entry(&m, &dc, 16, g, i);
                let mut s = Slots::from([(slot::PARAM, entry_slots(&e)), (slot::PARAM + 2, [e.s2, e.s3, 0, ONE_F])]);
                if m.input_primitive_id {
                    s.insert(slot::PARAM + 1, [e.v[&2], 0, 0, ONE_F]);
                }
                s
            })),
            outputs: None,
        });
    }

    // --- exports: full, partial enable, compressed, EXEC-masked; allocation; epilogue ---
    let d = Draw { push: vec![1, 500, 0, 0, 0], user: vec![(20, 0x5555_0000_ffff_00ffu64 as u32), (21, (0x5555_0000_ffff_00ffu64 >> 32) as u32)], ..Draw::default() };
    let alloc = 100 | (90 << 12);
    let mut code = Vec::new();
    code.extend(s_mov_m0(alloc));
    code.extend(s_sendmsg(MSG_GS_ALLOC_REQ));
    code.extend(v_mov(10, 3)); // per-wave value
    code.extend(exp(POS0, 0xf, [5, 6, 10, 5], false, false));
    code.extend(exp(PARAM0, 0x3, [5, 10, 0, 0], false, false));
    code.extend(exp(PARAM0 + 4, 0x9, [5, 0, 0, 10], false, false));
    code.extend(exp(PARAM0 + 5, 0xf, [5, 10, 0, 0], false, true));
    code.extend(exp(PRIM, 0x1, [10, 0, 0, 0], true, false));
    code.extend(s_mov_exec(20));
    code.extend(exp(PARAM0 + 6, 0xf, [10, 10, 10, 10], false, false));
    let dc = d.clone();
    let row = move |g: [u32; 2], i: u32| -> Slots {
        let e = entry(&cm, &dc, 18, g, i);
        let (v5, v6, s3) = (e.v[&5], e.v[&6], e.s3);
        let h = |x: u32, hi: bool| crate::model::f16_to_f32(if hi { x >> 16 } else { x & 0xffff });
        let mut s = Slots::from([
            (slot::ALLOC, [alloc, 0, 0, 0]),
            (slot::POSITION, [v5, v6, s3, v5]),
            (slot::PARAM, [v5, s3, 0, ONE_F]),
            (slot::PARAM + 4, [v5, 0, 0, s3]),
            (slot::PARAM + 5, [h(v5, false), h(v5, true), h(s3, false), h(s3, true)]),
            (slot::PRIMITIVE, [s3, 0, 0, 0]),
        ]);
        let mask = 0x5555_0000_ffff_00ffu64;
        if mask >> (i % 64) & 1 != 0 {
            s.insert(slot::PARAM + 6, [s3; 4]);
        }
        s
    };
    let row2 = row.clone();
    v.push(MeshCase {
        name: "exports: pos0, partial enable, compressed, primitive, EXEC-masked; GS_ALLOC_REQ; epilogue with a partial last wave".into(),
        cite: "Attribute.cpp:97-117; spirvEmitterFlow.cpp:294-372, :534-674; Control.cpp:197-204; spirvEmitterMesh.cpp:132-252",
        info: cm,
        user_data_count: 22,
        draw: d,
        code,
        groups: vec![[4, 2]],
        expect: Some(Box::new(row)),
        outputs: Some(Box::new(move |g| {
            let inv: Vec<Slots> = (0..128).map(|i| row2(g, i)).collect();
            Outputs {
                vertices: (0..100).map(|i| inv[i].iter().filter(|(s, _)| **s < slot::PRIMITIVE).map(|(s, x)| (*s, *x)).collect()).collect(),
                primitives: (0..90)
                    .map(|i| {
                        let p = inv[i][&slot::PRIMITIVE][0];
                        ([p & 0x1ff, (p >> 10) & 0x1ff, (p >> 20) & 0x1ff], p >> 31 != 0)
                    })
                    .collect(),
            }
        })),
    });

    // --- auxiliary position: clip 0/1 and cull 0/1 from PA_CL_VS_OUT_CNTL; no clip guard ---
    // control: vector 1 enabled (bit 22), clip bits 0 and 3, cull bits 1 and 2 -> pos1.x = clip
    // 0, .y = cull 0, .z = cull 1, .w = clip 1 (ShaderIR.h:438-478, worked by hand)
    let mut mc = cm;
    mc.pa_cl_vs_out_cntl = (1 << 22) | 0x09 | (0x06 << 8);
    let d = Draw { push: vec![1, 0x40, 0, 0, 0], ..Draw::default() };
    let mut code = Vec::new();
    code.extend(v_mov(10, 3));
    code.extend(v_mov(11, 2));
    code.extend(exp(POS1, 0xf, [5, 6, 10, 11], false, false));
    code.extend(exp(POS0, 0xf, [6, 6, 6, 6], true, false)); // all-zero position (group.y = 0)
    let dc = d.clone();
    v.push(MeshCase {
        name: "aux position: clip/cull distances; zero position adds no clip guard".into(),
        cite: "spirvEmitterFlow.cpp:384-445, ShaderIR.h:438-478; guard is Vertex only: spirvEmitterModule.cpp:657-668",
        info: mc,
        user_data_count: 18,
        draw: d,
        code,
        groups: vec![[1, 0]],
        expect: Some(Box::new(move |g, i| {
            let e = entry(&mc, &dc, 18, g, i);
            Slots::from([
                (slot::CLIP, [e.v[&5], 0, 0, 0]),
                (slot::CULL, [e.v[&6], 0, 0, 0]),
                (slot::CULL + 1, [e.s3, 0, 0, 0]),
                (slot::CLIP + 1, [e.s2, 0, 0, 0]),
                (slot::POSITION, [0, 0, 0, 0]),
            ])
        })),
        outputs: None,
    });

    // --- refusals: layer export, other messages, 32-lane host halves ---
    let mut ml = cm;
    ml.pa_cl_vs_out_cntl = (1 << 21) | (1 << 18);
    v.push(MeshCase {
        name: "refuse: layer export (not lowered)".into(),
        cite: "spirvEmitterFlow.cpp:410-424",
        info: ml,
        user_data_count: 18,
        draw: Draw::default(),
        code: exp(POS1, 0x4, [5, 5, 5, 5], false, false),
        groups: vec![],
        expect: None,
        outputs: None,
    });
    v.push(MeshCase {
        name: "refuse: s_sendmsg other than GS_ALLOC_REQ".into(),
        cite: "Control.cpp:197-200",
        info: cm,
        user_data_count: 18,
        draw: Draw::default(),
        code: s_sendmsg(3),
        groups: vec![],
        expect: None,
        outputs: None,
    });
    let mut mh = cm;
    mh.host_subgroup_size = 32;
    v.push(MeshCase {
        name: "refuse: 64-lane wave on 32-lane host halves".into(),
        cite: "SpirvEmitter.cpp:45-48",
        info: mh,
        user_data_count: 18,
        draw: Draw::default(),
        code: v_mov(10, 2),
        groups: vec![],
        expect: None,
        outputs: None,
    });
    v
}

#[cfg(test)]
mod tests {
    use super::enc::*;

    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The hand encodings equal llvm-mc's (`-arch=amdgcn -mcpu=gfx1013 -mattr=+wavefrontsize64`).
    #[test]
    fn encodings_match_llvm_mc() {
        assert_eq!(bytes(&v_mov(10, 2)), [0x02, 0x02, 0x14, 0x7e]);
        assert_eq!(bytes(&v_mov(10, 256 + 5)), [0x05, 0x03, 0x14, 0x7e]);
        assert_eq!(bytes(&s_mov_m0(0x12345)), [0xff, 0x03, 0xfc, 0xbe, 0x45, 0x23, 0x01, 0x00]);
        assert_eq!(bytes(&s_mov_exec(20)), [0x14, 0x04, 0xfe, 0xbe]);
        assert_eq!(bytes(&s_sendmsg(MSG_GS_ALLOC_REQ)), [0x09, 0x00, 0x90, 0xbf]);
        assert_eq!(bytes(&exp(POS0, 0xf, [0, 1, 5, 8], true, false)), [0xcf, 0x08, 0x00, 0xf8, 0x00, 0x01, 0x05, 0x08]);
        assert_eq!(bytes(&exp(PARAM0 + 3, 0x9, [0, 0, 0, 8], false, false)), [0x39, 0x02, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x08]);
        assert_eq!(bytes(&exp(PRIM, 0x1, [0, 0, 0, 0], true, false)), [0x41, 0x09, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(bytes(&exp(POS1, 0xf, [0, 1, 5, 8], false, false)), [0xdf, 0x00, 0x00, 0xf8, 0x00, 0x01, 0x05, 0x08]);
        assert_eq!(bytes(&exp(POS0, 0xf, [0, 1, 0, 0], false, true)), [0xcf, 0x04, 0x00, 0xf8, 0x00, 0x01, 0x00, 0x00]);
    }
}
