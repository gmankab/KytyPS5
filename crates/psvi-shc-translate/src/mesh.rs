// GPL-2.0-only. Mesh/primitive stage translation (SHCMESH): the entry registers of a guest NGG
// program, `s_sendmsg MSG_GS_ALLOC_REQ` and the exports. Ported from the reference translator
// (frontend/translate/Translate.cpp:1214-1338, Control.cpp:197-204, Attribute.cpp:97-117) and its
// export emission (backend/spirv/spirvEmitterFlow.cpp:294-372, :384-445, :534-674).

use crate::Translator;
use psvi_shc_decode::Instruction;
use psvi_shc_ir::mesh::{MeshInputInfo, slot};
use psvi_shc_ir::{IrOp, IrType, SafeReason, Uniformity, ValueId};

/// `Prospero::PrimitiveType` values the launch arithmetic distinguishes (gpu_defs.h:8-22).
const PRIM_TRI_FAN: u32 = 5;
const PRIM_TRI_STRIP: u32 = 6;
/// `MSG_GS_ALLOC_REQ` (the only message the reference accepts in a mesh program).
const MSG_GS_ALLOC_REQ: u32 = 9;
/// `PushData::MeshDrawDwordCount` (ShaderIR.h:529): the instance parameter of an indirect record.
const DRAW_FIRST_INSTANCE: u32 = 5;

fn refuse(pc: u32, what: &str) -> SafeReason {
    SafeReason::UnsupportedOpcode { pc, opcode: format!("mesh: {what}") }
}

/// Mesh configurations this compiler does not lower (none occurs in the corpus); the reference
/// supports them. Checked before translation so no partial module is produced.
pub fn check_supported(m: &MeshInputInfo, wave_size: u32) -> Result<(), SafeReason> {
    if !m.valid() || m.wave_size != wave_size {
        return Err(refuse(0, "input info out of the reference's limits"));
    }
    if m.lane_count() != 1 {
        // 64-lane guest waves on a 32-lane host subgroup (SpirvEmitter.cpp:45-48)
        return Err(refuse(0, "64-lane wave on 32-lane host halves"));
    }
    if m.output_primitive_id {
        return Err(refuse(0, "primitive id output"));
    }
    if m.user_clip_planes != 0 {
        return Err(refuse(0, "user clip planes"));
    }
    if m.clip_space {
        return Err(refuse(0, "clip-space transform"));
    }
    if m.indirect_draw && !m.indirect_buffer {
        // the draw parameters come from a task shader's payload (spirvEmitterModule.cpp:787-795)
        return Err(refuse(0, "indirect draw through a task payload"));
    }
    Ok(())
}

impl Translator<'_> {
    fn mesh_u32(&mut self, uniform: bool, op: IrOp) -> ValueId {
        let u = if uniform { Uniformity::Uniform } else { Uniformity::Varying };
        self.ir.emit(self.cur_bb, IrType::U32, u, op)
    }

    /// `min(a, b)` and `a - min(a, b)` (Translate.cpp:1244-1249).
    fn mesh_sat_sub(&mut self, uniform: bool, a: ValueId, b: ValueId) -> ValueId {
        let m = self.mesh_u32(uniform, IrOp::UMin(a, b));
        self.mesh_u32(uniform, IrOp::ISub(a, m))
    }

    /// Draw parameter `i`: push dword `i`, or for an indirect draw with a parameter block the
    /// dword `i` of the block at the device address in push dwords 0..1 (Translate.cpp:1225-1243).
    fn mesh_draw(&mut self, m: &MeshInputInfo, block: &mut Option<(ValueId, ValueId)>, i: u32) -> ValueId {
        if !(m.indirect_draw && m.indirect_buffer) {
            return self.mesh_u32(true, IrOp::MeshDrawParameter(i));
        }
        let (lo, hi) = match *block {
            Some(b) => b,
            None => {
                let b = (self.mesh_u32(true, IrOp::MeshDrawParameter(0)), self.mesh_u32(true, IrOp::MeshDrawParameter(1)));
                *block = Some(b);
                b
            }
        };
        self.mesh_u32(true, IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: (i * 4) as i32, count: 1 })
    }

    /// Entry registers of a mesh program (Translate.cpp:1214-1338). The generic entry has placed
    /// the user data already (Translate.cpp:1136-1144); s2/s3 and the VGPRs are set here.
    pub(crate) fn init_mesh_inputs(&mut self) {
        let Some(m) = self.ir.mesh else { return };
        let wave = self.cfg.wave_size;
        let total_threads = m.threads[0].max(1) * m.threads[1].max(1) * m.threads[2].max(1);
        let mut block = None;
        // LocalInvocationIndex: the workgroup is one-dimensional (`MeshInputInfo::valid`)
        let local = self.mesh_u32(false, IrOp::GetLocalInvocationId(0));
        let group = self.mesh_u32(true, IrOp::GetWorkgroupId(0));
        let c = |t: &mut Self, v: u32| t.const_u32(v);
        let (step_n, size_n) = (m.input_primitive_step(), m.input_primitive_size());
        let primitive_chunk = if m.fast_launch {
            group
        } else {
            let ppg = c(self, m.primitives_per_group);
            self.mesh_u32(true, IrOp::IMul(group, ppg))
        };
        let step = c(self, step_n);
        let size = c(self, size_n);
        let chunk = if m.fast_launch { group } else { self.mesh_u32(true, IrOp::IMul(primitive_chunk, step)) };
        let vpg = c(self, m.vertices_per_group);
        let vertices = if m.fast_launch {
            vpg
        } else {
            let d0 = self.mesh_draw(&m, &mut block, 0);
            let left = self.mesh_sat_sub(true, d0, chunk);
            self.mesh_u32(true, IrOp::UMin(left, vpg))
        };
        // primitives = vertices < size ? 0 : (vertices - size) / step + 1
        let few = self.ir.emit(self.cur_bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(vertices, size));
        let over = self.mesh_sat_sub(true, vertices, size);
        let quotient = match step_n {
            1 => over,
            2 => {
                let one = c(self, 1);
                self.mesh_u32(true, IrOp::LShr(over, one))
            }
            _ => {
                // exact unsigned division by 3 for every 32-bit value
                let magic = c(self, 0xAAAA_AAAB);
                let hi = self.mesh_u32(true, IrOp::IMulHiU32(over, magic));
                let one = c(self, 1);
                self.mesh_u32(true, IrOp::LShr(hi, one))
            }
        };
        let one = c(self, 1);
        let plus = self.mesh_u32(true, IrOp::IAdd(quotient, one));
        let zero = self.zero_u32;
        let primitives = self.mesh_u32(true, IrOp::Select { cond: few, if_true: zero, if_false: plus });
        let shift = c(self, if wave == 32 { 5 } else { 6 });
        let wave_id = self.mesh_u32(false, IrOp::LShr(local, shift));
        let base_mask = c(self, !(wave - 1));
        let wave_base = self.mesh_u32(false, IrOp::BitAnd(local, base_mask));
        let cwave = c(self, wave);
        let vleft = self.mesh_sat_sub(false, vertices, wave_base);
        let vertex_count = self.mesh_u32(false, IrOp::UMin(vleft, cwave));
        let pleft = self.mesh_sat_sub(false, primitives, wave_base);
        let primitive_count = self.mesh_u32(false, IrOp::UMin(pleft, cwave));
        let c24 = c(self, 24);
        let wave_bits = self.mesh_u32(false, IrOp::Shl(wave_id, c24));
        let waves = c(self, total_threads.div_ceil(wave) << 28);
        let wave_info = self.mesh_u32(false, IrOp::BitOr(wave_bits, waves));
        let c12 = c(self, 12);
        let c22 = c(self, 22);
        let v12 = self.mesh_u32(true, IrOp::Shl(vertices, c12));
        let p22 = self.mesh_u32(true, IrOp::Shl(primitives, c22));
        let s2 = self.mesh_u32(true, IrOp::BitOr(v12, p22));
        let c8 = c(self, 8);
        let p8 = self.mesh_u32(false, IrOp::Shl(primitive_count, c8));
        let counts = self.mesh_u32(false, IrOp::BitOr(p8, vertex_count));
        let s3 = self.mesh_u32(false, IrOp::BitOr(wave_info, counts));
        for (r, v) in [(2u32, s2), (3, s3)] {
            self.sgpr.insert(r, v);
            self.srt_origin.remove(&r);
        }
        // An indirect record's bases reach only the user SGPRs its packet patches; NGG user SGPRs
        // start at s8 (Translate.cpp:1282-1293).
        for (slot_index, parameter) in [(m.indirect_vertex_slot, 1u32), (m.indirect_instance_slot, DRAW_FIRST_INSTANCE)] {
            let reg = 8 + u32::from(slot_index);
            if m.indirect_draw && reg < self.cfg.user_data_count {
                let v = self.mesh_draw(&m, &mut block, parameter);
                self.sgpr.insert(reg, v);
                self.srt_origin.remove(&reg);
            }
        }
        let indirect = m.indirect_draw;
        if m.fast_launch {
            // the subgroup's base vertex and instance broadcast to every lane
            let v5 = if indirect {
                group
            } else {
                let base = self.mesh_draw(&m, &mut block, 1);
                self.mesh_u32(true, IrOp::IAdd(base, group))
            };
            let v6 = self.mesh_u32(true, IrOp::GetWorkgroupId(1));
            self.vgpr.insert(5, v5);
            self.vgpr.insert(6, v6);
            return;
        }
        // ES vertex offsets in LDS; fans keep the draw's centre, strips alternate the winding
        let vertex = self.mesh_u32(false, IrOp::IMul(local, step));
        let mut first = vertex;
        let mut second = zero;
        let mut third = zero;
        if size_n >= 2 {
            second = self.mesh_u32(false, IrOp::IAdd(vertex, one));
        }
        if size_n == 3 {
            let two = c(self, 2);
            third = self.mesh_u32(false, IrOp::IAdd(vertex, two));
        }
        let mut input_vertex = self.mesh_u32(false, IrOp::IAdd(chunk, local));
        if m.input_primitive == PRIM_TRI_FAN {
            first = zero;
            let is0 = self.emit_bool(IrOp::CmpEq(local, zero));
            input_vertex = self.mesh_u32(false, IrOp::Select { cond: is0, if_true: zero, if_false: input_vertex });
        }
        let strip = m.input_primitive == PRIM_TRI_STRIP;
        if strip || m.input_primitive_id {
            let primitive_id = self.mesh_u32(false, IrOp::IAdd(primitive_chunk, local));
            if strip {
                let parity = self.mesh_u32(false, IrOp::BitAnd(primitive_id, one));
                first = self.mesh_u32(false, IrOp::IAdd(first, parity));
                second = self.mesh_u32(false, IrOp::ISub(second, parity));
            }
            if m.input_primitive_id {
                self.vgpr.insert(2, primitive_id);
            }
        }
        let c2 = c(self, 2);
        let c18 = c(self, 18);
        let f2 = self.mesh_u32(false, IrOp::Shl(first, c2));
        let s18 = self.mesh_u32(false, IrOp::Shl(second, c18));
        let v0 = self.mesh_u32(false, IrOp::BitOr(f2, s18));
        let v1 = self.mesh_u32(false, IrOp::Shl(third, c2));
        self.vgpr.insert(0, v0);
        self.vgpr.insert(1, v1);
        // Indexed draws pass the device address of their indices (Translate.cpp:1316-1333)
        let index_bytes = self.mesh_draw(&m, &mut block, 2);
        let indexed = self.ir.emit(self.cur_bb, IrType::Bool, Uniformity::Uniform, IrOp::CmpNe(index_bytes, zero));
        let index_low = self.mesh_draw(&m, &mut block, 3);
        let index_high = self.mesh_draw(&m, &mut block, 4);
        let three = c(self, 3);
        let low_bits = self.mesh_u32(true, IrOp::BitAnd(index_low, three));
        let scaled = self.mesh_u32(false, IrOp::IMul(input_vertex, index_bytes));
        let byte_offset = self.mesh_u32(false, IrOp::IAdd(low_bits, scaled));
        let not3 = c(self, !3);
        let addr_lo = self.mesh_u32(true, IrOp::BitAnd(index_low, not3));
        let off = self.mesh_u32(false, IrOp::BitAnd(byte_offset, not3));
        // 64-bit address + offset with the carry into the high word
        let lo = self.mesh_u32(false, IrOp::IAdd(addr_lo, off));
        let carry = self.emit_bool(IrOp::CmpLtU(lo, addr_lo));
        let carry_n = self.mesh_u32(false, IrOp::Select { cond: carry, if_true: one, if_false: zero });
        let hi = self.mesh_u32(false, IrOp::IAdd(index_high, carry_n));
        let in_range = self.emit_bool(IrOp::CmpLtU(local, vertices));
        let guard = self.emit_bool(IrOp::BoolAnd(indexed, in_range));
        self.ir.emit(self.cur_bb, IrType::Void, Uniformity::Varying, IrOp::PredBegin(guard));
        let packed = self.mesh_u32(false, IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: 0, count: 1 });
        self.ir.emit(self.cur_bb, IrType::Void, Uniformity::Varying, IrOp::PredEnd);
        let byte_in_word = self.mesh_u32(false, IrOp::BitAnd(byte_offset, three));
        let eight = c(self, 8);
        let bit_offset = self.mesh_u32(false, IrOp::IMul(byte_in_word, eight));
        let bits = self.mesh_u32(true, IrOp::IMul(index_bytes, eight));
        let index = self.mesh_u32(false, IrOp::BitFieldExtractU { base: packed, offset: bit_offset, count: bits });
        let chosen = self.mesh_u32(false, IrOp::Select { cond: indexed, if_true: index, if_false: input_vertex });
        let v5 = if indirect {
            chosen
        } else {
            let base = self.mesh_draw(&m, &mut block, 1);
            self.mesh_u32(false, IrOp::IAdd(base, chosen))
        };
        let v8 = self.mesh_u32(true, IrOp::GetWorkgroupId(1));
        self.vgpr.insert(5, v5);
        self.vgpr.insert(8, v8);
    }

    /// One mesh output store, inside `if (exec)` (spirvEmitterFlow.cpp:534) unless `always`.
    fn mesh_store(&mut self, slot_id: u32, values: [ValueId; 4], always: bool) {
        let bb = self.cur_bb;
        let predicated = !always && self.exec != self.true_val;
        if predicated {
            self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredBegin(self.exec));
        }
        self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::MeshExport { slot: slot_id, values });
        if predicated {
            self.ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredEnd);
        }
    }

    /// The export's four raw dwords as the reference's `ExportVector` builds a float vector
    /// (spirvEmitterFlow.cpp:294-372): compressed pairs unpack as half floats, disabled
    /// components are (0, 0, 0, 1.0).
    fn mesh_export_vector(&mut self, data: [ValueId; 4], en: u32, compr: bool) -> [ValueId; 4] {
        if en == 0xf && !compr {
            return data;
        }
        let one_f = self.const_u32(0x3f80_0000);
        let mut out = [self.zero_u32, self.zero_u32, self.zero_u32, one_f];
        for comp in 0..4u32 {
            if (en >> comp) & 1 == 0 {
                continue;
            }
            out[comp as usize] = if compr {
                let packed = data[(comp / 2) as usize];
                let op = if comp % 2 == 0 { IrOp::UnpackHalf2x16Lo(packed) } else { IrOp::UnpackHalf2x16Hi(packed) };
                let f = self.ir.emit(self.cur_bb, IrType::F32, Uniformity::Varying, op);
                self.mesh_u32(false, IrOp::BitcastF32ToU32(f))
            } else {
                data[comp as usize]
            };
        }
        out
    }

    /// Mesh-stage instructions with their own lowering; `None` for every other instruction.
    pub(crate) fn translate_mesh_inst(&mut self, inst: &Instruction) -> Option<Result<(), SafeReason>> {
        use psvi_shc_decode::Opcode;
        match inst.opcode {
            Opcode::SSendmsg => Some(if inst.src0.value == MSG_GS_ALLOC_REQ {
                // s_sendmsg is scalar: it runs whatever EXEC holds (Control.cpp:197-204)
                let m0 = self.m0;
                let z = self.zero_u32;
                self.mesh_store(slot::ALLOC, [m0, z, z, z], true);
                Ok(())
            } else {
                Err(refuse(inst.pc, &format!("s_sendmsg {:#x}", inst.src0.value)))
            }),
            Opcode::Exp => Some(self.translate_mesh_exp(inst)),
            _ => None,
        }
    }

    /// `exp` in a mesh program (Attribute.cpp:12-33, :97-117; spirvEmitterFlow.cpp:521-674).
    fn translate_mesh_exp(&mut self, inst: &Instruction) -> Result<(), SafeReason> {
        let (target, en, compr) = (inst.exp.target, inst.exp.en, inst.exp.compr);
        if target == 0x09 || en == 0 {
            return Ok(()); // null export / nothing enabled
        }
        let srcs = [&inst.src0, &inst.src1, &inst.src2, &inst.src3];
        let mut data = [self.zero_u32; 4];
        for (i, s) in srcs.iter().enumerate().take((inst.src_count as usize).min(4)) {
            data[i] = self.read_u32(s);
        }
        let z = self.zero_u32;
        match target {
            0x14 => {
                // primitive: component 0 = packed indices (component 1, the primitive id, is
                // refused before translation)
                if en & 1 != 0 {
                    self.mesh_store(slot::PRIMITIVE, [data[0], z, z, z], false);
                }
            }
            0x0c => {
                let v = self.mesh_export_vector(data, en, compr);
                self.mesh_store(slot::POSITION, v, false);
            }
            0x0d..=0x0f => {
                if compr {
                    return Err(refuse(inst.pc, "compressed auxiliary position export"));
                }
                let control = self.ir.mesh.map_or(0, |m| m.pa_cl_vs_out_cntl);
                for comp in 0..4u32 {
                    if (en >> comp) & 1 == 0 {
                        continue;
                    }
                    let out = decode_position_export_component(control, target - 0x0c, comp);
                    if out.layer || out.viewport || out.point_size {
                        return Err(refuse(inst.pc, "layer / viewport / point size export"));
                    }
                    let raw = data[comp as usize];
                    if let Some(i) = out.clip_distance {
                        self.mesh_store(slot::CLIP + i, [raw, z, z, z], false);
                    }
                    if let Some(i) = out.cull_distance {
                        self.mesh_store(slot::CULL + i, [raw, z, z, z], false);
                    }
                }
            }
            0x20..=0x3f => {
                let v = self.mesh_export_vector(data, en, compr);
                self.mesh_store(slot::PARAM + (target - 0x20), v, false);
            }
            _ => return Err(refuse(inst.pc, &format!("export target {target:#x}"))),
        }
        Ok(())
    }
}

/// What one component of an auxiliary position export (`pos1..pos3`) feeds, from
/// PA_CL_VS_OUT_CNTL (reference `DecodePositionExportComponent`, ShaderIR.h:430-478).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionExportComponent {
    pub clip_distance: Option<u32>,
    pub cull_distance: Option<u32>,
    pub point_size: bool,
    pub layer: bool,
    pub viewport: bool,
}

pub fn decode_position_export_component(control: u32, pos_index: u32, component: u32) -> PositionExportComponent {
    let mut r = PositionExportComponent::default();
    if pos_index == 0 || component >= 4 {
        return r;
    }
    let mut slot_index = pos_index - 1;
    let mut vector = 3;
    for i in 0..3 {
        if control & (1 << (21 + i)) != 0 {
            if slot_index == 0 {
                vector = i;
                break;
            }
            slot_index -= 1;
        }
    }
    if vector == 3 {
        return r;
    }
    if vector == 0 {
        r.point_size = component == 0 && control & (1 << 16) != 0;
        r.layer = component == 2 && control & (1 << 18) != 0;
        r.viewport = component == 2 && control & (1 << 19) != 0;
        return r;
    }
    let scalar = (vector - 1) * 4 + component;
    let lower = (1u32 << scalar) - 1;
    let clip = control & 0xff;
    let cull = (control >> 8) & 0xff;
    if clip & (1 << scalar) != 0 {
        r.clip_distance = Some((clip & lower).count_ones());
    }
    if cull & (1 << scalar) != 0 {
        r.cull_distance = Some((cull & lower).count_ones());
    }
    r
}