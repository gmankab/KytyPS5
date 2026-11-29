//! Decoder of the C++ translator's serialized `ResourcePlan` (store format version 3:
//! ResourceMaterialization.cpp:2566-2630 `IoValues`/`IoPlan`, ir/Serialize.h `Io`). Every field is
//! read in declaration order; scalars little endian at their C++ size, enums as their underlying
//! type, `bool` one byte, containers as a u32 count then the elements. Untrusted input: every read
//! is bounds-checked, counts are bounded by the remaining bytes.

use super::opcodes::OPCODES;
use crate::Error;

/// IR::Type bits used here.
pub mod ty {
    pub const VOID: u32 = 0;
    pub const OPAQUE: u32 = 1;
    pub const SCALAR_REG: u32 = 1 << 1;
    pub const VECTOR_REG: u32 = 1 << 2;
    pub const U1: u32 = 1 << 3;
    pub const U8: u32 = 1 << 4;
    pub const U16: u32 = 1 << 5;
    pub const U32: u32 = 1 << 6;
    pub const U64: u32 = 1 << 7;
    pub const F16: u32 = 1 << 8;
    pub const F32: u32 = 1 << 9;
}

/// An IR value: empty, an instruction of the plan (by index), or an immediate (type, bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Val {
    #[default]
    Void,
    Inst(u32),
    Imm {
        ty: u32,
        bits: u64,
    },
}

#[derive(Clone, Debug, Default)]
pub struct Inst {
    pub op: u16,
    pub flags: u64,
    pub args: Vec<Val>,
    /// A control Phi's predecessor blocks (one per argument); empty otherwise.
    pub phi_blocks: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryInfo {
    pub kind: i32,
    pub words: [u32; 13],
    pub image_address_components: u32,
    pub flags: [bool; 11],
}

impl MemoryInfo {
    pub fn resource(&self) -> u32 {
        self.words[0]
    }
    pub fn image_sample_flags(&self) -> u32 {
        self.words[11]
    }
    pub fn image_has_mip(&self) -> bool {
        self.flags[4]
    }
    pub fn offset(&self) -> u32 {
        self.words[2]
    }
    pub fn data_dwords(&self) -> u32 {
        self.words[5]
    }
    pub fn data_bits(&self) -> u32 {
        self.words[6]
    }
    pub fn typed(&self) -> bool {
        self.flags[2]
    }
    pub fn formatted(&self) -> bool {
        self.flags[3]
    }
    pub fn idxen(&self) -> bool {
        self.flags[7]
    }
    pub fn offen(&self) -> bool {
        self.flags[8]
    }
    pub fn coherent(&self) -> bool {
        self.flags[9]
    }
}

/// `ResourceKind`
pub mod kind {
    pub const SCALAR_BUFFER: i32 = 1;
    pub const SCALAR_ADDRESS: i32 = 2;
    pub const BUFFER: i32 = 3;
    pub const IMAGE: i32 = 11;
}

#[derive(Clone, Debug, Default)]
pub struct DescriptorSource {
    pub dwords: [Val; 8],
    pub dword_count: u32,
    pub indirect: Option<Indirect>,
}

/// `DescriptorSource::IndirectDescriptor::SelectorRead` (ShaderIR.h).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectorRead {
    pub source: u32,
    pub stride: u32,
    pub offset: u32,
    pub first_record: u32,
    pub record_step: u32,
    pub maximum: u32,
    pub zero_above: u32,
    pub bit_offset: u32,
    pub bit_mask: u32,
    pub global: bool,
    pub bitset: bool,
    /// CountedRows (source, stride)
    pub rows: Option<[u32; 2]>,
    pub byte_ranges: Vec<[u32; 2]>,
    pub excluded: Option<u32>,
    /// MaskRanks (source, stride, offset)
    pub ranks: Option<[u32; 3]>,
}

/// `PointerTable` (offset, stride, count, indexed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PointerTable {
    pub offset: u32,
    pub stride: u32,
    pub count: u32,
    pub indexed: bool,
}

/// `DescriptorSource::IndirectDescriptor`.
#[derive(Clone, Debug, Default)]
pub struct Indirect {
    pub selector: Option<SelectorRead>,
    pub table_maximum: Option<u32>,
    pub pointer_table: Option<PointerTable>,
    pub table_source: u32,
    pub table_offset: u32,
    pub table_immediate: u32,
    pub table_stride: u32,
    pub table_record_bytes: u32,
    pub table_scalar: bool,
    pub indexed: bool,
    pub signed_count: bool,
    pub workgroup_axis: u32,
    pub workgroup_multiplier: u32,
    pub workgroup_shift: u32,
    pub key_count: Val,
    pub selector_first: Val,
    pub selector_mask: Val,
    pub sources: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct ResourceBlock {
    pub condition: Val,
    pub successors: Vec<u32>,
    pub sources: Vec<u32>,
    pub images: Vec<u32>,
    pub srt_reads: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct BufferResource {
    pub source: u32,
    pub w: [u32; 7],
    pub b: [bool; 8],
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resources: Vec<u32>,
}

impl BufferResource {
    pub fn max_byte_extent(&self) -> u32 {
        self.w[2]
    }
    pub fn read(&self) -> bool {
        self.b[0]
    }
    pub fn raw(&self) -> bool {
        self.b[6]
    }
    pub fn written(&self) -> bool {
        self.b[1]
    }
    pub fn formatted(&self) -> bool {
        self.b[3]
    }
    pub fn scalar(&self) -> bool {
        self.b[4]
    }
    pub fn heap_rows(&self) -> bool {
        self.b[7]
    }
}

#[derive(Clone, Debug, Default)]
pub struct ImageResource {
    pub source: u32,
    pub descriptor_index: u32,
    pub first_use_pc: u32,
    pub resource_class: i32,
    pub numeric_class: i32,
    pub dimension: u32,
    pub mip_mode: i32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    /// read, written, atomic, atomic64, unfiltered_access_only, sample_access_only,
    /// depth_compare, skip_degamma, cube, r128, heap, clamp_half_float
    pub b: [bool; 12],
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resources: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct SamplerResource {
    pub source: u32,
    pub w: [u32; 6],
    pub indirect_resources: Vec<u32>,
    /// force_point_filtering, depth_compare, integer_border, gather_lod
    pub b: [bool; 4],
}

#[derive(Clone, Debug, Default)]
pub struct UniformFillPlan {
    pub kind: i32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub value: u32,
    pub bounded_elements: u32,
    pub values: [Val; 4],
    pub pattern_size: Val,
    pub element_count: Val,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub insts: Vec<Inst>,
    pub stage: i32,
    pub shader_hash: u64,
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub memory_info: Vec<MemoryInfo>,
    pub descriptor_sources: Vec<DescriptorSource>,
    pub selector_groups: Vec<u32>,
    pub control_flow: Vec<ResourceBlock>,
    pub srt_reads: Vec<(Val, u32)>,
    pub source_reads: Vec<(u64, u64)>,
    pub capture_specialization_reads: bool,
    pub srt_plan_complete: bool,
    pub resource_tracking_complete: bool,
    pub buffers: Vec<BufferResource>,
    pub images: Vec<ImageResource>,
    pub samplers: Vec<SamplerResource>,
    pub sampled_pairs: Vec<[u32; 3]>,
    pub uses_heap_rows: bool,
    pub uses_image_heap: bool,
    pub uniform_fill: UniformFillPlan,
}

struct Rd<'a> {
    b: &'a [u8],
    n_insts: usize,
}

type R<T> = Result<T, Error>;

impl Rd<'_> {
    fn take(&mut self, n: usize) -> R<&[u8]> {
        if n > self.b.len() {
            return Err(Error::Decode("truncated plan".into()));
        }
        let (h, t) = self.b.split_at(n);
        self.b = t;
        Ok(h)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> R<bool> {
        Ok(self.u8()? != 0)
    }
    fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().unwrap_or_default(),
        ))
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().unwrap_or_default(),
        ))
    }
    fn i32(&mut self) -> R<i32> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap_or_default(),
        ))
    }
    /// Reader::Count: every element takes at least one byte.
    fn count(&mut self) -> R<usize> {
        let n = self.u32()? as usize;
        if n > self.b.len() {
            return Err(Error::Decode("count beyond the record".into()));
        }
        Ok(n)
    }
    fn vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> R<T>) -> R<Vec<T>> {
        let n = self.count()?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f(self)?);
        }
        Ok(v)
    }
    fn vec_u32(&mut self) -> R<Vec<u32>> {
        self.vec(|r| r.u32())
    }
    fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<Option<T>> {
        if self.bool()? {
            Ok(Some(f(self)?))
        } else {
            Ok(None)
        }
    }
    fn string(&mut self) -> R<()> {
        let n = self.count()?;
        self.take(n)?;
        Ok(())
    }
    fn val(&mut self) -> R<Val> {
        let t = self.u32()?;
        let bits = self.u64()?;
        Ok(match t {
            ty::VOID => Val::Void,
            ty::OPAQUE => {
                if bits as usize >= self.n_insts {
                    return Err(Error::Decode("value refers past the instructions".into()));
                }
                Val::Inst(bits as u32)
            }
            ty::SCALAR_REG | ty::VECTOR_REG => Val::Imm {
                ty: t,
                bits: bits & 0xffff_ffff,
            },
            ty::U1 => Val::Imm {
                ty: t,
                bits: u64::from(bits != 0),
            },
            ty::U8 => Val::Imm {
                ty: t,
                bits: bits & 0xff,
            },
            ty::U16 | ty::F16 => Val::Imm {
                ty: t,
                bits: bits & 0xffff,
            },
            ty::U32 | ty::F32 => Val::Imm {
                ty: t,
                bits: bits & 0xffff_ffff,
            },
            ty::U64 => Val::Imm { ty: t, bits },
            _ => return Err(Error::Decode(format!("value type {t:#x} has no encoding"))),
        })
    }
    fn u32s<const N: usize>(&mut self) -> R<[u32; N]> {
        let mut a = [0; N];
        for x in &mut a {
            *x = self.u32()?;
        }
        Ok(a)
    }
    fn bools<const N: usize>(&mut self) -> R<[bool; N]> {
        let mut a = [false; N];
        for x in &mut a {
            *x = self.bool()?;
        }
        Ok(a)
    }
}

fn selector_read(r: &mut Rd<'_>) -> R<SelectorRead> {
    let source = r.u32()?;
    let w = r.u32s::<8>()?;
    let [global, bitset] = r.bools::<2>()?;
    let rows = r.opt(|r| r.u32s::<2>())?;
    let byte_ranges = r.vec(|r| r.u32s::<2>())?;
    let excluded = r.opt(|r| r.u32())?;
    let ranks = r.opt(|r| r.u32s::<3>())?;
    Ok(SelectorRead {
        source,
        stride: w[0],
        offset: w[1],
        first_record: w[2],
        record_step: w[3],
        maximum: w[4],
        zero_above: w[5],
        bit_offset: w[6],
        bit_mask: w[7],
        global,
        bitset,
        rows,
        byte_ranges,
        excluded,
        ranks,
    })
}

fn indirect(r: &mut Rd<'_>) -> R<Indirect> {
    let selector = r.opt(selector_read)?;
    let table_maximum = r.opt(|r| r.u32())?;
    let pointer_table = r.opt(|r| {
        let w = r.u32s::<3>()?;
        Ok(PointerTable {
            offset: w[0],
            stride: w[1],
            count: w[2],
            indexed: r.bool()?,
        })
    })?;
    let w = r.u32s::<5>()?; // table_source, offset, immediate, stride, record_bytes
    let b = r.bools::<3>()?; // table_scalar, indexed, signed_count
    let wg = r.u32s::<3>()?; // workgroup_axis, multiplier, shift
    let key_count = r.val()?;
    let selector_first = r.val()?;
    let selector_mask = r.val()?;
    let sources = r.vec_u32()?;
    Ok(Indirect {
        selector,
        table_maximum,
        pointer_table,
        table_source: w[0],
        table_offset: w[1],
        table_immediate: w[2],
        table_stride: w[3],
        table_record_bytes: w[4],
        table_scalar: b[0],
        indexed: b[1],
        signed_count: b[2],
        workgroup_axis: wg[0],
        workgroup_multiplier: wg[1],
        workgroup_shift: wg[2],
        key_count,
        selector_first,
        selector_mask,
        sources,
    })
}

/// Decodes `kyty_shader_plan_serialize` bytes.
pub fn decode(bytes: &[u8]) -> R<Plan> {
    let mut r = Rd {
        b: bytes,
        n_insts: 0,
    };
    // IoValues: (opcode, flags) of every instruction, then the arguments.
    let n = r.count()?;
    let mut insts = Vec::with_capacity(n);
    for _ in 0..n {
        let op = r.u16()?;
        let flags = r.u64()?;
        if op as usize >= OPCODES.len() {
            return Err(Error::Decode(format!("opcode {op} out of range")));
        }
        insts.push(Inst {
            op,
            flags,
            ..Default::default()
        });
    }
    r.n_insts = n;
    for inst in insts.iter_mut() {
        if inst.op == super::op::PHI {
            inst.args = r.vec(|r| r.val())?;
            inst.phi_blocks = r.vec_u32()?;
        } else {
            let k = OPCODES[inst.op as usize].2 as usize;
            inst.args = (0..k).map(|_| r.val()).collect::<R<Vec<_>>>()?;
        }
    }
    let stage = r.i32()?;
    let shader_hash = r.u64()?;
    let user_data_base = r.u32()?;
    let user_data_count = r.u32()?;
    let memory_info = r.vec(|r| {
        Ok(MemoryInfo {
            kind: r.i32()?,
            words: r.u32s::<13>()?,
            image_address_components: r.u32()?,
            flags: r.bools::<11>()?,
        })
    })?;
    let descriptor_sources = r.vec(|r| {
        let mut dwords = [Val::Void; 8];
        for d in &mut dwords {
            *d = r.val()?;
        }
        let dword_count = r.u32()?;
        let indirect = r.opt(indirect)?;
        Ok(DescriptorSource {
            dwords,
            dword_count,
            indirect,
        })
    })?;
    let selector_groups = r.vec_u32()?;
    let control_flow = r.vec(|r| {
        Ok(ResourceBlock {
            condition: r.val()?,
            successors: r.vec_u32()?,
            sources: r.vec_u32()?,
            images: r.vec_u32()?,
            srt_reads: r.vec_u32()?,
        })
    })?;
    let srt_reads = r.vec(|r| Ok((r.val()?, r.u32()?)))?;
    let source_reads = r.vec(|r| Ok((r.u64()?, r.u64()?)))?;
    let capture_specialization_reads = r.bool()?;
    let srt_plan_complete = r.bool()?;
    let resource_tracking_complete = r.bool()?;
    // ShaderInfo
    let buffers = r.vec(|r| {
        Ok(BufferResource {
            source: r.u32()?,
            w: r.u32s::<6>()
                .map(|a| [a[0], a[1], a[2], a[3], a[4], a[5], 0])?,
            b: r.bools::<8>()?,
            indirect_root: r.u32()?,
            indirect_mapping_offset: r.u32()?,
            indirect_search_iterations: r.u32()?,
            indirect_resources: r.vec_u32()?,
        })
    })?;
    let images = r.vec(|r| {
        Ok(ImageResource {
            source: r.u32()?,
            descriptor_index: r.u32()?,
            first_use_pc: r.u32()?,
            resource_class: r.i32()?,
            numeric_class: r.i32()?,
            dimension: r.u32()?,
            mip_mode: r.i32()?,
            mip_count: r.u32()?,
            conversion_format: r.u32()?,
            shader_swizzle: r.u32()?,
            srgb_decode: r.u32()?,
            b: r.bools::<12>()?,
            indirect_root: r.u32()?,
            indirect_mapping_offset: r.u32()?,
            indirect_search_iterations: r.u32()?,
            indirect_resources: r.vec_u32()?,
        })
    })?;
    let samplers = r.vec(|r| {
        Ok(SamplerResource {
            source: r.u32()?,
            w: r.u32s::<5>().map(|a| [a[0], a[1], a[2], a[3], a[4], 0])?,
            indirect_resources: r.vec_u32()?,
            b: r.bools::<4>()?,
        })
    })?;
    let sampled_pairs = r.vec(|r| r.u32s::<3>())?;
    let _address_bases = r.vec(|r| r.u32s::<2>())?;
    let _user_address_bases = r.vec(|r| r.u32s::<2>())?;
    let _ray_query_tlases = r.vec(|r| r.u32s::<2>())?;
    let _inputs = r.vec(|r| {
        let _ = r.u32s::<3>()?;
        r.string()?;
        r.bool()
    })?;
    let _outputs = r.vec(|r| {
        let _ = r.u32s::<3>()?;
        r.string()
    })?;
    let _user_data_registers = r.vec_u32()?;
    r.take(32)?; // vertex_fetch_components
    let _ = r.u32s::<2>()?; // vertex/instance offset sgpr
    let flags = r.bools::<33>()?;
    let uses_heap_rows = flags[2];
    let uses_image_heap = flags[7];
    // UniformFillPlan
    let kind = r.i32()?;
    let resource = r.u32()?;
    let group_stride = r.u32s::<3>()?;
    let [words, value, bounded_elements] = r.u32s::<3>()?;
    let mut values = [Val::Void; 4];
    for v in &mut values {
        *v = r.val()?;
    }
    let pattern_size = r.val()?;
    let element_count = r.val()?;
    if !r.b.is_empty() {
        return Err(Error::Decode(format!("{} bytes after the plan", r.b.len())));
    }
    Ok(Plan {
        insts,
        stage,
        shader_hash,
        user_data_base,
        user_data_count,
        memory_info,
        descriptor_sources,
        selector_groups,
        control_flow,
        srt_reads,
        source_reads,
        capture_specialization_reads,
        srt_plan_complete,
        resource_tracking_complete,
        buffers,
        images,
        samplers,
        sampled_pairs,
        uses_heap_rows,
        uses_image_heap,
        uniform_fill: UniformFillPlan {
            kind,
            resource,
            group_stride,
            words,
            value,
            bounded_elements,
            values,
            pattern_size,
            element_count,
        },
    })
}
