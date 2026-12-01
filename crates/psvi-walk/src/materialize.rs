//! Fixed materialization rules: walked descriptor words to resources and the specialization that
//! selects the module. Port of the reference's `MaterializeResources`
//! (ResourceMaterialization.cpp:2021-2267) and `BuildResourceSpecialization` (:1313-1582); the
//! indirect-descriptor paths are in [`crate::indirect`].

use crate::exec::{Config, WalkError, WalkMemory};
use crate::format::{self, BufferFormat as F, image_type};
use crate::indirect::{self, Kind, Scratch};
use crate::program::{INVALID, Program, Walked as WalkedValue, image_class};

/// A descriptor as the reference hands it out (`DescriptorValue`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Descriptor {
    pub dwords: [u32; 8],
    pub count: u32,
}

impl Descriptor {
    pub(crate) fn empty(count: u32) -> Self {
        Self {
            dwords: [0; 8],
            count,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferSpec {
    pub packed_stride: u32,
    pub descriptor_format: u32,
    pub descriptor_swizzle: u32,
    pub zero_stride_oob: bool,
    pub scalar_empty: bool,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub heap_rows: bool,
}

impl Default for BufferSpec {
    fn default() -> Self {
        Self {
            packed_stride: 0,
            descriptor_format: 0,
            descriptor_swizzle: BUFFER_IDENTITY,
            zero_stride_oob: false,
            scalar_empty: false,
            indirect_root: NO_INDIRECT,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
            heap_rows: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpec {
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub cube: bool,
    pub skip_degamma: bool,
    pub fmask: bool,
    pub heap: bool,
    pub clamp_half_float: bool,
}

impl Default for ImageSpec {
    fn default() -> Self {
        Self {
            numeric_class: 0,
            dimension: 0,
            mip_count: 1,
            conversion_format: 0,
            shader_swizzle: IDENTITY_SWIZZLE,
            srgb_decode: 0,
            indirect_root: NO_INDIRECT,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
            cube: false,
            skip_degamma: false,
            fmask: false,
            heap: false,
            clamp_half_float: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerSpec {
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
}

impl Default for SamplerSpec {
    fn default() -> Self {
        Self {
            indirect_root: NO_INDIRECT,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
        }
    }
}

/// `ResourceSpecialization`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Specialization {
    pub buffers: Vec<BufferSpec>,
    pub images: Vec<ImageSpec>,
    pub samplers: Vec<SamplerSpec>,
}

impl Specialization {
    /// The reference's serialization (ir/Serialize.h: u32 counts, fields in order, bools as one
    /// byte, little endian).
    pub fn encode_into(&self, o: &mut Vec<u8>) {
        let n = 12 + 27 * self.buffers.len() + 41 * self.images.len() + 12 * self.samplers.len();
        o.clear();
        o.resize(n, 0);
        let mut w = Wr { o, at: 0 };
        w.u(self.buffers.len() as u32);
        for b in &self.buffers {
            w.u(b.packed_stride);
            w.u(b.descriptor_format);
            w.u(b.descriptor_swizzle);
            w.b(b.zero_stride_oob);
            w.b(b.scalar_empty);
            w.u(b.indirect_root);
            w.u(b.indirect_mapping_offset);
            w.u(b.indirect_search_iterations);
            w.b(b.heap_rows);
        }
        w.u(self.images.len() as u32);
        for i in &self.images {
            for v in [
                i.numeric_class,
                i.dimension,
                i.mip_count,
                i.conversion_format,
                i.shader_swizzle,
                i.srgb_decode,
                i.indirect_root,
                i.indirect_mapping_offset,
                i.indirect_search_iterations,
            ] {
                w.u(v);
            }
            for b in [i.cube, i.skip_degamma, i.fmask, i.heap, i.clamp_half_float] {
                w.b(b);
            }
        }
        w.u(self.samplers.len() as u32);
        for s in &self.samplers {
            w.u(s.indirect_root);
            w.u(s.indirect_mapping_offset);
            w.u(s.indirect_search_iterations);
        }
        debug_assert_eq!(w.at, n);
    }
}

/// Writes little-endian fields into a pre-sized buffer.
struct Wr<'a> {
    o: &'a mut [u8],
    at: usize,
}

impl Wr<'_> {
    #[inline(always)]
    fn u(&mut self, v: u32) {
        if let Some(d) = self.o.get_mut(self.at..self.at + 4) {
            d.copy_from_slice(&v.to_le_bytes());
        }
        self.at += 4;
    }
    #[inline(always)]
    fn b(&mut self, v: bool) {
        if let Some(d) = self.o.get_mut(self.at) {
            *d = u8::from(v);
        }
        self.at += 1;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UniformFillOut {
    pub kind: u32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub value: u32,
    pub bounded_elements: u32,
}

/// A runtime-indexed indirect buffer table (`ResourceSnapshot::IndirectBufferTable`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndirectTable {
    pub root_resource: u32,
    pub header_word: u32,
    pub entries: Vec<Descriptor>,
    pub class_index: Vec<u32>,
}

/// An image-heap request (`ImageHeapRequest` with the C interface's root identity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapRequest {
    pub base: u64,
    pub size: u64,
    pub step: u64,
    pub first: u64,
    pub count: u64,
    /// The image root's index.
    pub root_image: u32,
    /// `HeapRootKey`: dimension | unfiltered << 8 | depth compare << 9 | r128 << 10 | valid bit 31.
    pub root_key: u32,
}

/// The host's resident image heap (`ImageHeapSource`). Called synchronously during a walk.
pub trait ImageHeap {
    /// `None`: the table is not resident. Otherwise (slot-word address, slot count), with one
    /// representative descriptor per kind appended to `kinds` (empty on entry).
    fn acquire(&self, request: &HeapRequest, kinds: &mut Vec<Descriptor>) -> Option<(u64, u32)>;
    /// Asked after `acquire` declined: true when the caller will discard this walk's result
    /// whatever it is (a speculative walk that missed its frozen heap answer and will be redone
    /// against the live heap). The walk then stops with [`WalkError::Discarded`] instead of
    /// materializing the whole table without the heap (one bulk read of the descriptor heap,
    /// often MiBs, and a scan of every entry: the frame-path stall it caused). Default: false.
    fn walk_discarded(&self) -> bool {
        false
    }
}

/// GPU-reported buffer heap rows (`HeapRowSource`). Called synchronously during a walk.
pub trait HeapRows {
    /// The report bit of row 0, with the reported rows appended to `rows` (empty on entry);
    /// `None` when the root cannot report.
    fn acquire(&self, shader: u64, source: u32, count: u64, rows: &mut Vec<u32>) -> Option<u32>;
    /// A reported row that cannot be bound.
    fn reject(&self, _shader: u64, _source: u32, _row: u32, _value: &Descriptor, _reason: &str) {}
}

/// Materialized results (kept in the walk context, reused between walks).
#[derive(Default)]
pub struct Materialized {
    pub buffers: Vec<Descriptor>,
    pub images: Vec<Descriptor>,
    pub samplers: Vec<Descriptor>,
    pub spec: Specialization,
    pub spec_bytes: Vec<u8>,
    pub spec_reads: Vec<(u64, u64)>,
    pub uniform_fill: UniformFillOut,
    pub tables: Vec<IndirectTable>,
    pub(crate) scratch: Scratch,
}

/// What the walk body left for the rules.
pub struct Walked<'a> {
    /// sources, then images
    pub active: &'a [u8],
    pub desc: &'a [[u32; 8]],
    pub desc_known: &'a [bool],
    pub outputs: &'a [u64],
    /// coalesced loads in walk order (expanding them gives the load addresses in order)
    pub ranges: &'a [(u64, u32)],
    pub user_data: &'a [u32],
    /// Specialization reads are reported.
    pub capture: bool,
}

/// The host side of the rules (memory for table reads, heap, rows, dispatch facts).
pub struct Env<'a> {
    pub mem: &'a dyn WalkMemory,
    pub heap: Option<&'a dyn ImageHeap>,
    pub rows: Option<&'a dyn HeapRows>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
}

pub(crate) const NO_INDIRECT: u32 = u32::MAX;
const RUNTIME_STRIDE: u32 = 1 << 31;
pub(crate) const IDENTITY_SWIZZLE: u32 = 0xfac;
pub(crate) const BUFFER_IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);

pub(crate) fn fail(m: &'static str) -> WalkError {
    WalkError::Failed(m)
}

/// `WalkedValue`: an immediate or a walked output that fits 32 bits.
pub(crate) fn walked(w: &Walked<'_>, v: WalkedValue) -> Option<u32> {
    match v {
        WalkedValue::Empty => None,
        WalkedValue::Imm(x) => x,
        WalkedValue::Output(i) => {
            let b = *w.outputs.get(i as usize)?;
            (b <= u64::from(u32::MAX)).then_some(b as u32)
        }
    }
}

/// `WalkedDescriptor`: the words of a gated source the walk evaluated.
pub(crate) fn walked_descriptor(p: &Program, w: &Walked<'_>, source: u32) -> Option<Descriptor> {
    let s = p.sources.get(source as usize)?;
    if !w.desc_known[source as usize] {
        return None;
    }
    let mut d = Descriptor::empty(s.count);
    d.dwords[..s.count as usize].copy_from_slice(&w.desc[source as usize][..s.count as usize]);
    Some(d)
}

fn evaluate(p: &Program, w: &Walked<'_>, source: u32) -> Result<Descriptor, WalkError> {
    let s = p
        .sources
        .get(source as usize)
        .ok_or(fail("descriptor source"))?;
    if w.active[source as usize] != 0 {
        return walked_descriptor(p, w, source).ok_or(fail("descriptor evaluation"));
    }
    Ok(Descriptor::empty(s.count))
}

/// The memory side of the rules: table reads (captured as specialization reads).
pub(crate) struct Reader<'a> {
    pub mem: &'a dyn WalkMemory,
    pub capture: bool,
}

const ADDRESS_MASK: u64 = 0x0000_ffff_ffff_ffff;

impl Reader<'_> {
    /// ReadTable (:242-257).
    pub fn table(
        &self,
        reads: &mut Vec<(u64, u64)>,
        base: u64,
        size: u64,
        offset: u64,
        words: &mut [u32],
    ) -> bool {
        let avail = if offset < size { (size - offset) / 4 } else { 0 };
        let count = (words.len() as u64).min(avail) as usize;
        words[count..].fill(0);
        if count == 0 {
            return true;
        }
        if base > ADDRESS_MASK || offset > ADDRESS_MASK - base {
            return false;
        }
        let address = base + offset;
        let bytes = 4 * count as u64;
        if bytes - 1 > ADDRESS_MASK - address || !self.mem.read_dwords(address, &mut words[..count])
        {
            return false;
        }
        if self.capture {
            reads.push((address, bytes));
        }
        true
    }

    /// ReadScalarTable (:259-262).
    pub fn scalar(
        &self,
        reads: &mut Vec<(u64, u64)>,
        base: u64,
        size: u64,
        offset: u64,
        words: &mut [u32],
    ) -> bool {
        self.table(reads, base & ADDRESS_MASK & !3, size, offset & !3, words)
    }
}

/// `ShaderBufferResource` accessors over a V#.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Vs(pub [u32; 4]);

impl Vs {
    pub fn decode(d: &Descriptor) -> Option<Vs> {
        (d.count == 4).then(|| Vs([d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]]))
    }
    pub fn stride(self) -> u32 {
        (self.0[1] >> 16) & 0x3fff
    }
    pub fn swizzle(self) -> bool {
        self.0[1] >> 31 != 0
    }
    pub fn records(self) -> u32 {
        self.0[2]
    }
    pub fn size(self) -> u64 {
        if self.stride() == 0 {
            u64::from(self.records())
        } else {
            u64::from(self.stride()) * u64::from(self.records())
        }
    }
    pub fn dst_sel(self) -> u32 {
        self.0[3] & 0xfff
    }
    pub fn add_tid(self) -> bool {
        (self.0[3] >> 23) & 1 != 0
    }
    pub fn index_stride(self) -> u32 {
        (self.0[3] >> 21) & 3
    }
    pub fn packed_stride(self) -> u32 {
        self.stride()
            | (u32::from(self.swizzle()) << 14)
            | (self.index_stride() << 16)
            | (u32::from(self.add_tid()) << 20)
    }
    pub fn base48(self) -> u64 {
        (u64::from(self.0[0]) | (u64::from(self.0[1]) << 32)) & ADDRESS_MASK
    }
    pub fn format(self) -> u32 {
        (self.0[3] >> 12) & 0x7f
    }
    pub fn oob(self) -> u32 {
        (self.0[3] >> 28) & 3
    }
    pub fn ty(self) -> u32 {
        (self.0[3] >> 30) & 3
    }
}

pub(crate) fn materialize(
    p: &Program,
    w: &Walked<'_>,
    env: &Env<'_>,
    cfg: &Config,
    flat: &mut Vec<u32>,
    out: &mut Materialized,
) -> Result<(), WalkError> {
    let Materialized {
        buffers,
        images,
        samplers,
        spec,
        spec_bytes,
        spec_reads,
        uniform_fill,
        tables,
        scratch,
    } = out;
    scratch.begin(p);
    // MaterializeResources :2034-2053: source reads, then (captured) walker loads, then the
    // indirect-argument and table reads in the order the rules make them.
    spec_reads.clear();
    spec_reads.extend_from_slice(&p.source_reads);
    if w.capture {
        for &(a, n) in w.ranges {
            spec_reads.extend((0..u64::from(n / 4)).map(|k| (a + 4 * k, 4)));
        }
    }
    let rd = Reader {
        mem: env.mem,
        capture: w.capture,
    };
    let mut workgroup_counts = env.workgroup_counts;
    if env.indirect_args_address != 0
        && p.workgroup_sources
            .iter()
            .any(|&s| w.active[s as usize] != 0)
    {
        let a = env.indirect_args_address;
        let mut wg = [0u32; 3];
        if a & 3 != 0 || !rd.table(spec_reads, a, 12, 0, &mut wg) {
            return Err(fail("indirect dispatch arguments unreadable"));
        }
        workgroup_counts = Some(wg);
    }
    // Uniform fill (:2054-2071).
    let fill = &p.uniform_fill;
    *uniform_fill = UniformFillOut::default();
    let mut words = fill.words;
    let mut uf = words != 0;
    if uf && fill.pattern_size != WalkedValue::Empty {
        match walked(w, fill.pattern_size) {
            Some(x) if (1..=4).contains(&x) => words = x,
            _ => uf = false,
        }
    }
    let mut elements = 0;
    if uf && fill.element_count != WalkedValue::Empty {
        match walked(w, fill.element_count) {
            Some(x) if x != 0 => elements = x,
            _ => uf = false,
        }
    }
    if uf && words > 4 {
        return Err(WalkError::Uncovered("uniform fill wider than four words"));
    }
    let mut stored = [0u32; 4];
    for i in 0..words as usize {
        if !uf {
            break;
        }
        match walked(w, fill.values[i]) {
            Some(x) => {
                stored[i] = x;
                uf = x == stored[0];
            }
            None => uf = false,
        }
    }
    if uf {
        *uniform_fill = UniformFillOut {
            kind: fill.kind,
            resource: fill.resource,
            group_stride: fill.group_stride,
            words: fill.words,
            value: stored[0],
            bounded_elements: elements,
        };
    }
    let mut ix = indirect::Cx {
        p,
        w,
        rd,
        heap: env.heap,
        rows: env.rows,
        workgroup_counts,
        cfg,
        flat,
        reads: spec_reads,
        tables,
        sc: scratch,
    };
    // Buffers (:2089-2159).
    let mut validate_buffer_keys = false;
    ix.tables.clear();
    let nb = p.buffers.len();
    buffers.clear();
    buffers.resize(nb, Descriptor::default());
    spec.buffers.clear();
    spec.buffers.resize(nb, BufferSpec::default());
    let mut i = 0;
    while i < buffers.len() {
        let base_index = if i < nb {
            i
        } else {
            spec.buffers[i].indirect_root as usize
        };
        let base = p.buffers.get(base_index).ok_or(fail("buffer root"))?;
        let mut direct = false;
        if i < nb {
            let src = p
                .sources
                .get(base.source as usize)
                .ok_or(fail("buffer source"))?;
            if src.indirect != INVALID {
                buffers[i] = Descriptor::empty(4);
                if w.active[base.source as usize] != 0 {
                    ix.material(
                        Kind::Buffer,
                        base.source,
                        i as u32,
                        4,
                        4,
                        buffers,
                        &mut spec.buffers,
                        None,
                        true,
                        Some(&mut validate_buffer_keys),
                    )?;
                }
            } else {
                buffers[i] = evaluate(p, w, base.source)?;
                direct = true;
            }
        }
        let d = &mut buffers[i];
        if d.count != 4 {
            return Err(fail("buffer descriptor has invalid width"));
        }
        if (d.dwords[3] >> 30) & 3 != 0 {
            d.dwords = [0; 8];
        }
        let v = Vs::decode(d).unwrap_or_default();
        let mut packed = v.packed_stride();
        let stride = packed & 0x3fff;
        let swizzle = stride != 0 && (packed >> 14) & 1 != 0;
        if stride == 0 {
            packed &= !((1 << 14) | (3 << 16));
        } else if !swizzle {
            packed &= !(3 << 16);
        }
        let b = &mut spec.buffers[i];
        b.packed_stride = if direct {
            (packed & !0x3fff) | RUNTIME_STRIDE
        } else {
            packed
        };
        b.descriptor_format = if base.formatted { v.format() } else { 0 };
        b.descriptor_swizzle = if base.formatted {
            v.dst_sel()
        } else {
            BUFFER_IDENTITY
        };
        b.zero_stride_oob =
            v.oob() == 0 && stride == 0 && !(direct && !base.scalar && !base.written);
        b.scalar_empty = base.scalar && v.size() == 0;
        i += 1;
    }
    if validate_buffer_keys {
        // :2160-2177: only the resolved destinations can write.
        for (i, d) in buffers.iter().enumerate() {
            let root = if i < nb {
                i
            } else {
                spec.buffers[i].indirect_root as usize
            };
            let r = p.buffers.get(root).ok_or(fail("buffer root"))?;
            if r.written && indirect::write_overlaps(r, d, ix.reads) {
                return Err(fail("buffer write overlaps its descriptor selection"));
            }
        }
        for t in ix.tables.iter() {
            let r = p
                .buffers
                .get(t.root_resource as usize)
                .ok_or(fail("buffer root"))?;
            if r.written && t.entries.iter().any(|e| indirect::write_overlaps(r, e, ix.reads)) {
                return Err(fail("buffer write overlaps its descriptor selection"));
            }
        }
    }
    // Images (:2178-2228).
    let ni = p.images.len();
    images.clear();
    images.resize(ni, Descriptor::default());
    spec.images.clear();
    for im in &p.images {
        spec.images.push(ImageSpec {
            numeric_class: im.numeric_class,
            dimension: im.dimension,
            mip_count: im.mip_count,
            conversion_format: im.conversion_format,
            shader_swizzle: im.shader_swizzle,
            indirect_root: im.indirect_root,
            indirect_mapping_offset: im.indirect_mapping_offset,
            indirect_search_iterations: im.indirect_search_iterations,
            cube: im.cube,
            ..Default::default()
        });
    }
    for (i, im) in p.images.iter().enumerate() {
        let src = p
            .sources
            .get(im.source as usize)
            .ok_or(fail("image source"))?;
        if src.indirect != INVALID {
            images[i] = Descriptor::empty(8);
            if w.active[im.source as usize] == 0 || w.active[p.sources.len() + i] == 0 {
                continue;
            }
            ix.material(
                Kind::Image,
                im.source,
                i as u32,
                8,
                if im.r128 { 4 } else { 8 },
                images,
                &mut spec.images,
                Some(buffers),
                false,
                None,
            )?;
        } else {
            images[i] = evaluate(p, w, im.source)?;
            if w.active[p.sources.len() + i] == 0 || !valid_image(&images[i], im.r128) {
                images[i].dwords = [0; 8];
            }
        }
    }
    // Samplers (:2229-2264).
    let ns = p.samplers.len();
    samplers.clear();
    samplers.resize(ns, Descriptor::default());
    spec.samplers.clear();
    spec.samplers.resize(ns, SamplerSpec::default());
    let mut i = 0;
    while i < samplers.len() {
        let base_index = if i < ns {
            i
        } else {
            spec.samplers[i].indirect_root as usize
        };
        let base = p.samplers.get(base_index).ok_or(fail("sampler root"))?;
        if i < ns {
            let mut source = base.source;
            let src = p
                .sources
                .get(source as usize)
                .ok_or(fail("sampler source"))?;
            let ind = p.indirect.get(src.indirect as usize);
            match ind {
                Some(ind) if ind.sources.is_empty() => {
                    samplers[i] = Descriptor::empty(4);
                    if w.active[source as usize] != 0 {
                        ix.material(
                            Kind::Sampler,
                            source,
                            i as u32,
                            4,
                            4,
                            samplers,
                            &mut spec.samplers,
                            Some(buffers),
                            false,
                            None,
                        )?;
                    }
                }
                _ => {
                    if let Some(ind) = ind {
                        source = ind.sources[0];
                    }
                    samplers[i] = evaluate(p, w, source)?;
                }
            }
        }
        if base.gather_lod {
            let d = &samplers[i];
            let control = d.dwords[2];
            let filter = (control >> 26) & 3;
            let perf_mip = (d.dwords[1] >> 24) & 15;
            if filter > 2 || (filter != 0 && control & 0xfffff != 0) || (filter == 2 && perf_mip != 0)
            {
                return Err(fail("explicit-LOD gather sampler"));
            }
        }
        i += 1;
    }
    let flat = &*ix.flat;
    image_specialization(p, cfg, flat, images, samplers, spec)?;
    spec.encode_into(spec_bytes);
    Ok(())
}

pub(crate) fn null_image(d: &Descriptor) -> bool {
    d.dwords[0] == 0 && d.dwords[1] & 0xff == 0
}

pub(crate) fn image_type_of(d: &Descriptor) -> u32 {
    (d.dwords[3] >> 28) & 0xf
}

/// ValidImageDescriptor (:115-150).
pub fn valid_image(d: &Descriptor, r128: bool) -> bool {
    let w = &d.dwords;
    if w[1] & 0x2000_0000 != 0
        || w[2] & 0x7000_3000 != 0
        || (!r128
            && (w[4] & 0xe000_e000 != 0 || w[5] & 0xf900_0000 != 0 || w[6] & 0x0000_7b00 != 0))
    {
        return false;
    }
    let ty = image_type_of(d);
    let fmt = (w[1] >> 20) & 0x1ff;
    if ty < image_type::COLOR_1D || fmt == 0 || fmt > F::Bc7Srgb as u32 {
        return false;
    }
    if r128
        && ty != image_type::COLOR_1D
        && ty != image_type::COLOR_2D
        && ty != image_type::COLOR_2D_MSAA
    {
        return false;
    }
    if !format::valid_image_swizzle(w[3] & 0xfff) {
        return false;
    }
    let array = matches!(
        ty,
        image_type::COLOR_1D_ARRAY
            | image_type::COLOR_2D_ARRAY
            | image_type::COLOR_2D_MSAA_ARRAY
            | image_type::CUBE
    );
    if array && ((w[4] >> 16) & 0x1fff) > (w[4] & 0x1fff) {
        return false;
    }
    let base = (w[3] >> 12) & 0xf;
    let last = (w[3] >> 16) & 0xf;
    if ty == image_type::COLOR_2D_MSAA || ty == image_type::COLOR_2D_MSAA_ARRAY {
        let max_mip = (w[5] >> 4) & 0xf;
        return base == 0 && (1..=3).contains(&last) && (r128 || max_mip == last);
    }
    base <= last
}

/// `Decoder::ImageDimension` values.
pub(crate) mod dim {
    pub const UNKNOWN: u32 = 0;
    pub const D1: u32 = 1;
    pub const D1_ARRAY: u32 = 2;
    pub const D2: u32 = 3;
    pub const D3: u32 = 4;
    pub const D2_ARRAY: u32 = 5;
    pub const D2_MSAA: u32 = 6;
    pub const D2_MSAA_ARRAY: u32 = 7;
}

/// DescriptorDimension (:72-100).
pub(crate) fn descriptor_dimension(d: &Descriptor, requested: u32) -> u32 {
    let is_array = matches!(
        requested,
        dim::D1_ARRAY | dim::D2_ARRAY | dim::D2_MSAA_ARRAY
    );
    match image_type_of(d) {
        image_type::COLOR_1D => dim::D1,
        image_type::COLOR_1D_ARRAY => {
            if is_array {
                dim::D1_ARRAY
            } else {
                dim::D1
            }
        }
        image_type::COLOR_3D => dim::D3,
        image_type::CUBE => dim::D2_ARRAY,
        image_type::COLOR_2D_ARRAY => {
            if is_array {
                dim::D2_ARRAY
            } else {
                dim::D2
            }
        }
        image_type::COLOR_2D_MSAA_ARRAY => {
            if is_array {
                dim::D2_MSAA_ARRAY
            } else {
                dim::D2_MSAA
            }
        }
        image_type::COLOR_2D => dim::D2,
        image_type::COLOR_2D_MSAA => dim::D2_MSAA,
        _ => dim::UNKNOWN,
    }
}

fn mip_count(dynamic: bool, d: &Descriptor) -> u32 {
    if !dynamic || null_image(d) {
        return 1;
    }
    let base = (d.dwords[3] >> 12) & 0xf;
    let last = (d.dwords[3] >> 16) & 0xf;
    last.wrapping_sub(base).wrapping_add(1)
}

/// `TextureNumericClass`
mod class {
    pub const UNSUPPORTED: u32 = 0;
    pub const FLOAT: u32 = 1;
    pub const UINT: u32 = 2;
    pub const SINT: u32 = 3;
}

/// ValidatePackedUnormSampling (:171-203).
fn packed_unorm_ok(p: &Program, images: &[Descriptor], samplers: &[Descriptor], image: usize) -> bool {
    let t = &images[image].dwords;
    let ty = (t[3] >> 28) & 0xf;
    let (base, last) = ((t[3] >> 12) & 0xf, (t[3] >> 16) & 0xf);
    if ty != image_type::COLOR_2D
        || base != last
        || (t[1] >> 8) & 0xfff != 0
        || (t[5] >> 23) & 1 != 0
    {
        return false;
    }
    for &(im, sm) in &p.sampled_pairs {
        if im as usize != image {
            continue;
        }
        let Some(s) = samplers.get(sm as usize) else {
            return false;
        };
        let indirect = p
            .samplers
            .get(sm as usize)
            .and_then(|r| p.sources.get(r.source as usize))
            .is_none_or(|s| s.indirect != INVALID);
        if indirect {
            return false;
        }
        let f = &s.dwords;
        let (linear, clamp) = (1, 2);
        if (f[2] >> 20) & 3 != linear
            || (f[2] >> 22) & 3 != linear
            || f[0] & 7 != clamp
            || (f[0] >> 3) & 7 != clamp
            || (f[0] >> 15) & 1 != 0
            || (f[0] >> 9) & 7 != 0
            || (f[0] >> 29) & 3 != 0
            || f[1] & 0xfff != 0
            || (f[0] >> 20) & 1 != 0
            || (f[0] >> 27) & 1 != 0
            || f[0] & (1 << 19) != 0
        {
            return false;
        }
    }
    true
}

/// BuildResourceSpecialization (:1313-1582).
#[allow(clippy::needless_range_loop)]
fn image_specialization(
    p: &Program,
    cfg: &Config,
    flat: &[u32],
    images: &mut Vec<Descriptor>,
    samplers: &[Descriptor],
    spec: &mut Specialization,
) -> Result<(), WalkError> {
    let ni = p.images.len();
    let skips_degamma = |base: usize| {
        p.sampled_pairs.iter().any(|&(im, sm)| {
            im as usize == base
                && samplers
                    .get(sm as usize)
                    .is_some_and(|s| s.dwords[0] >> 31 != 0)
        })
    };
    for i in 0..spec.images.len() {
        let d = images[i];
        let mut image = spec.images[i];
        let base_index = if i < ni {
            i
        } else {
            image.indirect_root as usize
        };
        let base = p.images.get(base_index).ok_or(fail("image root"))?;
        if base.class == image_class::NONE || (base.atomic && base.class != image_class::STORAGE) {
            return Err(fail("image resource has an invalid class"));
        }
        image.mip_count = mip_count(base.mip_dynamic, &d);
        if null_image(&d) {
            image.numeric_class = if base.atomic {
                class::UINT
            } else {
                class::FLOAT
            };
            spec.images[i] = image;
            continue;
        }
        let ddim = descriptor_dimension(&d, base.dimension);
        if ddim == dim::UNKNOWN {
            return Err(fail("image descriptor has an unsupported type"));
        }
        let fmt = (d.dwords[1] >> 20) & 0x1ff;
        let emulated_atomic = base.atomic
            && !base.atomic64
            && fmt == F::K8UInt as u32
            && image.indirect_root == NO_INDIRECT
            && !image.heap
            && p
                .sources
                .get(base.source as usize)
                .is_some_and(|s| s.indirect == INVALID);
        let atomic_format = if base.atomic64 {
            fmt == F::K32_32UInt as u32
                || fmt == F::K32_32SInt as u32
                || fmt == F::K32_32Float as u32
        } else {
            fmt == F::K32UInt as u32 || fmt == F::K32SInt as u32 || fmt == F::K32Float as u32
        };
        if base.atomic && !emulated_atomic && !atomic_format {
            images[i].dwords = [0; 8];
            image.mip_count = mip_count(base.mip_dynamic, &images[i]);
            image.numeric_class = class::UINT;
            spec.images[i] = image;
            continue;
        }
        image.dimension = ddim;
        image.cube = image_type_of(&d) == image_type::CUBE;
        let storage = base.class == image_class::STORAGE;
        image.fmask = format::is_fmask(fmt);
        if image.fmask
            && (storage
                || base.depth_compare
                || image.indirect_root != NO_INDIRECT
                || p.sampled_pairs.iter().any(|&(im, _)| im as usize == i))
        {
            return Err(fail("FMASK requires a direct image load"));
        }
        let depth_bits = !storage
            && base.unfiltered_access_only
            && fmt == F::K16UInt as u32
            && (d.dwords[3] >> 20) & 0x1f == format::TILE_DEPTH;
        image.conversion_format = if depth_bits || format::remap_texture(fmt) != fmt {
            fmt
        } else {
            0
        };
        image.skip_degamma = format::is_srgb(fmt) && skips_degamma(base_index);
        if !storage
            && !base.depth_compare
            && !image.skip_degamma
            && image.indirect_root == NO_INDIRECT
            && (fmt == F::K8Srgb as u32 || fmt == F::K8_8Srgb as u32)
        {
            image.srgb_decode = fmt;
        }
        // RawSignedStorageFormat
        let raw_sint =
            if base.class != image_class::STORAGE || !base.written || base.read || base.atomic {
                0
            } else if fmt == F::K32SInt as u32 {
                F::K32UInt as u32
            } else if fmt == F::K16SInt as u32 {
                F::K16UInt as u32
            } else {
                0
            };
        let raw_sint_storage = raw_sint != 0;
        if raw_sint == F::K16UInt as u32 {
            image.conversion_format = fmt;
        }
        let swizzle = d.dwords[3] & 0xfff;
        if image.conversion_format != 0
            || (storage
                && (image.indirect_root != NO_INDIRECT || swizzle != format::fill_swizzle(fmt)))
        {
            image.shader_swizzle = swizzle;
        }
        image.numeric_class = format::sampled_numeric_class(if depth_bits {
            F::K16UNorm as u32
        } else {
            format::remap_texture(fmt)
        });
        if !storage && fmt == F::K11_11_10UNorm as u32 {
            if image.indirect_root != NO_INDIRECT {
                return Err(fail("packed UNorm sampling requires a direct image"));
            }
            if p.sampled_pairs.iter().any(|&(im, _)| im as usize == i)
                && !packed_unorm_ok(p, images, samplers, i)
            {
                return Err(fail("packed UNorm sampling"));
            }
        }
        if emulated_atomic {
            image.conversion_format = fmt;
            image.shader_swizzle = IDENTITY_SWIZZLE;
        }
        if storage {
            if !base.atomic
                && ((!raw_sint_storage && image.numeric_class == class::SINT)
                    || image.numeric_class == class::UNSUPPORTED)
            {
                return Err(fail("storage image uses an unsupported format"));
            }
            if raw_sint_storage || base.atomic {
                image.numeric_class = class::UINT;
            }
            image.clamp_half_float = cfg.f16_store_clamp
                && base.written
                && !base.atomic
                && image.numeric_class == class::FLOAT
                && (fmt == F::K16Float as u32
                    || fmt == F::K16_16Float as u32
                    || fmt == F::K16_16_16_16Float as u32);
        } else if image.numeric_class == class::UNSUPPORTED
            || (base.depth_compare && image.numeric_class != class::FLOAT)
        {
            return Err(fail("sampled image uses an unsupported format"));
        }
        spec.images[i] = image;
    }
    // Indirect roots: the candidates of one table must share the module (:1486-1579).
    for root_index in 0..spec.images.len() {
        let root = spec.images[root_index];
        if root.indirect_root as usize != root_index {
            continue;
        }
        let mo = root.indirect_mapping_offset as usize;
        let key_count = flat.get(mo).copied().unwrap_or(0);
        let mapping_words = if root.heap {
            3
        } else {
            1 + key_count as usize * if root.indirect_search_iterations == 0 { 1 } else { 2 }
        };
        if key_count == 0 || mo + mapping_words > flat.len() {
            return Err(fail("indirect image specialization has an invalid key mapping"));
        }
        let mut exemplar = None;
        let mut count = 0;
        for (r, s) in spec.images.iter().enumerate() {
            if s.indirect_root as usize != root_index {
                continue;
            }
            count += 1;
            if exemplar.is_none() && !null_image(&images[r]) {
                exemplar = Some(r);
            }
        }
        let (Some(ex), true) = (exemplar, count >= 2) else {
            return Err(fail("indirect image specialization has no typed candidate"));
        };
        let class_spec = spec.images[ex];
        let base = p.images.get(root_index).ok_or(fail("image root"))?;
        let storage_swizzle = base.unfiltered_access_only && base.class == image_class::STORAGE;
        let is_2d = |d: u32| d == dim::D2 || d == dim::D2_ARRAY;
        let is_1d_or_2d = |d: u32| d == dim::D1 || d == dim::D2;
        let leading = |d: u32, v: &Descriptor| {
            let sliced = image_type_of(v) == image_type::COLOR_2D_ARRAY
                && (v.dwords[4] & 0x1fff) != ((v.dwords[4] >> 16) & 0x1fff);
            !sliced && (d == dim::D2 || d == base.dimension)
        };
        let leading_coordinates = (base.dimension == dim::D2 || base.dimension == dim::D3)
            && leading(class_spec.dimension, &images[ex])
            && !base.lod_sampled;
        for c in 0..spec.images.len() {
            if spec.images[c].indirect_root as usize != root_index {
                continue;
            }
            let null = null_image(&images[c]);
            let image = &mut spec.images[c];
            if null {
                image.numeric_class = class_spec.numeric_class;
                image.dimension = class_spec.dimension;
                image.mip_count = class_spec.mip_count;
                image.conversion_format = class_spec.conversion_format;
                image.shader_swizzle = class_spec.shader_swizzle;
                image.cube = class_spec.cube;
            }
            let same = image.dimension == class_spec.dimension && image.cube == class_spec.cube;
            let unfiltered = base.unfiltered_access_only
                && base.dimension == dim::D2
                && !image.cube
                && !class_spec.cube
                && is_1d_or_2d(image.dimension)
                && is_1d_or_2d(class_spec.dimension);
            let prefix = leading_coordinates && leading(image.dimension, &images[c]);
            if (!same
                && !(is_2d(image.dimension) && is_2d(class_spec.dimension))
                && !unfiltered
                && !prefix)
                || image.conversion_format != class_spec.conversion_format
                || (!storage_swizzle && image.shader_swizzle != class_spec.shader_swizzle)
            {
                return Err(fail("indirect image table has incompatible candidates"));
            }
        }
    }
    if spec.images.iter().any(|s| s.fmask) {
        let mut k = 0;
        for i in 0..images.len() {
            if !spec.images[i].fmask {
                images[k] = images[i];
                k += 1;
            }
        }
        images.truncate(k);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_spec_bytes() {
        let mut b = Vec::new();
        Specialization::default().encode_into(&mut b);
        assert_eq!(b, [0u8; 12]);
        let s = Specialization {
            buffers: vec![BufferSpec::default(); 2],
            images: vec![ImageSpec::default()],
            samplers: vec![SamplerSpec::default()],
        };
        s.encode_into(&mut b);
        assert_eq!(b.len(), 12 + 2 * 27 + 41 + 12);
    }
}
