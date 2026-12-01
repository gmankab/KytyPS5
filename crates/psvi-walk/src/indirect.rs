//! Indirect descriptors: tables the GPU selects a descriptor from. Port of the reference's
//! `MaterializeIndirectDescriptor` (ResourceMaterialization.cpp:666-1260), `ResolveSelectorKeys`
//! (:391-637), `EvaluateIndirectCount` (:376-389), `NormalizeIndirectBuffer` (:278-354),
//! `IsBoundedDescriptorTable` (:356-362), `CanReadIndexedSelector` (:364-374),
//! `BufferWriteOverlaps` (:264-273), `BufferClassKeyOf` (:647-663) and the scan cache
//! (ShaderIR.h `ScanCacheEntry`). Every table read is a specialization read (captured in order).

use crate::exec::{Config, WalkError};
use crate::format;
use crate::materialize::{
    BufferSpec, Descriptor, HeapRequest, HeapRows, ImageHeap, ImageSpec, IndirectTable, Reader,
    SamplerSpec, Vs, Walked, descriptor_dimension, fail, null_image, valid_image, walked,
    walked_descriptor,
};
use crate::program::{BufferRoot, INVALID, Indirect, Program, Walked as WalkedValue, image_class};
use rustc_hash::FxHashMap as HashMap;

const MAX_PROBES: u64 = 65536;
const MAX_SCALAR_ROWS: u64 = 262_144;
const MAX_CANDIDATES: usize = 4096;
const RUNTIME_TABLE: u32 = 0x4000_0000;
const SCAN_CACHE_ENTRIES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Buffer,
    Image,
    Sampler,
}

/// The specialization entry of a resource the rules can make an indirect root or child of.
pub(crate) trait SpecEntry: Copy {
    fn set_root(&mut self, root: u32);
    fn set_mapping(&mut self, offset: u32);
    fn set_iterations(&mut self, n: u32);
    fn set_heap_rows(&mut self, _v: bool) {}
    fn set_heap(&mut self, _v: bool) {}
}

impl SpecEntry for BufferSpec {
    fn set_root(&mut self, root: u32) {
        self.indirect_root = root;
    }
    fn set_mapping(&mut self, offset: u32) {
        self.indirect_mapping_offset = offset;
    }
    fn set_iterations(&mut self, n: u32) {
        self.indirect_search_iterations = n;
    }
    fn set_heap_rows(&mut self, v: bool) {
        self.heap_rows = v;
    }
}

impl SpecEntry for ImageSpec {
    fn set_root(&mut self, root: u32) {
        self.indirect_root = root;
    }
    fn set_mapping(&mut self, offset: u32) {
        self.indirect_mapping_offset = offset;
    }
    fn set_iterations(&mut self, n: u32) {
        self.indirect_search_iterations = n;
    }
    fn set_heap(&mut self, v: bool) {
        self.heap = v;
    }
}

impl SpecEntry for SamplerSpec {
    fn set_root(&mut self, root: u32) {
        self.indirect_root = root;
    }
    fn set_mapping(&mut self, offset: u32) {
        self.indirect_mapping_offset = offset;
    }
    fn set_iterations(&mut self, n: u32) {
        self.indirect_search_iterations = n;
    }
}

/// One scanned table (`ScanCacheEntry`): the inputs, the content hash and what the scan made.
#[derive(Clone, Debug, Default)]
struct ScanEntry {
    source_index: u32,
    resource_index: u32,
    table_base: u64,
    table_size: u64,
    first: u64,
    step: u64,
    count: u64,
    dword_count: u32,
    read_dwords: u32,
    root: [u32; 8],
    root_count: u32,
    content_hash: u64,
    children: Vec<Descriptor>,
    mapping: Vec<u32>,
}

impl ScanEntry {
    fn same_inputs(&self, o: &ScanEntry) -> bool {
        self.source_index == o.source_index
            && self.resource_index == o.resource_index
            && self.table_base == o.table_base
            && self.table_size == o.table_size
            && self.first == o.first
            && self.step == o.step
            && self.count == o.count
            && self.dword_count == o.dword_count
            && self.read_dwords == o.read_dwords
            && self.root == o.root
            && self.root_count == o.root_count
    }
}

/// Per-context state of the rules (`WalkScratch`: material keys, selector keys, scan cache),
/// prepared per program like the reference's (a new program clears it).
#[derive(Default)]
pub(crate) struct Scratch {
    program: usize,
    material_keys: Vec<u32>,
    byte_offsets: Vec<u32>,
    heap_words: Vec<u32>,
    sel_values: Vec<Vec<u32>>,
    sel_resolved: Vec<bool>,
    scan_cache: Vec<ScanEntry>,
    interned: HashMap<Descriptor, u32>,
    classes: HashMap<[u32; 4], u32>,
    kinds: Vec<Descriptor>,
    rows: Vec<u32>,
    lengths: Vec<u32>,
    batch: Vec<u32>,
}

impl Scratch {
    /// Called once per walk: `WalkScratch::Prepare` when the program changed, and the selector
    /// keys' `resolved` flags reset (MaterializeResources :2026).
    pub fn begin(&mut self, p: &Program) {
        let id = p as *const Program as usize;
        if self.program != id {
            self.program = id;
            self.material_keys.clear();
            self.scan_cache.clear();
            self.sel_values.clear();
            self.sel_values
                .resize_with(p.selector_groups as usize, Vec::new);
        }
        self.sel_resolved.clear();
        self.sel_resolved.resize(p.selector_groups as usize, false);
    }
}

/// The rules' view of one walk.
pub(crate) struct Cx<'a, 'm> {
    pub p: &'a Program,
    pub w: &'a Walked<'a>,
    pub rd: Reader<'m>,
    pub heap: Option<&'m dyn ImageHeap>,
    pub rows: Option<&'m dyn HeapRows>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub cfg: &'a Config,
    pub flat: &'a mut Vec<u32>,
    pub reads: &'a mut Vec<(u64, u64)>,
    pub tables: &'a mut Vec<IndirectTable>,
    pub sc: &'a mut Scratch,
}

/// IsBoundedDescriptorTable (:356-362).
fn is_bounded(p: &Program, ind: &Indirect) -> bool {
    let table = p.sources.get(ind.table_source as usize);
    ind.sources.is_empty()
        && (ind.selector.is_none() || ind.table_scalar)
        && (ind.key_count == WalkedValue::Empty || ind.table_maximum.is_some())
        && ind.workgroup_axis == u32::MAX
        && table.is_some_and(|t| t.count == 4 || ind.table_scalar)
}

/// CanReadIndexedSelector (:364-374).
fn can_read_indexed_selector(m: Vs, offset: u32) -> bool {
    if m.ty() != 0 || m.swizzle() || m.add_tid() || m.oob() != 0 {
        return false;
    }
    if m.format() == 0 || m.records() == 0 || offset >= m.stride() {
        return true;
    }
    m.base48() != 0
        && ((m.base48() | u64::from(m.stride()) | u64::from(offset)) & 3) == 0
        && u64::from(m.records()) <= MAX_PROBES
        && u64::from(m.records() - 1) * u64::from(m.stride()) + u64::from(offset) + 4 <= 1 << 32
}

/// BufferBindingSize (:51-62) with BufferRuntimeOutOfBounds (:27-31).
fn binding_size(r: &BufferRoot, d: Vs) -> u64 {
    if r.runtime_stride && !r.scalar && !r.written && d.stride() == 0 && d.oob() == 0 {
        return 0;
    }
    let size = d.size();
    if !r.scalar && size != 0 && d.stride() == 0 && d.oob() == 2 {
        return size.max(u64::from(r.max_byte_extent));
    }
    size
}

/// BufferWriteOverlaps (:264-273).
pub(crate) fn write_overlaps(r: &BufferRoot, value: &Descriptor, reads: &[(u64, u64)]) -> bool {
    let Some(d) = Vs::decode(value) else {
        return true;
    };
    let begin = d.base48();
    let size = binding_size(r, d);
    begin != 0
        && size != 0
        && reads.iter().any(|&(a, n)| {
            n != 0 && a < begin.wrapping_add(size) && begin < a.wrapping_add(n)
        })
}

/// BufferClassKeyOf (:647-663).
fn buffer_class_key(value: &Descriptor, base: &BufferRoot) -> [u32; 4] {
    let d = Vs::decode(value)
        .filter(|d| d.ty() == 0)
        .unwrap_or_default();
    let mut packed = d.packed_stride();
    let stride = packed & 0x3fff;
    let swizzle = stride != 0 && (packed >> 14) & 1 != 0;
    if stride == 0 {
        packed &= !((1 << 14) | (3 << 16));
    } else if !swizzle {
        packed &= !(3 << 16);
    }
    let fmt = if base.formatted { d.format() } else { 0 };
    let sel = if base.formatted {
        d.dst_sel()
    } else {
        crate::materialize::BUFFER_IDENTITY
    };
    [packed, fmt, sel, u32::from(d.oob() == 0 && stride == 0)]
}

/// `Format::GetFormatInfo`: (known component type, byte size, component count).
fn buffer_format_info(f: u32) -> (bool, u32, u32) {
    let bytes = match f {
        1..=6 => 1,
        7..=19 => 2,
        20..=61 => 4,
        62..=71 => 8,
        72..=74 => 12,
        75..=77 => 16,
        _ => return (false, 0, 0),
    };
    let comps = match f {
        1..=13 | 20..=22 => 1,
        14..=19 | 23..=29 | 62..=64 => 2,
        30..=43 | 72..=74 => 3,
        _ => 4,
    };
    (true, bytes, comps)
}

/// NormalizeIndirectBuffer (:278-354): `Some(reason)` when the candidate cannot be bound.
fn normalize_buffer(
    value: &mut Descriptor,
    indexed: bool,
    r: &BufferRoot,
    lane_index: bool,
    formatted_stores: bool,
) -> Option<&'static str> {
    let Some(mut d) = Vs::decode(value) else {
        return Some("V# width");
    };
    let formatted_read = r.formatted && r.read && !r.written;
    if d.ty() != 0 || d.format() == 0 || (!formatted_read && (d.base48() == 0 || d.size() == 0)) {
        value.dwords = [0; 8];
        return None;
    }
    if d.swizzle() {
        return Some("swizzle");
    }
    if d.add_tid() && (!indexed || !lane_index) {
        return Some("thread ID");
    }
    let mut oob = d.oob();
    if !indexed {
        if r.formatted {
            return Some("formatted byte offsets");
        }
        if oob != 0 && oob != 3 {
            return Some("byte offsets without a byte bound");
        }
        let bytes = if oob == 3 {
            u64::from(d.records())
        } else {
            d.size()
        };
        if bytes > u64::from(u32::MAX) {
            return Some("byte range exceeds 32 bits");
        }
        value.dwords[1] = (value.dwords[1] & !(0x3fff << 16)) | (1 << 16);
        value.dwords[2] = bytes as u32;
        value.dwords[3] |= 3 << 28;
        return None;
    }
    let (known, byte_size, comps) = buffer_format_info(d.format());
    if r.formatted && !known {
        return Some("unsupported format");
    }
    let extent = if !r.formatted {
        r.max_byte_extent
    } else if r.raw {
        byte_size.max(r.max_byte_extent)
    } else {
        byte_size
    };
    let stride = d.stride();
    if oob == 2 {
        return Some("no index bound");
    }
    if oob == 1 && (stride == 0 || extent > stride) {
        return Some("accesses past the last record");
    }
    if oob == 3 && (stride != 1 || extent != 1) {
        if !formatted_stores || d.add_tid() {
            return Some("raw bounds under an index");
        }
        if stride == 0 || d.records() % stride != 0 {
            return Some("non-divisible raw bounds under an index");
        }
        value.dwords[2] = d.records() / stride;
        value.dwords[3] &= !(3 << 28);
        d = Vs::decode(value)?;
        oob = d.oob();
    }
    let _ = oob;
    value.dwords[3] &= !(3 << 28);
    if r.formatted && !formatted_read {
        let m = 1u32 << (3 * comps);
        if format::fill_swizzle(d.format()) % m != d.dst_sel() % m {
            return Some("reordered formatted store");
        }
    }
    if r.formatted && !r.raw && (stride < byte_size || d.base48() == 0 || d.records() == 0) {
        if !formatted_read {
            value.dwords = [0; 8];
            return None;
        }
        value.dwords[1] &= !(0x3fff << 16);
        value.dwords[2] = 0;
        return None;
    }
    if r.formatted && r.raw && stride < extent {
        return Some("records smaller than their accesses");
    }
    if r.formatted {
        let alignment = byte_size.min(4);
        if stride & (alignment.wrapping_sub(1)) != 0
            || d.base48() & u64::from(alignment.wrapping_sub(1)) != 0
        {
            return Some("unaligned formatted records");
        }
    }
    if r.raw && extent != 1 && stride & 3 != 0 {
        return Some("unaligned raw records");
    }
    None
}

/// The normalization of one resource kind's candidates.
#[derive(Clone, Copy)]
enum Normalize<'a> {
    Buffer {
        root: &'a BufferRoot,
        indexed: bool,
        lane: bool,
        finite: bool,
        stores: bool,
    },
    Image {
        r128: bool,
        sample_only: bool,
        depth_compare: bool,
        bounded: bool,
        dimension: u32,
    },
    Sampler,
}

impl Normalize<'_> {
    fn run(self, v: &mut Descriptor) -> Option<&'static str> {
        match self {
            Normalize::Buffer {
                root,
                indexed,
                lane,
                finite,
                stores,
            } => {
                if finite {
                    return None;
                }
                normalize_buffer(v, indexed, root, lane, stores)
            }
            Normalize::Image {
                r128,
                sample_only,
                depth_compare,
                bounded,
                dimension,
            } => {
                if null_image(v)
                    || !valid_image(v, r128)
                    || (sample_only && !depth_compare && v.dwords[3] & 0xfff == 0)
                    || (bounded && descriptor_dimension(v, dimension) != dimension)
                {
                    v.dwords = [0; 8];
                }
                None
            }
            Normalize::Sampler => None,
        }
    }
}

/// Candidate interning of one root (the `intern_candidate` / `intern_runtime_class` lambdas).
struct Interner<'s, S: SpecEntry> {
    descriptors: &'s mut Vec<Descriptor>,
    specs: &'s mut Vec<S>,
    interned: &'s mut HashMap<Descriptor, u32>,
    classes: &'s mut HashMap<[u32; 4], u32>,
    kind: Kind,
    resource_index: u32,
    children_begin: usize,
    root_resource: S,
    buffer: Option<&'s BufferRoot>,
    byte_keys: bool,
    rt_mode: bool,
    rt_allowed: bool,
    rt: IndirectTable,
}

impl<S: SpecEntry> Interner<'_, S> {
    fn push_child(&mut self, candidate: Descriptor) -> u32 {
        let ordinal = (self.descriptors.len() - self.children_begin + 1) as u32;
        self.descriptors.push(candidate);
        let mut child = self.root_resource;
        child.set_root(self.resource_index);
        self.specs.push(child);
        ordinal
    }

    fn runtime_class(&mut self, candidate: &Descriptor) -> u32 {
        let Some(base) = self.buffer else {
            return 0;
        };
        let key = buffer_class_key(candidate, base);
        if let Some(&o) = self.classes.get(&key) {
            return o;
        }
        if self.descriptors.len() - self.children_begin + 1 >= MAX_CANDIDATES {
            return u32::MAX;
        }
        let o = self.push_child(*candidate);
        self.classes.insert(key, o);
        o
    }

    fn intern(&mut self, candidate: Descriptor) -> u32 {
        if candidate == self.descriptors[self.resource_index as usize] {
            return 0;
        }
        if let Some(&o) = self.interned.get(&candidate) {
            return o;
        }
        if self.kind == Kind::Buffer {
            let can_runtime =
                self.rt_allowed && self.byte_keys && !self.buffer.is_some_and(|b| b.scalar);
            if !self.rt_mode && self.descriptors.len() - self.children_begin + 1 >= MAX_CANDIDATES
            {
                if !can_runtime {
                    return u32::MAX;
                }
                self.rt_mode = true;
                self.rt.entries = self.descriptors[self.children_begin..].to_vec();
                self.descriptors.truncate(self.children_begin);
                self.specs.truncate(self.children_begin);
                self.rt.class_index.reserve(self.rt.entries.len());
                for index in 0..self.rt.entries.len() {
                    let existing = self.rt.entries[index];
                    let cls = self.runtime_class(&existing);
                    if cls == u32::MAX {
                        return u32::MAX;
                    }
                    self.rt.class_index.push(cls);
                    self.interned.entry(existing).or_insert(index as u32 + 1);
                }
            }
            if self.rt_mode {
                let cls = self.runtime_class(&candidate);
                if cls == u32::MAX {
                    return u32::MAX;
                }
                self.rt.entries.push(candidate);
                self.rt.class_index.push(cls);
                let o = self.rt.entries.len() as u32;
                self.interned.entry(candidate).or_insert(o);
                return o;
            }
        }
        let o = self.push_child(candidate);
        self.interned.entry(candidate).or_insert(o);
        o
    }
}

fn bit_width(v: u64) -> u32 {
    64 - v.leading_zeros()
}

/// EvaluateIndirectCount (:376-389).
fn indirect_count(w: &Walked<'_>, wg: Option<[u32; 3]>, ind: &Indirect) -> Option<u32> {
    let mut count = u32::MAX;
    if ind.workgroup_axis != u32::MAX {
        let wg = wg?;
        if ind.workgroup_axis >= 3 {
            return None;
        }
        count = if wg.contains(&0) {
            0
        } else {
            wg[ind.workgroup_axis as usize]
        };
        if ind.key_count == WalkedValue::Empty {
            return Some(count);
        }
    }
    let bound = walked(w, ind.key_count)?;
    Some(if ind.signed_count && (bound as i32) < 0 {
        0
    } else {
        count.min(bound)
    })
}

impl Cx<'_, '_> {
    /// MaterializeIndirectDescriptor (:666-1260) for root `resource_index` (source
    /// `source_index`); `buffers` are the materialized buffers (image and sampler roots only).
    #[allow(clippy::too_many_arguments)]
    pub fn material<S: SpecEntry>(
        &mut self,
        kind: Kind,
        source_index: u32,
        resource_index: u32,
        dword_count: u32,
        read_dwords: u32,
        descriptors: &mut Vec<Descriptor>,
        specs: &mut Vec<S>,
        buffers: Option<&[Descriptor]>,
        allow_scan_cache: bool,
        validate_buffer_keys: Option<&mut bool>,
    ) -> Result<(), WalkError> {
        let p = self.p;
        let w = self.w;
        let wg = self.workgroup_counts;
        let heap_src = self.heap;
        let rows_src = self.rows;
        let src = &p.sources[source_index as usize];
        let ind = p
            .indirect
            .get(src.indirect as usize)
            .ok_or(fail("indirect source"))?;
        let ri = resource_index as usize;
        let normalize = match kind {
            Kind::Buffer => Normalize::Buffer {
                root: &p.buffers[ri],
                indexed: ind.indexed,
                lane: p.stage == 3,
                finite: self.cfg.finite_buffer_descriptors && !ind.sources.is_empty(),
                stores: self.cfg.indirect_formatted_stores,
            },
            Kind::Image => {
                let im = &p.images[ri];
                Normalize::Image {
                    r128: im.r128,
                    sample_only: im.sample_access_only,
                    depth_compare: im.depth_compare,
                    bounded: is_bounded(p, ind),
                    dimension: im.dimension,
                }
            }
            Kind::Sampler => Normalize::Sampler,
        };
        let descriptor_bytes = u64::from(read_dwords) * 4;
        let rdw = read_dwords as usize;
        let selector = ind.selector.as_ref();
        let byte_keys = is_bounded(p, ind);
        let buffer_selector = validate_buffer_keys.is_some() && byte_keys && selector.is_some();
        let absolute_offsets = byte_keys && !buffer_selector;
        let group = ind.selector_group as usize;
        if selector.is_some() && group >= self.sc.sel_values.len() {
            return Err(fail("selector group"));
        }
        let children_begin = descriptors.len();
        let root_resource = specs[ri];
        let Scratch {
            material_keys,
            byte_offsets,
            heap_words,
            sel_values,
            sel_resolved,
            scan_cache,
            interned,
            classes,
            kinds,
            rows: row_list,
            lengths,
            batch,
            ..
        } = &mut *self.sc;
        interned.clear();
        classes.clear();
        let mut it = Interner {
            descriptors,
            specs,
            interned,
            classes,
            kind,
            resource_index,
            children_begin,
            root_resource,
            buffer: (kind == Kind::Buffer).then(|| &p.buffers[ri]),
            byte_keys,
            rt_mode: false,
            rt_allowed: true,
            rt: IndirectTable {
                root_resource: resource_index,
                ..Default::default()
            },
        };
        let rd = &self.rd;
        let reads = &mut *self.reads;
        let flat = &mut *self.flat;
        let mut table_base = 0u64;
        let mut table_size = u64::MAX;
        let mut table = Vs::default();
        let keys: &mut Vec<u32> = if selector.is_some() {
            &mut sel_values[group]
        } else {
            material_keys
        };
        if ind.sources.is_empty() {
            if selector.is_none() {
                keys.clear();
            }
            let mut material_value = Descriptor::default();
            if let Some(sel) = selector
                && (byte_keys || !sel_resolved[group])
            {
                material_value = walked_descriptor(p, w, sel.source)
                    .ok_or(fail("selector descriptor"))?;
            }
            let table_value = walked_descriptor(p, w, ind.table_source)
                .ok_or(fail("table descriptor"))?;
            if table_value.count == 2 {
                table_base =
                    (u64::from(table_value.dwords[1]) << 32) | u64::from(table_value.dwords[0]);
                if byte_keys {
                    table_base = table_base
                        .wrapping_add(u64::from(ind.table_offset))
                        .wrapping_add(u64::from(ind.table_immediate & !3));
                    table_size = (u64::from(ind.table_maximum.unwrap_or(0)) + 1)
                        * u64::from(ind.table_stride);
                }
            } else if let Some(t) = Vs::decode(&table_value) {
                table = t;
                table_base = t.base48();
                table_size = t.size();
            } else {
                return Err(fail("table descriptor width"));
            }
            if byte_keys && table_size > u64::from(u32::MAX) {
                return Err(fail("table geometry"));
            }
            let mut use_selector = selector.is_some();
            if let Some(sel) = selector
                && absolute_offsets
            {
                let m = Vs::decode(&material_value).ok_or(fail("selector descriptor width"))?;
                use_selector = can_read_indexed_selector(m, sel.offset);
                if use_selector && m.format() != 0 && m.records() != 0 && sel.offset < m.stride() {
                    let begin = m.base48() + u64::from(sel.offset);
                    let span = [(
                        begin,
                        u64::from(m.records() - 1) * u64::from(m.stride()) + 4,
                    )];
                    let bufs = buffers.unwrap_or(&[]);
                    for (i, b) in p.buffers.iter().enumerate() {
                        if !b.written {
                            continue;
                        }
                        let indirect = p
                            .sources
                            .get(b.source as usize)
                            .is_none_or(|s| s.indirect != INVALID);
                        let d = bufs.get(i).copied().unwrap_or_default();
                        if indirect || write_overlaps(b, &d, &span) {
                            use_selector = false;
                            break;
                        }
                    }
                }
            }
            let pointer = ind.pointer_table;
            let indexed_pointer = pointer.is_some_and(|t| t.indexed);
            let child_count = pointer.map_or(1, |t| t.count);
            let affine = ind.table_stride != 0 || indexed_pointer;
            let image_heap = dword_count == 8 && pointer.is_none();
            let (mut step, mut first, mut count) = (0u64, 0u64, 0u64);
            let mut bulk = false;
            if byte_keys && (!use_selector || buffer_selector) {
                if !ind.table_scalar && table.format() == 0 {
                    it.descriptors[ri] = Descriptor::empty(dword_count);
                    return Ok(());
                }
                if ind.table_record_bytes != 0
                    && (table.ty() != 0
                        || table.swizzle()
                        || table.add_tid()
                        || table.oob() != 0
                        || table_base & 3 != 0
                        || table.stride() & 3 != 0
                        || table.stride() < ind.table_record_bytes)
                {
                    return Err(fail("table geometry"));
                }
                let mut domain = ind
                    .table_maximum
                    .map_or(1u64 << 32, |m| u64::from(m) + 1);
                if ind.key_count != WalkedValue::Empty {
                    let kc = indirect_count(w, wg, ind).ok_or(fail("indirect count"))?;
                    domain = domain.min(u64::from(kc));
                }
                if indexed_pointer
                    && (ind.table_maximum.is_none()
                        || table.ty() != 0
                        || table.swizzle()
                        || table.add_tid()
                        || table.oob() != 0
                        || table_base & 3 != 0
                        || table.stride() & 3 != 0
                        || u64::from(ind.table_immediate) + 8 > u64::from(table.stride())
                        || domain > u64::from(table.records()))
                {
                    return Err(fail("indexed pointer geometry"));
                }
                bulk = image_heap;
                step = if indexed_pointer {
                    u64::from(table.stride())
                } else if ind.table_maximum.is_some() {
                    u64::from(ind.table_stride)
                } else if affine {
                    (1u64 << ind.table_stride.trailing_zeros()).max(4)
                } else {
                    4
                };
                if table_value.count != 2 {
                    let off = if ind.table_maximum.is_some() {
                        u64::from(ind.table_offset)
                    } else {
                        u64::from(ind.table_offset) % step
                    };
                    first = (off & !3) + u64::from(ind.table_immediate & !3);
                }
                if step == 0 {
                    return Err(WalkError::Uncovered("zero table step"));
                }
                if ind.table_maximum.is_none() {
                    domain /= step;
                }
                count = if table_size >= first + 4 {
                    ((table_size - first - 4) / step + 1).min(domain)
                } else {
                    0
                };
                if kind == Kind::Sampler {
                    bulk = pointer.is_none() && ind.table_maximum.is_none() && step == 16;
                }
                use_selector =
                    buffer_selector && count * u64::from(child_count) > MAX_PROBES;
                if use_selector && let Some(v) = validate_buffer_keys {
                    *v = true;
                }
            }
            if byte_keys && !use_selector {
                it.descriptors[ri] = Descriptor::empty(dword_count);
                if kind == Kind::Image {
                    let image = &p.images[ri];
                    if image_heap
                        && let Some(heap) = heap_src
                        && image.class == image_class::SAMPLED
                        && !image.mip_dynamic
                    {
                        let request = HeapRequest {
                            base: table_base,
                            size: table_size,
                            step,
                            first,
                            count,
                            root_image: resource_index,
                            root_key: (image.dimension & 0xff)
                                | (u32::from(image.unfiltered_access_only) << 8)
                                | (u32::from(image.depth_compare) << 9)
                                | (u32::from(image.r128) << 10)
                                | (1 << 31),
                        };
                        kinds.clear();
                        if let Some((slots, slot_count)) = heap.acquire(&request, kinds) {
                            reads.push((table_base, table_size));
                            if kinds.is_empty() {
                                return Ok(());
                            }
                            let mut root = root_resource;
                            root.set_root(resource_index);
                            root.set_mapping(flat.len() as u32);
                            root.set_heap(true);
                            it.specs[ri] = root;
                            flat.extend_from_slice(&[
                                slot_count,
                                slots as u32,
                                (slots >> 32) as u32,
                            ]);
                            for k in kinds.iter() {
                                it.descriptors.push(*k);
                                it.specs.push(root);
                            }
                            return Ok(());
                        }
                        if heap.walk_discarded() {
                            return Err(WalkError::Discarded("image heap declined"));
                        }
                    }
                }
                let row_limit = if ind.table_scalar && pointer.is_none() {
                    MAX_SCALAR_ROWS
                } else {
                    MAX_PROBES
                };
                if child_count == 0 || (!image_heap && count * u64::from(child_count) > row_limit)
                {
                    return Err(fail("candidate count"));
                }
                let mut unbound_rows = false;
                let mut reports_rows = false;
                let mut heap_first = u32::MAX;
                row_list.clear();
                if kind == Kind::Buffer {
                    if let Some(rows) = rows_src
                        && pointer.is_none()
                        && (count > MAX_PROBES || ind.table_maximum.is_none())
                    {
                        if let Some(f) = rows.acquire(p.shader_hash, source_index, count, row_list)
                        {
                            reports_rows = true;
                            heap_first = f;
                        } else {
                            row_list.clear();
                        }
                        row_list.sort_unstable();
                    }
                    it.rt_allowed = !reports_rows;
                    if reports_rows && count > MAX_PROBES {
                        flat.push(heap_first);
                        flat.push(count as u32);
                        let mapping_offset = flat.len();
                        flat.push(row_list.len() as u32);
                        reads.push((table_base, 4));
                        for &row in row_list.iter() {
                            let table_offset = if affine {
                                first + u64::from(row) * step
                            } else {
                                u64::from(row) * 4
                            };
                            let mut candidate = Descriptor::empty(dword_count);
                            if !rd.scalar(
                                reads,
                                table_base,
                                table_size,
                                table_offset,
                                &mut candidate.dwords[..rdw],
                            ) {
                                return Err(fail("heap row read"));
                            }
                            let words = candidate;
                            if let Some(reason) = normalize.run(&mut candidate) {
                                if let Some(rows) = rows_src {
                                    rows.reject(p.shader_hash, source_index, row, &words, reason);
                                }
                                candidate.dwords = [0; 8];
                            }
                            flat.push(row);
                            let o = it.intern(candidate);
                            flat.push(o);
                        }
                        if row_list.is_empty() {
                            flat.extend_from_slice(&[u32::MAX, u32::MAX]);
                        }
                        let root = &mut it.specs[ri];
                        root.set_root(resource_index);
                        root.set_mapping(mapping_offset as u32);
                        root.set_iterations((bit_width(row_list.len() as u64).max(4) + 1) & !1);
                        root.set_heap_rows(true);
                        return Ok(());
                    }
                }
                if bulk {
                    heap_words.clear();
                    heap_words.resize((table_size / 4) as usize, 0);
                    if !rd.scalar(reads, table_base, table_size, 0, heap_words) {
                        return Err(fail("descriptor heap read"));
                    }
                }
                let mut bulk_table = false;
                if bulk {
                    bulk_table = !image_heap;
                } else if !image_heap
                    && pointer.is_none()
                    && count > 16
                    && (4..=64 << 20).contains(&table_size)
                {
                    heap_words.clear();
                    heap_words.resize((table_size / 4) as usize, 0);
                    bulk_table = rd.scalar(reads, table_base, table_size, 0, heap_words);
                }
                if reports_rows {
                    flat.push(heap_first);
                    flat.push(count as u32);
                }
                let mapping_offset = flat.len();
                let cache_eligible =
                    allow_scan_cache && bulk_table && it.descriptors.len() == children_begin;
                let mut cache_slot = None;
                let mut cache_hit = false;
                let mut key = ScanEntry::default();
                if cache_eligible {
                    let root = it.descriptors[ri];
                    key = ScanEntry {
                        source_index,
                        resource_index,
                        table_base,
                        table_size,
                        first,
                        step,
                        count,
                        dword_count,
                        read_dwords,
                        root: root.dwords,
                        root_count: root.count,
                        content_hash: words_hash(heap_words, 0),
                        ..Default::default()
                    };
                    if !row_list.is_empty() {
                        key.content_hash ^= words_hash(row_list, 1);
                    }
                    if let Some(k) = scan_cache.iter().position(|e| e.same_inputs(&key)) {
                        cache_slot = Some(k);
                        cache_hit = scan_cache[k].content_hash == key.content_hash;
                    }
                }
                if let (true, Some(k)) = (cache_hit, cache_slot) {
                    let e = &scan_cache[k];
                    for c in &e.children {
                        it.descriptors.push(*c);
                        let mut child = root_resource;
                        child.set_root(resource_index);
                        it.specs.push(child);
                    }
                    flat.extend_from_slice(&e.mapping);
                } else {
                    flat.resize(mapping_offset + 2, 0);
                }
                let scan_rows = if cache_hit { 0 } else { count };
                for word in 0..scan_rows {
                    let table_offset = if affine {
                        first + word * step
                    } else {
                        word * 4
                    };
                    let reported = reports_rows && row_list.binary_search(&(word as u32)).is_ok();
                    let leave_unbound = |flat: &mut Vec<u32>| {
                        flat.resize(mapping_offset + 2 + word as usize, 0);
                        flat[mapping_offset + 1 + word as usize] = u32::MAX;
                    };
                    if reports_rows && !reported && u64::from(ind.table_stride) != step {
                        let record = u64::from(ind.table_offset & !3)
                            + u64::from(ind.table_immediate & !3);
                        let off_record = table_offset >= record
                            && (table_offset - record)
                                .checked_rem(u64::from(ind.table_stride))
                                == Some(0);
                        if !off_record {
                            leave_unbound(flat);
                            unbound_rows = true;
                            continue;
                        }
                    }
                    let mut pointer_base = 0u64;
                    if pointer.is_some() {
                        let mut a = [0u32; 2];
                        if !rd.scalar(reads, table_base, table_size, table_offset, &mut a) {
                            return Err(fail("parent pointer read"));
                        }
                        pointer_base = (u64::from(a[1]) << 32) | u64::from(a[0]);
                    }
                    for child in 0..child_count {
                        let mut candidate = Descriptor::empty(dword_count);
                        if let Some(t) = pointer {
                            if !rd.scalar(
                                reads,
                                pointer_base,
                                u64::MAX,
                                u64::from(child) * u64::from(t.stride) + u64::from(t.offset),
                                &mut candidate.dwords[..rdw],
                            ) {
                                return Err(fail("child descriptor read"));
                            }
                        } else if !bulk && !bulk_table {
                            if !rd.scalar(
                                reads,
                                table_base,
                                table_size,
                                table_offset,
                                &mut candidate.dwords[..rdw],
                            ) {
                                return Err(fail("table read"));
                            }
                        } else {
                            let tw = (table_offset / 4) as usize;
                            let avail = heap_words.len().saturating_sub(tw);
                            if avail != 0 {
                                let n = rdw.min(avail);
                                candidate.dwords[..n].copy_from_slice(&heap_words[tw..tw + n]);
                            }
                        }
                        let words = candidate;
                        if let Some(reason) = normalize.run(&mut candidate) {
                            if !reports_rows {
                                return Err(fail("candidate"));
                            }
                            if !reported {
                                leave_unbound(flat);
                                unbound_rows = true;
                                continue;
                            }
                            if let Some(rows) = rows_src {
                                rows.reject(
                                    p.shader_hash,
                                    source_index,
                                    word as u32,
                                    &words,
                                    reason,
                                );
                            }
                            candidate.dwords = [0; 8];
                        }
                        let ordinal = it.intern(candidate);
                        if ordinal == u32::MAX {
                            return Err(fail("buffer candidate bound"));
                        }
                        if ordinal == 0 {
                            continue;
                        }
                        let mapping_word = if image_heap {
                            (table_offset / 4) as usize
                        } else {
                            (word * u64::from(child_count) + u64::from(child)) as usize
                        };
                        flat.resize(mapping_offset + 2 + mapping_word, 0);
                        flat[mapping_offset + 1 + mapping_word] = ordinal;
                    }
                }
                if cache_eligible && !cache_hit && !it.rt_mode {
                    let k = match cache_slot {
                        Some(k) => k,
                        None => {
                            if scan_cache.len() >= SCAN_CACHE_ENTRIES {
                                scan_cache.clear();
                            }
                            scan_cache.push(ScanEntry::default());
                            scan_cache.len() - 1
                        }
                    };
                    key.children = it.descriptors[children_begin..].to_vec();
                    key.mapping = flat[mapping_offset..].to_vec();
                    scan_cache[k] = key;
                }
                unbound_rows |= cache_hit && reports_rows;
                if it.descriptors.len() == children_begin && !unbound_rows {
                    flat.truncate(mapping_offset);
                } else {
                    flat[mapping_offset] = (flat.len() - mapping_offset - 1) as u32;
                    let rt_mode = it.rt_mode;
                    let root = &mut it.specs[ri];
                    root.set_root(resource_index);
                    root.set_iterations(0);
                    if kind == Kind::Buffer {
                        root.set_heap_rows(reports_rows);
                    }
                    if kind == Kind::Buffer && rt_mode {
                        let n = it.rt.entries.len() as u32 + 1;
                        flat.splice(mapping_offset..mapping_offset, [0, 0, n]);
                        it.rt.header_word = mapping_offset as u32;
                        it.specs[ri].set_mapping(RUNTIME_TABLE | mapping_offset as u32);
                        self.tables.push(std::mem::take(&mut it.rt));
                    } else {
                        root.set_mapping(mapping_offset as u32);
                    }
                }
                return Ok(());
            }
            match selector {
                None => {
                    let key_count = indirect_count(w, wg, ind).ok_or(fail("indirect count"))?;
                    let mut first_key = 0;
                    if ind.selector_first != WalkedValue::Empty {
                        first_key = walked(w, ind.selector_first)
                            .ok_or(fail("selector first"))?;
                    }
                    if ind.table_stride == 0
                        || u64::from(key_count) > MAX_PROBES
                        || (ind.selector_first == WalkedValue::Empty
                            && key_count != 0
                            && u64::from(ind.table_offset)
                                + u64::from(ind.table_immediate)
                                + u64::from(key_count - 1) * u64::from(ind.table_stride)
                                + descriptor_bytes
                                > 1 << 32)
                    {
                        return Err(fail("key range"));
                    }
                    keys.clear();
                    keys.extend((0..key_count).map(|k| first_key.wrapping_add(k)));
                    if let (Some(&f), Some(&l)) = (keys.first(), keys.last())
                        && l < f
                    {
                        let n = (u64::from(u32::MAX) - u64::from(first_key) + 1) as usize;
                        keys.rotate_left(n);
                    }
                    if ind.workgroup_shift != 0 {
                        for k in keys.iter_mut() {
                            *k = ((u64::from(*k) * u64::from(ind.workgroup_multiplier))
                                >> ind.workgroup_shift) as u32;
                        }
                        keys.dedup();
                    }
                }
                Some(_) => {
                    if ind.selector_mask != WalkedValue::Empty && table_value.count != 2 {
                        return Err(fail("selector mask table"));
                    }
                    if !sel_resolved[group] {
                        let ok = resolve_selector_keys(
                            p,
                            w,
                            rd,
                            reads,
                            ind,
                            &material_value,
                            wg,
                            keys,
                            lengths,
                            batch,
                        );
                        if !ok {
                            return Err(fail("selector keys"));
                        }
                        sel_resolved[group] = true;
                    }
                }
            }
            if absolute_offsets {
                byte_offsets.clear();
                for &key in keys.iter() {
                    let o = u64::from(
                        key.wrapping_mul(ind.table_stride)
                            .wrapping_add(ind.table_offset)
                            & !3,
                    ) + u64::from(ind.table_immediate & !3);
                    byte_offsets.push(if o <= u64::from(u32::MAX) {
                        o as u32
                    } else {
                        u32::MAX
                    });
                }
                byte_offsets.sort_unstable();
                byte_offsets.dedup();
            }
        }
        let mapping_offset = flat.len();
        let selected: &[u32] = if absolute_offsets {
            &byte_offsets[..]
        } else {
            &keys[..]
        };
        let key_count = if ind.sources.is_empty() {
            selected.len()
        } else {
            ind.sources.len()
        };
        flat.resize(mapping_offset + 1 + key_count * 2, 0);
        flat[mapping_offset] = key_count as u32;
        for entry in 0..key_count {
            let key = if ind.sources.is_empty() {
                selected[entry]
            } else {
                entry as u32
            };
            let mut candidate = Descriptor::empty(dword_count);
            if ind.sources.is_empty() {
                let table_offset = if absolute_offsets {
                    u64::from(key)
                } else {
                    u64::from(
                        key.wrapping_mul(ind.table_stride)
                            .wrapping_add(ind.table_offset)
                            & !3,
                    ) + u64::from(ind.table_immediate & !3)
                };
                if !(absolute_offsets && key == u32::MAX)
                    && !rd.scalar(
                        reads,
                        table_base,
                        table_size,
                        table_offset,
                        &mut candidate.dwords[..rdw],
                    )
                {
                    return Err(fail("table descriptor read"));
                }
            } else {
                candidate = walked_descriptor(p, w, ind.sources[entry])
                    .ok_or(fail("indirect source descriptor"))?;
            }
            if normalize.run(&mut candidate).is_some() {
                return Err(fail("candidate"));
            }
            let mut ordinal = 0;
            if entry == 0 && !byte_keys {
                it.descriptors[ri] = candidate;
            } else {
                ordinal = it.intern(candidate);
                if ordinal == u32::MAX {
                    return Err(fail("buffer candidate bound"));
                }
            }
            flat[mapping_offset + 1 + entry * 2] = if buffer_selector {
                key.wrapping_mul(4)
            } else {
                key
            };
            flat[mapping_offset + 2 + entry * 2] = ordinal;
        }
        if it.descriptors.len() == children_begin {
            flat.truncate(mapping_offset);
        } else {
            let rt_mode = it.rt_mode;
            let root = &mut it.specs[ri];
            root.set_root(resource_index);
            root.set_iterations(bit_width(key_count as u64));
            if rt_mode {
                let n = it.rt.entries.len() as u32 + 1;
                flat.splice(mapping_offset..mapping_offset, [0, 0, n]);
                it.rt.header_word = mapping_offset as u32;
                it.specs[ri].set_mapping(RUNTIME_TABLE | mapping_offset as u32);
                self.tables.push(std::mem::take(&mut it.rt));
            } else {
                root.set_mapping(mapping_offset as u32);
            }
        }
        Ok(())
    }
}

/// XXH3 of dwords as little-endian bytes (the scan cache's content hash).
fn words_hash(w: &[u32], seed: u64) -> u64 {
    #[cfg(target_endian = "little")]
    {
        xxhash_rust::xxh3::xxh3_64_with_seed(bytemuck::cast_slice(w), seed)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        xxhash_rust::xxh3::xxh3_64_with_seed(&b, seed)
    }
}

/// ResolveSelectorKeys (:391-637).
#[allow(clippy::too_many_arguments)]
fn resolve_selector_keys(
    p: &Program,
    w: &Walked<'_>,
    rd: &Reader<'_>,
    reads: &mut Vec<(u64, u64)>,
    ind: &Indirect,
    material_value: &Descriptor,
    workgroup_counts: Option<[u32; 3]>,
    keys: &mut Vec<u32>,
    lengths: &mut Vec<u32>,
    batch: &mut Vec<u32>,
) -> bool {
    let Some(sel) = ind.selector.as_ref() else {
        return false;
    };
    keys.clear();
    let read_selector = |reads: &mut Vec<(u64, u64)>, base, size, offset, words: &mut [u32]| {
        if sel.global {
            rd.table(reads, base, size, offset, words)
        } else {
            rd.scalar(reads, base, size, offset, words)
        }
    };
    let count_of = || indirect_count(w, workgroup_counts, ind);
    let read_keys = |reads: &mut Vec<(u64, u64)>,
                     keys: &mut Vec<u32>,
                     base: u64,
                     size: u64,
                     first: u64,
                     step: u64,
                     count: u64|
     -> bool {
        keys.resize(count as usize, 0);
        if count == 0 {
            return true;
        }
        if step == 4 {
            return read_selector(reads, base, size, first, keys);
        }
        if step < 4 {
            return false;
        }
        let n = count as usize;
        let mut copied = 0u64;
        while copied < count {
            let offset = first + copied * step;
            let bias = if sel.global { 0 } else { offset & 3 };
            let length = (count - copied).min(1 + ((MAX_PROBES - 1) * 4 - bias) / step);
            keys.resize(n + ((bias + (length - 1) * step) / 4 + 1) as usize, 0);
            let (head, batch) = keys.split_at_mut(n);
            if !read_selector(reads, base, size, offset, batch) {
                keys.truncate(n);
                return false;
            }
            for index in 0..length {
                head[(copied + index) as usize] = batch[((bias + index * step) / 4) as usize];
            }
            copied += length;
        }
        keys.truncate(n);
        true
    };
    let read_ranks = |reads: &mut Vec<(u64, u64)>,
                      keys: &mut Vec<u32>,
                      base: u64,
                      size: u64,
                      first: u64,
                      step: u64,
                      mut ranks: u32|
     -> bool {
        while ranks != 0 {
            let offset = first + u64::from(ranks.trailing_zeros()) * step;
            let mut key = [0u32];
            if offset > u64::from(u32::MAX) || !read_selector(reads, base, size, offset, &mut key)
            {
                return false;
            }
            keys.push(key[0]);
            ranks &= ranks - 1;
        }
        true
    };
    if let Some([rows_source, rows_stride]) = sel.rows {
        let Some(count_value) = walked_descriptor(p, w, rows_source) else {
            return false;
        };
        let (Some(counts), Some(material)) = (Vs::decode(&count_value), Vs::decode(material_value))
        else {
            return false;
        };
        if sel.stride != 4
            || sel.offset != 0
            || rows_stride == 0
            || rows_stride & 3 != 0
            || counts.size() / 4 > MAX_PROBES
        {
            return false;
        }
        lengths.clear();
        lengths.resize((counts.size() / 4) as usize, 0);
        if !rd.scalar(reads, counts.base48(), counts.size(), 0, lengths) {
            return false;
        }
        let mut total = 0u32;
        for (row, &length) in lengths.iter().enumerate() {
            if u64::from(length) > MAX_PROBES - u64::from(total)
                || (length != 0
                    && row as u64 * u64::from(rows_stride) + u64::from(length) * 4 > (1 << 32))
            {
                return false;
            }
            total += length;
        }
        let rs = u64::from(rows_stride);
        let mut row = 0usize;
        while row < lengths.len() {
            if lengths[row] == 0 {
                row += 1;
                continue;
            }
            let first = row as u64 * rs / 4;
            let mut end = first + u64::from(lengths[row]);
            let mut next = row + 1;
            while next < lengths.len() {
                if lengths[next] == 0 {
                    next += 1;
                    continue;
                }
                let candidate_end = end.max(next as u64 * rs / 4 + u64::from(lengths[next]));
                if candidate_end - first > MAX_PROBES {
                    break;
                }
                end = candidate_end;
                next += 1;
            }
            batch.clear();
            batch.resize((end - first) as usize, 0);
            if !rd.scalar(reads, material.base48(), material.size(), first * 4, batch) {
                return false;
            }
            while row < next {
                if lengths[row] != 0 {
                    let b = (row as u64 * rs / 4 - first) as usize;
                    keys.extend_from_slice(&batch[b..b + lengths[row] as usize]);
                }
                row += 1;
            }
        }
    } else if sel.bitset {
        let record_words = ((sel.stride / 4) as usize).min(8);
        let mut storage = [0u32; 8];
        let Some(material) = Vs::decode(material_value) else {
            return false;
        };
        let Some(first) = walked(w, ind.selector_first) else {
            return false;
        };
        let Some(count) = count_of() else {
            return false;
        };
        if count as usize != record_words * 32
            || sel.stride as usize != record_words * 4
            || sel.offset != 0
            || material.ty() != 0
            || material.stride() != sel.stride
            || material.swizzle()
            || material.add_tid()
            || material.oob() != 0
            || material.base48() & 3 != 0
        {
            return false;
        }
        let masks = &mut storage[..record_words];
        if material.format() != 0 {
            if masks.is_empty() {
                return false;
            }
            let words = material.size() / 4;
            let mut first_word = 0u64;
            while first_word < words {
                keys.resize((words - first_word).min(MAX_PROBES) as usize, 0);
                if !rd.scalar(reads, material.base48(), material.size(), first_word * 4, keys) {
                    return false;
                }
                let n = masks.len();
                for (word, &k) in keys.iter().enumerate() {
                    masks[word % n] |= k;
                }
                if masks.iter().all(|&m| m == u32::MAX) {
                    break;
                }
                first_word += keys.len() as u64;
            }
            keys.clear();
            for (word, &m) in masks.iter().enumerate() {
                let mut mask = m;
                while mask != 0 {
                    let rank = word as u32 * 32 + mask.trailing_zeros();
                    keys.push(first.wrapping_add(count).wrapping_sub(1).wrapping_sub(rank));
                    mask &= mask - 1;
                }
            }
        }
    } else if !sel.byte_ranges.is_empty() {
        if material_value.count != 2 {
            return false;
        }
        let base = (u64::from(material_value.dwords[1]) << 32) | u64::from(material_value.dwords[0]);
        let mut selected = [false; 256];
        for &[offset, size] in &sel.byte_ranges {
            if u64::from(size) > MAX_PROBES || (offset | size) & 3 != 0 {
                return false;
            }
            keys.resize((size / 4) as usize, 0);
            if !rd.scalar(reads, base, u64::MAX, u64::from(offset), keys) {
                return false;
            }
            for &word in keys.iter() {
                for shift in [0, 8, 16, 24] {
                    selected[((word >> shift) & 255) as usize] = true;
                }
            }
        }
        keys.clear();
        keys.extend((0..256u32).filter(|&k| selected[k as usize]));
    } else if ind.selector_first != WalkedValue::Empty {
        let mut material = Vs::default();
        let (base, size);
        if material_value.count == 2 {
            if sel.stride == 0 {
                return false;
            }
            base = (u64::from(material_value.dwords[1]) << 32) | u64::from(material_value.dwords[0]);
            size = u64::MAX;
        } else {
            let Some(m) = Vs::decode(material_value) else {
                return false;
            };
            material = m;
            base = m.base48();
            size = m.size();
        }
        let Some(first) = walked(w, ind.selector_first) else {
            return false;
        };
        let Some(count) = count_of() else {
            return false;
        };
        if u64::from(count) > MAX_PROBES {
            return false;
        }
        let step = u64::from(if sel.stride != 0 {
            sel.stride
        } else {
            material.stride()
        });
        if sel.stride == 0
            && (material.ty() != 0
                || material.swizzle()
                || material.add_tid()
                || material.oob() != 0
                || u64::from(sel.offset) + 4 > step
                || u64::from(first) + u64::from(count) > u64::from(material.records()))
        {
            return false;
        }
        let last = if count != 0 {
            u64::from(first) + u64::from(count) - 1
        } else {
            0
        };
        if last > u64::from(u32::MAX) {
            return false;
        }
        let end = if count != 0 {
            last * step + u64::from(sel.offset) + 4
        } else {
            0
        };
        if end > 1 << 32 {
            return false;
        }
        let start = u64::from(first) * step + u64::from(sel.offset);
        if let Some([mask_source, mask_stride, mask_offset]) = sel.ranks {
            if count > 32 {
                return false;
            }
            let Some(mask_value) = walked_descriptor(p, w, mask_source) else {
                return false;
            };
            let Some(masks) = Vs::decode(&mask_value) else {
                return false;
            };
            let words = u64::from(mask_stride / 4);
            if words == 0 {
                return false;
            }
            let chunk = if words <= MAX_PROBES { MAX_PROBES } else { 1 };
            let mut ranks = 0u32;
            let mut at = u64::from(mask_offset);
            while at + 4 <= masks.size() {
                keys.resize(((masks.size() - at) / 4).min(chunk) as usize, 0);
                if !rd.scalar(reads, masks.base48(), masks.size(), at, keys) {
                    return false;
                }
                for k in keys.iter().step_by(words as usize) {
                    ranks |= *k;
                }
                at += chunk.max(words) * 4;
            }
            keys.clear();
            if count < 32 {
                ranks &= (1u32 << count) - 1;
            }
            if !read_ranks(reads, keys, base, size, start, step, ranks) {
                return false;
            }
        } else if !read_keys(reads, keys, base, size, start, step, u64::from(count)) {
            return false;
        }
    } else if ind.selector_mask != WalkedValue::Empty {
        if material_value.count != 2 {
            return false;
        }
        let Some(mut mask) = walked(w, ind.selector_mask) else {
            return false;
        };
        let Some(count) = count_of() else {
            return false;
        };
        if count == 0 || count > 32 {
            return false;
        }
        if count < 32 {
            mask &= (1u32 << count) - 1;
        }
        let base = (u64::from(material_value.dwords[1]) << 32) | u64::from(material_value.dwords[0]);
        if !read_ranks(
            reads,
            keys,
            base,
            u64::MAX,
            u64::from(sel.offset),
            u64::from(sel.stride),
            mask,
        ) {
            return false;
        }
    } else if sel.stride == 0 {
        let Some(m) = Vs::decode(material_value) else {
            return false;
        };
        if !can_read_indexed_selector(m, sel.offset) {
            return false;
        }
        let records = m.records();
        if m.format() != 0 && records > sel.first_record && sel.offset < m.stride() {
            if sel.record_step == 0 {
                return false;
            }
            let stride = u64::from(m.stride());
            if !read_keys(
                reads,
                keys,
                m.base48(),
                m.size(),
                u64::from(sel.first_record) * stride + u64::from(sel.offset),
                u64::from(sel.record_step) * stride,
                u64::from((records - sel.first_record - 1) / sel.record_step + 1),
            ) {
                return false;
            }
        }
        keys.push(0);
    } else {
        let Some(m) = Vs::decode(material_value) else {
            return false;
        };
        if sel.stride < 4 || !sel.stride.is_power_of_two() || sel.offset & 3 != 0 {
            return false;
        }
        let stride = u64::from(sel.stride);
        let domain_count = (1u64 << 32) / stride;
        let available = m.size().saturating_sub(u64::from(sel.offset));
        let count = domain_count.min(if available < 4 {
            0
        } else {
            (available - 4) / stride + 1
        });
        if count > MAX_PROBES
            || !read_keys(
                reads,
                keys,
                m.base48(),
                m.size(),
                u64::from(sel.offset),
                stride,
                count,
            )
        {
            return false;
        }
        if count < domain_count {
            keys.push(0);
        }
    }
    if sel.byte_ranges.is_empty() {
        for key in keys.iter_mut() {
            let mut field = key.wrapping_shr(sel.bit_offset) & sel.bit_mask;
            if field > sel.zero_above {
                field = 0;
            }
            *key = field.min(sel.maximum);
        }
        if let Some(x) = sel.excluded {
            keys.retain(|&k| k != x);
        }
        keys.sort_unstable();
        keys.dedup();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_hash_is_xxh3_of_the_bytes() {
        let w: Vec<u32> = (0..3000u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(words_hash(&w, 0), xxhash_rust::xxh3::xxh3_64(&b));
        assert_eq!(words_hash(&w[..5], 1), xxhash_rust::xxh3::xxh3_64_with_seed(&b[..20], 1));
    }

    #[test]
    fn indexed_selector_reads() {
        // records 4, stride 16, aligned base: readable; misaligned offset: not
        let m = Vs([0x1000, 16 << 16, 4, 4 << 12]);
        assert!(can_read_indexed_selector(m, 4));
        assert!(!can_read_indexed_selector(m, 2));
        assert!(can_read_indexed_selector(m, 16));
    }
}
