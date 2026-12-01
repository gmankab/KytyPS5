//! The Rust walker (`psvi-walk`) behind `PSVI_WALK=c|rust|verify` (default `c`).
//!
//! `rust`: programs front end A lowers (every plan of the reference sets) are walked by the
//! compiled executor and resolve's outputs are filled from its results; a program it does not
//! cover, an evaluation deeper than the bound, and live call programs keep the C walk. `verify`
//! walks both and counts stages whose results differ (descriptors, flattened SRT,
//! specialization, failure, and the loaded byte ranges; must be zero). The walk-side adapters
//! (guest memory, image heap, heap rows) are here so the call site stays one branch.

use crate::heap::{RecordingHeap, RecordingRows};
use crate::resolve::{BufferRange, ResolvedStage, vsharp_range};
use psvi_ir::resolved::GuestRange;
use psvi_shader::{Access, HeapRowSource, ImageHeapRequest, ImageHeapSource, Plan, Specialization};
use psvi_walk::fast::Fast;
use psvi_walk::{WalkError, WalkMemory};

/// Which walker resolve runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WalkMode {
    #[default]
    C,
    Rust,
    Verify,
}

impl WalkMode {
    /// `PSVI_WALK=c|rust|verify` (anything else: `c`).
    pub fn from_env() -> Self {
        match std::env::var("PSVI_WALK").as_deref() {
            Ok("rust") => WalkMode::Rust,
            Ok("verify") => WalkMode::Verify,
            _ => WalkMode::C,
        }
    }
}

/// Builds the compiled walk program of a plan (front end A); `None`: not covered.
pub fn lower_plan(plan: &Plan) -> Option<Fast> {
    let bytes = plan.serialize().ok()?;
    let decoded = psvi_walk::old::decode::decode(bytes.bytes()).ok()?;
    let prog = psvi_walk::old::lower(&decoded).ok()?;
    Some(Fast::new(prog))
}

/// Guest memory as the Rust walker reads it (the stage's byte reader straight into the dword
/// buffer; loads go through the walker's line cache, so one read per 256-byte line).
pub struct Mem<'a>(pub &'a dyn crate::work::StageMemory);

impl WalkMemory for Mem<'_> {
    fn page(&self, page: u64) -> Option<&[u32; 1024]> {
        crate::derive::GuestBytes::page(self.0, page)
    }
    fn read_dword(&self, address: u64) -> Option<u32> {
        let mut v = [0u32];
        self.read_dwords(address, &mut v).then_some(v[0])
    }
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        #[cfg(target_endian = "little")]
        {
            crate::derive::GuestBytes::read(self.0, address, bytemuck::cast_slice_mut(out))
        }
        #[cfg(not(target_endian = "little"))]
        {
            crate::heap::TableReader::read_dwords(self.0, address, out)
        }
    }
}

/// The recording image heap seen through the Rust walker's trait. `discard`: the caller
/// discards the walk once [`RecordingHeap::redo_needed`] (a parallel walk whose op is then redone
/// serially), so a declined acquisition ends the walk early
/// ([`psvi_walk::ImageHeap::walk_discarded`]).
pub struct Heap<'a, 'h> {
    pub heap: &'a RecordingHeap<'h>,
    pub discard: bool,
}

impl psvi_walk::ImageHeap for Heap<'_, '_> {
    fn acquire(
        &self,
        r: &psvi_walk::HeapRequest,
        kinds: &mut Vec<psvi_walk::Descriptor>,
    ) -> Option<(u64, u32)> {
        let req = ImageHeapRequest {
            base: r.base,
            size: r.size,
            step: r.step,
            first: r.first,
            count: r.count,
            root_image: r.root_image,
            root_key: r.root_key,
        };
        let v = self.heap.acquire(&req)?;
        kinds.extend(v.kinds.iter().map(|d| psvi_walk::Descriptor {
            dwords: d.dwords,
            count: d.dword_count,
        }));
        Some((v.slots, v.slot_count))
    }
    fn walk_discarded(&self) -> bool {
        self.discard && self.heap.redo_needed()
    }
}

/// The recording heap rows seen through the Rust walker's trait.
pub struct Rows<'a, 'h>(pub &'a RecordingRows<'h>);

impl psvi_walk::HeapRows for Rows<'_, '_> {
    fn acquire(&self, shader: u64, source: u32, count: u64, rows: &mut Vec<u32>) -> Option<u32> {
        let (first, r) = self.0.acquire(shader, source, count)?;
        rows.extend_from_slice(r);
        Some(first)
    }
}

/// A descriptor as resolve's binding code reads it (from either walker).
#[derive(Clone, Copy, Debug)]
pub struct D {
    pub dwords: [u32; 8],
    pub dword_count: u32,
}

/// Descriptors of either walker's output.
#[derive(Clone, Copy)]
pub enum Descs<'a> {
    C(&'a [psvi_shader::Descriptor]),
    R(&'a [psvi_walk::Descriptor]),
}

impl<'a> Descs<'a> {
    pub fn len(&self) -> usize {
        match self {
            Descs::C(v) => v.len(),
            Descs::R(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, i: usize) -> D {
        match self {
            Descs::C(v) => D {
                dwords: v[i].dwords,
                dword_count: v[i].dword_count,
            },
            Descs::R(v) => D {
                dwords: v[i].dwords,
                dword_count: v[i].count,
            },
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = D> + 'a {
        let s = *self;
        (0..s.len()).map(move |i| s.get(i))
    }
}

/// One walk's results, from the C or the Rust walker.
pub enum Out<'a> {
    C(psvi_shader::WalkOutput<'a>),
    R(psvi_walk::WalkOutput<'a>, u64),
}

impl<'a> Out<'a> {
    pub fn specialization(&self) -> &'a [u8] {
        match self {
            Out::C(o) => o.specialization(),
            Out::R(o, _) => o.specialization(),
        }
    }
    pub fn specialization_hash(&self) -> u64 {
        match self {
            Out::C(o) => o.specialization_hash(),
            Out::R(_, h) => *h,
        }
    }
    pub fn buffers(&self) -> Descs<'a> {
        match self {
            Out::C(o) => Descs::C(o.buffers()),
            Out::R(o, _) => Descs::R(o.buffers()),
        }
    }
    pub fn images(&self) -> Descs<'a> {
        match self {
            Out::C(o) => Descs::C(o.images()),
            Out::R(o, _) => Descs::R(o.images()),
        }
    }
    pub fn samplers(&self) -> Descs<'a> {
        match self {
            Out::C(o) => Descs::C(o.samplers()),
            Out::R(o, _) => Descs::R(o.samplers()),
        }
    }
    /// The walk's uniform-fill result.
    pub fn uniform_fill(&self) -> crate::fill::UniformFill {
        match self {
            Out::C(o) => {
                let u = o.uniform_fill();
                crate::fill::UniformFill {
                    kind: u.kind,
                    resource: u.resource,
                    group_stride: u.group_stride,
                    words: u.words,
                    value: u.value,
                    bounded_elements: u.bounded_elements,
                }
            }
            Out::R(o, _) => {
                let u = o.uniform_fill();
                crate::fill::UniformFill {
                    kind: u.kind,
                    resource: u.resource,
                    group_stride: u.group_stride,
                    words: u.words,
                    value: u.value,
                    bounded_elements: u.bounded_elements,
                }
            }
        }
    }
    /// The walk read memory for the specialization.
    pub fn has_specialization_reads(&self) -> bool {
        match self {
            Out::C(o) => !o.specialization_reads().is_empty(),
            Out::R(o, _) => !o.specialization_reads().is_empty(),
        }
    }
    pub fn flattened_srt(&self) -> &'a [u32] {
        match self {
            Out::C(o) => o.flattened_srt(),
            Out::R(o, _) => o.flattened_srt(),
        }
    }
    /// Appends the walk's loads as byte ranges (GPU dependence).
    pub fn push_loads(&self, out: &mut Vec<GuestRange>) {
        match self {
            Out::C(o) => crate::work::push_loads(out, o.walker_loads()),
            Out::R(o, _) => out.extend(o.load_ranges().iter().map(|&(a, n)| GuestRange {
                address: a,
                bytes: u64::from(n),
            })),
        }
    }
    /// [`Self::stage`] of a Rust walk with the access lists given (no C plan); `None` for a C
    /// walk.
    pub fn stage_access(
        &self,
        bacc: &[psvi_shader::Access],
        iacc: &[psvi_shader::Access],
        oracle_bytes: bool,
    ) -> Option<ResolvedStage> {
        match self {
            Out::C(_) => None,
            Out::R(o, _) => Some(stage_from_rust_access(o, bacc, iacc, oracle_bytes)),
        }
    }

    /// The resolved stage (verification detail).
    pub fn stage(&self, plan: &Plan, oracle_bytes: bool) -> ResolvedStage {
        match self {
            Out::C(o) => crate::resolve::stage_from_output(o, plan, oracle_bytes),
            Out::R(o, _) => stage_from_rust(o, plan, oracle_bytes),
        }
    }
}

fn u(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

fn push_desc(o: &mut Vec<u8>, d: &psvi_walk::Descriptor) {
    u(o, d.count);
    for w in d.dwords {
        u(o, w);
    }
}

/// `resolve::stage_from_output` for the Rust walker's output.
pub fn stage_from_rust(
    out: &psvi_walk::WalkOutput<'_>,
    plan: &Plan,
    oracle_bytes: bool,
) -> ResolvedStage {
    stage_from_rust_access(out, plan.buffer_access(), plan.image_access(), oracle_bytes)
}

/// [`stage_from_rust`] with the plan's access lists given (cached walk programs).
pub fn stage_from_rust_access(
    out: &psvi_walk::WalkOutput<'_>,
    access: &[psvi_shader::Access],
    iacc: &[psvi_shader::Access],
    oracle_bytes: bool,
) -> ResolvedStage {
    let (b, i, s, f) = (
        out.buffers(),
        out.images(),
        out.samplers(),
        out.flattened_srt(),
    );
    let (mut core, mut it, mut misc) = (Vec::new(), Vec::new(), Vec::new());
    if oracle_bytes {
        for n in [b.len(), i.len(), s.len(), f.len()] {
            u(&mut core, n as u32);
        }
        for d in b.iter().chain(i).chain(s) {
            push_desc(&mut core, d);
        }
        for w in f {
            u(&mut core, *w);
        }
        let tables = out.indirect_tables();
        u(&mut it, tables.len() as u32);
        for t in tables {
            for v in [
                t.root_resource,
                t.header_word,
                t.entries.len() as u32,
                t.class_index.len() as u32,
            ] {
                u(&mut it, v);
            }
            for e in &t.entries {
                push_desc(&mut it, e);
            }
            for c in &t.class_index {
                u(&mut it, *c);
            }
        }
        let uf = out.uniform_fill();
        for v in [
            0,
            uf.kind,
            uf.resource,
            uf.group_stride[0],
            uf.group_stride[1],
            uf.group_stride[2],
            uf.words,
            uf.value,
            uf.bounded_elements,
        ] {
            u(&mut misc, v);
        }
    }
    let spec = out.specialization().to_vec();
    let decoded = Specialization::decode(&spec).ok();
    let specialization_oracle = if oracle_bytes {
        decoded
            .as_ref()
            .map(|s| s.to_oracle_bytes())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let root_of = |k: usize, n: usize, f: &dyn Fn(&Specialization) -> Option<u32>| {
        if k < n {
            k
        } else {
            decoded
                .as_ref()
                .and_then(f)
                .map_or(usize::MAX, |r| r as usize)
        }
    };
    let image_access = (0..i.len())
        .map(|k| {
            let r = root_of(k, iacc.len(), &|s| s.images.get(k).map(|x| x.indirect_root));
            iacc.get(r).copied().unwrap_or(Access {
                read: true,
                written: false,
                atomic: false,
            })
        })
        .collect();
    let buffer_ranges = b
        .iter()
        .enumerate()
        .map(|(k, d)| {
            let r = root_of(k, access.len(), &|s| {
                s.buffers.get(k).map(|x| x.indirect_root)
            });
            let (address, bytes) = vsharp_range(&d.dwords);
            BufferRange {
                address,
                bytes,
                access: access.get(r).copied().unwrap_or_default(),
            }
        })
        .collect();
    let loads = out.loads();
    let nloads: u32 = out.load_ranges().iter().map(|r| r.1 / 4).sum();
    ResolvedStage {
        specialization: spec,
        specialization_oracle,
        core,
        indirect_tables: it,
        misc,
        module_id: None,
        walker_loads: nloads,
        load_addrs: if oracle_bytes {
            loads.iter().map(|l| l.0).collect()
        } else {
            Vec::new()
        },
        buffer_ranges,
        buffers: b
            .iter()
            .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]])
            .collect(),
        images: i.iter().map(|d| (d.dwords, d.count)).collect(),
        image_access,
        samplers: s
            .iter()
            .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]])
            .collect(),
        flat_srt: f.to_vec(),
    }
}

/// Byte ranges sorted and merged (both walkers' loads compare in this form).
fn normalized(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    let mut o: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, n) in v {
        match o.last_mut() {
            Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
            _ => o.push((a, n)),
        }
    }
    o
}

/// Whether the C and Rust results of one stage agree (verify mode); `None` when they do, else
/// the first differing part.
pub fn same(
    c: &Result<psvi_shader::WalkOutput<'_>, psvi_shader::Error>,
    r: &Result<psvi_walk::WalkOutput<'_>, WalkError>,
) -> Option<&'static str> {
    match (c, r) {
        (Err(_), Err(WalkError::Failed(_))) => None,
        (Ok(c), Ok(r)) => {
            let eq = |a: &[psvi_shader::Descriptor], b: &[psvi_walk::Descriptor]| {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.dwords == y.dwords && x.dword_count == y.count)
            };
            let cl = normalized(
                c.walker_loads()
                    .chunks_exact(2)
                    .map(|p| (p[0] & !3, 4))
                    .collect(),
            );
            let rl = normalized(
                r.load_ranges()
                    .iter()
                    .map(|&(a, n)| (a, u64::from(n)))
                    .collect(),
            );
            if c.specialization() != r.specialization() {
                Some("specialization")
            } else if !eq(c.buffers(), r.buffers()) {
                Some("buffers")
            } else if !eq(c.images(), r.images()) {
                Some("images")
            } else if !eq(c.samplers(), r.samplers()) {
                Some("samplers")
            } else if c.flattened_srt() != r.flattened_srt() {
                Some("flattened srt")
            } else if c.indirect_tables().len() != r.indirect_tables().len() {
                Some("indirect tables")
            } else if !c.walker_loads().is_empty() && cl != rl {
                Some("loads")
            } else {
                None
            }
        }
        (Ok(_), Err(_)) => Some("rust failed"),
        (Err(_), Ok(_)) => Some("c failed"),
        (Err(_), Err(_)) => Some("rust not covered"),
    }
}

/// XXH3 of the specialization bytes (what the C interface reports as its hash).
pub fn spec_hash(spec: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(spec)
}
