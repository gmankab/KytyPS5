//! How shader walks depend on GPU-written memory.
//!
//! A stage's resources (descriptors, flattened-SRT words, specialization and so the module) come
//! from the translator's walk over guest memory. When a dword the walk loads lies in a range an
//! earlier GPU op of the frame writes, the CPU cannot know the walk's result at release. This
//! crate classifies each such load by what it decides, from two sources:
//!
//! - the walker's own static tags (library ABI 1.4, feature `load-tags`): a load compiled as
//!   FORWARDED only fills one flattened-SRT word; one compiled as BRANCH-ONLY reaches only branch
//!   conditions;
//! - perturbation: the walk is repeated with the dword replaced (the value the capture holds at
//!   its end, value + 1, 0 or 0x7fff, all bits flipped) and the result compared with the base walk
//!   ([`diff`]).
//!
//! The classes ([`UseClass`]) follow the remedies: (a) a forwarded value (the shader can load it
//! itself), (b) a buffer descriptor selection (IndirectBuffer: the shader loads the V#), (c) an
//! image or sampler selection, (d) a branch that decides which resources are active (branch
//! union), (e) a specialization field other than a selected buffer's own fields.

#![deny(unsafe_code)]

/// Flagged translations through the C ABI (feature `variants`, library ABI >= 1.5).
#[cfg(feature = "variants")]
pub mod raw;

use psvi_resolve::resolve::ResolvedStage;
use psvi_shader::Specialization;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// What changed between two walks of one stage (bit set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Effect(pub u32);

impl Effect {
    pub const FLAT: u32 = 1 << 0;
    pub const BUFFER: u32 = 1 << 1;
    pub const IMAGE: u32 = 1 << 2;
    pub const SAMPLER: u32 = 1 << 3;
    /// Indirect descriptor tables (materializer).
    pub const TABLE: u32 = 1 << 4;
    /// A buffer's specialization fields changed together with its V#.
    pub const SPEC_SELECTED_BUFFER: u32 = 1 << 5;
    /// A buffer's specialization fields changed while its V# did not.
    pub const SPEC_BUFFER_OTHER: u32 = 1 << 6;
    pub const SPEC_IMAGE: u32 = 1 << 7;
    pub const SPEC_SAMPLER: u32 = 1 << 8;
    /// Resource counts in the specialization changed.
    pub const SPEC_COUNT: u32 = 1 << 9;
    /// Same number of loads, other addresses (an index or pointer moved them).
    pub const LOADS_MOVED: u32 = 1 << 10;
    /// Another number of loads (another path through the walk).
    pub const LOADS_PATH: u32 = 1 << 11;
    /// Branch-union / uniform-fill words.
    pub const MISC: u32 = 1 << 12;
    /// The perturbed walk failed.
    pub const FAIL: u32 = 1 << 13;
    /// A changed buffer is written or atomically accessed by the shader (a store V#).
    pub const BUFFER_WRITTEN: u32 = 1 << 14;
    /// A call program linked another callee set (another plan and module).
    pub const LINK: u32 = 1 << 15;

    pub const NAMES: [&'static str; 16] = [
        "flat",
        "buffer",
        "image",
        "sampler",
        "table",
        "spec-selected-buffer",
        "spec-buffer-other",
        "spec-image",
        "spec-sampler",
        "spec-count",
        "loads-moved",
        "loads-path",
        "misc",
        "fail",
        "buffer-written",
        "link",
    ];

    pub fn has(self, bits: u32) -> bool {
        self.0 & bits != 0
    }

    /// Anything a consumer of the walk would see (not only which addresses it read).
    pub fn visible(self) -> bool {
        self.0 & !(Self::LOADS_MOVED | Self::LOADS_PATH) != 0
    }

    pub fn names(self) -> String {
        let v: Vec<&str> = Self::NAMES
            .iter()
            .enumerate()
            .filter(|(b, _)| self.0 & (1 << b) != 0)
            .map(|(_, n)| *n)
            .collect();
        if v.is_empty() {
            "-".into()
        } else {
            v.join(",")
        }
    }
}

/// The walker's static tag of a load (library ABI 1.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tag {
    #[default]
    None,
    /// Only copied into one flattened-SRT word.
    Forwarded,
    /// Reaches only branch conditions (and flattened-SRT words that are the load itself).
    BranchOnly,
}

/// Remedy classes, in the task's order. `Insensitive` loads change nothing visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UseClass {
    Insensitive,
    /// (a) value forwarded into the flattened SRT.
    Forwarded,
    /// (b) selects or is the descriptor of a buffer the shader only reads (incl. that buffer's
    /// own specialization fields).
    Buffer,
    /// (c) selects or is an image or sampler descriptor.
    Texture,
    /// (d) decides which resources are active (branch condition / another walk path).
    Branch,
    /// (e) a specialization field beyond a selected buffer's own fields.
    Specialization,
    /// (b') selects or is the descriptor of a buffer the shader writes or accesses atomically.
    BufferWrite,
}

impl UseClass {
    pub const ALL: [UseClass; 7] = [
        UseClass::Insensitive,
        UseClass::Forwarded,
        UseClass::Buffer,
        UseClass::BufferWrite,
        UseClass::Texture,
        UseClass::Branch,
        UseClass::Specialization,
    ];

    pub fn letter(self) -> &'static str {
        match self {
            UseClass::Insensitive => "-",
            UseClass::Forwarded => "a",
            UseClass::Buffer => "b",
            UseClass::Texture => "c",
            UseClass::Branch => "d",
            UseClass::Specialization => "e",
            UseClass::BufferWrite => "w",
        }
    }

    pub fn from_letter(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|c| c.letter() == s)
    }

    pub fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// Sorted, de-duplicated dword addresses.
pub fn load_set(loads: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut v: Vec<u64> = loads.into_iter().map(|a| a & !3).collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn spec_fields(a: &Specialization, b: &Specialization, out: &mut BTreeSet<String>) -> (Vec<usize>, bool, bool, bool) {
    // (buffers whose fields differ, image fields, sampler fields, counts)
    let mut bufs = Vec::new();
    let counts = a.buffers.len() != b.buffers.len()
        || a.images.len() != b.images.len()
        || a.samplers.len() != b.samplers.len();
    if counts {
        out.insert("counts".into());
    }
    for (k, (x, y)) in a.buffers.iter().zip(&b.buffers).enumerate() {
        let mut any = false;
        let mut f = |n: &str, d: bool| {
            if d {
                out.insert(format!("buffer.{n}"));
                any = true;
            }
        };
        f("packed_stride", x.packed_stride != y.packed_stride);
        f("descriptor_format", x.descriptor_format != y.descriptor_format);
        f("descriptor_swizzle", x.descriptor_swizzle != y.descriptor_swizzle);
        f("zero_stride_oob", x.zero_stride_oob != y.zero_stride_oob);
        f("scalar_empty", x.scalar_empty != y.scalar_empty);
        f("indirect_root", x.indirect_root != y.indirect_root);
        f(
            "indirect_mapping_offset",
            x.indirect_mapping_offset != y.indirect_mapping_offset,
        );
        f(
            "indirect_search_iterations",
            x.indirect_search_iterations != y.indirect_search_iterations,
        );
        f("heap_rows", x.heap_rows != y.heap_rows);
        if any {
            bufs.push(k);
        }
    }
    let mut img = false;
    for (x, y) in a.images.iter().zip(&b.images) {
        let mut f = |n: &str, d: bool| {
            if d {
                out.insert(format!("image.{n}"));
                img = true;
            }
        };
        f("numeric_class", x.numeric_class != y.numeric_class);
        f("dimension", x.dimension != y.dimension);
        f("mip_count", x.mip_count != y.mip_count);
        f("conversion_format", x.conversion_format != y.conversion_format);
        f("shader_swizzle", x.shader_swizzle != y.shader_swizzle);
        f("srgb_decode", x.srgb_decode != y.srgb_decode);
        f("indirect_root", x.indirect_root != y.indirect_root);
        f(
            "indirect_mapping_offset",
            x.indirect_mapping_offset != y.indirect_mapping_offset,
        );
        f(
            "indirect_search_iterations",
            x.indirect_search_iterations != y.indirect_search_iterations,
        );
        f("cube", x.cube != y.cube);
        f("skip_degamma", x.skip_degamma != y.skip_degamma);
        f("fmask", x.fmask != y.fmask);
        f("heap", x.heap != y.heap);
        f("clamp_half_float", x.clamp_half_float != y.clamp_half_float);
    }
    let mut smp = false;
    for (x, y) in a.samplers.iter().zip(&b.samplers) {
        if x != y {
            out.insert("sampler.indirect".into());
            smp = true;
        }
    }
    (bufs, img, smp, counts)
}

/// What differs between the base walk and a perturbed one. `base_loads` / `alt_loads` are the
/// walks' load sets ([`load_set`]); the perturbed address itself is ignored. Specialization field
/// names (`buffer.zero_stride_oob`, `image.mip_count`, ...) go to `fields`.
pub fn diff(
    base: &ResolvedStage,
    base_loads: &[u64],
    alt: &ResolvedStage,
    alt_loads: &[u64],
    perturbed: u64,
    fields: &mut BTreeSet<String>,
) -> Effect {
    let mut e = 0u32;
    if base.flat_srt != alt.flat_srt {
        e |= Effect::FLAT;
    }
    let changed_buffers: BTreeSet<usize> = (0..base.buffers.len().max(alt.buffers.len()))
        .filter(|&k| base.buffers.get(k) != alt.buffers.get(k))
        .collect();
    if !changed_buffers.is_empty() {
        e |= Effect::BUFFER;
        let written = |s: &ResolvedStage, k: usize| {
            s.buffer_ranges
                .get(k)
                .is_some_and(|r| r.access.written || r.access.atomic)
        };
        if changed_buffers.iter().any(|&k| written(base, k) || written(alt, k)) {
            e |= Effect::BUFFER_WRITTEN;
        }
    }
    if base.images != alt.images {
        e |= Effect::IMAGE;
    }
    if base.samplers != alt.samplers {
        e |= Effect::SAMPLER;
    }
    if base.indirect_tables != alt.indirect_tables {
        e |= Effect::TABLE;
    }
    if base.misc != alt.misc {
        e |= Effect::MISC;
    }
    if base.specialization != alt.specialization {
        match (
            Specialization::decode(&base.specialization),
            Specialization::decode(&alt.specialization),
        ) {
            (Ok(a), Ok(b)) => {
                let (bufs, img, smp, counts) = spec_fields(&a, &b, fields);
                for k in bufs {
                    // A buffer whose V# came from an indirect table counts as selected when the
                    // tables changed.
                    if changed_buffers.contains(&k) || e & Effect::TABLE != 0 {
                        e |= Effect::SPEC_SELECTED_BUFFER;
                    } else {
                        e |= Effect::SPEC_BUFFER_OTHER;
                    }
                }
                if img {
                    e |= Effect::SPEC_IMAGE;
                }
                if smp {
                    e |= Effect::SPEC_SAMPLER;
                }
                if counts {
                    e |= Effect::SPEC_COUNT;
                }
            }
            _ => {
                fields.insert("undecodable".into());
                e |= Effect::SPEC_COUNT;
            }
        }
    }
    let p = perturbed & !3;
    let a: Vec<u64> = base_loads.iter().copied().filter(|&x| x != p).collect();
    let b: Vec<u64> = alt_loads.iter().copied().filter(|&x| x != p).collect();
    if a.len() != b.len() {
        e |= Effect::LOADS_PATH;
    } else if a != b {
        e |= Effect::LOADS_MOVED;
    }
    Effect(e)
}

/// Whether a variant's specialization is the base's with some buffer entries dropped: images and
/// samplers equal, the variant's buffers a subsequence of the base's (fields other than
/// `indirect_root` compared). This is what precompiling a variant from a recipe's recorded
/// (base) specialization needs. `None` when either blob does not decode.
pub fn spec_is_projection(base: &[u8], variant: &[u8]) -> Option<bool> {
    spec_projection_detail(base, variant).map(|d| d == "projection")
}

/// [`spec_is_projection`] with the reason: "projection", "images", "samplers", "buffers".
pub fn spec_projection_detail(base: &[u8], variant: &[u8]) -> Option<&'static str> {
    let (b, v) = (Specialization::decode(base).ok()?, Specialization::decode(variant).ok()?);
    if b.images != v.images {
        return Some("images");
    }
    if b.samplers != v.samplers {
        return Some("samplers");
    }
    let key = |x: &psvi_shader::BufferSpec| {
        let mut y = *x;
        y.indirect_root = 0;
        y
    };
    let mut it = b.buffers.iter().map(key);
    Some(if v.buffers.iter().map(key).all(|x| it.any(|y| y == x)) {
        "projection"
    } else {
        "buffers"
    })
}

/// The specialization fields that differ between two blobs ("counts" when the resource counts
/// differ, "undecodable" when either blob does not decode), comma-separated; empty when equal.
pub fn spec_field_diff(a: &[u8], b: &[u8]) -> String {
    if a == b {
        return String::new();
    }
    let (Ok(x), Ok(y)) = (Specialization::decode(a), Specialization::decode(b)) else {
        return "undecodable".into();
    };
    let mut out = BTreeSet::new();
    spec_fields(&x, &y, &mut out);
    if out.is_empty() {
        out.insert("other".into());
    }
    out.into_iter().collect::<Vec<_>>().join(",")
}

/// Plan fact for class (a): flattened-SRT word `flat_word` of a stage is the guest dword at
/// `address`, which op `producer` (an earlier GPU op of the frame) writes; the host leaves the word
/// as the release-time bytes give it and copies the dword into the uploaded flattened SRT on the GPU
/// after the producer (or the shader loads it by device address: the GPU-descriptor variant).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ForwardCopy {
    pub flat_word: u32,
    pub address: u64,
    pub producer: u32,
}

/// Why a forwarded load cannot become a [`ForwardCopy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardRefusal {
    /// The walker tagged a word the plan does not list as forwarded (tag and plan disagree).
    NotInPlan,
    /// The module's host interprets the word (address base / acceleration structure).
    HostRead,
}

/// The copies one walk needs: `tags` are the walker's FORWARDED reports of the walk (guest address,
/// flat word), `plan_words` the plan's static forwarded words (`kyty_shader_plan_forwarded_words`,
/// sorted), `host_slots` the flat words the selected module's host reads (address bases), and
/// `producer` the newest earlier GPU op of the frame writing a dword (None: the CPU bytes are
/// current, no copy). Copies sorted by word; refusals with their word.
pub fn forward_copies(
    tags: &[(u64, u32)],
    plan_words: &[u32],
    host_slots: &[u32],
    producer: impl Fn(u64) -> Option<u32>,
) -> (Vec<ForwardCopy>, Vec<(u32, ForwardRefusal)>) {
    let mut copies = Vec::new();
    let mut refused = Vec::new();
    for &(address, word) in tags {
        let Some(p) = producer(address & !3) else {
            continue;
        };
        if plan_words.binary_search(&word).is_err() {
            refused.push((word, ForwardRefusal::NotInPlan));
        } else if host_slots.contains(&word) {
            refused.push((word, ForwardRefusal::HostRead));
        } else {
            copies.push(ForwardCopy {
                flat_word: word,
                address: address & !3,
                producer: p,
            });
        }
    }
    copies.sort_unstable();
    copies.dedup();
    (copies, refused)
}

/// The class of one load from its tag and the effects of its perturbations.
pub fn classify(tag: Tag, effects: &[Effect]) -> UseClass {
    let all = effects.iter().fold(0u32, |m, e| m | e.0);
    let all = Effect(all);
    if !effects.iter().any(|e| e.visible()) {
        return UseClass::Insensitive;
    }
    if all.has(Effect::SPEC_IMAGE | Effect::SPEC_SAMPLER | Effect::SPEC_COUNT | Effect::SPEC_BUFFER_OTHER) {
        return UseClass::Specialization;
    }
    if tag == Tag::BranchOnly {
        return UseClass::Branch;
    }
    if all.has(Effect::IMAGE | Effect::SAMPLER) {
        return UseClass::Texture;
    }
    if all.has(Effect::BUFFER_WRITTEN) {
        return UseClass::BufferWrite;
    }
    if all.has(Effect::BUFFER | Effect::TABLE | Effect::SPEC_SELECTED_BUFFER) {
        return UseClass::Buffer;
    }
    if tag == Tag::Forwarded || all.has(Effect::FLAT) && !all.has(Effect::LOADS_PATH) {
        return UseClass::Forwarded;
    }
    // Only branch-union / uniform-fill words or the walk's path changed.
    UseClass::Branch
}

/// Remedy sets in the order they would be built (cumulative), as class bit masks.
pub const REMEDIES: [(&str, u8); 6] = [
    ("a", 1 << 1),
    ("a+b", (1 << 1) | (1 << 2)),
    ("a+b+w", (1 << 1) | (1 << 2) | (1 << 6)),
    ("a+b+w+d", (1 << 1) | (1 << 2) | (1 << 6) | (1 << 4)),
    ("a+b+w+c+d", (1 << 1) | (1 << 2) | (1 << 6) | (1 << 3) | (1 << 4)),
    ("all", 0x7f),
];

/// A stage is covered by a remedy set when every class of its sensitive GPU-dependent loads is in
/// the set (`classes`: [`UseClass::bit`] mask, insensitive loads ignored).
pub fn covered(classes: u8, remedy: u8) -> bool {
    let c = classes & !UseClass::Insensitive.bit();
    c & !remedy == 0
}

/// One analysed stage (a TSV row).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageRow {
    pub set: String,
    pub frame: u32,
    pub op: u32,
    pub kind: String,
    pub program: u64,
    /// The stage equals the oracle (no oracle: true).
    pub oracle_equal: bool,
    /// The module id equals the oracle's.
    pub module_equal: bool,
    pub loads: u32,
    /// Loads inside ranges an earlier GPU op of the frame writes (range level).
    pub dirty: u32,
    /// Of them, on pages the capture's GPU write-back names (page level).
    pub dirty_pages: u32,
    /// Of them analysed (cap).
    pub analysed: u32,
    /// Classes of the analysed dirty loads ([`UseClass::bit`] mask).
    pub classes: u8,
    /// Same, only loads on write-back pages.
    pub classes_pages: u8,
    /// Dirty loads on write-back pages whose capture-end value differs from the release-time
    /// value (GPU-produced values the release-time walk did not see).
    pub changed: u32,
    /// Classes of those loads.
    pub classes_changed: u8,
    /// The walk with every changed load at its capture-end value differs from the base walk.
    pub late_differs: bool,
    /// ... and then equals the oracle.
    pub late_equals_oracle: bool,
    pub fields: String,
    /// Specialization fields the changed loads decide.
    pub fields_changed: String,
    /// Nearest producer: (op distance, program, kind).
    pub producer: String,
}

impl StageRow {
    pub const HEADER: &'static str = "set\tframe\top\tkind\tprogram\toracle_equal\tmodule_equal\tloads\tdirty\tdirty_pages\tanalysed\tclasses\tclasses_pages\tchanged\tclasses_changed\tlate_differs\tlate_equals_oracle\tfields\tfields_changed\tproducer";

    pub fn to_tsv(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.set,
            self.frame,
            self.op,
            self.kind,
            self.program,
            u8::from(self.oracle_equal),
            u8::from(self.module_equal),
            self.loads,
            self.dirty,
            self.dirty_pages,
            self.analysed,
            class_letters(self.classes),
            class_letters(self.classes_pages),
            self.changed,
            class_letters(self.classes_changed),
            u8::from(self.late_differs),
            u8::from(self.late_equals_oracle),
            if self.fields.is_empty() { "-" } else { &self.fields },
            if self.fields_changed.is_empty() { "-" } else { &self.fields_changed },
            if self.producer.is_empty() { "-" } else { &self.producer },
        )
    }

    pub fn from_tsv(line: &str) -> Option<Self> {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 20 || f[0] == "set" {
            return None;
        }
        Some(Self {
            set: f[0].into(),
            frame: f[1].parse().ok()?,
            op: f[2].parse().ok()?,
            kind: f[3].into(),
            program: u64::from_str_radix(f[4], 16).ok()?,
            oracle_equal: f[5] == "1",
            module_equal: f[6] == "1",
            loads: f[7].parse().ok()?,
            dirty: f[8].parse().ok()?,
            dirty_pages: f[9].parse().ok()?,
            analysed: f[10].parse().ok()?,
            classes: parse_letters(f[11]),
            classes_pages: parse_letters(f[12]),
            changed: f[13].parse().ok()?,
            classes_changed: parse_letters(f[14]),
            late_differs: f[15] == "1",
            late_equals_oracle: f[16] == "1",
            fields: opt(f[17]),
            fields_changed: opt(f[18]),
            producer: opt(f[19]),
        })
    }
}

fn opt(s: &str) -> String {
    if s == "-" { String::new() } else { s.into() }
}

pub fn class_letters(mask: u8) -> String {
    let s: String = UseClass::ALL
        .iter()
        .filter(|c| mask & c.bit() != 0)
        .map(|c| c.letter())
        .collect();
    if s.is_empty() { "none".into() } else { s }
}

pub fn parse_letters(s: &str) -> u8 {
    if s == "none" {
        return 0;
    }
    s.chars()
        .filter_map(|c| UseClass::from_letter(&c.to_string()))
        .fold(0, |m, c| m | c.bit())
}

/// Which stages a summary counts and which class mask it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Population {
    /// Some load in a range an earlier GPU op of the frame writes (range level); all such loads.
    Range,
    /// Some such load on a page the capture's GPU write-back names; those loads.
    Page,
    /// The walk changes when the GPU-produced values (write-back pages, value differs at the end
    /// of the capture) replace the release-time ones; those loads.
    Late,
    /// The stage differs from the oracle and reads GPU-written ranges; changed loads (else the
    /// page-level ones).
    OracleMismatch,
}

impl Population {
    pub const ALL: [Population; 4] = [
        Population::Range,
        Population::Page,
        Population::Late,
        Population::OracleMismatch,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Population::Range => "range-level GPU-dependent",
            Population::Page => "page-level GPU-dependent",
            Population::Late => "release differs from late memory",
            Population::OracleMismatch => "oracle mismatch (GPU-dependent)",
        }
    }

    /// (counted, class mask, specialization fields) of a row.
    pub fn select(self, r: &StageRow) -> Option<(u8, &str)> {
        match self {
            Population::Range => (r.dirty > 0).then_some((r.classes, r.fields.as_str())),
            Population::Page => (r.dirty_pages > 0).then_some((r.classes_pages, r.fields.as_str())),
            Population::Late => r
                .late_differs
                .then_some((r.classes_changed, r.fields_changed.as_str())),
            Population::OracleMismatch => (!r.oracle_equal && r.dirty > 0).then(|| {
                if r.classes_changed & !UseClass::Insensitive.bit() != 0 {
                    (r.classes_changed, r.fields_changed.as_str())
                } else {
                    (r.classes_pages, r.fields.as_str())
                }
            }),
        }
    }
}

/// Per-set summary of stage rows for one population.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub stages: usize,
    /// Stages in the population.
    pub members: usize,
    /// Of them with at least one load that changes the walk (class other than insensitive).
    pub sensitive: usize,
    pub programs: BTreeSet<u64>,
    /// class -> (stages, programs); per stage kind too.
    pub by_class: BTreeMap<UseClass, (usize, BTreeSet<u64>)>,
    pub by_class_kind: BTreeMap<(UseClass, String), (usize, BTreeSet<u64>)>,
    /// remedy -> members covered.
    pub coverage: Vec<usize>,
    pub fields: BTreeMap<String, (usize, BTreeSet<u64>)>,
    /// Producer kinds of the members (nearest producer).
    pub producers: BTreeMap<String, usize>,
    /// Distance in ops to the nearest producer: (sum, n, max).
    pub distance: (u64, u64, u64),
}

impl Summary {
    pub fn add(&mut self, r: &StageRow, pop: Population) {
        self.stages += 1;
        if self.coverage.is_empty() {
            self.coverage = vec![0; REMEDIES.len()];
        }
        let Some((classes, fields)) = pop.select(r) else {
            return;
        };
        self.members += 1;
        self.programs.insert(r.program);
        let sens = classes & !UseClass::Insensitive.bit();
        for (i, (_, m)) in REMEDIES.iter().enumerate() {
            if covered(sens, *m) {
                self.coverage[i] += 1;
            }
        }
        if sens == 0 {
            return;
        }
        self.sensitive += 1;
        for c in UseClass::ALL {
            if c != UseClass::Insensitive && sens & c.bit() != 0 {
                let e = self.by_class.entry(c).or_default();
                e.0 += 1;
                e.1.insert(r.program);
                let e = self.by_class_kind.entry((c, r.kind.clone())).or_default();
                e.0 += 1;
                e.1.insert(r.program);
            }
        }
        for f in fields.split(',').filter(|f| !f.is_empty()) {
            let e = self.fields.entry(f.to_string()).or_default();
            e.0 += 1;
            e.1.insert(r.program);
        }
        if let Some((d, rest)) = r.producer.split_once(':') {
            let kind = rest.rsplit(':').next().unwrap_or("?");
            let prog = rest.split(':').next().unwrap_or("?");
            *self.producers.entry(format!("{kind}:{prog}")).or_default() += 1;
            if let Ok(d) = d.parse::<u64>() {
                self.distance.0 += d;
                self.distance.1 += 1;
                self.distance.2 = self.distance.2.max(d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage() -> ResolvedStage {
        ResolvedStage {
            flat_srt: vec![1, 2, 3],
            buffers: vec![[0x1000, 0, 16, 0]],
            images: vec![([7; 8], 8)],
            samplers: vec![[9; 4]],
            ..Default::default()
        }
    }

    #[test]
    fn diff_detects_each_part() {
        let b = stage();
        let loads = load_set([0x100, 0x104, 0x108]);
        let mut f = BTreeSet::new();
        let mut a = b.clone();
        a.flat_srt[1] = 5;
        let e = diff(&b, &loads, &a, &loads, 0x104, &mut f);
        assert_eq!(e.0, Effect::FLAT);
        assert_eq!(classify(Tag::None, &[e]), UseClass::Forwarded);
        let mut a = b.clone();
        a.buffers[0][0] = 0x2000;
        let moved = load_set([0x100, 0x104, 0x208]);
        let e = diff(&b, &loads, &a, &moved, 0x104, &mut f);
        assert!(e.has(Effect::BUFFER) && e.has(Effect::LOADS_MOVED));
        assert_eq!(classify(Tag::None, &[e]), UseClass::Buffer);
        let mut a = b.clone();
        a.images[0].0[3] = 1;
        let e = diff(&b, &loads, &a, &loads, 0x104, &mut f);
        assert_eq!(classify(Tag::None, &[e]), UseClass::Texture);
        // Only the path changed.
        let e = diff(&b, &loads, &b, &load_set([0x100, 0x104]), 0x104, &mut f);
        assert_eq!(e.0, Effect::LOADS_PATH);
        assert!(!e.visible());
        assert_eq!(classify(Tag::None, &[e]), UseClass::Insensitive);
        // Branch-only tag wins over descriptor effects of the path change.
        let mut a = b.clone();
        a.buffers[0] = [0; 4];
        let e = diff(&b, &loads, &a, &load_set([0x100]), 0x104, &mut f);
        assert_eq!(classify(Tag::BranchOnly, &[e]), UseClass::Branch);
        assert_eq!(classify(Tag::None, &[Effect::default()]), UseClass::Insensitive);
    }

    #[test]
    fn spec_fields_split_selected_buffers() {
        let mut s = Specialization::default();
        s.buffers.push(Default::default());
        s.buffers.push(Default::default());
        let mut b = stage();
        b.buffers.push([0x3000, 0, 4, 0]);
        b.specialization = s.encode();
        let mut s2 = s.clone();
        s2.buffers[1].zero_stride_oob = true;
        let mut a = b.clone();
        a.specialization = s2.encode();
        a.buffers[1] = [0; 4];
        let mut f = BTreeSet::new();
        let e = diff(&b, &[], &a, &[], 0, &mut f);
        assert!(e.has(Effect::SPEC_SELECTED_BUFFER) && !e.has(Effect::SPEC_BUFFER_OTHER));
        assert!(f.contains("buffer.zero_stride_oob"));
        assert_eq!(classify(Tag::None, &[e]), UseClass::Buffer);
        // Same field change without a V# change: specialization class.
        let mut a = b.clone();
        a.specialization = s2.encode();
        let e = diff(&b, &[], &a, &[], 0, &mut f);
        assert!(e.has(Effect::SPEC_BUFFER_OTHER));
        assert_eq!(classify(Tag::None, &[e]), UseClass::Specialization);
    }

    #[test]
    fn projection() {
        let mut s = Specialization::default();
        for k in 0..3 {
            s.buffers.push(psvi_shader::BufferSpec {
                packed_stride: k,
                ..Default::default()
            });
        }
        let mut v = s.clone();
        v.buffers.remove(1);
        assert_eq!(spec_is_projection(&s.encode(), &v.encode()), Some(true));
        v.buffers.swap(0, 1);
        assert_eq!(spec_is_projection(&s.encode(), &v.encode()), Some(false));
    }

    #[test]
    fn forward_copy_facts() {
        let tags = [(0x1003, 4), (0x2000, 7), (0x3000, 9), (0x4000, 2)];
        let producer = |a: u64| (a != 0x4000).then_some(if a == 0x1000 { 3 } else { 5 });
        let (c, r) = forward_copies(&tags, &[2, 4, 7], &[7], producer);
        assert_eq!(
            c,
            vec![ForwardCopy {
                flat_word: 4,
                address: 0x1000,
                producer: 3
            }]
        );
        assert_eq!(r, vec![(7, ForwardRefusal::HostRead), (9, ForwardRefusal::NotInPlan)]);
    }

    #[test]
    fn coverage_and_rows() {
        let ab = UseClass::Forwarded.bit() | UseClass::Buffer.bit();
        assert!(!covered(ab, REMEDIES[0].1));
        assert!(covered(ab, REMEDIES[1].1));
        assert!(covered(UseClass::Insensitive.bit(), REMEDIES[0].1));
        let r = StageRow {
            set: "s".into(),
            kind: "mesh".into(),
            program: 0xabc,
            classes: ab,
            classes_pages: 0,
            dirty: 3,
            fields: "buffer.zero_stride_oob".into(),
            ..Default::default()
        };
        let t = r.to_tsv();
        assert_eq!(StageRow::from_tsv(&t), Some(r.clone()));
        let mut s = Summary::default();
        s.add(&r, Population::Range);
        assert_eq!(s.sensitive, 1);
        assert_eq!(s.coverage[1], 1);
        assert_eq!(s.coverage[0], 0);
        let mut s = Summary::default();
        s.add(&r, Population::Late);
        assert_eq!(s.members, 0);
        assert_eq!(parse_letters("ab"), ab);
    }
}
