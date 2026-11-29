//! Harness diagnostic (`PSVI_ALIAS_REPORT=<file>`): dependencies between ops that use the same
//! memory under different guest addresses (memory aliasing, `psvi_ir::alias`).
//!
//! Per op, every access and render target in aliased memory is translated to canonical ranges.
//! A read (or write) whose canonical range overlaps the newest earlier write while the guest
//! ranges do not overlap is a dependency that address-keyed state cannot see. Render targets are
//! sized `width * height * layers * samples * 4` bytes (an approximation: the format's texel
//! size is not decoded here; depth 4 bytes, stencil 1).

use psvi_ir::alias::AliasMap;
use psvi_ir::resolved::{AccessUsage, ResolvedKind, ResolvedSegment};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug)]
struct Use {
    /// Harness op index and oracle ordinal (u64::MAX: unmatched).
    op: u32,
    ordinal: u64,
    frame: u32,
    guest: (u64, u64),
    canon: (u64, u64),
    what: &'static str,
}

/// Collected cross-address dependencies.
#[derive(Default)]
pub struct AliasReport {
    /// Writes in aliased memory, oldest first.
    writes: Vec<Use>,
    pub lines: String,
    pub hits: usize,
    /// (frame, reader ordinal, writer ordinal) pairs, deduplicated.
    pairs: std::collections::BTreeSet<(u32, u64, u64, &'static str, &'static str)>,
    pub ops_in_aliased: usize,
    /// Per canonical granule: the guest granule addresses it was used through, in op order,
    /// appended when the address changes: (guest granule, first op of the run, kind, wrote).
    granules: std::collections::HashMap<u64, Vec<(u64, u32, &'static str, bool)>>,
}

fn usage_name(u: AccessUsage, write: bool) -> &'static str {
    match (u, write) {
        (AccessUsage::UniformBuffer, _) => "buffer-r",
        (AccessUsage::StorageBuffer, false) => "buffer-r",
        (AccessUsage::StorageBuffer, true) => "buffer-w",
        (AccessUsage::Sampled, _) => "texture",
        (AccessUsage::StorageImage, false) => "storage-image-r",
        (AccessUsage::StorageImage, true) => "storage-image-w",
        (AccessUsage::Vertex, _) => "vertex",
        (AccessUsage::Index, _) => "index",
        (AccessUsage::IndirectArgs, _) => "indirect-args",
        (AccessUsage::PageTable, _) => "page-table",
        (AccessUsage::ImageHeap, _) => "image-heap",
    }
}

impl AliasReport {
    /// Feeds the contract output of one op (a batch of one: `seg.ops[0]`).
    pub fn op(&mut self, m: &AliasMap, seg: &ResolvedSegment, op: u32, ordinal: u64, frame: u32) {
        let Some(rop) = seg.ops.first() else { return };
        let w = match &rop.kind {
            ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) => w,
            _ => return,
        };
        let mut uses: Vec<(Use, bool, bool)> = Vec::new(); // (use, read, write)
        let mut v = Vec::new();
        let mut add = |guest: (u64, u64), read: bool, write: bool, what: &'static str| {
            if guest.1 == 0 || !m.may_alias(guest.0, guest.1) {
                return;
            }
            v.clear();
            m.canonical(guest.0, guest.1, &mut v);
            for &c in &v {
                uses.push((
                    Use {
                        op,
                        ordinal,
                        frame,
                        guest,
                        canon: c,
                        what,
                    },
                    read,
                    write,
                ));
            }
        };
        for a in w.accesses.get(&seg.accesses) {
            let bytes = a.range.bytes.min(256 << 20);
            add(
                (a.range.address, bytes),
                a.read || !a.write,
                a.write,
                usage_name(a.usage, a.write),
            );
        }
        if let Some(t) = &w.targets {
            for c in t.color.iter().flatten() {
                let k = c.image;
                let n = u64::from(k.width)
                    * u64::from(k.height)
                    * u64::from(k.layers.max(1))
                    * u64::from(k.samples.max(1))
                    * 4;
                add((k.address, n), true, true, "color-target");
            }
            if let Some(d) = &t.depth {
                let k = d.image;
                let px = u64::from(k.width) * u64::from(k.height) * u64::from(k.layers.max(1));
                if d.has_depth {
                    add(
                        (k.address, px * 4),
                        true,
                        !d.depth_read_only,
                        "depth-target",
                    );
                }
                if d.has_stencil && d.stencil_address != 0 {
                    add(
                        (d.stencil_address, px),
                        true,
                        !d.stencil_read_only,
                        "stencil-target",
                    );
                }
            }
        }
        if uses.is_empty() {
            return;
        }
        self.ops_in_aliased += 1;
        let g = m.granule().max(1);
        for (u, _r, wr) in &uses {
            // Granule sequence (resources up to 64 MiB; larger ranges are conservative bindings).
            if u.guest.1 > 64 << 20 {
                continue;
            }
            let mut c = u.canon.0 / g * g;
            while c < u.canon.0 + u.canon.1 {
                let ga = (u.guest.0 + (c.max(u.canon.0) - u.canon.0)) / g * g;
                let seq = self.granules.entry(c).or_default();
                match seq.last_mut() {
                    Some(l) if l.0 == ga => l.3 |= *wr,
                    _ => seq.push((ga, u.op, u.what, *wr)),
                }
                c += g;
            }
        }
        for (u, _read, _write) in &uses {
            // Newest earlier write overlapping canonically.
            let hit = self.writes.iter().rev().find(|x| {
                x.op != u.op
                    && x.canon.0 < u.canon.0 + u.canon.1
                    && u.canon.0 < x.canon.0 + x.canon.1
            });
            if let Some(x) = hit {
                let same_guest =
                    x.guest.0 < u.guest.0 + u.guest.1 && u.guest.0 < x.guest.0 + x.guest.1;
                if !same_guest {
                    self.hits += 1;
                    if self
                        .pairs
                        .insert((u.frame, u.ordinal, x.ordinal, x.what, u.what))
                    {
                        let _ = writeln!(
                            self.lines,
                            "frame {} op {} (ordinal {}) {} {:#x}+{:#x} <- op {} (ordinal {}, frame {}) {} {:#x}+{:#x}; shared canonical {:#x}+{:#x}",
                            u.frame,
                            u.op,
                            u.ordinal as i64,
                            u.what,
                            u.guest.0,
                            u.guest.1,
                            x.op,
                            x.ordinal as i64,
                            x.frame,
                            x.what,
                            x.guest.0,
                            x.guest.1,
                            u.canon.0.max(x.canon.0),
                            (u.canon.0 + u.canon.1).min(x.canon.0 + x.canon.1)
                                - u.canon.0.max(x.canon.0)
                        );
                    }
                }
            }
        }
        for (u, _, write) in uses {
            if write {
                // An older write inside this one can no longer be the newest for any query.
                let (lo, hi) = (u.canon.0, u.canon.0 + u.canon.1);
                self.writes
                    .retain(|x| !(x.canon.0 >= lo && x.canon.0 + x.canon.1 <= hi));
                self.writes.push(u);
            }
        }
    }

    /// Liveness census of aliased memory, per canonical granule from its address runs:
    /// - one address only;
    /// - read only, through several addresses (one content seen through several views);
    /// - cross-address read after write: a read run through address Y whose newest earlier
    ///   write run went through X != Y (data flows between addresses: true sharing);
    /// - reuse only: several addresses, every address change starts with a write (transient
    ///   memory handed to the next resource; only write-after-read/write ordering matters).
    pub fn liveness(&self) -> String {
        let (mut one, mut ro, mut raw, mut reuse) = (0usize, 0usize, 0usize, 0usize);
        // (writer kind, reader kind) -> granules; (writer op, writer addr, reader op, reader addr)
        // -> granules.
        let mut kinds: std::collections::BTreeMap<(&str, &str), usize> = Default::default();
        type Flow<'k> = (u32, &'k str, u32, &'k str);
        let mut flows: std::collections::BTreeMap<Flow<'_>, (usize, u64, u64)> =
            Default::default();
        for s in self.granules.values() {
            if s.len() == 1 {
                one += 1;
                continue;
            }
            let mut last_w: Option<&(u64, u32, &'static str, bool)> = None;
            let mut any_raw = false;
            let mut any_w = false;
            for x in s {
                if x.3 {
                    any_w = true;
                }
                if let Some(w) = last_w
                    && w.0 != x.0
                    && !(x.3 && x.2 != "buffer-w" && x.2 != "storage-image-w")
                {
                    // A read (or read-modify-write through a buffer / storage image) through
                    // another address than the newest writer.
                    any_raw = true;
                    *kinds.entry((w.2, x.2)).or_default() += 1;
                    let e = flows.entry((w.1, w.2, x.1, x.2)).or_insert((0, w.0, x.0));
                    e.0 += 1;
                }
                if x.3 {
                    last_w = Some(x);
                }
            }
            if any_raw {
                raw += 1;
            } else if !any_w {
                ro += 1;
            } else {
                reuse += 1;
            }
        }
        let mut out = format!(
            "aliased granules used: {one} through one address; through several addresses: {ro} read only, {raw} with a cross-address read after write, {reuse} reuse only (each new address starts with a write)\ncross-address read-after-write by (writer kind, reader kind), granules: {kinds:?}\nlargest cross-address flows (writer op kind @granule -> reader op kind @granule: granules):\n"
        );
        let mut v: Vec<_> = flows.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
        for ((wo, wk, ro_, rk), (n, wa, ra)) in v.into_iter().take(25) {
            out += &format!("  op {wo} {wk} @{wa:#x} -> op {ro_} {rk} @{ra:#x}: {n}\n");
        }
        out
    }

    /// Distinct (frame, reader, writer) pairs.
    pub fn pairs(&self) -> usize {
        self.pairs.len()
    }
}
