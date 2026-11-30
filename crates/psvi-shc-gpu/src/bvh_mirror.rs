//! The reference renderer's BVH mirror, computed on the CPU for one dispatch: what host
//! acceleration structures a guest TLAS needs so a ray-query module sees the scene the guest's
//! software walk would (task shc-gpu-bvh-mirror).
//!
//! The reference builds the mirror on the GPU (`host_gpu/shaders/gpu_bvh_mirror.comp`, driven by
//! `host_gpu/renderer/rayTracing.cpp`) with caching, refits and hashes a one-shot harness does not
//! need. This module reads the same guest structures with the same rules and returns the build
//! inputs: per mirrored (BLAS, root) pair its prim-record range and triangles, per TLAS instance
//! slot its host instance, and whether the context is valid (the shader then traverses with ray
//! queries; otherwise the reference falls back to the guest walk).
//!
//! Guest layout ("PSR_BVHL" headers, formats 1, 3, 6 and 10; gpu_bvh_mirror.comp:138-188):
//! nodes are 64 bytes from the header (nodes 0..3 are the header), prim records 8 bytes from it.
//! A link is `node << 3 | kind`: kinds 0..3 are fan triangles of a node, 4 and 5 FP16 and FP32
//! boxes (5 spans two nodes), 6 and 7 empty.

use std::collections::BTreeMap;

/// Guest memory as 32-bit words: `None` where no page backs the address.
pub trait GuestWords {
    fn word(&self, address: u64) -> Option<u32>;
}

/// Reads with the reference's "absent page" bookkeeping (gpu_bvh_mirror.comp:120-145): an absent
/// word reads 0 and marks the read absent.
struct Reader<'a, M: GuestWords + ?Sized> {
    mem: &'a M,
    absent: std::cell::Cell<bool>,
}

impl<M: GuestWords + ?Sized> Reader<'_, M> {
    fn load(&self, address: u64) -> u32 {
        self.mem.word(address).unwrap_or_else(|| {
            self.absent.set(true);
            0
        })
    }
    fn load64(&self, address: u64) -> u64 {
        u64::from(self.load(address)) | u64::from(self.load(address + 4)) << 32
    }
    fn f32(&self, address: u64) -> f32 {
        f32::from_bits(self.load(address))
    }
}

/// The BLAS root link: node 4 as an FP16 or FP32 box (rayTracing.cpp:33-34).
pub const ROOT_LINK: u32 = 4 << 3 | 4;

/// The vertices of fan triangles 0..3 of a 5-vertex node (gpu_bvh_mirror.comp:115-116).
const FAN: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// The header format of a "PSR_BVHL" header at the given level, or 0
/// (gpu_bvh_mirror.comp:148-162). Format 10 only in its base layout.
fn format<M: GuestWords + ?Sized>(r: &Reader<'_, M>, header: u64, blas: bool) -> u32 {
    let version = r.load(header + 0xfc);
    let properties = r.load(header + 0x18);
    let known = matches!(version, 1 | 3 | 6) || (version == 10 && properties & 0xa01c_0000 == 0);
    let magic = r.load(header) == 0x5f52_5350 && r.load(header + 4) == 0x4c48_5642;
    if magic && known && ((properties & 0x40) != 0) == blas { version } else { 0 }
}

/// A BLAS header's node count and prim-record range (gpu_bvh_mirror.comp:170-188).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlasHeader {
    pub nodes: u32,
    pub begin: u32,
    pub end: u32,
    pub valid: bool,
}

fn read_blas<M: GuestWords + ?Sized>(r: &Reader<'_, M>, blas: u64) -> BlasHeader {
    let f = format(r, blas, true);
    let fields = blas + if f == 10 { 8 } else { 0 };
    let size = r.load64(blas + 0x10);
    let nodes = r.load64(fields + 0x50);
    let end = r.load64(fields + 0x58);
    let begin = r.load(fields + 0x84);
    BlasHeader {
        nodes: nodes as u32,
        begin,
        end: end as u32,
        valid: f != 0
            && size < 1 << 32
            && nodes.saturating_mul(64) <= size
            && end.saturating_mul(8) <= size
            && u64::from(begin) <= end,
    }
}

/// Why a mirror is not valid (the reference clears the context's `valid` word).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Invalid {
    /// A page the mirror reads is not backed.
    Absent,
    /// The TLAS header is unknown or misaligned.
    TlasHeader,
    /// More guest instances than instance slots.
    TooManyInstances { guest: u32, slots: u32 },
    /// A visible instance's BLAS or walk is malformed.
    Malformed { slot: u32, why: &'static str },
    /// A visible instance has no mirror (AABB instance or misaligned BLAS).
    Unmirrored { slot: u32 },
}

/// One mirrored (BLAS, root) pair: a host BLAS over guest prim records `[first, first + count)`,
/// one triangle per record (degenerate for records without one), so that
/// `first + primitive index` is the guest record (the SBT offset of its instances is `first`).
#[derive(Clone, Debug, PartialEq)]
pub struct MirroredPair {
    pub blas: u64,
    pub root: u32,
    pub first: u32,
    pub count: u32,
    /// `3 * count` vertices, in the order whose Vulkan barycentrics are the guest's u and v.
    pub vertices: Vec<[f32; 3]>,
}

/// One visible guest instance as a host instance record (gpu_bvh_mirror.comp:452-466).
#[derive(Clone, Debug, PartialEq)]
pub struct MirroredInstance {
    /// Guest instance slot = host custom index (the record is `records + slot * 128`).
    pub slot: u32,
    /// Object to world, `VkTransformMatrixKHR` row-major 3x4.
    pub transform: [f32; 12],
    pub mask: u8,
    /// Index into [`Mirror::pairs`].
    pub pair: usize,
}

/// The mirror of one guest TLAS.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mirror {
    /// Guest instance count (`~0` when the header is unreadable), the context's `instances`.
    pub instances: u32,
    /// Guest instance array, the context's `records`.
    pub records: u64,
    pub pairs: Vec<MirroredPair>,
    pub hosts: Vec<MirroredInstance>,
    /// `None`: valid. The reference's traversal uses ray queries only when valid.
    pub invalid: Option<Invalid>,
}

/// The prim-record range under `root` (the WALK pass, gpu_bvh_mirror.comp:200-291): the subtree's
/// leaves must cover one contiguous run of records.
fn walk<M: GuestWords + ?Sized>(r: &Reader<'_, M>, blas: u64, h: &BlasHeader, root: u32) -> Result<(u32, u32), &'static str> {
    let records = h.end - h.begin;
    let limit = u64::from(h.nodes) + u64::from(records) + 1;
    let mut stack = vec![root];
    let (mut count, mut first, mut last) = (0u32, u32::MAX, 0u32);
    let mut steps = 0u64;
    while let Some(entry) = stack.pop() {
        steps += 1;
        if steps > limit || count > records {
            return Err("walk longer than the BLAS (cycle or shared run)");
        }
        let (kind, node) = (entry & 7, entry >> 3);
        match kind {
            4 | 5 => {
                if node < 4 || node + kind - 4 >= h.nodes {
                    return Err("box node out of range");
                }
                for c in 0..4 {
                    let link = r.load(blas + u64::from(node) * 64 + 4 * c);
                    if link & 6 != 6 {
                        stack.push(link);
                    }
                }
            }
            0..=3 => {
                let mut record = node;
                loop {
                    if record < h.begin || record >= h.end {
                        return Err("leaf records out of range");
                    }
                    if r.load(blas + u64::from(record) * 8 + 4) >> 31 != 0 || r.absent.get() {
                        break;
                    }
                    record += 1;
                }
                count += record - node + 1;
                first = first.min(node);
                last = last.max(record);
            }
            _ => {}
        }
        if r.absent.get() {
            return Err("absent page");
        }
    }
    if count == 0 || last - first + 1 != count {
        return Err("subtree records not contiguous");
    }
    Ok((first, count))
}

/// The triangle of prim record `record` (the Triangles pass, gpu_bvh_mirror.comp:295-330):
/// vertices ordered so Vulkan's barycentrics (vertex 1 weighs u, vertex 2 v) are the guest's.
/// Records of other kinds give a degenerate point.
fn triangle<M: GuestWords + ?Sized>(r: &Reader<'_, M>, blas: u64, h: &BlasHeader, record: u32) -> Result<[[f32; 3]; 3], &'static str> {
    let link = r.load(blas + u64::from(record) * 8);
    let (node, kind) = (link >> 3, link & 7);
    if kind > 3 {
        return Ok([[0.0; 3]; 3]);
    }
    if node < 4 || node >= h.nodes {
        return Err("triangle node out of range");
    }
    let base = blas + u64::from(node) * 64;
    // word 15 selects, per fan triangle, the vertices weighted by u and v; 3 reads as 0
    let remap = r.load(base + 60) >> (kind * 8);
    let (u, v) = ((remap & 3) % 3, ((remap >> 2) & 3) % 3);
    if u == v {
        return Err("triangle remap names one vertex twice");
    }
    let local = FAN[kind as usize];
    let order = [local[(3 - u - v) as usize], local[u as usize], local[v as usize]];
    Ok(order.map(|vx| {
        let a = base + u64::from(vx) * 12;
        [r.f32(a), r.f32(a + 4), r.f32(a + 8)]
    }))
}

/// Mirrors guest TLAS `tlas` with `slots` instance slots (gpu_bvh_mirror.comp:406-480 and the
/// pair bookkeeping of rayTracing.cpp:479-561, in one pass).
pub fn mirror(mem: &(impl GuestWords + ?Sized), tlas: u64, slots: u32) -> Mirror {
    let r = Reader { mem, absent: std::cell::Cell::new(false) };
    let mut m = Mirror { instances: u32::MAX, ..Mirror::default() };
    let fail = |m: &mut Mirror, why: Invalid| {
        if m.invalid.is_none() {
            m.invalid = Some(why);
        }
    };
    let f = if tlas & 3 == 0 { format(&r, tlas, false) } else { 0 };
    if f == 0 {
        fail(&mut m, if r.absent.get() { Invalid::Absent } else { Invalid::TlasHeader });
        return m;
    }
    let records = tlas.wrapping_add(r.load64(tlas + if f == 10 { 0x30 } else { 0x28 }));
    let guest = r.load(tlas + if f == 3 || f == 6 { 0x74 } else { 0x70 });
    if records & 3 != 0 || r.absent.get() {
        fail(&mut m, if r.absent.get() { Invalid::Absent } else { Invalid::TlasHeader });
        return m;
    }
    m.instances = guest;
    m.records = records;
    if guest > slots {
        fail(&mut m, Invalid::TooManyInstances { guest, slots });
    }
    let v10 = f == 10;
    let mut pair_of: BTreeMap<(u64, u32), Result<usize, &'static str>> = BTreeMap::new();
    for slot in 0..guest.min(slots) {
        let rec = records + u64::from(slot) * 128;
        let blas = if v10 { (r.load64(rec + 48) & ((1 << 54) - 1)) << 3 } else { r.load64(rec) };
        let root = r.load(rec + 56);
        let flags = r.load(rec + 60);
        let mask = if v10 { flags >> 24 } else { (flags >> 8) & 0xff };
        // instances without a BLAS, with an empty root or mask are never hit
        if blas == 0 || root & 6 == 6 || mask == 0 {
            continue;
        }
        let aabb = r.load(rec + 112) >> 31 != 0;
        if blas & 63 != 0 || aabb {
            fail(&mut m, Invalid::Unmirrored { slot });
            continue;
        }
        let pair = *pair_of.entry((blas, root)).or_insert_with(|| {
            let h = read_blas(&r, blas);
            if !h.valid {
                return Err("BLAS header unknown or inconsistent");
            }
            let (first, count) = if root & !1 == ROOT_LINK { (h.begin, h.end - h.begin) } else { walk(&r, blas, &h, root)? };
            let mut vertices = Vec::with_capacity(3 * count as usize);
            for record in first..first + count {
                vertices.extend(triangle(&r, blas, &h, record)?);
            }
            m.pairs.push(MirroredPair { blas, root, first, count, vertices });
            Ok(m.pairs.len() - 1)
        });
        let pair = match pair {
            Ok(p) => p,
            Err(why) => {
                fail(&mut m, Invalid::Malformed { slot, why });
                continue;
            }
        };
        let mut transform = [0.0f32; 12];
        for row in 0..3u64 {
            for column in 0..4u64 {
                let at = if v10 { row * 16 + column * 4 } else { column * 12 + row * 4 };
                transform[(row * 4 + column) as usize] = r.f32(rec + 64 + at);
            }
        }
        m.hosts.push(MirroredInstance { slot, transform, mask: mask as u8, pair });
    }
    if r.absent.get() {
        fail(&mut m, Invalid::Absent);
    }
    m
}
