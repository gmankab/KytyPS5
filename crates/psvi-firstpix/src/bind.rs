//! Descriptor materialisation of one resolved stage: the resolve output (walk-resource order:
//! V#/T#/S#, flattened SRT, user data) placed into the module's set-0 bindings and push block,
//! following the reference renderer's descriptors.cpp (`PrepareBindings`, `FindBuffers`,
//! `RebindBuffers`, `CommitBindings`) and the translator's `PackBufferRuntimeStrides` /
//! `BufferBindingSize`.
//!
//! Buffer contents, the flattened SRT and the shader-data words go into one per-frame upload
//! arena (a host-visible storage buffer written before submission). Guest buffers are copied
//! from guest memory as of the op (GPU-written ranges of the start boundary are already in it:
//! the capture's write-back). Textures are a separate step ([`crate::tex`]).

use psvi_pipeline::layout::{
    self as pl, KIND_BDA_PAGETABLE, KIND_BUFFERS, KIND_FAULT_BUFFER, KIND_FIRST_IMAGE,
    KIND_FLATTENED_SRT, KIND_GDS, KIND_SAMPLERS, KIND_SHADER_DATA, KIND_SHARED_MEMORY,
    PUSH_NO_START, Stage,
};
use psvi_record::input::{Desc, DescKind, ImageUseLayout};
use psvi_resolve::output::StageBinding;

use crate::Error;
use crate::modules::ModFacts;

/// Largest guest buffer copied into the arena. The reference binds a bounded V# whole below
/// 1 GiB (larger ones clamped to mapped memory) and clamps unbounded V#s (NUM_RECORDS all ones)
/// to 256 MiB (descriptors.cpp `FindBuffers`). A lower cap here silently zeroes reads past it:
/// the 64 MiB cap of earlier runs cut the 174 MiB geometry buffer of the depth-prepass culling
/// dispatches, which then emitted empty indirect records.
pub const MAX_BUFFER: u64 = 1 << 30;
/// Largest merged group of overlapping bindings held in one arena copy.
pub const MAX_UNION: u64 = 2 << 30;
/// Unbounded V#s (NUM_RECORDS = 0xffffffff): the reference's 256 MiB clamp.
pub const MAX_UNBOUNDED: u64 = 256 << 20;
const RUNTIME_STRIDE: u32 = 1 << 31;

/// Plan-visible id of the upload arena.
pub const ARENA: u32 = 50;
/// Plan-visible id of the address page table (one device address per 16 KiB guest page).
pub const PAGE_TABLE: u32 = 51;
/// Plan-visible id of the page-table fault bitmap.
pub const FAULT_BUFFER: u32 = 52;
/// Descriptor range placeholder for the page table / fault buffer (patched with the real size
/// at device time).
pub const WHOLE: u64 = u64::MAX;

/// The per-frame upload arena.
pub struct Arena {
    pub bytes: Vec<u8>,
    pub align: u64,
    /// Guest ranges copied so far: (address, bytes, arena offset). A later op binding a range
    /// inside one of them gets the same arena bytes, so GPU writes of one op reach later readers.
    guest: Vec<(u64, u64, u64)>,
}

impl Arena {
    pub fn new(align: u64) -> Self {
        Self {
            bytes: Vec::new(),
            align: align.max(16),
            guest: Vec::new(),
        }
    }
    /// Appends `data` at an aligned offset (at least 16 bytes reserved); returns (offset, range).
    pub fn put(&mut self, data: &[u8]) -> (u64, u64) {
        let off = (self.bytes.len() as u64).next_multiple_of(self.align);
        let range = (data.len() as u64).max(16);
        self.bytes.resize((off + range) as usize, 0);
        self.bytes[off as usize..off as usize + data.len()].copy_from_slice(data);
        (off, range)
    }
    /// Copies guest bytes once: a range inside an earlier copied range shares its bytes.
    /// Returns (offset, bytes, shared).
    pub fn put_guest(&mut self, address: u64, data: &[u8]) -> (u64, u64, bool) {
        let n = data.len() as u64;
        if let Some(&(a, _, o)) = self
            .guest
            .iter()
            .find(|(a, l, _)| address >= *a && address + n <= a + l)
        {
            let off = o + (address - a);
            return (off, n.max(16).min((self.bytes.len() as u64) - off), true);
        }
        let (off, range) = self.put(data);
        self.guest.push((address, n, off));
        (off, range, false)
    }
    /// The guest copies: (guest address, bytes, arena offset).
    pub fn guest_copies(&self) -> &[(u64, u64, u64)] {
        &self.guest
    }
    /// Arena offset of a guest range that is already in the arena.
    pub fn find_guest(&self, address: u64, len: u64) -> Option<u64> {
        self.guest
            .iter()
            .find(|(a, l, _)| address >= *a && address + len <= a + l)
            .map(|(a, _, o)| o + (address - a))
    }
    pub fn put_words(&mut self, w: &[u32]) -> (u64, u64) {
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&b)
    }
}

/// A guest buffer an op reads/writes, for the access set and the report.
#[derive(Clone, Copy, Debug)]
pub struct BoundBuffer {
    pub guest: u64,
    pub bytes: u64,
    pub arena_offset: u64,
    pub written: bool,
    /// The shader also reads it.
    pub read: bool,
}

/// An image binding to be materialised by the texture step.
#[derive(Clone, Copy, Debug)]
pub struct ImageReq {
    /// Index into `descs` of the placeholder descriptor.
    pub desc: usize,
    pub tsharp: [u32; 8],
    pub dword_count: u32,
    pub storage: bool,
    pub mip: u32,
    pub resource: crate::modules::Img,
}

/// A sampler binding to be materialised.
#[derive(Clone, Copy, Debug)]
pub struct SamplerReq {
    pub desc: usize,
    pub ssharp: [u32; 4],
    pub flags: u32,
}

/// Result for one stage.
#[derive(Default)]
pub struct StageDescs {
    pub descs: Vec<Desc>,
    /// (push dword offset, words).
    pub push: Option<(u32, Vec<u32>)>,
    pub buffers: Vec<BoundBuffer>,
    pub images: Vec<ImageReq>,
    pub samplers: Vec<SamplerReq>,
    pub notes: Vec<String>,
    /// The module reads memory through the address page table (device addresses).
    pub page_table: bool,
    /// Where the dispatch thread extent (three dwords) lives, when the module reads it.
    pub dims_at: Option<DimsAt>,
}

/// Location of the dispatch thread extent words of a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DimsAt {
    /// First dword in the op's 32-dword push block.
    Push(u32),
    /// Byte offset in the arena (shader data in a buffer).
    Arena(u64),
}

/// Reads guest memory (the guest map as of the op).
pub trait GuestRead {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool;
}

fn stage_of(raw: u32) -> Result<Stage, Error> {
    Stage::from_raw(raw).ok_or_else(|| Error::Input(format!("unknown stage type {raw}")))
}

/// `BufferBindingSize` + the clamps of `FindBuffers` (unbounded V#s, unreadable memory).
fn binding_size(
    b: &crate::modules::Buf,
    v: &[u32; 4],
    raw_size: u64,
    mem: &dyn GuestRead,
    addr: u64,
) -> u64 {
    let stride = (v[1] >> 16) & 0x3fff;
    let oob = (v[3] >> 28) & 3;
    let scalar = b.flags & psvi_shader::BUFFER_SCALAR != 0;
    let written = b.flags & psvi_shader::BUFFER_WRITTEN != 0;
    if b.packed_stride & RUNTIME_STRIDE != 0
        && b.indirect_root == u32::MAX
        && !scalar
        && !written
        && stride == 0
        && oob == 0
    {
        return 0;
    }
    let mut size = raw_size;
    if !scalar && size != 0 && stride == 0 && oob == 2 {
        size = size.max(u64::from(b.max_byte_extent));
    }
    size = size.min(if v[2] == u32::MAX {
        MAX_UNBOUNDED
    } else {
        MAX_BUFFER
    });
    readable_len(mem, addr, size)
}

/// `size` clamped to the readable prefix of guest memory at `addr` (page granular).
pub fn readable_len(mem: &dyn GuestRead, addr: u64, size: u64) -> u64 {
    let mut ok = 0u64;
    let mut probe = [0u8; 1];
    while ok < size {
        if !mem.read(addr + ok, &mut probe) {
            break;
        }
        ok = ((addr + ok) & !0xfff) + 0x1000 - addr;
    }
    size.min(ok)
}

/// Copies the union of `ranges` (merged where they overlap or touch) into the arena before any
/// op binds a buffer, so every later binding inside one of them shares one copy: GPU writes
/// through one binding then reach every reader of the same bytes, and the page table maps each
/// page to that copy. Without it a range bound first and a larger overlapping range bound later
/// get separate copies. Returns (intervals, bytes).
pub fn reserve_union(arena: &mut Arena, mem: &dyn GuestRead, ranges: &mut [(u64, u64)]) -> (usize, u64) {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for &(a, n) in ranges.iter() {
        let n = readable_len(mem, a, n.min(MAX_BUFFER));
        if n == 0 {
            continue;
        }
        match merged.last_mut() {
            Some((b, m)) if a <= *b + *m => *m = (*m).max(a + n - *b),
            _ => merged.push((a, n)),
        }
    }
    let mut bytes = 0;
    for &(a, n) in &merged {
        // Overlapping large bindings merge past one binding's cap; one copy is still far
        // cheaper than one copy per binding (and keeps GPU writes coherent).
        if n > MAX_UNION {
            continue;
        }
        let mut data = vec![0u8; n as usize];
        if mem.read(a, &mut data) {
            arena.put_guest(a, &data);
            bytes += n;
        }
    }
    (merged.len(), bytes)
}

/// Materialises one stage.
pub fn stage_descs(
    sb: &StageBinding,
    m: &ModFacts,
    arena: &mut Arena,
    mem: &dyn GuestRead,
    thread_dims: Option<[u32; 3]>,
) -> Result<StageDescs, Error> {
    let stage = stage_of(m.info.stage)?;
    let info = &m.info;
    let counts = &info.descriptor_counts;
    let nbuf = counts[KIND_BUFFERS as usize];
    let mut out = StageDescs::default();

    // ---- shader data (PrepareBindings) ----
    let base = info.user_data_base;
    let mut shader_data: Vec<u32> = m
        .user_data_registers
        .iter()
        .map(|&r| {
            sb.user_data
                .get(r.wrapping_sub(base) as usize)
                .copied()
                .unwrap_or(0)
        })
        .collect();
    shader_data.resize(info.shader_data_dwords as usize, 0);
    let mem_off = info.memory_offset_dword as usize;
    let mem_size = mem_off + (nbuf as usize).div_ceil(4);
    let stride_dw = mem_size + nbuf as usize;
    for w in shader_data.iter_mut().skip(mem_off) {
        *w = 0;
    }
    // Dispatch thread dimensions (renderCompute.cpp: `dispatch_threads_num`, the DISPATCH_DIRECT
    // sizes in threads when DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS is set, else zero): the
    // translated program bounds its invocations by them.
    let td = info.dispatch_thread_dword;
    if td != PUSH_NO_START {
        let dims = thread_dims.unwrap_or([0; 3]);
        for (k, v) in dims.iter().enumerate() {
            if let Some(w) = shader_data.get_mut(td as usize + k) {
                *w = *v;
            }
        }
    }

    // ---- buffers (FindBuffers / RebindBuffers) ----
    let mut buf_desc: Vec<Option<(u64, u64)>> = vec![None; nbuf as usize];
    if sb.buffers.len() < m.buffers.len() {
        out.notes.push(format!(
            "slot {}: resolve gave {} buffers, module has {}",
            sb.slot,
            sb.buffers.len(),
            m.buffers.len()
        ));
    }
    for (i, b) in m.buffers.iter().enumerate() {
        let idx = b.descriptor_index;
        if idx == u32::MAX {
            continue;
        }
        if idx >= nbuf {
            return Err(Error::Input(format!(
                "buffer {i} descriptor index {idx} >= {nbuf}"
            )));
        }
        let Some(bb) = sb.buffers.get(i) else {
            continue;
        };
        let size = if bb.range.address == 0 {
            0
        } else {
            binding_size(b, &bb.vsharp, bb.range.bytes, mem, bb.range.address)
        };
        if size == 0 {
            // Null binding: reads zero, drops writes (size word 0).
            continue;
        }
        if bb.range.bytes > MAX_BUFFER {
            out.notes.push(format!(
                "slot {} buffer {i}: guest range {:#x}+{:#x} capped to {size:#x} (reads past it give zero)",
                sb.slot, bb.range.address, bb.range.bytes
            ));
        }
        let mut data = vec![0u8; size as usize];
        if !mem.read(bb.range.address, &mut data) {
            out.notes.push(format!(
                "slot {} buffer {i}: guest range {:#x}+{size:#x} unreadable",
                sb.slot, bb.range.address
            ));
        }
        let (off, range, _) = arena.put_guest(bb.range.address, &data);
        // An unaligned guest base binds at the aligned offset below it; the shader adds the
        // remainder from its memory-offset byte, and the size word covers it (the shared
        // binding's rule, psvi_record::bind; descriptors.cpp NativeStorageBuffer / RebindBuffers).
        let adj = off % psvi_record::bind::STORAGE_OFFSET_ALIGN;
        buf_desc[idx as usize] = Some((off - adj, range + adj));
        if adj != 0
            && let Some(w) = shader_data.get_mut(mem_off + idx as usize / 4)
        {
            *w |= (adj as u32) << ((idx % 4) * 8);
        }
        out.buffers.push(BoundBuffer {
            guest: bb.range.address,
            bytes: size,
            arena_offset: off,
            written: b.flags & psvi_shader::BUFFER_WRITTEN != 0,
            read: b.flags & psvi_shader::BUFFER_READ != 0,
        });
        if let Some(w) = shader_data.get_mut(mem_size + idx as usize) {
            *w = (size + adj) as u32;
        }
        // Runtime strides (PackBufferRuntimeStrides).
        if b.packed_stride & RUNTIME_STRIDE != 0 {
            let dw = stride_dw + idx as usize / 2;
            if let Some(w) = shader_data.get_mut(dw) {
                let s = (bb.vsharp[1] >> 16) & 0x3fff;
                let shift = (idx % 2) * 16;
                *w = (*w & !(0xffff << shift)) | (s << shift);
            }
        }
    }

    // ---- set-0 writes (CommitBindings) ----
    let mut mask = info.descriptor_mask;
    while mask != 0 {
        let kind = mask.trailing_zeros();
        mask &= mask - 1;
        let binding = pl::native_binding(stage, kind) as u16;
        let count = pl::descriptor_count(counts, kind);
        match kind {
            KIND_BUFFERS => {
                for e in 0..count {
                    let (offset, range) = match buf_desc.get(e as usize).copied().flatten() {
                        Some(r) => r,
                        None => arena.put(&[0u8; 16]),
                    };
                    out.descs.push(Desc {
                        binding,
                        element: e as u16,
                        kind: DescKind::Buffer {
                            res: ARENA,
                            offset,
                            range,
                        },
                    });
                }
            }
            KIND_FLATTENED_SRT => {
                let (offset, range) = arena.put_words(&sb.flat_srt);
                out.descs.push(Desc {
                    binding,
                    element: 0,
                    kind: DescKind::Buffer {
                        res: ARENA,
                        offset,
                        range,
                    },
                });
            }
            KIND_SHADER_DATA => {
                // Filled after the loop (shader data is final only then); placeholder index.
                out.descs.push(Desc {
                    binding,
                    element: 0,
                    kind: DescKind::Buffer {
                        res: ARENA,
                        offset: u64::MAX,
                        range: 0,
                    },
                });
            }
            KIND_SAMPLERS => {
                for (e, s) in m.samplers.iter().enumerate().take(count as usize) {
                    let ssharp = sb
                        .samplers
                        .get(s.snapshot_index as usize)
                        .copied()
                        .unwrap_or([0; 4]);
                    out.samplers.push(SamplerReq {
                        desc: out.descs.len(),
                        ssharp,
                        flags: s.flags,
                    });
                    out.descs.push(Desc {
                        binding,
                        element: e as u16,
                        kind: DescKind::Sampler { sampler: u32::MAX },
                    });
                }
            }
            KIND_BDA_PAGETABLE | KIND_FAULT_BUFFER => {
                // The reference binds the whole page table / fault bitmap (descriptors.cpp
                // CommitBindings); the buffers are created at device time.
                let res = if kind == KIND_BDA_PAGETABLE {
                    PAGE_TABLE
                } else {
                    FAULT_BUFFER
                };
                out.page_table = true;
                out.descs.push(Desc {
                    binding,
                    element: 0,
                    kind: DescKind::Buffer {
                        res,
                        offset: 0,
                        range: WHOLE,
                    },
                });
            }
            KIND_GDS | KIND_SHARED_MEMORY => {
                return Err(Error::Input(format!(
                    "slot {}: binding kind {} not wired yet",
                    sb.slot,
                    pl::kind_name(kind)
                )));
            }
            k if (KIND_FIRST_IMAGE..KIND_SAMPLERS).contains(&k) => {
                let storage = pl::descriptor_class(k) == Some(pl::DescriptorClass::StorageImage);
                // Elements: images whose binding kind is k, at descriptor_index + mip.
                let mut placed = vec![false; count as usize];
                for (ri, r) in m.images.iter().enumerate() {
                    if r.binding_kind != k || r.flags & psvi_shader::IMAGE_HEAP != 0 {
                        continue;
                    }
                    let Some(ib) = sb.images.get(ri) else {
                        return Err(Error::Input(format!(
                            "slot {}: image {ri} missing in resolve output",
                            sb.slot
                        )));
                    };
                    for mip in 0..r.mip_count.max(1) {
                        let e = r.descriptor_index + mip;
                        if (e as usize) < placed.len() {
                            placed[e as usize] = true;
                            out.images.push(ImageReq {
                                desc: out.descs.len(),
                                tsharp: ib.tsharp,
                                dword_count: ib.dword_count,
                                storage,
                                mip,
                                resource: *r,
                            });
                            let kind = if storage {
                                DescKind::StorageImage { view: u32::MAX }
                            } else {
                                DescKind::SampledImage {
                                    view: u32::MAX,
                                    layout: ImageUseLayout::ShaderReadOnly,
                                }
                            };
                            out.descs.push(Desc {
                                binding,
                                element: e as u16,
                                kind,
                            });
                        }
                    }
                }
                if placed.iter().any(|p| !p) {
                    out.notes.push(format!(
                        "slot {}: image binding kind {k} has unplaced elements",
                        sb.slot
                    ));
                }
            }
            _ => {
                return Err(Error::Input(format!(
                    "slot {}: binding kind {kind} unknown",
                    sb.slot
                )));
            }
        }
    }
    if let Some(d) = out.descs.iter_mut().find(|d| {
        matches!(
            d.kind,
            DescKind::Buffer {
                offset: u64::MAX,
                ..
            }
        )
    }) {
        let (offset, range) = arena.put_words(&shader_data);
        if td != PUSH_NO_START {
            out.dims_at = Some(DimsAt::Arena(offset + 4 * u64::from(td)));
        }
        d.kind = DescKind::Buffer {
            res: ARENA,
            offset,
            range,
        };
    }
    if info.push_data_start_dword != PUSH_NO_START {
        if td != PUSH_NO_START {
            out.dims_at = Some(DimsAt::Push(info.push_data_start_dword + td));
        }
        out.push = Some((info.push_data_start_dword, shader_data));
    }
    Ok(out)
}

/// Vertex buffers of a draw (renderDraw.cpp `AcquireVertexBuffers`, shader.cpp
/// `ShaderDetectBuffers`): the pipeline key's vertex input says which binding each fetch
/// resource (V#) belongs to and its offset in the binding; a binding's base is the resource base
/// minus that offset, its size `VertexBufferDescriptorSize`. Returns per binding the arena
/// (offset, bytes) and the guest range.
pub fn vertex_buffers(
    resources: &[[u32; 4]],
    vi: &psvi_pipeline::key::VertexInputState,
    arena: &mut Arena,
    mem: &dyn GuestRead,
) -> Result<Vec<(u64, BoundBuffer)>, Error> {
    let nb = vi.binding_count as usize;
    let na = (vi.attribute_count as usize).min(resources.len());
    if (vi.attribute_count as usize) > resources.len() {
        return Err(Error::Input(format!(
            "vertex input has {} attributes, resolve gave {} fetch resources",
            vi.attribute_count,
            resources.len()
        )));
    }
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let mut base: Option<u64> = None;
        let mut size = 0u64;
        for (ri, r) in resources.iter().enumerate().take(na) {
            let a = vi.attributes[ri];
            if a.binding as usize != b {
                continue;
            }
            let rbase = (u64::from(r[0]) | (u64::from(r[1]) << 32)) & 0xffff_ffff_ffff;
            let stride = u64::from((r[1] >> 16) & 0x3fff);
            let records = u64::from(r[2]);
            let bb = rbase.wrapping_sub(u64::from(a.offset));
            base = Some(base.map_or(bb, |x: u64| x.min(bb)));
            let s = if stride != 0 || records == 0 {
                stride * records
            } else {
                records.max(u64::from(a.offset) + 16)
            };
            size = size.max(s);
        }
        let size = size.min(MAX_BUFFER);
        let (off, bytes, guest) = match base {
            Some(g) if g != 0 && size != 0 => {
                let mut data = vec![0u8; size as usize];
                if !mem.read(g, &mut data) {
                    return Err(Error::Input(format!(
                        "vertex binding {b}: guest range {g:#x}+{size:#x} unreadable"
                    )));
                }
                let (o, n, _) = arena.put_guest(g, &data);
                (o, n, g)
            }
            _ => {
                let (o, n) = arena.put(&[0u8; 16]);
                (o, n, 0)
            }
        };
        out.push((
            off,
            BoundBuffer {
                guest,
                bytes,
                arena_offset: off,
                written: false,
                read: true,
            },
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem;
    impl GuestRead for Mem {
        fn read(&self, addr: u64, out: &mut [u8]) -> bool {
            for (i, b) in out.iter_mut().enumerate() {
                *b = (addr as usize + i) as u8;
            }
            addr >= 0x1000
        }
    }

    #[test]
    fn arena_aligns_and_pads() {
        let mut a = Arena::new(256);
        assert_eq!(a.put(&[1, 2, 3]), (0, 16));
        assert_eq!(a.put_words(&[7; 8]), (256, 32));
        assert_eq!(&a.bytes[256..260], &7u32.to_le_bytes());
    }

    #[test]
    fn vertex_binding_base_is_resource_minus_offset() {
        let mut vi = psvi_pipeline::key::VertexInputState {
            binding_count: 1,
            attribute_count: 2,
            ..Default::default()
        };
        vi.bindings[0].stride = 16;
        vi.attributes[0] = psvi_pipeline::key::VertexAttribute {
            offset: 0,
            binding: 0,
            format: 0,
        };
        vi.attributes[1] = psvi_pipeline::key::VertexAttribute {
            offset: 8,
            binding: 0,
            format: 0,
        };
        // Two V#s into one interleaved buffer at 0x2000: stride 16, 4 records.
        let v = |base: u64| [base as u32, ((base >> 32) as u32) | (16 << 16), 4, 0];
        let mut a = Arena::new(256);
        let out = vertex_buffers(&[v(0x2000), v(0x2008)], &vi, &mut a, &Mem).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].1.guest, 0x2000);
        assert_eq!(out[0].1.bytes, 64);
        // Unreadable memory is refused, not bound.
        assert!(
            vertex_buffers(
                &[v(0x10)],
                &{
                    let mut x = vi;
                    x.attribute_count = 1;
                    x
                },
                &mut a,
                &Mem
            )
            .is_err()
        );
    }
}
