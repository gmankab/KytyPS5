//! Descriptor materialisation of one resolved stage: the resolve output (walk-resource order:
//! V#/T#/S#, flattened SRT, user data) placed into the module's set-0 bindings and push block,
//! following the reference renderer's descriptors.cpp (`PrepareBindings`, `FindBuffers`,
//! `RebindBuffers`, `CommitBindings`) and the translator's `PackBufferRuntimeStrides` /
//! `BufferBindingSize`.
//!
//! Buffer contents, the flattened SRT and the shader-data words go into the frame's upload arena
//! ([`crate::upload::Arena`]). Guest buffers are copied from guest memory as of the op. Textures
//! and samplers are returned as requests ([`ImageReq`], [`SamplerReq`]) for the texture step.
//!
//! Input is the resolve contract (`psvi_ir::resolved::StageBinding` seen through
//! [`StageView`]) plus the module's [`BindFacts`]; no translator types. Moved from the offline
//! harness (psvi-firstpix `bind`), behaviour unchanged.

use psvi_ir::resolved::{BufferBinding, ImageBinding, ResolvedSegment, StageBinding};
use psvi_pipeline::bind_facts::{BindFacts, BufferFact, ImageFact, buffer_flags, image_flags};
use psvi_pipeline::layout::{
    self as pl, KIND_BDA_PAGETABLE, KIND_BUFFERS, KIND_FAULT_BUFFER, KIND_FIRST_IMAGE,
    KIND_FLATTENED_SRT, KIND_GDS, KIND_SAMPLERS, KIND_SHADER_DATA, KIND_SHARED_MEMORY,
    PUSH_NO_START, Stage,
};

use crate::input::{Desc, DescKind, ImageUseLayout};
use crate::upload::Arena;

/// Largest bounded guest buffer bound whole (the reference binds bounded V#s below 1 GiB).
pub const MAX_BUFFER: u64 = psvi_ir::resolved::MAX_BOUND_BUFFER;
/// Largest union of overlapping bindings reserved as one arena copy.
pub const MAX_UNION: u64 = 2 << 30;
/// Cap of an unbounded V# (NUM_RECORDS all ones; the reference clamps those to 256 MiB).
pub const MAX_UNBOUNDED: u64 = psvi_ir::resolved::MAX_UNBOUNDED_BUFFER;
const RUNTIME_STRIDE: u32 = 1 << 31;
/// `KYTY_SHADER_BUFFER_FORMATTED` bit in `BufferFact::flags` (psvi-shader-sys).
const BUFFER_FORMATTED: u32 = 1 << 3;
/// Default storage-buffer binding alignment of [`stage_descs`] (RADV's
/// `minStorageBufferOffsetAlignment`). Binding offsets are multiples of the recording device's
/// alignment ([`stage_descs_with`]; NVIDIA: 16); the arena keeps the guest base's low bits, so
/// an unaligned V# base binds below itself and passes the remainder in the shader's
/// memory-offset byte.
pub const STORAGE_OFFSET_ALIGN: u64 = 4;
/// Largest binding alignment: the remainder must fit the shader's memory-offset byte
/// (descriptors.cpp NativeStorageBuffer: adjustments of 256 and more are unsupported); Vulkan
/// caps `minStorageBufferOffsetAlignment` at 256.
pub const MAX_STORAGE_OFFSET_ALIGN: u64 = 256;

/// Plan-visible id of the upload arena.
pub const ARENA: u32 = 50;
/// Plan-visible id of the address page table (one device address per 16 KiB guest page).
pub const PAGE_TABLE: u32 = 51;
/// Plan-visible id of the page-table fault bitmap.
pub const FAULT_BUFFER: u32 = 52;
/// Descriptor range placeholder for the page table / fault buffer (patched with the real size
/// at device time).
pub const WHOLE: u64 = u64::MAX;

/// Reads guest memory as of the op.
pub trait GuestRead {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool;
    /// `size` clamped to the readable prefix of guest memory at `addr` (page granular). The
    /// default probes one byte per 4 KiB page; hosts with a mapping table answer with a range
    /// check.
    fn readable_len(&self, addr: u64, size: u64) -> u64 {
        let mut ok = 0u64;
        let mut probe = [0u8; 1];
        while ok < size {
            if !self.read(addr.wrapping_add(ok), &mut probe) {
                break;
            }
            ok = ((addr.wrapping_add(ok)) & !0xfff)
                .wrapping_add(0x1000)
                .wrapping_sub(addr);
        }
        size.min(ok)
    }
}

/// The byte cap of a binding of V# `v` (shared with resolve's GPU-written set, which must not
/// extend beyond what can be bound).
pub use psvi_ir::resolved::buffer_cap;

/// Why a stage cannot be bound.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BindError {
    #[error("unknown stage type {0}")]
    Stage(u32),
    #[error("buffer {buffer} descriptor index {index} >= {count}")]
    BufferIndex {
        buffer: usize,
        index: u32,
        count: u32,
    },
    #[error("slot {slot}: image {image} missing in resolve output")]
    ImageMissing { slot: u8, image: usize },
    #[error("slot {slot}: binding kind {kind} not wired")]
    Kind { slot: u8, kind: String },
    #[error("vertex input has {attributes} attributes, resolve gave {resources} fetch resources")]
    VertexAttributes { attributes: u32, resources: usize },
    #[error("vertex binding {binding}: guest range {address:#x}+{bytes:#x} unreadable")]
    VertexUnreadable {
        binding: usize,
        address: u64,
        bytes: u64,
    },
    #[error("storage buffer offset alignment {0} is not a power of two of at most 256")]
    StorageAlign(u64),
}

/// One stage of a resolved op, as binding reads it (slices into the contract segment).
#[derive(Clone, Copy, Debug)]
pub struct StageView<'a> {
    pub slot: u8,
    pub user_data: &'a [u32],
    pub buffers: &'a [BufferBinding],
    pub images: &'a [ImageBinding],
    pub samplers: &'a [[u32; 4]],
    pub flat_srt: &'a [u32],
    pub vertex_resources: &'a [[u32; 4]],
}

impl<'a> StageView<'a> {
    /// The view of `sb`, a stage of `seg`.
    pub fn of(seg: &'a ResolvedSegment, sb: &StageBinding) -> Self {
        StageView {
            slot: sb.slot,
            user_data: sb.user_data.get(&seg.words),
            buffers: sb.buffers.get(&seg.buffers),
            images: sb.images.get(&seg.images),
            samplers: sb.samplers.get(&seg.samplers),
            flat_srt: sb.flat_srt.get(&seg.words),
            vertex_resources: sb.vertex_resources.get(&seg.vertex_resources),
        }
    }
}

/// A guest buffer an op reads/writes, for the access set and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub resource: ImageFact,
}

/// A sampler binding to be materialised.
#[derive(Clone, Copy, Debug)]
pub struct SamplerReq {
    pub desc: usize,
    pub ssharp: [u32; 4],
    pub flags: u32,
}

/// Result for one stage.
#[derive(Default, Debug)]
pub struct StageDescs {
    pub descs: Vec<Desc>,
    /// (push dword offset, words).
    pub push: Option<(u32, Vec<u32>)>,
    pub buffers: Vec<BoundBuffer>,
    pub images: Vec<ImageReq>,
    pub samplers: Vec<SamplerReq>,
    /// Diagnostics (resolve gave fewer buffers than the module has, unreadable ranges, ...).
    pub notes: Vec<String>,
    /// The module reads memory through the address page table (device addresses).
    pub page_table: bool,
    /// Index into `descs` of the dispatch thread-extent binding
    /// (`pl::KIND_DISPATCH_THREAD_EXTENT`), for modules that have it.
    pub thread_extent: Option<usize>,
}

/// `BufferBindingSize` + the clamps of `FindBuffers` (unbounded V#s, unreadable memory).
fn binding_size(
    b: &BufferFact,
    v: &[u32; 4],
    raw_size: u64,
    mem: &dyn GuestRead,
    addr: u64,
) -> u64 {
    let stride = (v[1] >> 16) & 0x3fff;
    let oob = (v[3] >> 28) & 3;
    let scalar = b.flags & buffer_flags::SCALAR != 0;
    let written = b.flags & buffer_flags::WRITTEN != 0;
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
    size = size.min(buffer_cap(v));
    // Clamp to readable guest memory (page granular).
    mem.readable_len(addr, size)
}

/// Device binding capabilities for [`stage_descs_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindOptions {
    /// Recording device's `minStorageBufferOffsetAlignment` (power of two, at most
    /// [`MAX_STORAGE_OFFSET_ALIGN`]).
    pub storage_align: u64,
    /// Device has `VK_EXT_robustness2` `nullDescriptor`: empty/zero-size buffer slots bind as
    /// [`DescKind::NullBuffer`] (`VK_NULL_HANDLE`, reads 0, drops writes) instead of a 16-byte
    /// dummy slice in the upload arena (reference `descriptors.cpp:125-128`).
    pub null_descriptor: bool,
    /// Truncate unformatted (`flags & KYTY_SHADER_BUFFER_FORMATTED == 0`) storage-buffer
    /// descriptor ranges down to complete dwords (`(size + adj) & !3`, or `NullBuffer` when
    /// `< 4` and `null_descriptor` is enabled). Makes hardware `robustBufferAccess2` 32-bit
    /// dword bounds match `elem < ((size + adj) >> 2)` identically on both
    /// `robustStorageBufferAccessSizeAlignment == 4` (RADV) and `== 1` (NVIDIA, where a 4-byte
    /// load starting inside a non-multiple-of-4 range straddles the end).
    pub dword_align_unformatted: bool,
}

impl BindOptions {
    /// Options for a device where [`crate::device::supports_hw_buffer_bounds`] is `true`.
    #[must_use]
    pub const fn hw_buffer_bounds(storage_align: u64) -> Self {
        Self {
            storage_align,
            null_descriptor: true,
            dword_align_unformatted: true,
        }
    }
}

impl Default for BindOptions {
    fn default() -> Self {
        Self {
            storage_align: STORAGE_OFFSET_ALIGN,
            null_descriptor: false,
            dword_align_unformatted: false,
        }
    }
}

/// Materialises one stage.
pub fn stage_descs(
    sb: &StageView<'_>,
    m: &BindFacts,
    arena: &mut Arena,
    mem: &dyn GuestRead,
) -> Result<StageDescs, BindError> {
    stage_descs_with(sb, m, arena, mem, None, STORAGE_OFFSET_ALIGN)
}

/// [`stage_descs`] with the dispatch thread extent of a direct dispatch whose
/// DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS is set (renderCompute.cpp `dispatch_threads_num`;
/// zero otherwise): the translated program bounds its invocations by it; and the recording
/// device's `minStorageBufferOffsetAlignment` (`storage_align`, a power of two of at most
/// [`MAX_STORAGE_OFFSET_ALIGN`]): storage-buffer bindings start at multiples of it.
pub fn stage_descs_with(
    sb: &StageView<'_>,
    m: &BindFacts,
    arena: &mut Arena,
    mem: &dyn GuestRead,
    thread_dims: Option<[u32; 3]>,
    storage_align: u64,
) -> Result<StageDescs, BindError> {
    stage_descs_with_options(
        sb,
        m,
        arena,
        mem,
        thread_dims,
        BindOptions {
            storage_align,
            null_descriptor: false,
            dword_align_unformatted: false,
        },
    )
}

/// [`stage_descs_with`] with explicit [`BindOptions`] (storage alignment and `nullDescriptor`).
pub fn stage_descs_with_options(
    sb: &StageView<'_>,
    m: &BindFacts,
    arena: &mut Arena,
    mem: &dyn GuestRead,
    thread_dims: Option<[u32; 3]>,
    opts: BindOptions,
) -> Result<StageDescs, BindError> {
    let storage_align = opts.storage_align;
    if !storage_align.is_power_of_two() || storage_align > MAX_STORAGE_OFFSET_ALIGN {
        return Err(BindError::StorageAlign(storage_align));
    }
    let stage = Stage::from_raw(m.stage).ok_or(BindError::Stage(m.stage))?;
    let counts = &m.descriptor_counts;
    let count_of = |k: u32| counts.get(k as usize).copied().unwrap_or(0);
    let nbuf = count_of(KIND_BUFFERS);
    let mut out = StageDescs::default();

    // ---- shader data (PrepareBindings) ----
    let base = m.user_data_base;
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
    shader_data.resize(m.shader_data_dwords as usize, 0);
    let mem_off = m.memory_offset_dword as usize;
    let mem_size = mem_off + (nbuf as usize).div_ceil(4);
    let stride_dw = mem_size + nbuf as usize;
    for w in shader_data.iter_mut().skip(mem_off) {
        *w = 0;
    }
    if let Some(td) = m.dispatch_thread_dword.filter(|t| *t != PUSH_NO_START) {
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
            return Err(BindError::BufferIndex {
                buffer: i,
                index: idx,
                count: nbuf,
            });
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
        // One place per guest byte: an offset into the arena extent holding the range
        // (granules not yet on the GPU are read from guest memory, unreadable ones are zero).
        // `size` is clamped to readable memory already (binding_size).
        let (off, _backed, _) = arena.guest(bb.range.address, size, &mut |a, o| mem.read(a, o));
        if b.flags & buffer_flags::WRITTEN != 0 {
            // An alias-split binding the op writes goes back into its homes after the op.
            arena.split_written(bb.range.address);
        }
        // An unaligned guest base binds at the aligned offset below it; the shader adds the
        // remainder from its memory-offset byte, and both the descriptor range and the size word
        // carry the exact `size + adj` (descriptors.cpp:150 NativeStorageBuffer / RebindBuffers).
        // Do not pass `_backed` (min 16 bytes for extent allocation): hardware robustBufferAccess2
        // bounds-checks against the descriptor range.
        let adj = off % storage_align;
        let formatted = b.flags & BUFFER_FORMATTED != 0;
        let desc_range = if opts.dword_align_unformatted && !formatted {
            (size + adj) & !3
        } else {
            size + adj
        };
        if desc_range != 0 {
            buf_desc[idx as usize] = Some((off - adj, desc_range));
        }
        if adj != 0
            && let Some(w) = shader_data.get_mut(mem_off + idx as usize / 4)
        {
            *w |= (adj as u32) << ((idx % 4) * 8);
        }
        out.buffers.push(BoundBuffer {
            guest: bb.range.address,
            bytes: size,
            arena_offset: off,
            written: b.flags & buffer_flags::WRITTEN != 0,
            read: b.flags & buffer_flags::READ != 0,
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
    let mut mask = m.descriptor_mask;
    while mask != 0 {
        let kind = mask.trailing_zeros();
        mask &= mask - 1;
        let binding = pl::native_binding(stage, kind) as u16;
        let count = count_of(kind);
        match kind {
            KIND_BUFFERS => {
                for e in 0..count {
                    let kind = match buf_desc.get(e as usize).copied().flatten() {
                        Some((offset, range)) => DescKind::Buffer {
                            res: ARENA,
                            offset,
                            range,
                        },
                        None if opts.null_descriptor => DescKind::NullBuffer,
                        None => {
                            let (offset, range) = arena.put(&[0u8; 16]);
                            DescKind::Buffer {
                                res: ARENA,
                                offset,
                                range,
                            }
                        }
                    };
                    out.descs.push(Desc {
                        binding,
                        element: e as u16,
                        kind,
                    });
                }
            }
            pl::KIND_DISPATCH_THREAD_EXTENT => {
                // The translator reads the extent from words 4..6 of this binding. Here a
                // private block with the caller's extent (zero without one: every thread is
                // masked, nothing runs unbounded); a dispatch guarded with
                // `GuardJob::ThreadDims` rebinds it to its guard slot
                // (`guard::thread_extent_binding`), where the GPU writes the extent.
                let mut block = [0u32; 8];
                let w = crate::guard::THREAD_EXTENT_BINDING_WORD;
                block[w..w + 3].copy_from_slice(&thread_dims.unwrap_or([0; 3]));
                let (offset, range) = arena.put_words(&block);
                out.thread_extent = Some(out.descs.len());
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
            KIND_FLATTENED_SRT => {
                let (offset, range) = arena.put_words(sb.flat_srt);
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
                // Filled after the loop (shader data is final only then); placeholder offset.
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
                return Err(BindError::Kind {
                    slot: sb.slot,
                    kind: pl::kind_name(kind),
                });
            }
            k if (KIND_FIRST_IMAGE..KIND_SAMPLERS).contains(&k) => {
                let storage = pl::descriptor_class(k) == Some(pl::DescriptorClass::StorageImage);
                // Elements: images whose binding kind is k, at descriptor_index + mip.
                let mut placed = vec![false; count as usize];
                for (ri, r) in m.images.iter().enumerate() {
                    if r.binding_kind != k || r.flags & image_flags::HEAP != 0 {
                        continue;
                    }
                    let Some(ib) = sb.images.get(ri) else {
                        return Err(BindError::ImageMissing {
                            slot: sb.slot,
                            image: ri,
                        });
                    };
                    for mip in 0..r.mip_count.max(1) {
                        let e = r.descriptor_index.wrapping_add(mip);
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
                return Err(BindError::Kind {
                    slot: sb.slot,
                    kind: format!("{kind} (unknown)"),
                });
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
        d.kind = DescKind::Buffer {
            res: ARENA,
            offset,
            range,
        };
    }
    if m.push_data_start_dword != PUSH_NO_START {
        out.push = Some((m.push_data_start_dword, shader_data));
    }
    Ok(out)
}

/// One vertex binding of a draw (graphics key binding order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBinding {
    pub arena_offset: u64,
    pub buffer: BoundBuffer,
}

/// Vertex buffers of a draw (renderDraw.cpp `AcquireVertexBuffers`, shader.cpp
/// `ShaderDetectBuffers`): the pipeline key's vertex input says which binding each fetch
/// resource (V#) belongs to and its offset in the binding; a binding's base is the resource base
/// minus that offset, its size `VertexBufferDescriptorSize`.
pub fn vertex_buffers(
    resources: &[[u32; 4]],
    vi: &psvi_pipeline::key::VertexInputState,
    arena: &mut Arena,
    mem: &dyn GuestRead,
) -> Result<Vec<VertexBinding>, BindError> {
    let nb = vi.binding_count as usize;
    let na = (vi.attribute_count as usize).min(resources.len());
    if (vi.attribute_count as usize) > resources.len() {
        return Err(BindError::VertexAttributes {
            attributes: u32::from(vi.attribute_count),
            resources: resources.len(),
        });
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
                if mem.readable_len(g, size) < size {
                    return Err(BindError::VertexUnreadable {
                        binding: b,
                        address: g,
                        bytes: size,
                    });
                }
                let (o, n, _) = arena.guest(g, size, &mut |a, o| mem.read(a, o));
                (o, n, g)
            }
            _ => {
                let (o, n) = arena.put(&[0u8; 16]);
                (o, n, 0)
            }
        };
        out.push(VertexBinding {
            arena_offset: off,
            buffer: BoundBuffer {
                guest,
                bytes,
                arena_offset: off,
                written: false,
                read: true,
            },
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_pipeline::key::{VertexAttribute, VertexInputState};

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
    fn vertex_binding_base_is_resource_minus_offset() {
        let mut vi = VertexInputState {
            binding_count: 1,
            attribute_count: 2,
            ..Default::default()
        };
        vi.bindings[0].stride = 16;
        vi.attributes[0] = VertexAttribute {
            offset: 0,
            binding: 0,
            format: 0,
        };
        vi.attributes[1] = VertexAttribute {
            offset: 8,
            binding: 0,
            format: 0,
        };
        let v = |base: u64| [base as u32, ((base >> 32) as u32) | (16 << 16), 4, 0];
        let mut a = Arena::new(256);
        let out = vertex_buffers(&[v(0x2000), v(0x2008)], &vi, &mut a, &Mem).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].buffer.guest, 0x2000);
        assert_eq!(out[0].buffer.bytes, 64);
        let mut one = vi;
        one.attribute_count = 1;
        assert!(vertex_buffers(&[v(0x10)], &one, &mut a, &Mem).is_err());
    }

    fn facts() -> BindFacts {
        let mut counts = vec![0u32; pl::BINDING_KIND_COUNT];
        counts[KIND_BUFFERS as usize] = 2;
        counts[KIND_SHADER_DATA as usize] = 1;
        counts[KIND_FLATTENED_SRT as usize] = 1;
        BindFacts {
            stage: Stage::Compute.raw(),
            user_data_base: 0,
            descriptor_counts: counts,
            descriptor_mask: (1 << KIND_BUFFERS)
                | (1 << KIND_SHADER_DATA)
                | (1 << KIND_FLATTENED_SRT),
            push_data_start_dword: PUSH_NO_START,
            memory_offset_dword: 2,
            shader_data_dwords: 8,
            buffers: vec![BufferFact {
                descriptor_index: 1,
                flags: buffer_flags::READ | buffer_flags::WRITTEN,
                max_byte_extent: 0,
                packed_stride: 0,
                indirect_root: u32::MAX,
            }],
            user_data_registers: vec![0, 1],
            ..Default::default()
        }
    }

    #[test]
    fn stage_binds_buffers_srt_and_shader_data() {
        let bufs = [BufferBinding {
            vsharp: [0x2000, 0, 64, 0],
            range: psvi_ir::resolved::GuestRange {
                address: 0x2000,
                bytes: 64,
            },
            access: Default::default(),
        }];
        let sb = StageView {
            slot: 0,
            user_data: &[0xaa, 0xbb],
            buffers: &bufs,
            images: &[],
            samplers: &[],
            flat_srt: &[1, 2, 3],
            vertex_resources: &[],
        };
        let mut a = Arena::new(256);
        let d = stage_descs(&sb, &facts(), &mut a, &Mem).unwrap();
        // Two buffer elements (one null), the SRT and the shader data.
        assert_eq!(d.descs.len(), 4);
        assert_eq!(d.buffers.len(), 1);
        assert!(d.buffers[0].written);
        let DescKind::Buffer { offset, .. } = d.descs.last().unwrap().kind else {
            panic!()
        };
        let w = |i: usize| {
            let o = offset as usize + i * 4;
            u32::from_le_bytes(a.bytes[o..o + 4].try_into().unwrap())
        };
        // User data words, then the memory block (zeroed), the size word of buffer index 1.
        assert_eq!((w(0), w(1)), (0xaa, 0xbb));
        assert_eq!(w(2 + 1 + 1), 64);
    }

    /// An unaligned V# base binds at the aligned arena offset below it; the remainder goes into
    /// the buffer's memory-offset byte and the size word (descriptors.cpp RebindBuffers).
    #[test]
    fn unaligned_buffer_base_binds_aligned_with_offset_byte() {
        let bufs = [BufferBinding {
            vsharp: [0x2002, 0, 64, 0],
            range: psvi_ir::resolved::GuestRange {
                address: 0x2002,
                bytes: 64,
            },
            access: Default::default(),
        }];
        let sb = StageView {
            slot: 0,
            user_data: &[0xaa, 0xbb],
            buffers: &bufs,
            images: &[],
            samplers: &[],
            flat_srt: &[1, 2, 3],
            vertex_resources: &[],
        };
        let mut a = Arena::new(256);
        let d = stage_descs(&sb, &facts(), &mut a, &Mem).unwrap();
        assert_eq!(d.buffers[0].guest, 0x2002);
        // Buffer element 1 (element 0 is the null binding).
        let DescKind::Buffer { offset, range, .. } = d.descs[1].kind else {
            panic!()
        };
        assert_eq!(offset % STORAGE_OFFSET_ALIGN, 0);
        assert_eq!(offset + 2, d.buffers[0].arena_offset);
        assert!(range >= 64 + 2);
        let DescKind::Buffer { offset: sd, .. } = d.descs.last().unwrap().kind else {
            panic!()
        };
        let w = |i: usize| {
            let o = sd as usize + i * 4;
            u32::from_le_bytes(a.bytes[o..o + 4].try_into().unwrap())
        };
        // Memory-offset byte of index 1 = byte 1 of the first memory dword; size word 64 + 2.
        assert_eq!(w(2), 2 << 8);
        assert_eq!(w(2 + 1 + 1), 66);
    }

    /// A module with the thread-extent binding (translated with
    /// `KYTY_GPU_INDIRECT_THREAD_DIM=1`) gets a block whose words 4..6 are the caller's extent
    /// (zero without one), and names the descriptor so a guarded dispatch can rebind it.
    #[test]
    fn thread_extent_binding_gets_a_block_with_the_extent() {
        let sb = StageView {
            slot: 0,
            user_data: &[],
            buffers: &[],
            images: &[],
            samplers: &[],
            flat_srt: &[],
            vertex_resources: &[],
        };
        let mut m = facts();
        m.descriptor_mask = 1 << pl::KIND_DISPATCH_THREAD_EXTENT;
        m.buffers.clear();
        assert!(m.has_thread_extent_binding() && !facts().has_thread_extent_binding());
        for dims in [Some([311, 7, 2]), None] {
            let mut a = Arena::new(256);
            let d = stage_descs_with(&sb, &m, &mut a, &Mem, dims, STORAGE_OFFSET_ALIGN).unwrap();
            let i = d.thread_extent.expect("extent descriptor");
            assert_eq!((d.descs.len(), i), (1, 0));
            assert_eq!(u32::from(d.descs[i].binding), pl::KIND_DISPATCH_THREAD_EXTENT);
            let DescKind::Buffer { res, offset, range } = d.descs[i].kind else { panic!() };
            assert_eq!((res, range), (ARENA, 32));
            let w: Vec<u32> = a.bytes[offset as usize..][..32]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let e = dims.unwrap_or([0; 3]);
            assert_eq!(w, [0, 0, 0, 0, e[0], e[1], e[2], 0]);
        }
        let d = stage_descs(&sb, &facts(), &mut Arena::new(256), &Mem).unwrap();
        assert_eq!(d.thread_extent, None);
    }

    /// On a device with a 16-byte storage alignment (NVIDIA) a base 8 bytes past a multiple of
    /// 16, aligned for RADV's 4, binds 8 bytes lower and passes 8 in the offset byte.
    #[test]
    fn buffer_binding_follows_the_device_storage_alignment() {
        let bufs = [BufferBinding {
            vsharp: [0x2008, 0, 64, 0],
            range: psvi_ir::resolved::GuestRange {
                address: 0x2008,
                bytes: 64,
            },
            access: Default::default(),
        }];
        let sb = StageView {
            slot: 0,
            user_data: &[0xaa, 0xbb],
            buffers: &bufs,
            images: &[],
            samplers: &[],
            flat_srt: &[1, 2, 3],
            vertex_resources: &[],
        };
        let mut a = Arena::new(256);
        let d = stage_descs_with(&sb, &facts(), &mut a, &Mem, None, 16).unwrap();
        let DescKind::Buffer { offset, range, .. } = d.descs[1].kind else {
            panic!()
        };
        assert_eq!(offset % 16, 0);
        assert_eq!(offset + 8, d.buffers[0].arena_offset);
        assert!(range >= 64 + 8);
        let DescKind::Buffer { offset: sd, .. } = d.descs.last().unwrap().kind else {
            panic!()
        };
        let w = |i: usize| {
            let o = sd as usize + i * 4;
            u32::from_le_bytes(a.bytes[o..o + 4].try_into().unwrap())
        };
        assert_eq!(w(2), 8 << 8);
        assert_eq!(w(2 + 1 + 1), 72);
        // The default (RADV) alignment leaves this base unadjusted.
        let mut a = Arena::new(256);
        let d = stage_descs(&sb, &facts(), &mut a, &Mem).unwrap();
        let DescKind::Buffer { offset, .. } = d.descs[1].kind else {
            panic!()
        };
        assert_eq!(offset, d.buffers[0].arena_offset);
        // Alignments the offset byte cannot carry, or not powers of two, are refused.
        for bad in [0, 12, 512] {
            assert!(matches!(
                stage_descs_with(&sb, &facts(), &mut Arena::new(256), &Mem, None, bad),
                Err(BindError::StorageAlign(_))
            ));
        }
    }

    /// Storage-buffer descriptor ranges must match the exact guest byte size plus alignment
    /// adjustment (`size + adj`, descriptors.cpp:150), not `arena.guest`'s 16-byte backing
    /// minimum: under `VK_EXT_robustness2` (`robustBufferAccess2`), hardware bounds-checks
    /// against the descriptor range, so inflating a 4-byte or 6-byte buffer to 16 bytes would
    /// expose neighboring arena bytes past `size`.
    #[test]
    fn small_buffer_binds_exact_size_not_extent_minimum() {
        for (addr, size, expected_adj) in [(0x2000u64, 4u64, 0u64), (0x2002u64, 6u64, 2u64)] {
            let bufs = [BufferBinding {
                vsharp: [addr as u32, 0, size as u32, 0],
                range: psvi_ir::resolved::GuestRange {
                    address: addr,
                    bytes: size,
                },
                access: Default::default(),
            }];
            let sb = StageView {
                slot: 0,
                user_data: &[0xaa, 0xbb],
                buffers: &bufs,
                images: &[],
                samplers: &[],
                flat_srt: &[1, 2, 3],
                vertex_resources: &[],
            };
            let mut a = Arena::new(256);
            let d = stage_descs(&sb, &facts(), &mut a, &Mem).unwrap();
            let DescKind::Buffer { offset, range, .. } = d.descs[1].kind else {
                panic!("expected buffer descriptor");
            };
            assert_eq!(offset + expected_adj, d.buffers[0].arena_offset);
            assert_eq!(
                range,
                size + expected_adj,
                "descriptor range must equal size + adj for addr={addr:#x} size={size}"
            );
        }
    }

    /// With `null_descriptor: true` (`VK_EXT_robustness2` `nullDescriptor`), empty/zero-size
    /// buffer slots bind as `DescKind::NullBuffer` (`VK_NULL_HANDLE`, reads 0, drops writes;
    /// descriptors.cpp:125-128) instead of a 16-byte writable dummy slice in the arena.
    #[test]
    fn null_buffer_binds_null_descriptor_when_enabled() {
        let bufs = [BufferBinding {
            vsharp: [0x2000, 0, 64, 0],
            range: psvi_ir::resolved::GuestRange {
                address: 0x2000,
                bytes: 64,
            },
            access: Default::default(),
        }];
        let sb = StageView {
            slot: 0,
            user_data: &[0xaa, 0xbb],
            buffers: &bufs,
            images: &[],
            samplers: &[],
            flat_srt: &[1, 2, 3],
            vertex_resources: &[],
        };
        let mut a = Arena::new(256);
        let d = stage_descs_with_options(
            &sb,
            &facts(),
            &mut a,
            &Mem,
            None,
            BindOptions::hw_buffer_bounds(16),
        )
        .unwrap();
        // Element 0 is unbound (null), element 1 is bound.
        assert_eq!(d.descs[0].kind, DescKind::NullBuffer);
        assert!(matches!(
            d.descs[1].kind,
            DescKind::Buffer { range: 64, .. }
        ));
        // Without null_descriptor, element 0 falls back to a 16-byte dummy buffer.
        let mut a2 = Arena::new(256);
        let d2 = stage_descs_with(&sb, &facts(), &mut a2, &Mem, None, 16).unwrap();
        assert!(matches!(
            d2.descs[0].kind,
            DescKind::Buffer { range: 16, .. }
        ));
    }

    /// Under `BindOptions::hw_buffer_bounds`, unformatted buffers truncate descriptor ranges down
    /// to complete dwords (`(size + adj) & !3`, or `NullBuffer` when `< 4`) so hardware
    /// `robustBufferAccess2` matches `elem < ((size + adj) >> 2)` on both alignment-4 and
    /// alignment-1 drivers, while formatted buffers keep exact byte ranges `size + adj`.
    #[test]
    fn hw_buffer_bounds_dword_aligns_unformatted_only() {
        let make_sb = |addr: u64, size: u64| {
            vec![BufferBinding {
                vsharp: [addr as u32, 0, size as u32, 0],
                range: psvi_ir::resolved::GuestRange {
                    address: addr,
                    bytes: size,
                },
                access: Default::default(),
            }]
        };
        let opts = BindOptions::hw_buffer_bounds(4);

        // 6-byte unformatted buffer (aligned) -> range truncated to 4; shader_data size stays 6.
        let bufs6 = make_sb(0x2000, 6);
        let sb6 = StageView {
            slot: 0,
            user_data: &[0xaa, 0xbb],
            buffers: &bufs6,
            images: &[],
            samplers: &[],
            flat_srt: &[1, 2, 3],
            vertex_resources: &[],
        };
        let mut a = Arena::new(256);
        let d = stage_descs_with_options(&sb6, &facts(), &mut a, &Mem, None, opts).unwrap();
        assert!(matches!(d.descs[1].kind, DescKind::Buffer { range: 4, .. }));

        // 2-byte unformatted buffer (aligned, < 4 bytes -> 0 complete dwords) -> NullBuffer.
        let bufs2 = make_sb(0x2000, 2);
        let sb2 = StageView {
            buffers: &bufs2,
            ..sb6
        };
        let mut a = Arena::new(256);
        let d = stage_descs_with_options(&sb2, &facts(), &mut a, &Mem, None, opts).unwrap();
        assert_eq!(d.descs[1].kind, DescKind::NullBuffer);

        // 6-byte formatted buffer -> keeps exact byte range 6 for sub-dword views.
        let mut f_fmt = facts();
        f_fmt.buffers[0].flags |= BUFFER_FORMATTED;
        let mut a = Arena::new(256);
        let d = stage_descs_with_options(&sb6, &f_fmt, &mut a, &Mem, None, opts).unwrap();
        assert!(matches!(d.descs[1].kind, DescKind::Buffer { range: 6, .. }));
    }
}
