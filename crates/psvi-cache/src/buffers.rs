//! Buffer side of the caches (ARCHITECTURE §7):
//! - [`ClassAMirror`]: the command-chunk pool mirrored 1:1 into one persistently mapped buffer,
//!   written per released segment by byte range (class A, no tracking).
//! - [`PageTable`]: one device address per 16 KiB guest page as the translated shaders expect
//!   (KytyPS5 `BufferCache` BDA page table), plus the fault bitmap they set for pages with no
//!   entry and its host-side scan.
//! - [`GuestBufferCache`]: other guest buffers as range-keyed device buffers, uploaded on
//!   creation and again when [`Coherence`] reports a change.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use psvi_host::GuestMemory;
use psvi_vk::{Buffer, BufferDesc, Context, MemoryClass, MirrorBuffer, Recorder};

use crate::Error;
use crate::coherence::Coherence;
use crate::gpu::Gpu;
use crate::map::RcuMap;
use crate::stats::{Counters, LocalCounters, Snapshot};

fn vk_e(e: psvi_vk::VkError) -> Error {
    Error::Vulkan(e.to_string())
}

/// Class-A mirror of the command-chunk pool.
pub struct ClassAMirror {
    mirror: MirrorBuffer,
    published: u64,
    scratch: Vec<u8>,
}

/// What resolve workers need of the mirror (plain copyable data).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirrorInfo {
    pub guest_base: u64,
    pub device_base: u64,
    pub size: u64,
}

impl MirrorInfo {
    /// Device address of a guest range inside the pool.
    #[inline]
    pub fn device_address(&self, addr: u64, len: u64) -> Option<u64> {
        let off = addr.checked_sub(self.guest_base)?;
        (off.checked_add(len)? <= self.size).then_some(self.device_base + off)
    }
}

impl ClassAMirror {
    /// Mirrors the guest range `[base, base + size)` (the pool geometry is read from the
    /// title's globals at run time by the caller).
    pub fn new(ctx: &Context, base: u64, size: u64) -> Result<Self, Error> {
        Ok(Self {
            mirror: MirrorBuffer::new(ctx, "psvi-cache.class-a", base, size).map_err(vk_e)?,
            published: 0,
            scratch: Vec::new(),
        })
    }

    pub fn info(&self) -> MirrorInfo {
        MirrorInfo {
            guest_base: self.mirror.guest_base(),
            device_base: self.mirror.device_base(),
            size: self.mirror.size(),
        }
    }

    /// Copies the released byte ranges of a segment from guest memory into the mirror (one
    /// mapped write per range). Ranges must lie inside the pool. Returns the bytes copied.
    pub fn publish(&mut self, mem: &dyn GuestMemory, ranges: &[Range<u64>]) -> Result<u64, Error> {
        let mut n = 0;
        for r in ranges {
            let len = r
                .end
                .checked_sub(r.start)
                .ok_or_else(|| Error::Unsupported("inverted range".into()))?;
            if len == 0 {
                continue;
            }
            if self.info().device_address(r.start, len).is_none() {
                return Err(Error::Unsupported(format!(
                    "range {:#x}..{:#x} outside the pool",
                    r.start, r.end
                )));
            }
            // The mirror exposes no mapped slice yet (psvi-vk request): stage through a scratch
            // buffer reused across calls.
            self.scratch.resize(len as usize, 0);
            mem.read(r.start, &mut self.scratch)
                .map_err(|e| Error::Memory(e.to_string()))?;
            self.mirror.write(r.start, &self.scratch).map_err(vk_e)?;
            n += len;
        }
        self.published += n;
        Ok(n)
    }

    pub fn published_bytes(&self) -> u64 {
        self.published
    }

    pub fn buffer(&self) -> &MirrorBuffer {
        &self.mirror
    }

    /// Reads back mirrored bytes (tests).
    pub fn read(&self, addr: u64, len: u64) -> Result<Vec<u8>, Error> {
        self.mirror.read(addr, len).map_err(vk_e)
    }
}

/// Geometry of the address page table. The default is the reference layout baked into the
/// translated shaders: 16 KiB pages over the low 1 TiB plus the 512 GiB extended window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageTableLayout {
    pub page_bits: u32,
    pub lower_size: u64,
    pub ext_base: u64,
    pub ext_size: u64,
    /// Bits after the page bits in the fault bitmap (GPU-selected heap rows).
    pub heap_row_bits: u64,
}

impl PageTableLayout {
    pub const REFERENCE: Self = Self {
        page_bits: 14,
        lower_size: 1 << 40,
        ext_base: 0x0800_0000_0000,
        ext_size: 512 << 30,
        heap_row_bits: 1 << 24,
    };

    pub fn pages(&self) -> u64 {
        (self.lower_size + self.ext_size) >> self.page_bits
    }

    /// Page index of a guest address (KytyPS5 `BufferCache::PageIndex`), `None` outside both windows.
    #[inline]
    pub fn page_index(&self, addr: u64) -> Option<u64> {
        let off = if addr < self.lower_size {
            addr
        } else if addr >= self.ext_base && addr - self.ext_base < self.ext_size {
            addr - self.ext_base + self.lower_size
        } else {
            return None;
        };
        Some(off >> self.page_bits)
    }

    /// Guest address of a page index.
    pub fn guest_address(&self, page: u64) -> u64 {
        let off = page << self.page_bits;
        if off < self.lower_size {
            off
        } else {
            off - self.lower_size + self.ext_base
        }
    }

    pub fn table_bytes(&self) -> u64 {
        self.pages() * 8
    }

    pub fn fault_bitmap_bytes(&self) -> u64 {
        (self.pages() + self.heap_row_bits).div_ceil(128) * 16
    }
}

/// The page table and fault bitmap buffers.
pub struct PageTable {
    pub layout: PageTableLayout,
    table: Mutex<Buffer>,
    faults: Mutex<Buffer>,
    table_address: u64,
    fault_address: u64,
}

impl PageTable {
    pub fn new(ctx: &Context, layout: PageTableLayout) -> Result<Self, Error> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        // Host-mapped: entries are written by the CPU directly. A discrete-GPU build would keep
        // the table device-local and record the writes as copies.
        let mut table = Buffer::new(
            ctx,
            &BufferDesc {
                name: "psvi-cache.bda-pagetable",
                size: layout.table_bytes(),
                usage,
                class: MemoryClass::Upload,
            },
        )
        .map_err(vk_e)?;
        let zero = vec![0u8; (1 << 20).min(layout.table_bytes()) as usize];
        let mut o = 0;
        while o < layout.table_bytes() {
            let n = zero.len().min((layout.table_bytes() - o) as usize);
            table.write(o, &zero[..n]).map_err(vk_e)?;
            o += n as u64;
        }
        let mut faults = Buffer::new(
            ctx,
            &BufferDesc {
                name: "psvi-cache.fault-bitmap",
                size: layout.fault_bitmap_bytes(),
                usage,
                class: MemoryClass::Readback,
            },
        )
        .map_err(vk_e)?;
        faults
            .write(0, &vec![0u8; layout.fault_bitmap_bytes() as usize])
            .map_err(vk_e)?;
        let table_address = table.device_address().unwrap_or(0);
        let fault_address = faults.device_address().unwrap_or(0);
        Ok(Self {
            layout,
            table: Mutex::new(table),
            faults: Mutex::new(faults),
            table_address,
            fault_address,
        })
    }

    /// Device addresses of the table and the fault bitmap (for the shaders' bindings).
    pub fn addresses(&self) -> (u64, u64) {
        (self.table_address, self.fault_address)
    }

    /// Points every page of `[addr, addr + len)` at `device_base + (page - first) * page_size`.
    /// `addr` must be page-aligned (registered buffers start on a page).
    pub fn map(&self, addr: u64, len: u64, device_base: u64) -> Result<(), Error> {
        self.write_range(addr, len, Some(device_base))
    }

    /// Clears the entries of a range (accesses fault again).
    pub fn unmap(&self, addr: u64, len: u64) -> Result<(), Error> {
        self.write_range(addr, len, None)
    }

    fn write_range(&self, addr: u64, len: u64, base: Option<u64>) -> Result<(), Error> {
        let ps = 1u64 << self.layout.page_bits;
        if len == 0 {
            return Ok(());
        }
        let first = self.layout.page_index(addr).ok_or_else(|| {
            Error::Unsupported(format!("address {addr:#x} outside the page table"))
        })?;
        let last = self.layout.page_index(addr + len - 1).ok_or_else(|| {
            Error::Unsupported(format!(
                "range end {:#x} outside the page table",
                addr + len - 1
            ))
        })?;
        let lead = addr & (ps - 1);
        let mut entries = Vec::with_capacity((last - first + 1) as usize * 8);
        for i in 0..=(last - first) {
            let v = base.map_or(0, |b| (b + i * ps).wrapping_sub(lead));
            entries.extend_from_slice(&v.to_le_bytes());
        }
        let mut t = self.table.lock().map_err(|_| Error::Poisoned)?;
        t.write(first * 8, &entries).map_err(vk_e)
    }

    /// The table entry of a guest address (diagnostics, tests).
    pub fn entry(&self, addr: u64) -> Result<u64, Error> {
        let p = self
            .layout
            .page_index(addr)
            .ok_or_else(|| Error::Unsupported("outside".into()))?;
        let t = self.table.lock().map_err(|_| Error::Poisoned)?;
        let b = t.read(p * 8, 8).map_err(vk_e)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
    }

    /// Scans and clears the fault bitmap. Call after the submissions that may have set bits
    /// completed (timeline wait). Returns faulting guest page addresses and heap-row indices.
    /// The reference compacts the bitmap on the GPU first; on lavapipe (and for this phase) the
    /// host scans the mapped bitmap directly.
    pub fn collect_faults(&self) -> Result<(Vec<u64>, Vec<u64>), Error> {
        let mut f = self.faults.lock().map_err(|_| Error::Poisoned)?;
        let n = self.layout.fault_bitmap_bytes();
        let pages = self.layout.pages();
        let mut out = (Vec::new(), Vec::new());
        let chunk = 1u64 << 20;
        let mut o = 0;
        while o < n {
            let len = chunk.min(n - o);
            let b = f.read(o, len).map_err(vk_e)?;
            let mut dirty = false;
            for (wi, w) in b.chunks_exact(4).enumerate() {
                let mut v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                if v == 0 {
                    continue;
                }
                dirty = true;
                while v != 0 {
                    let bit = u64::from(v.trailing_zeros());
                    v &= v - 1;
                    let idx = (o / 4 + wi as u64) * 32 + bit;
                    if idx < pages {
                        out.0.push(self.layout.guest_address(idx));
                    } else {
                        out.1.push(idx - pages);
                    }
                }
            }
            if dirty {
                f.write(o, &vec![0u8; len as usize]).map_err(vk_e)?;
            }
            o += len;
        }
        Ok(out)
    }

    /// Sets a fault bit as a shader would (tests).
    pub fn inject_fault(&self, addr: u64) -> Result<(), Error> {
        let p = self
            .layout
            .page_index(addr)
            .ok_or_else(|| Error::Unsupported("outside".into()))?;
        let mut f = self.faults.lock().map_err(|_| Error::Poisoned)?;
        let wo = (p / 32) * 4;
        let mut w = f.read(wo, 4).map_err(vk_e)?;
        let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]) | (1 << (p % 32));
        w.copy_from_slice(&v.to_le_bytes());
        f.write(wo, &w).map_err(vk_e)
    }
}

/// A cached guest buffer (immutable identity; contents refreshed by recorded copies).
pub struct GuestBuffer {
    pub buffer: Buffer,
    pub range: Range<u64>,
    pub device_address: u64,
    epoch: AtomicU64,
    checked: AtomicU64,
}

/// What a lookup returns: the buffer and the offset of the requested address in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

struct PendingCopy {
    staging: Buffer,
    dst: vk::Buffer,
    size: u64,
    /// Keeps the destination alive until the copy's submission completed.
    keep: Option<Arc<crate::map::Entry<GuestBuffer>>>,
}

/// A staging buffer in flight and the entry it fills (dropped when the GPU passed it).
type InFlight = (Buffer, Option<Arc<crate::map::Entry<GuestBuffer>>>);

/// Range-keyed guest buffers (class B).
pub struct GuestBufferCache<'c> {
    ctx: &'c Context,
    gpu: Gpu,
    /// Exact-range hits (aligned range -> entry).
    entries: RcuMap<(u64, u64), GuestBuffer>,
    /// Requested aligned ranges that resolved to a larger entry (lock-free repeat hits).
    aliases: RcuMap<(u64, u64), Arc<crate::map::Entry<GuestBuffer>>>,
    /// Interval index for containment lookups (start -> end).
    index: RwLock<BTreeMap<u64, u64>>,
    pending: Mutex<Vec<PendingCopy>>,
    in_flight: Mutex<Vec<InFlight>>,
    pages: Option<Arc<PageTable>>,
    coherence: Arc<dyn Coherence>,
    counters: Counters,
    /// Alignment of entry ranges (the page-table page size).
    pub granule: u64,
    pub budget: u64,
    /// Buffers created whose range the page table does not cover (bound by descriptor only).
    pub outside_page_table: AtomicU64,
    /// Largest single buffer (device limit).
    pub max_size: u64,
}

impl<'c> GuestBufferCache<'c> {
    pub fn new(
        ctx: &'c Context,
        gpu: Gpu,
        pages: Option<Arc<PageTable>>,
        coherence: Arc<dyn Coherence>,
        budget: u64,
    ) -> Self {
        let max_size = u64::from(ctx.caps().limits.max_storage_buffer_range)
            .min(ctx.caps().limits.max_buffer_size.max(1));
        Self {
            ctx,
            gpu,
            entries: RcuMap::new(),
            aliases: RcuMap::new(),
            index: RwLock::new(BTreeMap::new()),
            pending: Mutex::new(Vec::new()),
            in_flight: Mutex::new(Vec::new()),
            pages,
            coherence,
            counters: Counters::default(),
            granule: 1 << 14,
            budget,
            outside_page_table: AtomicU64::new(0),
            max_size,
        }
    }

    fn aligned(&self, addr: u64, len: u64) -> Option<(u64, u64)> {
        let g = self.granule;
        let start = addr & !(g - 1);
        let end = addr.checked_add(len)?.checked_add(g - 1)? & !(g - 1);
        Some((start, end))
    }

    /// The device buffer holding `[addr, addr + len)`. Hits are lock-free on the exact aligned
    /// range; containment in a larger entry takes a shared lock of the interval index; a miss
    /// creates a buffer covering the request plus every overlapping entry (which are retired).
    pub fn get(
        &self,
        mem: &dyn GuestMemory,
        addr: u64,
        len: u64,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<BufferBinding, Error> {
        local.lookups += 1;
        let (s, e) = self
            .aligned(addr, len)
            .ok_or_else(|| Error::Unsupported("range overflow".into()))?;
        let bind = |g: &GuestBuffer| BufferBinding {
            buffer: g.buffer.raw(),
            offset: addr - g.range.start,
            size: len,
            device_address: g.device_address + (addr - g.range.start),
        };
        if let Some(b) = self.entries.peek(&(s, e), |en| {
            en.touch(frame);
            bind(&en.value)
        }) {
            local.hits += 1;
            self.revalidate(&(s, e), mem, frame)?;
            return Ok(b);
        }
        if let Some((b, k)) = self.aliases.peek(&(s, e), |en| {
            en.value.touch(frame);
            let g = &en.value.value;
            (bind(g), (g.range.start, g.range.end))
        }) {
            local.hits += 1;
            self.revalidate(&k, mem, frame)?;
            return Ok(b);
        }
        let container = self.index.read().ok().and_then(|ix| {
            ix.range(..=s)
                .next_back()
                .filter(|(_, end)| **end >= e)
                .map(|(a, b)| (*a, *b))
        });
        if let Some(k) = container {
            if let Some(en) = self.entries.get(&k) {
                en.touch(frame);
                let b = bind(&en.value);
                self.aliases.insert((s, e), en, 0, frame);
                local.hits += 1;
                self.revalidate(&k, mem, frame)?;
                return Ok(b);
            }
        }
        let g = self.create(mem, s, e, frame)?;
        Ok(bind(&g.value))
    }

    fn revalidate(&self, k: &(u64, u64), mem: &dyn GuestMemory, frame: u64) -> Result<(), Error> {
        // Fast path: already checked this frame (no `Arc` clone, no shared write).
        if self
            .entries
            .peek(k, |e| e.value.checked.load(Ordering::Relaxed) >= frame)
            .unwrap_or(true)
        {
            return Ok(());
        }
        let Some(en) = self.entries.get(k) else {
            return Ok(());
        };
        let g = &en.value;
        let prev = g.checked.load(Ordering::Relaxed);
        if prev >= frame
            || g.checked
                .compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return Ok(());
        }
        if self
            .coherence
            .changed(g.range.clone(), g.epoch.load(Ordering::Relaxed))
        {
            self.queue_upload(mem, g, Some(Arc::clone(&en)))?;
            g.epoch.store(frame, Ordering::Relaxed);
        }
        Ok(())
    }

    fn queue_upload(
        &self,
        mem: &dyn GuestMemory,
        g: &GuestBuffer,
        keep: Option<Arc<crate::map::Entry<GuestBuffer>>>,
    ) -> Result<(), Error> {
        let size = g.range.end - g.range.start;
        let mut staging = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "guest-buffer.staging",
                size,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                class: MemoryClass::Upload,
            },
        )
        .map_err(vk_e)?;
        let mut data = vec![0u8; size as usize];
        mem.read(g.range.start, &mut data)
            .map_err(|e| Error::Memory(e.to_string()))?;
        staging.write(0, &data).map_err(vk_e)?;
        self.counters.uploaded(size);
        self.pending
            .lock()
            .map_err(|_| Error::Poisoned)?
            .push(PendingCopy {
                staging,
                dst: g.buffer.raw(),
                size,
                keep,
            });
        Ok(())
    }

    fn create(
        &self,
        mem: &dyn GuestMemory,
        mut s: u64,
        mut e: u64,
        frame: u64,
    ) -> Result<Arc<crate::map::Entry<GuestBuffer>>, Error> {
        // Absorb overlapping entries (KytyPS5 `JoinOverlap`).
        let overlapped: Vec<(u64, u64)> = {
            let ix = self.index.read().map_err(|_| Error::Poisoned)?;
            let mut v: Vec<(u64, u64)> = ix
                .range(..e)
                .filter(|(a, b)| **b > s && **a < e)
                .map(|(a, b)| (*a, *b))
                .collect();
            if let Some((a, b)) = ix.range(..s).next_back() {
                if *b > s && !v.contains(&(*a, *b)) {
                    v.push((*a, *b));
                }
            }
            v
        };
        for (a, b) in &overlapped {
            s = s.min(*a);
            e = e.max(*b);
        }
        let size = e - s;
        if size > self.max_size {
            self.counters.failed();
            return Err(Error::Unsupported(format!(
                "buffer of {size} bytes above the device limit {}",
                self.max_size
            )));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        let buffer = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "guest-buffer",
                size,
                usage,
                class: MemoryClass::GpuOnly,
            },
        )
        .map_err(|e| {
            self.counters.failed();
            vk_e(e)
        })?;
        let device_address = buffer.device_address().unwrap_or(0);
        let g = GuestBuffer {
            buffer,
            range: s..e,
            device_address,
            epoch: AtomicU64::new(frame),
            checked: AtomicU64::new(frame),
        };
        let (en, fresh) = self.entries.insert((s, e), g, size, frame);
        if fresh {
            self.queue_upload(mem, &en.value, Some(Arc::clone(&en)))?;
            self.counters.created();
            if let Some(p) = &self.pages {
                if p.map(s, size, device_address).is_err() {
                    self.outside_page_table.fetch_add(1, Ordering::Relaxed);
                }
            }
            let mut ix = self.index.write().map_err(|_| Error::Poisoned)?;
            for k in &overlapped {
                ix.remove(&k.0);
            }
            ix.insert(s, e);
            drop(ix);
            if !overlapped.is_empty() {
                self.drop_aliases(&overlapped);
            }
            for k in overlapped {
                if let Some(old) = self.entries.remove(&k) {
                    self.gpu.retire(old);
                }
            }
        }
        Ok(en)
    }

    /// Removes aliases that resolve to any of `keys` (entries being retired).
    fn drop_aliases(&self, keys: &[(u64, u64)]) {
        for (k, en) in self.aliases.entries() {
            let r = (en.value.value.range.start, en.value.value.range.end);
            if keys.contains(&r) {
                self.aliases.remove(&k);
            }
        }
    }

    /// Records the queued uploads (copies plus one barrier to all later reads).
    pub fn record_uploads(&self, rec: &mut Recorder<'_>) -> Result<u64, Error> {
        let batch: Vec<PendingCopy> =
            std::mem::take(&mut *self.pending.lock().map_err(|_| Error::Poisoned)?);
        if batch.is_empty() {
            return Ok(0);
        }
        let dev = &self.gpu.dev;
        let cb = rec.raw();
        let mut bytes = 0;
        // SAFETY: recording command buffer; staging buffers are kept in `in_flight` until
        // retired after the submission; destination buffers live in their entries, which are
        // retired through the timeline.
        unsafe {
            for c in &batch {
                dev.cmd_copy_buffer(
                    cb,
                    c.staging.raw(),
                    c.dst,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: c.size,
                    }],
                );
                bytes += c.size;
            }
        }
        rec.memory_barrier(psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        });
        self.in_flight
            .lock()
            .map_err(|_| Error::Poisoned)?
            .extend(batch.into_iter().map(|c| (c.staging, c.keep)));
        Ok(bytes)
    }

    /// Frame end: retire staging buffers, evict above the budget (page-table entries cleared).
    pub fn end_frame(&self, keep_from_frame: u64) -> Result<(), Error> {
        for b in self
            .in_flight
            .lock()
            .map_err(|_| Error::Poisoned)?
            .drain(..)
        {
            self.gpu.retire(b);
        }
        let ev = self.entries.evict_to(self.budget, keep_from_frame);
        let bytes: u64 = ev.iter().map(|(_, e)| e.bytes).sum();
        self.counters.evicted(ev.len() as u64, bytes);
        if !ev.is_empty() {
            let keys: Vec<(u64, u64)> = ev.iter().map(|(k, _)| *k).collect();
            self.drop_aliases(&keys);
        }
        let mut ix = self.index.write().map_err(|_| Error::Poisoned)?;
        for (k, en) in ev {
            ix.remove(&k.0);
            if let Some(p) = &self.pages {
                let _ = p.unmap(k.0, k.1 - k.0);
            }
            self.gpu.retire(en);
        }
        Ok(())
    }

    pub fn flush(&self, local: &mut LocalCounters) {
        self.counters.merge(local);
    }

    pub fn stats(&self) -> Snapshot {
        self.counters
            .snapshot(self.entries.bytes(), self.entries.len(), self.budget)
    }
}
