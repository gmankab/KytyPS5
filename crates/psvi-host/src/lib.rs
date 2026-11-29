//! The host interfaces of the PSVI core (ARCHITECTURE §2, §4.4 rule 3).
//!
//! The core never sees KytyPS5 types. It depends on six interfaces, all defined here:
//!
//! | Interface | Trait |
//! |---|---|
//! | guest memory | [`GuestMemory`] (memory "as of now"), [`MemoryTimeline`] (memory as of an intake event) |
//! | command intake | [`IntakeSource`] yielding [`IntakeEvent`]s |
//! | guest sync | [`GuestSync`] (label writes, wake-ups) |
//! | presentation | [`PresentationSink`] |
//! | shader translation | [`ShaderTranslator`] (translate, plans, walk with per-thread scratch, emit, keys; implemented by the host process, never linked into the backend) |
//! | oracle | [`Oracle`] (reference register state and frames) |
//!
//! Traits that the backend reaches across the reload boundary are object-safe; the C form of
//! the boundary is in [`abi`]. [`PmMemory`] adapts any [`GuestMemory`] to
//! [`psvi_pm4::CommandMemory`], so the PM4 walker runs on every host.

#![forbid(unsafe_code)]

pub mod abi;
#[cfg(feature = "trace")]
mod trace_impl;
pub mod translator;

pub use translator::{
    EmittedModule, NoTranslator, PlanHandle, ProgramHandle, ProgramKeyRef, ScratchHandle,
    ShaderTranslator, TranslateRequest, WalkRequest, WalkResult,
};

/// Intake events are defined once, in the contract crate `psvi-ir` (ARCHITECTURE §4.4).
pub use psvi_ir::intake::{EventKind, INTAKE_EVENT_BYTES, IntakeEvent, IntakeKind, event_flags};
#[cfg(feature = "trace")]
pub use trace_impl::{TraceIntake, intake_event};

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Mutex;

/// Guest page size used for bookkeeping (reads are byte-granular).
pub const PAGE_BYTES: u64 = 4096;

/// Why a guest memory access failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MemError {
    /// The address is not backed by guest memory at all.
    #[error("guest address {addr:#x} is unmapped")]
    Unmapped { addr: u64 },
    /// The address is guest memory but this host did not record it (e.g. a trace converted
    /// with a smaller page set). Recoverable by re-converting with more pages.
    #[error("guest address {addr:#x} is not recorded in this host's memory")]
    NotRecorded { addr: u64 },
    /// `view` cannot return the range as one borrowed slice (callers fall back to `read`).
    #[error("guest range at {addr:#x} is not contiguous in host memory")]
    NotContiguous { addr: u64 },
    #[error("corrupt host memory data: {0}")]
    Corrupt(String),
}

/// Ownership classes of guest memory (ARCHITECTURE §7). Declarations are hints for the
/// coherence layer; hosts that do not track ownership ignore them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryClass {
    /// A. CPU-written per frame (command-chunk pool); immutable once released.
    CpuPerFrame,
    /// B. CPU-written, long-lived (vertex/index data, textures, descriptor pools).
    CpuLongLived,
    /// C. GPU-written, GPU-read.
    GpuOnly,
    /// D. Sync words (labels, fences, queries).
    Sync,
    /// E. GPU-written, CPU-read.
    GpuToCpu,
}

/// How a host holds guest memory, beyond the copying ([`GuestMemory::read`]) and borrowing
/// ([`GuestMemory::view`]) reads every host offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestMapping {
    /// Only `read` / `view` (a trace file, a copied snapshot).
    Copied,
    /// Guest memory is mapped at its guest addresses in this process and may be read directly
    /// through raw pointers (the translator's walker does this, ARCHITECTURE §10): a read of a
    /// mapped address never faults into a write-protection handler and never takes a lock.
    /// `read` / `view` remain valid.
    AtGuestAddress,
}

/// Guest memory as of "now" (for a live host: the current guest state; for a trace: the state
/// at one intake event). Reads are bounds-checked and never panic on any address.
pub trait GuestMemory: Send + Sync {
    /// Fills `out` with the bytes at `addr`.
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError>;

    /// The bytes at `addr..addr+len` as a stable view: borrowed from host memory when the range
    /// is contiguous there (zero copy), otherwise an owned copy. The view does not change while
    /// it is alive.
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        let mut v = vec![0u8; len];
        self.read(addr, &mut v)?;
        Ok(Cow::Owned(v))
    }

    fn read_u32(&self, addr: u64) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&self, addr: u64) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Declares the ownership class of a guest range (stub: ignored by default).
    fn declare_class(&self, _range: Range<u64>, _class: MemoryClass) {}

    /// How this host holds guest memory ([`GuestMapping::Copied`] by default).
    fn mapping(&self) -> GuestMapping {
        GuestMapping::Copied
    }

    /// Whether `addr..addr+len` may be read directly at its guest address now (mapped,
    /// readable, not write-protected). Always `false` for [`GuestMapping::Copied`] hosts.
    fn directly_readable(&self, _addr: u64, _len: u64) -> bool {
        false
    }
}

impl<T: GuestMemory + ?Sized> GuestMemory for &T {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        (**self).read(addr, out)
    }
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        (**self).view(addr, len)
    }
    fn declare_class(&self, range: Range<u64>, class: MemoryClass) {
        (**self).declare_class(range, class)
    }
    fn mapping(&self) -> GuestMapping {
        (**self).mapping()
    }
    fn directly_readable(&self, addr: u64, len: u64) -> bool {
        (**self).directly_readable(addr, len)
    }
}

/// Guest memory over time: the state as of intake event `seq` (all CPU writes made before that
/// event applied). A live host has only "now" and may ignore `seq`.
pub trait MemoryTimeline: Send + Sync {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError>;

    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        let mut v = vec![0u8; len];
        self.read_at(seq, addr, &mut v)?;
        Ok(Cow::Owned(v))
    }
}

impl<T: MemoryTimeline + ?Sized> MemoryTimeline for &T {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        (**self).read_at(seq, addr, out)
    }
    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        (**self).view_at(seq, addr, len)
    }
}

/// A [`MemoryTimeline`] fixed at one event: a [`GuestMemory`].
#[derive(Clone, Copy)]
pub struct At<'a, T: ?Sized> {
    pub timeline: &'a T,
    pub seq: u64,
}

impl<'a, T: MemoryTimeline + ?Sized> At<'a, T> {
    pub fn new(timeline: &'a T, seq: u64) -> Self {
        Self { timeline, seq }
    }
}

impl<T: MemoryTimeline + ?Sized> GuestMemory for At<'_, T> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.timeline.read_at(self.seq, addr, out)
    }
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.timeline.view_at(self.seq, addr, len)
    }
}

/// Adapts a [`GuestMemory`] to the PM4 walker's [`psvi_pm4::CommandMemory`]. Dwords are read
/// through `view`, so a contiguous range costs one copy.
#[derive(Clone, Copy)]
pub struct PmMemory<'a, M: ?Sized>(pub &'a M);

impl<M: GuestMemory + ?Sized> psvi_pm4::CommandMemory for PmMemory<'_, M> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), psvi_pm4::MemFault> {
        let len = out
            .len()
            .checked_mul(4)
            .ok_or(psvi_pm4::MemFault { addr })?;
        let bytes = self.0.view(addr, len).map_err(|e| psvi_pm4::MemFault {
            addr: fault_addr(&e, addr),
        })?;
        for (d, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *d = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(())
    }
}

fn fault_addr(e: &MemError, fallback: u64) -> u64 {
    match *e {
        MemError::Unmapped { addr }
        | MemError::NotRecorded { addr }
        | MemError::NotContiguous { addr } => addr,
        MemError::Corrupt(_) => fallback,
    }
}

/// Wraps a [`GuestMemory`] and records which pages were read and which reads missed
/// ("record reads" mode, ARCHITECTURE §3.1): the miss list says which pages a trace lacks.
pub struct RecordReads<M> {
    pub inner: M,
    state: Mutex<ReadLog>,
}

/// Pages read and pages that missed (page-aligned guest addresses).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadLog {
    pub pages: BTreeSet<u64>,
    pub misses: BTreeSet<u64>,
}

impl<M> RecordReads<M> {
    pub fn new(inner: M) -> Self {
        Self {
            inner,
            state: Mutex::new(ReadLog::default()),
        }
    }

    /// Takes the log collected so far.
    pub fn take_log(&self) -> ReadLog {
        std::mem::take(&mut *self.state.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn note(&self, addr: u64, len: usize, r: &Result<(), MemError>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match r {
            Ok(()) => {
                for p in pages_of(addr, len) {
                    s.pages.insert(p);
                }
            }
            Err(MemError::NotRecorded { addr: a }) | Err(MemError::Unmapped { addr: a }) => {
                s.misses.insert(a & !(PAGE_BYTES - 1));
            }
            Err(_) => {}
        }
    }
}

/// Page-aligned addresses of the pages overlapping `addr..addr+len`.
pub fn pages_of(addr: u64, len: usize) -> impl Iterator<Item = u64> {
    let first = addr & !(PAGE_BYTES - 1);
    let end = addr.saturating_add(len as u64);
    let n = if len == 0 {
        0
    } else {
        (end - 1 - first) / PAGE_BYTES + 1
    };
    (0..n).map(move |i| first + i * PAGE_BYTES)
}

impl<M: GuestMemory> GuestMemory for RecordReads<M> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        let r = self.inner.read(addr, out);
        self.note(addr, out.len(), &r);
        r
    }
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        let r = self.inner.view(addr, len);
        let status = r.as_ref().map(|_| ()).map_err(Clone::clone);
        self.note(addr, len, &status);
        r
    }
    fn declare_class(&self, range: Range<u64>, class: MemoryClass) {
        self.inner.declare_class(range, class)
    }
}

/// Source of intake events (release, submit, flip, ...), in guest publish order.
pub trait IntakeSource {
    fn next_event(&mut self) -> Option<IntakeEvent>;
}

/// Where the core reports GPU progress to the guest.
pub trait GuestSync: Send + Sync {
    /// Writes a 64-bit label value (end-of-pipe write) to guest memory.
    fn write_label(&self, addr: u64, value: u64) -> Result<(), MemError>;
    /// Writes a 32-bit label value (the per-context drain counters are 32-bit, K4 §6.1): a
    /// 64-bit store there would clobber the next guest dword.
    fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError>;
    /// Wakes guest threads waiting on `addr`.
    fn wake(&self, addr: u64);
}

/// A frame to present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentRequest {
    /// Intake event that carried the flip.
    pub seq: u64,
    pub video_handle: u32,
    pub buffer_index: i32,
    pub flip_mode: u32,
    pub flip_arg: u64,
}

pub trait PresentationSink: Send + Sync {
    fn present(&self, request: &PresentRequest);
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TranslateError {
    #[error("shader translation unavailable")]
    Unavailable,
    #[error("shader translation failed: {0}")]
    Failed(String),
}

/// The old opaque translator placeholder.
#[deprecated(note = "use psvi_host::ShaderTranslator (translator::ShaderTranslator)")]
pub trait ShaderTranslation: Send + Sync {
    fn translate(&self, request: &[u8]) -> Result<Vec<u8>, TranslateError>;
}

/// An RGBA8 image borrowed from the host.
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    pub width: u32,
    pub height: u32,
    /// Bytes per row.
    pub stride: u32,
    pub rgba8: &'a [u8],
}

/// The reference the core is verified against (KytyPS5's renderer, or a trace's `golden`).
pub trait Oracle: Send + Sync {
    /// Hash of the register shadow after intake event `seq`, if the oracle knows it.
    fn register_hash_after(&self, _seq: u64) -> Option<u64> {
        None
    }
    /// The reference image of frame `frame`, if any.
    fn reference_frame(&self, _frame: u32) -> Option<ImageRef<'_>> {
        None
    }
}

/// Hosts with nothing to offer for an interface (tests, offline tools).
#[derive(Clone, Copy, Debug, Default)]
pub struct NullHost;

impl GuestSync for NullHost {
    fn write_label(&self, _addr: u64, _value: u64) -> Result<(), MemError> {
        Ok(())
    }
    fn write_label32(&self, _addr: u64, _value: u32) -> Result<(), MemError> {
        Ok(())
    }
    fn wake(&self, _addr: u64) {}
}

impl PresentationSink for NullHost {
    fn present(&self, _request: &PresentRequest) {}
}

#[allow(deprecated)]
impl ShaderTranslation for NullHost {
    fn translate(&self, _request: &[u8]) -> Result<Vec<u8>, TranslateError> {
        Err(TranslateError::Unavailable)
    }
}

impl Oracle for NullHost {}

/// Flat guest memory for tests: bytes from a base address.
#[derive(Clone, Debug, Default)]
pub struct FlatGuestMemory {
    pub base: u64,
    pub bytes: Vec<u8>,
}

impl GuestMemory for FlatGuestMemory {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        out.copy_from_slice(self.slice(addr, out.len())?);
        Ok(())
    }
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.slice(addr, len).map(Cow::Borrowed)
    }
}

impl FlatGuestMemory {
    fn slice(&self, addr: u64, len: usize) -> Result<&[u8], MemError> {
        let off = addr
            .checked_sub(self.base)
            .ok_or(MemError::Unmapped { addr })?;
        let off = usize::try_from(off).map_err(|_| MemError::Unmapped { addr })?;
        let end = off.checked_add(len).ok_or(MemError::Unmapped { addr })?;
        self.bytes.get(off..end).ok_or(MemError::Unmapped {
            addr: self.base + self.bytes.len() as u64,
        })
    }
}

impl MemoryTimeline for FlatGuestMemory {
    fn read_at(&self, _seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.read(addr, out)
    }
    fn view_at(&self, _seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.view(addr, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_pm4::CommandMemory;

    #[test]
    fn traits_are_object_safe() {
        fn take(
            _: &dyn GuestMemory,
            _: &dyn MemoryTimeline,
            _: &dyn GuestSync,
            _: &dyn PresentationSink,
        ) {
        }
        fn take2(_: &dyn ShaderTranslator, _: &dyn Oracle, _: &mut dyn IntakeSource) {}
        let m = FlatGuestMemory::default();
        take(&m, &m, &NullHost, &NullHost);
        struct NoEvents;
        impl IntakeSource for NoEvents {
            fn next_event(&mut self) -> Option<IntakeEvent> {
                None
            }
        }
        take2(&NoTranslator, &NullHost, &mut NoEvents);
        assert_eq!(m.mapping(), GuestMapping::Copied);
        assert!(!m.directly_readable(0, 4));
    }

    #[test]
    fn pm_adapter_reads_dwords_and_faults() {
        let m = FlatGuestMemory {
            base: 0x1000,
            bytes: (0u8..64).collect(),
        };
        let pm = PmMemory(&m);
        let mut d = [0u32; 2];
        pm.read_dwords(0x1004, &mut d).unwrap();
        assert_eq!(
            d,
            [
                u32::from_le_bytes([4, 5, 6, 7]),
                u32::from_le_bytes([8, 9, 10, 11])
            ]
        );
        assert!(pm.read_dwords(0x1040, &mut d).is_err());
        assert!(pm.read_dwords(0xfff, &mut d).is_err());
        assert!(pm.read_dwords(u64::MAX - 3, &mut d).is_err());
    }

    #[test]
    fn record_reads_logs_pages_and_misses() {
        let m = FlatGuestMemory {
            base: 0x1000,
            bytes: vec![1; 0x2000],
        };
        let r = RecordReads::new(m);
        let mut b = [0u8; 8];
        r.read(0x1ffc, &mut b).unwrap();
        assert!(r.read(0x5000, &mut b).is_err());
        let log = r.take_log();
        assert_eq!(
            log.pages.into_iter().collect::<Vec<_>>(),
            vec![0x1000, 0x2000]
        );
        assert_eq!(log.misses.len(), 1);
    }

    #[test]
    fn pages_of_edges() {
        assert_eq!(pages_of(0x1000, 0).count(), 0);
        assert_eq!(pages_of(0x1fff, 1).collect::<Vec<_>>(), vec![0x1000]);
        assert_eq!(
            pages_of(0x1fff, 2).collect::<Vec<_>>(),
            vec![0x1000, 0x2000]
        );
        assert_eq!(pages_of(u64::MAX - 1, 4).count(), 1);
    }
}
