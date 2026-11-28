//! Slot-granular change reports for a descriptor table edited in place (the title's
//! 131,072-entry texture-descriptor pool).
//!
//! The table's pages are class B (write-tracked). At each frame boundary the slots overlapping
//! the dirty pages are compared with a shadow copy; slots whose bytes differ are reported,
//! stamped with the new epoch and copied into the shadow. So a write that stores identical bytes,
//! or a write to a neighbour slot on the same page, reports nothing. Cost: one compare of the
//! slots on each dirty page (113 slots of 36 bytes per 4 KiB page), nothing for clean pages.
//!
//! Torn reads are harmless: a slot copied while the title edits it is reported now, and the
//! edit's page is reported dirty again by the next collect (the write lands after the re-arm),
//! so the final bytes are compared next frame.

// OS interface module: unsafe allowed for atomic word reads of the registered table; each block states its contract.
#![allow(unsafe_code)]

use crate::util::read_words;
use crate::{Error, PAGE, Result};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free view: per-slot epoch of the last detected change.
pub struct TableView {
    pub base: u64,
    pub slot_size: u32,
    pub count: u32,
    slot_epoch: Box<[AtomicU64]>,
}

impl TableView {
    /// True if slot `slot` changed after `epoch` (out-of-range slots: true).
    pub fn slot_changed(&self, slot: u32, epoch: u64) -> bool {
        self.slot_epoch
            .get(slot as usize)
            .is_none_or(|e| e.load(Ordering::Acquire) > epoch)
    }

    /// Epoch of the last detected change of `slot` (0: never since registration).
    pub fn slot_epoch(&self, slot: u32) -> u64 {
        self.slot_epoch
            .get(slot as usize)
            .map_or(u64::MAX, |e| e.load(Ordering::Acquire))
    }
}

/// Owner side (frame driver).
pub struct DescriptorTable {
    view: Arc<TableView>,
    shadow: Vec<u8>,
    words: Vec<u64>,
}

impl DescriptorTable {
    pub fn new(base: u64, slot_size: u32, count: u32) -> Result<Self> {
        if base % 8 != 0 || slot_size == 0 || count == 0 {
            return Err(Error::Invalid(format!(
                "descriptor table at {base:#x}: slot {slot_size} x {count} (base must be 8-aligned)"
            )));
        }
        let view = Arc::new(TableView {
            base,
            slot_size,
            count,
            slot_epoch: (0..count).map(|_| AtomicU64::new(0)).collect(),
        });
        let mut t = Self {
            view,
            shadow: Vec::new(),
            words: Vec::new(),
        };
        let len = t.len();
        t.shadow = vec![0; len as usize];
        let mut shadow = std::mem::take(&mut t.shadow);
        t.read(0, len, &mut shadow);
        t.shadow = shadow;
        Ok(t)
    }

    fn len(&self) -> u64 {
        self.view.slot_size as u64 * self.view.count as u64
    }

    pub fn range(&self) -> Range<u64> {
        self.view.base..self.view.base + self.len()
    }

    pub fn view(&self) -> Arc<TableView> {
        Arc::clone(&self.view)
    }

    /// Reads table bytes `[off, off + len)` into `out` through relaxed atomic word loads.
    fn read(&mut self, off: u64, len: u64, out: &mut [u8]) {
        let a0 = (self.view.base + off) & !7;
        let a1 = (self.view.base + off + len + 7) & !7;
        let n = ((a1 - a0) / 8) as usize;
        self.words.resize(n, 0);
        // SAFETY: the table range is registered guest memory (mapped, readable) per the
        // registration contract; the rounded words stay inside its pages because the base is
        // 8-aligned and the end is rounded up within the last page.
        unsafe { read_words(a0, &mut self.words) };
        // SAFETY: viewing the initialised word buffer as bytes.
        let bytes = unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, n * 8) };
        let skip = (self.view.base + off - a0) as usize;
        out[..len as usize].copy_from_slice(&bytes[skip..skip + len as usize]);
    }

    /// Compares the slots on `dirty` pages with the shadow; appends changed slots to `out`.
    pub fn update(&mut self, dirty: &[Range<u64>], epoch: u64, out: &mut Vec<u32>) {
        let r = self.range();
        let ss = self.view.slot_size as u64;
        let mut cur = vec![0u8; 0];
        let mut last_slot_end = 0u64;
        for d in dirty {
            let s = d.start.max(r.start);
            let e = d.end.min(r.end);
            if s >= e {
                continue;
            }
            let _ = PAGE;
            let first = ((s - r.start) / ss).max(last_slot_end);
            let end = (e - r.start).div_ceil(ss).min(self.view.count as u64);
            if first >= end {
                continue;
            }
            last_slot_end = end;
            let len = (end - first) * ss;
            cur.resize(len as usize, 0);
            let mut buf = std::mem::take(&mut cur);
            self.read(first * ss, len, &mut buf);
            for k in 0..(end - first) {
                let o = (k * ss) as usize;
                let so = ((first + k) * ss) as usize;
                let (a, b) = (
                    &buf[o..o + ss as usize],
                    &mut self.shadow[so..so + ss as usize],
                );
                if a != b {
                    b.copy_from_slice(a);
                    self.view.slot_epoch[(first + k) as usize].store(epoch, Ordering::Release);
                    out.push((first + k) as u32);
                }
            }
            cur = buf;
        }
    }
}
