//! Guest-memory adapters for the scan: a KytyPS5 capture view, and a record / replay pair that
//! captures exactly the pages a scan reads per event so the scan can be timed without the
//! capture's decompression and delta lookups.

use crate::tables::IntMap;
use psvi_capture::{GuestMemory, MemError};
use psvi_pm4::walk::{CommandMemory, MemFault};
use std::cell::RefCell;
use std::sync::Arc;

/// A capture's guest memory as of one call (psvi-capture does not depend on psvi-pm4, so the
/// adapter lives here).
#[derive(Clone, Copy, Debug)]
pub struct CaptureMem<'a>(pub GuestMemory<'a>);

impl CommandMemory for CaptureMem<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        self.0.read_dwords(addr, out).map_err(|e| match e {
            MemError::Unmapped { addr } => MemFault { addr },
            MemError::Corrupt(_) => MemFault { addr },
        })
    }
}

const PAGE_DW: usize = 1024;
const PAGE: u64 = 4096;

type Page = Arc<[u32]>;

/// Page versions by event: for each page, (first event, contents) with contents changing from
/// one entry to the next.
#[derive(Default)]
pub struct PageStore {
    /// Per page: (first event, index into `all`).
    pages: IntMap<u64, Vec<(u64, u32)>>,
    all: Vec<Page>,
    bytes: usize,
}

impl PageStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Distinct page versions held, and their bytes.
    pub fn stats(&self) -> (usize, usize) {
        (self.pages.values().map(|v| v.len()).sum(), self.bytes)
    }

    /// Index (into `all`) of the version of `page` current at `event`, and the event range
    /// [from, until) for which it stays current.
    fn version(&self, page: u64, event: u64) -> Option<(u32, u64, u64)> {
        let v = self.pages.get(&page)?;
        let i = v.partition_point(|(e, _)| *e <= event);
        let (from, idx) = *v.get(i.checked_sub(1)?)?;
        let until = v.get(i).map_or(u64::MAX, |(e, _)| *e);
        Some((idx, from, until))
    }

    fn record(&mut self, page: u64, event: u64, data: &[u32]) -> Page {
        let v = self.pages.entry(page).or_default();
        if let Some(&(_, last)) = v.last()
            && *self.all[last as usize] == *data
        {
            return self.all[last as usize].clone();
        }
        let p: Page = Arc::from(data);
        self.bytes += data.len() * 4;
        v.push((event, self.all.len() as u32));
        self.all.push(p.clone());
        p
    }
}

fn copy_pages(
    addr: u64,
    out: &mut [u32],
    mut page_of: impl FnMut(u64) -> Result<Page, MemFault>,
) -> Result<(), MemFault> {
    if addr % 4 != 0 {
        return Err(MemFault { addr });
    }
    let mut done = 0usize;
    while done < out.len() {
        let a = addr.checked_add(done as u64 * 4).ok_or(MemFault { addr })?;
        let page = a & !(PAGE - 1);
        let off = ((a - page) / 4) as usize;
        let n = (PAGE_DW - off).min(out.len() - done);
        let p = page_of(page)?;
        out[done..done + n].copy_from_slice(&p[off..off + n]);
        done += n;
    }
    Ok(())
}

/// Reads through to `inner` and records every page read into a [`PageStore`] under `event`.
pub struct Recorder<'s, M: CommandMemory> {
    pub inner: M,
    pub event: u64,
    store: &'s RefCell<PageStore>,
    /// Pages already fetched for this event.
    seen: RefCell<IntMap<u64, Page>>,
    scratch: RefCell<Vec<u32>>,
}

impl<'s, M: CommandMemory> Recorder<'s, M> {
    pub fn new(inner: M, event: u64, store: &'s RefCell<PageStore>) -> Self {
        Self {
            inner,
            event,
            store,
            seen: RefCell::default(),
            scratch: RefCell::new(vec![0; PAGE_DW]),
        }
    }
}

impl<M: CommandMemory> CommandMemory for Recorder<'_, M> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        let whole = copy_pages(addr, out, |page| {
            if let Some(p) = self.seen.borrow().get(&page) {
                return Ok(p.clone());
            }
            let mut buf = self.scratch.borrow_mut();
            self.inner.read_dwords(page, &mut buf)?;
            let p = self.store.borrow_mut().record(page, self.event, &buf);
            self.seen.borrow_mut().insert(page, p.clone());
            Ok(p)
        });
        // A page that is only partly mapped: fall back to the exact read (not recorded).
        whole.or_else(|_| self.inner.read_dwords(addr, out))
    }
}

/// Serves reads from a [`PageStore`] as of `event` (with a one-page lookup cache).
pub struct Replay<'s> {
    pub store: &'s PageStore,
    pub event: u64,
    last: std::cell::Cell<(u64, u32)>,
}

impl<'s> Replay<'s> {
    pub fn new(store: &'s PageStore, event: u64) -> Self {
        Self {
            store,
            event,
            last: std::cell::Cell::new((u64::MAX, 0)),
        }
    }
}

impl CommandMemory for Replay<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        if addr % 4 != 0 {
            return Err(MemFault { addr });
        }
        let mut done = 0usize;
        while done < out.len() {
            let a = addr.checked_add(done as u64 * 4).ok_or(MemFault { addr })?;
            let page = a & !(PAGE - 1);
            let off = ((a - page) / 4) as usize;
            let n = (PAGE_DW - off).min(out.len() - done);
            let (cached, ci) = self.last.get();
            let idx = if cached == page {
                ci
            } else {
                let (i, _, _) = self
                    .store
                    .version(page, self.event)
                    .ok_or(MemFault { addr: page })?;
                self.last.set((page, i));
                i
            };
            let p = &self.store.all[idx as usize];
            out[done..done + n].copy_from_slice(&p[off..off + n]);
            done += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_pm4::walk::FlatMemory;

    #[test]
    fn record_then_replay_returns_the_same_bytes() {
        let mut m = FlatMemory {
            base: 0x10000,
            dw: (0..4096u32).collect(),
        };
        let store = RefCell::new(PageStore::new());
        let mut a = vec![0u32; 1500];
        Recorder::new(&m, 1, &store)
            .read_dwords(0x10000 + 4 * 100, &mut a)
            .unwrap();
        m.dw[200] = 0xdead;
        let mut b = vec![0u32; 1500];
        Recorder::new(&m, 5, &store)
            .read_dwords(0x10000 + 4 * 100, &mut b)
            .unwrap();
        let store = store.into_inner();
        let mut x = vec![0u32; 1500];
        Replay::new(&store, 3)
            .read_dwords(0x10000 + 4 * 100, &mut x)
            .unwrap();
        assert_eq!(x, a);
        Replay::new(&store, 5)
            .read_dwords(0x10000 + 4 * 100, &mut x)
            .unwrap();
        assert_eq!(x, b);
        assert!(Replay::new(&store, 0).read_dwords(0x10000, &mut x).is_err());
        assert_eq!(store.stats().0, 3); // two pages at event 1, one changed page at event 5
    }
}
