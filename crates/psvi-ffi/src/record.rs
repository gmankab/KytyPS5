//! The live trace recorder: N frames of the live intake stream written directly in the PSVI
//! trace format (`psvi-trace`), so the replay can be checked against the game.
//!
//! What is written:
//! - every intake event the pipeline was fed, in order (including the resync submits the
//!   observer synthesises), with the fields exactly as fed, so the replay feeds identical events;
//! - every guest page the pipeline read, as of the event that read it: each read is served
//!   with fresh host bytes ("now", exactly what the normal live path reads), and those bytes
//!   are kept in a per-event copy of the page (the first touch copies the whole page). At the
//!   end of the event each touched page is recorded: a page seen for the first time becomes a
//!   baseline page, a page that differs from its last recorded version a delta at that event;
//! - one frame per graphics submit (the title submits once per frame).
//!
//! Consistency, stated plainly:
//! - The live pipeline sees what it always sees (fresh bytes), so recording does not change
//!   the live result. (A first version served the whole event from the first page copy; a
//!   walk then mixed stale and fresh pages and hit ~5 decode errors per recording.)
//! - The replay sees, per page and event, the NEWEST bytes the live pipeline read in that
//!   event. It differs from live only where the same bytes were read twice in one event and
//!   changed in between (counted: `refreshed_reads`); a page copy is not atomic against a
//!   concurrent writer either (a torn page is recorded torn and replayed torn). Identity of the
//!   replay's op counts, register writes and segment hashes with live is therefore a real
//!   check, not true by construction.
//! - NOT GUARANTEED: that the bytes the live pipeline read are the state the GPU would see at
//!   release time: the scan lags the release by ~2 ms and game threads keep writing. Released
//!   command bytes are final by the title's protocol; bytes beyond the released range (a walk
//!   reading a REWIND not yet released) and tables a game thread rewrites after release are not.
//! - Pages the pipeline did not read are not in the trace; a later stage that reads more needs
//!   a new recording (or `psvi-trace add-pages` from another source).
//!
//! Recording costs copies, hashing and disk writes on the scan thread: recorded frames are not
//! timing frames. The frames right before and after a recording are logged with the normal
//! path for that.

use crate::memory::{LiveMemory, page_pieces};
use psvi_host::{IntakeEvent, MemError, PAGE_BYTES};
use psvi_trace::{EventRecord, FrameEntry, TraceWriter};
use std::collections::HashMap;
use std::path::PathBuf;

/// `trace.hdr` source kind of a live recording.
pub const SOURCE_LIVE: u32 = 2;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct RecStats {
    pub events: u64,
    pub pages: u64,
    pub deltas: u64,
    pub page_copies: u64,
    pub unreadable_pages: u64,
    /// Reads whose bytes changed since the page was first copied in the same event (the
    /// trace keeps the newest; an earlier read of those bytes in that event saw older ones).
    pub refreshed_reads: u64,
    /// Pages only partly readable (the rest recorded as zeros).
    pub partial_pages: u64,
}

pub struct Recorder {
    pub dir: PathBuf,
    writer: Option<TraceWriter>,
    /// Trace seq of the event being processed.
    cur: u64,
    /// The host's seq of that event (a live host ignores it; a trace host as the source of a
    /// re-recording needs it).
    host_seq: u64,
    /// Copies taken in the current event.
    event_pages: HashMap<u64, Box<[u8]>>,
    /// Hash of the last recorded version of each page.
    last: HashMap<u64, u64>,
    pub stats: RecStats,
    pub error: Option<String>,
    pub frames_wanted: usize,
    pub frames: Vec<FrameEntry>,
    frame_first: Option<u64>,
    /// Live frame number of each recorded frame.
    pub live_frame0: u64,
}

impl Recorder {
    pub fn create(dir: PathBuf, frames_wanted: usize, notes: &str) -> Result<Self, String> {
        let mut w = TraceWriter::create(&dir).map_err(|e| e.to_string())?;
        w.set_source_kind(SOURCE_LIVE);
        w.set_notes(notes);
        Ok(Self {
            dir,
            writer: Some(w),
            cur: 0,
            host_seq: 0,
            event_pages: HashMap::new(),
            last: HashMap::new(),
            stats: RecStats::default(),
            error: None,
            frames_wanted: frames_wanted.max(1),
            frames: Vec::new(),
            frame_first: None,
            live_frame0: 0,
        })
    }

    /// Appends the event as fed to the pipeline and makes it current; returns its trace seq
    /// (the caller feeds the pipeline the event with this seq).
    pub fn begin_event(&mut self, ev: &IntakeEvent, time_ns: u64) -> u64 {
        self.flush();
        self.host_seq = ev.seq;
        let Some(w) = self.writer.as_mut() else {
            return self.cur;
        };
        self.cur = w.add_event(EventRecord {
            kind: ev.kind,
            queue: ev.queue,
            flags: ev.flags,
            frame: ev.frame,
            source: ev.origin,
            addr: ev.addr,
            dwords: ev.dwords,
            aux: ev.aux,
            time_ns,
            payload: Vec::new(),
        });
        self.stats.events += 1;
        self.cur
    }

    /// The trace seq the next event will get.
    pub fn next_seq(&self) -> u64 {
        self.writer.as_ref().map_or(0, |w| w.num_events())
    }

    /// Starts a frame at the next event; closes the previous one. Returns the number of frames
    /// closed so far.
    pub fn frame_boundary(&mut self, live_frame: u64) -> usize {
        let next = self.next_seq();
        if let Some(first) = self.frame_first.take() {
            self.frames.push(FrameEntry {
                first_seq: first,
                end_seq: next,
                source_index: (live_frame.saturating_sub(1)) as u32,
                flags: 0,
            });
        } else {
            self.live_frame0 = live_frame;
        }
        if self.frames.len() < self.frames_wanted {
            self.frame_first = Some(next);
        }
        self.frames.len()
    }

    pub fn done(&self) -> bool {
        self.frames.len() >= self.frames_wanted || self.error.is_some()
    }

    fn fail(&mut self, e: String) {
        if self.error.is_none() {
            self.error = Some(e);
        }
    }

    /// Records the current event's page versions (the newest bytes the pipeline saw in it):
    /// a page seen for the first time becomes a baseline page, a changed one a delta.
    fn flush(&mut self) {
        let cur = self.cur;
        let pages: Vec<(u64, Box<[u8]>)> = self.event_pages.drain().collect();
        for (page, buf) in pages {
            let h = psvi_trace::format::hash(&buf);
            let r = match (self.writer.as_mut(), self.last.get(&page)) {
                (Some(w), None) => {
                    self.stats.pages += 1;
                    w.add_page(page, &buf)
                }
                (Some(w), Some(&old)) if old != h => {
                    self.stats.deltas += 1;
                    w.add_delta(page, cur, &buf)
                }
                _ => Ok(()),
            };
            if let Err(e) = r {
                self.fail(e.to_string());
            }
            self.last.insert(page, h);
        }
    }

    /// Serves a read with fresh host bytes ("now", as the normal live path sees them) and
    /// keeps them in the event's copy of the page; the first touch of a page in an event
    /// copies the whole page. (`_seq` is the pipeline's seq, the trace seq; the host is asked
    /// with the event's own.)
    pub fn read(
        &mut self,
        mem: &LiveMemory,
        _seq: u64,
        addr: u64,
        out: &mut [u8],
    ) -> Result<(), MemError> {
        if addr.checked_add(out.len() as u64).is_none() {
            return Err(MemError::Unmapped { addr });
        }
        for (page, off, at, n) in page_pieces(addr, out.len()) {
            let piece = &mut out[at..at + n];
            if let Err(e) = mem.host_page(self.host_seq, page + off as u64, piece) {
                self.stats.unreadable_pages += 1;
                return Err(e);
            }
            if let Some(b) = self.event_pages.get_mut(&page) {
                if b[off..off + n] != *piece {
                    self.stats.refreshed_reads += 1;
                    b[off..off + n].copy_from_slice(piece);
                }
            } else {
                let mut buf = vec![0u8; PAGE_BYTES as usize].into_boxed_slice();
                if mem.host_page(self.host_seq, page, &mut buf).is_ok() {
                    self.stats.page_copies += 1;
                    // The bytes served win over the page copy taken a moment later.
                    buf[off..off + n].copy_from_slice(piece);
                    self.event_pages.insert(page, buf);
                } else {
                    // Part of the page is unreadable: keep what was read, zeros elsewhere.
                    buf[off..off + n].copy_from_slice(piece);
                    self.stats.partial_pages += 1;
                    self.event_pages.insert(page, buf);
                }
            }
        }
        Ok(())
    }

    /// Writes the frame table and `trace.hdr`.
    pub fn finish(&mut self) -> Result<psvi_trace::WriteStats, String> {
        self.flush();
        let mut w = self.writer.take().ok_or("already finished")?;
        for f in &self.frames {
            w.add_frame(*f);
        }
        w.finish().map_err(|e| e.to_string())
    }
}
