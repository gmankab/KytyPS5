//! Call programs across runs: the modules the live renderer emitted for programs with
//! GPU-selected calls (linked per dispatch, never in the store), kept beside the store so the
//! next run has each one (module and binding facts) at its first sight instead of emitting it
//! again on the emission workers.
//!
//! The file is derived from the title's shaders: it lives next to the store, keyed by the
//! store's stamp (the translator that made the modules), and is never committed:
//! `callprogs-<stamp>-v<N>.bin`. Layout (little endian): `magic "PSVICPS1" | version u32 |
//! reserved u32 | stamp u64 | layout u64 | records`, a record being `length u32 | xxh3 u64 |
//! postcard encoding of a CallRecord`. Records are appended (one write each, no buffering: the
//! emulator usually exits without cleanup) as emissions finish; an interrupted append leaves a
//! damaged tail, which the next load cuts off (the records before it are kept). A header that
//! does not match (another stamp, version or record shape) makes the whole file ignored and
//! started anew.
//!
//! Nothing loaded is trusted blindly: a record whose checksum fails ends the file there, and a
//! record whose ids disagree or whose SPIR-V has no SPIR-V header is skipped. The consumer
//! checks the module id formula and runs its SPIR-V checks again before any op uses a module.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender};

use psvi_pipeline::bind_facts::BindFacts;
use psvi_pipeline::layout::ModuleFacts;
use serde::{Deserialize, Serialize};

use crate::translate::TranslateRequest;

/// Bump when the record's meaning changes (its shape is fingerprinted separately).
pub const VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"PSVICPS1";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
const RECORD_HEAD: usize = 4 + 8;
/// A record longer than this is damage, not a module.
const MAX_RECORD: usize = 64 << 20;
/// The file stops growing here.
pub const FILE_BUDGET: u64 = 2 << 30;
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// The side file for a store directory and stamp.
#[must_use]
pub fn path(dir: &Path, stamp: u64) -> PathBuf {
    dir.join(format!("callprogs-{stamp:016x}-v{VERSION}.bin"))
}

/// One emitted call-program module: its identity (the translate request: program key, stage
/// inputs, specialization, push window; plus the linked function code the id covers), the
/// SPIR-V and the facts the renderer and the pipeline layout need.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallRecord {
    pub request: TranslateRequest,
    pub function_code: Vec<u32>,
    pub facts: ModuleFacts,
    pub bind: BindFacts,
    pub spirv: Vec<u32>,
}

impl CallRecord {
    #[must_use]
    pub fn id(&self) -> u64 {
        self.request.module_id
    }

    /// The ids agree and the SPIR-V looks like SPIR-V.
    #[must_use]
    pub fn consistent(&self) -> bool {
        let id = self.request.module_id;
        id != 0
            && self.facts.module_id == id
            && self.bind.module_id == id
            && self.spirv.len() >= 5
            && self.spirv[0] == SPIRV_MAGIC
    }
}

/// Fingerprint of the record's shape (field names and order, as `Debug` spells them, with one
/// element in every nested list).
#[must_use]
pub fn layout_fingerprint() -> u64 {
    let bind = BindFacts {
        buffers: vec![Default::default()],
        images: vec![Default::default()],
        samplers: vec![Default::default()],
        rect: vec![(0, 0, false)],
        ..Default::default()
    };
    let r = CallRecord {
        request: TranslateRequest {
            module_id: 0,
            key: psvi_shader::ProgramKey {
                stage: 0,
                user_data_count: 0,
                hash: 0,
                static_state: Vec::new(),
            },
            code: Vec::new(),
            back_code: Vec::new(),
            input_info: Vec::new(),
            user_data: Vec::new(),
            user_data_base: 0,
            wave_size: 0,
            specialization: Vec::new(),
            window: (0, 0),
        },
        function_code: Vec::new(),
        facts: ModuleFacts {
            module_id: 0,
            shader_hash: 0,
            stage: psvi_pipeline::layout::Stage::Compute,
            wave_size: 0,
            descriptor_counts: Vec::new(),
            descriptor_mask: 0,
            info_flags: 0,
            mesh_task: false,
            vertex_fetch_components: Vec::new(),
            param_export_mask: 0,
            rect_parameter_count: 0,
            push_data_start_dword: 0,
            shader_data_dwords: 0,
        },
        bind,
        spirv: Vec::new(),
    };
    xxhash_rust::xxh3::xxh3_64(format!("{r:?}").as_bytes())
}

fn header(stamp: u64) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[16..24].copy_from_slice(&stamp.to_le_bytes());
    h[24..32].copy_from_slice(&layout_fingerprint().to_le_bytes());
    h
}

/// One encoded record (length, checksum, payload).
pub fn encode(r: &CallRecord) -> std::io::Result<Vec<u8>> {
    let b = postcard::to_allocvec(r).map_err(std::io::Error::other)?;
    if b.len() > MAX_RECORD {
        return Err(std::io::Error::other("record too large"));
    }
    let mut out = Vec::with_capacity(RECORD_HEAD + b.len());
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&b).to_le_bytes());
    out.extend_from_slice(&b);
    Ok(out)
}

/// What a side file held.
#[derive(Debug, Default)]
pub struct Loaded {
    /// Consistent records, one per module id, in file order.
    pub entries: Vec<CallRecord>,
    /// Records skipped as inconsistent.
    pub rejected: u64,
    /// Why the file (or its tail) was not used; `None` when it was read whole or is absent.
    pub warning: Option<String>,
    /// Bytes of the file that are valid (header and whole records): the writer cuts the file
    /// here before appending. 0: the file is absent or unusable and is started anew.
    pub valid_len: u64,
}

/// Reads a side file for `stamp`.
#[must_use]
pub fn read(path: &Path, stamp: u64) -> Loaded {
    let Ok(b) = std::fs::read(path) else {
        return Loaded::default();
    };
    let ignored = |why: &str| Loaded {
        warning: Some(format!(
            "call-program file {} ignored: {why}",
            path.display()
        )),
        ..Loaded::default()
    };
    if b.len() < HEADER || &b[..8] != MAGIC {
        return ignored("not a call-program file");
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or_default());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or_default());
    if u32_at(8) != VERSION || u64_at(16) != stamp {
        return ignored("version or store stamp differs");
    }
    if u64_at(24) != layout_fingerprint() {
        return ignored("record layout differs");
    }
    let mut out = Loaded {
        valid_len: HEADER as u64,
        ..Loaded::default()
    };
    let mut seen = HashSet::new();
    let mut o = HEADER;
    while o < b.len() {
        let damaged = |n: usize, why: &str| {
            format!(
                "call-program file {}: {why} at byte {o}; the {n} records before it are kept",
                path.display()
            )
        };
        if b.len() - o < RECORD_HEAD {
            out.warning = Some(damaged(out.entries.len(), "truncated record"));
            break;
        }
        let len = u32_at(o) as usize;
        let sum = u64_at(o + 4);
        let start = o + RECORD_HEAD;
        if len > MAX_RECORD || b.len() - start < len {
            out.warning = Some(damaged(out.entries.len(), "truncated record"));
            break;
        }
        let payload = &b[start..start + len];
        let rec = (xxhash_rust::xxh3::xxh3_64(payload) == sum)
            .then(|| postcard::from_bytes::<CallRecord>(payload).ok())
            .flatten();
        let Some(rec) = rec else {
            out.warning = Some(damaged(out.entries.len(), "damaged record"));
            break;
        };
        o = start + len;
        out.valid_len = o as u64;
        if !rec.consistent() {
            out.rejected += 1;
        } else if seen.insert(rec.id()) {
            out.entries.push(rec);
        }
    }
    out
}

/// Counters of the writer thread.
#[derive(Debug, Default)]
pub struct WriterStats {
    pub written: AtomicU64,
    pub write_errors: AtomicU64,
}

/// Appends records on its own thread (never on the frame path), one module id once.
pub struct Writer {
    tx: Option<Sender<CallRecord>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub stats: Arc<WriterStats>,
}

impl Writer {
    /// Opens `path` for appending after `loaded` (cut to its valid bytes; started anew with a
    /// header when it was absent or unusable). Ids in `loaded` are never written again.
    pub fn start(path: &Path, stamp: u64, loaded: &Loaded) -> std::io::Result<Self> {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        let mut size = loaded.valid_len;
        f.set_len(size)?;
        if size == 0 {
            f.write_all(&header(stamp))?;
            size = HEADER as u64;
        }
        use std::io::Seek;
        f.seek(std::io::SeekFrom::Start(size))?;
        let seen: HashSet<u64> = loaded.entries.iter().map(CallRecord::id).collect();
        let (tx, rx) = std::sync::mpsc::channel::<CallRecord>();
        let stats = Arc::new(WriterStats::default());
        let s = Arc::clone(&stats);
        let thread = std::thread::Builder::new()
            .name("psvi-callpersist".into())
            .spawn(move || run(f, size, seen, &rx, &s))?;
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
            stats,
        })
    }

    /// Queues a record for appending (dropped silently once the thread is gone).
    pub fn offer(&self, r: CallRecord) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(r);
        }
    }
}

fn run(
    mut f: std::fs::File,
    mut size: u64,
    mut seen: HashSet<u64>,
    rx: &Receiver<CallRecord>,
    s: &WriterStats,
) {
    while let Ok(r) = rx.recv() {
        if !r.consistent() || !seen.insert(r.id()) {
            continue;
        }
        let ok = encode(&r)
            .ok()
            .filter(|b| size + b.len() as u64 <= FILE_BUDGET)
            .is_some_and(|b| {
                // One write per record: an interrupted one is a damaged tail the next load cuts.
                let ok = f.write_all(&b).is_ok();
                if ok {
                    size += b.len() as u64;
                }
                ok
            });
        if ok {
            s.written.fetch_add(1, Relaxed);
        } else {
            s.write_errors.fetch_add(1, Relaxed);
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("psvi-callpersist-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    pub(crate) fn rec(id: u64) -> CallRecord {
        let mut bind = BindFacts {
            module_id: id,
            has_address_writes: id % 2 == 1,
            ..Default::default()
        };
        bind.descriptor_counts = vec![1; 58];
        CallRecord {
            request: TranslateRequest {
                module_id: id,
                key: psvi_shader::ProgramKey {
                    stage: 5,
                    user_data_count: 16,
                    hash: id ^ 0x55,
                    static_state: vec![1, 2, 3],
                },
                code: vec![7; 32],
                back_code: Vec::new(),
                input_info: vec![9; 40],
                user_data: vec![3; 16],
                user_data_base: 0,
                wave_size: 64,
                specialization: vec![4; 12],
                window: (2, 18),
            },
            function_code: vec![0xbf81_0000; 8],
            facts: ModuleFacts {
                module_id: id,
                shader_hash: id ^ 0x55,
                stage: psvi_pipeline::layout::Stage::Compute,
                wave_size: 64,
                descriptor_counts: vec![1; 58],
                descriptor_mask: 3,
                info_flags: 0,
                mesh_task: false,
                vertex_fetch_components: Vec::new(),
                param_export_mask: 0,
                rect_parameter_count: 0,
                push_data_start_dword: 2,
                shader_data_dwords: 4,
            },
            bind,
            spirv: vec![SPIRV_MAGIC, 0x0001_0600, 0, 100, 0, 1, 2, 3],
        }
    }

    fn write_all(p: &Path, stamp: u64, recs: &[CallRecord], prior: &Loaded) {
        let w = Writer::start(p, stamp, prior).unwrap();
        for r in recs {
            w.offer(r.clone());
        }
        drop(w);
    }

    #[test]
    fn round_trip_and_append_once() {
        let d = dir("rt");
        let p = path(&d, 7);
        write_all(&p, 7, &[rec(1), rec(2), rec(1)], &read(&p, 7));
        let l = read(&p, 7);
        assert!(l.warning.is_none(), "{:?}", l.warning);
        assert_eq!(l.entries, vec![rec(1), rec(2)]);
        // A second run appends only what is new.
        write_all(&p, 7, &[rec(2), rec(3)], &l);
        let l = read(&p, 7);
        assert_eq!(
            l.entries.iter().map(CallRecord::id).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert!(l.entries[0].bind.has_address_writes && !l.entries[1].bind.has_address_writes);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn stamp_mismatch_is_ignored_and_started_anew() {
        let d = dir("stamp");
        let p = path(&d, 7);
        write_all(&p, 7, &[rec(1)], &read(&p, 7));
        let l = read(&p, 8);
        assert!(l.entries.is_empty() && l.warning.is_some() && l.valid_len == 0);
        write_all(&p, 8, &[rec(2)], &l);
        let l = read(&p, 8);
        assert_eq!(l.entries, vec![rec(2)]);
        assert!(read(&p, 7).entries.is_empty());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn corrupt_tail_is_cut_and_bad_records_skipped() {
        let d = dir("tail");
        let p = path(&d, 7);
        let mut bad = rec(4);
        bad.bind.module_id = 5; // ids disagree: skipped, never trusted
        write_all(&p, 7, &[rec(1), rec(2)], &read(&p, 7));
        // The writer refuses inconsistent records; write one by hand.
        let mut b = std::fs::read(&p).unwrap();
        b.extend_from_slice(&encode(&bad).unwrap());
        let whole = b.len();
        // An interrupted append: half a record.
        b.extend_from_slice(&encode(&rec(3)).unwrap()[..20]);
        std::fs::write(&p, &b).unwrap();
        let l = read(&p, 7);
        assert_eq!(l.entries, vec![rec(1), rec(2)]);
        assert_eq!(l.rejected, 1);
        assert!(l.warning.is_some());
        assert_eq!(l.valid_len, whole as u64);
        // A flipped payload byte ends the file at that record.
        let mut c = b[..whole].to_vec();
        c[HEADER + RECORD_HEAD + 3] ^= 0xff;
        std::fs::write(&p, &c).unwrap();
        let l2 = read(&p, 7);
        assert!(l2.entries.is_empty() && l2.valid_len == HEADER as u64);
        // The next writer cuts the damaged tail before appending.
        std::fs::write(&p, &b).unwrap();
        write_all(&p, 7, &[rec(3)], &l);
        let l = read(&p, 7);
        assert!(l.warning.is_none(), "{:?}", l.warning);
        assert_eq!(l.entries, vec![rec(1), rec(2), rec(3)]);
        let _ = std::fs::remove_dir_all(d);
    }
}
