//! Pipelines across runs: the driver pipeline cache file, the list of pipelines a run asked
//! for, and the prewarm that compiles that list in the background at the next start.
//!
//! Both files are derived from the title's shaders: they live next to the store, keyed by the
//! store's stamp (the translator that made the modules), and are never committed:
//! `pipecache-<stamp>-v<N>.bin` is the driver's `VkPipelineCache` blob (its own header rejects
//! another device or driver) and `pipelines-<stamp>-v<N>.bin` the list. Layout of the list
//! (little endian): `magic "PSVIPLS1" | version u32 | reserved u32 | stamp u64 | layout u64 |
//! records` where a record is `length u32 | xxh3 u64 | postcard encoding of a PipelineRequest`
//! (without translate inputs). Records are appended as a run asks for new pipelines; `layout`
//! fingerprints the request's shape, so a changed pipeline key never decodes into the wrong
//! fields. A header that does not match makes the whole file ignored with one warning; a
//! damaged record ends the list there with one warning (the records before it are kept). Either
//! way the file is rewritten from what was kept before the next append.
//!
//! Only what a later run can rebuild without the frame is listed: requests whose modules are all
//! in the store ([`Persisted::rebuildable`]); call-program modules emitted live are not.
//!
//! The prewarm never competes with frames for the compile workers: its requests are
//! [`Priority::Predicted`] (every frame request goes first, and a frame request for a pipeline
//! the prewarm queued moves that same compile forward), at most a few are outstanding at once
//! (the other workers stay free for frames), and a new one is only queued while no frame request
//! waits in the queue.

use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::service::{Compiler, Handle, Outcome, Priority, Service};
use crate::store::PipelineRequest;

/// Bump when the list layout changes (the request's shape is fingerprinted separately).
pub const LIST_VERSION: u32 = 1;
/// Bump when the way pipelines are created changes enough that old driver blobs are dead weight.
pub const DRIVER_CACHE_VERSION: u32 = 1;
/// Largest driver cache file loaded or written.
pub const DRIVER_CACHE_BUDGET: u64 = 1 << 30;
const MAGIC: &[u8; 8] = b"PSVIPLS1";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
const RECORD_HEAD: usize = 4 + 8;
/// A record longer than this is damage, not a request.
const MAX_RECORD: usize = 1 << 20;

/// The list file for a store directory and stamp.
#[must_use]
pub fn list_path(dir: &Path, stamp: u64) -> PathBuf {
    dir.join(format!("pipelines-{stamp:016x}-v{LIST_VERSION}.bin"))
}

/// The driver cache file for a store directory and stamp.
#[must_use]
pub fn driver_cache_path(dir: &Path, stamp: u64) -> PathBuf {
    dir.join(format!(
        "pipecache-{stamp:016x}-v{DRIVER_CACHE_VERSION}.bin"
    ))
}

/// Fingerprint of the recorded request's shape (field names, order and array lengths of the
/// pipeline key, as its `Debug` spells them).
#[must_use]
pub fn layout_fingerprint() -> u64 {
    let g = PipelineRequest::Graphics {
        key: Box::default(),
        rect: vec![psvi_pipeline::rect_list::RectListParameter {
            input_location: 0,
            output_location: 0,
            flat: false,
        }],
        translate: Vec::new(),
    };
    let c = PipelineRequest::Compute {
        module_id: 0,
        translate: None,
    };
    xxhash_rust::xxh3::xxh3_64(format!("{g:?}|{c:?}").as_bytes())
}

/// `req` without translate inputs (what a later run asks for).
#[must_use]
pub fn stripped(req: &PipelineRequest) -> PipelineRequest {
    match req {
        PipelineRequest::Compute { module_id, .. } => PipelineRequest::Compute {
            module_id: *module_id,
            translate: None,
        },
        PipelineRequest::Graphics { key, rect, .. } => PipelineRequest::Graphics {
            key: key.clone(),
            rect: rect.clone(),
            translate: Vec::new(),
        },
    }
}

fn has_translate(req: &PipelineRequest) -> bool {
    match req {
        PipelineRequest::Compute { translate, .. } => translate.is_some(),
        PipelineRequest::Graphics { translate, .. } => !translate.is_empty(),
    }
}

fn header(stamp: u64) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&LIST_VERSION.to_le_bytes());
    h[16..24].copy_from_slice(&stamp.to_le_bytes());
    h[24..32].copy_from_slice(&layout_fingerprint().to_le_bytes());
    h
}

/// One encoded record (length, checksum, payload) of a request without translate inputs.
fn record(req: &PipelineRequest) -> std::io::Result<Vec<u8>> {
    let b = postcard::to_allocvec(&stripped(req)).map_err(std::io::Error::other)?;
    let mut out = Vec::with_capacity(RECORD_HEAD + b.len());
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&b).to_le_bytes());
    out.extend_from_slice(&b);
    Ok(out)
}

/// The de-duplication key of a request (its stripped encoding's hash).
fn dedup_key(req: &PipelineRequest) -> Option<u64> {
    postcard::to_allocvec(&stripped(req))
        .ok()
        .map(|b| xxhash_rust::xxh3::xxh3_64(&b))
}

/// What a list file held.
#[derive(Debug, Default)]
pub struct Loaded {
    /// The requests, de-duplicated, in file order.
    pub entries: Vec<PipelineRequest>,
    /// Why the file (or its tail) was not used; `None` when it was read whole or is absent.
    pub warning: Option<String>,
    /// The file must be rewritten from `entries` before the next append (absent, stale or
    /// damaged).
    pub rewrite: bool,
}

/// Reads a list file for `stamp`.
#[must_use]
pub fn read_list(path: &Path, stamp: u64) -> Loaded {
    let Ok(b) = std::fs::read(path) else {
        return Loaded {
            rewrite: true,
            ..Loaded::default()
        };
    };
    let ignored = |why: &str| Loaded {
        entries: Vec::new(),
        warning: Some(format!("pipeline list {} ignored: {why}", path.display())),
        rewrite: true,
    };
    if b.len() < HEADER || &b[..8] != MAGIC {
        return ignored("not a pipeline list");
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or_default());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or_default());
    if u32_at(8) != LIST_VERSION || u64_at(16) != stamp {
        return ignored("list version or store stamp differs");
    }
    if u64_at(24) != layout_fingerprint() {
        return ignored("pipeline key layout differs");
    }
    let mut out = Loaded::default();
    let mut seen = HashSet::new();
    let mut o = HEADER;
    while o < b.len() {
        let damaged = |n: usize, why: &str| {
            format!(
                "pipeline list {}: {why} at byte {o}; the {n} records before it are kept",
                path.display()
            )
        };
        if b.len() - o < RECORD_HEAD {
            out.warning = Some(damaged(out.entries.len(), "truncated record"));
            out.rewrite = true;
            break;
        }
        let len = u32_at(o) as usize;
        let sum = u64_at(o + 4);
        let start = o + RECORD_HEAD;
        if len > MAX_RECORD || b.len() - start < len {
            out.warning = Some(damaged(out.entries.len(), "truncated record"));
            out.rewrite = true;
            break;
        }
        let payload = &b[start..start + len];
        let req = (xxhash_rust::xxh3::xxh3_64(payload) == sum)
            .then(|| postcard::from_bytes::<PipelineRequest>(payload).ok())
            .flatten()
            .filter(|r| !has_translate(r));
        let Some(req) = req else {
            out.warning = Some(damaged(out.entries.len(), "damaged record"));
            out.rewrite = true;
            break;
        };
        if seen.insert(sum) {
            out.entries.push(req);
        }
        o = start + len;
    }
    out
}

/// Writes a list file (temp file + rename).
pub fn write_list(path: &Path, stamp: u64, entries: &[PipelineRequest]) -> std::io::Result<()> {
    let mut out = header(stamp).to_vec();
    for e in entries {
        out.extend_from_slice(&record(e)?);
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)
}

/// What the persistence thread needs from the compiler.
pub trait Persisted: Compiler<Request = PipelineRequest> {
    /// Whether a later run can build `req` from what it carries (every module in the store).
    fn rebuildable(&self, req: &PipelineRequest) -> bool;
    /// Writes the driver cache file, if there is one; bytes written.
    fn persist_driver_cache(&self) -> Result<u64, String>;
}

/// Settings of [`Persist`].
#[derive(Clone, Debug, Default)]
pub struct PersistConfig {
    /// The list file (`None`: neither recorded nor prewarmed).
    pub list: Option<PathBuf>,
    pub stamp: u64,
    /// Append the run's new requests to the list.
    pub record: bool,
    /// Prewarm the listed requests, at most this many outstanding at once (`None`: off).
    pub prewarm: Option<usize>,
    /// Save the driver cache when compiles are quiet, periodically while busy, and at the end.
    pub save_driver_cache: bool,
}

/// Counters (cumulative).
#[derive(Debug, Default)]
pub struct PersistStats {
    /// Requests read from the list, and the ones queued for prewarm (rebuildable).
    pub listed: AtomicU64,
    pub prewarm_queued: AtomicU64,
    /// Prewarm requests handed to the service / finished (built or not) / built.
    pub prewarm_started: AtomicU64,
    pub prewarm_done: AtomicU64,
    pub prewarm_ready: AtomicU64,
    /// New requests appended to the list, and failed appends.
    pub recorded: AtomicU64,
    pub record_errors: AtomicU64,
    /// Driver cache saves, bytes of the last one, failed saves.
    pub cache_saves: AtomicU64,
    pub cache_saved_bytes: AtomicU64,
    pub cache_save_errors: AtomicU64,
}

/// When the driver cache is saved: compiles were quiet for [`QUIET`] and the last save is
/// [`MIN_GAP`] old, or the last save is [`BUSY_GAP`] old while compiles go on (the emulator
/// usually exits without a clean shutdown, so these saves are what persists).
pub const QUIET: Duration = Duration::from_secs(5);
pub const MIN_GAP: Duration = Duration::from_secs(30);
pub const BUSY_GAP: Duration = Duration::from_secs(120);

/// Whether a save is due: `unsaved` compiles since the last save, the last one `since_compile`
/// ago, the last save `since_save` ago.
#[must_use]
pub fn save_due(unsaved: u64, since_compile: Duration, since_save: Duration) -> bool {
    unsaved > 0 && ((since_compile >= QUIET && since_save >= MIN_GAP) || since_save >= BUSY_GAP)
}

/// The persistence thread: records new requests into the list, prewarms the listed ones and
/// saves the driver cache, all off the render thread. [`Persist::finish`] (or dropping it)
/// writes what is pending, saves the cache and joins.
pub struct Persist {
    tx: Mutex<Option<Sender<PipelineRequest>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub stats: Arc<PersistStats>,
}

/// What [`Persist::start`] found.
#[derive(Debug, Default)]
pub struct StartInfo {
    /// Requests in the list file, and the ones queued for prewarm.
    pub listed: usize,
    pub prewarm: usize,
    /// Why the list (or its tail) was ignored.
    pub warning: Option<String>,
}

type LogFn = Box<dyn Fn(&str) + Send>;

impl Persist {
    /// Reads the list (on this thread: one file read) and starts the thread. `log` gets the
    /// thread's notable events (prewarm finished, first failed append or save).
    pub fn start<C: Persisted>(
        service: Arc<Service<C>>,
        cfg: PersistConfig,
        log: LogFn,
    ) -> std::io::Result<(Self, StartInfo)> {
        let loaded = match &cfg.list {
            Some(p) if cfg.record || cfg.prewarm.is_some() => read_list(p, cfg.stamp),
            _ => Loaded::default(),
        };
        let stats = Arc::new(PersistStats::default());
        let prewarm: VecDeque<PipelineRequest> = match cfg.prewarm {
            Some(_) => loaded
                .entries
                .iter()
                .filter(|r| service.compiler().rebuildable(r))
                .cloned()
                .collect(),
            None => VecDeque::new(),
        };
        let info = StartInfo {
            listed: loaded.entries.len(),
            prewarm: prewarm.len(),
            warning: loaded.warning.clone(),
        };
        stats.listed.store(info.listed as u64, Relaxed);
        stats.prewarm_queued.store(info.prewarm as u64, Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        let st = Arc::clone(&stats);
        let thread = std::thread::Builder::new()
            .name("psvi-pipeline-persist".into())
            .spawn(move || {
                let mut w = Worker {
                    service,
                    cfg,
                    stats: st,
                    log,
                    seen: loaded.entries.iter().filter_map(dedup_key).collect(),
                    kept: loaded.entries,
                    rewrite: loaded.rewrite,
                    out: None,
                    prewarm,
                    in_flight: Vec::new(),
                    prewarm_t0: Instant::now(),
                    logged: 0,
                };
                w.run(&rx);
            })?;
        Ok((
            Self {
                tx: Mutex::new(Some(tx)),
                thread: Some(thread),
                stats,
            },
            info,
        ))
    }

    /// Offers a request the run made (never blocks; the thread filters and de-duplicates).
    pub fn record(&self, req: &PipelineRequest) {
        if let Ok(g) = self.tx.lock()
            && let Some(tx) = g.as_ref()
        {
            let _ = tx.send(req.clone());
        }
    }

    /// Writes pending records, saves the driver cache (when configured) and joins the thread.
    pub fn finish(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Persist {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Worker<C: Persisted> {
    service: Arc<Service<C>>,
    cfg: PersistConfig,
    stats: Arc<PersistStats>,
    log: LogFn,
    /// Dedup keys of everything in the list (file and appended).
    seen: HashSet<u64>,
    /// The valid records read, written again when the file is rewritten.
    kept: Vec<PipelineRequest>,
    rewrite: bool,
    out: Option<std::io::BufWriter<std::fs::File>>,
    prewarm: VecDeque<PipelineRequest>,
    in_flight: Vec<Handle<C::Output>>,
    prewarm_t0: Instant,
    /// Events logged once (bits): 1 append failed, 2 save failed, 4 prewarm finished.
    logged: u8,
}

impl<C: Persisted> Worker<C> {
    /// Poll interval while the prewarm runs, and otherwise.
    const BUSY_TICK: Duration = Duration::from_millis(5);
    const IDLE_TICK: Duration = Duration::from_millis(250);

    fn run(&mut self, rx: &Receiver<PipelineRequest>) {
        // Every compile of the service counts (the thread may start after the first ones).
        let (mut compiled, mut saved_at) = (0, 0);
        let mut last_compile = Instant::now();
        let mut last_save = Instant::now();
        loop {
            let busy = !self.prewarm.is_empty() || !self.in_flight.is_empty();
            let tick = if busy {
                Self::BUSY_TICK
            } else {
                Self::IDLE_TICK
            };
            let open = match rx.recv_timeout(tick) {
                Ok(r) => {
                    self.offer(&r);
                    while let Ok(r) = rx.try_recv() {
                        self.offer(&r);
                    }
                    self.flush();
                    true
                }
                Err(RecvTimeoutError::Timeout) => true,
                Err(RecvTimeoutError::Disconnected) => false,
            };
            if open {
                self.feed();
            }
            let now = self.compiled();
            if now != compiled {
                compiled = now;
                last_compile = Instant::now();
            }
            let due = save_due(
                compiled - saved_at,
                last_compile.elapsed(),
                last_save.elapsed(),
            );
            if self.cfg.save_driver_cache && (due || (!open && compiled != saved_at)) {
                self.save();
                saved_at = compiled;
                last_save = Instant::now();
            }
            if !open {
                self.flush();
                return;
            }
        }
    }

    fn compiled(&self) -> u64 {
        let s = self.service.stats();
        s.compiled + s.fast_compiled + s.upgrades
    }

    /// Appends `req` when it is new and rebuildable.
    fn offer(&mut self, req: &PipelineRequest) {
        if !self.cfg.record || self.cfg.list.is_none() {
            return;
        }
        if !self.service.compiler().rebuildable(req) {
            return;
        }
        let Some(k) = dedup_key(req) else { return };
        if !self.seen.insert(k) {
            return;
        }
        let r = self.append(req);
        match r {
            Ok(()) => {
                self.stats.recorded.fetch_add(1, Relaxed);
            }
            Err(e) => {
                self.stats.record_errors.fetch_add(1, Relaxed);
                self.once(1, &format!("pipeline list append failed: {e}"));
            }
        }
    }

    fn append(&mut self, req: &PipelineRequest) -> std::io::Result<()> {
        let Some(path) = self.cfg.list.clone() else {
            return Ok(());
        };
        if self.out.is_none() {
            if self.rewrite {
                write_list(&path, self.cfg.stamp, &self.kept)?;
                self.rewrite = false;
                self.kept = Vec::new();
            }
            let f = std::fs::OpenOptions::new().append(true).open(&path)?;
            self.out = Some(std::io::BufWriter::new(f));
        }
        let b = record(req)?;
        match self.out.as_mut() {
            Some(w) => w.write_all(&b),
            None => Ok(()),
        }
    }

    fn flush(&mut self) {
        if let Some(w) = self.out.as_mut()
            && let Err(e) = w.flush()
        {
            self.stats.record_errors.fetch_add(1, Relaxed);
            self.once(1, &format!("pipeline list write failed: {e}"));
        }
    }

    /// Hands prewarm requests to the service while fewer than the limit are outstanding and no
    /// frame request waits.
    fn feed(&mut self) {
        let Some(limit) = self.cfg.prewarm else {
            return;
        };
        let before = self.in_flight.len();
        let stats = Arc::clone(&self.stats);
        self.in_flight.retain(|h| match h.try_get() {
            Some(o) => {
                stats.prewarm_done.fetch_add(1, Relaxed);
                if matches!(o, Outcome::Ready(_)) {
                    stats.prewarm_ready.fetch_add(1, Relaxed);
                }
                false
            }
            None => true,
        });
        while self.in_flight.len() < limit.max(1)
            && self.service.waiting_at_least(Priority::Registered) == 0
        {
            let Some(r) = self.prewarm.pop_front() else {
                break;
            };
            self.in_flight
                .push(self.service.request(r, Priority::Predicted));
            self.stats.prewarm_started.fetch_add(1, Relaxed);
        }
        if before > 0 && self.in_flight.is_empty() && self.prewarm.is_empty() {
            let s = &self.stats;
            let line = format!(
                "pipeline prewarm finished: {} of {} built in {:.1} s",
                s.prewarm_ready.load(Relaxed),
                s.prewarm_done.load(Relaxed),
                self.prewarm_t0.elapsed().as_secs_f64()
            );
            self.once(4, &line);
        }
    }

    fn save(&mut self) {
        match self.service.compiler().persist_driver_cache() {
            Ok(n) => {
                self.stats.cache_saves.fetch_add(1, Relaxed);
                self.stats.cache_saved_bytes.store(n, Relaxed);
            }
            Err(e) => {
                self.stats.cache_save_errors.fetch_add(1, Relaxed);
                self.once(2, &format!("driver pipeline cache save failed: {e}"));
            }
        }
    }

    fn once(&mut self, bit: u8, line: &str) {
        if self.logged & bit == 0 {
            self.logged |= bit;
            (self.log)(line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::{BuildMode, SafeLaneReason, ServiceConfig};
    use psvi_pipeline::key::GraphicsPipelineKey;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("psvi-persist-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn compute(id: u64) -> PipelineRequest {
        PipelineRequest::Compute {
            module_id: id,
            translate: None,
        }
    }

    fn graphics(vs: u64, ps: u64, topology: i32) -> PipelineRequest {
        let mut key = GraphicsPipelineKey::default();
        key.stage_ids[0] = vs;
        key.stage_ids[3] = ps;
        key.static_params.topology = topology;
        PipelineRequest::Graphics {
            key: Box::new(key),
            rect: Vec::new(),
            translate: Vec::new(),
        }
    }

    fn translate(id: u64) -> Arc<crate::translate::TranslateRequest> {
        Arc::new(crate::translate::TranslateRequest {
            module_id: id,
            key: psvi_shader::ProgramKey {
                stage: 3,
                user_data_count: 0,
                hash: id,
                static_state: Vec::new(),
            },
            code: vec![1, 2, 3],
            back_code: Vec::new(),
            input_info: Vec::new(),
            user_data: Vec::new(),
            user_data_base: 0,
            wave_size: 64,
            specialization: Vec::new(),
            window: (0, 0),
        })
    }

    #[test]
    fn list_round_trip_and_append() {
        let d = dir("roundtrip");
        let p = list_path(&d, 0x1234);
        assert!(p.ends_with("pipelines-0000000000001234-v1.bin"));
        assert!(driver_cache_path(&d, 0x1234).ends_with("pipecache-0000000000001234-v1.bin"));
        let fresh = read_list(&p, 0x1234);
        assert!(fresh.entries.is_empty() && fresh.warning.is_none() && fresh.rewrite);
        let reqs = vec![compute(7), graphics(1, 2, 4), compute(9)];
        write_list(&p, 0x1234, &reqs).unwrap();
        let l = read_list(&p, 0x1234);
        assert_eq!(l.entries, reqs);
        assert!(l.warning.is_none() && !l.rewrite);
        // Appended records (and a duplicate) read back once each.
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&record(&graphics(1, 2, 5)).unwrap()).unwrap();
        f.write_all(&record(&compute(7)).unwrap()).unwrap();
        drop(f);
        let l = read_list(&p, 0x1234);
        assert_eq!(l.entries.len(), 4);
        assert_eq!(l.entries[3], graphics(1, 2, 5));
        // Translate inputs are never written.
        let with = PipelineRequest::Compute {
            module_id: 11,
            translate: Some(translate(11)),
        };
        write_list(&p, 0x1234, &[with]).unwrap();
        assert_eq!(read_list(&p, 0x1234).entries, vec![compute(11)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn stale_or_damaged_lists_are_rejected() {
        let d = dir("stale");
        let p = list_path(&d, 1);
        let reqs = vec![compute(1), compute(2), compute(3)];
        write_list(&p, 1, &reqs).unwrap();
        let good = std::fs::read(&p).unwrap();
        // Another store stamp: ignored whole.
        let l = read_list(&p, 2);
        assert!(l.entries.is_empty() && l.rewrite);
        assert!(l.warning.unwrap().contains("stamp"));
        // Another version, another key layout, not a list.
        for (at, what) in [(8, "version"), (24, "layout"), (0, "not a pipeline list")] {
            let mut b = good.clone();
            b[at] ^= 0xff;
            std::fs::write(&p, &b).unwrap();
            let l = read_list(&p, 1);
            assert!(l.entries.is_empty() && l.rewrite, "{what}");
            assert!(l.warning.unwrap().contains(what), "{what}");
        }
        std::fs::write(&p, &good[..10]).unwrap();
        assert!(read_list(&p, 1).entries.is_empty());
        // A damaged payload in the second record: the first is kept.
        let rec = record(&compute(1)).unwrap().len();
        let mut b = good.clone();
        b[HEADER + rec + RECORD_HEAD] ^= 0x55;
        std::fs::write(&p, &b).unwrap();
        let l = read_list(&p, 1);
        assert_eq!(l.entries, vec![compute(1)]);
        assert!(l.rewrite && l.warning.unwrap().contains("damaged record"));
        // A truncated tail (a write cut short): the whole records before it are kept.
        std::fs::write(&p, &good[..good.len() - 3]).unwrap();
        let l = read_list(&p, 1);
        assert_eq!(l.entries, vec![compute(1), compute(2)]);
        assert!(l.rewrite && l.warning.unwrap().contains("truncated"));
        // A length beyond the file.
        let mut b = good;
        b[HEADER..HEADER + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        assert!(read_list(&p, 1).entries.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn save_policy() {
        let s = Duration::from_secs;
        assert!(!save_due(0, s(100), s(1000)), "nothing new");
        assert!(save_due(1, s(5), s(30)), "quiet, last save old enough");
        assert!(!save_due(1, s(4), s(30)), "still compiling");
        assert!(!save_due(1, s(10), s(29)), "saved recently");
        assert!(save_due(1, s(0), s(120)), "busy for long: save anyway");
    }

    /// A compiler over a fake store: modules below 100 are in it.
    #[derive(Default)]
    struct Fake {
        delay_ms: u64,
        order: Mutex<Vec<PipelineRequest>>,
        running: AtomicU64,
        max_running: AtomicU64,
        saves: AtomicU64,
    }

    impl Compiler for Arc<Fake> {
        type Request = PipelineRequest;
        type Output = ();
        fn compile(&self, r: &PipelineRequest, _: BuildMode) -> Result<(), SafeLaneReason> {
            let n = self.running.fetch_add(1, Relaxed) + 1;
            self.max_running.fetch_max(n, Relaxed);
            self.order.lock().unwrap().push(r.clone());
            std::thread::sleep(Duration::from_millis(self.delay_ms));
            self.running.fetch_sub(1, Relaxed);
            Ok(())
        }
    }

    impl Persisted for Arc<Fake> {
        fn rebuildable(&self, r: &PipelineRequest) -> bool {
            match r {
                PipelineRequest::Compute { module_id, .. } => *module_id < 100,
                PipelineRequest::Graphics { key, .. } => key.stage_ids.iter().all(|&i| i < 100),
            }
        }
        fn persist_driver_cache(&self) -> Result<u64, String> {
            self.saves.fetch_add(1, Relaxed);
            Ok(42)
        }
    }

    fn cfg(p: &Path, prewarm: Option<usize>) -> PersistConfig {
        PersistConfig {
            list: Some(p.to_path_buf()),
            stamp: 5,
            record: true,
            prewarm,
            save_driver_cache: true,
        }
    }

    #[test]
    fn records_new_rebuildable_requests_once() {
        let d = dir("record");
        let p = list_path(&d, 5);
        write_list(&p, 5, &[compute(1)]).unwrap();
        let f = Arc::new(Fake::default());
        let svc = Arc::new(Service::new(Arc::clone(&f), ServiceConfig::default()));
        let (ps, info) = Persist::start(Arc::clone(&svc), cfg(&p, None), Box::new(|_| {})).unwrap();
        assert_eq!((info.listed, info.prewarm), (1, 0));
        for r in [
            compute(1), // already listed
            compute(2),
            compute(2),   // a duplicate
            compute(200), // not in the store
            graphics(3, 4, 1),
            graphics(3, 400, 1), // a stage not in the store
            PipelineRequest::Compute {
                module_id: 6,
                translate: Some(translate(6)), // in the store: listed without the inputs
            },
            PipelineRequest::Compute {
                module_id: 300,
                translate: Some(translate(300)), // emitted live: not listed
            },
        ] {
            ps.record(&r);
        }
        let _ = svc.request(compute(2), Priority::NeededNow).wait();
        let stats = Arc::clone(&ps.stats);
        ps.finish();
        assert_eq!(stats.recorded.load(Relaxed), 3);
        assert_eq!(stats.record_errors.load(Relaxed), 0);
        let l = read_list(&p, 5);
        assert!(l.warning.is_none());
        assert_eq!(
            l.entries,
            vec![compute(1), compute(2), graphics(3, 4, 1), compute(6)]
        );
        // The compile since the start was saved at the end.
        assert_eq!(f.saves.load(Relaxed), 1);
        assert_eq!(stats.cache_saved_bytes.load(Relaxed), 42);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_damaged_list_is_rewritten_before_appending() {
        let d = dir("rewrite");
        let p = list_path(&d, 5);
        write_list(&p, 5, &[compute(1), compute(2)]).unwrap();
        let mut b = std::fs::read(&p).unwrap();
        b.truncate(b.len() - 1);
        std::fs::write(&p, &b).unwrap();
        let f = Arc::new(Fake::default());
        let svc = Arc::new(Service::new(Arc::clone(&f), ServiceConfig::default()));
        let (ps, info) = Persist::start(svc, cfg(&p, None), Box::new(|_| {})).unwrap();
        assert!(info.warning.is_some());
        ps.record(&compute(3));
        ps.finish();
        let l = read_list(&p, 5);
        assert!(l.warning.is_none(), "{:?}", l.warning);
        assert_eq!(l.entries, vec![compute(1), compute(3)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn prewarm_builds_the_list_without_holding_workers_from_frames() {
        let d = dir("prewarm");
        let p = list_path(&d, 5);
        let listed: Vec<_> = (1..=12).map(compute).chain([compute(500)]).collect();
        write_list(&p, 5, &listed).unwrap();
        let f = Arc::new(Fake {
            delay_ms: 15,
            ..Fake::default()
        });
        let svc = Arc::new(Service::new(
            Arc::clone(&f),
            ServiceConfig {
                workers: 3,
                ..ServiceConfig::default()
            },
        ));
        let lines = Arc::new(Mutex::new(Vec::new()));
        let l2 = Arc::clone(&lines);
        let (ps, info) = Persist::start(
            Arc::clone(&svc),
            cfg(&p, Some(1)),
            Box::new(move |s| l2.lock().unwrap().push(s.to_string())),
        )
        .unwrap();
        assert_eq!(
            (info.listed, info.prewarm),
            (13, 12),
            "module 500 is not in the store"
        );
        // A frame request while the prewarm runs goes ahead of the prewarm's remaining ones.
        while f.order.lock().unwrap().is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let frame = svc.request(compute(50), Priority::NeededNow);
        assert!(matches!(frame.wait(), Outcome::Ready(_)));
        let deadline = Instant::now() + Duration::from_secs(30);
        while ps.stats.prewarm_done.load(Relaxed) < 12 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let order = f.order.lock().unwrap().clone();
        let at = order.iter().position(|r| *r == compute(50)).unwrap();
        assert!(
            at <= 2,
            "frame request compiled at position {at}: {order:?}"
        );
        // One prewarm compile at a time (plus the frame's).
        assert!(f.max_running.load(Relaxed) <= 2);
        assert_eq!(ps.stats.prewarm_ready.load(Relaxed), 12);
        // Prewarmed pipelines are ready for the frames that ask later (same handle).
        assert!(svc.request(compute(12), Priority::NeededNow).is_ready());
        ps.finish();
        assert!(
            lines
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.contains("prewarm finished: 12 of 12")),
            "{:?}",
            lines.lock().unwrap()
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn off_switches_touch_nothing() {
        let d = dir("off");
        let p = list_path(&d, 5);
        let f = Arc::new(Fake::default());
        let svc = Arc::new(Service::new(Arc::clone(&f), ServiceConfig::default()));
        let c = PersistConfig {
            list: Some(p.clone()),
            stamp: 5,
            ..PersistConfig::default()
        };
        let (ps, _) = Persist::start(Arc::clone(&svc), c, Box::new(|_| {})).unwrap();
        ps.record(&compute(1));
        let _ = svc.request(compute(1), Priority::NeededNow).wait();
        ps.finish();
        assert!(!p.exists());
        assert_eq!(f.saves.load(Relaxed), 0);
        let _ = std::fs::remove_dir_all(&d);
    }
}
