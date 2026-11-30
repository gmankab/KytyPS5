//! Modules emitted live, appended to the shader store (issue 137): a program translated live is
//! translated again in every run, and after a store reset (a translator change) only a run of the
//! reference renderer refilled the store. With the translator library's store writer (ABI 1.6)
//! each module the live translation emits ([`crate::live`]) is appended to the store PSVI reads,
//! as the reference stores the modules it translates (same records and writer lock), so the next
//! run, PSVI's or the reference's, finds the program and its module in the store.
//!
//! Only what the reference would store is offered: modules of the default translation (translate
//! flags 0) whose id is the key formula's; the library checks that again, and the host profile.
//! One background thread writes them in emission order, never the translator or render threads.
//! It opens the writer on the first module and keeps it (and so the store's writer lock) for the
//! session, as a reference run does; while another writer holds the lock (a reference run or a
//! precompile of the same store) modules wait and the open is tried again every
//! [`LiveStore::BUSY_RETRY`]. A store reset or replaced since PSVI opened it, a failed write, or a
//! translator library without the writer ends the writing for the session (said once). Each module
//! is written when it arrives: the emulator usually exits without dropping the writer.
//! `PSVI_RESOLVE_LIVE_STORE=0` turns it off ([`crate::programs::Programs::start_live_store`]).

use crate::live::LiveModule;
use psvi_shader::{Plan, Status, Store, StoreWriter};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Counters of a [`LiveStore`] (cumulative).
#[derive(Default)]
pub struct LiveStoreStats {
    /// Modules offered, appended to the store, refused by the library (not storable), failed
    /// writer opens while another writer held the store.
    pub offered: AtomicU64,
    pub appended: AtomicU64,
    pub refused: AtomicU64,
    pub busy: AtomicU64,
    /// Writing ended for the session (see the log line for why).
    pub stopped: AtomicBool,
}

/// A module to append, with its program's plan.
type Offer = (Arc<LiveModule>, Plan);

/// The background writer of live modules (see the module docs).
pub struct LiveStore {
    tx: Mutex<Option<mpsc::Sender<Offer>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub stats: Arc<LiveStoreStats>,
}

impl LiveStore {
    /// How long modules wait before the writer open is tried again while another writer holds
    /// the store.
    pub const BUSY_RETRY: Duration = Duration::from_secs(10);

    /// Starts the writer thread for `store` (the reader PSVI resolves with: the writer appends to
    /// its file and checks that the file is still the one it read).
    /// `file` names it in log lines.
    pub fn start(store: Arc<Store>, file: &Path) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::channel::<Offer>();
        let stats = Arc::new(LiveStoreStats::default());
        let (st, file) = (Arc::clone(&stats), file.display().to_string());
        let thread = std::thread::Builder::new()
            .name("psvi-storewrite".into())
            .spawn(move || run(&store, &file, &rx, &st))?;
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            thread: Some(thread),
            stats,
        })
    }

    /// Offers a module just emitted (never blocks). The caller offers only modules of the
    /// default translation whose id is the key formula's.
    pub fn offer(&self, module: Arc<LiveModule>, plan: Plan) {
        if self.stats.stopped.load(Relaxed) {
            return;
        }
        if let Ok(g) = self.tx.lock()
            && let Some(tx) = g.as_ref()
            && tx.send((module, plan)).is_ok()
        {
            self.stats.offered.fetch_add(1, Relaxed);
        }
    }
}

impl Drop for LiveStore {
    /// Writes what is still queued (one more writer open if none is open yet).
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The writer state of the thread.
enum Writer {
    /// Not opened yet (`Some`: not before this instant, another writer held the store).
    Closed(Option<Instant>),
    Open(StoreWriter),
    Stopped,
}

fn run(store: &Store, file: &str, rx: &mpsc::Receiver<Offer>, st: &LiveStoreStats) {
    let mut writer = Writer::Closed(None);
    let mut pending: Vec<Offer> = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    let stop = |writer: &mut Writer, pending: &mut Vec<Offer>, why: String| {
        eprintln!("psvi-resolve: live modules are not written to the shader store {file}: {why}");
        st.stopped.store(true, Relaxed);
        pending.clear();
        *writer = Writer::Stopped;
    };
    loop {
        let wait = match &writer {
            Writer::Closed(Some(at)) => at.saturating_duration_since(Instant::now()),
            _ => Duration::from_secs(3600),
        };
        let last = match rx.recv_timeout(wait) {
            Ok(offer) => {
                if !matches!(writer, Writer::Stopped) && seen.insert(offer.0.id) {
                    pending.push(offer);
                }
                false
            }
            Err(mpsc::RecvTimeoutError::Timeout) => false,
            Err(mpsc::RecvTimeoutError::Disconnected) => true,
        };
        if pending.is_empty() {
            if last {
                return;
            }
            continue;
        }
        if let Writer::Closed(retry) = writer
            && (last || retry.is_none_or(|at| Instant::now() >= at))
        {
            writer = match StoreWriter::open(store) {
                Ok(w) => Writer::Open(w),
                Err(psvi_shader::Error::Library {
                    status: Status::Busy,
                    ..
                }) => {
                    st.busy.fetch_add(1, Relaxed);
                    Writer::Closed(Some(Instant::now() + LiveStore::BUSY_RETRY))
                }
                Err(e) => {
                    stop(&mut writer, &mut pending, open_error(&e));
                    continue;
                }
            };
        }
        let mut failed = None;
        if let Writer::Open(w) = &writer {
            for (module, plan) in pending.drain(..) {
                match w.append_module(&module.key, &plan, &module.module) {
                    Ok(()) => {}
                    Err(psvi_shader::Error::Library {
                        status: Status::InvalidArgument,
                        ..
                    }) => {
                        st.refused.fetch_add(1, Relaxed);
                    }
                    Err(e) => {
                        failed = Some(format!("append failed: {e}"));
                        break;
                    }
                }
            }
            st.appended.store(u64::from(w.appended()), Relaxed);
        }
        if let Some(why) = failed {
            stop(&mut writer, &mut pending, why);
        }
        if last {
            if !pending.is_empty() {
                eprintln!(
                    "psvi-resolve: {} live module(s) not written to the shader store {file}: another writer holds it",
                    pending.len()
                );
            }
            return;
        }
    }
}

fn open_error(e: &psvi_shader::Error) -> String {
    match e {
        psvi_shader::Error::Library {
            status: Status::Unsupported,
            ..
        } => "the translator library has no store writer (ABI < 1.6)".into(),
        psvi_shader::Error::Library {
            status: Status::Decode,
            ..
        } => "the store file was reset or replaced since PSVI opened it".into(),
        e => e.to_string(),
    }
}
