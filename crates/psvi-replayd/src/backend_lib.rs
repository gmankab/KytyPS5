//! Loading the backend library and talking to it through `psvi_host::abi`.
//!
//! **Hot reload.** [`BackendLib::refresh`] compares the library file's size and mtime with the
//! loaded copy; on a change it drops the old library first (every [`Instance`] borrows the
//! library, so none can be alive), copies the file to a fresh temporary name (cargo can then
//! overwrite the original at any time, and the dynamic loader cannot hand back the cached old
//! image for the same path), loads the copy and checks the ABI version.
//!
//! Why unloading is sound here: the backend keeps no state outside its context objects (no
//! statics, no thread-locals, no threads outliving `destroy`, ABI rule), every context is
//! destroyed before its library is dropped (lifetimes enforce it), and no pointer into the
//! library (function pointers, vtables, static data) survives the drop: results cross the
//! boundary as copied bytes. Residual risk, documented: the library's own copy of std may
//! register thread-local destructors on the server thread (glibc then keeps that image mapped
//! until the thread exits: a leak of one image per reload, not unsoundness).

#![allow(unsafe_code)]

use crate::{Error, Result};
use psvi_host::abi::{self, HostVTable, mem_status, status};
use psvi_host::{MemError, PAGE_BYTES};
use psvi_trace::Trace;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

struct Fns {
    create: abi::CreateFn,
    destroy: abi::DestroyFn,
    feed: abi::FeedFn,
    run: abi::RunFn,
    step: abi::StepFn,
    results: abi::ResultsFn,
    reset: abi::ResetFn,
}

/// Identity of a library file on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    len: u64,
    mtime: Option<SystemTime>,
}

fn stamp(path: &Path) -> Result<Stamp> {
    let m = std::fs::metadata(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    Ok(Stamp {
        len: m.len(),
        mtime: m.modified().ok(),
    })
}

struct Loaded {
    // Field order: `fns` hold pointers into `lib`; both are dropped together.
    fns: Fns,
    lib: libloading::Library,
    copy: PathBuf,
    stamp: Stamp,
}

impl Drop for Loaded {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.copy);
    }
}

/// A backend library that reloads itself when its file changes.
pub struct BackendLib {
    path: PathBuf,
    temp_dir: PathBuf,
    loaded: Option<Loaded>,
    generation: u64,
    /// Distinguishes copies of several libraries loaded by one server.
    id: u64,
    copies: u64,
    /// Keep the loaded copy on disk (profilers need the file to resolve symbols); removed on
    /// drop either way.
    #[cfg_attr(not(unix), allow(dead_code))]
    keep_copy: bool,
    pub last_load_time: Duration,
}

impl BackendLib {
    /// Loads the library at `path` (copied into `temp_dir` first). `id` must be unique among
    /// the libraries one process loads into the same `temp_dir`.
    pub fn open(path: impl AsRef<Path>, temp_dir: impl AsRef<Path>, id: u64) -> Result<Self> {
        Self::open_with(path, temp_dir, id, false)
    }

    /// As [`Self::open`]; `keep_copy` keeps each loaded copy on disk until it is unloaded.
    pub fn open_with(
        path: impl AsRef<Path>,
        temp_dir: impl AsRef<Path>,
        id: u64,
        keep_copy: bool,
    ) -> Result<Self> {
        let mut b = Self {
            path: path.as_ref().to_path_buf(),
            temp_dir: temp_dir.as_ref().to_path_buf(),
            loaded: None,
            generation: 0,
            id,
            copies: 0,
            keep_copy,
            last_load_time: Duration::ZERO,
        };
        b.reload()?;
        Ok(b)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How many times the library was (re)loaded.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Reloads if the file changed. Returns whether it reloaded.
    pub fn refresh(&mut self) -> Result<bool> {
        let now = stamp(&self.path)?;
        if self.loaded.as_ref().is_some_and(|l| l.stamp == now) {
            return Ok(false);
        }
        self.reload()?;
        Ok(true)
    }

    fn reload(&mut self) -> Result<()> {
        let t = Instant::now();
        // Old image first: nothing may still point into it.
        self.loaded = None;
        std::fs::create_dir_all(&self.temp_dir).map_err(|e| Error::Io(self.temp_dir.clone(), e))?;
        let ext = self
            .path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("so");
        // Copy until the file is stable across the copy (cargo may be writing it).
        let mut tries = 0;
        let (copy, st) = loop {
            let before = stamp(&self.path)?;
            self.copies += 1;
            let copy = self.temp_dir.join(format!(
                "psvi-backend-{}-{}-{}.{ext}",
                std::process::id(),
                self.id,
                self.copies
            ));
            std::fs::copy(&self.path, &copy).map_err(|e| Error::Io(self.path.clone(), e))?;
            let after = stamp(&self.path)?;
            if before == after
                && after.len == std::fs::metadata(&copy).map(|m| m.len()).unwrap_or(0)
            {
                break (copy, after);
            }
            let _ = std::fs::remove_file(&copy);
            tries += 1;
            if tries > 50 {
                return Err(Error::Backend(format!(
                    "{}: keeps changing while copied",
                    self.path.display()
                )));
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        // SAFETY: loading a library runs its initialisers. The backend is our own crate built
        // for this ABI; its initialisers are std's only. The symbol types below are those of
        // `psvi_host::abi`, and the version handshake rejects a library of another ABI before
        // any other symbol is called.
        let loaded = unsafe {
            let lib = libloading::Library::new(&copy)
                .map_err(|e| Error::Backend(format!("load {}: {e}", copy.display())))?;
            let ver: libloading::Symbol<abi::AbiVersionFn> = lib
                .get(abi::symbols::ABI_VERSION)
                .map_err(|e| Error::Backend(format!("no version symbol: {e}")))?;
            let v = ver();
            if v != abi::ABI_VERSION {
                return Err(Error::Backend(format!(
                    "backend ABI {v}, server ABI {}",
                    abi::ABI_VERSION
                )));
            }
            macro_rules! sym {
                ($name:expr, $t:ty) => {
                    *lib.get::<$t>($name)
                        .map_err(|e| Error::Backend(format!("missing symbol: {e}")))?
                };
            }
            let fns = Fns {
                create: sym!(abi::symbols::CREATE, abi::CreateFn),
                destroy: sym!(abi::symbols::DESTROY, abi::DestroyFn),
                feed: sym!(abi::symbols::FEED, abi::FeedFn),
                run: sym!(abi::symbols::RUN, abi::RunFn),
                step: sym!(abi::symbols::STEP, abi::StepFn),
                results: sym!(abi::symbols::RESULTS, abi::ResultsFn),
                reset: sym!(abi::symbols::RESET, abi::ResetFn),
            };
            Loaded {
                fns,
                lib,
                copy: copy.clone(),
                stamp: st,
            }
        };
        // The mapping keeps the image; on Unix the copy can go now (on Windows it is removed
        // when the library is dropped).
        #[cfg(unix)]
        if !self.keep_copy {
            let _ = std::fs::remove_file(&copy);
        }
        self.loaded = Some(loaded);
        self.generation += 1;
        self.last_load_time = t.elapsed();
        Ok(())
    }

    /// Creates a backend context over `host` (which must outlive it).
    pub fn instance<'a>(&'a self, host: &'a HostMemory<'a>, config: &[u8]) -> Result<Instance<'a>> {
        let l = self
            .loaded
            .as_ref()
            .ok_or_else(|| Error::Backend("not loaded".into()))?;
        let _ = &l.lib;
        let vt = Box::new(HostVTable {
            size: std::mem::size_of::<HostVTable>() as u32,
            abi_version: abi::ABI_VERSION,
            ctx: (host as *const HostMemory<'_>).cast(),
            read: host_read,
            view: Some(host_view),
            log: None,
        });
        // SAFETY: `vt` is a valid vtable whose `ctx` (`host`) outlives the instance (lifetime
        // 'a); the config slice is valid for the call.
        let ctx = unsafe { (l.fns.create)(&*vt, config.as_ptr(), config.len()) };
        if ctx.is_null() {
            return Err(Error::Backend(
                "backend refused to create a context (ABI, config, or an unreadable oracle dump)"
                    .into(),
            ));
        }
        Ok(Instance {
            fns: &l.fns,
            ctx,
            _vt: vt,
        })
    }
}

/// A live backend context. Dropping it destroys the context.
pub struct Instance<'a> {
    fns: &'a Fns,
    ctx: *mut c_void,
    _vt: Box<HostVTable>,
}

impl Instance<'_> {
    fn check(&self, r: i32, what: &str) -> Result<()> {
        if r == status::OK {
            Ok(())
        } else {
            Err(Error::Backend(format!("{what}: status {r}")))
        }
    }

    pub fn feed(&mut self, events: &[u8]) -> Result<()> {
        // SAFETY: live context; the slice is valid for the call.
        let r = unsafe { (self.fns.feed)(self.ctx, events.as_ptr(), events.len()) };
        self.check(r, "feed")
    }

    pub fn run(&mut self) -> Result<()> {
        // SAFETY: live context.
        let r = unsafe { (self.fns.run)(self.ctx) };
        self.check(r, "run")
    }

    pub fn step(&mut self, max: u64) -> Result<u64> {
        // SAFETY: live context.
        let r = unsafe { (self.fns.step)(self.ctx, max) };
        u64::try_from(r).map_err(|_| Error::Backend(format!("step: status {r}")))
    }

    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: live context.
        let r = unsafe { (self.fns.reset)(self.ctx) };
        self.check(r, "reset")
    }

    /// The backend's results (JSON bytes).
    pub fn results(&mut self) -> Result<Vec<u8>> {
        let mut needed = 0usize;
        let mut buf = vec![0u8; 64 << 10];
        for _ in 0..3 {
            // SAFETY: live context; `buf` has `buf.len()` writable bytes; `needed` is valid.
            let r =
                unsafe { (self.fns.results)(self.ctx, buf.as_mut_ptr(), buf.len(), &mut needed) };
            match r {
                status::OK => {
                    buf.truncate(needed);
                    return Ok(buf);
                }
                status::TOO_SMALL => buf.resize(needed, 0),
                r => return Err(Error::Backend(format!("results: status {r}"))),
            }
        }
        Err(Error::Backend("results keep growing".into()))
    }
}

impl Drop for Instance<'_> {
    fn drop(&mut self) {
        // SAFETY: the context is live and not used after this.
        unsafe { (self.fns.destroy)(self.ctx) };
    }
}

/// The guest memory the server offers the backend: a trace, with reads that miss logged
/// ("record reads" mode: the miss list feeds `psvi-trace add-pages`).
pub struct HostMemory<'t> {
    pub trace: &'t Trace,
    misses: Mutex<BTreeSet<u64>>,
}

impl<'t> HostMemory<'t> {
    pub fn new(trace: &'t Trace) -> Self {
        Self {
            trace,
            misses: Mutex::new(BTreeSet::new()),
        }
    }

    pub fn take_misses(&self) -> BTreeSet<u64> {
        std::mem::take(&mut *self.misses.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn miss(&self, addr: u64) {
        self.misses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr & !(PAGE_BYTES - 1));
    }
}

fn code(e: MemError) -> (i32, u64) {
    abi::mem_error_code(&e)
}

/// # Safety
/// Called by the backend with `ctx` = the `HostMemory` of its vtable and valid buffers.
unsafe extern "C" fn host_read(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    out: *mut u8,
    len: usize,
    fault: *mut u64,
) -> i32 {
    let r = std::panic::catch_unwind(|| {
        // SAFETY: `ctx` is the HostMemory that outlives the instance (see `instance`).
        let host = unsafe { &*ctx.cast::<HostMemory<'_>>() };
        if out.is_null() && len != 0 {
            return (mem_status::CORRUPT, addr);
        }
        let buf: &mut [u8] = if len == 0 {
            &mut []
        } else {
            // SAFETY: ABI: `out` has `len` writable bytes.
            unsafe { std::slice::from_raw_parts_mut(out, len) }
        };
        match host.trace.memory_at(seq).read(addr, buf) {
            Ok(()) => (mem_status::OK, 0),
            Err(e) => {
                host.miss(e.addr);
                code(MemError::NotRecorded { addr: e.addr })
            }
        }
    });
    let (c, a) = r.unwrap_or((mem_status::CORRUPT, addr));
    if c != mem_status::OK && !fault.is_null() {
        // SAFETY: ABI: `fault` is null or valid.
        unsafe { *fault = a };
    }
    c
}

/// # Safety
/// As [`host_read`]; `out` is a valid slot.
unsafe extern "C" fn host_view(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    len: usize,
    out: *mut *const u8,
    fault: *mut u64,
) -> i32 {
    let r = std::panic::catch_unwind(|| {
        // SAFETY: as in host_read.
        let host = unsafe { &*ctx.cast::<HostMemory<'_>>() };
        match host.trace.memory_at(seq).view(addr, len) {
            // Borrowed slices point into the trace mapping, which outlives the instance.
            Ok(std::borrow::Cow::Borrowed(s)) => (mem_status::OK, s.as_ptr(), 0),
            Ok(std::borrow::Cow::Owned(_)) => (mem_status::NOT_CONTIGUOUS, std::ptr::null(), 0),
            Err(e) => {
                host.miss(e.addr);
                let (c, a) = code(MemError::NotRecorded { addr: e.addr });
                (c, std::ptr::null(), a)
            }
        }
    });
    let (c, p, a) = r.unwrap_or((mem_status::CORRUPT, std::ptr::null(), addr));
    if !out.is_null() {
        // SAFETY: ABI: `out` is a valid slot.
        unsafe { *out = p };
    }
    if c != mem_status::OK && !fault.is_null() {
        // SAFETY: ABI.
        unsafe { *fault = a };
    }
    c
}
