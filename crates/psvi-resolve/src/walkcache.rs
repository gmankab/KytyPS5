//! Persistent cache of lowered Rust walk programs (`PSVI_WALK=rust`): a first sight of a program
//! reads its lowered walk program and access flags from one file instead of loading the C plan
//! (store deserialize + JIT rebuild, ~13 ms and ~1.7 MiB resident per plan) and lowering it
//! (~4 ms).
//!
//! The file is derived from the title's shaders: it lives next to the store (or in
//! `PSVI_WALK_CACHE_DIR`) and is never committed (`PSVI_WALK_CACHE=0` turns its use off). Layout (little endian):
//! `magic "PSVIWLK1" | lowering version u32 | reserved u32 | store stamp u64 | entry count u64 |
//! entries × (key hash u64, offset u64, length u64, xxh3 u64) | blobs` where a blob is the
//! postcard encoding of [`Entry`]. A header that does not match (magic, version, stamp) makes the
//! whole file ignored with one warning; an entry whose checksum or decoding fails is a miss.

use psvi_shader::Access;
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};

/// Bump when the lowering (psvi-walk front end) or the entry layout changes.
pub const LOWERING_VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"PSVIWLK1";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
const INDEX_ENTRY: usize = 32;

/// One cached program.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Entry {
    /// Buffer / image access flags of the plan's resources (bit 0 read, 1 written, 2 atomic).
    pub buffers: Vec<u8>,
    pub images: Vec<u8>,
    pub program: psvi_walk::program::Program,
}

fn flags(a: &Access) -> u8 {
    u8::from(a.read) | (u8::from(a.written) << 1) | (u8::from(a.atomic) << 2)
}

fn access(f: u8) -> Access {
    Access {
        read: f & 1 != 0,
        written: f & 2 != 0,
        atomic: f & 4 != 0,
    }
}

impl Entry {
    /// The entry of a plan (lowered here; `None` when front end A does not cover it).
    pub fn of_plan(plan: &psvi_shader::Plan) -> Option<Self> {
        let bytes = plan.serialize().ok()?;
        let decoded = psvi_walk::old::decode::decode(bytes.bytes()).ok()?;
        let program = psvi_walk::old::lower(&decoded).ok()?;
        Some(Self {
            buffers: plan.buffer_access().iter().map(flags).collect(),
            images: plan.image_access().iter().map(flags).collect(),
            program,
        })
    }
}

/// A cached program ready to walk.
pub struct CachedWalk {
    pub fast: std::sync::Arc<psvi_walk::fast::Fast>,
    pub buffers: Vec<Access>,
    pub images: Vec<Access>,
}

/// The store's stamp for the cache: file size and the first 64 KiB hashed (the store file only
/// grows by appends; a different store or a rewritten one gives another stamp).
pub fn store_stamp(store_file: &Path) -> Option<u64> {
    use std::io::Read;
    let mut f = std::fs::File::open(store_file).ok()?;
    let len = f.metadata().ok()?.len();
    let mut head = vec![0u8; 65536.min(len as usize)];
    f.read_exact(&mut head).ok()?;
    Some(xxhash_rust::xxh3::xxh3_64_with_seed(&head, len))
}

/// The cache's stamp: what a lowered program depends on besides its program key, i.e. the
/// translator that made the plan (the store header's keyed stamp: translator stamp, codegen
/// switches, store format) and the host facts the store header records. Appending records to the
/// store keeps it, so a cache stays valid while the store grows; a new translator build (which
/// resets the store) gives another one. Falls back to [`store_stamp`] for a store without a
/// keyed stamp.
pub fn cache_stamp(info: &psvi_shader::StoreInfo, store_file: &Path) -> Option<u64> {
    if info.keyed_stamp == 0 {
        return store_stamp(store_file);
    }
    let facts = format!(
        "{}|{}|{:?}",
        info.keyed_stamp, info.max_compute_shared_memory, info.profile
    );
    Some(xxhash_rust::xxh3::xxh3_64(facts.as_bytes()))
}

/// Other walk-cache files in the cache directory (for another stamp or lowering version).
pub fn stale_files(store_file: &Path, stamp: u64) -> Vec<PathBuf> {
    let current = cache_path(store_file, stamp);
    let Some(dir) = current.parent() else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    rd.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p != &current
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("walkcache-") && n.ends_with(".bin"))
        })
        .collect()
}

/// The cache file for a store: `<dir>/walkcache-<stamp>-v<version>.bin`, `dir` from
/// `PSVI_WALK_CACHE_DIR` or the store's directory.
pub fn cache_path(store_file: &Path, stamp: u64) -> PathBuf {
    let dir = std::env::var_os("PSVI_WALK_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| store_file.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    dir.join(format!("walkcache-{stamp:016x}-v{LOWERING_VERSION}.bin"))
}

/// A positional read of exactly `buf.len()` bytes at `off` (no shared cursor on Unix; on Windows
/// `seek_read` moves the cursor, which this file never uses otherwise).
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            match file.seek_read(&mut buf[done..], off + done as u64) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// An open cache file (index in memory, entries read per first sight with positional reads).
pub struct WalkCache {
    file: std::fs::File,
    index: FxHashMap<u64, (u64, usize, u64)>,
}

impl WalkCache {
    /// Opens and validates the cache; `None` (with one warning on stderr when a file exists but
    /// does not validate) otherwise.
    pub fn open(path: &Path, stamp: u64) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let flen = file.metadata().ok()?.len();
        let warn = |why: &str| {
            eprintln!("psvi-resolve: walk cache {} ignored: {why}", path.display());
        };
        let mut head = [0u8; HEADER];
        if read_exact_at(&file, &mut head, 0).is_err() || &head[..8] != MAGIC {
            warn("not a walk cache");
            return None;
        }
        let u32_at =
            |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or_default());
        let u64_at =
            |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or_default());
        if u32_at(&head, 8) != LOWERING_VERSION || u64_at(&head, 16) != stamp {
            warn("lowering version or store stamp differs");
            return None;
        }
        let n = u64_at(&head, 24);
        let Some(isize) = n
            .checked_mul(INDEX_ENTRY as u64)
            .filter(|&x| x + HEADER as u64 <= flen)
        else {
            warn("truncated index");
            return None;
        };
        let mut idx = vec![0u8; isize as usize];
        if read_exact_at(&file, &mut idx, HEADER as u64).is_err() {
            warn("unreadable index");
            return None;
        }
        let mut index = FxHashMap::default();
        for e in idx.chunks_exact(INDEX_ENTRY) {
            let (key, off, len, sum) = (u64_at(e, 0), u64_at(e, 8), u64_at(e, 16), u64_at(e, 24));
            if off.checked_add(len).is_none_or(|x| x > flen) || len > 1 << 30 {
                warn("entry out of bounds");
                return None;
            }
            index.insert(key, (off, len as usize, sum));
        }
        Some(Self { file, index })
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn contains(&self, key_hash: u64) -> bool {
        self.index.contains_key(&key_hash)
    }

    /// The cached program of a key, checksummed and decoded; `None` on a miss.
    pub fn get(&self, key_hash: u64) -> Option<CachedWalk> {
        let &(off, len, sum) = self.index.get(&key_hash)?;
        let mut blob = vec![0u8; len];
        read_exact_at(&self.file, &mut blob, off).ok()?;
        if xxhash_rust::xxh3::xxh3_64(&blob) != sum {
            return None;
        }
        let e: Entry = postcard::from_bytes(&blob).ok()?;
        Some(CachedWalk {
            fast: std::sync::Arc::new(psvi_walk::fast::Fast::new(e.program)),
            buffers: e.buffers.iter().map(|&f| access(f)).collect(),
            images: e.images.iter().map(|&f| access(f)).collect(),
        })
    }
}

/// (blob writer, index entries (key, offset, length, checksum), bytes written).
type BuildState = (
    std::io::BufWriter<std::fs::File>,
    Vec<(u64, u64, u64, u64)>,
    u64,
);

/// Streams entries into a cache file with bounded memory: blobs go to a side file as they come
/// (any thread, behind a mutex), [`Builder::finish`] writes header + index and appends them.
pub struct Builder {
    path: PathBuf,
    stamp: u64,
    inner: std::sync::Mutex<BuildState>,
}

impl Builder {
    pub fn new(path: &Path, stamp: u64) -> std::io::Result<Self> {
        let f = std::fs::File::create(path.with_extension("blobs.tmp"))?;
        Ok(Self {
            path: path.to_path_buf(),
            stamp,
            inner: std::sync::Mutex::new((std::io::BufWriter::new(f), Vec::new(), 0)),
        })
    }

    pub fn add(&self, key_hash: u64, e: &Entry) -> std::io::Result<()> {
        use std::io::Write;
        let b = postcard::to_allocvec(e).map_err(std::io::Error::other)?;
        let sum = xxhash_rust::xxh3::xxh3_64(&b);
        let mut g = self
            .inner
            .lock()
            .map_err(|_| std::io::Error::other("poisoned"))?;
        let off = g.2;
        g.0.write_all(&b)?;
        g.1.push((key_hash, off, b.len() as u64, sum));
        g.2 += b.len() as u64;
        Ok(())
    }

    /// Writes the cache file (atomically); returns (entries, bytes).
    pub fn finish(self) -> std::io::Result<(usize, u64)> {
        use std::io::Write;
        let (mut w, index, total) = self
            .inner
            .into_inner()
            .map_err(|_| std::io::Error::other("poisoned"))?;
        w.flush()?;
        drop(w);
        let blobs = self.path.with_extension("blobs.tmp");
        let tmp = self.path.with_extension("tmp");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        out.write_all(MAGIC)?;
        out.write_all(&LOWERING_VERSION.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&self.stamp.to_le_bytes())?;
        out.write_all(&(index.len() as u64).to_le_bytes())?;
        let base = (HEADER + index.len() * INDEX_ENTRY) as u64;
        for &(k, off, len, sum) in &index {
            for v in [k, base + off, len, sum] {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        std::io::copy(&mut std::fs::File::open(&blobs)?, &mut out)?;
        out.flush()?;
        drop(out);
        std::fs::remove_file(&blobs)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok((index.len(), base + total))
    }
}

/// Writes a cache file from (key hash, entry) pairs (atomically: temp file + rename).
pub fn write(path: &Path, stamp: u64, entries: &[(u64, Entry)]) -> std::io::Result<()> {
    let blobs: Vec<Vec<u8>> = entries
        .iter()
        .map(|(_, e)| postcard::to_allocvec(e).map_err(std::io::Error::other))
        .collect::<Result<_, _>>()?;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&LOWERING_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&stamp.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let mut off = (HEADER + entries.len() * INDEX_ENTRY) as u64;
    for ((key, _), b) in entries.iter().zip(&blobs) {
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
        out.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(b).to_le_bytes());
        off += b.len() as u64;
    }
    for b in &blobs {
        out.extend_from_slice(b);
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)
}

/// Counters of a [`LiveBuild`] (cumulative).
#[derive(Default)]
pub struct LiveBuildStats {
    /// Plans offered, lowered into new entries, not covered by the lowering, cache writes and
    /// the entry count of the last write, failed writes.
    pub offered: std::sync::atomic::AtomicU64,
    pub added: std::sync::atomic::AtomicU64,
    pub uncovered: std::sync::atomic::AtomicU64,
    pub writes: std::sync::atomic::AtomicU64,
    pub written_entries: std::sync::atomic::AtomicU64,
    pub write_errors: std::sync::atomic::AtomicU64,
}

/// A plan waiting to be lowered into the cache.
type Offer = (u64, std::sync::Arc<psvi_shader::Plan>);

/// Builds and extends the cache while the title runs: every plan loaded on a first sight that
/// the cache does not have is offered (the `Arc` of the resident plan, no copy); one background
/// thread lowers it, streams the entry to a side file (memory: 32 bytes of index per entry), and
/// rewrites the cache file (old entries + new ones, temp file + rename): at a quiet moment (no
/// offer for a few seconds) once the last write is [`LiveBuild::WRITE_EVERY`] old or
/// [`LiveBuild::PENDING_WRITE`] entries are unwritten, while busy once that many are unwritten
/// and the last write is [`LiveBuild::BUSY_GAP`] old, and on drop (the emulator usually exits
/// without dropping it, so the periodic writes are what persists).
pub struct LiveBuild {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<Offer>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub stats: std::sync::Arc<LiveBuildStats>,
    pub path: PathBuf,
}

impl LiveBuild {
    pub const WRITE_EVERY: std::time::Duration = std::time::Duration::from_secs(60);
    pub const PENDING_WRITE: usize = 200;
    pub const BUSY_GAP: std::time::Duration = std::time::Duration::from_secs(20);
    const IDLE: std::time::Duration = std::time::Duration::from_secs(5);

    /// Starts the builder thread for the cache at `path` (stamp `stamp`), extending `base` (the
    /// cache opened for that path, if any).
    pub fn start(
        path: PathBuf,
        stamp: u64,
        base: Option<std::sync::Arc<WalkCache>>,
    ) -> std::io::Result<Self> {
        let side_path = path.with_extension("live.tmp");
        let side = std::fs::File::create(&side_path)?;
        let (tx, rx) = std::sync::mpsc::channel::<Offer>();
        let stats = std::sync::Arc::new(LiveBuildStats::default());
        let (st, out) = (std::sync::Arc::clone(&stats), path.clone());
        let thread = std::thread::Builder::new()
            .name("psvi-walkcache".into())
            .spawn(move || {
                let mut b = SideFile {
                    path: side_path,
                    w: std::io::BufWriter::new(side),
                    index: Vec::new(),
                    len: 0,
                };
                b.run(&rx, &out, stamp, base.as_deref(), &st);
                drop(b.w);
                let _ = std::fs::remove_file(&b.path);
            })?;
        Ok(Self {
            tx: std::sync::Mutex::new(Some(tx)),
            thread: Some(thread),
            stats,
            path,
        })
    }

    /// Offers a plan just loaded (never blocks).
    pub fn offer(&self, key_hash: u64, plan: &std::sync::Arc<psvi_shader::Plan>) {
        if let Ok(g) = self.tx.lock()
            && let Some(tx) = g.as_ref()
            && tx.send((key_hash, std::sync::Arc::clone(plan))).is_ok()
        {
            self.stats
                .offered
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Drop for LiveBuild {
    /// Lowers what is still queued and writes the cache.
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct SideFile {
    path: PathBuf,
    w: std::io::BufWriter<std::fs::File>,
    /// (key, offset in the side file, length, checksum)
    index: Vec<(u64, u64, u64, u64)>,
    len: u64,
}

impl SideFile {
    fn run(
        &mut self,
        rx: &std::sync::mpsc::Receiver<Offer>,
        out: &Path,
        stamp: u64,
        base: Option<&WalkCache>,
        st: &LiveBuildStats,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        use std::sync::mpsc::RecvTimeoutError;
        let mut seen = rustc_hash::FxHashSet::default();
        let (mut last_write, mut pending) = (std::time::Instant::now(), 0usize);
        let write = |s: &mut Self, pending: &mut usize, last: &mut std::time::Instant| {
            match s.write_cache(out, stamp, base) {
                Ok(n) => {
                    st.writes.fetch_add(1, Relaxed);
                    st.written_entries.store(n as u64, Relaxed);
                }
                Err(e) => {
                    st.write_errors.fetch_add(1, Relaxed);
                    eprintln!(
                        "psvi-resolve: walk cache {} not written: {e}",
                        out.display()
                    );
                }
            }
            *pending = 0;
            *last = std::time::Instant::now();
        };
        loop {
            match rx.recv_timeout(LiveBuild::IDLE) {
                Ok((k, plan)) => {
                    if base.is_some_and(|b| b.contains(k)) || !seen.insert(k) {
                        continue;
                    }
                    let e = Entry::of_plan(&plan);
                    drop(plan);
                    match e.map(|e| self.add(k, &e)) {
                        Some(Ok(())) => {
                            st.added.fetch_add(1, Relaxed);
                            pending += 1;
                            if pending >= LiveBuild::PENDING_WRITE
                                && last_write.elapsed() >= LiveBuild::BUSY_GAP
                            {
                                write(self, &mut pending, &mut last_write);
                            }
                        }
                        Some(Err(_)) => {
                            st.write_errors.fetch_add(1, Relaxed);
                        }
                        None => {
                            st.uncovered.fetch_add(1, Relaxed);
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if pending >= LiveBuild::PENDING_WRITE
                        || (pending > 0 && last_write.elapsed() >= LiveBuild::WRITE_EVERY)
                    {
                        write(self, &mut pending, &mut last_write);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    if pending > 0 {
                        write(self, &mut pending, &mut last_write);
                    }
                    return;
                }
            }
        }
    }

    fn add(&mut self, key: u64, e: &Entry) -> std::io::Result<()> {
        use std::io::Write;
        let b = postcard::to_allocvec(e).map_err(std::io::Error::other)?;
        self.w.write_all(&b)?;
        self.index.push((
            key,
            self.len,
            b.len() as u64,
            xxhash_rust::xxh3::xxh3_64(&b),
        ));
        self.len += b.len() as u64;
        Ok(())
    }

    /// Writes base entries + side entries to `out` (temp file + rename); returns the count.
    fn write_cache(
        &mut self,
        out: &Path,
        stamp: u64,
        base: Option<&WalkCache>,
    ) -> std::io::Result<usize> {
        use std::io::Write;
        self.w.flush()?;
        let mut old: Vec<(u64, (u64, usize, u64))> = base
            .map(|b| b.index.iter().map(|(&k, &v)| (k, v)).collect())
            .unwrap_or_default();
        old.sort_unstable_by_key(|&(_, (off, _, _))| off);
        let n = old.len() + self.index.len();
        let tmp = out.with_extension("live-out.tmp");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        w.write_all(MAGIC)?;
        w.write_all(&LOWERING_VERSION.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        w.write_all(&stamp.to_le_bytes())?;
        w.write_all(&(n as u64).to_le_bytes())?;
        let mut off = (HEADER + n * INDEX_ENTRY) as u64;
        for &(k, (_, len, sum)) in &old {
            for v in [k, off, len as u64, sum] {
                w.write_all(&v.to_le_bytes())?;
            }
            off += len as u64;
        }
        for &(k, _, len, sum) in &self.index {
            for v in [k, off, len, sum] {
                w.write_all(&v.to_le_bytes())?;
            }
            off += len;
        }
        if let Some(b) = base {
            let mut buf = Vec::new();
            for &(_, (o, len, _)) in &old {
                buf.resize(len, 0);
                read_exact_at(&b.file, &mut buf, o)?;
                w.write_all(&buf)?;
            }
        }
        let side = std::fs::File::open(&self.path)?;
        std::io::copy(&mut std::io::Read::take(side, self.len), &mut w)?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, out)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_entries_validate() {
        let dir = std::env::temp_dir().join(format!("psvi-walkcache-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("c.bin");
        let e = Entry {
            buffers: vec![1, 3],
            images: vec![4],
            program: psvi_walk::program::Program::default(),
        };
        write(&p, 7, &[(42, e)]).unwrap();
        let c = WalkCache::open(&p, 7).unwrap();
        assert_eq!(c.len(), 1);
        let w = c.get(42).unwrap();
        assert!(w.buffers[1].written && w.images[0].atomic);
        assert!(c.get(43).is_none());
        // Wrong stamp: ignored.
        assert!(WalkCache::open(&p, 8).is_none());
        // Damaged blob: a miss.
        let mut b = std::fs::read(&p).unwrap();
        let n = b.len();
        b[n - 1] ^= 0xff;
        std::fs::write(&p, &b).unwrap();
        let c = WalkCache::open(&p, 7).unwrap();
        assert!(c.get(42).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_build_extends_base() {
        let dir = std::env::temp_dir().join(format!("psvi-walkcache-live-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("c.bin");
        let e = |b: u8| Entry {
            buffers: vec![b],
            images: vec![],
            program: psvi_walk::program::Program::default(),
        };
        write(&p, 9, &[(1, e(1)), (2, e(3))]).unwrap();
        let base = WalkCache::open(&p, 9).unwrap();
        let side_path = dir.join("c.live.tmp");
        let mut s = SideFile {
            w: std::io::BufWriter::new(std::fs::File::create(&side_path).unwrap()),
            path: side_path,
            index: Vec::new(),
            len: 0,
        };
        s.add(3, &e(4)).unwrap();
        assert_eq!(s.write_cache(&p, 9, Some(&base)).unwrap(), 3);
        s.add(4, &e(2)).unwrap();
        // Written again over the file the base still has open.
        assert_eq!(s.write_cache(&p, 9, Some(&base)).unwrap(), 4);
        let c = WalkCache::open(&p, 9).unwrap();
        assert_eq!(c.len(), 4);
        assert!(c.get(1).unwrap().buffers[0].read);
        assert!(c.get(2).unwrap().buffers[0].written);
        assert!(c.get(3).unwrap().images.is_empty() && c.get(3).unwrap().buffers[0].atomic);
        assert!(c.get(4).unwrap().buffers[0].written);
        // No base: only the side entries.
        let q = dir.join("d.bin");
        assert_eq!(s.write_cache(&q, 5, None).unwrap(), 2);
        assert_eq!(WalkCache::open(&q, 5).unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
