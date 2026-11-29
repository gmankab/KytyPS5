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
}
