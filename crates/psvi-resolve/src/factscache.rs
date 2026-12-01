//! Persistent module facts ([`ModuleFacts`]) of a shader store: what resolve needs of a stored
//! module (push-data layout, binding counts, page-table use, outputs) without decompressing the
//! module. Loading a module's facts from the store decodes its whole record (plan and SPIR-V,
//! ~2 ms per module, 3,216 modules ~6.5 s serial on the reference machine), which a resolve
//! worker must not pay on a first sight.
//!
//! The file lives next to the store (or in `PSVI_WALK_CACHE_DIR`, like the walk cache) and is
//! keyed by the store's cache stamp ([`crate::walkcache::cache_stamp`]): appending to the store
//! keeps it, a new translator build (which resets the store) gives another file. Each entry
//! carries the stored record's SPIR-V size, checked against the store at load: an entry that does
//! not match its record is not used. Layout (little endian):
//! `magic "PSVIMFC1" | version u32 | reserved u32 | store stamp u64 | entry count u64 |
//! entries × ENTRY bytes | xxh3 of the entries u64`. A file that does not validate is ignored
//! (one warning); it is rewritten by the next loader pass.

use crate::programs::ModuleFacts;
use std::path::{Path, PathBuf};

/// Bump when [`ModuleFacts`] or what it is derived from changes.
pub const FACTS_VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"PSVIMFC1";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
/// id u64, SPIR-V words u32, 12 × u32 of facts.
const ENTRY: usize = 8 + 4 + 12 * 4;

/// The facts file for a store: `<dir>/modfacts-<stamp>-v<version>.bin` (`dir` as the walk
/// cache's).
pub fn path(store_file: &Path, stamp: u64) -> PathBuf {
    crate::walkcache::cache_path(store_file, stamp)
        .with_file_name(format!("modfacts-{stamp:016x}-v{FACTS_VERSION}.bin"))
}

/// One stored module's facts and the SPIR-V size of its record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stored {
    pub id: u64,
    pub spirv_words: u32,
    pub facts: ModuleFacts,
}

fn encode(e: &Stored, out: &mut Vec<u8>) {
    let f = &e.facts;
    let flags = u32::from(f.device_address)
        | u32::from(f.address_writes) << 1
        | u32::from(f.viewport_index) << 2;
    out.extend_from_slice(&e.id.to_le_bytes());
    for v in [
        e.spirv_words,
        f.push_start,
        f.shader_data_dwords,
        flags,
        f.mrt_mask,
        f.stage,
        f.wave_size,
        f.buffer_count,
        f.image_count,
        f.sampler_count,
        f.param_export_mask,
        f.input_count,
        f.output_count,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode(b: &[u8]) -> Stored {
    let u = |i: usize| u32::from_le_bytes(b[8 + i * 4..12 + i * 4].try_into().unwrap_or_default());
    let flags = u(3);
    Stored {
        id: u64::from_le_bytes(b[..8].try_into().unwrap_or_default()),
        spirv_words: u(0),
        facts: ModuleFacts {
            push_start: u(1),
            shader_data_dwords: u(2),
            device_address: flags & 1 != 0,
            address_writes: flags & 2 != 0,
            viewport_index: flags & 4 != 0,
            mrt_mask: u(4),
            stage: u(5),
            wave_size: u(6),
            buffer_count: u(7),
            image_count: u(8),
            sampler_count: u(9),
            param_export_mask: u(10),
            input_count: u(11),
            output_count: u(12),
        },
    }
}

/// Reads the facts file (`None`: absent; absent, or not valid with one warning on stderr).
pub fn read(path: &Path, stamp: u64) -> Option<Vec<Stored>> {
    let b = std::fs::read(path).ok()?;
    let warn = |why: &str| {
        eprintln!(
            "psvi-resolve: module facts {} ignored: {why}",
            path.display()
        );
        None
    };
    if b.len() < HEADER + 8 || &b[..8] != MAGIC {
        return warn("not a module facts file");
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or_default());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or_default());
    if u32_at(8) != FACTS_VERSION || u64_at(16) != stamp {
        return warn("version or store stamp differs");
    }
    let n = u64_at(24);
    let body = HEADER as u64 + n.saturating_mul(ENTRY as u64);
    if body.checked_add(8) != Some(b.len() as u64) {
        return warn("truncated");
    }
    let entries = &b[HEADER..body as usize];
    if xxhash_rust::xxh3::xxh3_64(entries) != u64_at(body as usize) {
        return warn("checksum");
    }
    Some(entries.chunks_exact(ENTRY).map(decode).collect())
}

/// Writes the facts file (temp file + rename), entries sorted by id.
pub fn write(path: &Path, stamp: u64, entries: &mut [Stored]) -> std::io::Result<()> {
    entries.sort_unstable_by_key(|e| e.id);
    let mut out = Vec::with_capacity(HEADER + entries.len() * ENTRY + 8);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FACTS_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&stamp.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in entries.iter() {
        encode(e, &mut out);
    }
    let sum = xxhash_rust::xxh3::xxh3_64(&out[HEADER..]);
    out.extend_from_slice(&sum.to_le_bytes());
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: u64, k: u32) -> Stored {
        Stored {
            id,
            spirv_words: 100 + k,
            facts: ModuleFacts {
                push_start: k,
                shader_data_dwords: k + 1,
                device_address: k & 1 != 0,
                address_writes: k & 2 != 0,
                mrt_mask: 0x8000_0001 ^ k,
                viewport_index: k & 4 != 0,
                stage: k % 6,
                wave_size: 32,
                buffer_count: k + 2,
                image_count: k + 3,
                sampler_count: k + 4,
                param_export_mask: k + 5,
                input_count: k + 6,
                output_count: k + 7,
            },
        }
    }

    #[test]
    fn round_trip_and_validation() {
        let dir = std::env::temp_dir().join(format!("psvi-factscache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("f.bin");
        let mut e: Vec<Stored> = (0..7).map(|k| entry(1000 - u64::from(k), k)).collect();
        write(&p, 5, &mut e).unwrap();
        let r = read(&p, 5).unwrap();
        assert_eq!(r.len(), 7);
        for k in 0..7 {
            assert!(r.contains(&entry(1000 - u64::from(k), k)));
        }
        assert!(r.windows(2).all(|w| w[0].id < w[1].id));
        // Another stamp, a damaged byte, a cut file: ignored.
        assert!(read(&p, 6).is_none());
        let mut b = std::fs::read(&p).unwrap();
        b[HEADER + 9] ^= 1;
        std::fs::write(&p, &b).unwrap();
        assert!(read(&p, 5).is_none());
        b[HEADER + 9] ^= 1;
        std::fs::write(&p, &b[..b.len() - 3]).unwrap();
        assert!(read(&p, 5).is_none());
        assert!(read(&dir.join("absent.bin"), 5).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn path_sits_beside_the_walk_cache() {
        let p = path(Path::new("/s/PPSA.shaders"), 0xab);
        let w = crate::walkcache::cache_path(Path::new("/s/PPSA.shaders"), 0xab);
        assert_eq!(p.parent(), w.parent());
        assert_eq!(
            p.file_name().unwrap().to_str().unwrap(),
            "modfacts-00000000000000ab-v1.bin"
        );
    }
}
