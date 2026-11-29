//! Reading the reference emulator's golden capture data (`gpu-state/`, `golden/` inside a
//! frame capture directory, format version 1) into a trace's gold sections.
//!
//! Source layout (all JSON; addresses as `"0x..."` strings): `gpu-state/images.jsonl` (one
//! image per line: cache key, backing, subresources with a blob offset into
//! `gpu-state/data.bin`), `golden/passes.jsonl` (one pass or flip per line: op range, end,
//! targets with blob offsets into `golden/data.bin`), `golden/final.json` (the presented
//! frame). A blob is `u32 magic "KGLB", u32 chunks, u64 raw` then per chunk
//! `u32 raw, u32 packed, zstd frame`.
//!
//! Every blob is decompressed (in parallel), checked against the index's xxh3 and size, and
//! stored raw in the trace's data files; identical blobs are stored once.

use crate::format::{hash, section_kind};
use crate::gold::{
    Aspect, Backing, DataRef, DataStatus, GoldenBufferRange, GoldenPass, GoldenPassBuffers,
    GoldenTarget, GpuImage, GpuSubresource, ImageKey, PassEnd, PassKind, Role, TexelLayout,
    encode_golden_final, encode_golden_pass, encode_golden_pass_buffers, encode_gpu_image,
    image_flags,
};
use crate::reader::{Bytes, map_file};
use crate::writer::{BlobStats, SectionInput, TraceWriter};
use crate::{Error, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

const BLOB_MAGIC: u32 = 0x424C_474B;
/// Raw bytes decompressed per parallel batch (bounds peak memory).
const BATCH_BYTES: u64 = 768 << 20;

#[derive(Clone, Debug)]
pub struct GoldOptions {
    pub threads: usize,
}

impl Default for GoldOptions {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(8),
        }
    }
}

/// What the gold conversion did.
#[derive(Clone, Debug, Default)]
pub struct GoldReport {
    pub gpu_images: u64,
    pub gpu_subresources: u64,
    pub gpu_subresources_without_data: u64,
    /// GPU-written buffer ranges at capture start (`flushed.txt`).
    pub gpu_buffer_ranges: u64,
    pub gpu: BlobStats,
    pub passes: u64,
    pub flips: u64,
    pub targets: u64,
    pub targets_without_data: u64,
    pub buffer_passes: u64,
    pub buffer_ranges: u64,
    pub buffer_ranges_without_data: u64,
    pub golden: BlobStats,
    pub final_frame: bool,
    pub t_gpu_state: Duration,
    pub t_golden: Duration,
}

/// Whether a capture directory holds golden data.
pub fn has_gold(capture_dir: &Path) -> bool {
    capture_dir.join("gpu-state/images.jsonl").is_file()
        || capture_dir.join("flushed.txt").is_file()
        || capture_dir.join("golden/passes.jsonl").is_file()
        || capture_dir.join("golden/buffers/passes.jsonl").is_file()
}

fn bad(s: impl Into<String>) -> Error {
    Error::Capture(s.into())
}

fn jsonl(path: &Path) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l)
                .map_err(|e| bad(format!("{}: line {}: {e}", path.display(), i + 1)))
        })
        .collect()
}

fn num(v: &Value, k: &str) -> u64 {
    match &v[k] {
        Value::Number(n) => n.as_u64().unwrap_or(0),
        Value::String(s) => parse_u64(s).unwrap_or(0),
        Value::Bool(b) => u64::from(*b),
        _ => 0,
    }
}

fn int(v: &Value, k: &str) -> i64 {
    v[k].as_i64().unwrap_or(-1)
}

fn u32f(v: &Value, k: &str) -> u32 {
    u32::try_from(num(v, k)).unwrap_or(u32::MAX)
}

fn flag(v: &Value, k: &str) -> bool {
    v[k].as_bool().unwrap_or(false)
}

fn parse_u64(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn hex_hash(v: &Value, k: &str) -> Option<u64> {
    v[k].as_str().and_then(|s| u64::from_str_radix(s, 16).ok())
}

fn layout(s: &Value) -> TexelLayout {
    TexelLayout {
        level: u32f(s, "level"),
        base_layer: u32f(s, "base_layer"),
        layers: u32f(s, "layers").max(1),
        width: u32f(s, "width"),
        height: u32f(s, "height"),
        depth: u32f(s, "depth").max(1),
        texel_bytes: u32f(s, "texel_bytes"),
        block_w: u32f(s, "block_w").max(1),
        block_h: u32f(s, "block_h").max(1),
        row_bytes: u32f(s, "row_bytes"),
    }
}

/// Decompresses the blob at `offset` of a source data file.
pub fn read_source_blob(data: &[u8], offset: u64) -> Result<Vec<u8>> {
    let at = |o: u64, n: usize| -> Result<&[u8]> {
        usize::try_from(o)
            .ok()
            .and_then(|s| data.get(s..s.checked_add(n)?))
            .ok_or_else(|| bad(format!("blob at {offset:#x}: truncated")))
    };
    let h = at(offset, 16)?;
    let magic = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
    let chunks = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
    let mut rawb = [0u8; 8];
    rawb.copy_from_slice(&h[8..16]);
    let raw = u64::from_le_bytes(rawb);
    if magic != BLOB_MAGIC {
        return Err(bad(format!("blob at {offset:#x}: bad magic {magic:#x}")));
    }
    if raw > data.len() as u64 * 4096 {
        return Err(bad(format!("blob at {offset:#x}: implausible size {raw}")));
    }
    let mut out = Vec::with_capacity(raw as usize);
    let mut pos = offset + 16;
    for _ in 0..chunks {
        let c = at(pos, 8)?;
        let craw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
        let packed = u32::from_le_bytes([c[4], c[5], c[6], c[7]]) as usize;
        let frame = at(pos + 8, packed)?;
        let part = zstd::bulk::decompress(frame, craw)
            .map_err(|e| bad(format!("blob at {offset:#x}: zstd: {e}")))?;
        if part.len() != craw {
            return Err(bad(format!("blob at {offset:#x}: chunk size mismatch")));
        }
        out.extend_from_slice(&part);
        pos += 8 + packed as u64;
    }
    if out.len() as u64 != raw {
        return Err(bad(format!("blob at {offset:#x}: size mismatch")));
    }
    Ok(out)
}

/// One blob to copy: source offset, expected raw size and xxh3.
#[derive(Clone, Copy)]
struct Job {
    offset: u64,
    raw: u64,
    xxh3: Option<u64>,
}

/// Decompresses and stores `jobs` (deduplicated by source offset) in parallel batches; returns
/// the data reference per source offset.
fn copy_blobs(
    src: &[u8],
    jobs: &[Job],
    threads: usize,
    mut put: impl FnMut(&[u8]) -> Result<DataRef>,
) -> Result<HashMap<u64, DataRef>> {
    let mut done: HashMap<u64, DataRef> = HashMap::new();
    let mut uniq: Vec<Job> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for j in jobs {
        if seen.insert(j.offset) {
            uniq.push(*j);
        }
    }
    let mut i = 0;
    while i < uniq.len() {
        let mut end = i;
        let mut bytes = 0u64;
        while end < uniq.len() && (end == i || bytes + uniq[end].raw <= BATCH_BYTES) {
            bytes += uniq[end].raw;
            end += 1;
        }
        let batch = &uniq[i..end];
        let per = batch.len().div_ceil(threads.max(1));
        let results: Vec<Result<Vec<u8>>> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .chunks(per.max(1))
                .map(|part| {
                    s.spawn(move || {
                        part.iter()
                            .map(|j| read_source_blob(src, j.offset))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| {
                    h.join()
                        .unwrap_or_else(|_| vec![Err(bad("decompression thread panicked"))])
                })
                .collect()
        });
        for (j, r) in batch.iter().zip(results) {
            let data = r?;
            if data.len() as u64 != j.raw {
                return Err(bad(format!(
                    "blob at {:#x}: {} bytes, index says {}",
                    j.offset,
                    data.len(),
                    j.raw
                )));
            }
            if let Some(x) = j.xxh3
                && hash(&data) != x
            {
                return Err(bad(format!(
                    "blob at {:#x}: xxh3 differs from the index",
                    j.offset
                )));
            }
            done.insert(j.offset, put(&data)?);
        }
        i = end;
    }
    Ok(done)
}

fn map(path: &Path) -> Result<Bytes> {
    map_file(path)
}

/// Adds the capture's `gpu-state/` and `golden/` data to a trace being written.
pub fn add_gold(capture_dir: &Path, w: &mut TraceWriter, opts: &GoldOptions) -> Result<GoldReport> {
    let mut rep = GoldReport::default();
    let t = Instant::now();
    let gs = capture_dir.join("gpu-state");
    if gs.join("images.jsonl").is_file() {
        let imgs = jsonl(&gs.join("images.jsonl"))?;
        let selected: Vec<&Value> = imgs.iter().filter(|i| flag(i, "selected")).collect();
        let ok = |s: &Value| s["status"].as_str() == Some("ok");
        let jobs: Vec<Job> = selected
            .iter()
            .flat_map(|i| i["subresources"].as_array().into_iter().flatten())
            .filter(|s| ok(s))
            .map(|s| Job {
                offset: num(s, "offset"),
                raw: num(s, "raw_bytes"),
                xxh3: hex_hash(s, "xxh3"),
            })
            .collect();
        let refs = if jobs.is_empty() {
            HashMap::new()
        } else {
            let src = map(&gs.join("data.bin"))?;
            copy_blobs(&src, &jobs, opts.threads, |d| w.put_gpu_state_blob(d))?
        };
        for i in selected {
            let f = &i["flags"];
            let mut flags = image_flags::SELECTED;
            for (name, bit) in [
                ("gpu_modified", image_flags::GPU_MODIFIED),
                ("buffer_modified", image_flags::BUFFER_MODIFIED),
                ("cpu_dirty", image_flags::CPU_DIRTY),
                ("render_target", image_flags::RENDER_TARGET),
                ("video_out", image_flags::VIDEO_OUT),
                ("registered", image_flags::REGISTERED),
                ("depth", image_flags::DEPTH),
            ] {
                if flag(f, name) {
                    flags |= bit;
                }
            }
            let k = &i["key"];
            let key = ImageKey {
                address: num(k, "address"),
                size: num(k, "size"),
                stencil_address: num(k, "stencil_address"),
                stencil_size: num(k, "stencil_size"),
                meta_kind: u32f(k, "meta_kind"),
                meta_address: num(k, "meta_address"),
                meta_size: num(k, "meta_size"),
                pixel_format: u32f(k, "pixel_format"),
                guest_format: u32f(k, "guest_format"),
                image_type: u32f(k, "type"),
                width: u32f(k, "width"),
                height: u32f(k, "height"),
                depth: u32f(k, "depth"),
                levels: u32f(k, "levels"),
                layers: u32f(k, "layers"),
                pitch: u32f(k, "pitch"),
                bytes_per_block: u32f(k, "bytes_per_block"),
                samples: u32f(k, "samples"),
                tile_mode: u32f(k, "tile_mode"),
                bgra16: flag(k, "bgra16"),
                tiled_slice_stride: num(k, "tiled_slice_stride"),
                first_tail_level: u32f(k, "first_tail_level"),
            };
            let b = &i["backing"];
            let backing = Backing {
                format: u32f(b, "format"),
                image_type: u32f(b, "image_type"),
                width: u32f(b, "width"),
                height: u32f(b, "height"),
                depth: u32f(b, "depth"),
                levels: u32f(b, "levels"),
                layers: u32f(b, "layers"),
                samples: u32f(b, "samples"),
            };
            let mut subresources = Vec::new();
            for s in i["subresources"].as_array().into_iter().flatten() {
                let status = DataStatus::parse(s["status"].as_str().unwrap_or(""));
                let data = if status == DataStatus::Ok {
                    refs.get(&num(s, "offset"))
                        .copied()
                        .unwrap_or(DataRef::NONE)
                } else {
                    rep.gpu_subresources_without_data += 1;
                    DataRef::NONE
                };
                subresources.push(GpuSubresource {
                    aspect: Aspect::parse(s["aspect"].as_str().unwrap_or("color"))
                        .unwrap_or(Aspect::Color),
                    layout: layout(s),
                    status,
                    data,
                });
            }
            rep.gpu_images += 1;
            rep.gpu_subresources += subresources.len() as u64;
            let img = GpuImage {
                source_id: u32f(i, "id"),
                serial: u32f(i, "serial"),
                flags,
                key,
                backing,
                subresources,
            };
            w.add_gpu_state(SectionInput {
                kind: section_kind::GPU_IMAGE,
                flags: 0,
                frame: 0,
                a: img.key.address,
                payload: encode_gpu_image(&img),
            });
        }
    }
    let flushed = capture_dir.join("flushed.txt");
    if flushed.is_file() {
        let text = std::fs::read_to_string(&flushed).map_err(|e| Error::io(&flushed, e))?;
        let mut ranges = Vec::new();
        for line in text.lines() {
            let mut f = line.split_whitespace();
            if let (Some(a), Some(n)) = (f.next(), f.next())
                && let (Some(a), Some(n)) = (parse_u64(a), parse_u64(n))
            {
                ranges.push((a, n));
            }
        }
        rep.gpu_buffer_ranges = ranges.len() as u64;
        w.add_gpu_state(SectionInput {
            kind: section_kind::GPU_BUFFER_RANGES,
            flags: 0,
            frame: 0,
            a: 0,
            payload: crate::gold::encode_buffer_ranges(&ranges),
        });
    }
    rep.gpu = w.blob_stats().0;
    rep.t_gpu_state = t.elapsed();

    let t = Instant::now();
    let gd = capture_dir.join("golden");
    if gd.join("passes.jsonl").is_file() {
        let passes = jsonl(&gd.join("passes.jsonl"))?;
        let ok = |t: &Value| t["status"].as_str() == Some("ok");
        let jobs: Vec<Job> = passes
            .iter()
            .flat_map(|p| p["targets"].as_array().into_iter().flatten())
            .filter(|t| ok(t))
            .map(|t| Job {
                offset: num(t, "offset"),
                raw: num(t, "raw_bytes"),
                xxh3: hex_hash(t, "xxh3"),
            })
            .collect();
        let refs = if jobs.is_empty() {
            HashMap::new()
        } else {
            let src = map(&gd.join("data.bin"))?;
            copy_blobs(&src, &jobs, opts.threads, |d| w.put_golden_blob(d))?
        };
        for p in &passes {
            let kind = if p["kind"].as_str() == Some("flip") {
                rep.flips += 1;
                PassKind::Flip
            } else {
                rep.passes += 1;
                PassKind::Pass
            };
            let mut targets = Vec::new();
            for t in p["targets"].as_array().into_iter().flatten() {
                let status = DataStatus::parse(t["status"].as_str().unwrap_or(""));
                let data = if status == DataStatus::Ok {
                    refs.get(&num(t, "offset"))
                        .copied()
                        .unwrap_or(DataRef::NONE)
                } else {
                    rep.targets_without_data += 1;
                    DataRef::NONE
                };
                let role = Role::parse(t["role"].as_str().unwrap_or(""))
                    .ok_or_else(|| bad("golden target with an unknown role"))?;
                targets.push(GoldenTarget {
                    role,
                    aspect: Aspect::parse(t["aspect"].as_str().unwrap_or("color"))
                        .unwrap_or(Aspect::Color),
                    slot: u32f(t, "slot"),
                    guest_address: num(t, "guest_address"),
                    stencil_address: num(t, "stencil_address"),
                    guest_format: u32f(t, "guest_format"),
                    view_format: u32f(t, "view_format"),
                    format: if t.get("format").is_some() {
                        u32f(t, "format")
                    } else {
                        0
                    },
                    source_id: u32f(t, "id"),
                    serial: u32f(t, "serial"),
                    guest_width: u32f(t, "guest_width"),
                    guest_height: u32f(t, "guest_height"),
                    layout: layout(t),
                    status,
                    data,
                    dedup: flag(t, "dedup"),
                });
            }
            rep.targets += targets.len() as u64;
            let pass = GoldenPass {
                pass: u32f(p, "pass"),
                frame: u32f(p, "frame"),
                frame_pass: u32f(p, "frame_pass"),
                kind,
                first_op: int(p, "first_op"),
                last_op: int(p, "last_op"),
                opening_op: int(p, "opening_op"),
                end: PassEnd::parse(p["end"].as_str().unwrap_or("")),
                selected: flag(p, "selected"),
                signature: hex_hash(p, "signature").unwrap_or(0),
                flip: p["flip"].as_u64().map_or(u32::MAX, |f| f as u32),
                targets,
            };
            w.add_golden(SectionInput {
                kind: section_kind::GOLDEN_PASS,
                flags: 0,
                frame: pass.frame,
                a: u64::from(pass.pass),
                payload: encode_golden_pass(&pass),
            });
        }
        let fin = gd.join("final.json");
        if fin.is_file() {
            let text = std::fs::read_to_string(&fin).map_err(|e| Error::io(&fin, e))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| bad(format!("{}: {e}", fin.display())))?;
            if v["pass"].is_u64() && v["targets"].as_array().is_some_and(|t| !t.is_empty()) {
                w.add_golden(SectionInput {
                    kind: section_kind::GOLDEN_FINAL,
                    flags: 0,
                    frame: u32f(&v, "frame"),
                    a: num(&v, "pass"),
                    payload: encode_golden_final(u32f(&v, "pass"), 0),
                });
                rep.final_frame = true;
            }
        }
    }
    let bd = gd.join("buffers");
    if bd.join("passes.jsonl").is_file() {
        let bpasses = jsonl(&bd.join("passes.jsonl"))?;
        let ok = |r: &Value| r["status"].as_str() == Some("ok");
        let jobs: Vec<Job> = bpasses
            .iter()
            .flat_map(|p| p["ranges"].as_array().into_iter().flatten())
            .filter(|r| ok(r))
            .map(|r| Job {
                offset: num(r, "offset"),
                raw: num(r, "size"),
                xxh3: hex_hash(r, "xxh3"),
            })
            .collect();
        let refs = if jobs.is_empty() {
            HashMap::new()
        } else {
            let src = map(&bd.join("data.bin"))?;
            copy_blobs(&src, &jobs, opts.threads, |d| w.put_golden_blob(d))?
        };
        for p in &bpasses {
            let mut ranges = Vec::new();
            for r in p["ranges"].as_array().into_iter().flatten() {
                let status = DataStatus::parse(r["status"].as_str().unwrap_or(""));
                let data = if status == DataStatus::Ok {
                    refs.get(&num(r, "offset"))
                        .copied()
                        .unwrap_or(DataRef::NONE)
                } else {
                    rep.buffer_ranges_without_data += 1;
                    DataRef::NONE
                };
                let writer_ops: Vec<u64> = r["writer_ops"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_u64)
                    .collect();
                ranges.push(GoldenBufferRange {
                    address: num(r, "address"),
                    size: num(r, "size"),
                    writer_ops,
                    status,
                    data,
                    dedup: flag(r, "dedup"),
                });
            }
            rep.buffer_passes += 1;
            rep.buffer_ranges += ranges.len() as u64;
            let pb = GoldenPassBuffers {
                pass: u32f(p, "pass"),
                frame: u32f(p, "frame"),
                frame_pass: u32f(p, "frame_pass"),
                first_op: int(p, "first_op"),
                last_op: int(p, "last_op"),
                end: PassEnd::parse(p["end"].as_str().unwrap_or("")),
                selected: flag(p, "selected"),
                ranges,
            };
            w.add_golden(SectionInput {
                kind: section_kind::GOLDEN_PASS_BUFFERS,
                flags: 0,
                frame: pb.frame,
                a: u64::from(pb.pass),
                payload: encode_golden_pass_buffers(&pb),
            });
        }
    }
    rep.golden = w.blob_stats().1;
    rep.t_golden = t.elapsed();
    Ok(rep)
}
