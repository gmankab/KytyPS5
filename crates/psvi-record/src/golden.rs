//! Golden pass data of a capture (KytyPS5 `KYTY_PSVI_GOLD` format version 1): the pass index
//! (`golden/passes.jsonl`), the gpu-state image index (`gpu-state/images.jsonl`), the chunked
//! zstd blobs of `data.bin`, texel decoding for comparison, image metrics and a small PNG
//! writer for diff images. Paths come from the caller (CLI / environment), never from here.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Deserialize;

use crate::RecordError;

fn err(s: impl Into<String>) -> RecordError {
    RecordError::Other(s.into())
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or(0)
}

/// One target image of a golden pass.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct PassTarget {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub slot: u32,
    #[serde(default)]
    pub aspect: String,
    #[serde(default)]
    pub guest_address: String,
    #[serde(default)]
    pub view_format_name: String,
    /// Backing `VkFormat` value.
    #[serde(default)]
    pub format: i32,
    #[serde(default)]
    pub format_name: String,
    #[serde(default)]
    pub level: u32,
    #[serde(default)]
    pub base_layer: u32,
    #[serde(default)]
    pub layers: u32,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub texel_bytes: u32,
    #[serde(default)]
    pub block_w: u32,
    #[serde(default)]
    pub row_bytes: u64,
    #[serde(default)]
    pub raw_bytes: u64,
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub status: String,
}

impl PassTarget {
    pub fn address(&self) -> u64 {
        hex(&self.guest_address)
    }
    pub fn ok(&self) -> bool {
        self.status == "ok"
    }
}

/// One golden pass.
#[derive(Clone, Debug, Deserialize)]
pub struct Pass {
    pub pass: u32,
    pub frame: u32,
    pub frame_pass: u32,
    pub kind: String,
    pub first_op: i64,
    pub last_op: i64,
    pub opening_op: i64,
    pub end: String,
    pub targets: Vec<PassTarget>,
}

impl Pass {
    pub fn op_count(&self) -> i64 {
        (self.last_op - self.first_op + 1).max(0)
    }
}

/// The golden set of a capture directory.
pub struct Golden {
    pub passes: Vec<Pass>,
    data: std::fs::File,
}

impl Golden {
    pub fn open(capture: &Path) -> Result<Golden, RecordError> {
        let dir = capture.join("golden");
        let text = std::fs::read_to_string(dir.join("passes.jsonl"))
            .map_err(|e| err(format!("passes.jsonl: {e}")))?;
        let mut passes = Vec::new();
        for (i, l) in text.lines().enumerate() {
            if l.trim().is_empty() {
                continue;
            }
            passes.push(
                serde_json::from_str::<Pass>(l)
                    .map_err(|e| err(format!("passes.jsonl line {}: {e}", i + 1)))?,
            );
        }
        let data = std::fs::File::open(dir.join("data.bin"))
            .map_err(|e| err(format!("golden data.bin: {e}")))?;
        Ok(Golden { passes, data })
    }

    /// The raw texels of a target image.
    pub fn image(&mut self, t: &PassTarget) -> Result<Vec<u8>, RecordError> {
        let v = read_blob(&mut self.data, t.offset)?;
        if v.len() as u64 != t.raw_bytes {
            return Err(err(format!(
                "blob at {:#x}: {} bytes, index says {}",
                t.offset,
                v.len(),
                t.raw_bytes
            )));
        }
        Ok(v)
    }

    /// The most recent pass before `pass` that has a readable target at the same guest address,
    /// aspect, format and mip: its image is the state the target had when `pass` began (the
    /// targets of a pass are read at its end).
    pub fn previous_image(&self, pass: u32, t: &PassTarget) -> Option<(u32, PassTarget)> {
        self.passes
            .iter()
            .filter(|p| p.pass < pass && p.kind == "pass")
            .rev()
            .find_map(|p| {
                p.targets
                    .iter()
                    .find(|o| {
                        o.ok()
                            && o.address() == t.address()
                            && o.aspect == t.aspect
                            && o.format == t.format
                            && o.level == t.level
                            && o.width == t.width
                            && o.height == t.height
                            && o.base_layer == t.base_layer
                    })
                    .map(|o| (p.pass, o.clone()))
            })
    }
}

/// Reads one chunked zstd blob (`KGLB`) at `offset`.
pub fn read_blob<R: Read + Seek>(r: &mut R, offset: u64) -> Result<Vec<u8>, RecordError> {
    let io = |e: std::io::Error| err(format!("blob: {e}"));
    r.seek(SeekFrom::Start(offset)).map_err(io)?;
    let mut h = [0u8; 16];
    r.read_exact(&mut h).map_err(io)?;
    let magic = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
    if magic != 0x424C_474B {
        return Err(err(format!("blob at {offset:#x}: bad magic {magic:#x}")));
    }
    let chunks = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
    let raw = u64::from_le_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]);
    if raw > 1 << 34 {
        return Err(err("blob larger than 16 GiB"));
    }
    let mut out = Vec::with_capacity(raw as usize);
    for _ in 0..chunks {
        let mut ch = [0u8; 8];
        r.read_exact(&mut ch).map_err(io)?;
        let craw = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize;
        let packed = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as usize;
        if craw > 4 << 20 || packed > 8 << 20 {
            return Err(err("blob chunk too large"));
        }
        let mut p = vec![0u8; packed];
        r.read_exact(&mut p).map_err(io)?;
        let d = zstd::bulk::decompress(&p, craw).map_err(io)?;
        if d.len() != craw {
            return Err(err("blob chunk size mismatch"));
        }
        out.extend_from_slice(&d);
    }
    if out.len() as u64 != raw {
        return Err(err("blob total size mismatch"));
    }
    Ok(out)
}

// ------------------------------------------------------------------ texels and metrics

fn f16(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn f11(v: u32, mbits: u32) -> f32 {
    let e = ((v >> mbits) & 0x1f) as i32;
    let m = (v & ((1 << mbits) - 1)) as f32;
    let scale = (1u32 << mbits) as f32;
    match e {
        0 => m / scale * 2f32.powi(-14),
        31 => f32::INFINITY,
        _ => (1.0 + m / scale) * 2f32.powi(e - 15),
    }
}

/// Channels of one texel as floats (`None` for formats not decoded here). Raw `VkFormat` values.
pub fn decode_texel(format: i32, b: &[u8]) -> Option<([f32; 4], usize)> {
    let u = |i: usize| f32::from(b[i]) / 255.0;
    let w16 = |i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let w32 = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    Some(match format {
        37 | 43 => ([u(0), u(1), u(2), u(3)], 4), // R8G8B8A8 unorm / srgb (raw codes)
        44 | 50 => ([u(2), u(1), u(0), u(3)], 4), // B8G8R8A8
        9 => ([u(0), 0.0, 0.0, 1.0], 1),          // R8 unorm
        16 => ([u(0), u(1), 0.0, 1.0], 2),        // R8G8 unorm
        64 => {
            let v = w32(0);
            (
                [
                    (v & 1023) as f32 / 1023.0,
                    ((v >> 10) & 1023) as f32 / 1023.0,
                    ((v >> 20) & 1023) as f32 / 1023.0,
                    (v >> 30) as f32 / 3.0,
                ],
                4,
            )
        }
        76 => ([f16(w16(0)), 0.0, 0.0, 1.0], 2), // R16 sfloat
        83 => ([f16(w16(0)), f16(w16(1)), 0.0, 1.0], 4), // R16G16 sfloat
        97 => ([f16(w16(0)), f16(w16(1)), f16(w16(2)), f16(w16(3))], 8), // R16G16B16A16 sfloat
        70 => ([f32::from(w16(0)) / 65535.0, 0.0, 0.0, 1.0], 2), // R16 unorm
        124 => ([f32::from(w16(0)) / 65535.0, 0.0, 0.0, 1.0], 2), // D16
        100 | 126 | 130 => ([f32::from_bits(w32(0)), 0.0, 0.0, 1.0], 4), // R32 / D32 (depth aspect)
        103 => (
            [f32::from_bits(w32(0)), f32::from_bits(w32(1)), 0.0, 1.0],
            8,
        ),
        109 => (
            [
                f32::from_bits(w32(0)),
                f32::from_bits(w32(1)),
                f32::from_bits(w32(2)),
                f32::from_bits(w32(3)),
            ],
            16,
        ),
        122 => {
            let v = w32(0);
            (
                [
                    f11(v & 0x7ff, 6),
                    f11((v >> 11) & 0x7ff, 6),
                    f11(v >> 22, 5),
                    1.0,
                ],
                4,
            )
        }
        _ => return None,
    })
}

/// Comparison of two images of one format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metrics {
    pub texels: u64,
    pub identical: bool,
    pub differing_texels: u64,
    /// Over decoded channels (clamped to [0, 1] for the PSNR); raw-byte metrics when the format
    /// is not decoded.
    pub max_diff: f64,
    pub mean_diff: f64,
    pub psnr: f64,
    pub decoded: bool,
}

/// Compares `a` with `b` (raw texels, `w x h`, tightly packed rows of `row_bytes`), and builds an
/// 8-bit diff image (max channel difference scaled by `scale`).
pub fn compare(
    format: i32,
    texel_bytes: usize,
    w: u32,
    h: u32,
    a: &[u8],
    b: &[u8],
    scale: f64,
) -> (Metrics, Vec<u8>) {
    let n = (w as usize) * (h as usize);
    let mut m = Metrics {
        texels: n as u64,
        ..Default::default()
    };
    let mut diff = vec![0u8; n];
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0u64;
    let decodable = decode_texel(format, &[0u8; 16]).is_some_and(|(_, tb)| tb == texel_bytes);
    m.decoded = decodable;
    for i in 0..n {
        let (x, y) = (
            &a[i * texel_bytes..(i + 1) * texel_bytes],
            &b[i * texel_bytes..(i + 1) * texel_bytes],
        );
        if x == y {
            cnt += if decodable { 4 } else { texel_bytes as u64 };
            continue;
        }
        m.differing_texels += 1;
        let mut dmax = 0.0f64;
        if decodable {
            let (Some((p, _)), Some((q, _))) = (decode_texel(format, x), decode_texel(format, y))
            else {
                continue;
            };
            for c in 0..4 {
                let (p, q) = (f64::from(p[c]), f64::from(q[c]));
                let d = if p.is_nan() && q.is_nan() {
                    0.0
                } else if p.is_finite() && q.is_finite() {
                    (p - q).abs()
                } else {
                    1.0
                };
                dmax = dmax.max(d);
                sum += d;
                let dc = (p.clamp(0.0, 1.0) - q.clamp(0.0, 1.0)).abs();
                sq += dc * dc;
                cnt += 1;
            }
        } else {
            for (p, q) in x.iter().zip(y) {
                let d = f64::from(p.abs_diff(*q)) / 255.0;
                dmax = dmax.max(d);
                sum += d;
                sq += d * d;
                cnt += 1;
            }
        }
        m.max_diff = m.max_diff.max(dmax);
        diff[i] = (dmax * 255.0 * scale).clamp(1.0, 255.0) as u8;
    }
    m.identical = m.differing_texels == 0;
    m.mean_diff = if cnt == 0 { 0.0 } else { sum / cnt as f64 };
    let mse = if cnt == 0 { 0.0 } else { sq / cnt as f64 };
    m.psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    (m, diff)
}

// ------------------------------------------------------------------ PNG (stored deflate)

fn crc32(data: &[u8], mut c: u32) -> u32 {
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    c
}

/// An 8-bit greyscale PNG with uncompressed (stored) deflate blocks.
pub fn png_gray(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * w as usize..(y + 1) * w as usize]);
    }
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65535).peekable();
    while let Some(c) = chunks.next() {
        z.push(u8::from(chunks.peek().is_none()));
        z.extend_from_slice(&(c.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        z.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut chunk = |ty: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(data);
        let c = crc32(data, crc32(ty, 0xffff_ffff)) ^ 0xffff_ffff;
        out.extend_from_slice(&c.to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_roundtrip_and_metrics() {
        let raw: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let packed = zstd::bulk::compress(&raw, 1).unwrap();
        let mut b = Vec::new();
        b.extend_from_slice(&0x424C_474Bu32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        b.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        b.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        b.extend_from_slice(&packed);
        let v = read_blob(&mut std::io::Cursor::new(b), 0).unwrap();
        assert_eq!(v, raw);
        let a = vec![10u8; 16];
        let mut c = a.clone();
        c[5] = 20;
        let (m, d) = compare(37, 4, 2, 2, &a, &c, 1.0);
        assert!(!m.identical && m.differing_texels == 1 && d[1] > 0);
        assert!((f16(0x3c00) - 1.0).abs() < 1e-6);
        let p = png_gray(3, 2, &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&p[1..4], b"PNG");
    }
}
