//! Writes small synthetic captures in KytyPS5's format, for tests (here and in other crates).

use crate::format::{
    self, CallHeader, CallKind, Header, PAGE_HEADER_SIZE, PhysicalBlock, RangeInfo, RangeType,
};
use std::io;
use std::path::Path;

/// One call to write.
#[derive(Clone, Debug)]
pub enum SynthCall {
    /// Pages (address, bytes) the CPU wrote.
    Memory(Vec<(u64, Vec<u8>)>),
    Submit {
        queue: u32,
        address: u64,
        dwords: u32,
    },
    ReleaseRewind(u64),
    SuspendPoint,
    FrameEnd(u64),
    Start(u64),
    End,
    Shader([i64; 7]),
    /// A Shader call with the registration-time code hash (8th argument).
    ShaderHashed([i64; 8]),
    VideoOut {
        kind: i64,
        args: Vec<i64>,
        blob: Vec<u8>,
    },
}

/// A synthetic capture: ranges with initial contents and a call list.
#[derive(Clone, Debug)]
pub struct SynthCapture {
    pub ranges: Vec<(RangeInfo, Vec<u8>)>,
    pub physical: Vec<PhysicalBlock>,
    pub calls: Vec<SynthCall>,
    /// Snapshot chunk size (KytyPS5 uses 1 MiB; tests use small ones to cross chunk borders).
    pub chunk_bytes: u64,
    pub frames: u64,
}

impl Default for SynthCapture {
    fn default() -> Self {
        Self {
            ranges: Vec::new(),
            physical: Vec::new(),
            calls: Vec::new(),
            chunk_bytes: format::CHUNK_BYTES,
            frames: 1,
        }
    }
}

/// A CPU-writable direct range.
pub fn direct_range(start: u64, size: u64, offset: u64) -> RangeInfo {
    RangeInfo {
        start,
        size,
        offset,
        protection: 0x33,
        memory_type: 0,
        kind: RangeType::Direct,
    }
}

impl SynthCapture {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a range; `contents` shorter than the range is zero-padded.
    pub fn add_range(&mut self, range: RangeInfo, mut contents: Vec<u8>) -> &mut Self {
        contents.resize(range.size as usize, 0);
        self.ranges.push((range, contents));
        self
    }

    pub fn push(&mut self, call: SynthCall) -> &mut Self {
        self.calls.push(call);
        self
    }

    /// Writes header.json, ranges.bin, snapshot.bin and calls.bin into `dir`.
    pub fn write(&self, dir: &Path) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let infos: Vec<RangeInfo> = self.ranges.iter().map(|(r, _)| *r).collect();
        std::fs::write(
            dir.join("ranges.bin"),
            format::write_ranges(&infos, &self.physical),
        )?;

        let mut snapshot = Vec::new();
        for (r, data) in &self.ranges {
            let mut off = 0u64;
            while off < r.size {
                let n = self.chunk_bytes.min(r.size - off) as usize;
                let raw = &data[off as usize..off as usize + n];
                let packed = if raw.iter().all(|b| *b == 0) {
                    Vec::new()
                } else {
                    zstd::bulk::compress(raw, 1)?
                };
                snapshot.extend_from_slice(&(r.start + off).to_le_bytes());
                snapshot.extend_from_slice(&(n as u32).to_le_bytes());
                snapshot.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                snapshot.extend_from_slice(&packed);
                off += n as u64;
            }
        }
        std::fs::write(dir.join("snapshot.bin"), &snapshot)?;

        let mut calls = Vec::new();
        for (i, c) in self.calls.iter().enumerate() {
            let (kind, args, waits, blob): (CallKind, Vec<i64>, Vec<[u8; 16]>, Vec<u8>) = match c {
                SynthCall::Memory(pages) => {
                    let mut blob = Vec::new();
                    for (addr, bytes) in pages {
                        blob.extend_from_slice(&addr.to_le_bytes());
                        blob.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                        blob.extend_from_slice(&0u32.to_le_bytes());
                        blob.extend_from_slice(bytes);
                    }
                    debug_assert!(pages.is_empty() || blob.len() > PAGE_HEADER_SIZE);
                    let mut wait = [0u8; 16];
                    wait[4..8].copy_from_slice(&1u32.to_le_bytes());
                    wait[8..16].copy_from_slice(&(i as u64).to_le_bytes());
                    (CallKind::Memory, vec![], vec![wait], blob)
                }
                SynthCall::Submit {
                    queue,
                    address,
                    dwords,
                } => (
                    CallKind::Submit,
                    vec![i64::from(*queue), *address as i64, i64::from(*dwords)],
                    vec![[0u8; 16]],
                    vec![],
                ),
                SynthCall::ReleaseRewind(p) => {
                    (CallKind::ReleaseRewind, vec![*p as i64], vec![], vec![])
                }
                SynthCall::SuspendPoint => (CallKind::SuspendPoint, vec![], vec![], vec![]),
                SynthCall::FrameEnd(f) => (CallKind::FrameEnd, vec![*f as i64], vec![], vec![]),
                SynthCall::Start(f) => (CallKind::Start, vec![*f as i64], vec![], vec![]),
                SynthCall::End => (CallKind::End, vec![], vec![], vec![]),
                SynthCall::Shader(a) => (CallKind::Shader, a.to_vec(), vec![], vec![]),
                SynthCall::ShaderHashed(a) => (CallKind::Shader, a.to_vec(), vec![], vec![]),
                SynthCall::VideoOut { kind, args, blob } => {
                    let mut a = vec![*kind];
                    a.extend_from_slice(args);
                    (CallKind::VideoOut, a, vec![], blob.clone())
                }
            };
            let packed = if blob.is_empty() {
                Vec::new()
            } else {
                zstd::bulk::compress(&blob, 1)?
            };
            CallHeader {
                kind,
                ordinal: i as u64 + 1,
                time_ns: i as u64 * 1000,
                arg_count: args.len() as u32,
                wait_count: waits.len() as u32,
                blob_raw: blob.len() as u64,
                blob_packed: packed.len() as u64,
            }
            .write(&mut calls);
            for a in &args {
                calls.extend_from_slice(&a.to_le_bytes());
            }
            for w in &waits {
                calls.extend_from_slice(w);
            }
            calls.extend_from_slice(&packed);
        }
        std::fs::write(dir.join("calls.bin"), &calls)?;

        let header = Header {
            magic: "kyty-frame-capture".into(),
            version: 2,
            start_flip: 1,
            frames: self.frames,
            calls: self.calls.len() as u64,
            ranges: self.ranges.len() as u64,
            guest_bytes: infos.iter().map(|r| r.size).sum(),
            snapshot_bytes: snapshot.len() as u64,
            call_bytes: calls.len() as u64,
            reference_width: None,
            reference_height: None,
        };
        std::fs::write(dir.join("header.json"), header.to_json())?;
        Ok(())
    }
}
