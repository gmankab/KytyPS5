//! Typed access to the call records of `calls.bin`.

use crate::Error;
use crate::format::{
    CALL_HEADER_SIZE, CallHeader, CallKind, VideoOutKind, WAIT_SIZE, Wait, iter_pages,
};
use crate::index::decompress;

/// The int64 arguments of a call record (unaligned, borrowed from the mapped file).
#[derive(Clone, Copy, Debug)]
pub struct Args<'a>(&'a [u8]);

impl<'a> Args<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 8
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, i: usize) -> Option<i64> {
        let b = self.0.get(i * 8..i * 8 + 8)?;
        Some(i64::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn iter(&self) -> impl Iterator<Item = i64> + 'a {
        self.0
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
    }
}

/// A shader the guest had mapped (sceAgcCreateShader), as recorded by a Shader call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderMapping {
    /// Guest address of the shader header / code.
    pub address: u64,
    /// KytyPS5 `ShaderBinaryType`: 0 cs, 1 ps, 2 gs, 3 hs, ...
    pub shader_type: u32,
    pub user_data: u64,
    pub input_semantics: u64,
    pub num_input_semantics: u32,
    pub code_size_bytes: u32,
    pub scratch_size_dwords: u32,
    /// `ShaderCodeHash` taken at registration (8th argument; captures before it lack it).
    pub code_hash: Option<u64>,
}

/// A call record, decoded by kind.
#[derive(Clone, Copy, Debug)]
pub enum Call<'a> {
    /// Guest pages the CPU changed since the previous call (applied before the next call).
    Memory {
        raw_bytes: u64,
    },
    /// A command buffer submission. `queue`: 0 graphics, 0x20.. compute.
    Submit {
        queue: u32,
        address: u64,
        dwords: u32,
    },
    /// The guest released the REWIND packet at `rewind` (sceAgcRewindPatchSetRewindState):
    /// the GPU continues with the INDIRECT_BUFFER after it.
    ReleaseRewind {
        rewind: u64,
    },
    /// sceAgcSuspendPoint: the guest's frame boundary.
    SuspendPoint,
    VideoOut {
        kind: VideoOutKind,
        args: Args<'a>,
    },
    /// A flip happened (flip count since the game started).
    FrameEnd {
        flip: u64,
    },
    /// The capture started (flip count).
    Start {
        flip: u64,
    },
    End,
    Shader(ShaderMapping),
    /// A record of a known kind with too few arguments, or an unknown kind.
    Other {
        kind: CallKind,
        args: Args<'a>,
    },
}

/// One record of `calls.bin`, borrowed from the mapped file.
#[derive(Clone, Copy, Debug)]
pub struct CallRecord<'a> {
    /// Position in `calls.bin` (0-based); the key for [`crate::Capture::memory_at`].
    pub index: u32,
    pub header: CallHeader,
    args: &'a [u8],
    waits: &'a [u8],
    blob: &'a [u8],
}

impl<'a> CallRecord<'a> {
    pub(crate) fn parse(index: u32, bytes: &'a [u8]) -> Result<Self, Error> {
        let header = CallHeader::parse(bytes)?;
        let args_len = header.arg_count as usize * 8;
        let waits_len = header.wait_count as usize * WAIT_SIZE;
        let blob_len = if header.blob_raw != 0 {
            header.blob_packed as usize
        } else {
            0
        };
        let need = CALL_HEADER_SIZE + args_len + waits_len + blob_len;
        if bytes.len() < need {
            return Err(Error::Format(format!(
                "calls.bin: record {index} truncated"
            )));
        }
        let a = CALL_HEADER_SIZE;
        let w = a + args_len;
        let b = w + waits_len;
        Ok(Self {
            index,
            header,
            args: &bytes[a..w],
            waits: &bytes[w..b],
            blob: &bytes[b..b + blob_len],
        })
    }

    pub fn kind(&self) -> CallKind {
        self.header.kind
    }

    pub fn args(&self) -> Args<'a> {
        Args(self.args)
    }

    pub fn waits(&self) -> impl Iterator<Item = Wait> + 'a {
        self.waits.chunks_exact(WAIT_SIZE).map(Wait::parse)
    }

    /// The packed (zstd) blob bytes, empty when the record has none.
    pub fn packed_blob(&self) -> &'a [u8] {
        self.blob
    }

    /// Decompresses the blob (memory pages, or video out data).
    pub fn blob(&self) -> Result<Vec<u8>, Error> {
        if self.header.blob_raw == 0 {
            return Ok(Vec::new());
        }
        decompress(self.blob, self.header.blob_raw as usize)
    }

    /// For a memory record: the number of pages and bytes it writes (decompresses the blob).
    pub fn memory_pages(&self) -> Result<(u64, u64), Error> {
        let blob = self.blob()?;
        let (mut pages, mut bytes) = (0u64, 0u64);
        for p in iter_pages(&blob) {
            let p = p?;
            pages += 1;
            bytes += p.data.len() as u64;
        }
        Ok((pages, bytes))
    }

    /// The record decoded by kind.
    pub fn call(&self) -> Call<'a> {
        let args = self.args();
        let a = |i| args.get(i);
        let other = Call::Other {
            kind: self.header.kind,
            args,
        };
        match self.header.kind {
            CallKind::Memory => Call::Memory {
                raw_bytes: self.header.blob_raw,
            },
            CallKind::Submit => match (a(0), a(1), a(2)) {
                (Some(q), Some(addr), Some(dw)) => Call::Submit {
                    queue: q as u32,
                    address: addr as u64,
                    dwords: dw as u32,
                },
                _ => other,
            },
            CallKind::ReleaseRewind => match a(0) {
                Some(p) => Call::ReleaseRewind { rewind: p as u64 },
                None => other,
            },
            CallKind::SuspendPoint => Call::SuspendPoint,
            CallKind::VideoOut => match a(0) {
                Some(k) => Call::VideoOut {
                    kind: VideoOutKind::from_raw(k),
                    args: Args(&self.args[8.min(self.args.len())..]),
                },
                None => other,
            },
            CallKind::FrameEnd => Call::FrameEnd {
                flip: a(0).unwrap_or(0) as u64,
            },
            CallKind::Start => Call::Start {
                flip: a(0).unwrap_or(0) as u64,
            },
            CallKind::End => Call::End,
            CallKind::Shader => {
                if args.len() < 7 {
                    return other;
                }
                Call::Shader(ShaderMapping {
                    address: a(0).unwrap() as u64,
                    shader_type: a(1).unwrap() as u32,
                    user_data: a(2).unwrap() as u64,
                    input_semantics: a(3).unwrap() as u64,
                    num_input_semantics: a(4).unwrap() as u32,
                    code_size_bytes: a(5).unwrap() as u32,
                    scratch_size_dwords: a(6).unwrap() as u32,
                    code_hash: a(7).map(|h| h as u64),
                })
            }
            CallKind::Unknown(_) => other,
        }
    }
}
