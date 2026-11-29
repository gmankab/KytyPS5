//! Breadcrumbs: marker begin/end sequence numbers written by the GPU into host-visible memory,
//! readable after a device loss to find the last region that started and the last that finished.
//! Debug-utils object names and command labels are in [`crate::Context::name_object`] and
//! [`crate::Recorder::begin_label`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

use crate::commands::{MemoryDependency, Recorder};
use crate::context::Context;
use crate::error::VkError;
use crate::memory::{Buffer, BufferDesc, MemoryClass};

/// What the GPU last wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreadcrumbState {
    /// Sequence number and marker of the last region whose begin executed.
    pub last_begun: (u32, u32),
    /// Sequence number and marker of the last region whose end executed (all prior work done).
    pub last_ended: (u32, u32),
    /// Names of those markers.
    pub begun_name: Option<String>,
    pub ended_name: Option<String>,
}

/// A breadcrumb buffer. Markers are written outside rendering instances (transfer writes).
/// `end` waits for all prior work with a full barrier: a diagnostic mode, not free.
pub struct Breadcrumbs {
    buf: Buffer,
    next_seq: AtomicU32,
    names: Mutex<Vec<String>>,
}

// vkCmdUpdateBuffer executes in the CLEAR stage (synchronization2), not COPY: the barriers
// name ALL_TRANSFER so sync validation sees the breadcrumb writes ordered.
const ALL_TO_COPY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::MEMORY_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

const COPY_TO_COPY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

impl Breadcrumbs {
    pub fn new(ctx: &Context, name: &str) -> Result<Self, VkError> {
        let mut buf = Buffer::new(
            ctx,
            &BufferDesc {
                name,
                size: 16,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )?;
        buf.write(0, &[0u8; 16])?;
        Ok(Self {
            buf,
            next_seq: AtomicU32::new(1),
            names: Mutex::new(Vec::new()),
        })
    }

    /// Registers a marker name; returns its id.
    pub fn register(&self, name: &str) -> u32 {
        let mut g = match self.names.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        g.push(name.to_string());
        (g.len() - 1) as u32
    }

    fn write(
        &self,
        rec: &mut Recorder<'_>,
        offset: u64,
        seq: u32,
        id: u32,
        dep: MemoryDependency,
    ) -> Result<(), VkError> {
        let mut d = [0u8; 8];
        d[..4].copy_from_slice(&seq.to_le_bytes());
        d[4..].copy_from_slice(&id.to_le_bytes());
        rec.memory_barrier(dep);
        rec.update_buffer(&self.buf, offset, &d)
    }

    /// Marks the start of region `id`; returns its sequence number for [`Self::end`].
    pub fn begin(&self, rec: &mut Recorder<'_>, id: u32) -> Result<u32, VkError> {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        self.write(rec, 0, seq, id, COPY_TO_COPY)?;
        Ok(seq)
    }

    /// The next sequence number `begin` hands out: sequence numbers in `[a, b)` of two calls
    /// were issued while recording between them (which work a read-back state belongs to).
    pub fn issued(&self) -> u32 {
        self.next_seq.load(Ordering::Relaxed)
    }

    /// Marks the end of region `id` after all prior work has completed.
    pub fn end(&self, rec: &mut Recorder<'_>, id: u32, seq: u32) -> Result<(), VkError> {
        self.write(rec, 8, seq, id, ALL_TO_COPY)
    }

    /// Reads what the GPU wrote (works after a device loss: the memory stays mapped).
    pub fn read(&self) -> Result<BreadcrumbState, VkError> {
        let b = self.buf.read(0, 16)?;
        let w = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let names = match self.names.lock() {
            Ok(g) => g.clone(),
            Err(e) => e.into_inner().clone(),
        };
        let name = |id: u32, seq: u32| {
            if seq == 0 {
                None
            } else {
                names.get(id as usize).cloned()
            }
        };
        Ok(BreadcrumbState {
            last_begun: (w(0), w(4)),
            last_ended: (w(8), w(12)),
            begun_name: name(w(4), w(0)),
            ended_name: name(w(12), w(8)),
        })
    }
}
