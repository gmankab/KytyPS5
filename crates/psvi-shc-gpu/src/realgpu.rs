//! Device side of the real-input runs: the case's arena on the device, the reference's layout
//! with every declared element bound to an arena range, one dispatch per submit (reset copy,
//! dispatch between timestamps, readback copy as separate submits).

use std::sync::Arc;
use std::time::{Duration, Instant};

use psvi_vk::{
    Buffer, BufferDesc, Descriptor, DescriptorPool, DescriptorSet, Layout, MemoryClass, MemoryDependency, TimestampPool, vk,
};

use crate::real::Prepared;
use crate::reflect::{DescKind, Reflection};
use crate::run::{Gpu, RefFacts, SLOW_DISPATCH, SUBMIT_TIMEOUT, count_of, vk_type};
use crate::{Error, Result};

/// The layout both modules share (the reference's), refusing what this step does not bind.
pub fn real_layout(gpu: &Gpu, rr: &Reflection, or: &Reflection, facts: &RefFacts) -> Result<(Arc<Layout>, u32)> {
    if let Some((k, b)) = rr.bindings.iter().find(|(_, b)| !b.kind.is_buffer()) {
        return Err(Error::Refused(format!("non-buffer binding {k:?} {:?}", b.kind)));
    }
    if rr.bindings.keys().any(|k| k.0 != 0) {
        return Err(Error::Refused("bindings outside set 0".into()));
    }
    let push_bytes = rr.push_bytes.max(or.push_bytes).min(gpu.ctx.caps().limits.max_push_constants_size);
    Ok((gpu.layout(rr, facts, vk::ShaderStageFlags::COMPUTE, push_bytes)?, push_bytes))
}

/// Device objects of one case.
pub struct RealSetup {
    pub layout: Arc<Layout>,
    sets: Vec<DescriptorSet>,
    upload: Buffer,
    work: Buffer,
    rb: Buffer,
    push: Vec<u8>,
    pub groups: [u32; 3],
    pub size: u64,
}

/// One dispatch's outcome.
pub struct Timed {
    pub wall: Duration,
    pub gpu_ns: Option<f64>,
}

impl Gpu {
    /// Uploads the case's arena and binds every element the reference declares (elements the op
    /// leaves unbound get the zero tail).
    pub fn real_setup(&mut self, layout: &Arc<Layout>, push_bytes: u32, rr: &Reflection, facts: &RefFacts, p: &Prepared) -> Result<RealSetup> {
        let layout = Arc::clone(layout);
        let size = p.arena.len() as u64;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let mk = |name: &'static str, class: MemoryClass| {
            Buffer::new(&self.ctx, &BufferDesc { name, size, usage, class })
        };
        let mut upload = mk("shc-gpu.real.upload", MemoryClass::Upload)?;
        upload.write(0, &p.arena)?;
        let work = mk("shc-gpu.real.work", MemoryClass::GpuOnly)?;
        let rb = mk("shc-gpu.real.readback", MemoryClass::Readback)?;
        let tail = p.descs.iter().find(|d| d.0 == u32::MAX).map_or((0, 16), |d| (d.2, d.3));
        let mut writes: Vec<(u32, u32, u64, u64, DescKind)> = Vec::new();
        for (&(_, b), bind) in &rr.bindings {
            let n = count_of(0, b, bind, facts);
            for e in 0..n {
                let (off, mut range) = p
                    .descs
                    .iter()
                    .find(|d| d.0 == b && d.1 == e)
                    .map_or(tail, |d| (d.2, d.3));
                range = range.min(size - off);
                if bind.kind == DescKind::UniformBuffer {
                    range = range.min(65536);
                }
                writes.push((b, e, off, range, bind.kind));
            }
        }
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for w in &writes {
            let ty = vk_type(w.4)?;
            match sizes.iter_mut().find(|x| x.ty == ty) {
                Some(x) => x.descriptor_count += 1,
                None => sizes.push(vk::DescriptorPoolSize { ty, descriptor_count: 1 }),
            }
        }
        let mut sets = Vec::new();
        if !layout.sets().is_empty() {
            if sizes.is_empty() {
                sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 });
            }
            let dpool = DescriptorPool::new(&self.ctx, "shc-gpu.real.dpool", layout.sets().len() as u32, &sizes, false)?;
            for l in layout.sets() {
                sets.push(dpool.allocate(l, None)?);
            }
            let ds: Vec<Descriptor<'_>> = writes
                .iter()
                .map(|&(b, e, off, range, kind)| {
                    let d = if kind == DescKind::UniformBuffer {
                        Descriptor::uniform(b, &work, off, range)
                    } else {
                        Descriptor::storage(b, &work, off, range)
                    };
                    d.at(e)
                })
                .collect();
            if let Some(s) = sets.first_mut() {
                s.write(&ds)?;
            }
        }
        let mut push = vec![0u8; push_bytes as usize];
        if let Some((o, words)) = &p.push {
            for (i, w) in words.iter().enumerate() {
                let at = (*o as usize + i) * 4;
                if let Some(d) = push.get_mut(at..at + 4) {
                    d.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        Ok(RealSetup { layout, sets, upload, work, rb, push, groups: p.groups, size })
    }

    fn submit_wait(&mut self, what: &str, list: psvi_vk::CommandList) -> Result<Duration> {
        self.note(&format!("submit {what}"))?;
        let t0 = Instant::now();
        let v = self
            .ctx
            .queue()
            .submit(psvi_vk::Batch::new().with(list))
            .map_err(|e| Error::Hang(format!("{what}: submit: {e}")))?;
        if let Err(e) = self.ctx.queue().wait(v, Some(SUBMIT_TIMEOUT)) {
            self.note(&format!("TIMEOUT {what}"))?;
            return Err(Error::Hang(format!("{what}: {e}")));
        }
        let dt = t0.elapsed();
        self.note(&format!("done {what} {} us", dt.as_micros()))?;
        Ok(dt)
    }

    /// Reset copy, then the dispatch alone (optionally between timestamps). A dispatch slower
    /// than [`SLOW_DISPATCH`] is reported as `Err(Hang)` only past the submit timeout; the
    /// caller sees the wall time and decides (the reference's slow runs skip the Rust module).
    pub fn real_dispatch(&mut self, what: &str, p: &psvi_vk::ComputePipeline, wave: Option<vk::Pipeline>, s: &RealSetup, ts: Option<&TimestampPool>) -> Result<Timed> {
        let mut rec = self.pool.begin_primary()?;
        rec.copy_buffer(&s.upload, 0, &s.work, 0, s.size)?;
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        });
        let list = rec.finish()?;
        self.submit_wait(&format!("{what} reset"), list)?;
        if let Some(t) = ts {
            t.reset(0, 2)?;
        }
        let dev = self.ctx.raw_device().clone();
        let mut rec = self.pool.begin_primary()?;
        rec.bind_compute(p);
        if let Some(w) = wave {
            // SAFETY: recording command buffer of this device; `w` shares `p`'s layout and stays
            // alive until the submit below has been waited for.
            unsafe { dev.cmd_bind_pipeline(rec.raw(), vk::PipelineBindPoint::COMPUTE, w) };
        }
        if !s.sets.is_empty() {
            let refs: Vec<&DescriptorSet> = s.sets.iter().collect();
            rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, &s.layout, 0, &refs, &[])?;
        }
        if !s.push.is_empty() {
            rec.push_constants(&s.layout, 0, &s.push)?;
        }
        if let Some(t) = ts {
            rec.write_timestamp(t, 0, vk::PipelineStageFlags2::TOP_OF_PIPE)?;
        }
        rec.dispatch(s.groups[0], s.groups[1], s.groups[2])?;
        if let Some(t) = ts {
            rec.write_timestamp(t, 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE)?;
        }
        let list = rec.finish()?;
        let wall = self.submit_wait(&format!("{what} groups {:?}", s.groups), list)?;
        self.vram_check()?;
        let gpu_ns = match ts {
            Some(t) => t.region(0)?.map(|r| r.nanoseconds),
            None => None,
        };
        Ok(Timed { wall, gpu_ns })
    }

    /// Copies the work buffer to the readback buffer and returns its bytes.
    pub fn real_readback(&mut self, what: &str, s: &RealSetup) -> Result<Vec<u8>> {
        let mut rec = self.pool.begin_primary()?;
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COPY,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        });
        rec.copy_buffer(&s.work, 0, &s.rb, 0, s.size)?;
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish()?;
        self.submit_wait(&format!("{what} readback"), list)?;
        Ok(s.rb.read(0, s.size)?)
    }
}

/// GPU-time budget of one dispatch: the groups are scaled down until a probe predicts at most this.
pub const BUDGET_NS: f64 = 100e6;
/// Groups of the probe dispatch (at most).
pub const PROBE_GROUPS: u64 = 64;

/// Groups reduced (z, then y, then x) to at most `max` in total.
#[must_use]
pub fn shrink(g: [u32; 3], max: u64) -> [u32; 3] {
    let mut g = g.map(|v| v.max(1));
    for k in [2, 1, 0] {
        let total: u64 = g.iter().map(|&v| u64::from(v)).product();
        if total <= max {
            break;
        }
        let rest = total / u64::from(g[k]);
        g[k] = (max / rest).max(1) as u32;
    }
    g
}

impl Gpu {
    /// Runs `p` (the reference) on at most [`PROBE_GROUPS`] groups first, extrapolates its GPU
    /// time to the full group count and shrinks the setup's groups to the [`BUDGET_NS`] budget
    /// (a dispatch must never approach the kernel's ~2 s ring timeout). Returns the note.
    pub fn probe_groups(&mut self, what: &str, p: &psvi_vk::ComputePipeline, wave: Option<vk::Pipeline>, s: &mut RealSetup) -> Result<std::result::Result<String, String>> {
        let full = s.groups;
        let total: u64 = full.iter().map(|&v| u64::from(v)).product();
        let small = shrink(full, PROBE_GROUPS);
        let ptotal: u64 = small.iter().map(|&v| u64::from(v)).product();
        let ts = TimestampPool::new(&self.ctx, "shc-gpu.real.probe", 2)?;
        s.groups = small;
        let t = self.real_dispatch(&format!("{what} probe"), p, wave, s, Some(&ts))?;
        let ns = t.gpu_ns.unwrap_or(t.wall.as_nanos() as f64);
        if slow(&t) {
            // near the kernel's ~2 s ring timeout: the device may already be reset (2026-11-29
            // 16:33: a 2038 ms probe, the next submit went to a lost device)
            return Err(Error::Hang(format!("{what} probe of {ptotal} groups took {} ms", t.wall.as_millis())));
        }
        if ns > BUDGET_NS {
            return Ok(Err(format!("probe of {ptotal} groups took {:.1} ms", ns / 1e6)));
        }
        let est = ns * total as f64 / ptotal as f64;
        if est <= BUDGET_NS {
            s.groups = full;
            return Ok(Ok(String::new()));
        }
        let fit = ((BUDGET_NS / ns) * ptotal as f64).floor().max(ptotal as f64) as u64;
        s.groups = shrink(full, fit);
        Ok(Ok(format!("groups {full:?} -> {:?} (probe {ptotal} groups {:.2} ms, full estimate {:.0} ms)", s.groups, ns / 1e6, est / 1e6)))
    }
}

/// The slow-dispatch threshold (the reference must finish within it before the Rust module runs).
#[must_use]
pub fn slow(t: &Timed) -> bool {
    t.wall > SLOW_DISPATCH
}

/// First differing byte offset and the number of differing dwords.
#[must_use]
pub fn compare(a: &[u8], b: &[u8]) -> Option<(u64, u32, u32, u64)> {
    let p = a.iter().zip(b).position(|(x, y)| x != y)?;
    let w = p & !3;
    let rd = |v: &[u8]| v.get(w..w + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    let n = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count() as u64;
    Some((p as u64, rd(a), rd(b), n))
}
