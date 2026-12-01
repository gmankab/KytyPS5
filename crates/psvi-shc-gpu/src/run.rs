//! Device-side work: compute pipeline creation, differential dispatch, timing. Everything goes
//! through `psvi-vk` (real GPU only by `PSVI_ALLOW_REAL_GPU=1`), with a pre-submit log that is
//! synced to disk before every pipeline creation and every submit.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use psvi_vk::{
    BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig, Descriptor,
    DescriptorPool, DescriptorSet, DescriptorSetLayout, DevicePolicy, Layout, MemoryClass, MemoryDependency,
    PipelineFlags, SetLayoutKind, ShaderModule, ShaderStage, StatValue, TimestampPool, vk,
};

use crate::data;
use crate::reflect::{Binding, DescKind, Reflection, reflect};
use crate::{Error, Result};

/// Binding kinds of stage group 0 (psvi-pipeline layout.rs; the reference's DescriptorBindingKind).
pub const KIND_BUFFERS: u32 = 0;
pub const KIND_FLATTENED_SRT: u32 = 55;
pub const KIND_SHADER_DATA: u32 = 56;
pub const KIND_COUNT: u32 = 58;
pub const NO_START: u32 = u32::MAX;
const RUNTIME_STRIDE: u32 = 1 << 31;
const BUFFER_WRITTEN: u32 = 1 << 1;
/// Largest buffer the differential driver binds.
const MAX_BUF: u64 = 1 << 20;
/// Fence timeout of one submit: a timeout means a hang; the caller stops.
pub(crate) const SUBMIT_TIMEOUT: Duration = Duration::from_secs(8);
/// A dispatch of a few groups that takes longer than this is treated as a hang (the kernel's ring
/// timeout resets the queue after about 2 s and the timeline may still signal).
pub(crate) const SLOW_DISPATCH: Duration = Duration::from_millis(500);
/// VRAM ceiling (WORKER-RULES: ~12 GB).
const VRAM_LIMIT: u64 = 12 << 30;

/// The reference module's facts the driver needs.
#[derive(Clone, Debug, Default)]
pub struct RefFacts {
    pub descriptor_counts: Vec<u32>,
    pub push_data_start_dword: u32,
    pub dispatch_thread_dword: u32,
    pub memory_offset_dword: u32,
    pub shader_data_dwords: u32,
    pub user_data_register_count: u32,
    /// (descriptor index, max byte extent, packed stride, flags) per buffer resource
    pub buffers: Vec<(u32, u32, u32, u32)>,
    pub image_count: u32,
    pub sampler_count: u32,
    /// Guest wave size (the reference renderer requires it as the compute subgroup size).
    pub wave_size: u32,
}

/// Static driver statistics of one pipeline (RADV executable statistics).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub instructions: i64,
    pub code_size: i64,
    pub vgprs: i64,
    pub sgprs: i64,
    pub waves: i64,
    /// Subgroup size the driver compiled the executable with.
    pub subgroup: u32,
}

impl Stats {
    fn from(p: &ComputePipeline) -> Self {
        let mut s = Self { instructions: -1, code_size: -1, vgprs: -1, sgprs: -1, waves: -1, subgroup: 0 };
        let Ok(ex) = p.executable_statistics() else { return s };
        for e in ex {
            s.subgroup = e.subgroup_size;
            for st in e.statistics {
                let v = match st.value {
                    StatValue::I64(v) => v,
                    StatValue::U64(v) => i64::try_from(v).unwrap_or(i64::MAX),
                    StatValue::Bool(b) => i64::from(b),
                    StatValue::F64(f) => f as i64,
                };
                match st.name.as_str() {
                    "Instructions" => s.instructions = v,
                    "Code size" => s.code_size = v,
                    "VGPRs" => s.vgprs = v,
                    "SGPRs" => s.sgprs = v,
                    "Subgroups per SIMD" | "Max waves per SIMD" => s.waves = v,
                    _ => {}
                }
            }
        }
        s
    }
    #[must_use]
    pub fn tsv(&self) -> String {
        format!("{}\t{}\t{}\t{}\t{}", self.instructions, self.code_size, self.vgprs, self.sgprs, self.waves)
    }
}

/// The device, the pre-submit log and a command pool.
pub struct Gpu {
    pub ctx: Context,
    log: File,
    pub(crate) pool: CommandPool,
    errors_seen: u64,
    messages_seen: usize,
}

impl Gpu {
    /// Creates the device (real GPU only when allowed) and opens the pre-submit log.
    pub fn new(validation: bool, presubmit: &Path) -> Result<Self> {
        let log = File::options().create(true).append(true).open(presubmit)?;
        // Robust buffer/image access as the reference's device enables it: out-of-range reads
        // give zero (real op data addresses past bound ranges).
        let ctx = Context::with_options(
            &ContextConfig {
                app_name: "psvi-shc-gpu".into(),
                policy: DevicePolicy::RealGpuIfAllowed,
                validation,
                print_validation: false,
                sync_validation: false,
            },
            &psvi_vk::DeviceOptions { robust_buffer_access2: true, robust_image_access2: true, ..Default::default() },
        )?;
        if ctx.caps().is_cpu {
            return Err(Error::Refused("CPU device selected (no lavapipe: set PSVI_ALLOW_REAL_GPU=1)".into()));
        }
        let pool = CommandPool::new(&ctx, "shc-gpu.pool")?;
        let mut g = Self { ctx, log, pool, errors_seen: 0, messages_seen: 0 };
        let b = g.ctx.memory_budget();
        g.note(&format!(
            "device {} ({}), validation {validation}, VRAM usage {} MiB of budget {} MiB",
            g.ctx.caps().device_name,
            g.ctx.caps().driver_info,
            b.device_local_usage() >> 20,
            b.device_local_budget() >> 20
        ))?;
        g.vram_check()?;
        Ok(g)
    }

    /// Appends a line to the pre-submit log and syncs it to disk.
    pub fn note(&mut self, line: &str) -> Result<()> {
        writeln!(self.log, "{} {line}", now_ms())?;
        self.log.sync_all()?;
        Ok(())
    }

    pub(crate) fn vram_check(&self) -> Result<()> {
        let b = self.ctx.memory_budget();
        if b.device_local_usage() > VRAM_LIMIT || b.device_local_budget() < (256 << 20) {
            return Err(Error::Refused(format!(
                "VRAM usage {} MiB / budget {} MiB",
                b.device_local_usage() >> 20,
                b.device_local_budget() >> 20
            )));
        }
        Ok(())
    }

    /// Validation errors since the last call, with their first new messages.
    pub fn take_validation(&mut self) -> (u64, Vec<String>) {
        let v = self.ctx.validation();
        let e = v.error_count();
        let n = e - self.errors_seen;
        self.errors_seen = e;
        let msgs = v.messages();
        let new: Vec<String> = msgs.iter().skip(self.messages_seen).cloned().collect();
        self.messages_seen = msgs.len();
        (n, new)
    }

    /// Set layouts and the pipeline layout from a reflection (the reference module's: the Rust
    /// module's bindings are a subset by BINDABLE). Run-time arrays get the reference's count
    /// for their binding kind (set 0) or 4096 (set 1, the image heap).
    pub fn layout(&self, r: &Reflection, facts: &RefFacts, stages: vk::ShaderStageFlags, push_bytes: u32) -> Result<Arc<Layout>> {
        let max_set = r.bindings.keys().map(|k| k.0).max();
        let mut sets = Vec::new();
        if let Some(ms) = max_set {
            for set in 0..=ms {
                let mut bs = Vec::new();
                for (&(s, b), bind) in &r.bindings {
                    if s != set {
                        continue;
                    }
                    let n = count_of(set, b, bind, facts);
                    bs.push(BindingDesc::new(b, vk_type(bind.kind)?, stages).count(n));
                }
                sets.push(Arc::new(DescriptorSetLayout::new(&self.ctx, "shc-gpu.set", SetLayoutKind::Normal, &bs)?));
            }
        }
        let ranges = [vk::PushConstantRange { stage_flags: stages, offset: 0, size: push_bytes }];
        Ok(Arc::new(Layout::with_sets(
            &self.ctx,
            "shc-gpu.layout",
            &sets,
            if push_bytes > 0 { &ranges } else { &[] },
        )?))
    }

    /// Creates a compute pipeline (statistics captured when the driver offers them).
    pub fn compute(&mut self, what: &str, words: &[u32], layout: &Arc<Layout>) -> Result<(ComputePipeline, Stats)> {
        self.note(&format!("create compute pipeline {what}"))?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let m = ShaderModule::new(&self.ctx, what, &bytes)?;
        let flags = PipelineFlags {
            capture_statistics: self.ctx.features().pipeline_executable_properties,
            capture_internal_representations: false,
        };
        let p = ComputePipeline::with_stage(
            &self.ctx,
            Arc::clone(layout),
            what,
            &ShaderStage::new(vk::ShaderStageFlags::COMPUTE, &m),
            flags,
        )?;
        let s = Stats::from(&p);
        self.note(&format!("created {what}"))?;
        Ok((p, s))
    }
}

pub(crate) fn count_of(set: u32, b: u32, bind: &Binding, facts: &RefFacts) -> u32 {
    if bind.count != 0 {
        return bind.count;
    }
    if set == 0 {
        facts.descriptor_counts.get((b % KIND_COUNT) as usize).copied().unwrap_or(1).max(1)
    } else {
        4096
    }
}

pub(crate) fn vk_type(k: DescKind) -> Result<vk::DescriptorType> {
    Ok(match k {
        DescKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        DescKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        DescKind::Sampler => vk::DescriptorType::SAMPLER,
        DescKind::CombinedImageSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        DescKind::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        DescKind::Unknown => return Err(Error::Refused("binding of unknown descriptor type".into())),
    })
}

/// Why two modules cannot share the reference's layout (BINDABLE re-checked on the words).
#[must_use]
pub fn compat(ours: &Reflection, theirs: &Reflection) -> Option<String> {
    if ours.exec_model != theirs.exec_model {
        return Some(format!("execution model {} vs {}", ours.exec_model, theirs.exec_model));
    }
    if ours.local_size != theirs.local_size {
        return Some(format!("local size {:?} vs {:?}", ours.local_size, theirs.local_size));
    }
    for (k, b) in &ours.bindings {
        match theirs.bindings.get(k) {
            None => return Some(format!("binding {k:?} not in the reference")),
            Some(t) if t.kind != b.kind => return Some(format!("binding {k:?} kind {:?} vs {:?}", b.kind, t.kind)),
            Some(t) if t.count != 0 && (b.count == 0 || b.count > t.count) => {
                return Some(format!("binding {k:?} count {} vs {}", b.count, t.count));
            }
            _ => {}
        }
    }
    None
}

/// One bound buffer of the differential run.
struct Bound {
    binding: u32,
    element: u32,
    kind: DescKind,
    init: Vec<u8>,
    buf: Buffer,
}

/// The result of one differential run.
#[derive(Clone, Debug)]
pub enum Outcome {
    Equal { bytes: u64, written_bytes_changed: u64 },
    Different { binding: u32, element: u32, offset: u64, ref_word: u32, rust_word: u32, words_differing: u64 },
    NondeterministicRef { binding: u32, element: u32, offset: u64 },
    NondeterministicRust { binding: u32, element: u32, offset: u64 },
}

/// The inputs of a differential or timing run, built once per module.
pub struct Setup {
    pub layout: Arc<Layout>,
    pub push: Vec<u8>,
    bound: Vec<Bound>,
    set_layouts: Vec<Arc<DescriptorSetLayout>>,
    pub groups: [u32; 3],
}

impl Gpu {
    /// Buffers sized by the reference module's declared extents, deterministic contents,
    /// shader data (user data, binding offsets 0, bound sizes, run-time strides, dispatch
    /// threads) in the push window or the shader-data binding. Refuses images and samplers.
    pub fn setup(&self, r: &Reflection, ours: &Reflection, facts: &RefFacts, id: u64, groups: [u32; 3]) -> Result<Setup> {
        self.setup_for(r, ours, facts, id, groups, vk::ShaderStageFlags::COMPUTE)
    }

    /// [`Gpu::setup`] for the bindings of `stages` (a pixel module: `FRAGMENT`, no groups).
    pub fn setup_for(
        &self,
        r: &Reflection,
        ours: &Reflection,
        facts: &RefFacts,
        id: u64,
        groups: [u32; 3],
        stages: vk::ShaderStageFlags,
    ) -> Result<Setup> {
        if facts.image_count != 0 || facts.sampler_count != 0 {
            return Err(Error::Refused(format!("{} images / {} samplers (buffers only in this step)", facts.image_count, facts.sampler_count)));
        }
        if let Some((k, b)) = r.bindings.iter().find(|(_, b)| !b.kind.is_buffer()) {
            return Err(Error::Refused(format!("non-buffer binding {k:?} {:?}", b.kind)));
        }
        if r.bindings.keys().any(|k| k.0 != 0) {
            return Err(Error::Refused("bindings outside set 0".into()));
        }
        let push_bytes = r.push_bytes.max(ours.push_bytes).min(self.ctx.caps().limits.max_push_constants_size);
        let layout = self.layout(r, facts, stages, push_bytes)?;
        let local = r.local_size;
        let threads = [groups[0] * local[0], groups[1] * local[1], groups[2] * local[2]];
        // ---- buffer sizes ----
        let nbuf = facts.descriptor_counts.first().copied().unwrap_or(0);
        let mut size_of_elem = vec![64u64 << 10; nbuf as usize];
        let mut runtime_stride = vec![false; nbuf as usize];
        for &(idx, extent, stride, _flags) in &facts.buffers {
            if let Some(s) = size_of_elem.get_mut(idx as usize) {
                if extent != 0 {
                    *s = u64::from(extent).clamp(256, MAX_BUF).next_multiple_of(256);
                }
                runtime_stride[idx as usize] = stride & RUNTIME_STRIDE != 0;
            }
        }
        // ---- shader data ----
        let mut sd = vec![0u32; facts.shader_data_dwords as usize];
        for (i, w) in sd.iter_mut().enumerate().take(facts.user_data_register_count as usize) {
            *w = data::word(id ^ 0x5d, i as u64);
        }
        let mem_off = facts.memory_offset_dword as usize;
        if mem_off < sd.len() {
            for w in &mut sd[mem_off..] {
                *w = 0;
            }
            let mem_size = mem_off + (nbuf as usize).div_ceil(4);
            let stride_dw = mem_size + nbuf as usize;
            for e in 0..nbuf as usize {
                if let Some(w) = sd.get_mut(mem_size + e) {
                    *w = size_of_elem[e] as u32;
                }
                if runtime_stride[e] {
                    if let Some(w) = sd.get_mut(stride_dw + e / 2) {
                        let shift = (e % 2) * 16;
                        *w |= 16 << shift;
                    }
                }
            }
        }
        if facts.dispatch_thread_dword != NO_START {
            for (k, t) in threads.iter().enumerate() {
                if let Some(w) = sd.get_mut(facts.dispatch_thread_dword as usize + k) {
                    *w = *t;
                }
            }
        }
        let sd_bytes: Vec<u8> = sd.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut push = vec![0u8; push_bytes as usize];
        if facts.push_data_start_dword != NO_START {
            let o = facts.push_data_start_dword as usize * 4;
            for (i, b) in sd_bytes.iter().enumerate() {
                if let Some(p) = push.get_mut(o + i) {
                    *p = *b;
                }
            }
        }
        // ---- buffers ----
        let mut bound = Vec::new();
        for (&(_, binding), bind) in &r.bindings {
            let n = count_of(0, binding, bind, facts);
            for e in 0..n {
                let (size, init): (u64, Vec<u8>) = match binding {
                    KIND_BUFFERS => {
                        let s = size_of_elem.get(e as usize).copied().unwrap_or(64 << 10);
                        (s, data::fill(id, u64::from(e), s))
                    }
                    KIND_FLATTENED_SRT => (4096, data::fill(id ^ 0x5a7, 0, 4096)),
                    KIND_SHADER_DATA => {
                        let mut v = sd_bytes.clone();
                        v.resize(v.len().max(256).next_multiple_of(16), 0);
                        (v.len() as u64, v)
                    }
                    _ => (64 << 10, vec![0u8; 64 << 10]),
                };
                let size = if bind.kind == DescKind::UniformBuffer { size.min(65536) } else { size };
                let mut init = init;
                init.resize(size as usize, 0);
                let mut buf = Buffer::new(
                    &self.ctx,
                    &BufferDesc {
                        name: "shc-gpu.buf",
                        size,
                        usage: vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::UNIFORM_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                        class: MemoryClass::Upload,
                    },
                )?;
                buf.write(0, &init)?;
                bound.push(Bound { binding, element: e, kind: bind.kind, init, buf });
            }
        }
        let set_layouts = layout.sets().to_vec();
        Ok(Setup { layout, push, bound, set_layouts, groups })
    }

    fn reset(s: &mut Setup) -> Result<()> {
        for b in &mut s.bound {
            b.buf.write(0, &b.init)?;
        }
        Ok(())
    }

    /// One dispatch of `p` on the setup's inputs (optionally between timestamps). Returns the
    /// GPU nanoseconds of the dispatch when timed.
    pub fn dispatch(&mut self, what: &str, p: &ComputePipeline, s: &mut Setup, ts: Option<&TimestampPool>) -> Result<Option<f64>> {
        Self::reset(s)?;
        let (_dpool, sets) = self.sets(s)?;
        if let Some(t) = ts {
            t.reset(0, 2)?;
        }
        let mut rec = self.pool.begin_primary()?;
        rec.bind_compute(p);
        if !sets.is_empty() {
            let refs: Vec<&DescriptorSet> = sets.iter().collect();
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
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish()?;
        self.submit_checked(what, list, &format!("groups {:?}", s.groups))?;
        Ok(match ts {
            Some(t) => t.region(0)?.map(|r| r.nanoseconds),
            None => None,
        })
    }

    /// Submits one list and waits for it (timeout: a hang), with pre-submit log lines.
    fn submit_checked(&mut self, what: &str, list: psvi_vk::CommandList, detail: &str) -> Result<()> {
        self.note(&format!("submit {what} {detail}"))?;
        let t0 = std::time::Instant::now();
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
        if dt > SLOW_DISPATCH {
            self.note(&format!("SLOW {what}: {} ms", dt.as_millis()))?;
            return Err(Error::Hang(format!("{what}: took {} ms", dt.as_millis())));
        }
        self.note(&format!("done {what}"))?;
        self.vram_check()
    }

    /// One draw of `p` (a full-screen triangle, [`crate::gfx`]) into `targets` cleared to
    /// [`crate::gfx::CLEAR`], on the setup's inputs; the targets' bytes.
    pub fn draw(
        &mut self,
        what: &str,
        p: &psvi_vk::GraphicsPipeline,
        s: &mut Setup,
        targets: &[psvi_vk::OffscreenTarget],
    ) -> Result<Vec<Vec<u8>>> {
        Self::reset(s)?;
        let (_dpool, sets) = self.sets(s)?;
        let extent = targets.first().map(psvi_vk::OffscreenTarget::extent).ok_or(Error::Input("no target".into()))?;
        let mut rec = self.pool.begin_primary()?;
        let to_att: Vec<psvi_vk::ImageTransition> =
            targets.iter().map(psvi_vk::OffscreenTarget::to_attachment_from_undefined).collect();
        rec.transition_images(&to_att);
        let atts: Vec<psvi_vk::ColorAttachment> =
            targets.iter().map(|t| t.attachment(psvi_vk::LoadOp::Clear(crate::gfx::CLEAR))).collect();
        rec.begin_rendering(&atts, extent, false);
        rec.set_viewport_scissor(extent);
        rec.bind_graphics(p);
        if !sets.is_empty() {
            let refs: Vec<&DescriptorSet> = sets.iter().collect();
            rec.bind_descriptor_sets(vk::PipelineBindPoint::GRAPHICS, &s.layout, 0, &refs, &[])?;
        }
        if !s.push.is_empty() {
            rec.push_constants(&s.layout, 0, &s.push)?;
        }
        rec.draw(3, 1, 0, 0)?;
        rec.end_rendering();
        let list = rec.finish()?;
        let detail = format!("draw {}x{} into {} targets", extent.width, extent.height, targets.len());
        self.submit_checked(what, list, &detail)?;
        let mut out = Vec::new();
        for t in targets {
            out.push(t.readback(&self.ctx, &mut self.pool, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?);
        }
        Ok(out)
    }

    /// Reference pipeline twice, Rust pipeline twice into the same targets on the same inputs;
    /// the images compared ([`crate::gfx::compare`]).
    pub fn differential_draw(
        &mut self,
        id: u64,
        rp: &psvi_vk::GraphicsPipeline,
        op: &psvi_vk::GraphicsPipeline,
        s: &mut Setup,
        targets: &[psvi_vk::OffscreenTarget],
    ) -> Result<crate::gfx::DrawOutcome> {
        let r1 = self.draw(&format!("{id:016x} reference #1"), rp, s, targets)?;
        let o1 = self.draw(&format!("{id:016x} rust #1"), op, s, targets)?;
        let r2 = self.draw(&format!("{id:016x} reference #2"), rp, s, targets)?;
        let o2 = self.draw(&format!("{id:016x} rust #2"), op, s, targets)?;
        let width = targets.first().map_or(1, |t| t.extent().width);
        Ok(crate::gfx::compare(&r1, &r2, &o1, &o2, width))
    }

    /// The setup's descriptor sets (set 0 written with every bound buffer) and their pool.
    fn sets(&self, s: &Setup) -> Result<(Option<DescriptorPool>, Vec<DescriptorSet>)> {
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for b in &s.bound {
            let ty = vk_type(b.kind)?;
            match sizes.iter_mut().find(|x| x.ty == ty) {
                Some(x) => x.descriptor_count += 1,
                None => sizes.push(vk::DescriptorPoolSize { ty, descriptor_count: 1 }),
            }
        }
        let mut dpool = None;
        let mut sets: Vec<DescriptorSet> = Vec::new();
        if !s.set_layouts.is_empty() {
            if sizes.is_empty() {
                sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 });
            }
            let pool = DescriptorPool::new(&self.ctx, "shc-gpu.dpool", s.set_layouts.len() as u32, &sizes, false)?;
            let dpool = dpool.insert(pool);
            for l in &s.set_layouts {
                sets.push(dpool.allocate(l, None)?);
            }
            let ds: Vec<Descriptor<'_>> = s
                .bound
                .iter()
                .map(|b| {
                    let d = if b.kind == DescKind::UniformBuffer {
                        Descriptor::uniform(b.binding, &b.buf, 0, b.buf.size())
                    } else {
                        Descriptor::storage(b.binding, &b.buf, 0, b.buf.size())
                    };
                    d.at(b.element)
                })
                .collect();
            sets[0].write(&ds)?;
        }
        Ok((dpool, sets))
    }

    /// Reads back every bound buffer.
    pub fn readback(s: &Setup) -> Result<Vec<Vec<u8>>> {
        s.bound.iter().map(|b| Ok(b.buf.read(0, b.buf.size())?)).collect()
    }

    /// Reference twice, Rust module twice, byte comparison of every bound buffer.
    pub fn differential(&mut self, id: u64, rp: &ComputePipeline, op: &ComputePipeline, s: &mut Setup) -> Result<Outcome> {
        self.dispatch(&format!("{id:016x} reference #1"), rp, s, None)?;
        let r1 = Self::readback(s)?;
        self.dispatch(&format!("{id:016x} rust #1"), op, s, None)?;
        let o1 = Self::readback(s)?;
        self.dispatch(&format!("{id:016x} reference #2"), rp, s, None)?;
        let r2 = Self::readback(s)?;
        self.dispatch(&format!("{id:016x} rust #2"), op, s, None)?;
        let o2 = Self::readback(s)?;
        let meta: Vec<(u32, u32)> = s.bound.iter().map(|b| (b.binding, b.element)).collect();
        if let Some((i, off, _, _)) = first_diff(&r1, &r2) {
            return Ok(Outcome::NondeterministicRef { binding: meta[i].0, element: meta[i].1, offset: off });
        }
        if let Some((i, off, _, _)) = first_diff(&o1, &o2) {
            return Ok(Outcome::NondeterministicRust { binding: meta[i].0, element: meta[i].1, offset: off });
        }
        if let Some((i, off, a, b)) = first_diff(&r1, &o1) {
            let n: u64 = r1
                .iter()
                .zip(&o1)
                .map(|(x, y)| x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count() as u64)
                .sum();
            return Ok(Outcome::Different { binding: meta[i].0, element: meta[i].1, offset: off, ref_word: a, rust_word: b, words_differing: n });
        }
        let bytes: u64 = r1.iter().map(|v| v.len() as u64).sum();
        let changed: u64 = r1
            .iter()
            .zip(&s.bound)
            .map(|(v, b)| v.iter().zip(&b.init).filter(|(x, y)| x != y).count() as u64)
            .sum();
        Ok(Outcome::Equal { bytes, written_bytes_changed: changed })
    }
}

fn first_diff(a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<(usize, u64, u32, u32)> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if let Some(p) = x.iter().zip(y).position(|(p, q)| p != q) {
            let w = p & !3;
            let rd = |v: &[u8]| v.get(w..w + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
            return Some((i, p as u64, rd(x), rd(y)));
        }
    }
    None
}

/// Builds [`RefFacts`] from a stored module.
pub fn facts_of(m: &psvi_shader::Module) -> Result<RefFacts> {
    let i = m.info().map_err(|e| Error::Input(format!("module info: {e}")))?;
    Ok(RefFacts {
        descriptor_counts: i.descriptor_counts.to_vec(),
        push_data_start_dword: i.push_data_start_dword,
        dispatch_thread_dword: i.dispatch_thread_dword,
        memory_offset_dword: i.memory_offset_dword,
        shader_data_dwords: i.shader_data_dwords,
        user_data_register_count: i.user_data_register_count,
        buffers: m.buffers().iter().map(|b| (b.descriptor_index, b.max_byte_extent, b.packed_stride, b.flags)).collect(),
        image_count: i.image_count,
        sampler_count: i.sampler_count,
        wave_size: i.wave_size,
    })
}

/// Which buffers the reference writes (for the report).
#[must_use]
pub fn written_buffers(f: &RefFacts) -> String {
    let mut s = String::new();
    for &(idx, ext, _, fl) in &f.buffers {
        if fl & BUFFER_WRITTEN != 0 {
            let _ = write!(s, "{idx}:{ext} ");
        }
    }
    s.trim_end().to_string()
}

/// Reflects both modules once.
#[must_use]
pub fn reflect_pair(reference: &[u32], ours: &[u32]) -> (Reflection, Reflection) {
    (reflect(reference), reflect(ours))
}

fn now_ms() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis())
}
