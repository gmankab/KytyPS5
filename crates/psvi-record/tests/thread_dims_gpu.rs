//! Indirect thread-dimension dispatches fed by the GPU (`GuardJob::ThreadDims`), on a device,
//! with synthetic inputs: a compute dispatch writes three thread counts into a source buffer;
//! the indirect guard turns them into work groups and a thread extent in its slot; a work
//! shader, dispatched indirectly from the slot, reads the extent through a storage binding
//! (words 4..6, as the reference's translator emits) and writes its global ids. The output is
//! compared byte for byte with a direct dispatch of the same counts (groups and extent computed
//! on the CPU, the readback path's arithmetic), and the slot with `guard::predict`.
//!
//! Runs on lavapipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`) or, with
//! `PSVI_ALLOW_REAL_GPU=1`, on the real GPU. Skips without a device or without the guard's
//! SPIR-V (no glslc / glslang at build time).

mod common;

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use psvi_record::guard::{self, GuardJob, Verdict};
use psvi_record::lower::{MAX_GROUPS, MAX_GROUPS_X, MAX_TOTAL_GROUPS, check_dispatch};
use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, Descriptor,
    DescriptorSetLayout, Layout, MemoryClass, MemoryDependency, SetLayoutKind,
};

/// Threads per work group of the work shader.
const LOCAL: [u32; 3] = [8, 4, 2];
/// Thread extent the output buffer has room for.
const ROOM: [u32; 3] = [64, 32, 8];
const OUT_WORDS: usize = 1 + (ROOM[0] * ROOM[1] * ROOM[2]) as usize;
const SOURCE_WORDS: u32 = 64;
const SLOTS: u32 = 6;

const WRITER: &str = "#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Src { uint s[]; };
layout(push_constant) uniform P { uint word; uint x; uint y; uint z; } p;
void main() {
    s[p.word] = p.x;
    s[p.word + 1u] = p.y;
    s[p.word + 2u] = p.z;
}
";

/// Word 0 counts the launched invocations (whole groups); the others take the global id of
/// every thread inside the extent.
const WORK: &str = "#version 450
layout(local_size_x = 8, local_size_y = 4, local_size_z = 2) in;
layout(std430, binding = 0) readonly buffer Extent { uint e[]; };
layout(std430, binding = 1) buffer Out { uint o[]; };
void main() {
    const uvec3 g = gl_GlobalInvocationID;
    atomicAdd(o[0], 1u);
    if (g.x >= e[4] || g.y >= e[5] || g.z >= e[6]) {
        return;
    }
    const uint i = 1u + g.x + 64u * (g.y + 32u * g.z);
    if (i < uint(o.length())) {
        o[i] = 0x80000000u | g.x | (g.y << 10u) | (g.z << 20u);
    }
}
";

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn storage(ctx: &Context, name: &str, n_words: usize, indirect: bool) -> Buffer {
    let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    if indirect {
        usage |= vk::BufferUsageFlags::INDIRECT_BUFFER;
    }
    Buffer::new(
        ctx,
        &BufferDesc {
            name,
            size: n_words as u64 * 4,
            usage,
            class: MemoryClass::Upload,
        },
    )
    .unwrap()
}

fn pipeline(ctx: &Context, name: &str, bindings: u32, push: u32, spirv: &[u8]) -> ComputePipeline {
    let st = vk::ShaderStageFlags::COMPUTE;
    let descs: Vec<BindingDesc> = (0..bindings)
        .map(|b| BindingDesc::new(b, vk::DescriptorType::STORAGE_BUFFER, st))
        .collect();
    let set = Arc::new(DescriptorSetLayout::new(ctx, name, SetLayoutKind::Push, &descs).unwrap());
    let ranges = [vk::PushConstantRange {
        stage_flags: st,
        offset: 0,
        size: push,
    }];
    let layout = Arc::new(
        Layout::with_sets(ctx, name, &[set], if push == 0 { &[] } else { &ranges }).unwrap(),
    );
    ComputePipeline::new(ctx, layout, name, spirv).unwrap()
}

const COMPUTE_TO_COMPUTE: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
    src_access: vk::AccessFlags2::SHADER_WRITE,
    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
    dst_access: vk::AccessFlags2::SHADER_READ,
};

struct Pipes {
    writer: ComputePipeline,
    guard: ComputePipeline,
    work: ComputePipeline,
}

struct Rig<'a> {
    ctx: &'a Context,
    pool: CommandPool,
    pipes: Pipes,
    align: u64,
}

impl Rig<'_> {
    fn submit(&mut self, record: impl FnOnce(&mut psvi_vk::Recorder<'_>, &Pipes)) {
        let mut r = self.pool.begin_primary().unwrap();
        record(&mut r, &self.pipes);
        let v = self
            .ctx
            .queue()
            .submit(Batch::new().with(r.finish().unwrap()))
            .unwrap();
        self.ctx.queue().wait(v, Some(Duration::from_secs(60))).unwrap();
    }

    /// The new path: `counts` written by a compute dispatch at `source_word`, the guard job in
    /// `slot`, the work shader dispatched indirectly from the slot with its extent binding on
    /// the slot. Returns the output words and the guard buffer's words.
    fn device(&mut self, job: GuardJob, slot: u32, counts: [u32; 3]) -> (Vec<u32>, Vec<u32>) {
        let ctx = self.ctx;
        let mut source = storage(ctx, "source", SOURCE_WORDS as usize, false);
        // Stale bytes where the counts go: the dispatch must not run on them.
        source.write(0, &bytes(&vec![0x3f80_0000; SOURCE_WORDS as usize])).unwrap();
        let mut jobs = storage(ctx, "jobs", SLOTS as usize * guard::JOB_WORDS, false);
        let mut jw = vec![0u32; SLOTS as usize * guard::JOB_WORDS];
        jw[slot as usize * guard::JOB_WORDS..][..guard::JOB_WORDS].copy_from_slice(&job.encode(slot));
        jobs.write(0, &bytes(&jw)).unwrap();
        let mut slots = storage(ctx, "slots", SLOTS as usize * guard::SLOT_WORDS, true);
        slots.write(0, &bytes(&guard::initial_slots(SLOTS))).unwrap();
        let mut out = storage(ctx, "out", OUT_WORDS, false);
        out.write(0, &bytes(&vec![0; OUT_WORDS])).unwrap();
        let (ext_off, ext_len) =
            guard::thread_extent_binding(slot, self.align).expect("extent binding alignment");
        let cp = vk::PipelineBindPoint::COMPUTE;
        self.submit(|r, s| {
            // 1. An earlier GPU op writes the counts.
            r.bind_compute(&s.writer);
            r.push_descriptors(cp, s.writer.layout(), 0, &[Descriptor::storage(0, &source, 0, source.size())])
                .unwrap();
            let pc = [job.source_word(), counts[0], counts[1], counts[2]];
            r.push_constants(s.writer.layout(), 0, &bytes(&pc)).unwrap();
            r.dispatch(1, 1, 1).unwrap();
            r.memory_barrier(COMPUTE_TO_COMPUTE);
            // 2. The fix-up: groups and extent into the slot.
            r.bind_compute(&s.guard);
            r.push_descriptors(
                cp,
                s.guard.layout(),
                0,
                &[
                    Descriptor::storage(u32::from(guard::BINDING_SOURCE), &source, 0, source.size()),
                    Descriptor::storage(u32::from(guard::BINDING_JOBS), &jobs, 0, jobs.size()),
                    Descriptor::storage(u32::from(guard::BINDING_SLOTS), &slots, 0, slots.size()),
                ],
            )
            .unwrap();
            r.push_constants(s.guard.layout(), 0, &bytes(&[slot, 1])).unwrap();
            r.dispatch(guard::IndirectGuard::groups(1), 1, 1).unwrap();
            // 3. Barrier: compute write -> indirect read + shader read.
            r.memory_barrier(MemoryDependency {
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
                dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::INDIRECT_COMMAND_READ,
                ..COMPUTE_TO_COMPUTE
            });
            // 4. The dispatch itself, from the slot.
            r.bind_compute(&s.work);
            r.push_descriptors(
                cp,
                s.work.layout(),
                0,
                &[
                    Descriptor::storage(0, &slots, ext_off, ext_len),
                    Descriptor::storage(1, &out, 0, out.size()),
                ],
            )
            .unwrap();
            r.dispatch_indirect(&slots, u64::from(slot) * guard::SLOT_BYTES).unwrap();
        });
        (words(&out.read(0, out.size()).unwrap()), words(&slots.read(0, slots.size()).unwrap()))
    }

    /// The readback path's dispatch of the same counts: groups from the CPU (`None`: refused,
    /// nothing runs), the extent in a CPU-written block.
    fn direct(&mut self, groups: Option<[u32; 3]>, counts: [u32; 3]) -> Vec<u32> {
        let ctx = self.ctx;
        let mut extent = storage(ctx, "extent", 8, false);
        let mut block = [0u32; 8];
        block[guard::THREAD_EXTENT_BINDING_WORD..][..3].copy_from_slice(&counts);
        extent.write(0, &bytes(&block)).unwrap();
        let mut out = storage(ctx, "out", OUT_WORDS, false);
        out.write(0, &bytes(&vec![0; OUT_WORDS])).unwrap();
        if let Some([x, y, z]) = groups {
            self.submit(|r, s| {
                r.bind_compute(&s.work);
                r.push_descriptors(
                    vk::PipelineBindPoint::COMPUTE,
                    s.work.layout(),
                    0,
                    &[
                        Descriptor::storage(0, &extent, 0, extent.size()),
                        Descriptor::storage(1, &out, 0, out.size()),
                    ],
                )
                .unwrap();
                r.dispatch(x, y, z).unwrap();
            });
        }
        words(&out.read(0, out.size()).unwrap())
    }
}

/// `thread_groups` of the readback path (psvi-backend lower.rs): `ceil(threads / size)`, a
/// size of 0 counting as 1.
fn cpu_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|a| threads[a].div_ceil(size[a].max(1)))
}

#[test]
fn gpu_written_thread_counts_dispatch_like_the_readback_path() {
    if guard::SPIRV.is_empty() {
        eprintln!("SKIP: the indirect guard was not compiled (no glslc / glslang at build time)");
        return;
    }
    let Some(ctx) = common::context("thread-dims-gpu") else {
        return;
    };
    let align = ctx.caps().limits.min_storage_buffer_offset_alignment;
    if guard::thread_extent_binding(1, align).is_none() {
        eprintln!("SKIP: storage offset alignment {align} does not allow the slot extent binding");
        return;
    }
    let writer = pipeline(&ctx, "td-writer", 1, 16, &bytes(&common::glsl("td_writer", "comp", WRITER)));
    let work = pipeline(&ctx, "td-work", 2, 0, &bytes(&common::glsl("td_work", "comp", WORK)));
    let guard_pipe = pipeline(&ctx, "td-guard", 3, 8, guard::SPIRV);
    let mut rig = Rig {
        ctx: &ctx,
        pool: CommandPool::new(&ctx, "thread-dims").unwrap(),
        pipes: Pipes {
            writer,
            guard: guard_pipe,
            work,
        },
        align,
    };
    // The lowering's caps (`check_dispatch`), and a small total cap to cross with real counts.
    let caps = ([MAX_GROUPS_X, MAX_GROUPS, MAX_GROUPS], MAX_TOTAL_GROUPS as u32);
    let small = ([MAX_GROUPS_X, MAX_GROUPS, MAX_GROUPS], 16);
    // (thread counts, caps, slot, source word)
    let cases: [([u32; 3], ([u32; 3], u32), u32, u32); 11] = [
        ([20, 7, 3], caps, 0, 0),    // no axis a multiple of the group size
        ([16, 8, 2], caps, 1, 5),    // exact multiples
        ([64, 32, 8], caps, 5, 61),  // the whole room, last slot, last source words
        ([1, 1, 1], caps, 2, 12),
        ([9, 1, 1], caps, 3, 3),
        ([0, 5, 1], caps, 4, 8),     // an empty axis: nothing runs
        ([0, 0, 0], caps, 0, 8),
        ([20, 7, 3], small, 1, 16),  // 3 x 2 x 2 groups: under the small cap
        ([64, 32, 8], small, 2, 20), // 8 x 8 x 4 groups: over it, nothing runs
        // Garbage (float bytes, all ones): over the lowering's caps, nothing runs.
        ([0x3f80_0000, 0x4120_0000, 0x447a_0000], caps, 3, 24),
        ([u32::MAX, u32::MAX, u32::MAX], caps, 4, 28),
    ];
    for (counts, (max, max_total), slot, source_word) in cases {
        let job = GuardJob::ThreadDims {
            source_word,
            group_size: LOCAL,
            max,
            max_total,
        };
        let what = format!("{counts:?} caps {max:?}/{max_total} slot {slot}");
        let (out, slot_words) = rig.device(job, slot, counts);
        // The slot is what the CPU mirror predicts; untouched slots stay unrun.
        let (verdict, executed) = guard::predict(&job, [counts[0], counts[1], counts[2], 0, 0]);
        let report = guard::decode_slot(&slot_words, slot).unwrap();
        assert_eq!((report.verdict, report.executed), (verdict, executed), "{what}");
        assert_eq!(report.original[..3], counts, "{what}: both counts are reported");
        for s in (0..SLOTS).filter(|s| *s != slot) {
            assert_eq!(guard::decode_slot(&slot_words, s).unwrap().verdict, Verdict::NotRun, "{what}");
        }
        // The readback path: groups by the CPU; over the cap it refuses the op.
        let groups = cpu_groups(counts, LOCAL);
        let over = groups[0] > max[0]
            || groups[1] > max[1]
            || groups[2] > max[2]
            || groups.iter().map(|g| u64::from(*g)).product::<u64>() > u64::from(max_total);
        if (max, max_total) == caps {
            assert_eq!(over, check_dispatch(&groups).is_err(), "{what}: the lowering's caps");
        }
        assert_eq!(verdict == Verdict::Zeroed, over, "{what}");
        if over {
            assert_eq!(executed, [0; 5], "{what}: nothing launched");
            assert_eq!(guard::thread_extent(&report), [0; 3], "{what}");
        } else {
            assert_eq!(executed[..3], groups, "{what}");
            assert_eq!(guard::thread_extent(&report), counts, "{what}");
        }
        let want = rig.direct((!over).then_some(groups), counts);
        assert!(out == want, "{what}: output differs from the direct dispatch");
        // And the content itself: whole groups launched, every thread of the extent written.
        let launched: u64 = if over { 0 } else { groups.iter().zip(LOCAL).map(|(g, l)| u64::from(g * l)).product() };
        assert_eq!(u64::from(out[0]), launched, "{what}: launched invocations");
        let inside = if over { 0 } else { counts.iter().map(|c| u64::from(*c)).product::<u64>() };
        assert_eq!(out[1..].iter().filter(|w| **w != 0).count() as u64, inside, "{what}");
    }
    common::after_gpu_check(&ctx);
}
