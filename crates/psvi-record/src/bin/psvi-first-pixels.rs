//! First-pixels harness (milestone M4) for one golden pass of a capture.
//!
//! `psvi-first-pixels --capture <dir> [--list] [--pass N] [--out <dir>]`
//! (or `PSVI_CAPTURE=<dir>`). The capture must carry the golden set (`golden/passes.jsonl`,
//! `golden/data.bin`; KytyPS5 `KYTY_PSVI_GOLD=1`).
//!
//! For pass N: every readable target becomes a device image initialised from the most recent
//! earlier golden image of the same target (the state at the start of the pass), then the
//! frame runs through plan -> record -> submit (uploads, the pass's ops, readbacks) on the
//! device (`PSVI_ALLOW_REAL_GPU=1`: the real GPU, else lavapipe), the targets are read back and
//! compared with pass N's golden image: identical / max diff / mean diff / PSNR, plus a diff
//! PNG per target in `--out`. The upload/readback round trip is checked against the initial
//! image (must be identical).
//!
//! The pass's own draws/dispatches are executed only once resolve -> record produces their
//! record ops (see BLOCKERS printed at the end); until then the comparison shows how far the
//! untouched start state is from the golden result, which is the baseline a real run must beat.
//! Safety: kernel log checked before and after the GPU work; one run, never looped.

use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Duration;

use psvi_plan::model::{Access, AccessKind, ImageRange, Layout, OpKind, Range, Usage, aspect};
use psvi_plan::{Config, Plan, Planner};
use psvi_record::golden::{self, Golden, PassTarget};
use psvi_record::input::{Copy, CopyRegion, RecOp, RecordInput};
use psvi_record::pipelines::{PipelineSource, Slot};
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_vk::{
    Buffer, BufferDesc, Context, ContextConfig, DevicePolicy, Image, ImageDesc, MemoryClass, vk,
};

struct NoPipelines;
impl PipelineSource for NoPipelines {
    fn resolve(&self, _key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        (Slot::SafeLane, None)
    }
}

fn kernel_hits() -> Vec<String> {
    let Ok(out) = Command::new("journalctl")
        .args(["-k", "--since", "-2 min", "--no-pager"])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| {
            let l = l.to_ascii_lowercase();
            (l.contains("ring") && l.contains("timeout"))
                || l.contains("gpu reset")
                || l.contains("wedged")
        })
        .map(str::to_string)
        .collect()
}

fn aspect_bit(t: &PassTarget) -> u8 {
    match t.aspect.as_str() {
        "depth" => aspect::DEPTH,
        "stencil" => aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

fn format_aspects(f: vk::Format) -> u8 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            aspect::DEPTH
        }
        vk::Format::S8_UINT => aspect::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => aspect::DEPTH | aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |n: &str| args.iter().any(|a| a == n);
    let Some(cap) = arg("--capture")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("PSVI_CAPTURE").map(PathBuf::from))
    else {
        eprintln!("usage: psvi-first-pixels --capture <dir> [--list] [--pass N] [--out <dir>]");
        return ExitCode::from(2);
    };
    let mut g = match Golden::open(&cap) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("golden: {e}");
            return ExitCode::FAILURE;
        }
    };
    if flag("--list") {
        for p in &g.passes {
            let t: Vec<String> = p
                .targets
                .iter()
                .map(|t| {
                    format!(
                        "{}{} {} {}x{} {}",
                        t.role, t.slot, t.format_name, t.width, t.height, t.status
                    )
                })
                .collect();
            println!(
                "pass {:3} frame {} ops {:5}..{:5} ({:4}) end {:7} | {}",
                p.pass,
                p.frame,
                p.first_op,
                p.last_op,
                p.op_count(),
                p.end,
                t.join(", ")
            );
        }
        return ExitCode::SUCCESS;
    }
    let pass_no: u32 = arg("--pass").and_then(|v| v.parse().ok()).unwrap_or(12);
    let out_dir = arg("--out").map(PathBuf::from);
    let Some(pass) = g.passes.iter().find(|p| p.pass == pass_no).cloned() else {
        eprintln!("no pass {pass_no}");
        return ExitCode::FAILURE;
    };
    println!(
        "pass {} (frame {}, frame pass {}): ops {}..{} ({} ops), end {}",
        pass.pass,
        pass.frame,
        pass.frame_pass,
        pass.first_op,
        pass.last_op,
        pass.op_count(),
        pass.end
    );
    let targets: Vec<PassTarget> = pass
        .targets
        .iter()
        .filter(|t| t.ok() && t.role != "display")
        .cloned()
        .collect();
    if targets.is_empty() {
        eprintln!("pass {pass_no} has no readable targets");
        return ExitCode::FAILURE;
    }

    // Start state and expected result per target.
    let mut init: Vec<Option<(u32, Vec<u8>)>> = Vec::new();
    let mut want: Vec<Vec<u8>> = Vec::new();
    for t in &targets {
        let prev = g.previous_image(pass_no, t);
        let img = match prev.as_ref().map(|(p, pt)| (*p, g.image(pt))) {
            Some((p, Ok(v))) => Some((p, v)),
            Some((_, Err(e))) => {
                eprintln!("  start image: {e}");
                None
            }
            None => None,
        };
        println!(
            "  target {}{} {} ({}) {}x{} @ {:#x}: start state {}",
            t.role,
            t.slot,
            t.format_name,
            t.aspect,
            t.width,
            t.height,
            t.address(),
            img.as_ref().map_or(
                "undefined (no earlier golden image)".to_string(),
                |(p, _)| format!("golden pass {p}")
            )
        );
        init.push(img);
        match g.image(t) {
            Ok(v) => want.push(v),
            Err(e) => {
                eprintln!("golden image: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Device.
    let real = std::env::var("PSVI_ALLOW_REAL_GPU").is_ok_and(|v| v == "1");
    if real {
        let h = kernel_hits();
        if !h.is_empty() {
            eprintln!("kernel log reports GPU trouble before the run, not starting: {h:?}");
            return ExitCode::FAILURE;
        }
    }
    let ctx = match Context::new(&ContextConfig {
        app_name: "psvi-first-pixels".into(),
        policy: if real {
            DevicePolicy::RealGpuIfAllowed
        } else {
            DevicePolicy::CpuOnly
        },
        validation: std::env::var("PSVI_RECORD_NO_VALIDATION").is_err(),
        print_validation: true,
        sync_validation: false,
    }) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("vulkan: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "device: {} ({})",
        ctx.caps().device_name,
        ctx.caps().driver_name
    );

    // Resources: one image per (address, format), staging and readback buffers per target.
    let mut res = ResourceTable::new();
    let mut images: Vec<(u64, i32, u32, Arc<Image>)> = Vec::new();
    let mut bufs: Vec<Buffer> = Vec::new();
    let mut b = (psvi_plan::PlanInput::default(), RecordInput::default());
    let push = |b: &mut (psvi_plan::PlanInput, RecordInput), k: OpKind, a: &[Access], r: RecOp| {
        b.0.push(k, 0, None, a);
        b.1.ops.push(r);
    };
    let mut rb_ids = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        let fmt = vk::Format::from_raw(t.format);
        let id = match images
            .iter()
            .find(|x| x.0 == t.address() && x.1 == t.format)
        {
            Some(x) => x.2,
            None => {
                let asp = format_aspects(fmt);
                let usage = vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if asp == aspect::COLOR {
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                    } else {
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    };
                let im = match Image::new(
                    &ctx,
                    &ImageDesc::new_2d("target", fmt, t.width, t.height, usage),
                ) {
                    Ok(im) => Arc::new(im),
                    Err(e) => {
                        eprintln!("image {}: {e}", t.format_name);
                        return ExitCode::FAILURE;
                    }
                };
                let id = 100 + images.len() as u32;
                res.set_image(
                    id,
                    ImageEntry {
                        raw: im.raw(),
                        format: fmt,
                        extent: vk::Extent3D {
                            width: t.width,
                            height: t.height,
                            depth: 1,
                        },
                        mips: 1,
                        layers: 1,
                        samples: vk::SampleCountFlags::TYPE_1,
                        aspects: asp,
                        views: Vec::new(),
                    },
                );
                push(
                    &mut b,
                    OpKind::Define {
                        res: id,
                        layout: Layout::Undefined,
                        init: false,
                    },
                    &[],
                    RecOp::None,
                );
                images.push((t.address(), t.format, id, im));
                id
            }
        };
        let asp = aspect_bit(t);
        // The plan tracks depth and stencil as separate planes, but without
        // separateDepthStencilLayouts both aspects of a combined image change layout together:
        // accesses name every aspect of the format (the copy region names one).
        let range = ImageRange {
            aspects: format_aspects(fmt),
            mip_base: 0,
            mip_count: 1,
            layer_base: 0,
            layer_count: 1,
        };
        let size = t.raw_bytes;
        let extent = [t.width, t.height, 1];
        if let Some((_, data)) = &init[i] {
            let mut st = Buffer::new(
                &ctx,
                &BufferDesc {
                    name: "staging",
                    size,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC,
                    class: MemoryClass::Upload,
                },
            )
            .expect("staging buffer");
            st.write(0, data).expect("staging write");
            let sid = 1000 + i as u32;
            res.set_buffer(
                sid,
                BufferEntry {
                    raw: st.raw(),
                    size,
                    host_readable: true,
                    guarded: false,
                },
            );
            bufs.push(st);
            push(
                &mut b,
                OpKind::Copy,
                &[
                    Access {
                        res: sid,
                        range: Range::Buffer {
                            offset: 0,
                            len: size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::TransferSrc,
                        shader: 0,
                        flags: psvi_plan::model::access_flags::CPU_ONLY,
                    },
                    Access {
                        res: id,
                        range: Range::Image(range),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    },
                ],
                RecOp::Copy(Copy {
                    src: sid,
                    dst: id,
                    region: CopyRegion::BufferToImage {
                        buffer_offset: 0,
                        row_length: 0,
                        aspect: asp,
                        mip: 0,
                        layer: 0,
                        layers: 1,
                        offset: [0; 3],
                        extent,
                    },
                }),
            );
        }
        let _ = rb_ids.len();
        rb_ids.push((id, asp, range, size, extent));
    }
    // The pass's own ops would be appended here (BLOCKERS below).
    let mut readbacks = Vec::new();
    for (i, (id, asp, range, size, extent)) in rb_ids.iter().enumerate() {
        let rb = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "readback",
                size: *size,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .expect("readback buffer");
        let rid = 2000 + i as u32;
        res.set_buffer(
            rid,
            BufferEntry {
                raw: rb.raw(),
                size: *size,
                host_readable: false,
                guarded: false,
            },
        );
        push(
            &mut b,
            OpKind::Copy,
            &[
                Access {
                    res: *id,
                    range: Range::Image(*range),
                    kind: AccessKind::Read,
                    usage: Usage::TransferSrc,
                    shader: 0,
                    flags: 0,
                },
                Access {
                    res: rid,
                    range: Range::Buffer {
                        offset: 0,
                        len: *size,
                    },
                    kind: AccessKind::Write,
                    usage: Usage::TransferDst,
                    shader: 0,
                    flags: 0,
                },
            ],
            RecOp::Copy(Copy {
                src: *id,
                dst: rid,
                region: CopyRegion::ImageToBuffer {
                    buffer_offset: 0,
                    row_length: 0,
                    aspect: *asp,
                    mip: 0,
                    layer: 0,
                    layers: 1,
                    offset: [0; 3],
                    extent: *extent,
                },
            }),
        );
        readbacks.push(rb);
    }

    let mut planner = Planner::new(Config::default());
    let mut plan = Plan::default();
    if let Err(e) = planner.plan(&b.0, &mut plan) {
        eprintln!("plan: {e}");
        return ExitCode::FAILURE;
    }
    let mut stage = RecordStage::new(
        &ctx,
        RecordConfig {
            threads: 2,
            split_draws: 256,
            breadcrumbs: true,
            timing: false,
            submit: true,
        },
    )
    .expect("record stage");
    let rep = match stage.run(
        &FrameIn {
            plan_input: &b.0,
            plan: &plan,
            input: &b.1,
            resources: &res,
            source: &NoPipelines,
            host: None,
            labels: None,
        },
        None,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("record: {e}");
            return ExitCode::FAILURE;
        }
    };
    let done = rep
        .batch_values
        .last()
        .map(|&v| ctx.queue().wait(v, Some(Duration::from_secs(20))));
    if let Some(Err(e)) = done {
        eprintln!(
            "GPU wait failed: {e}; breadcrumbs: {:?}",
            stage.breadcrumbs().map(|b| b.read())
        );
        return ExitCode::FAILURE;
    }
    // Host visibility of the readbacks.
    {
        let mut pool = psvi_vk::CommandPool::new(&ctx, "host").expect("pool");
        let mut r = pool.begin_primary().expect("begin");
        r.memory_barrier(psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let v = ctx
            .queue()
            .submit(psvi_vk::Batch::new().with(r.finish().expect("finish")))
            .expect("submit");
        let _ = ctx.queue().wait(v, Some(Duration::from_secs(20)));
    }
    println!(
        "record: {} nodes, {} batches, rejected {}",
        rep.nodes,
        rep.batch_values.len(),
        rep.ops.rejected_total()
    );

    for (i, t) in targets.iter().enumerate() {
        let got = readbacks[i].read(0, t.raw_bytes).expect("readback read");
        let tb = t.texel_bytes as usize;
        if let Some((p, data)) = &init[i] {
            let (m, _) = golden::compare(t.format, tb, t.width, t.height, &got, data, 1.0);
            println!(
                "  {}{} round trip vs start image (pass {p}): {}",
                t.role,
                t.slot,
                if m.identical {
                    "identical".to_string()
                } else {
                    format!("{} texels differ (plumbing error)", m.differing_texels)
                }
            );
        }
        let (m, diff) = golden::compare(t.format, tb, t.width, t.height, &got, &want[i], 16.0);
        println!(
            "  {}{} vs golden pass {}: identical {}, differing texels {} ({:.3}%), max diff {:.4}, mean diff {:.6}, PSNR {:.2} dB{}",
            t.role,
            t.slot,
            pass_no,
            m.identical,
            m.differing_texels,
            100.0 * m.differing_texels as f64 / m.texels.max(1) as f64,
            m.max_diff,
            m.mean_diff,
            m.psnr,
            if m.decoded { "" } else { " (raw bytes)" }
        );
        if let Some(dir) = &out_dir {
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(format!(
                "pass{pass_no}-{}{}-{}-diff.png",
                t.role, t.slot, t.aspect
            ));
            if std::fs::write(&path, golden::png_gray(t.width, t.height, &diff)).is_ok() {
                println!("    diff image: {}", path.display());
            }
        }
    }
    drop(stage);
    let _ = ctx.queue().wait(
        ctx.queue().timeline().last_submitted(),
        Some(Duration::from_secs(20)),
    );
    let verr = ctx.validation().error_count();
    println!("validation errors: {verr}");
    if real {
        let h = kernel_hits();
        if !h.is_empty() {
            eprintln!("kernel log reports GPU trouble after the run: {h:?}");
            return ExitCode::FAILURE;
        }
        println!("kernel log clean");
    }
    println!(
        "BLOCKERS for executing the pass's {} ops (not executed in this run):\n\
  1. resolve -> record adapter: psvi-resolve's ResolvedOp (stages, V#/T#/S#, flat SRT, user data, push window)\n\
     has no producer of psvi-record's RecordInput yet; the psvi-ir resolve/plan contract (REVIEW-1 B1/S4) is not landed,\n\
     and plan ops carry no op identity to find each op's resolved bindings.\n\
  2. graphics pipeline key inputs (formats, blend, raster, topology, vertex input; REVIEW-1 S6) and the dynamic state\n\
     (viewports/scissors, depth/stencil, bias, cull; renderDraw.cpp:320-435) from the register snapshot: nobody produces them.\n\
  3. descriptor materialisation: V# -> device buffer ranges (psvi-cache GuestBufferCache), T# -> detiled image views,\n\
     S# -> samplers, flattened SRT / shader data upload, address page table + fault buffer bindings, image heap set;\n\
     none is wired from resolve output to resource ids.\n\
  4. primitive-shader draws are mesh-shader draws in the translated code: psvi-vk does not enable VK_EXT_mesh_shader.\n\
  5. pipelines: psvi-compile's StoreCompiler needs the shader store and the translator library (KYTY_SHADER_LIB_DIR at\n\
     build time); modules missing from the store (module_id None) have no asynchronous translation path (REVIEW-1 S7).",
        pass.op_count()
    );
    if verr > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
