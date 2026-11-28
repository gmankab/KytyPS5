//! Image parity of the GPU scale/convert step with the CPU port of the reference presenter
//! ([`psvi_present::oracle`]), on lavapipe with validation (and synchronization validation) on.
//!
//! Inputs: synthetic gradients in every display-buffer class (8-bit SDR, 10-bit PQ, FP16
//! linear, FP16 PQ-nits), and the reference frame stored in a capture (`reference.rgba`, path
//! from `PSVI_CAPTURE`; skipped when unset). Requirement: identical, or at most 1 LSB of the
//! target format per channel; the measured maximum is printed per case.
//!
//! GPU tests run only with `VK_DRIVER_FILES` pointing at the lavapipe ICD; nothing here opens a
//! window or a surface.

use ash::vk;
use psvi_present::format::{SOURCE_LINEAR, SOURCE_PQ};
use psvi_present::gpu::{HostImage, PresentPath, Scaler};
use psvi_present::oracle::{CpuImage, f32_to_f16, max_lsb_diff, present_cpu, present_cpu_biased};
use psvi_present::{Filter, PresentParams, ScaleMode};
use psvi_vk::{Batch, CommandPool, Context, ContextConfig, DevicePolicy};

fn gpu_context(test: &str) -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") {
        eprintln!(
            "SKIP {test}: set VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json (lavapipe only)"
        );
        return None;
    }
    assert!(
        std::env::var("PSVI_ALLOW_REAL_GPU").is_err(),
        "tests never run on the real GPU"
    );
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-present-{test}"),
        policy: DevicePolicy::CpuOnly,
        validation: true,
        print_validation: true,
        sync_validation: true,
    })
    .expect("lavapipe context");
    assert!(ctx.caps().is_cpu);
    Some(ctx)
}

/// Runs the GPU step and returns the target's pixels.
fn run_gpu(
    ctx: &Context,
    pool: &mut CommandPool,
    scaler: &Scaler<'_>,
    src: &CpuImage,
    dst_format: vk::Format,
    dst: (u32, u32),
    p: &PresentParams,
) -> (CpuImage, PresentPath) {
    let s = HostImage::new(
        ctx,
        "src",
        src.format,
        vk::Extent2D {
            width: src.width,
            height: src.height,
        },
        false,
    )
    .unwrap();
    s.upload(pool, &src.data, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .unwrap();
    let t = HostImage::new(
        ctx,
        "dst",
        dst_format,
        vk::Extent2D {
            width: dst.0,
            height: dst.1,
        },
        true,
    )
    .unwrap();
    let r = pool.begin_primary().unwrap();
    let path = scaler
        .record(
            r.raw(),
            &s.as_source(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            &t.as_target(),
            p,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )
        .unwrap();
    let list = r.finish().unwrap();
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, None).unwrap();
    let px = t
        .readback(pool, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .unwrap();
    (CpuImage::new(dst_format, dst.0, dst.1, px).unwrap(), path)
}

/// A gradient with fine detail (so filtering matters) in `format`.
fn gradient(format: vk::Format, w: u32, h: u32, scale: f32) -> CpuImage {
    let px: Vec<[f32; 4]> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let fx = x as f32 / (w - 1) as f32;
                let fy = y as f32 / (h - 1) as f32;
                let checker = if (x / 3 + y / 2) % 2 == 0 { 0.15 } else { 0.0 };
                [
                    fx * scale,
                    fy * scale,
                    ((1.0 - fx) * 0.8 + checker) * scale,
                    1.0 - 0.5 * fy,
                ]
            })
        })
        .collect();
    let mut img = CpuImage::encode(format, w, h, &px).unwrap();
    if format == vk::Format::R16G16B16A16_SFLOAT {
        // Exact halves: re-encode so the stored values are what both paths read.
        img.data = px
            .iter()
            .flat_map(|p| p.iter().flat_map(|&c| f32_to_f16(c).to_le_bytes()))
            .collect();
    }
    img
}

struct Case {
    name: &'static str,
    src: CpuImage,
    dst_format: vk::Format,
    dst: (u32, u32),
    params: PresentParams,
    path: PresentPath,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let modes = [
        (ScaleMode::Fit, Filter::Linear),
        (ScaleMode::Stretch, Filter::Linear),
        (ScaleMode::Fit, Filter::Nearest),
        (ScaleMode::Stretch, Filter::Nearest),
    ];
    for (mode, filter) in modes {
        let base = PresentParams {
            mode,
            filter,
            ..PresentParams::default()
        };
        // 8-bit SDR display buffer (reinterpreted UNORM) to an SDR window: upscale, letterbox,
        // downscale.
        for (dst, name) in [
            ((100, 75), "sdr8 up"),
            ((120, 60), "sdr8 pillarbox"),
            ((40, 37), "sdr8 down"),
        ] {
            v.push(Case {
                name,
                src: gradient(vk::Format::R8G8B8A8_UNORM, 64, 48, 1.0),
                dst_format: vk::Format::B8G8R8A8_UNORM,
                dst,
                params: base,
                path: PresentPath::Blit,
            });
        }
        // 10-bit PQ buffer to an HDR10 window (blit) and to an SDR window (Hdr10ToSdr draw).
        let pq = gradient(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 36, 1.0);
        v.push(Case {
            name: "pq10 to hdr10",
            src: pq.clone(),
            dst_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            dst: (96, 60),
            params: PresentParams {
                hdr_target: true,
                source_flags: SOURCE_PQ,
                ..base
            },
            path: PresentPath::Blit,
        });
        v.push(Case {
            name: "pq10 to sdr",
            src: pq,
            dst_format: vk::Format::B8G8R8A8_UNORM,
            dst: (96, 60),
            params: PresentParams {
                source_flags: SOURCE_PQ,
                ..base
            },
            path: PresentPath::Draw,
        });
        // FP16 linear buffer to SDR (LinearToSrgb) and to HDR10 (SdrToHdr10, linear).
        let lin = gradient(vk::Format::R16G16B16A16_SFLOAT, 48, 27, 1.2);
        v.push(Case {
            name: "fp16 linear to sdr",
            src: lin.clone(),
            dst_format: vk::Format::B8G8R8A8_UNORM,
            dst: (80, 45),
            params: PresentParams {
                source_flags: SOURCE_LINEAR,
                ..base
            },
            path: PresentPath::Draw,
        });
        v.push(Case {
            name: "fp16 linear to hdr10",
            src: lin,
            dst_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            dst: (80, 45),
            params: PresentParams {
                hdr_target: true,
                source_flags: SOURCE_LINEAR,
                ..base
            },
            path: PresentPath::Draw,
        });
        // FP16 PQ (values in nits) to SDR (Hdr10ToSdr, linear) and HDR10 (LinearToPq / 10000).
        let nits = gradient(vk::Format::R16G16B16A16_SFLOAT, 48, 27, 1500.0);
        v.push(Case {
            name: "fp16 nits to sdr",
            src: nits.clone(),
            dst_format: vk::Format::B8G8R8A8_UNORM,
            dst: (80, 45),
            params: PresentParams {
                source_flags: SOURCE_PQ | SOURCE_LINEAR,
                ..base
            },
            path: PresentPath::Draw,
        });
        v.push(Case {
            name: "fp16 nits to hdr10",
            src: nits,
            dst_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            dst: (80, 45),
            params: PresentParams {
                hdr_target: true,
                source_flags: SOURCE_PQ | SOURCE_LINEAR,
                ..base
            },
            path: PresentPath::Draw,
        });
    }
    v
}

/// Max LSB difference and differing pixel count. Nearest filtering: a pixel whose sampling
/// coordinate lies exactly on a texel boundary may take either texel (Vulkan leaves this to the
/// sub-texel precision), so each pixel is compared with the oracle at biases of 0 and +-1/512
/// texel on each axis and the closest candidate counts. Linear: plain comparison.
fn compare(got: &CpuImage, want: &CpuImage, src: &CpuImage, p: &PresentParams) -> (u32, usize) {
    if p.filter != Filter::Nearest {
        return max_lsb_diff(got, want).unwrap();
    }
    let e = 1.0 / 512.0;
    let mut candidates = vec![want.clone()];
    for bu in [-e, 0.0, e] {
        for bv in [-e, 0.0, e] {
            if bu != 0.0 || bv != 0.0 {
                candidates.push(
                    present_cpu_biased(src, want.format, want.width, want.height, p, (bu, bv))
                        .unwrap(),
                );
            }
        }
    }
    let bpp = got.data.len() / (got.width * got.height) as usize;
    let (mut worst, mut count) = (0, 0);
    for i in 0..(got.width * got.height) as usize {
        let px = |img: &CpuImage| {
            CpuImage::new(img.format, 1, 1, img.data[i * bpp..(i + 1) * bpp].to_vec()).unwrap()
        };
        let g = px(got);
        let d = candidates
            .iter()
            .map(|c| max_lsb_diff(&g, &px(c)).unwrap().0)
            .min()
            .unwrap();
        worst = worst.max(d);
        count += usize::from(d > 0);
    }
    (worst, count)
}

#[test]
fn gpu_matches_reference_oracle_on_gradients() {
    let Some(ctx) = gpu_context("gradients") else {
        return;
    };
    if !psvi_present::gpu::shaders_available() {
        eprintln!("SKIP gradients: conversion shaders not compiled (glslc missing)");
        return;
    }
    let mut pool = CommandPool::new(&ctx, "present-test").unwrap();
    let scaler = Scaler::new(&ctx).unwrap();
    let mut worst_all = 0;
    for c in cases() {
        let (got, path) = run_gpu(
            &ctx,
            &mut pool,
            &scaler,
            &c.src,
            c.dst_format,
            c.dst,
            &c.params,
        );
        assert_eq!(path, c.path, "{}", c.name);
        let want = present_cpu(&c.src, c.dst_format, c.dst.0, c.dst.1, &c.params).unwrap();
        let (worst, count) = compare(&got, &want, &c.src, &c.params);
        eprintln!(
            "{:<22} {:?}/{:?} -> {:?} {}x{}: max {} LSB, {} of {} pixels differ",
            c.name,
            c.params.mode,
            c.params.filter,
            c.dst_format,
            c.dst.0,
            c.dst.1,
            worst,
            count,
            c.dst.0 * c.dst.1
        );
        worst_all = worst_all.max(worst);
        assert!(worst <= 1, "{}: max difference {worst} LSB", c.name);
    }
    eprintln!("overall max difference: {worst_all} LSB");
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
}

#[test]
fn gpu_matches_reference_oracle_on_capture_frame() {
    let Some(dir) = std::env::var_os("PSVI_CAPTURE").filter(|d| !d.is_empty()) else {
        eprintln!("SKIP capture frame: PSVI_CAPTURE (a capture directory) is unset");
        return;
    };
    let Some(ctx) = gpu_context("capture") else {
        return;
    };
    let cap = psvi_capture::Capture::open(&dir).expect("capture");
    let (w, h) = match (cap.header().reference_width, cap.header().reference_height) {
        (Some(w), Some(h)) => (w as u32, h as u32),
        _ => {
            eprintln!("SKIP capture frame: the capture has no reference image");
            return;
        }
    };
    let rgba =
        std::fs::read(std::path::Path::new(&dir).join("reference.rgba")).expect("reference.rgba");
    let src = CpuImage::new(vk::Format::R8G8B8A8_UNORM, w, h, rgba).unwrap();
    let mut pool = CommandPool::new(&ctx, "present-capture").unwrap();
    let scaler = Scaler::new(&ctx).unwrap();
    for (mode, filter, dst) in [
        (ScaleMode::Fit, Filter::Linear, (1920, 1080)),
        (ScaleMode::Fit, Filter::Linear, (1280, 800)),
        (ScaleMode::Stretch, Filter::Linear, (1280, 800)),
        (ScaleMode::Fit, Filter::Nearest, (1600, 900)),
    ] {
        let p = PresentParams {
            mode,
            filter,
            ..PresentParams::default()
        };
        let (got, path) = run_gpu(
            &ctx,
            &mut pool,
            &scaler,
            &src,
            vk::Format::B8G8R8A8_UNORM,
            dst,
            &p,
        );
        assert_eq!(path, PresentPath::Blit);
        let want = present_cpu(&src, vk::Format::B8G8R8A8_UNORM, dst.0, dst.1, &p).unwrap();
        let (worst, count) = compare(&got, &want, &src, &p);
        eprintln!(
            "capture {w}x{h} {mode:?}/{filter:?} -> {}x{}: max {worst} LSB, {count} of {} pixels differ",
            dst.0,
            dst.1,
            dst.0 * dst.1
        );
        assert!(worst <= 1, "max difference {worst} LSB");
    }
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
}

/// The display buffers the title registers, as recorded in the capture (RegisterBuffers2 call:
/// args after the kind are handle, set index, start index, buffer count, category; the blob is
/// the buffer pointers then the attribute). Checks that the format decodes and matches the
/// reference image's extent.
#[test]
fn capture_display_buffers_decode() {
    let Some(dir) = std::env::var_os("PSVI_CAPTURE").filter(|d| !d.is_empty()) else {
        eprintln!("SKIP display buffers: PSVI_CAPTURE is unset");
        return;
    };
    let cap = psvi_capture::Capture::open(&dir).expect("capture");
    let mut found = 0;
    for rec in cap.calls() {
        let rec = rec.expect("call record");
        let psvi_capture::Call::VideoOut { kind, args } = rec.call() else {
            continue;
        };
        if kind != psvi_capture::VideoOutKind::RegisterBuffers2 {
            continue;
        }
        let n = args.get(3).unwrap_or(0).clamp(0, 16) as usize;
        let blob = rec.blob().expect("blob");
        let (addrs, attr) =
            psvi_present::format::parse_register_buffers_blob(&blob, n).expect("attribute");
        let f = attr.display_format().expect("display format");
        eprintln!(
            "RegisterBuffers2: set {} start {} buffers {} category {} {}x{} pixel_format {:#018x} -> {:?} flags {} premultiplied {}",
            args.get(1).unwrap_or(-1),
            args.get(2).unwrap_or(-1),
            addrs.len(),
            args.get(4).unwrap_or(-1),
            attr.width,
            attr.height,
            attr.pixel_format,
            f.vk_format,
            f.source_flags,
            attr.premultiplied_alpha()
        );
        if let (Some(w), Some(h)) = (cap.header().reference_width, cap.header().reference_height) {
            assert_eq!((u64::from(attr.width), u64::from(attr.height)), (w, h));
        }
        found += 1;
    }
    if found == 0 {
        eprintln!("the capture holds no RegisterBuffers2 call");
    }
}
