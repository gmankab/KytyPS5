//! Cache behaviour on lavapipe with synthetic guest memory (no captures needed).
// Publishing one range is the point of these calls.
#![allow(clippy::single_range_in_vec_init)]

mod common;

use ash::vk;
use common::*;
use psvi_cache::buffers::{ClassAMirror, GuestBufferCache, PageTable, PageTableLayout};
use psvi_cache::coherence::{ExplicitCoherence, NeverChanged};
use psvi_cache::gpu::{DeviceFeatures, Gpu};
use psvi_cache::samplers::SamplerCache;
use psvi_cache::stats::LocalCounters;
use psvi_cache::textures::{TextureCache, surface_of};
use psvi_desc::*;
use psvi_detile::{CpuDetiler, Detiler, surface_layout};
use psvi_host::MemError;
use psvi_vk::{Batch, Buffer, BufferDesc, CommandPool, Context, MemoryClass};
use std::sync::Arc;
use std::time::Duration;

/// Guest memory: one window of bytes at a base address.
struct VecMem {
    base: u64,
    bytes: std::sync::RwLock<Vec<u8>>,
}

impl psvi_host::GuestMemory for VecMem {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        let b = self.bytes.read().unwrap();
        let off = addr
            .checked_sub(self.base)
            .ok_or(MemError::Unmapped { addr })? as usize;
        let src = b
            .get(off..off + out.len())
            .ok_or(MemError::Unmapped { addr })?;
        out.copy_from_slice(src);
        Ok(())
    }
}

const BASE: u64 = 0x10_0000_0000;

fn mem(size: usize, seed: u64) -> VecMem {
    let mut v = vec![0u8; size];
    Rng(seed).fill(&mut v);
    VecMem {
        base: BASE,
        bytes: std::sync::RwLock::new(v),
    }
}

fn submit(ctx: &Context, pool: &mut CommandPool, f: impl FnOnce(&mut psvi_vk::Recorder<'_>)) {
    let mut rec = pool.begin_primary().unwrap();
    f(&mut rec);
    let list = rec.finish().unwrap();
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, Some(Duration::from_secs(60))).unwrap();
    ctx.queue().timeline().collect().unwrap();
}

/// T# words for a 2D texture.
fn tsharp(addr: u64, fmt: u16, w: u32, h: u32, tile: u8, levels: u8) -> [u32; 8] {
    let b = addr >> 8;
    let (w1, h1) = (w - 1, h - 1);
    [
        b as u32,
        ((b >> 32) as u32 & 0xFF) | (u32::from(fmt) << 20) | ((w1 & 3) << 30),
        (w1 >> 2) | (h1 << 14),
        0xFAC | (u32::from(levels - 1) << 16) | (u32::from(tile) << 20) | (9 << 28),
        0,
        u32::from(levels - 1) << 4,
        0,
        0,
    ]
}

#[test]
fn texture_upload_matches_cpu_detile() {
    let Some(ctx) = gpu_context("texture_upload") else {
        return;
    };
    let gpu = Gpu::new(&ctx, DeviceFeatures::default());
    let m = mem(8 << 20, 1);
    let tc = TextureCache::new(&ctx, gpu.clone(), Arc::new(NeverChanged), 64 << 20);
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let mut local = LocalCounters::default();
    // R8G8B8A8 Standard64KB 100x60, 3 levels; BC1 Standard4KB 64x64 with a mip tail.
    for (fmt, tile, w, h, lv) in [
        (56u16, 9u8, 100u32, 60u32, 3u8),
        (169, 5, 64, 64, 7),
        (22, 0x1b, 70, 33, 1),
        (56, 0, 40, 10, 2),
    ] {
        let words = tsharp(BASE + 0x10000, fmt, w, h, tile, lv);
        let td = TextureDescriptor::decode(&words, 8);
        let b = td.binding(TextureUsage::default()).unwrap();
        let view = tc
            .view_by_words(&words, 8, TextureUsage::default(), &m, 1, &mut local)
            .unwrap();
        assert_ne!(view, vk::ImageView::null());
        // Hit.
        assert_eq!(
            tc.view_by_words(&words, 8, TextureUsage::default(), &m, 1, &mut local)
                .unwrap(),
            view
        );
        // Expected linear bytes from the CPU detiler.
        let layout = surface_layout(&surface_of(&b.image).unwrap()).unwrap();
        let mut guest = vec![0u8; layout.total_size as usize];
        psvi_host::GuestMemory::read(&m, BASE + 0x10000, &mut guest).unwrap();
        let mut want = vec![0u8; layout.linear().size as usize];
        CpuDetiler::default()
            .detile(&layout, &guest, &mut want)
            .unwrap();
        // Upload, then copy the image back into a buffer with the same regions.
        let rb = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "rb",
                size: want.len() as u64,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .unwrap();
        let regions = psvi_cache::textures::copy_regions(&layout, vk::ImageAspectFlags::COLOR);
        let image = tc.image_handle(&b.image).unwrap();
        submit(&ctx, &mut pool, |r| {
            tc.record_uploads(r).unwrap();
            // SAFETY-free path: raw command through the device the test owns.
            let dev = ctx.raw_device();
            // SAFETY: recording command buffer; image and buffer alive until the wait.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    r.raw(),
                    image,
                    vk::ImageLayout::GENERAL,
                    rb.raw(),
                    &regions,
                )
            };
            r.memory_barrier(psvi_vk::MemoryDependency {
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::HOST,
                dst_access: vk::AccessFlags2::HOST_READ,
            });
        });
        let got = rb.read(0, want.len() as u64).unwrap();
        assert!(
            got == want,
            "format {fmt} tile {tile}: image contents differ from the CPU detile"
        );
        tc.end_frame(1);
    }
    tc.flush(&mut local);
    let s = tc.stats();
    assert_eq!(s.creations, 4);
    assert_eq!(s.hits, 4);
    drop(tc);
    ctx.queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(10)),
        )
        .unwrap();
    assert_clean(&ctx);
}

#[test]
fn coherence_rebuilds_changed_texture_and_budget_evicts() {
    let Some(ctx) = gpu_context("texture_coherence") else {
        return;
    };
    let gpu = Gpu::new(&ctx, DeviceFeatures::default());
    let m = mem(8 << 20, 2);
    let coh = Arc::new(ExplicitCoherence::default());
    let tc = TextureCache::new(&ctx, gpu, coh.clone(), 300_000);
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let mut l = LocalCounters::default();
    let words = tsharp(BASE, 56, 128, 128, 5, 1);
    let v1 = tc
        .view_by_words(&words, 8, TextureUsage::default(), &m, 1, &mut l)
        .unwrap();
    submit(&ctx, &mut pool, |r| {
        tc.record_uploads(r).unwrap();
    });
    tc.end_frame(1);
    coh.mark(BASE + 100..BASE + 200, 2);
    // Frame 2: the first hit notices the change and drops the image; the next lookup rebuilds.
    let _ = tc
        .view_by_words(&words, 8, TextureUsage::default(), &m, 3, &mut l)
        .unwrap();
    let v2 = tc
        .view_by_words(&words, 8, TextureUsage::default(), &m, 3, &mut l)
        .unwrap();
    tc.flush(&mut l);
    assert_eq!(tc.stats().creations, 2, "changed texture was rebuilt");
    let _ = (v1, v2);
    // Budget: many distinct textures over frames evict the old ones.
    for i in 0..20u64 {
        let w = tsharp(BASE + 0x10000 * (i + 1), 56, 128, 128, 5, 1);
        tc.view_by_words(&w, 8, TextureUsage::default(), &m, 10 + i, &mut l)
            .unwrap();
        submit(&ctx, &mut pool, |r| {
            tc.record_uploads(r).unwrap();
        });
        tc.end_frame(10 + i);
    }
    let s = tc.stats();
    assert!(
        s.evictions > 0 && s.resident_bytes <= 300_000 + 128 * 128 * 4 * 2,
        "{s:?}"
    );
    drop(tc);
    ctx.queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(10)),
        )
        .unwrap();
    assert_clean(&ctx);
}

#[test]
fn mirror_page_table_buffers() {
    let Some(ctx) = gpu_context("buffers") else {
        return;
    };
    let gpu = Gpu::new(&ctx, DeviceFeatures::default());
    let m = mem(8 << 20, 3);
    // Class A mirror over the first MiB.
    let mut mirror = ClassAMirror::new(&ctx, BASE, 1 << 20).unwrap();
    assert_eq!(
        mirror
            .publish(&m, &[BASE + 100..BASE + 300, BASE + 4096..BASE + 8192])
            .unwrap(),
        200 + 4096
    );
    let mut want = vec![0u8; 200];
    psvi_host::GuestMemory::read(&m, BASE + 100, &mut want).unwrap();
    assert_eq!(mirror.read(BASE + 100, 200).unwrap(), want);
    assert!(
        mirror
            .publish(&m, &[BASE + (1 << 20) - 4..BASE + (1 << 20) + 4])
            .is_err(),
        "range past the pool"
    );
    let info = mirror.info();
    assert_eq!(
        info.device_address(BASE + 16, 16),
        Some(info.device_base + 16)
    );
    assert_eq!(info.device_address(BASE + (1 << 20), 1), None);

    // Page table over a small window.
    let layout = PageTableLayout {
        lower_size: 1 << 37,
        ext_size: 1 << 30,
        heap_row_bits: 64,
        ..PageTableLayout::REFERENCE
    };
    assert_eq!(PageTableLayout::REFERENCE.pages(), 100_663_296);
    assert_eq!(PageTableLayout::REFERENCE.table_bytes(), 768 << 20);
    let pt = Arc::new(PageTable::new(&ctx, layout).unwrap());
    pt.map(info.guest_base, info.size, info.device_base)
        .unwrap();
    assert_eq!(
        pt.entry(BASE + 3 * 16384 + 5).unwrap(),
        info.device_base + 3 * 16384
    );
    assert_eq!(layout.page_index(0x0800_0000_0000), Some((1 << 37) >> 14));
    assert_eq!(layout.page_index(0x0800_0000_0000 + (1 << 30)), None);
    pt.inject_fault(BASE + 7 * 16384).unwrap();
    pt.inject_fault(0x0800_0000_4000).unwrap();
    let (pages, rows) = pt.collect_faults().unwrap();
    assert_eq!(pages, vec![BASE + 7 * 16384, 0x0800_0000_4000]);
    assert!(rows.is_empty());
    assert!(pt.collect_faults().unwrap().0.is_empty(), "bitmap cleared");

    // Guest buffers: exact hit, containment, merge of overlapping ranges, page entries.
    let coh = Arc::new(ExplicitCoherence::default());
    let bc = GuestBufferCache::new(&ctx, gpu, Some(Arc::clone(&pt)), coh.clone(), 1 << 20);
    let mut l = LocalCounters::default();
    let a = BASE + 0x20_0000;
    let b1 = bc.get(&m, a + 100, 1000, 1, &mut l).unwrap();
    assert_eq!(b1.offset, 100);
    let b2 = bc.get(&m, a + 100, 1000, 1, &mut l).unwrap();
    assert_eq!(b1, b2);
    let inner = bc.get(&m, a + 200, 10, 1, &mut l).unwrap();
    assert_eq!(
        inner.buffer, b1.buffer,
        "contained range served by the same buffer"
    );
    let merged = bc.get(&m, a + 16000, 40000, 1, &mut l).unwrap();
    assert_ne!(merged.buffer, b1.buffer);
    assert_eq!(
        merged.offset, 16000,
        "merged buffer starts at the old entry's start"
    );
    assert_eq!(pt.entry(a).unwrap(), merged.device_address - 16000);
    let mut pool = CommandPool::new(&ctx, "b").unwrap();
    // Verify the upload: copy the buffer back.
    let rb = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "rb",
            size: 4096,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::Readback,
        },
    )
    .unwrap();
    submit(&ctx, &mut pool, |r| {
        bc.record_uploads(r).unwrap();
        // SAFETY: recording; both buffers alive until the wait.
        unsafe {
            ctx.raw_device().cmd_copy_buffer(
                r.raw(),
                merged.buffer,
                rb.raw(),
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: 4096,
                }],
            )
        };
        r.memory_barrier(psvi_vk::MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
    });
    let mut want = vec![0u8; 4096];
    psvi_host::GuestMemory::read(&m, a, &mut want).unwrap();
    assert_eq!(rb.read(0, 4096).unwrap(), want);
    // Coherence: a marked change re-uploads once in the next frame.
    let before = bc.stats().upload_bytes;
    coh.mark(a + 10..a + 20, 2);
    bc.get(&m, a + 100, 1000, 3, &mut l).unwrap();
    bc.get(&m, a + 100, 1000, 3, &mut l).unwrap();
    assert!(bc.stats().upload_bytes > before);
    let after = bc.stats().upload_bytes;
    bc.get(&m, a + 100, 1000, 4, &mut l).unwrap();
    assert_eq!(bc.stats().upload_bytes, after, "no change, no upload");
    submit(&ctx, &mut pool, |r| {
        bc.record_uploads(r).unwrap();
    });
    bc.end_frame(4).unwrap();
    // Budget: fill past 1 MiB over frames and check eviction clears page entries.
    for i in 0..8u64 {
        bc.get(
            &m,
            BASE + 0x30_0000 + i * 0x4_0000,
            0x4_0000,
            10 + i,
            &mut l,
        )
        .unwrap();
        submit(&ctx, &mut pool, |r| {
            bc.record_uploads(r).unwrap();
        });
        bc.end_frame(10 + i).unwrap();
    }
    let s = bc.stats();
    assert!(
        s.evictions > 0 && s.resident_bytes <= (1 << 20) + 0x4_0000,
        "{s:?}"
    );
    assert_eq!(pt.entry(a).unwrap(), 0, "evicted buffer's pages unmapped");
    drop(bc);
    drop(mirror);
    ctx.queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(10)),
        )
        .unwrap();
    assert_clean(&ctx);
}

#[test]
fn samplers_dedupe_by_state() {
    let Some(ctx) = gpu_context("samplers") else {
        return;
    };
    let gpu = Gpu::new(
        &ctx,
        DeviceFeatures {
            max_sampler_lod_bias: 15.0,
            ..Default::default()
        },
    );
    let sc = SamplerCache::new(gpu, 4000);
    let mut l = LocalCounters::default();
    let a = SamplerDescriptor::decode(&[0, 13 << 20, (1 << 20) | (1 << 22) | (2 << 26), 0]);
    // Same state, different perf bits (ignored by the derivation).
    let b = SamplerDescriptor::decode(&[
        0,
        (13 << 20) | (5 << 24),
        (1 << 20) | (1 << 22) | (2 << 26),
        0,
    ]);
    let c = SamplerDescriptor::decode(&[3 | (3 << 3), 0, 0, 0]); // mirror-once: falls back without the feature
    let sa = sc.get(&a, SamplerUsage::default(), 1, &mut l).unwrap();
    let sb = sc.get(&b, SamplerUsage::default(), 1, &mut l).unwrap();
    assert_eq!(sa, sb);
    let _ = sc.get(&c, SamplerUsage::default(), 1, &mut l).unwrap();
    assert_eq!(sc.get(&a, SamplerUsage::default(), 1, &mut l).unwrap(), sa);
    sc.flush(&mut l);
    assert_eq!(sc.stats().creations, 2);
    drop(sc);
    assert_clean(&ctx);
}
