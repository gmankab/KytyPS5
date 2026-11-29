//! One real frame through the caches on lavapipe: every distinct T#, V# and S# of frame 0 of an
//! oracle dump, with guest memory from the matching capture. Needs `PSVI_ORACLE` (dump
//! directory), `PSVI_CAPTURE` (capture directory) and `VK_DRIVER_FILES` (lavapipe); skips
//! otherwise. Prints coverage, memory and hit-cost numbers (`--nocapture`).
// Publishing one range is the point of these calls.
#![allow(clippy::single_range_in_vec_init)]

mod common;

use common::*;
use psvi_cache::buffers::{ClassAMirror, GuestBufferCache, PageTable, PageTableLayout};
use psvi_cache::coherence::NeverChanged;
use psvi_cache::gpu::{DeviceFeatures, Gpu};
use psvi_cache::gpu_detile::GpuDetiler;
use psvi_cache::samplers::SamplerCache;
use psvi_cache::stats::LocalCounters;
use psvi_cache::textures::{TextureCache, surface_of};
use psvi_desc::oracle::{self, RawDesc};
use psvi_desc::*;
use psvi_detile::{CpuDetiler, Detiler, surface_layout};
use psvi_host::MemError;
use psvi_vk::{Batch, CommandPool, Context};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Capture memory as the host guest-memory trait.
struct CapMem<'a>(psvi_capture::GuestMemory<'a>);

impl psvi_host::GuestMemory for CapMem<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.0
            .read(addr, out)
            .map_err(|_| MemError::Unmapped { addr })
    }
}

fn submit(ctx: &Context, pool: &mut CommandPool, f: impl FnOnce(&mut psvi_vk::Recorder<'_>)) {
    let mut rec = pool.begin_primary().unwrap();
    f(&mut rec);
    let list = rec.finish().unwrap();
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, Some(Duration::from_secs(300))).unwrap();
    ctx.queue().timeline().collect().unwrap();
}

fn rss_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .unwrap_or(0)
        >> 10
}

#[test]
fn frame0_through_the_caches() {
    let (Some(odir), Some(cdir)) = (
        std::env::var_os("PSVI_ORACLE"),
        std::env::var_os("PSVI_CAPTURE"),
    ) else {
        eprintln!("SKIP frame0: set PSVI_ORACLE (oracle dump dir) and PSVI_CAPTURE (capture dir)");
        return;
    };
    let Some(ctx) = gpu_context("frame0") else {
        return;
    };
    let odir = PathBuf::from(odir);
    let ops = oracle::parse_ops(&oracle::read(&odir.join("ops.bin")).unwrap()).unwrap();
    let frame0: HashSet<u64> = ops
        .iter()
        .filter(|o| o.frame == 0)
        .map(|o| o.ordinal)
        .collect();
    let mut images: HashMap<RawDesc, u64> = HashMap::new();
    let mut buffers: HashMap<RawDesc, u64> = HashMap::new();
    let mut samplers: HashMap<RawDesc, u64> = HashMap::new();
    let snaps = oracle::read(&odir.join("snapshots").join("snapshots.bin")).unwrap();
    oracle::for_each_snapshot(&snaps, |c| {
        if frame0.contains(&c.op) {
            for d in &c.images {
                *images.entry(*d).or_default() += 1;
            }
            for d in &c.buffers {
                *buffers.entry(*d).or_default() += 1;
            }
            for d in &c.samplers {
                *samplers.entry(*d).or_default() += 1;
            }
        }
    })
    .unwrap();
    drop(snaps);
    let target_addrs: HashSet<u64> = ops
        .iter()
        .filter(|o| o.frame == 0)
        .flat_map(|o| {
            o.colors
                .iter()
                .map(|c| c.addr)
                .chain(o.depth.iter().flat_map(|d| [d.z_addr, d.stencil_addr]))
        })
        .collect();
    eprintln!(
        "frame 0: {} distinct T#, {} V#, {} S#",
        images.len(),
        buffers.len(),
        samplers.len()
    );

    let cap = psvi_capture::Capture::open(&cdir).expect("capture");
    let f0 = cap.frames().first().copied().expect("a frame");
    let mem = CapMem(cap.memory_at(f0.end_call.saturating_sub(1)));
    let gm: &dyn psvi_host::GuestMemory = &mem;

    // Pool geometry from the title's globals.
    let g = psvi_title::POOL_GLOBALS;
    let base = psvi_host::GuestMemory::read_u64(gm, psvi_title::guest(g.base)).unwrap_or(0);
    let total = psvi_host::GuestMemory::read_u64(gm, psvi_title::guest(g.total_u64)).unwrap_or(0);
    eprintln!("chunk pool: base {base:#x} total {} KiB", total >> 10);

    let gpu = Gpu::new(
        &ctx,
        DeviceFeatures {
            max_sampler_lod_bias: 15.0,
            ..Default::default()
        },
    );
    let rss0 = rss_mib();
    let mut cmd = CommandPool::new(&ctx, "frame0").unwrap();

    // --- class A mirror ---
    let mut mirror_info = None;
    if base != 0 && total != 0 && total < (1 << 32) {
        let mut m = ClassAMirror::new(&ctx, base, total).unwrap();
        let t = Instant::now();
        let n = m.publish(gm, &[base..base + total]).unwrap();
        eprintln!(
            "class A: published {} MiB in {:.1} ms",
            n >> 20,
            t.elapsed().as_secs_f64() * 1e3
        );
        let probe = m.read(base, 64).unwrap();
        let mut want = vec![0u8; 64];
        gm.read(base, &mut want).unwrap();
        assert_eq!(probe, want, "mirror holds the guest bytes");
        mirror_info = Some((m.info(), m));
    }

    // --- page table (reduced window: 128 GiB low space, the extended window) ---
    let layout = PageTableLayout {
        lower_size: 1 << 37,
        ..PageTableLayout::REFERENCE
    };
    let pt = Arc::new(PageTable::new(&ctx, layout).unwrap());
    if let Some((info, _)) = &mirror_info {
        pt.map(info.guest_base, info.size, info.device_base)
            .unwrap();
    }

    // --- buffers ---
    let bc = GuestBufferCache::new(
        &ctx,
        gpu.clone(),
        Some(Arc::clone(&pt)),
        Arc::new(NeverChanged),
        256 << 20,
    );
    let mut local = LocalCounters::default();
    let mut bstat: BTreeMap<String, u64> = BTreeMap::new();
    let mut buf_keys = Vec::new();
    let t = Instant::now();
    let mut frame = 1u64;
    let mut sorted_b: Vec<_> = buffers.keys().copied().collect();
    sorted_b.sort_by_key(|d| d.words);
    for (i, d) in sorted_b.iter().enumerate() {
        let v = BufferDescriptor::decode(&[d.words[0], d.words[1], d.words[2], d.words[3]]);
        let Some((a, s)) = v.range() else {
            *bstat.entry("null".into()).or_default() += 1;
            continue;
        };
        if let Some((info, _)) = &mirror_info {
            if info.device_address(a, s).is_some() {
                *bstat.entry("class A (mirror)".into()).or_default() += 1;
                continue;
            }
        }
        match bc.get(gm, a, s, frame, &mut local) {
            Ok(_) => {
                *bstat.entry("ok".into()).or_default() += 1;
                buf_keys.push((a, s));
            }
            Err(e) => {
                *bstat
                    .entry(format!(
                        "fail: {}",
                        e.to_string().split("0x").next().unwrap_or("")
                    ))
                    .or_default() += 1
            }
        }
        if i % 100 == 99 {
            submit(&ctx, &mut cmd, |r| {
                bc.record_uploads(r).unwrap();
            });
            bc.end_frame(frame).unwrap();
            frame += 1;
        }
    }
    submit(&ctx, &mut cmd, |r| {
        bc.record_uploads(r).unwrap();
    });
    bc.flush(&mut local);
    let bs = bc.stats();
    eprintln!(
        "buffers: {:?} in {:.0} ms",
        bstat,
        t.elapsed().as_secs_f64() * 1e3
    );
    eprintln!(
        "buffers stats: {bs:?}; created outside the page-table window: {}",
        bc.outside_page_table
            .load(std::sync::atomic::Ordering::Relaxed)
    );

    // --- textures ---
    let tc = TextureCache::new(&ctx, gpu.clone(), Arc::new(NeverChanged), 256 << 20);
    let mut tstat: BTreeMap<String, u64> = BTreeMap::new();
    let mut bindings = Vec::new();
    let mut raws: Vec<RawDesc> = Vec::new();
    let mut target_alias = 0;
    let mut sorted_t: Vec<_> = images.keys().copied().collect();
    sorted_t.sort_by_key(|d| d.words);
    let t = Instant::now();
    let mut peak = 0u64;
    let mut guest_bytes = 0u64;
    for (i, d) in sorted_t.iter().enumerate() {
        let td = TextureDescriptor::decode(&d.words, d.dword_count);
        let b = match td.binding(TextureUsage::default()) {
            Ok(b) => b,
            Err(e) => {
                *tstat.entry(format!("decode: {e}")).or_default() += 1;
                continue;
            }
        };
        if target_addrs.contains(&b.image.address) {
            target_alias += 1;
        }
        if let Ok(l) = surface_of(&b.image)
            .and_then(|s| surface_layout(&s).map_err(|e| psvi_cache::Error::Detile(e.to_string())))
        {
            guest_bytes += l.total_size;
        }
        match tc.view(&b, gm, frame, &mut local) {
            Ok(_) => {
                *tstat.entry("ok".into()).or_default() += 1;
                bindings.push(b);
                raws.push(*d);
            }
            Err(e) => {
                let win = match cap.range_of(b.image.address) {
                    None => "address in no capture range",
                    Some(r) => {
                        if r.end() < b.image.address + 1 {
                            "past range"
                        } else {
                            "range partly recorded"
                        }
                    }
                };
                *tstat
                    .entry(format!(
                        "fail: {} [{} {}]",
                        e.to_string().split("0x").next().unwrap_or(""),
                        b.image.tile_mode.name(),
                        win
                    ))
                    .or_default() += 1
            }
        }
        if i % 50 == 49 {
            submit(&ctx, &mut cmd, |r| {
                tc.record_uploads(r).unwrap();
            });
            peak = peak.max(tc.stats().resident_bytes);
            tc.end_frame(frame);
            frame += 1;
        }
    }
    submit(&ctx, &mut cmd, |r| {
        tc.record_uploads(r).unwrap();
    });
    tc.flush(&mut local);
    let ts = tc.stats();
    peak = peak.max(ts.resident_bytes);
    eprintln!(
        "textures: {:?} in {:.0} ms; guest bytes of all images {} MiB; T# at a colour/depth target address: {}",
        tstat,
        t.elapsed().as_secs_f64() * 1e3,
        guest_bytes >> 20,
        target_alias
    );
    eprintln!("texture failure reasons: {:?}", tc.failure_reasons());
    eprintln!(
        "textures stats: {ts:?}; peak resident {} MiB; views {}",
        peak >> 20,
        tc.view_count()
    );

    // --- samplers ---
    let sc = SamplerCache::new(gpu.clone(), 4000);
    let mut sok = 0;
    let mut sfail = 0;
    let svec: Vec<SamplerDescriptor> = samplers
        .keys()
        .map(|d| SamplerDescriptor::decode(&[d.words[0], d.words[1], d.words[2], d.words[3]]))
        .collect();
    for s in &svec {
        match sc.get(s, SamplerUsage::default(), frame, &mut local) {
            Ok(_) => sok += 1,
            Err(_) => sfail += 1,
        }
    }
    sc.flush(&mut local);
    eprintln!("samplers: {sok} ok, {sfail} failed; {:?}", sc.stats());
    eprintln!("RSS: {} MiB before caches, {} MiB now", rss0, rss_mib());

    // --- hit cost under 1/4/8 threads (resident entries only) ---
    let resident: Vec<TextureBinding> = bindings.iter().rev().take(256).copied().collect();
    let resident_raw: Vec<RawDesc> = raws.iter().rev().take(256).copied().collect();
    for b in &resident {
        let _ = tc.view(b, gm, frame, &mut local);
    }
    for d in &resident_raw {
        let _ = tc.view_by_words(
            &d.words,
            d.dword_count,
            TextureUsage::default(),
            gm,
            frame,
            &mut local,
        );
    }
    let bufs: Vec<(u64, u64)> = buf_keys.iter().rev().take(256).copied().collect();
    for &(a, s) in &bufs {
        let _ = bc.get(gm, a, s, frame, &mut local);
    }
    submit(&ctx, &mut cmd, |r| {
        tc.record_uploads(r).unwrap();
        bc.record_uploads(r).unwrap();
    });
    for threads in [1usize, 4, 8] {
        let iters = 200_000usize;
        let measure = |kind: u32| -> f64 {
            let t = Instant::now();
            std::thread::scope(|s| {
                for w in 0..threads {
                    let (tc, bc, sc, resident, bufs, svec, rr) =
                        (&tc, &bc, &sc, &resident, &bufs, &svec, &resident_raw);
                    s.spawn(move || {
                        let mut l = LocalCounters::default();
                        for i in 0..iters {
                            let j = i.wrapping_mul(2654435761).wrapping_add(w * 7919);
                            match kind {
                                0 => {
                                    let b = &resident[j % resident.len()];
                                    let _ = std::hint::black_box(tc.view(b, gm, frame, &mut l));
                                }
                                3 => {
                                    let d = &rr[j % rr.len()];
                                    let _ = std::hint::black_box(tc.view_by_words(
                                        &d.words,
                                        d.dword_count,
                                        TextureUsage::default(),
                                        gm,
                                        frame,
                                        &mut l,
                                    ));
                                }
                                1 => {
                                    let (a, sz) = bufs[j % bufs.len()];
                                    let _ = std::hint::black_box(bc.get(gm, a, sz, frame, &mut l));
                                }
                                _ => {
                                    let sd = &svec[j % svec.len()];
                                    let _ = std::hint::black_box(sc.get(
                                        sd,
                                        SamplerUsage::default(),
                                        frame,
                                        &mut l,
                                    ));
                                }
                            }
                        }
                        assert_eq!(l.hits, l.lookups, "all hits");
                    });
                }
            });
            t.elapsed().as_secs_f64() * 1e9 / iters as f64
        };
        if !resident.is_empty() {
            eprintln!(
                "hit cost, {threads} thread(s): texture view by binding {:.0} ns, by raw T# words {:.0} ns, buffer {:.0} ns, sampler {:.0} ns (wall time per lookup per thread)",
                measure(0),
                measure(3),
                if bufs.is_empty() { 0.0 } else { measure(1) },
                measure(2)
            );
        }
    }

    // --- real tiled textures: CPU detiler vs reference shaders ---
    if psvi_cache::gpu_detile::shaders_available() {
        let gd = GpuDetiler::new(&ctx).unwrap();
        let cpu = CpuDetiler::default();
        let mut by_mode: BTreeMap<String, (u32, u32)> = BTreeMap::new();
        let mut seen = HashSet::new();
        for b in &bindings {
            let Ok(desc) = surface_of(&b.image) else {
                continue;
            };
            let Ok(l) = surface_layout(&desc) else {
                continue;
            };
            if l.block.is_none() || l.total_size > (16 << 20) || !seen.insert(b.image) {
                continue;
            }
            let key = format!("{} {}", b.image.tile_mode.name(), b.image.format.name());
            if by_mode.get(&key).is_some_and(|(p, f)| p + f >= 4) {
                continue;
            }
            let mut guest = vec![0u8; l.total_size as usize];
            if gm.read(b.image.address, &mut guest).is_err() {
                continue;
            }
            let n = l.linear().size as usize;
            let (mut x, mut y) = (vec![0u8; n], vec![0u8; n]);
            cpu.detile(&l, &guest, &mut x).unwrap();
            gd.detile(&l, &guest, &mut y).unwrap();
            let e = by_mode.entry(key).or_default();
            if x == y { e.0 += 1 } else { e.1 += 1 }
        }
        let fails: u32 = by_mode.values().map(|v| v.1).sum();
        eprintln!("real-texture parity (mode format: pass/fail): {by_mode:?}");
        assert_eq!(
            fails, 0,
            "CPU and reference shaders disagree on real textures"
        );
    }

    drop(sc);
    drop(tc);
    drop(bc);
    drop(mirror_info);
    ctx.queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(60)),
        )
        .unwrap();
    assert_clean(&ctx);
}
