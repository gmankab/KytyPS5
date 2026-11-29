//! Real-data GPU check of the image heap (our own compute shader, tier 1).
//!
//! Builds the heap from the title's texture-descriptor table at the end of a capture frame
//! (base and count from the pool globals), creates the textures of ~N table elements through the
//! texture cache (`psvi-cache`: detile + upload), samples each element through the heap exactly
//! as translated shaders do (slot word read through the view's device address, element of the
//! set-1 array) and compares every texel with a CPU fetch from the same detiled guest bytes (point sampling
//! at the view's first level).
//!
//! Also reports the frame's heap census: table elements, distinct textures and their device
//! bytes, mirror build time.
//!
//! Env: PSVI_CAPTURE. Args: `--samples N` (default 1000), `--device real` (needs
//! PSVI_ALLOW_REAL_GPU=1), `--frame F` (default 0), `--no-validation`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use psvi_cache::gpu::{DeviceFeatures, Gpu};
use psvi_cache::stats::LocalCounters;
use psvi_cache::textures::{TextureCache, surface_of};
use psvi_desc::texture::{TextureDescriptor, TextureUsage, ViewType};
use psvi_detile::{CpuDetiler, Detiler, surface_layout};
use psvi_imageheap::check::{self, Sample};
use psvi_imageheap::mirror::{
    ELEMENT_MASK, KIND_SHIFT, Mirror, TableSource, TextureInfo, TranslatorClassifier,
};
use psvi_imageheap::{
    ElementView, GpuHeap, HeapConfig, NewElement, Resolved, TextureSource, Unresolved,
};
use psvi_shader::{HEAP_ROOT_VALID, ImageHeapRequest};
use psvi_vk::{Context, ContextConfig, DevicePolicy, vk};

struct CapMem<'a>(psvi_capture::GuestMemory<'a>);
impl psvi_host::GuestMemory for CapMem<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), psvi_host::MemError> {
        self.0
            .read(addr, out)
            .map_err(|_| psvi_host::MemError::Unmapped { addr })
    }
}
impl TableSource for CapMem<'_> {
    fn mapped(&self, a: u64, n: u64) -> bool {
        let mut b = [0u8; 4];
        self.0.read(a, &mut b).is_ok() && (n < 4 || self.0.read(a + n - 4, &mut b).is_ok())
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        let mut b = vec![0u8; out.len() * 4];
        if self.0.read(a, &mut b).is_err() {
            return false;
        }
        for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
            *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        true
    }
}

/// The view of an element through its root's dimension (`TextureViewInfo`,
/// descriptors.cpp:378-433) on top of the T#'s own binding.
fn element_binding(e: &NewElement) -> Result<psvi_desc::texture::TextureBinding, String> {
    if e.key.depth_view {
        return Err("depth-compare view".into());
    }
    let td = TextureDescriptor::decode(&e.key.dwords, if e.key.r128 { 4 } else { 8 });
    let mut b = td
        .binding(TextureUsage::default())
        .map_err(|x| x.to_string())?;
    let layers = b.image.layers;
    let base = u32::from(td.base_array);
    match e.key.dimension {
        4 => {
            b.view.view_type = ViewType::D3;
            b.view.base_layer = 0;
            b.view.layer_count = 1;
        }
        2 | 5 | 7 => {
            b.view.view_type = ViewType::D2Array;
            b.view.base_layer = base;
            b.view.layer_count = layers.saturating_sub(base).max(1);
        }
        _ => {
            b.view.view_type = ViewType::D2;
            b.view.base_layer = base;
            b.view.layer_count = 1;
        }
    }
    Ok(b)
}

/// Texture source over the texture cache; only `wanted` elements get textures (the rest read
/// null), so the check stays within memory on a CPU device.
struct CacheSource<'a, 'c> {
    tc: &'a TextureCache<'c>,
    mem: &'a dyn psvi_host::GuestMemory,
    wanted: &'a HashSet<[u32; 8]>,
    local: Mutex<LocalCounters>,
}

impl TextureSource for CacheSource<'_, '_> {
    fn resolve(&self, e: &NewElement) -> Result<Resolved, Unresolved> {
        let p = Unresolved::Permanent;
        if !self.wanted.contains(&e.key.dwords) {
            return Err(p("not sampled by this check".into()));
        }
        let b = element_binding(e).map_err(p)?;
        let desc = surface_of(&b.image).map_err(|x| p(x.to_string()))?;
        let layout = surface_layout(&desc).map_err(|x| p(x.to_string()))?;
        let mut local = self.local.lock().unwrap();
        let v = self
            .tc
            .view(&b, self.mem, 1, &mut local)
            .map_err(|x| Unresolved::Later(x.to_string()))?;
        Ok(Resolved {
            view: ElementView::Raw(v),
            layout: vk::ImageLayout::GENERAL,
            keep: None,
            texture: TextureInfo {
                range: b.image.address..b.image.address + layout.total_size,
                bytes: layout.linear().size,
            },
        })
    }
}

fn f16(h: u16) -> f32 {
    let s = u32::from(h >> 15) << 31;
    let e = (h >> 10) & 0x1f;
    let m = u32::from(h & 0x3ff);
    let bits = match e {
        0 if m == 0 => s,
        0 => {
            // Subnormal.
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
        31 => s | 0x7f80_0000 | (m << 13),
        _ => s | ((u32::from(e) + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

fn srgb(c: u8) -> f32 {
    let x = f64::from(c) / 255.0;
    (if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }) as f32
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Float,
    Uint,
}

/// CPU decode of one texel (components R, G, B, A before the view swizzle) for the formats this
/// check covers; `None` for others. `srgb` marks a decode with tolerance.
fn decode(format: u16, t: &[u8]) -> Option<([u32; 4], Class, bool)> {
    let u16le = |i: usize| u16::from_le_bytes([t[i], t[i + 1]]);
    let u32le = |i: usize| u32::from_le_bytes([t[i], t[i + 1], t[i + 2], t[i + 3]]);
    let one = 1.0f32.to_bits();
    let f = |x: f32| x.to_bits();
    Some(match format {
        71 => (
            [
                f(f16(u16le(0))),
                f(f16(u16le(2))),
                f(f16(u16le(4))),
                f(f16(u16le(6))),
            ],
            Class::Float,
            false,
        ),
        7 => (
            [f(f32::from(u16le(0)) / 65535.0), 0, 0, one],
            Class::Float,
            false,
        ),
        56 => (
            [
                f(f32::from(t[0]) / 255.0),
                f(f32::from(t[1]) / 255.0),
                f(f32::from(t[2]) / 255.0),
                f(f32::from(t[3]) / 255.0),
            ],
            Class::Float,
            false,
        ),
        130 => (
            [
                f(srgb(t[0])),
                f(srgb(t[1])),
                f(srgb(t[2])),
                f(f32::from(t[3]) / 255.0),
            ],
            Class::Float,
            true,
        ),
        22 => ([u32le(0), 0, 0, one], Class::Float, false),
        1 => ([f(f32::from(t[0]) / 255.0), 0, 0, one], Class::Float, false),
        20 => ([u32le(0), 0, 0, 1], Class::Uint, false),
        23 => (
            [
                f(f32::from(u16le(0)) / 65535.0),
                f(f32::from(u16le(2)) / 65535.0),
                0,
                one,
            ],
            Class::Float,
            false,
        ),
        64 => ([u32le(0), u32le(4), 0, one], Class::Float, false),
        77 => (
            [u32le(0), u32le(4), u32le(8), u32le(12)],
            Class::Float,
            false,
        ),
        65 => (
            [
                f(f32::from(u16le(0)) / 65535.0),
                f(f32::from(u16le(2)) / 65535.0),
                f(f32::from(u16le(4)) / 65535.0),
                f(f32::from(u16le(6)) / 65535.0),
            ],
            Class::Float,
            false,
        ),
        _ => return None,
    })
}

/// Applies the T#'s DST_SEL (3 bits per component: 0 zero, 1 one, 4..7 R..A).
fn swizzle(c: [u32; 4], dst_sel: u32, class: Class) -> [u32; 4] {
    let one = if class == Class::Float {
        1.0f32.to_bits()
    } else {
        1
    };
    let mut o = [0u32; 4];
    for (i, x) in o.iter_mut().enumerate() {
        *x = match (dst_sel >> (3 * i)) & 7 {
            1 => one,
            s @ 4..=7 => c[(s - 4) as usize],
            _ => 0,
        };
    }
    o
}

fn close(a: u32, b: u32, class: Class, tol: f32) -> bool {
    if a == b {
        return true;
    }
    if class == Class::Uint {
        return false;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    (x - y).abs() <= tol.max(y.abs() * 2e-7)
}

fn main() {
    let Some(cdir) = std::env::var_os("PSVI_CAPTURE").map(PathBuf::from) else {
        eprintln!("SKIP: PSVI_CAPTURE unset");
        return;
    };
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let want: usize = arg("--samples")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    let frame: usize = arg("--frame").and_then(|v| v.parse().ok()).unwrap_or(0);
    let real = arg("--device").as_deref() == Some("real");
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&cdir).expect("capture");
    let f = cap.frames()[frame.min(cap.frames().len() - 1)];
    let mem = CapMem(cap.memory_at(f.end_call.saturating_sub(1)));
    let gm: &dyn psvi_host::GuestMemory = &mem;
    let g = psvi_title::TEXTURE_DESCRIPTOR_POOL;
    let base = gm
        .read_u64(psvi_title::guest(g.base_u64))
        .expect("pool base");
    let count = u64::from(
        gm.read_u32(psvi_title::guest(g.count_u32))
            .expect("pool count"),
    );
    let elem = u64::from(
        gm.read_u32(psvi_title::guest(g.element_u32))
            .expect("pool element"),
    );
    println!("descriptor table: base {base:#x}, {count} x {elem} bytes");

    let ctx = Context::new(&ContextConfig {
        app_name: "psvi-imageheap-gpu-check".into(),
        policy: if real {
            DevicePolicy::RealGpuIfAllowed
        } else {
            DevicePolicy::CpuOnly
        },
        validation: !args.iter().any(|a| a == "--no-validation"),
        print_validation: true,
        sync_validation: false,
    })
    .expect("context");
    println!("device: {}", ctx.caps().device_name);
    let (mut heap, arena) = GpuHeap::new(&ctx, HeapConfig::default()).expect("heap");
    let mut m = Mirror::new(
        Box::new(TranslatorClassifier),
        Box::new(arena),
        heap.capacity(),
    );
    // The roots the frame's shaders use (heap_verify census): 2D, 2D array, 1D; plain filtering.
    let roots = [3u32, 5, 1];
    let t0 = Instant::now();
    m.begin_batch(1);
    let mut answers = Vec::new();
    for r in roots {
        let req = ImageHeapRequest {
            base,
            size: count * elem,
            step: elem,
            first: 0,
            count,
            root_image: 0,
            root_key: HEAP_ROOT_VALID | r,
        };
        answers.push((req, m.acquire(&req, &mem).expect("acquire")));
    }
    let build = t0.elapsed();
    let packet = m.finish_batch();
    println!(
        "mirror built in {:.1} ms: {} views, {} elements, kinds {:?}",
        build.as_secs_f64() * 1e3,
        m.view_count(),
        packet.new_elements.len(),
        answers
            .iter()
            .map(|(_, a)| a.kinds.len())
            .collect::<Vec<_>>()
    );

    // Census of the reachable textures (CPU-side sizes, no allocation).
    let mut images: HashMap<psvi_desc::ImageKey, u64> = HashMap::new();
    let mut fails: BTreeMap<String, u64> = BTreeMap::new();
    for e in &packet.new_elements {
        match element_binding(e).and_then(|b| {
            let d = surface_of(&b.image).map_err(|x| x.to_string())?;
            let l = surface_layout(&d).map_err(|x| x.to_string())?;
            Ok((b.image, l.linear().size))
        }) {
            Ok((k, n)) => {
                images.insert(k, n);
            }
            Err(s) => {
                *fails
                    .entry(s.split(':').next().unwrap_or("").to_string())
                    .or_default() += 1
            }
        }
    }
    let total: u64 = images.values().sum();
    println!(
        "reachable textures: {} distinct images, {:.1} MiB device bytes (detiled, before host conversion); unresolvable elements {:?}",
        images.len(),
        total as f64 / (1 << 20) as f64,
        fails
    );

    // Pick samples: table slots of the 2D and 2D-array views whose element format the CPU
    // decode covers, spread over the table.
    let mut picks: Vec<(usize, u32, NewElement)> = Vec::new(); // (view, table dword, element)
    let by_index: HashMap<u32, NewElement> =
        packet.new_elements.iter().map(|e| (e.index, *e)).collect();
    for (vi, (req, _)) in answers.iter().enumerate().take(2) {
        // Candidates per format, then round-robin over formats so rare ones are covered too.
        let (slots, _) = m.view_slots(req).unwrap();
        let mut by_fmt: BTreeMap<u16, Vec<(u32, NewElement)>> = BTreeMap::new();
        let mut seen = HashSet::new();
        for s in 0..count as usize {
            let d = (s as u64 * elem / 4) as usize;
            let Some(e) = by_index.get(&(slots[d] & ELEMENT_MASK)) else {
                continue;
            };
            let td = TextureDescriptor::decode(&e.key.dwords, 8);
            if decode(td.format.0, &[0u8; 16]).is_none() || !seen.insert(e.key.dwords) {
                continue;
            }
            by_fmt.entry(td.format.0).or_default().push((d as u32, *e));
        }
        let quota = want / 2;
        let mut round = 0;
        let start = picks.len();
        while picks.len() - start < quota {
            let mut any = false;
            for list in by_fmt.values() {
                // Spread over the table: take every k-th candidate.
                let k = (list.len() / quota.max(1)).max(1);
                if let Some((d, e)) = list.get(round * k) {
                    picks.push((vi, *d, *e));
                    any = true;
                    if picks.len() - start >= quota {
                        break;
                    }
                }
            }
            if !any {
                break;
            }
            round += 1;
        }
    }
    let wanted: HashSet<[u32; 8]> = picks.iter().map(|p| p.2.key.dwords).collect();
    let gpu = Gpu::new(
        &ctx,
        DeviceFeatures {
            max_sampler_lod_bias: 15.0,
            image_cube_array: true,
            ..Default::default()
        },
    );
    let tc = TextureCache::new(
        &ctx,
        gpu,
        std::sync::Arc::new(psvi_cache::coherence::NeverChanged),
        8 << 30,
    );
    let src = CacheSource {
        tc: &tc,
        mem: gm,
        wanted: &wanted,
        local: Mutex::new(LocalCounters::default()),
    };
    let t1 = Instant::now();
    heap.prepare(&packet, &mut m, &src);
    println!(
        "textures for {} elements created in {:.1} ms ({} resolve failures incl. unsampled)",
        wanted.len(),
        t1.elapsed().as_secs_f64() * 1e3,
        heap.counters.resolve_failures
    );

    // Samples and CPU expectations.
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next = |n: u32| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % u64::from(n.max(1))) as u32
    };
    type Expected = (Sample, [u32; 4], Class, bool);
    let mut per_view: Vec<Vec<Expected>> = vec![Vec::new(), Vec::new()];
    let mut skipped: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (vi, d, e) in &picks {
        let Ok(b) = element_binding(e) else { continue };
        let td = TextureDescriptor::decode(&e.key.dwords, 8);
        let (Ok(desc), true) = (
            surface_of(&b.image),
            m.elements()[e.index as usize].texture.is_some(),
        ) else {
            *skipped.entry("no texture").or_default() += 1;
            continue;
        };
        let Ok(layout) = surface_layout(&desc) else {
            continue;
        };
        let mut guest = vec![0u8; layout.total_size as usize];
        if gm.read(b.image.address, &mut guest).is_err() {
            *skipped.entry("guest read").or_default() += 1;
            continue;
        }
        let lin = layout.linear();
        let mut linear = vec![0u8; lin.size as usize];
        if (CpuDetiler { threads: 1 })
            .detile(&layout, &guest, &mut linear)
            .is_err()
        {
            *skipped.entry("detile").or_default() += 1;
            continue;
        }
        let lvl = &lin.levels[b.view.base_level as usize];
        let (x, y) = (next(lvl.width), next(lvl.height));
        let layer = b.view.base_layer;
        let eb = u64::from(desc.element_bytes);
        let o = (lvl.offset
            + u64::from(layer) * lvl.slice_bytes
            + u64::from(y) * lvl.row_bytes
            + u64::from(x) * eb) as usize;
        let Some((c, class, tol)) = decode(td.format.0, &linear[o..o + eb as usize]) else {
            continue;
        };
        let expect = swizzle(c, e.key.dwords[3] & 0xfff, class);
        let cls = match (vi, class) {
            (1, _) => 3,
            (_, Class::Uint) => 1,
            _ => 0,
        };
        per_view[*vi].push((
            Sample {
                key: d * 4,
                cls,
                x: x as i32,
                y: y as i32,
                z: 0,
                lod: 0,
            },
            expect,
            class,
            tol,
        ));
    }
    let (mut exact, mut within, mut wrong, mut total_n) = (0u64, 0u64, 0u64, 0u64);
    let mut by_format: BTreeMap<u16, (u64, u64)> = BTreeMap::new();
    let mut examples = Vec::new();
    for (vi, list) in per_view.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let a = &answers[vi].1;
        let samples: Vec<Sample> = list.iter().map(|s| s.0).collect();
        let t2 = Instant::now();
        let out = check::run(&ctx, &heap, a.slots, a.slot_count, &samples, |rec| {
            tc.record_uploads(rec)
                .map_err(|_| psvi_imageheap::Error::Misuse("texture uploads"))?;
            heap.record(&ctx, &packet, rec).map(|_| ())
        })
        .expect("gpu run");
        println!(
            "view {vi}: {} samples on the GPU in {:.1} ms",
            samples.len(),
            t2.elapsed().as_secs_f64() * 1e3
        );
        for ((s, expect, class, tol), got) in list.iter().zip(&out) {
            total_n += 1;
            let w = m.view_slots(&answers[vi].0).unwrap().0[(s.key / 4) as usize];
            let fmt = TextureDescriptor::decode(&by_index[&(w & ELEMENT_MASK)].key.dwords, 8)
                .format
                .0;
            let e = by_format.entry(fmt).or_default();
            e.0 += 1;
            if got == expect {
                exact += 1;
                e.1 += 1;
            } else if (0..4)
                .all(|i| close(got[i], expect[i], *class, if *tol { 2e-3 } else { 0.0 }))
            {
                within += 1;
                e.1 += 1;
            } else {
                wrong += 1;
                if examples.len() < 8 {
                    examples.push(format!("view {vi} key {} arm {} fmt {fmt} ({},{}): gpu {got:08x?} cpu {expect:08x?}", s.key, w >> KIND_SHIFT, s.x, s.y));
                }
            }
        }
    }
    println!(
        "samples {total_n}: exact {exact}, within tolerance (sRGB / unorm rounding) {within}, wrong {wrong}"
    );
    println!("by format (samples, ok): {by_format:?}; skipped {skipped:?}");
    for e in examples {
        println!("  {e}");
    }
    let v = ctx.validation();
    println!("validation errors: {}", v.error_count());
    std::process::exit(if wrong == 0 && v.error_count() == 0 && total_n > 0 {
        0
    } else {
        1
    });
}
