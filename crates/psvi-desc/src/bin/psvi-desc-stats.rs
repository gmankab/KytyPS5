//! Descriptor statistics over an oracle dump: which formats, tiling modes, dimensions and
//! descriptor kinds the title actually uses, per frame.
//!
//! Usage: `psvi-desc-stats [ORACLE_DIR] [--frame N]` (directory defaults to `$PSVI_ORACLE`).

use psvi_desc::oracle::{self, RawDesc};
use psvi_desc::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

#[derive(Default)]
struct Hist(BTreeMap<String, u64>);
impl Hist {
    fn add(&mut self, k: impl Into<String>) {
        *self.0.entry(k.into()).or_default() += 1;
    }
    fn print(&self, title: &str, top: usize) {
        let total: u64 = self.0.values().sum();
        let mut v: Vec<_> = self.0.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        println!("  {title} ({} distinct, {total} total)", v.len());
        for (k, n) in v.iter().take(top) {
            println!(
                "    {n:>7} {:>5.1}%  {k}",
                **n as f64 * 100.0 / total.max(1) as f64
            );
        }
        if v.len() > top {
            println!("    ... {} more", v.len() - top);
        }
    }
}

fn bucket(v: u32) -> String {
    let p = v.next_power_of_two();
    format!("<={p}")
}

fn main() {
    let mut dir: Option<PathBuf> = None;
    let mut frame: Option<u32> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--frame" {
            frame = args.next().and_then(|v| v.parse().ok());
        } else {
            dir = Some(PathBuf::from(a));
        }
    }
    let Some(dir) = dir.or_else(|| std::env::var_os("PSVI_ORACLE").map(PathBuf::from)) else {
        eprintln!("usage: psvi-desc-stats ORACLE_DIR [--frame N]   (or set PSVI_ORACLE)");
        std::process::exit(2);
    };
    let ops = match oracle::read(&dir.join("ops.bin")).and_then(|b| oracle::parse_ops(&b)) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let op_frame: HashMap<u64, u32> = ops.iter().map(|o| (o.ordinal, o.frame)).collect();
    let frames: Vec<u32> = {
        let s: HashSet<u32> = ops.iter().map(|o| o.frame).collect();
        let mut v: Vec<u32> = s
            .into_iter()
            .filter(|f| frame.is_none_or(|x| x == *f))
            .collect();
        v.sort();
        v
    };
    let snaps = oracle::read(&dir.join("snapshots").join("snapshots.bin")).unwrap_or_default();
    // Per frame: distinct raw descriptors and use counts.
    struct F {
        images: HashMap<RawDesc, u64>,
        buffers: HashMap<RawDesc, u64>,
        samplers: HashMap<RawDesc, u64>,
        snaps: u64,
    }
    let mut per: BTreeMap<u32, F> = frames
        .iter()
        .map(|&f| {
            (
                f,
                F {
                    images: HashMap::new(),
                    buffers: HashMap::new(),
                    samplers: HashMap::new(),
                    snaps: 0,
                },
            )
        })
        .collect();
    let n = oracle::for_each_snapshot(&snaps, |c| {
        let Some(f) = op_frame.get(&c.op).and_then(|fr| per.get_mut(fr)) else {
            return;
        };
        f.snaps += 1;
        for d in &c.images {
            *f.images.entry(*d).or_default() += 1;
        }
        for d in &c.buffers {
            *f.buffers.entry(*d).or_default() += 1;
        }
        for d in &c.samplers {
            *f.samplers.entry(*d).or_default() += 1;
        }
    });
    if let Err(e) = n {
        eprintln!("snapshots: {e}");
    }
    for (fr, f) in &per {
        let fops: Vec<_> = ops.iter().filter(|o| o.frame == *fr).collect();
        println!(
            "== frame {fr}: {} ops ({} draws, {} dispatches), {} stage snapshots",
            fops.len(),
            fops.iter().filter(|o| o.kind == 1).count(),
            fops.iter().filter(|o| o.kind == 2).count(),
            f.snaps
        );
        println!(
            "  distinct descriptors: {} T# ({} uses), {} V# ({} uses), {} S# ({} uses)",
            f.images.len(),
            f.images.values().sum::<u64>(),
            f.buffers.len(),
            f.buffers.values().sum::<u64>(),
            f.samplers.len(),
            f.samplers.values().sum::<u64>()
        );
        let (
            mut fmt,
            mut tile,
            mut ty,
            mut dims,
            mut lv,
            mut layers,
            mut res,
            mut conv,
            mut quirks,
            mut combo,
            mut meta,
        ) = Default::default();
        let (fmt, tile, ty, dims, lv, layers, res, conv, quirks, combo, meta): (
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
            &mut Hist,
        ) = (
            &mut fmt,
            &mut tile,
            &mut ty,
            &mut dims,
            &mut lv,
            &mut layers,
            &mut res,
            &mut conv,
            &mut quirks,
            &mut combo,
            &mut meta,
        );
        let mut images: HashSet<ImageKey> = HashSet::new();
        for d in f.images.keys() {
            let t = TextureDescriptor::decode(&d.words, d.dword_count);
            if t.is_null() {
                res.add("null");
                continue;
            }
            fmt.add(t.format.name());
            tile.add(t.tile_mode.name());
            ty.add(t.image_type.name());
            dims.add(format!("{}x{}", bucket(t.width), bucket(t.height)));
            combo.add(format!(
                "{} {} {}",
                t.tile_mode.name(),
                t.format.name(),
                t.image_type.name()
            ));
            meta.add(match (t.r128, t.meta_compress) {
                (true, _) => "r128",
                (false, true) => "meta-compressed",
                _ => "uncompressed",
            });
            conv.add(format!(
                "{:?}",
                vkmap::texture_host_format(t.format).conversion
            ));
            match t.binding(TextureUsage::default()) {
                Ok(b) => {
                    res.add("ok");
                    lv.add(format!("{}", b.image.levels));
                    layers.add(format!("{}", b.image.layers));
                    images.insert(b.image);
                    for (bit, name) in [
                        (1, "view-beyond-max-mip"),
                        (2, "levels-clamped"),
                        (4, "non-canonical"),
                        (8, "cube-padded"),
                        (16, "min-lod-clamped"),
                    ] {
                        if b.quirks & bit != 0 {
                            quirks.add(name);
                        }
                    }
                }
                Err(e) => res.add(format!("error: {e}")),
            }
        }
        println!("  T#: {} distinct physical images", images.len());
        res.print("T# derivation", 20);
        fmt.print("T# formats", 40);
        tile.print("T# tiling modes", 20);
        ty.print("T# image types", 20);
        combo.print("T# mode x format x type", 40);
        dims.print("T# dimensions (pow2 buckets)", 25);
        lv.print("image levels", 16);
        layers.print("image layers", 12);
        meta.print("T# metadata", 5);
        conv.print("host conversion", 10);
        quirks.print("derivation quirks", 10);
        let (mut bf, mut bs, mut bsz, mut bo) = (
            Hist::default(),
            Hist::default(),
            Hist::default(),
            Hist::default(),
        );
        let mut nulls = 0;
        let mut total_bytes: u64 = 0;
        for d in f.buffers.keys() {
            let w = [d.words[0], d.words[1], d.words[2], d.words[3]];
            let b = BufferDescriptor::decode(&w);
            match b.range() {
                None => nulls += 1,
                Some((_, s)) => {
                    total_bytes += s;
                    bsz.add(if s > u64::from(u32::MAX) {
                        ">4G".into()
                    } else {
                        bucket(s as u32)
                    });
                }
            }
            bf.add(b.format.name());
            bs.add(format!("stride {}", b.stride));
            bo.add(format!("oob {} swz {}", b.oob_mode, b.swizzle_enable));
        }
        println!(
            "  V#: {nulls} null, {} MiB covered (sum of distinct ranges, overlaps counted)",
            total_bytes >> 20
        );
        bf.print("V# formats", 15);
        bs.print("V# strides", 15);
        bsz.print("V# sizes (pow2 buckets)", 20);
        bo.print("V# oob/swizzle", 8);
        let (mut sf, mut sa, mut sm) = (Hist::default(), Hist::default(), Hist::default());
        let mut sparams = HashSet::new();
        for d in f.samplers.keys() {
            let s = SamplerDescriptor::decode(&[d.words[0], d.words[1], d.words[2], d.words[3]]);
            sf.add(format!(
                "mag{} min{} mip{} aniso{}",
                s.mag_filter, s.min_filter, s.mip_filter, s.max_aniso_ratio
            ));
            sa.add(format!("clamp {:?}", s.clamp));
            sm.add(format!(
                "cmp{} border{} unnorm{} filtermode{}",
                s.depth_compare_func, s.border_color_type, s.force_unnormalized, s.filter_mode
            ));
            sparams.insert(s.params(SamplerUsage::default(), 16.0).key());
        }
        println!("  S#: {} distinct Vulkan sampler states", sparams.len());
        sf.print("S# filters", 12);
        sa.print("S# address modes", 10);
        sm.print("S# compare/border/misc", 10);
        let (mut rt, mut ds) = (Hist::default(), Hist::default());
        let mut rts = HashSet::new();
        let mut dss = HashSet::new();
        for o in &fops {
            for c in &o.colors {
                if rts.insert((c.addr, c.guest_format, c.width, c.height)) {
                    rt.add(format!(
                        "{} {}x{} s{}",
                        BufferFormat(c.guest_format as u16).name(),
                        c.width,
                        c.height,
                        c.samples
                    ));
                }
            }
            if let Some(d) = o.depth {
                if dss.insert((d.z_addr, d.width, d.height)) {
                    ds.add(format!(
                        "vk{} {}x{} s{}",
                        d.vk_format, d.width, d.height, d.samples
                    ));
                }
            }
        }
        rt.print("colour targets (distinct addr/format/size)", 30);
        ds.print("depth targets (distinct)", 15);
    }
    println!("== formats needing a conversion (static table)");
    for (f, h) in vkmap::conversion_table() {
        println!("  {:<22} -> {:?} {:?}", f.name(), h.format, h.conversion);
    }
}
