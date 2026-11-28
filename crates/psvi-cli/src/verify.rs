//! `psvi verify ...`: the psvi-verify toolbox on the command line.

use psvi_trace::{Aspect, PassKind, Trace};
use psvi_verify::diverge::{BindingFinding, Levels, first_divergence};
use psvi_verify::export::{Rgb8, ToneMap, to_rgb8, write_side_by_side};
use psvi_verify::pass::load_dir;
use psvi_verify::summary::{Ratchet, summarize};
use psvi_verify::{ImageRef, PassVerdict, Tolerance, TolerancePolicy, compare, pass_report};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "\
  psvi verify compare <reference raw> <ours raw> --format VK --width W --height H [--aspect color|depth|stencil]
                      [--tolerance exact|lsb1|float|float:REL:ABS] [--png side-by-side.png] [--step N] [--exposure X]
  psvi verify golden <trace> (--pass K [--target I] | --final | --state IMAGE [--sub I]) --png out.png [--step N] [--exposure X]
  psvi verify registers <trace> --oracle <oracle dir>
  psvi verify pass <trace> --rendered <dir> [--pass K] [--tolerance T] [--png-dir DIR]
  psvi verify frame <trace> [--rendered <dir>] [--oracle <dir>] [--bindings <jsonl>] [--safe-lane <json>]
                    [--tolerance T] [--json <out>] [--ratchet <file> [--update | --tighten]]
  psvi verify gold-stats <trace> --oracle <dir> --out <table.tsv> [--json <out>] [--top N]
Tolerance default: per format class (exact for integer/stencil/blocks, 1 LSB for normalised,
float epsilon for float and depth). `frame` exits 1 when the ratchet finds a regression.";

struct Opts {
    pos: Vec<String>,
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

fn parse(args: &[String]) -> Opts {
    const FLAGS: [&str; 3] = ["--final", "--update", "--tighten"];
    let mut o = Opts {
        pos: Vec::new(),
        kv: HashMap::new(),
        flags: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if FLAGS.contains(&a.as_str()) {
            o.flags.push(a.clone());
        } else if let Some(k) = a.strip_prefix("--") {
            o.kv.insert(k.to_string(), args.get(i + 1).cloned().unwrap_or_default());
            i += 1;
        } else {
            o.pos.push(a.clone());
        }
        i += 1;
    }
    o
}

impl Opts {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(String::as_str)
    }
    fn num(&self, k: &str) -> Result<Option<u64>, String> {
        self.get(k)
            .map(|v| {
                let r = match v.strip_prefix("0x") {
                    Some(h) => u64::from_str_radix(h, 16),
                    None => v.parse(),
                };
                r.map_err(|_| format!("--{k}: a number"))
            })
            .transpose()
    }
    fn need(&self, k: &str) -> Result<u64, String> {
        self.num(k)?
            .ok_or_else(|| format!("missing --{k}\n{USAGE}"))
    }
    fn path(&self, k: &str) -> Option<PathBuf> {
        self.get(k).map(PathBuf::from)
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
    fn policy(&self) -> Result<TolerancePolicy, String> {
        match self.get("tolerance") {
            None => Ok(TolerancePolicy::PerClass),
            Some(t) => Tolerance::parse(t)
                .map(TolerancePolicy::Fixed)
                .ok_or_else(|| format!("--tolerance: unknown preset {t}")),
        }
    }
    fn tonemap(&self) -> Result<ToneMap, String> {
        Ok(ToneMap {
            step: self.num("step")?.unwrap_or(1) as u32,
            exposure: self.get("exposure").map_or(Ok(1.0), |e| {
                e.parse().map_err(|_| "--exposure: a number".to_string())
            })?,
        })
    }
    fn trace(&self) -> Result<Trace, String> {
        let p = self
            .pos
            .first()
            .ok_or_else(|| format!("missing trace dir\n{USAGE}"))?;
        Trace::open(p).map_err(|e| e.to_string())
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Runs `psvi verify <args>`; `Ok(false)` = a check failed (exit status 1).
pub fn run(args: &[String]) -> Result<bool, String> {
    let Some(cmd) = args.first() else {
        return Err(USAGE.into());
    };
    let o = parse(&args[1..]);
    match cmd.as_str() {
        "compare" => cmd_compare(&o),
        "golden" => cmd_golden(&o),
        "registers" => cmd_registers(&o),
        "pass" => cmd_pass(&o),
        "frame" => cmd_frame(&o),
        "gold-stats" => cmd_gold_stats(&o),
        _ => Err(format!("unknown verify command {cmd}\n{USAGE}")),
    }
}

fn cmd_compare(o: &Opts) -> Result<bool, String> {
    let (Some(a), Some(b)) = (o.pos.first(), o.pos.get(1)) else {
        return Err(USAGE.into());
    };
    let ra = std::fs::read(a).map_err(|e| format!("{a}: {e}"))?;
    let rb = std::fs::read(b).map_err(|e| format!("{b}: {e}"))?;
    let aspect = Aspect::parse(o.get("aspect").unwrap_or("color"))
        .ok_or("--aspect: color, depth or stencil")?;
    let (fmt, w, h) = (
        o.need("format")? as u32,
        o.need("width")? as u32,
        o.need("height")? as u32,
    );
    let ia = ImageRef::packed(fmt, aspect, w, h, &ra).map_err(err)?;
    let ib = ImageRef::packed(fmt, aspect, w, h, &rb).map_err(err)?;
    let tol = match o.policy()? {
        TolerancePolicy::Fixed(t) => t,
        TolerancePolicy::PerClass => TolerancePolicy::PerClass.for_format(fmt, aspect),
    };
    let r = compare(&ia, &ib, tol).map_err(err)?;
    println!("{}", r.summary());
    if let Some(p) = o.path("png") {
        write_side_by_side(&p, &ia, &ib, 0, tol, o.tonemap()?).map_err(err)?;
        println!("wrote {}", p.display());
    }
    Ok(r.within_tolerance())
}

fn cmd_golden(o: &Opts) -> Result<bool, String> {
    let t = o.trace()?;
    let g = t.gold();
    let out = o
        .path("png")
        .ok_or_else(|| format!("missing --png\n{USAGE}"))?;
    let tm = o.tonemap()?;
    let pic: Rgb8 = if let Some(id) = o.num("state")? {
        let img = g
            .gpu_images()
            .get(id as usize)
            .ok_or("no such gpu-state image (index)")?;
        let s = img
            .subresources
            .get(o.num("sub")?.unwrap_or(0) as usize)
            .ok_or("no such subresource")?;
        let data = t
            .gpu_state_bytes(&s.data)
            .ok_or("subresource has no data")?;
        to_rgb8(
            &ImageRef::from_layout(img.backing.format, s.aspect, &s.layout, data),
            0,
            tm,
        )
        .map_err(err)?
    } else {
        let (p, tg) = if o.flag("--final") {
            g.final_target().ok_or("no final frame")?
        } else {
            let n = o.need("pass")? as u32;
            let p = g
                .passes()
                .iter()
                .find(|p| p.pass == n)
                .ok_or("no such pass")?;
            (
                p,
                p.targets
                    .get(o.num("target")?.unwrap_or(0) as usize)
                    .ok_or("no such target")?,
            )
        };
        let data = t
            .golden_bytes(&tg.data)
            .ok_or_else(|| format!("pass {} target has no data ({})", p.pass, tg.status.name()))?;
        to_rgb8(
            &ImageRef::from_layout(tg.format, tg.aspect, &tg.layout, data),
            0,
            tm,
        )
        .map_err(err)?
    };
    pic.write_png(&out).map_err(err)?;
    println!("wrote {} ({}x{})", out.display(), pic.width, pic.height);
    Ok(true)
}

fn cmd_registers(o: &Opts) -> Result<bool, String> {
    let t = o.trace()?;
    let oracle = o
        .path("oracle")
        .ok_or_else(|| format!("missing --oracle\n{USAGE}"))?;
    let t0 = Instant::now();
    let (f, _) = psvi_verify::regs::verify_trace_registers(&t, &oracle).map_err(err)?;
    print!("{}", f.text);
    println!(
        "register state: {} ({} ops compared, {} op mismatches, {} boundary mismatches) in {:.1} ms",
        if f.ok() { "MATCH" } else { "DIFFERS" },
        f.ops_compared,
        f.op_mismatches,
        f.segment_mismatches,
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(f.ok())
}

fn reports(
    t: &Trace,
    rendered: Option<&Path>,
    only: Option<u32>,
    policy: TolerancePolicy,
) -> Result<Vec<psvi_verify::PassReport>, String> {
    let lp = match rendered {
        Some(d) => load_dir(d).map_err(err)?,
        None => BTreeMap::new(),
    };
    Ok(t.gold()
        .passes()
        .iter()
        .filter(|p| p.kind == PassKind::Pass && only.is_none_or(|n| n == p.pass))
        .map(|p| pass_report(t, p, lp.get(&p.pass), policy))
        .collect())
}

fn cmd_pass(o: &Opts) -> Result<bool, String> {
    let t = o.trace()?;
    let dir = o
        .path("rendered")
        .ok_or_else(|| format!("missing --rendered\n{USAGE}"))?;
    let only = o.num("pass")?.map(|v| v as u32);
    let policy = o.policy()?;
    let rs = reports(&t, Some(&dir), only, policy)?;
    let rendered = load_dir(&dir).map_err(err)?;
    let mut ok = true;
    for r in rs
        .iter()
        .filter(|r| rendered.contains_key(&r.pass) || only.is_some())
    {
        print!("{}", r.render());
        ok &= r.verdict != PassVerdict::Differing;
        if let (Some(pd), Some(lp)) = (o.path("png-dir"), rendered.get(&r.pass)) {
            std::fs::create_dir_all(&pd).map_err(err)?;
            let gp = t
                .gold()
                .passes()
                .iter()
                .find(|p| p.pass == r.pass)
                .ok_or("pass")?;
            for tr in r.targets.iter().filter(|x| x.result.is_some()) {
                let gt = &gp.targets[tr.index];
                let (Some(gd), Some(k)) = (t.golden_bytes(&gt.data), lp.find(gt)) else {
                    continue;
                };
                let gi = ImageRef::from_layout(gt.format, gt.aspect, &gt.layout, gd);
                let Some(oi) = lp.image(k) else { continue };
                let p = pd.join(format!("pass{:05}_t{}.png", r.pass, tr.index));
                let tol = policy.for_format(gt.format, gt.aspect);
                write_side_by_side(&p, &gi, &oi, 0, tol, o.tonemap()?).map_err(err)?;
                println!("  wrote {}", p.display());
            }
        }
    }
    Ok(ok)
}

fn cmd_frame(o: &Opts) -> Result<bool, String> {
    let t = o.trace()?;
    let policy = o.policy()?;
    let rs = reports(&t, o.path("rendered").as_deref(), None, policy)?;
    let mut regs = None;
    let mut ids = None;
    if let Some(od) = o.path("oracle") {
        regs = Some(
            psvi_verify::regs::verify_trace_registers(&t, &od)
                .map_err(err)?
                .0,
        );
        ids = Some(psvi_verify::regs::op_id_map(&t, &od).map_err(err)?);
    }
    let binds = o
        .path("bindings")
        .map(|p| BindingFinding::read_jsonl(&p))
        .transpose()
        .map_err(err)?;
    let safe: BTreeMap<String, u64> = match o.path("safe-lane") {
        Some(p) => serde_json::from_str(
            &std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?,
        )
        .map_err(|e| format!("--safe-lane: a JSON object of reason -> count: {e}"))?,
        None => BTreeMap::new(),
    };
    let div = first_divergence(
        t.gold(),
        &Levels {
            registers: regs.as_ref(),
            bindings: binds.as_ref(),
            images: Some(&rs),
            op_ids: ids.as_ref(),
        },
    );
    let s = summarize(t.gold(), &rs, safe, regs.as_ref().map(|r| r.ok()), div);
    print!("{}", s.render());
    if let Some(p) = o.path("json") {
        std::fs::write(&p, s.to_json()).map_err(|e| format!("{}: {e}", p.display()))?;
        println!("wrote {}", p.display());
    }
    let tol_name = match policy {
        TolerancePolicy::PerClass => "per-class".to_string(),
        TolerancePolicy::Fixed(t) => t.name(),
    };
    let mut ok = regs.as_ref().is_none_or(|r| r.ok());
    if let Some(rp) = o.path("ratchet") {
        if o.flag("--update") || !rp.exists() {
            Ratchet::from_summary(&s, &tol_name)
                .write(&rp)
                .map_err(err)?;
            println!("ratchet written: {}", rp.display());
        } else {
            let r = Ratchet::read(&rp).map_err(err)?;
            let c = r.check(&s);
            print!("{}", c.render());
            ok &= c.ok();
            if o.flag("--tighten") && c.ok() {
                r.tighten(&s).write(&rp).map_err(err)?;
                println!("ratchet tightened: {}", rp.display());
            }
        }
    }
    Ok(ok)
}

fn cmd_gold_stats(o: &Opts) -> Result<bool, String> {
    let t = o.trace()?;
    let oracle = o
        .path("oracle")
        .ok_or_else(|| format!("missing --oracle\n{USAGE}"))?;
    let out = o
        .path("out")
        .ok_or_else(|| format!("missing --out\n{USAGE}"))?;
    let t0 = Instant::now();
    let st = psvi_verify::stats::gold_stats(&t, &oracle).map_err(err)?;
    std::fs::write(&out, st.table()).map_err(|e| format!("{}: {e}", out.display()))?;
    if let Some(j) = o.path("json") {
        std::fs::write(&j, serde_json::to_string_pretty(&st).map_err(err)?)
            .map_err(|e| format!("{}: {e}", j.display()))?;
    }
    print!("{}", st.render(o.num("top")?.unwrap_or(15) as usize));
    println!(
        "table: {} ({:.1} ms)",
        out.display(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(true)
}
