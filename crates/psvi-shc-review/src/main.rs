//! Review harness for psvi-shc (local review branch only).
//!
//! `corpus <recipes> <out_dir> [--no-ref]`: for every distinct (stage, hash) program of a recipes
//! file (first variant), decode with psvi-shc, compile v0 and v1 with the recipe's real inputs,
//! dump SPIR-V, and (unless --no-ref) translate + emit with the reference library, writing a
//! per-program facts table, the programs for the reference decoder, and an opcode histogram.
//!
//! `fuzz <seconds>`: random and truncated code through decode/translate/emit; counts panics.

use psvi_shc::ir::{ComputeMeta, DeviceAddressAccess, LayoutVersion, Stage};
use psvi_shc::{ShaderCompiler, TranslateInput};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// LocalSize from an OpExecutionMode LocalSize (mode 17) in a SPIR-V module.
fn local_size(spv: &[u32]) -> Option<[u32; 3]> {
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xffff;
        if wc == 0 {
            return None;
        }
        if op == 16 && wc >= 6 && spv[i + 2] == 17 {
            return Some([spv[i + 3], spv[i + 4], spv[i + 5]]);
        }
        i += wc;
    }
    None
}

fn spirv_inst_count(spv: &[u32]) -> usize {
    let mut i = 5;
    let mut n = 0;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        if wc == 0 {
            break;
        }
        n += 1;
        i += wc;
    }
    n
}

fn acc_str(r: bool, w: bool, a: bool) -> String {
    format!("{}{}{}", if r { "r" } else { "-" }, if w { "w" } else { "-" }, if a { "a" } else { "-" })
}

fn le_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..off + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn corpus(recipes: &Path, out: &Path, with_ref: bool) {
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(recipes).expect("open recipes");
    let info = rec.info().expect("recipes info");
    eprintln!(
        "recipes: code={} variant={} pipeline={}",
        info.code_count, info.variant_count, info.pipeline_count
    );
    for d in ["v0", "v1", "ref"] {
        fs::create_dir_all(out.join(d)).unwrap();
    }
    let profile = psvi_shader::default_profile();
    let c0 = ShaderCompiler::with_layout(LayoutVersion::V0);
    let c1 = ShaderCompiler::with_layout(LayoutVersion::V1);

    let mut seen = HashSet::new();
    let mut progs_bin: Vec<u8> = Vec::new();
    let mut nprogs = 0u32;
    let mut bounds = String::new();
    let mut facts = String::from(
        "stage\thash\tcode_dw\tback_dw\tud_count\tud_base\twave\tpr_dec\tpr_ninst\tpr_v0\tpr_v1\tpr_reason\tpr_v0_insts\tpr_bufs\tpr_imgs\tpr_samps\tpr_da\tpr_wg\tref_ok\tref_reason\tref_insts\tref_bufs\tref_imgs\tref_samps\tref_da\tref_wg\tref_heap\tref_srt_reads\n",
    );
    // opcode -> (total occurrences, programs using it)
    let mut hist: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut panics = 0usize;
    let t0 = Instant::now();
    for idx in 0..info.variant_count {
        let Ok(r) = rec.get(idx) else { continue };
        if !seen.insert((r.key.stage, r.key.hash)) {
            continue;
        }
        let tag = format!("{}_{:016x}", r.key.stage, r.key.hash);
        nprogs += 1;
        progs_bin.extend_from_slice(&r.key.hash.to_le_bytes());
        progs_bin.extend_from_slice(&r.key.stage.to_le_bytes());
        progs_bin.extend_from_slice(&(r.code.len() as u32).to_le_bytes());
        progs_bin.extend_from_slice(&words_to_bytes(r.code));

        // PR decode
        let (pr_dec, pr_ninst) = match psvi_shc::decode::decode_program(r.code) {
            Ok(p) => {
                let _ = writeln!(bounds, "P {:016x} {} {}", r.key.hash, r.key.stage, p.instructions.len());
                let mut used = BTreeSet::new();
                for i in &p.instructions {
                    let name = format!("{:?}", i.opcode);
                    let _ = writeln!(bounds, "I {} {} {}", i.pc, i.word_count, name);
                    hist.entry(name.clone()).or_default().0 += 1;
                    used.insert(name);
                }
                for n in used {
                    hist.entry(n).or_default().1 += 1;
                }
                ("ok".to_string(), p.instructions.len())
            }
            Err(e) => {
                let _ = writeln!(bounds, "P {:016x} {} ERR", r.key.hash, r.key.stage);
                (format!("err:{e}"), 0)
            }
        };

        // PR compile with the recipe's real inputs (best case: workgroup and LDS from input info)
        let stage = Stage::from_raw(r.key.stage).unwrap_or(Stage::Compute);
        let mut compute = ComputeMeta::default();
        if r.key.stage == 3 && r.input_info.len() >= 16 {
            let x = le_u32(r.input_info, 0).unwrap();
            let y = le_u32(r.input_info, 4).unwrap();
            let z = le_u32(r.input_info, 8).unwrap();
            if x > 0 && y > 0 && z > 0 && x * y * z <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(r.input_info, 12).unwrap();
        }
        let input = TranslateInput {
            stage,
            code: r.code,
            user_data_base: r.user_data_base,
            user_data_count: r.key.user_data_count,
            wave_size: if r.wave_size == 0 { 64 } else { r.wave_size },
            shader_hash: r.key.hash,
            compute,
            reference: Default::default(),
        };
        let mut pr_v0 = "fail".to_string();
        let mut pr_v1 = "fail".to_string();
        let mut reason = String::new();
        let mut v0_insts = 0usize;
        let (mut pb, mut pi, mut ps, mut pda, mut pwg) =
            (String::new(), 0usize, 0usize, String::new(), String::new());
        match catch_unwind(AssertUnwindSafe(|| c0.compile(&input))) {
            Ok(Ok((prog, m))) => {
                pr_v0 = "ok".into();
                v0_insts = spirv_inst_count(&m.spirv);
                fs::write(out.join("v0").join(format!("{tag}.spv")), words_to_bytes(&m.spirv)).unwrap();
                let res = &prog.ir().resources;
                pb = res
                    .buffers
                    .iter()
                    .map(|b| acc_str(b.access.read, b.access.written, b.access.atomic))
                    .collect::<Vec<_>>()
                    .join(",");
                pi = res.images.len();
                ps = res.samplers.len();
                pda = match res.device_address_access {
                    DeviceAddressAccess::None => "none",
                    DeviceAddressAccess::ReadOnly => "ro",
                    DeviceAddressAccess::ReadWrite => "rw",
                }
                .into();
                pwg = local_size(&m.spirv).map(|w| format!("{}x{}x{}", w[0], w[1], w[2])).unwrap_or_default();
            }
            Ok(Err(e)) => reason = e.to_string(),
            Err(_) => {
                panics += 1;
                reason = "PANIC".into();
            }
        }
        match catch_unwind(AssertUnwindSafe(|| c1.compile(&input))) {
            Ok(Ok((_, m))) => {
                pr_v1 = "ok".into();
                fs::write(out.join("v1").join(format!("{tag}.spv")), words_to_bytes(&m.spirv)).unwrap();
            }
            Ok(Err(_)) => {}
            Err(_) => panics += 1,
        }
        let reason = reason.split(" at pc ").next().unwrap_or("").replace('\t', " ");

        // Reference
        let (mut ref_ok, mut ref_reason, mut ref_insts) = ("-".to_string(), String::new(), 0usize);
        let (mut rb, mut ri, mut rs, mut rda, mut rwg, mut rheap, mut rsrt) =
            (String::new(), 0u32, 0u32, String::new(), String::new(), 0u8, 0u32);
        if with_ref {
            match r.translate(profile) {
                Ok(p) => {
                    if let Ok(plan) = p.plan() {
                        rb = plan
                            .buffer_access()
                            .iter()
                            .map(|a| acc_str(a.read, a.written, a.atomic))
                            .collect::<Vec<_>>()
                            .join(",");
                        if let Ok(pi) = plan.info() {
                            ri = pi.image_count;
                            rs = pi.sampler_count;
                            rheap = pi.uses_image_heap;
                            rsrt = pi.srt_read_count;
                        }
                    }
                    match p.emit(r.specialization, r.window, profile) {
                        Ok(m) => {
                            ref_ok = "ok".into();
                            let spv = m.spirv();
                            ref_insts = spirv_inst_count(spv);
                            rwg = local_size(spv).map(|w| format!("{}x{}x{}", w[0], w[1], w[2])).unwrap_or_default();
                            if let Ok(mi) = m.info() {
                                rda = if mi.info_flags & psvi_shader::INFO_USES_DEVICE_ADDRESS != 0 {
                                    "yes".into()
                                } else {
                                    "no".into()
                                };
                            }
                            fs::write(out.join("ref").join(format!("{tag}.spv")), words_to_bytes(spv)).unwrap();
                        }
                        Err(e) => {
                            ref_ok = "emitfail".into();
                            ref_reason = e.to_string();
                        }
                    }
                }
                Err(e) => {
                    ref_ok = "fail".into();
                    ref_reason = e.to_string();
                }
            }
        }
        let ref_reason: String = ref_reason.chars().take(80).collect::<String>().replace(['\t', '\n'], " ");
        let _ = writeln!(
            facts,
            "{}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.key.stage,
            r.key.hash,
            r.code.len(),
            r.back_code.len(),
            r.key.user_data_count,
            r.user_data_base,
            r.wave_size,
            pr_dec,
            pr_ninst,
            pr_v0,
            pr_v1,
            reason,
            v0_insts,
            pb,
            pi,
            ps,
            pda,
            pwg,
            ref_ok,
            ref_reason,
            ref_insts,
            rb,
            ri,
            rs,
            rda,
            rwg,
            rheap,
            rsrt
        );
        if nprogs % 200 == 0 {
            eprintln!("{nprogs} programs, {:.1} s", t0.elapsed().as_secs_f64());
        }
    }
    let mut f = fs::File::create(out.join("progs.bin")).unwrap();
    f.write_all(&nprogs.to_le_bytes()).unwrap();
    f.write_all(&progs_bin).unwrap();
    fs::write(out.join("pr_bounds.txt"), bounds).unwrap();
    fs::write(out.join("facts.tsv"), facts).unwrap();
    let mut h: Vec<_> = hist.into_iter().collect();
    h.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    let mut hs = String::from("opcode\toccurrences\tprograms\n");
    for (k, (n, p)) in h {
        let _ = writeln!(hs, "{k}\t{n}\t{p}");
    }
    fs::write(out.join("opcode_hist.tsv"), hs).unwrap();
    eprintln!("done: {nprogs} programs, {panics} panics, {:.1} s", t0.elapsed().as_secs_f64());
}

/// xorshift64*
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

fn fuzz(seconds: u64, seeds_dir: Option<PathBuf>) {
    std::panic::set_hook(Box::new(|_| {}));
    let mut seeds: Vec<Vec<u32>> = Vec::new();
    if let Some(d) = seeds_dir {
        // progs.bin from the corpus command: real programs to truncate and mutate
        let b = fs::read(d.join("progs.bin")).unwrap();
        let n = le_u32(&b, 0).unwrap() as usize;
        let mut off = 4;
        for _ in 0..n {
            off += 16;
            let nd = le_u32(&b, off - 4).unwrap() as usize;
            let w: Vec<u32> = (0..nd).map(|i| le_u32(&b, off + 4 * i).unwrap()).collect();
            off += 4 * nd;
            seeds.push(w);
        }
    }
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let t0 = Instant::now();
    let (mut runs, mut panics) = (0u64, 0u64);
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    let c0 = ShaderCompiler::with_layout(LayoutVersion::V0);
    while t0.elapsed().as_secs() < seconds {
        let code: Vec<u32> = if !seeds.is_empty() && rng.next() % 4 != 0 {
            let s = &seeds[(rng.next() as usize) % seeds.len()];
            let mut c = s[..(rng.next() as usize) % (s.len() + 1)].to_vec();
            for _ in 0..(rng.next() % 4) {
                if !c.is_empty() {
                    let i = (rng.next() as usize) % c.len();
                    c[i] ^= 1 << (rng.next() % 32);
                }
            }
            if rng.next() % 2 == 0 {
                c.push(0xBF81_0000);
            }
            c
        } else {
            let n = (rng.next() % 64) as usize;
            let mut c: Vec<u32> = (0..n).map(|_| rng.next() as u32).collect();
            c.push(0xBF81_0000);
            c
        };
        let stage = [Stage::Compute, Stage::Pixel, Stage::Vertex][(rng.next() % 3) as usize];
        let input = TranslateInput {
            stage,
            code: &code,
            user_data_base: 0,
            user_data_count: 16,
            wave_size: 64,
            shader_hash: 1,
            compute: ComputeMeta::default(),
            reference: Default::default(),
        };
        runs += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _ = psvi_shc::decode::decode_program(&code);
            let _ = c0.compile(&input);
        }));
        if let Err(e) = r {
            panics += 1;
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let msg: String = msg.chars().take(90).collect();
            *kinds.entry(msg).or_default() += 1;
            if panics <= 3 {
                let p = std::env::temp_dir().join(format!("shc_fuzz_panic_{panics}.bin"));
                let _ = fs::write(&p, words_to_bytes(&code));
            }
        }
    }
    println!("fuzz: {runs} runs, {panics} panics in {seconds} s");
    for (k, v) in kinds {
        println!("  {v:6}  {k}");
    }
}

/// `words <out.spv> <v0|v1> <stage> <udcount> <hex words...>`: compile hand-written code.
fn words(a: &[String]) {
    let layout = if a[1] == "v1" { LayoutVersion::V1 } else { LayoutVersion::V0 };
    let stage = Stage::from_raw(a[2].parse().unwrap()).unwrap();
    let code: Vec<u32> = a[4..]
        .iter()
        .map(|w| u32::from_str_radix(w.trim_start_matches("0x"), 16).unwrap())
        .collect();
    let input = TranslateInput {
        stage,
        code: &code,
        user_data_base: 0,
        user_data_count: a[3].parse().unwrap(),
        wave_size: 64,
        shader_hash: 1,
        compute: ComputeMeta { workgroup_size: [64, 1, 1], lds_size_dwords: 0, inputs: None },
        reference: Default::default(),
    };
    match ShaderCompiler::with_layout(layout).compile(&input) {
        Ok((p, m)) => {
            fs::write(&a[0], words_to_bytes(&m.spirv)).unwrap();
            println!("ok: {} spirv insts, resources {:?}", spirv_inst_count(&m.spirv), p.ir().resources.buffers);
        }
        Err(e) => println!("error: {e}"),
    }
}

struct CapMem<'a>(psvi_capture::GuestMemory<'a>);
impl psvi_shc::plan::GuestRead for CapMem<'_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out).is_ok()
    }
}

/// `walk <recipes> <capture_dir> <oracle_dir> <max_records>`: drive the psvi-shc walk with the
/// oracle's per-stage user data and the capture's guest memory (capture start), compare the
/// resources found with the oracle's resolved snapshot.
fn walk(a: &[String]) {
    use psvi_shc::plan::WalkScratch;
    let rec = psvi_shader::Recipes::open(Path::new(&a[0])).expect("recipes");
    let info = rec.info().unwrap();
    let mut first: std::collections::HashMap<(u32, u64), u32> = std::collections::HashMap::new();
    for i in 0..info.variant_count {
        if let Ok(r) = rec.get(i) {
            first.entry((r.key.stage, r.key.hash)).or_insert(i);
        }
    }
    let cap = psvi_capture::Capture::open(&a[1]).expect("capture");
    let mem = CapMem(cap.snapshot_memory());
    let odir = Path::new(&a[2]);
    let max: usize = a[3].parse().unwrap();
    let ops = fs::read(odir.join("ops.bin")).unwrap();
    let snaps = fs::read(odir.join("snapshots/snapshots.bin")).unwrap();
    let mut progs: std::collections::HashMap<(u32, u64), Option<psvi_shc::Program>> =
        std::collections::HashMap::new();
    let mut scratch = WalkScratch::new();
    let mut c: BTreeMap<String, u64> = BTreeMap::new();
    let (mut walk_ns, mut walks) = (0u128, 0u64);
    let (mut cached_ns, mut cached_n, mut loads_total) = (0u128, 0u64, 0u64);
    let mut off = 0usize;
    let mut n = 0usize;
    let mut examples = 0;
    while off + 8 <= snaps.len() && n < max {
        let rb = le_u32(&snaps, off + 4).unwrap() as usize;
        let r = &snaps[off + 8..off + 8 + rb];
        off += 8 + rb;
        n += 1;
        let op = u64::from_le_bytes(r[0..8].try_into().unwrap());
        let slot = le_u32(r, 8).unwrap() as usize;
        let stage = le_u32(r, 12).unwrap();
        let rec_off = op as usize * 1024;
        let so = rec_off + 0xA0 + slot * 0x50;
        let code_hash = u64::from_le_bytes(ops[so + 0x28..so + 0x30].try_into().unwrap());
        // sections
        let (mut core, mut ud, mut has_tables) = (None, None, false);
        let mut p = 32usize;
        while p + 8 <= r.len() {
            let tag = le_u32(r, p).unwrap();
            let len = le_u32(r, p + 4).unwrap() as usize;
            let body = &r[p + 8..p + 8 + len];
            match tag {
                1 => core = Some(body),
                2 => ud = Some((0..len / 4).map(|i| le_u32(body, 4 * i).unwrap()).collect::<Vec<u32>>()),
                4 => has_tables = len >= 4 && le_u32(body, 0).unwrap() > 0,
                _ => {}
            }
            p += 8 + len;
        }
        let (Some(core), Some(ud)) = (core, ud) else {
            *c.entry("no core/user data".into()).or_default() += 1;
            continue;
        };
        let nb = le_u32(core, 0).unwrap() as usize;
        let ni = le_u32(core, 4).unwrap() as usize;
        let ns = le_u32(core, 8).unwrap() as usize;
        let desc = |i: usize, take: usize| -> Vec<u32> {
            let b = 16 + i * 36;
            (0..take).map(|k| le_u32(core, b + 4 + 4 * k).unwrap()).collect()
        };
        let mut ob: Vec<Vec<u32>> = (0..nb).map(|i| desc(i, 4)).collect();
        let mut oi: Vec<Vec<u32>> = (nb..nb + ni).map(|i| desc(i, 8)).collect();
        let mut os: Vec<Vec<u32>> = (nb + ni..nb + ni + ns).map(|i| desc(i, 4)).collect();
        let key = (stage, code_hash);
        let prog = progs.entry(key).or_insert_with(|| {
            let idx = first.get(&key)?;
            let rr = rec.get(*idx).ok()?;
            let input = TranslateInput {
                stage: Stage::from_raw(stage)?,
                code: rr.code,
                user_data_base: rr.user_data_base,
                user_data_count: rr.key.user_data_count,
                wave_size: 64,
                shader_hash: code_hash,
                compute: ComputeMeta::default(),
                reference: Default::default(),
            };
            psvi_shc::translate(&input).ok()
        });
        let Some(prog) = prog else {
            let why = if first.contains_key(&key) { "psvi-shc translate failed" } else { "no recipe for (stage, code hash)" };
            *c.entry(format!("stage {stage}: {why}")).or_default() += 1;
            continue;
        };
        let t = Instant::now();
        let res = prog.plan().walk(&ud, Some(&mem), &mut scratch);
        walk_ns += t.elapsed().as_nanos();
        walks += 1;
        let cls = if has_tables { "tables" } else { "plain" };
        match res {
            Err(e) => {
                let e = e.to_string();
                let e = e.split(" at ").next().unwrap_or(&e).split(':').next().unwrap().to_string();
                *c.entry(format!("{cls}: walk error {e}")).or_default() += 1;
                if examples < 8 {
                    examples += 1;
                    eprintln!("walk error op {op} stage {stage}: oracle user data {} words, plan ud_count {} base {}: {e}", ud.len(), prog.plan().user_data_count, prog.plan().user_data_base);
                }
            }
            Ok(_) => {
                // Re-time this walk against an in-memory copy of exactly the words it read.
                let loads = scratch.walker_loads.clone();
                let mut cache = std::collections::HashMap::new();
                for &a in &loads {
                    let mut w = [0u32; 8];
                    let _ = mem.0.read_dwords(a, &mut w);
                    cache.insert(a, w);
                }
                struct Cached(std::collections::HashMap<u64, [u32; 8]>);
                impl psvi_shc::plan::GuestRead for Cached {
                    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
                        match self.0.get(&address) {
                            Some(w) => {
                                let n = out.len().min(8);
                                out[..n].copy_from_slice(&w[..n]);
                                true
                            }
                            None => false,
                        }
                    }
                }
                let cm = Cached(cache);
                let mut s2 = WalkScratch::new();
                let t2 = Instant::now();
                for _ in 0..100 {
                    let _ = prog.plan().walk(&ud, Some(&cm), &mut s2);
                }
                cached_ns += t2.elapsed().as_nanos() / 100;
                cached_n += 1;
                loads_total += loads.len() as u64;
                let mut pb: Vec<Vec<u32>> = scratch.buffers.iter().map(|d| d.dwords[..4].to_vec()).collect();
                let mut pi: Vec<Vec<u32>> = scratch.images.iter().map(|d| {
                    let mut v = d.dwords.to_vec();
                    if d.dword_count == 4 { v[4..].fill(0); }
                    v
                }).collect();
                let mut ps: Vec<Vec<u32>> = scratch.samplers.iter().map(|d| d.dwords[..4].to_vec()).collect();
                for v in [&mut pb, &mut pi, &mut ps, &mut ob, &mut oi, &mut os] {
                    v.sort();
                    v.dedup();
                }
                let bm = pb == ob;
                let im = pi == oi;
                let sm = ps == os;
                *c.entry(format!("{cls}: buffers {}", if bm { "match" } else { "differ" })).or_default() += 1;
                *c.entry(format!("{cls}: images {}", if im { "match" } else { "differ" })).or_default() += 1;
                *c.entry(format!("{cls}: samplers {}", if sm { "match" } else { "differ" })).or_default() += 1;
                *c.entry(format!("{cls}: ALL {}", if bm && im && sm { "match" } else { "differ" })).or_default() += 1;
                if !(bm && im && sm) && examples < 4 {
                    examples += 1;
                    eprintln!(
                        "example op {op} slot {slot} stage {stage}: pr b/i/s {}/{}/{} oracle {}/{}/{}; pr buf {:x?} oracle buf {:x?}",
                        pb.len(), pi.len(), ps.len(), ob.len(), oi.len(), os.len(),
                        pb.first().or(pi.first()), ob.first().or(oi.first())
                    );
                }
            }
        }
    }
    println!("records {n}, walks {walks}, mean walk {:.0} ns (capture reads); successful walks {cached_n}: mean {:.0} ns with cached memory, {:.2} guest loads per walk", walk_ns as f64 / walks.max(1) as f64, cached_ns as f64 / cached_n.max(1) as f64, loads_total as f64 / cached_n.max(1) as f64);
    for (k, v) in c {
        println!("  {v:7}  {k}");
    }
}

/// `classes <recipes> <hashes file>`: opcode histogram (occurrences, programs) of the given
/// programs (one hex hash per line, first field), decoded with psvi-shc's decoder.
fn classes(a: &[String]) {
    let rec = psvi_shader::Recipes::open(Path::new(&a[0])).expect("recipes");
    let want: HashSet<u64> = fs::read_to_string(&a[1])
        .expect("hashes file")
        .lines()
        .filter_map(|l| u64::from_str_radix(l.split([',', '\t', ' ']).next()?.trim(), 16).ok())
        .collect();
    let info = rec.info().expect("info");
    let mut seen = HashSet::new();
    let mut hist: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if !want.contains(&r.key.hash) || !seen.insert(r.key.hash) {
            continue;
        }
        let Ok(p) = psvi_shc::decode::decode_program(r.code) else { continue };
        let mut in_prog = BTreeSet::new();
        for inst in &p.instructions {
            let n = format!("{:?}", inst.opcode);
            hist.entry(n.clone()).or_default().0 += 1;
            in_prog.insert(n);
        }
        for n in in_prog {
            hist.entry(n).or_default().1 += 1;
        }
    }
    println!("programs {} of {}", seen.len(), want.len());
    let mut v: Vec<_> = hist.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (n, (occ, progs)) in v {
        println!("{n}\t{occ}\t{progs}");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("corpus") => corpus(Path::new(&a[2]), Path::new(&a[3]), !a.iter().any(|x| x == "--no-ref")),
        Some("words") => words(&a[2..]),
        Some("walk") => walk(&a[2..]),
        Some("classes") => classes(&a[2..]),
        Some("fuzz") => fuzz(a[2].parse().unwrap(), a.get(3).map(PathBuf::from)),
        _ => eprintln!("usage: psvi-shc-review corpus <recipes> <out> [--no-ref] | fuzz <seconds> [corpus_out]"),
    }
}
