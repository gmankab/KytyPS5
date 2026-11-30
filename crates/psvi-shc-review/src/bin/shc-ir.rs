//! `shc-ir --recipes <file> --module <id> [--raw] [--all] [--depth N]` | `shc-ir --code FILE`
//!
//! Diagnosis aid: translates one recipe's module and prints each resource's descriptor dwords as
//! expression trees (value ids, ops, operands to `--depth`), `--all` also the whole IR. `--raw`
//! skips the optimizations (the identities as registered). CPU only.

use std::collections::HashMap;
use std::path::Path;

use psvi_shc::ir::{IrOp, IrProgram};
use psvi_shc_review::OwnedRecipe;

fn tree(ops: &HashMap<u32, (u32, String)>, v: u32, depth: u32, ind: usize, out: &mut String, seen: &mut Vec<u32>) {
    let Some((b, o)) = ops.get(&v) else {
        out.push_str(&format!("{:ind$}%{v} <not in program>\n", ""));
        return;
    };
    out.push_str(&format!("{:ind$}%{v} b{b} {}\n", "", o.chars().take(200).collect::<String>()));
    if depth == 0 || seen.contains(&v) {
        return;
    }
    seen.push(v);
    let mut rest = o.as_str();
    let mut args = Vec::new();
    while let Some(p) = rest.find("ValueId(") {
        let tail = &rest[p + 8..];
        let end = tail.find(')').unwrap_or(tail.len());
        if let Ok(n) = tail[..end].parse::<u32>() {
            args.push(n);
        }
        rest = tail.get(end + 1..).unwrap_or("");
    }
    for a in args {
        tree(ops, a, depth - 1, ind + 2, out, seen);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    if let (Some(recipes), Some(store), Some(list)) = (arg("--recipes"), arg("--store"), arg("--modules")) {
        summary(&recipes, &store, &list);
        return;
    }
    if let Some(f) = arg("--code") {
        // `--code FILE`: decoded guest instructions of raw code bytes (a guest code dump: an
        // op's program or a callee of a call program), one per line; no recipes needed.
        let b = std::fs::read(&f).expect("code file");
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let prog = psvi_shc::decode::decode_program(&w).expect("decode");
        for i in &prog.instructions {
            println!("{i:?}");
        }
        return;
    }
    // --hash <guest shader hash> picks the first recipe of that shader instead of a module id.
    let (Some(recipes), Some(module)) = (arg("--recipes"), arg("--module").or_else(|| arg("--hash"))) else {
        eprintln!("usage: shc-ir --recipes <file> (--module <id> | --hash <shader hash>) [--asm] [--raw] [--all] [--depth N] | --recipes R --store S --modules FILE | --code FILE");
        std::process::exit(2);
    };
    let by_hash = arg("--module").is_none();
    let want = u64::from_str_radix(module.trim_start_matches("0x"), 16).expect("module id or shader hash");
    let depth: u32 = arg("--depth").and_then(|d| d.parse().ok()).unwrap_or(4);
    let raw = a.iter().any(|x| x == "--raw");
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("open recipes");
    let info = rec.info().expect("recipes info");
    let Some(r) = (0..info.variant_count)
        .filter_map(|i| rec.get(i).ok())
        .find(|r| if by_hash { r.key.hash == want } else { r.module_id == want })
    else {
        eprintln!("module not in the recipes");
        std::process::exit(1);
    };
    let o = OwnedRecipe::from_recipe(&r);
    if a.iter().any(|x| x == "--asm") {
        // decoded guest instructions (Debug), one per line
        let prog = psvi_shc::decode::decode_program(&o.code).expect("decode");
        for i in &prog.instructions {
            println!("{i:?}");
        }
        return;
    }
    if let Some(store) = arg("--walk") {
        walk(&o, &store);
        return;
    }
    let ir: IrProgram = if raw { raw_ir(&o) } else { optimized(&o).unwrap_or_else(|e| { eprintln!("compile: {e}"); std::process::exit(1) }) };
    print_ir(&ir, depth, &a);
}

fn raw_ir(o: &OwnedRecipe) -> IrProgram {
    let input = o.input();
    {
        let prog = psvi_shc::decode::decode_program(&o.code).expect("decode");
        let mut cfg = psvi_shc::translate::TranslateConfig {
            stage: input.stage,
            shader_hash: o.hash,
            wave_size: input.wave_size,
            user_data_base: o.user_data_base,
            user_data_count: o.user_data_count,
            compute: input.compute,
            ..Default::default()
        };
        cfg.run_optimizations = false;
        if cfg.stage == psvi_shc::ir::Stage::Mesh {
            cfg.mesh = psvi_shc::ir::mesh::MeshInputInfo::parse(o.input_info.as_slice());
        }
        psvi_shc::translate::translate_program(&prog, &cfg).expect("translate")
    }
}

fn optimized(o: &OwnedRecipe) -> Result<IrProgram, String> {
    let comp = psvi_shc::ShaderCompiler::with_layout(psvi_shc::ir::LayoutVersion::V0);
    comp.compile(&o.input()).map(|(p, _)| p.ir().clone()).map_err(|e| e.to_string())
}

/// Shape of one descriptor dword: its op, through `x|0`, Phi webs summarized by their leaves.
fn shape(ops: &HashMap<u32, (u32, String)>, phis: &HashMap<u32, Vec<u32>>, v: u32) -> String {
    let name = |v: u32| ops.get(&v).map_or("?".to_string(), |o| o.1.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_string());
    let mut v = v;
    for _ in 0..8 {
        let o = ops.get(&v).map(|x| x.1.as_str()).unwrap_or("");
        if (o.starts_with("BitOr(") || o.starts_with("IAdd(")) && o.ends_with("ValueId(0))") {
            v = o.split("ValueId(").nth(1).and_then(|t| t.split(')').next()).and_then(|t| t.parse().ok()).unwrap_or(v);
        } else {
            break;
        }
    }
    if phis.contains_key(&v) {
        let mut web = vec![v];
        let mut leaves = std::collections::BTreeMap::<String, usize>::new();
        let mut i = 0;
        while i < web.len() && web.len() < 512 {
            for &x in phis.get(&web[i]).map(Vec::as_slice).unwrap_or(&[]) {
                if phis.contains_key(&x) {
                    if !web.contains(&x) {
                        web.push(x);
                    }
                } else {
                    let o = ops.get(&x).map(|x| x.1.as_str()).unwrap_or("");
                    let n = if o == "ConstU32(0)" { "Zero".to_string() } else { name(x) };
                    *leaves.entry(n).or_default() += 1;
                }
            }
            i += 1;
        }
        return format!("Phi[{}]", leaves.iter().map(|(k, n)| format!("{k}x{n}")).collect::<Vec<_>>().join(","));
    }
    name(v)
}

fn summary(recipes: &str, store: &str, list: &str) {
    psvi_shader::init(true, true).ok();
    let want: std::collections::HashSet<u64> = std::fs::read_to_string(list)
        .expect("modules")
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter_map(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok())
        .collect();
    let rec = psvi_shader::Recipes::open(Path::new(recipes)).expect("open recipes");
    let st = psvi_shader::Store::open(Path::new(store)).expect("open store");
    let info = rec.info().expect("recipes info");
    let mut seen = std::collections::HashSet::new();
    let mut classes = std::collections::BTreeMap::<String, usize>::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if !want.contains(&r.module_id) || !seen.insert(r.module_id) {
            continue;
        }
        let o = OwnedRecipe::from_recipe(&r);
        let Ok(opt) = optimized(&o) else { continue };
        let raw = raw_ir(&o);
        let ops: HashMap<u32, (u32, String)> =
            raw.blocks.iter().flat_map(|b| b.insts.iter().map(move |i| (i.id.0, (b.id.0, format!("{:?}", i.op))))).collect();
        let phis: HashMap<u32, Vec<u32>> = raw
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match &i.op {
                IrOp::Phi { incoming } => Some((i.id.0, incoming.iter().map(|x| x.1 .0).collect())),
                _ => None,
            })
            .collect();
        let Ok(refm) = st.find_module(o.module_id).and_then(|ix| st.load_module(ix)) else { continue };
        let theirs = psvi_shc_review::reference_prefix(&psvi_shc_review::reference_lists(&refm), &o.specialization);
        let validity = psvi_shc::ir::descriptor::buffer_descriptor_validity(&raw);
        let valid_of = |id: &Vec<u32>| raw.resources.buffers.iter().position(|b| &b.identity == id).map(|k| validity[k]);
        let (mut inv_load, mut inv_write) = (0, 0);
        for b in &opt.resources.buffers {
            if valid_of(&b.identity) == Some(false) {
                if b.access.written || b.access.atomic { inv_write += 1 } else { inv_load += 1 }
            }
        }
        let class = format!("ours-ref {} invalid loads {} invalid writes {} -> {}", opt.resources.buffers.len() as i64 - theirs.buffers.len() as i64, inv_load, inv_write,
            if opt.resources.buffers.len() - inv_load == theirs.buffers.len() { "EQUAL" } else if opt.resources.buffers.len() - inv_load > theirs.buffers.len() { "still-higher" } else { "now-lower" });
        *classes.entry(class.split(" -> ").nth(1).unwrap_or("").to_string()).or_default() += 1;
        let mut shapes = vec![class];
        for b in &opt.resources.buffers {
            let s: Vec<String> = b.identity.iter().map(|&v| shape(&ops, &phis, v)).collect();
            let mut s2 = s.clone();
            s2.dedup();
            let flag = match valid_of(&b.identity) { Some(true) => "", Some(false) => "INVALID ", None => "? " };
            let acc = if b.access.atomic { "A " } else if b.access.written { "W " } else { "" };
            shapes.push(format!("{flag}{acc}{}", s2.join("/")));
        }
        println!("{:016x}\tours {} ref {}\t{}", o.module_id, opt.resources.buffers.len(), theirs.buffers.len(), shapes.join(" | "));
        for s in shapes.iter().collect::<std::collections::BTreeSet<_>>() {
            *classes.entry(s.clone()).or_default() += 1;
        }
    }
    let mut v: Vec<_> = classes.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    println!("# buffer shapes (modules containing one)");
    for (k, n) in v.iter().take(40) {
        println!("# {n:5} {k}");
    }
}

/// Walks the stored plan on synthetic memory and names each walked buffer descriptor's address
/// (user-data pair + offset), beside ours (descriptor dword 0 as `DeviceAddrLoad` of a user-data pair).
fn walk(o: &OwnedRecipe, store: &str) {
    // SHC_WALK_MASK: AND mask on every synthetic word (small sizes and strides for table geometry)
    let mask: u32 = std::env::var("SHC_WALK_MASK").ok().and_then(|m| u32::from_str_radix(m.trim_start_matches("0x"), 16).ok()).unwrap_or(u32::MAX);
    let synthetic_word = move |a: u64| psvi_shc_review::synthetic_word(a) & mask;
    let st = psvi_shader::Store::open(Path::new(store)).expect("open store");
    let plan = st.find_program(&o.key).and_then(|ix| st.load_plan(ix)).expect("stored plan");
    let n = 64usize;
    let ud: Vec<u32> = (0..n).map(|i| synthetic_word(0x5eed_0001u64.wrapping_mul(0x1_0000) + 4 * i as u64)).collect();
    static MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    MASK.store(mask, std::sync::atomic::Ordering::Relaxed);
    struct Reader;
    impl psvi_shader::GuestReader for Reader {
        fn read(&self, address: u64, out: &mut [u32]) -> bool {
            for (i, w) in out.iter_mut().enumerate() {
                *w = psvi_shc_review::synthetic_word(address + 4 * i as u64) & MASK.load(std::sync::atomic::Ordering::Relaxed);
            }
            true
        }
    }
    let load = |a: u64| Some(synthetic_word(a));
    let mut lines = Vec::new();
    let _ = psvi_shader::WalkerGuard::scoped(psvi_shc_review::all_guarded(), &load, || {
        let mut sc = psvi_shader::WalkScratch::new().expect("scratch");
        let input = psvi_shader::WalkInput {
            flags: 0,
            user_data: &ud,
            shader_base: 0,
            memory: Some(&Reader),
            workgroup_counts: None,
            indirect_args_address: 0,
            image_heap: None,
            heap_rows: None,
        };
        match sc.walk(&plan, &input) {
            Err(e) => lines.push(format!("walk: {e}")),
            Ok(out) => {
                let srt = out.flattened_srt().to_vec();
                let find = |w: u32| -> String {
                    let pairs = (0..n - 1).map(|i| (format!("ud{i}"), ud[i], ud[i + 1])).chain(
                        (0..srt.len().saturating_sub(1)).map(|j| (format!("srt{j}"), srt[j], srt[j + 1])),
                    );
                    for (name, lo, hi) in pairs {
                        let base = (u64::from(hi & 0xffff) << 32) | u64::from(lo);
                        for off in (0..0x8000u64).step_by(4) {
                            if synthetic_word(base.wrapping_add(off)) == w {
                                return format!("{name}+{off}");
                            }
                        }
                    }
                    format!("?{w:08x}")
                };
                for (k, d) in out.buffers().iter().enumerate() {
                    lines.push(format!("ref buffer {k}: {} words {:08x?}", find(d.dwords[0]), &d.dwords[..4]));
                }
                for t in out.indirect_tables() {
                    lines.push(format!("ref indirect table root {} entries {}", t.root_resource, t.entries.len()));
                }
            }
        }
    });
    for l in lines {
        println!("{l}");
    }
    let ir = optimized(o).expect("compile");
    let raw = raw_ir(o);
    let ops: HashMap<u32, IrOp> = raw.blocks.iter().flat_map(|b| b.insts.iter().map(|i| (i.id.0, i.op.clone()))).collect();
    for b in &ir.resources.buffers {
        let mut v = b.identity.first().copied().unwrap_or(u32::MAX);
        let mut desc = String::new();
        for _ in 0..16 {
            match ops.get(&v) {
                Some(IrOp::BitOr(x, z)) if matches!(ops.get(&z.0), Some(IrOp::ConstU32(0))) => v = x.0,
                Some(IrOp::Phi { incoming }) => {
                    desc.push_str("phi:");
                    v = incoming[0].1 .0;
                }
                Some(IrOp::DeviceAddrLoad { addr_lo, byte_offset, .. }) => {
                    let base = match ops.get(&addr_lo.0) {
                        Some(IrOp::GetUserData(r)) => format!("ud{}", r - o.user_data_base),
                        other => format!("{other:?}").chars().take(40).collect(),
                    };
                    desc.push_str(&format!("{base}+{byte_offset}"));
                    break;
                }
                other => {
                    desc.push_str(&format!("{other:?}").chars().take(80).collect::<String>());
                    break;
                }
            }
        }
        println!("our buffer {}: {desc} {:?}", b.id.0, b.access);
    }
}

fn print_ir(ir: &IrProgram, depth: u32, a: &[String]) {
    let ops: HashMap<u32, (u32, String)> = ir
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(move |i| (i.id.0, (b.id.0, format!("{:?}", i.op)))))
        .collect();
    let mut out = String::new();
    for b in &ir.resources.buffers {
        out.push_str(&format!("buffer {} {:?} access {:?}\n", b.id.0, b.source, b.access));
        for &v in &b.identity {
            tree(&ops, v, depth, 2, &mut out, &mut Vec::new());
        }
    }
    for i in &ir.resources.images {
        out.push_str(&format!("image {} {:?} storage {} dim {:?}\n", i.id.0, i.source, i.storage, i.dimension));
        for &v in &i.identity {
            tree(&ops, v, depth, 2, &mut out, &mut Vec::new());
        }
    }
    for s in &ir.resources.samplers {
        out.push_str(&format!("sampler {} {:?}\n", s.id.0, s.source));
        for &v in &s.identity {
            tree(&ops, v, depth, 2, &mut out, &mut Vec::new());
        }
    }
    if a.iter().any(|x| x == "--all") {
        for b in &ir.blocks {
            out.push_str(&format!("block {} {:?}\n", b.id.0, b.terminator));
            for i in &b.insts {
                if !matches!(i.op, IrOp::Phi { .. }) || a.iter().any(|x| x == "--phis") {
                    out.push_str(&format!("  %{} = {:?}\n", i.id.0, i.op));
                } else {
                    out.push_str(&format!("  %{} = Phi\n", i.id.0));
                }
            }
        }
    }
    print!("{out}");
}
