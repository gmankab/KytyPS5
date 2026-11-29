//! `shc-mesh --recipes <file> --store <file> [--dump DIR] [--limit N]`
//!
//! Mesh/primitive-stage survey of the corpus: for every stored mesh module (recipe stage 4) prints
//! the recipe's mesh input info (`ShaderMeshInputInfo` inside the vertex input info) and the stored
//! module's mesh structure, and (with `--dump`) writes the stored module and the code. Read-only;
//! CPU only.

use psvi_shc_review::{OwnedRecipe, mesh};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store)) = (arg("--recipes"), arg("--store")) else {
        eprintln!("usage: shc-mesh --recipes <file> --store <file> [--dump DIR] [--limit N]");
        std::process::exit(2);
    };
    let dump = arg("--dump").map(PathBuf::from);
    let limit: usize = arg("--limit").and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
    if let Some(d) = &dump {
        fs::create_dir_all(d).expect("create --dump dir");
    }
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("open recipes");
    let st = psvi_shader::Store::open(Path::new(&store)).expect("open store");
    let info = rec.info().expect("recipes info");
    let mut seen = HashSet::new();
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut n = 0usize;
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if r.key.stage != 4 || !seen.insert(r.module_id) {
            continue;
        }
        let Ok(refm) = st.find_module(r.module_id).and_then(|ix| st.load_module(ix)) else { continue };
        let o = OwnedRecipe::from_recipe(&r);
        let mi = mesh::MeshInfo::parse(&o.input_info);
        let s = mesh::structure(refm.spirv());
        let key = format!(
            "ud={}+{} refud={:?} win={:?} ii_len={} mi={:?} back={} wave={} | ref {}",
            o.user_data_base,
            o.user_data_count,
            refm.user_data_registers(),
            o.window,
            o.input_info.len(),
            mi.map(|m| m.summary()),
            !o.back_code.is_empty(),
            o.wave_size,
            s.summary()
        );
        *hist.entry(key).or_default() += 1;
        if let Some(d) = &dump {
            let b = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let _ = fs::write(d.join(format!("{:016x}.ref.spv", o.module_id)), b(refm.spirv()));
            let _ = fs::write(d.join(format!("{:016x}.code.bin", o.module_id)), b(&o.code));
            let _ = fs::write(d.join(format!("{:016x}.ii.bin", o.module_id)), &o.input_info);
        }
        n += 1;
        if n >= limit {
            break;
        }
    }
    let mut v: Vec<_> = hist.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    println!("{n} stored mesh modules");
    for (k, c) in v.iter().take(60) {
        println!("{c:6}  {k}");
    }
}
