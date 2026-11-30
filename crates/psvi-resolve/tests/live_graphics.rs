//! Live translation of graphics stages (translator library ABI 1.7) on a real capture, from an
//! EMPTY shader store: the first frame of PSVI_CAPTURE is resolved against a store holding only
//! the header of the real store PSVI_SHADER_STORE (no modules, no recipes), so every program is
//! translated live from the guest code and the derived input info, and every module emitted for
//! the walks' specializations. Each emitted module the real store also holds (same module id) must
//! be byte-identical to it: SPIR-V, compiled info, specialization, rect-list parameters, mesh task.
//! A module the store holds that the translation of the reference's own recorded inputs (the
//! store's recipes) does not reproduce either is counted apart when the live module equals that
//! translation: such a store module is not reproducible with this translator and environment.
//!
//! Needs KYTY_SHADER_LIB_DIR at build time and PSVI_CAPTURE, PSVI_SHADER_STORE at run time (the
//! store the capture's run wrote: it holds the modules a reference run made for the capture's
//! draws); skips otherwise. The translator's environment must be the store's: KYTY_BALLOT_GUARDS=1
//! for a store made on NVIDIA's driver. PSVI_LIVE_GRAPHICS_OPS bounds the ops resolved (default:
//! the whole first frame; translating all of a GTA VI frame's ~1100 programs serially takes about
//! ten minutes).

use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The store's header bytes (everything before its first record).
fn header_of(file: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut head = Vec::new();
    std::fs::File::open(file)
        .ok()?
        .take(1 << 20)
        .read_to_end(&mut head)
        .ok()?;
    (12..head.len().min(4096)).find_map(|at| {
        let frame = head.get(at..at + 16)?;
        let size = u32::from_le_bytes(frame[0..4].try_into().ok()?) as usize;
        let checksum = u64::from_le_bytes(frame[8..16].try_into().ok()?);
        let bytes = head.get(at + 16..at + 16 + size)?;
        (size > 0 && xxhash_rust::xxh3::xxh3_64(bytes) == checksum).then(|| head[..at].to_vec())
    })
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default, Debug)]
struct Tally {
    emitted: u32,
    in_store: u32,
    identical: u32,
    /// Differs from the store, but equals the translation of the reference's recorded inputs,
    /// which differs from the store the same way.
    store_not_replayed: u32,
    differ: Vec<String>,
}

/// What differs between two modules (`None`: byte-identical).
fn differs(a: &psvi_shader::Module, b: &psvi_shader::Module) -> Option<&'static str> {
    let (x, y) = (a.info().unwrap(), b.info().unwrap());
    if x.module_id != y.module_id {
        Some("module id")
    } else if a.spirv() != b.spirv() {
        Some("SPIR-V")
    } else if a.info_blob() != b.info_blob() {
        Some("compiled info")
    } else if a.specialization() != b.specialization() {
        Some("specialization")
    } else if x.rect_parameter_count != y.rect_parameter_count || x.mesh_task != y.mesh_task {
        Some("rect-list parameters / mesh task")
    } else {
        None
    }
}

#[test]
fn graphics_stages_translated_live_equal_the_store() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(cap_dir), Some(store_dir)) = (get("PSVI_CAPTURE"), get("PSVI_SHADER_STORE")) else {
        eprintln!("SKIP: PSVI_CAPTURE / PSVI_SHADER_STORE unset");
        return;
    };
    let v = psvi_shader::version().unwrap();
    if v.capabilities & psvi_shader::CAP_GRAPHICS_INPUT_INFO == 0 {
        eprintln!("SKIP: translator library without graphics input info (ABI < 1.7)");
        return;
    }
    let _ = psvi_shader::init(false, true);
    let real = Programs::open(&store_dir).unwrap();
    let real_file = psvi_shader::files::locate_store(&store_dir).unwrap();
    let header = header_of(&real_file).expect("no header found in the store");
    let dir = TempDir(std::env::temp_dir().join(format!(
        "psvi-live-graphics-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    std::fs::write(dir.0.join("TEST00000.shaders"), &header).unwrap();
    let empty = Programs::open(&dir.0).unwrap();
    assert_eq!(empty.known_programs(), 0);
    assert!(
        empty.live_translate,
        "PSVI_RESOLVE_LIVE_TRANSLATE=0 turns this test off"
    );

    let cap = psvi_capture::Capture::open(&cap_dir).unwrap();
    let mut cfg = RunConfig {
        host: real.capture_host(),
        max_frames: Some(1),
        max_ops: std::env::var("PSVI_LIVE_GRAPHICS_OPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        examples_per_class: 0,
        ..Default::default()
    };
    cfg.host.cpu_reads_thread_dimension_args = true;
    let t = std::time::Instant::now();
    run(&cap, None, &empty, &cfg).unwrap();
    let stats = empty.live().stats();
    eprintln!(
        "resolved in {:.1} s: live keys {} (translated {}, call programs {}, failed {}), modules emitted {} (failed {}, id != key formula {})",
        t.elapsed().as_secs_f64(),
        stats.programs,
        stats.translated,
        stats.call_programs,
        stats.failed,
        stats.emitted,
        stats.emit_failed,
        stats.id_formula_mismatch
    );
    for (key, why) in empty.live().failures().iter().take(12) {
        eprintln!("  live key {key:016x} failed: {why}");
    }

    let store = real.store();
    let profile = store.info().unwrap().profile;
    // The reference's own translate requests, by module id (to tell a module the store holds but
    // a translation of the recorded inputs does not reproduce either).
    let recipes = psvi_shader::files::locate_recipes(&real_file)
        .ok()
        .and_then(|p| psvi_shader::Recipes::open(&p).ok());
    let mut recipe_of = std::collections::HashMap::new();
    if let Some(rc) = &recipes {
        for i in 0..rc.info().unwrap().variant_count {
            if let Ok(r) = rc.get(i)
                && !r.code.is_empty()
                && r.input_info_usable
            {
                recipe_of.entry(r.module_id).or_insert(i);
            }
        }
    }
    let mut by_stage: BTreeMap<u32, Tally> = BTreeMap::new();
    for id in empty.live().module_ids() {
        let m = empty.live_module(id).unwrap();
        let t = by_stage.entry(m.key.stage).or_default();
        t.emitted += 1;
        let Ok(index) = store.find_module(id) else {
            continue;
        };
        t.in_store += 1;
        let theirs = store.load_module(index).unwrap();
        let Some(w) = differs(&m.module, &theirs) else {
            t.identical += 1;
            continue;
        };
        // The recorded inputs' translation: when it gives the live module, the store holds a
        // module no translation of the reference's own inputs reproduces here (not the live
        // path's difference).
        let replay = recipe_of.get(&id).and_then(|&i| {
            let r = recipes.as_ref()?.get(i).ok()?;
            r.translate(profile)
                .ok()?
                .emit(r.specialization, r.window, profile)
                .ok()
        });
        match replay {
            Some(r) if differs(&m.module, &r).is_none() => t.store_not_replayed += 1,
            Some(_) => t.differ.push(format!(
                "{id:016x} (shader {:016x}): {w}, also from the recorded inputs' translation",
                m.key.hash
            )),
            None => t.differ.push(format!(
                "{id:016x} (shader {:016x}): {w} (no recipe to compare)",
                m.key.hash
            )),
        }
    }
    let name = |s: u32| match s {
        1 => "vertex",
        2 => "pixel",
        3 => "compute",
        4 => "mesh",
        _ => "other",
    };
    for (stage, t) in &by_stage {
        eprintln!(
            "{:>7}: {} modules emitted live, {} of them in the real store: {} byte-identical, {} equal \
             to the recorded inputs' translation where that differs from the store too, {} differ",
            name(*stage),
            t.emitted,
            t.in_store,
            t.identical,
            t.store_not_replayed,
            t.differ.len()
        );
        for d in t.differ.iter().take(8) {
            eprintln!("    differs: {d}");
        }
    }
    let graphics: Vec<&Tally> = by_stage
        .iter()
        .filter(|(s, _)| **s != 3)
        .map(|(_, t)| t)
        .collect();
    assert!(
        graphics.iter().map(|t| t.in_store).sum::<u32>() > 0,
        "no graphics module emitted live is in the real store"
    );
    for (stage, t) in &by_stage {
        assert!(
            t.differ.is_empty(),
            "{} modules emitted live differ from the store's: {:?}",
            name(*stage),
            t.differ
        );
    }
}
