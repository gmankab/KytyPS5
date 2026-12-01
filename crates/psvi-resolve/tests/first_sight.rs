//! Store first sights off the frame path (`Programs::start_first_sight_loader`): with the loader
//! on, a lookup of a stored module's facts or a stored program's plan / lowering that is not
//! loaded yet never loads on the calling thread; it is answered "not ready" until the loader
//! has it, and then answers what a synchronous load answers. The facts of the stored modules go
//! to the facts file beside the store and come back from it in the next run.
//!
//! Needs KYTY_SHADER_LIB_DIR at build time and PSVI_SHADER_STORE (any real store: only its
//! header is used) at run time; skips otherwise, and with a translator library older than ABI
//! 1.6 (no store writer).

use psvi_resolve::programs::{Programs, Ready};
use psvi_shader::{ProgramKey, PushWindow, Store, StoreWriter, TranslateInput};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

/// A store directory holding the real store's header and one s_endpgm compute program with
/// its module, appended as the live store writer does: (dir, key, module id).
fn one_module_store(tag: &str) -> Option<(TempDir, ProgramKey, u64)> {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return None;
    }
    let Some(real) = std::env::var_os("PSVI_SHADER_STORE")
        .and_then(|p| psvi_shader::files::store_file(Path::new(&p)))
    else {
        eprintln!("SKIP: PSVI_SHADER_STORE unset");
        return None;
    };
    if psvi_shader::version().unwrap().capabilities & psvi_shader::CAP_STORE_WRITER == 0 {
        eprintln!("SKIP: translator library without the store writer (ABI < 1.6)");
        return None;
    }
    let _ = psvi_shader::init(false, true);
    let header = header_of(&real).expect("no header found in the store");
    let dir = TempDir(std::env::temp_dir().join(format!(
        "psvi-first-sight-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let file = dir.0.join("TEST00000.shaders");
    std::fs::write(&file, &header).unwrap();
    let store = Store::open(&file).unwrap();
    let profile = store.info().unwrap().profile;
    let key = ProgramKey {
        stage: 3,
        user_data_count: 0,
        hash: 0x5701e,
        static_state: vec![64, 1],
    };
    let f = psvi_shader::ComputeInputFields {
        threads_num: [64, 1, 1],
        wave_size: 64,
        host_subgroup_size: 64,
        ..Default::default()
    };
    let info = psvi_shader::compute_input_info(&f).unwrap();
    let input = TranslateInput {
        stage: 3,
        code: &[0xbf81_0000],
        back_code: &[],
        input_info: &info,
        user_data: &[],
        user_data_count: 0,
        user_data_base: 0,
        wave_size: 64,
        shader_hash: key.hash,
        static_state: &key.static_state,
    };
    let program = psvi_shader::translate(&input, profile).unwrap();
    let m = program
        .emit(&[], PushWindow { begin: 0, end: 32 }, profile)
        .unwrap();
    let id = m.info().unwrap().module_id;
    {
        let w = StoreWriter::open(&store).unwrap();
        w.append_module(&key, &program.plan().unwrap(), &m).unwrap();
    }
    Some((dir, key, id))
}

/// Polls `f` until it is done (the loader thread finishes its job).
fn until<T>(mut f: impl FnMut() -> Ready<T>) -> T {
    let t = Instant::now();
    loop {
        if let Ready::Done(v) = f() {
            return v;
        }
        assert!(
            t.elapsed() < Duration::from_secs(30),
            "the loader never finished"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn lookups_are_not_ready_until_the_loader_has_them() {
    let Some((dir, key, id)) = one_module_store("pending") else {
        return;
    };
    let reference = Programs::open(&dir.0).unwrap();
    let want = reference.facts(id).expect("stored module facts");

    let mut programs = Programs::open(&dir.0).unwrap();
    // No preload: only lookups queue loads.
    assert_eq!(programs.start_first_sight_loader(1, false), (0, 0));
    let kh = key.packed_hash();
    let spec_hash = xxhash_rust::xxh3::xxh3_64(&[]);
    let probe = |programs: &Programs| {
        programs.module_new_spec(
            kh,
            || key.clone(),
            3,
            (0, 32),
            &[],
            spec_hash,
            || Err("no live input in this test".into()),
            false,
            false,
        )
    };
    // The probe needs the stored module's facts: not ready, and nothing is remembered.
    let first = probe(&programs);
    match programs.facts_ready(id) {
        Ready::Pending => {
            assert!(first.is_none(), "answered before the facts were loaded");
            assert_eq!(programs.store_probes_cached(), 0);
        }
        // (The loader thread was faster than this one.)
        Ready::Done(_) => {}
    }
    assert_eq!(until(|| programs.facts_ready(id)), Some(want));
    let (got, facts) = probe(&programs).expect("the stored module, once its facts are loaded");
    assert_eq!((got, facts), (id, Some(want)));
    assert_eq!(programs.store_probes_cached(), 1);

    // The plan and its lowering: never loaded by the asking thread.
    assert!(!programs.plan_loaded(kh));
    assert_eq!(
        programs.plan_and_fast_ready(kh, true).done().map(|_| ()),
        None
    );
    let (plan, fast) = until(|| programs.plan_and_fast_ready(kh, true)).expect("stored plan");
    let (ref_plan, ref_fast) = reference.plan_and_fast(kh, true).unwrap();
    assert_eq!(
        plan.serialize().unwrap().bytes(),
        ref_plan.serialize().unwrap().bytes()
    );
    assert_eq!(fast.is_some(), ref_fast.is_some());
    let (_, (fg_first, _)) = (programs.first_sight(), programs.foreground());
    assert_eq!(fg_first, 0, "a plan was loaded on the asking thread");
    let (stats, pending) = programs.first_sight_loader().unwrap();
    use psvi_resolve::firstsight::LoaderStats as L;
    assert_eq!(pending, 0);
    assert_eq!(L::get(&stats.facts_loaded), 1);
    assert_eq!(L::get(&stats.plans), 1);
    assert!(L::get(&stats.not_ready) >= 2);
    // A program no store knows: done at once (no program), nothing queued.
    assert_eq!(
        programs
            .plan_and_fast_ready(kh ^ 1, true)
            .done()
            .map(|p| p.is_none()),
        Some(true)
    );
    // Without the loader, the same lookups load on the calling thread.
    assert_eq!(reference.facts_ready(id), Ready::Done(Some(want)));
}

#[test]
fn facts_file_is_written_by_the_preload_and_read_by_the_next_run() {
    let Some((dir, _key, id)) = one_module_store("file") else {
        return;
    };
    let want = Programs::open(&dir.0).unwrap().facts(id).unwrap();
    let mut programs = Programs::open(&dir.0).unwrap();
    let Some(stamp) = programs.store_stamp else {
        eprintln!("SKIP: the store has no stamp");
        return;
    };
    let path = psvi_resolve::factscache::path(&programs.store_file, stamp);
    assert!(!path.exists());
    assert_eq!(programs.start_first_sight_loader(2, true), (0, 1));
    use psvi_resolve::firstsight::LoaderStats as L;
    let t = Instant::now();
    while L::get(&programs.first_sight_loader().unwrap().0.facts_written) == 0 {
        assert!(
            t.elapsed() < Duration::from_secs(30),
            "facts file never written"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(path.exists());
    drop(programs);

    // The next run: the facts come from the file, nothing is preloaded, no lookup waits.
    let mut next = Programs::open(&dir.0).unwrap();
    assert_eq!(next.start_first_sight_loader(1, true), (1, 0));
    assert_eq!(next.facts_ready(id), Ready::Done(Some(want)));
    assert_eq!(L::get(&next.first_sight_loader().unwrap().0.not_ready), 0);
    drop(next);

    // An entry that does not match the stored record (another module under the id) is not used.
    let mut e = psvi_resolve::factscache::read(&path, stamp).unwrap();
    assert_eq!(e.len(), 1);
    e[0].spirv_words += 1;
    e[0].facts.push_start ^= 1;
    psvi_resolve::factscache::write(&path, stamp, &mut e).unwrap();
    let mut stale = Programs::open(&dir.0).unwrap();
    assert_eq!(stale.start_first_sight_loader(1, false), (0, 0));
    assert_eq!(until(|| stale.facts_ready(id)), Some(want));
}

#[test]
fn live_programs_are_lowered_on_the_translator_pool() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let _ = psvi_shader::init(false, true);
    let profile = psvi_shader::default_profile();
    let key = ProgramKey {
        stage: 3,
        user_data_count: 0,
        hash: 0x5701e + 7,
        static_state: vec![64, 7],
    };
    let f = psvi_shader::ComputeInputFields {
        threads_num: [64, 1, 1],
        wave_size: 64,
        host_subgroup_size: 64,
        ..Default::default()
    };
    let input = psvi_resolve::live::LiveInput {
        code: vec![0xbf81_0000],
        input_info: psvi_shader::compute_input_info(&f).unwrap(),
        wave_size: 64,
        ..Default::default()
    };
    let reference = {
        let live = psvi_resolve::live::Live::default();
        let lp = live.program(
            key.packed_hash(),
            0,
            || key.clone(),
            || Ok(input.clone()),
            profile,
        );
        lp.fast().is_some()
    };
    let mut live = psvi_resolve::live::Live::default();
    live.set_background(1);
    live.set_inline_budget(0, 0.0);
    live.set_lower_in_jobs(true);
    let lp = live.program(key.packed_hash(), 0, || key.clone(), || Ok(input), profile);
    // Classified and lowered by the pool job: a resolving thread only ever reads the result.
    let fast = until(|| match lp.is_pending() {
        true => Ready::Pending,
        false => live.fast_ready(&lp),
    });
    assert_eq!(fast.is_some(), reference);
    assert!(live.stats().queued >= 1);
}
