//! A store without recipes (one PSVI's live translations filled): a FindModule miss finds the
//! stored module through `Programs::module_new_spec`'s store probe, once per (program,
//! specialization, window); the module's facts come from the store. Needs KYTY_SHADER_LIB_DIR at
//! build time and PSVI_SHADER_STORE (any real store: only its header is used) at run time; skips
//! otherwise, and with a translator library older than ABI 1.6 (no store writer).

use psvi_resolve::programs::Programs;
use psvi_shader::{ProgramKey, PushWindow, Store, StoreWriter, TranslateInput};
use std::path::{Path, PathBuf};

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

#[test]
fn stored_modules_are_found_without_recipes() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let Some(real) = std::env::var_os("PSVI_SHADER_STORE")
        .and_then(|p| psvi_shader::files::store_file(Path::new(&p)))
    else {
        eprintln!("SKIP: PSVI_SHADER_STORE unset");
        return;
    };
    if psvi_shader::version().unwrap().capabilities & psvi_shader::CAP_STORE_WRITER == 0 {
        eprintln!("SKIP: translator library without the store writer (ABI < 1.6)");
        return;
    }
    let _ = psvi_shader::init(false, true);
    let header = header_of(&real).expect("no header found in the store");
    let dir = TempDir(std::env::temp_dir().join(format!(
        "psvi-store-probe-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let file = dir.0.join("TEST00000.shaders");
    std::fs::write(&file, &header).unwrap();

    // One s_endpgm compute program and its module, appended as the live store writer does.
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
    drop(store);

    let programs = Programs::open(&dir.0).unwrap();
    assert_eq!(programs.known_programs(), 1);
    assert!(programs.facts(id).is_some(), "stored module facts");
    let spec_hash = xxhash_rust::xxh3::xxh3_64(&[]);
    let probe = |window: (u32, u32)| {
        programs.module_new_spec(
            key.packed_hash(),
            || key.clone(),
            3,
            window,
            &[],
            spec_hash,
            || Err("no live input in this test".into()),
            false,
            false,
        )
    };
    for _ in 0..3 {
        let (got, facts) = probe((0, 32)).expect("the stored module");
        assert_eq!(got, id);
        assert!(facts.is_some());
    }
    assert_eq!(programs.store_probes_cached(), 1, "probed once");
    assert_eq!(programs.live().stats().store_probes, 3);
    // Another window: probed again (the module's push data may sit elsewhere).
    assert_eq!(probe((5, 32)).map(|(i, _)| i), Some(id));
    assert_eq!(programs.store_probes_cached(), 2);
}
