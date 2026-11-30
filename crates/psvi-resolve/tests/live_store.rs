//! The live store writer (`psvi_resolve::storewrite`) on a store made of a real store's header
//! alone: needs KYTY_SHADER_LIB_DIR at build time and PSVI_SHADER_STORE (a pipeline-cache directory
//! or a .shaders file) at run time; only the header (keyed stamp, host profile) is copied. The
//! modules are translated here (`s_endpgm` as compute programs) with the header's host profile.
//! With a translator library older than ABI 1.6 the writer stops and the file stays as it was.

use psvi_resolve::live::{LiveInput, LiveModule};
use psvi_resolve::storewrite::LiveStore;
use psvi_shader::{Plan, ProgramKey, PushWindow, Store, StoreWriter, TranslateInput};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

fn store_file() -> Option<PathBuf> {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return None;
    }
    let Some(p) = std::env::var_os("PSVI_SHADER_STORE") else {
        eprintln!("SKIP: PSVI_SHADER_STORE unset");
        return None;
    };
    psvi_shader::files::store_file(Path::new(&p))
}

/// The store's header bytes: everything before its first record (the first offset where a frame's
/// checksum matches its bytes), or the whole file when it holds no record.
fn header_of(file: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut head = Vec::new();
    std::fs::File::open(file)
        .ok()?
        .take(1 << 20)
        .read_to_end(&mut head)
        .ok()?;
    (12..head.len().min(4096))
        .find_map(|at| {
            let frame = head.get(at..at + 16)?;
            let size = u32::from_le_bytes(frame[0..4].try_into().ok()?) as usize;
            let checksum = u64::from_le_bytes(frame[8..16].try_into().ok()?);
            let bytes = head.get(at + 16..at + 16 + size)?;
            (size > 0 && xxhash_rust::xxh3::xxh3_64(bytes) == checksum).then(|| head[..at].to_vec())
        })
        .or_else(|| (head.len() < 4096).then_some(head.clone()))
}

/// `s_endpgm` as a compute program with static state `[64, n]`: its module (emitted with
/// `profile`) and plan.
fn module(n: u32, profile: psvi_shader::HostProfile) -> (Arc<LiveModule>, Plan) {
    let v = psvi_shader::version().unwrap();
    let info = vec![0u8; v.compute_input_info_size as usize];
    let key = ProgramKey {
        stage: 3,
        user_data_count: 0,
        hash: 0x5701e,
        static_state: vec![64, n],
    };
    let input = TranslateInput {
        stage: key.stage,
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
    let facts = psvi_resolve::programs::module_facts(&m).unwrap();
    let live = LiveModule {
        id,
        key,
        module: m,
        facts,
        input: LiveInput::default(),
        specialization: Vec::new(),
        window: (0, 32),
        page_table_reads: false,
        forwarded_words: Vec::new(),
    };
    (Arc::new(live), program.plan().unwrap())
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn live_modules_appended_to_the_store() {
    let Some(real) = store_file() else { return };
    let header = header_of(&real).expect("no header found in the store");
    let dir = TempDir(std::env::temp_dir().join(format!(
        "psvi-live-store-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let file = dir.0.join("TEST00000.shaders");
    std::fs::write(&file, &header).unwrap();
    let store = Arc::new(Store::open(&file).unwrap());
    let profile = store.info().unwrap().profile;
    assert_eq!(store.info().unwrap().module_count, 0);
    let (a, b, c) = (
        module(64, profile),
        module(32, profile),
        module(16, profile),
    );

    let writer = psvi_shader::version().unwrap().capabilities & psvi_shader::CAP_STORE_WRITER != 0;
    if !writer {
        eprintln!("translator library without the store writer (ABI < 1.6): nothing is written");
        let live = LiveStore::start(Arc::clone(&store), &file).unwrap();
        live.offer(Arc::clone(&a.0), a.1);
        let stats = Arc::clone(&live.stats);
        drop(live);
        assert!(stats.stopped.load(Relaxed));
        assert_eq!(stats.appended.load(Relaxed), 0);
        assert_eq!(std::fs::read(&file).unwrap(), header);
        return;
    }

    // While another writer holds the store nothing is written (the last try at the end too).
    {
        let held = StoreWriter::open(&store).unwrap();
        let live = LiveStore::start(Arc::clone(&store), &file).unwrap();
        let (m, p) = module(64, profile);
        live.offer(m, p);
        let stats = Arc::clone(&live.stats);
        drop(live);
        assert!(stats.busy.load(Relaxed) >= 1);
        assert_eq!(stats.appended.load(Relaxed), 0);
        assert!(!stats.stopped.load(Relaxed));
        drop(held);
        assert_eq!(std::fs::read(&file).unwrap(), header);
    }

    let live = LiveStore::start(Arc::clone(&store), &file).unwrap();
    let ids = [a.0.id, b.0.id, c.0.id];
    let keys = [a.0.key.clone(), b.0.key.clone(), c.0.key.clone()];
    let again = module(64, profile);
    live.offer(a.0, a.1);
    live.offer(b.0, b.1);
    live.offer(again.0, again.1); // the same module id again: written once
    live.offer(c.0, c.1);
    let stats = Arc::clone(&live.stats);
    drop(live);
    assert_eq!(stats.offered.load(Relaxed), 4);
    assert_eq!(stats.appended.load(Relaxed), 3);
    assert_eq!(stats.refused.load(Relaxed), 0);
    assert!(!stats.stopped.load(Relaxed));

    // A reader opened now finds the programs and their modules.
    let reread = Store::open(&file).unwrap();
    let info = reread.info().unwrap();
    assert_eq!(info.module_count, 3);
    assert_eq!(info.valid_bytes, info.file_size);
    for (id, key) in ids.iter().zip(&keys) {
        let i = reread.find_module(*id).unwrap();
        assert_eq!(reread.find_program(key).unwrap(), i);
        assert_eq!(
            reread.load_module(i).unwrap().info().unwrap().module_id,
            *id
        );
        assert!(reread.load_plan(i).is_ok());
    }

    // A module of another host profile is refused, the rest still written.
    let mut other = profile;
    other.robust_buffer_access ^= 1;
    let live = LiveStore::start(Arc::new(reread), &file).unwrap();
    let (m, p) = module(8, other);
    live.offer(m, p);
    let d = module(4, profile);
    let d_id = d.0.id;
    live.offer(d.0, d.1);
    let stats = Arc::clone(&live.stats);
    drop(live);
    assert_eq!(stats.refused.load(Relaxed), 1);
    assert_eq!(stats.appended.load(Relaxed), 1);
    let last = Store::open(&file).unwrap();
    assert_eq!(last.info().unwrap().module_count, 4);
    assert!(last.find_module(d_id).is_ok());
}
