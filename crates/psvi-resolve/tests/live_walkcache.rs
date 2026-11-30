//! Programs translated live get their walk-cache entries (`Live::set_walk_sink`): a run that
//! translates everything live (an empty store) leaves a walk cache for the next run, which loads
//! the same programs from the store. Needs the translator library (KYTY_SHADER_LIB_DIR at build
//! time); skips otherwise.

use psvi_resolve::live::{Live, LiveInput};
use psvi_resolve::walkcache::{LiveBuild, WalkCache};
use psvi_shader::ProgramKey;
use std::sync::Arc;

struct TempDir(std::path::PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `s_endpgm` as a compute program with static state `[64, n]`.
fn compute(n: u32) -> (u64, ProgramKey, LiveInput) {
    let key = ProgramKey {
        stage: 3,
        user_data_count: 0,
        hash: 0x5701e + u64::from(n),
        static_state: vec![64, n],
    };
    let f = psvi_shader::ComputeInputFields {
        threads_num: [64, 1, 1],
        wave_size: 64,
        host_subgroup_size: 64,
        ..Default::default()
    };
    let input = LiveInput {
        code: vec![0xbf81_0000],
        input_info: psvi_shader::compute_input_info(&f).unwrap(),
        wave_size: 64,
        ..Default::default()
    };
    (key.packed_hash(), key, input)
}

#[test]
fn live_programs_are_written_to_the_walk_cache() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let _ = psvi_shader::init(false, true);
    let dir = TempDir(std::env::temp_dir().join(format!(
        "psvi-live-walkcache-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("walkcache-test-v1.bin");
    let stamp = 0x5157_u64;
    let profile = psvi_shader::default_profile();
    let (inline, background, variant) = (compute(1), compute(2), compute(3));
    {
        let build = Arc::new(LiveBuild::start(path.clone(), stamp, None).unwrap());
        // On the calling thread, and on the translator pool.
        let mut live = Live::default();
        live.set_walk_sink(Some(Arc::clone(&build)));
        let (h, k, i) = inline.clone();
        assert!(live.program(h, 0, || k, || Ok(i), profile).plan().is_some());
        let mut pooled = Live::default();
        pooled.set_background(1);
        pooled.set_walk_sink(Some(Arc::clone(&build)));
        let (h, k, i) = background.clone();
        let lp = pooled.program(h, 0, || k, || Ok(i), profile);
        let t = std::time::Instant::now();
        while lp.is_pending() {
            assert!(t.elapsed().as_secs() < 60, "translation did not finish");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(lp.plan().is_some());
        // A variant translation (translate flags != 0) has another plan: not cached under the key.
        let (h, k, mut i) = variant.clone();
        i.flags = 1;
        let _ = live.program(h, 1, || k, || Ok(i), profile);
        // The pool's job ends after the classification; let it drop its reference.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(
            build
                .stats
                .offered
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop((live, pooled, lp));
        // The last reference: the builder lowers what is queued and writes the cache.
        Arc::try_unwrap(build)
            .ok()
            .expect("the walk-cache builder is still referenced");
    }
    let cache = WalkCache::open(&path, stamp).expect("no walk cache written");
    assert!(cache.contains(inline.0));
    assert!(cache.contains(background.0));
    assert!(!cache.contains(variant.0));
    assert!(cache.get(inline.0).is_some());
    assert_eq!(cache.len(), 2);
}
