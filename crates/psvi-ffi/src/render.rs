//! Live rendering switch for drive mode: `PSVI_RENDER=1` renders the title through the shared
//! path (`psvi_backend::render::Renderer` behind `psvi_backend::chain::RenderSlot`). OFF by
//! default; with the switch on, drive mode starts only when every precondition holds, otherwise
//! [`Runtime::start_with`](crate::Runtime::start_with) fails with the full list (fail loud: the
//! emulator gets an error, never a silently unrendered or wrongly rendered frame).
//!
//! Environment:
//! - `PSVI_RENDER` = `0` / unset (off, default) or `1` (on).
//! - `PSVI_RENDER_GPU_DEPENDENT` = `refuse` (default) or `defer`. Ops whose walk read
//!   GPU-written memory (`ShaderWork::gpu_dependent`): `refuse` sends them to the safe lane and
//!   taints what they write, so no shader variant chosen from stale memory can run. `defer`
//!   (interim policy, waits on the GPU) holds such an op until the units before it completed,
//!   brings the loaded GPU-written ranges back from the renderer's arena (written back into
//!   guest memory, as a GPU writes unified memory), resolves it again over those bytes and
//!   renders it only when the new walk no longer depends on GPU-written memory; ranges whose
//!   producers did not render this frame are refused, unless no op of this frame wrote them
//!   and no (carried) taint covers them (an earlier frame's rendered bytes in the persistent
//!   arena; needs `PSVI_RENDER_TAINT_CARRY` 1 or strict). The offline-only shortcuts (late-memory
//!   re-resolve, oracle module checks, trace seeds) do not exist here.
//! - `PSVI_RENDER_HEAP` (default on since 2026-11-30, `=0` off): the image heap through a live heap slot (set 1, slot arena, mirror
//!   batches per resolve call, residency in the renderer); off: heap ops are refused.
//!   `PSVI_RENDER_HEAP_READMIT=1` (default off): heap elements built from guest memory are
//!   resolved again when a render target of their address and extent appears later, and take
//!   the target (the mirror moves their slots to new elements).
//!   `PSVI_RENDER_HEAP_MIB` (auto): residency budget of the heap textures; auto = what the heap
//!   holds plus the VRAM free under `PSVI_RENDER_HEAP_VRAM_FRACTION` of the room, read at every
//!   admission. Elements over it lose up to `PSVI_RENDER_HEAP_MIP_DROP` (4, 0 = off) top mip
//!   levels (lower detail) before they read null; elements the mirror released are evicted
//!   when new ones need the room. Device-local heap
//!   textures stay under `PSVI_RENDER_HEAP_VRAM_FRACTION` (0.55) of the VRAM room (driver budget,
//!   checked before every submit); later ones go to host memory (`PSVI_RENDER_HEAP_VRAM_MIB`
//!   fixes the device-local cap).
//! - VRAM headroom: device-local usage over `PSVI_RENDER_VRAM_FRACTION` (0.75) of the room at 3
//!   checks in a row PAUSES rendering (new ops refused, frames keep flowing); it resumes after 3
//!   checks under the fraction minus 5%, at most one transition per second. Only the process's own
//!   usage over the fraction of the largest room seen for `PSVI_RENDER_VRAM_STOP_SECONDS` (10)
//!   stops rendering for good. The persistent arena gets a quarter of the room at the start
//!   (1..4 GiB; `PSVI_RENDER_ARENA_MAX_MIB` sets it instead).
//! - `PSVI_RENDER_CALL_PROGRAMS=1` (library built with feature `call-link-emit`): call programs
//!   emitted live; off: refused. SUSPECT: the offline run that reset the GPU ring (LIVE3 d10)
//!   had two call-program modules running for the first time in its last units.
//! - `PSVI_RENDER_PIPELINE_WAIT` = `producers` (default), `off` / `0` or `all` / `1`: which ops
//!   lowering waits for when their pipeline (or call-program module) is still compiling,
//!   instead of skipping them and tainting their writes. `producers`: the ops whose loss
//!   outlives the frame (dispatches, draws with side-effect writes, full-screen passes, draws
//!   into small colour targets: `psvi_backend::render::producer`); ordinary geometry is skipped
//!   for the frame as with `off`. `all`: every op (the former `=1`). With any mode but `off`
//!   every pipeline of a segment is requested as soon as the segment is resolved, so the compile
//!   threads build them in parallel and a wait costs the longest compile, not their sum.
//!   `PSVI_RENDER_PIPELINE_WAIT_MS` (5000) bounds one op's wait and
//!   `PSVI_RENDER_PIPELINE_WAIT_FRAME_MS` (10000) all waits of a frame (the guest clock runs
//!   during the wait and the title's watchdog fires after about 30 s); 0 = unbounded (the former
//!   `=1` waited without bound); past a bound the op is refused as with `off` and counted.
//! - `PSVI_RENDER_TAINT_CARRY` = `1` (default), `0` (observe: counted, not refused), `strict`
//!   or `off` (per frame, the harness's model): the taint of a refused op's writes outlives
//!   its frame until a rendered op or a reported CPU write writes the bytes (the persistent
//!   arena and targets keep GPU bytes across frames; guest memory never receives GPU results).
//! - `PSVI_RENDER_FRAME_WRITEBACK=1` (with `defer`): at each frame end the GPU-written ranges
//!   of the frame's rendered ops are written back into guest memory too.
//! - `PSVI_RENDER_UNIT_OPS` = largest planning unit in ops, also inside segments (default 64
//!   while scenes are new: a hang names its small op range; GPU rules after the 17:19 reboot).
//! - `PSVI_RENDER_SUBMIT_WAIT` (default 1): every unit is waited for (fence) before the next one
//!   is built; `0` off. `PSVI_RENDER_PRESUBMIT_OPS` (default 1): the pre-submit line lists the
//!   unit's ops; `0` off.
//! - `PSVI_RENDER_ORACLE=<oracle dir>` (offline replay only): every stage is checked against the
//!   reference's snapshot (module, flattened-SRT pointer words, buffer bases) before lowering;
//!   a mismatch refuses the op. The descriptor guard (V# base in mapped guest memory, plausible
//!   strided extent) is always on (`PSVI_RENDER_DESC_GUARD=0` off, diagnostics only).
//! - `PSVI_RENDER_OUT` = directory for the pre-submit log (GPU rule 5) and PSVI's screenshots
//!   (required).
//! - `PSVI_RENDER_VALIDATION=1`: Vulkan validation layer on the rendering device.
//! - `PSVI_RENDER_SHOT_SECONDS` = seconds between saved PNGs of PSVI's own output (default 10;
//!   0 = none). `PSVI_RENDER_RESOLVE_THREADS` (4), `PSVI_RENDER_COMPILE_THREADS` (4),
//!   `PSVI_RENDER_RECORD_THREADS` (4), `PSVI_RENDER_ARENA_MIB` (1024, per-frame arena only),
//!   `PSVI_RENDER_ARENA_PERSIST_MIB` (3264; extent region kept across frames, 0 = per-frame
//!   arena), `PSVI_RENDER_ARENA_FRAME_MIB` (384, each of the two frame regions),
//!   `PSVI_RENDER_URGENT_FLUSH=1` (flush at every urgent label; default: flush when the intake
//!   queue runs empty).
//! - `PSVI_RENDER_STAGING_SYSTEM_RAM=1`: staging buffers (seed/target starts, heap and cache
//!   uploads) in system RAM; `PSVI_RENDER_ARENA_SYSTEM_RAM=1`: the upload arena and the page
//!   table in system RAM. For NVIDIA with Resizable BAR, where upload memory is VRAM.
//! - `PSVI_RENDER_TEX_SOURCES=1`: per frame, the sampled textures neither a seed nor PSVI's
//!   rendering supply (bound from guest memory over GPU-written bytes or in a GPU-only tile
//!   layout), whether their guest bytes are zero and who wrote them (`crate::tex_sources`).
//! - `PSVI_ALLOW_REAL_GPU=1` and `PSVI_SHADER_STORE` (the translator's store) are required.

/// Settings of the live renderer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderConfig {
    pub unit_ops: usize,
    pub store: std::path::PathBuf,
    pub out: std::path::PathBuf,
    pub validation: bool,
    pub resolve_threads: usize,
    pub compile_threads: usize,
    pub record_threads: usize,
    pub arena_mib: u64,
    /// `PSVI_RENDER_ARENA_PERSIST_MIB` (3264; 0 = per-frame arena of `arena_mib`): the arena's
    /// extent region (guest memory kept on the GPU across frames, one place per guest byte);
    /// the two frame regions take `PSVI_RENDER_ARENA_FRAME_MIB` (384) each.
    pub arena_persist_mib: u64,
    pub arena_frame_mib: u64,
    /// Seconds between screenshots (0: none). Stored in milliseconds for `Eq`.
    pub shot_seconds_ms: u64,
    pub urgent_flush: bool,
    /// `PSVI_RENDER_GPU_DEPENDENT=defer` (else refuse).
    pub defer: bool,
    /// `PSVI_RENDER_FRAME_WRITEBACK=1`.
    pub frame_writeback: bool,
    /// `PSVI_RENDER_PIPELINE_WAIT` (default `producers`).
    pub pipeline_wait: PipelineWait,
    /// `PSVI_RENDER_PIPELINE_WAIT_MS` (5000; 0 = unbounded): longest wait of one op.
    pub pipeline_wait_op_ms: u64,
    /// `PSVI_RENDER_PIPELINE_WAIT_FRAME_MS` (10000; 0 = unbounded): all waits of one frame.
    pub pipeline_wait_frame_ms: u64,
    /// `PSVI_RENDER_HEAP` (default on; `=0` turns it off; VRAM share capped by `PSVI_RENDER_HEAP_VRAM_FRACTION`, default 0.55).
    pub heap: bool,
    /// `PSVI_RENDER_CALL_PROGRAMS=1`.
    pub call_programs: bool,
    /// `PSVI_RENDER_HEAP_MIB` (unset or `auto`: [`None`], the free VRAM under the heap's
    /// fraction): residency budget of heap textures.
    pub heap_mib: Option<u64>,
    /// `PSVI_RENDER_HEAP_MIP_DROP` (4, 0 = off): top mip levels a heap texture over the budget
    /// may lose before its element reads null.
    pub heap_mip_drop: u32,
    /// `PSVI_RENDER_PASS_BUFFERS=<trace dir>` (alias `PSVI_RENDER_GOLD_BUFFERS`; offline replay
    /// with `PSVI_RENDER_ORACLE`, or `psvi-ffi-replay run --compare-buffers`): after the last op
    /// of every golden pass with recorded GPU-written buffers the unit is submitted and waited
    /// for and the pass's ranges are compared with the arena. Off: no extra submit or wait.
    pub gold_buffers: Option<std::path::PathBuf>,
    /// When the switch was read (screenshot names carry seconds since then).
    pub started: std::time::Instant,
}

/// `PSVI_RENDER_PIPELINE_WAIT`: which ops wait for a compiling pipeline (the live entry maps it
/// to `psvi_backend::render::WaitMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineWait {
    /// Never wait (skip and taint, the behaviour before the switch had modes).
    Off,
    /// Wait for the ops whose loss outlives the frame.
    #[default]
    Producers,
    /// Wait for every op.
    All,
}

impl PipelineWait {
    fn parse(v: &str) -> Option<Self> {
        match v {
            "0" | "off" => Some(Self::Off),
            "producers" => Some(Self::Producers),
            "1" | "all" => Some(Self::All),
            _ => None,
        }
    }
}

impl RenderConfig {
    pub fn shot_seconds(&self) -> f64 {
        self.shot_seconds_ms as f64 / 1000.0
    }
}

/// The switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderSwitch {
    Off,
    On(Box<RenderConfig>),
}

/// What the live path lacks today for rendering, each a hard precondition of `PSVI_RENDER=1`.
/// Empty since interface v5 (registration records, flip buffers), the live resolve slot, the
/// pipeline source, presentation on the rendering device and completion at the unit's timeline
/// value landed (`crate::live`); the remaining checks are in [`preflight`].
pub const MISSING: &[&str] = &[];

/// Reads the switch from the environment. Errors on values that are not accepted.
pub fn from_env() -> Result<RenderSwitch, String> {
    parse(|k| std::env::var(k).ok())
}

fn num<T: std::str::FromStr>(
    get: &impl Fn(&str) -> Option<String>,
    k: &str,
    default: T,
    ok: impl Fn(&T) -> bool,
) -> Result<T, String> {
    match get(k) {
        None => Ok(default),
        Some(v) => v
            .parse::<T>()
            .ok()
            .filter(|n| ok(n))
            .ok_or_else(|| format!("{k}={v}: not an accepted number")),
    }
}

fn parse(get: impl Fn(&str) -> Option<String>) -> Result<RenderSwitch, String> {
    match get("PSVI_RENDER").as_deref() {
        None | Some("") | Some("0") => return Ok(RenderSwitch::Off),
        Some("1") => {}
        Some(v) => return Err(format!("PSVI_RENDER={v}: expected 0 or 1")),
    }
    let defer = match get("PSVI_RENDER_GPU_DEPENDENT").as_deref() {
        None | Some("") | Some("refuse") => false,
        Some("defer") => true,
        Some(v) => {
            return Err(format!(
                "PSVI_RENDER_GPU_DEPENDENT={v}: `refuse` or `defer` (no late memory, no oracle \
                 live: a GPU-dependent walk could select a wrong shader variant)"
            ));
        }
    };
    let unit_ops = num(&get, "PSVI_RENDER_UNIT_OPS", 64usize, |n| *n > 0)?;
    let store = get("PSVI_SHADER_STORE")
        .map(std::path::PathBuf::from)
        .ok_or("PSVI_RENDER=1 needs PSVI_SHADER_STORE (the translator's store)")?;
    let out = get("PSVI_RENDER_OUT")
        .map(std::path::PathBuf::from)
        .ok_or("PSVI_RENDER=1 needs PSVI_RENDER_OUT (pre-submit log and screenshots)")?;
    let shot: f64 = num(&get, "PSVI_RENDER_SHOT_SECONDS", 10.0f64, |s| *s >= 0.0 && s.is_finite())?;
    let pipeline_wait = match get("PSVI_RENDER_PIPELINE_WAIT").as_deref() {
        None | Some("") => PipelineWait::default(),
        Some(v) => PipelineWait::parse(v).ok_or_else(|| {
            format!("PSVI_RENDER_PIPELINE_WAIT={v}: `producers` (default), `off` / `0` or `all` / `1`")
        })?,
    };
    Ok(RenderSwitch::On(Box::new(RenderConfig {
        unit_ops,
        store,
        out,
        validation: get("PSVI_RENDER_VALIDATION").as_deref() == Some("1"),
        resolve_threads: num(&get, "PSVI_RENDER_RESOLVE_THREADS", 4usize, |n| (1..=16).contains(n))?,
        compile_threads: num(&get, "PSVI_RENDER_COMPILE_THREADS", 4usize, |n| (1..=16).contains(n))?,
        record_threads: num(&get, "PSVI_RENDER_RECORD_THREADS", 4usize, |n| (1..=16).contains(n))?,
        arena_mib: num(&get, "PSVI_RENDER_ARENA_MIB", 1024u64, |n| (64..=4096).contains(n))?,
        arena_persist_mib: num(&get, "PSVI_RENDER_ARENA_PERSIST_MIB", 3264u64, |n| *n <= 16384)?,
        arena_frame_mib: num(&get, "PSVI_RENDER_ARENA_FRAME_MIB", 384u64, |n| (16..=16384).contains(n))?,
        shot_seconds_ms: (shot * 1000.0) as u64,
        urgent_flush: get("PSVI_RENDER_URGENT_FLUSH").as_deref() == Some("1"),
        defer,
        frame_writeback: get("PSVI_RENDER_FRAME_WRITEBACK").as_deref() == Some("1"),
        pipeline_wait,
        pipeline_wait_op_ms: num(&get, "PSVI_RENDER_PIPELINE_WAIT_MS", 5000u64, |_| true)?,
        pipeline_wait_frame_ms: num(&get, "PSVI_RENDER_PIPELINE_WAIT_FRAME_MS", 10000u64, |_| true)?,
        heap: get("PSVI_RENDER_HEAP").as_deref() != Some("0"),
        call_programs: get("PSVI_RENDER_CALL_PROGRAMS").as_deref() == Some("1"),
        heap_mib: match get("PSVI_RENDER_HEAP_MIB").as_deref().map(str::trim) {
            None | Some("") | Some("auto") => None,
            Some(_) => Some(num(&get, "PSVI_RENDER_HEAP_MIB", 0u64, |n| (256..=32768).contains(n))?),
        },
        heap_mip_drop: num(&get, "PSVI_RENDER_HEAP_MIP_DROP", 4u32, |n| *n <= 8)?,
        gold_buffers: get("PSVI_RENDER_PASS_BUFFERS")
            .filter(|s| !s.is_empty())
            .or_else(|| get("PSVI_RENDER_GOLD_BUFFERS").filter(|s| !s.is_empty()))
            .map(std::path::PathBuf::from),
        started: std::time::Instant::now(),
    })))
}

/// Kernel-log lines that mean GPU trouble (GPU rule 6): in the last two minutes, or, when the
/// run script took the GPU lock and exported `PSVI_GPU_LOCK_SINCE` (Unix seconds), only since
/// then: a reset older than our own lock acquisition came from an earlier holder (the script
/// records it) and must not block this run forever. Empty when the log cannot be read (the run
/// scripts check it too).
pub fn kernel_gpu_trouble() -> Vec<String> {
    let since = std::env::var("PSVI_GPU_LOCK_SINCE")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or_else(|| "-2 min".to_string(), |t| format!("@{t}"));
    let Ok(o) = std::process::Command::new("journalctl")
        .args(["-k", "--since", since.as_str(), "--no-pager"])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter(|l| {
            let l = l.to_ascii_lowercase();
            (l.contains("ring ") && l.contains("timeout")) || l.contains("gpu reset") || l.contains("wedged")
        })
        .map(str::to_string)
        .collect()
}

/// Checks every precondition of live rendering; `Err` lists all that fail.
pub fn preflight(cfg: &RenderConfig) -> Result<(), Vec<String>> {
    let mut missing: Vec<String> = Vec::new();
    if std::env::var(psvi_vk_allow_env()).ok().as_deref() != Some("1") {
        missing.push(format!("{}=1 (real GPU) is not set", psvi_vk_allow_env()));
    }
    if !cfg.store.is_dir() && !cfg.store.is_file() {
        missing.push(format!(
            "PSVI_SHADER_STORE {} is neither a directory nor a .shaders file",
            cfg.store.display()
        ));
    } else {
        // Several stores side by side (variants, other titles): the lookup's error lists them.
        #[cfg(feature = "render")]
        if let Err(e) = psvi_shader::files::locate_store(&cfg.store) {
            missing.push(e.to_string());
        }
    }
    if let Err(e) = std::fs::create_dir_all(&cfg.out) {
        missing.push(format!("PSVI_RENDER_OUT {}: {e}", cfg.out.display()));
    }
    if !cfg!(feature = "render") {
        missing.push("this library was built without the `render` feature".into());
    }
    #[cfg(feature = "render")]
    if !psvi_shader::available() {
        missing.push("the translator library is the stub (build with KYTY_SHADER_LIB_DIR)".into());
    }
    let k = kernel_gpu_trouble();
    if !k.is_empty() {
        missing.push(format!("kernel log reports GPU trouble: {}", k.join(" / ")));
    }
    missing.extend(MISSING.iter().map(|s| (*s).to_string()));
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

fn psvi_vk_allow_env() -> &'static str {
    "PSVI_ALLOW_REAL_GPU"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(kv: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| kv.iter().find(|(a, _)| *a == k).map(|(_, v)| (*v).to_string())
    }

    #[test]
    fn off_by_default_and_strict_values() {
        assert_eq!(parse(env(&[])), Ok(RenderSwitch::Off));
        assert_eq!(parse(env(&[("PSVI_RENDER", "0")])), Ok(RenderSwitch::Off));
        assert!(parse(env(&[("PSVI_RENDER", "yes")])).is_err());
        assert!(parse(env(&[("PSVI_RENDER", "1")])).is_err(), "needs the store");
        assert!(
            parse(env(&[
                ("PSVI_RENDER", "1"),
                ("PSVI_SHADER_STORE", "/x"),
                ("PSVI_RENDER_GPU_DEPENDENT", "render")
            ]))
            .is_err(),
            "GPU-dependent ops are refused or deferred live, never rendered as resolved"
        );
        assert!(
            parse(env(&[("PSVI_RENDER", "1"), ("PSVI_SHADER_STORE", "/x")])).is_err(),
            "needs the output directory"
        );
        let on = parse(env(&[
            ("PSVI_RENDER", "1"),
            ("PSVI_SHADER_STORE", "/x"),
            ("PSVI_RENDER_OUT", "/o"),
        ]))
        .unwrap();
        let RenderSwitch::On(c) = on else { panic!() };
        assert_eq!((c.unit_ops, c.store.to_str(), c.out.to_str()), (64, Some("/x"), Some("/o")));
        assert_eq!((c.resolve_threads, c.shot_seconds(), c.validation), (4, 10.0, false));
        assert!(!c.defer);
        let RenderSwitch::On(d) = parse(env(&[
            ("PSVI_RENDER", "1"),
            ("PSVI_SHADER_STORE", "/x"),
            ("PSVI_RENDER_OUT", "/o"),
            ("PSVI_RENDER_GPU_DEPENDENT", "defer"),
        ]))
        .unwrap() else {
            panic!()
        };
        assert!(d.defer);
        // Pipeline waits: producers by default, the former boolean spellings kept.
        assert_eq!((c.pipeline_wait, c.pipeline_wait_op_ms, c.pipeline_wait_frame_ms), (PipelineWait::Producers, 5000, 10000));
        let base = [("PSVI_RENDER", "1"), ("PSVI_SHADER_STORE", "/x"), ("PSVI_RENDER_OUT", "/o")];
        let wait = |v: &'static str| {
            let mut kv = base.to_vec();
            kv.push(("PSVI_RENDER_PIPELINE_WAIT", v));
            match parse(env(&kv)) {
                Ok(RenderSwitch::On(c)) => Some(c.pipeline_wait),
                _ => None,
            }
        };
        assert_eq!(wait("1"), Some(PipelineWait::All));
        assert_eq!(wait("all"), Some(PipelineWait::All));
        assert_eq!(wait("0"), Some(PipelineWait::Off));
        assert_eq!(wait("off"), Some(PipelineWait::Off));
        assert_eq!(wait("producers"), Some(PipelineWait::Producers));
        assert_eq!(wait("yes"), None);
        let mut kv = base.to_vec();
        kv.extend([("PSVI_RENDER_PIPELINE_WAIT_MS", "0"), ("PSVI_RENDER_PIPELINE_WAIT_FRAME_MS", "250")]);
        let RenderSwitch::On(b) = parse(env(&kv)).unwrap() else { panic!() };
        assert_eq!((b.pipeline_wait_op_ms, b.pipeline_wait_frame_ms), (0, 250));
        assert!(
            parse(env(&[
                ("PSVI_RENDER", "1"),
                ("PSVI_SHADER_STORE", "/x"),
                ("PSVI_RENDER_OUT", "/o"),
                ("PSVI_RENDER_RESOLVE_THREADS", "0"),
            ]))
            .is_err()
        );
    }

    #[test]
    fn preflight_lists_what_is_missing() {
        // An output directory below a regular file cannot be created on any system (a path
        // under /proc can be created on Windows, where it is just D:\proc).
        let file = std::env::temp_dir().join(format!("psvi-preflight-{}", std::process::id()));
        std::fs::write(&file, b"").unwrap();
        let out = file.join("out");
        let RenderSwitch::On(mut c) = parse(env(&[
            ("PSVI_RENDER", "1"),
            ("PSVI_SHADER_STORE", "/nonexistent"),
            ("PSVI_RENDER_OUT", out.to_str().unwrap()),
        ]))
        .unwrap() else {
            panic!()
        };
        c.unit_ops = 1;
        let e = preflight(&c).unwrap_err();
        assert!(e.iter().any(|l| l.contains("PSVI_SHADER_STORE")));
        let _ = std::fs::remove_file(&file);
        assert!(e.iter().any(|l| l.contains("PSVI_RENDER_OUT")));
    }
}
