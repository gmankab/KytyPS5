//! The replay server's state and request handling (transport-independent).

use crate::backend_lib::{BackendLib, HostMemory};
use crate::perf::{InstructionCounter, Sample, measure};
use crate::stats;
use crate::{Error, Result};
use psvi_host::{IntakeEvent, intake_event};
use psvi_trace::Trace;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A client request (one JSON object per line).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "kebab-case")]
pub enum Request {
    /// Map a trace and keep it.
    Load {
        trace: PathBuf,
    },
    /// Scan-level replay of frames `[a, b)`, `repeat` times, with a fresh backend context each
    /// time.
    Run {
        trace: PathBuf,
        #[serde(default)]
        frames: Option<(usize, usize)>,
        #[serde(default = "one")]
        repeat: u32,
        /// Backend library (default: the server's).
        #[serde(default)]
        backend: Option<PathBuf>,
        /// Ask the backend for per-segment records.
        #[serde(default)]
        segments: bool,
        /// Write the pages the backend missed (one address per line) here.
        #[serde(default)]
        misses_out: Option<PathBuf>,
        /// Compare the scan with this KytyPS5 oracle dump directory as it runs.
        #[serde(default)]
        verify_oracle: Option<PathBuf>,
        /// Extra backend configuration (merged into the backend's JSON config).
        #[serde(default)]
        config: Option<Value>,
        /// Busy threads pinned to the SMT siblings of the replay thread (live-like CPI).
        #[serde(default)]
        load: u32,
    },
    /// `run` with `verify_oracle` (one pass over the whole trace unless `frames` is given).
    Verify {
        trace: PathBuf,
        oracle: PathBuf,
        #[serde(default)]
        frames: Option<(usize, usize)>,
        #[serde(default = "one")]
        repeat: u32,
        #[serde(default)]
        backend: Option<PathBuf>,
        #[serde(default)]
        config: Option<Value>,
        #[serde(default)]
        load: u32,
    },
    /// A/B of two backend builds on one trace, in ABBA order.
    Ab {
        trace: PathBuf,
        a: PathBuf,
        b: PathBuf,
        #[serde(default)]
        frames: Option<(usize, usize)>,
        #[serde(default = "ten")]
        rounds: u32,
    },
    Status,
    Shutdown,
}

fn one() -> u32 {
    1
}
fn ten() -> u32 {
    10
}

/// Server state: mapped traces and loaded backend libraries, kept warm between requests.
pub struct Server {
    traces: BTreeMap<PathBuf, Trace>,
    libs: BTreeMap<PathBuf, BackendLib>,
    default_backend: Option<PathBuf>,
    temp_dir: PathBuf,
    next_lib_id: u64,
    counter: Option<InstructionCounter>,
    started: Instant,
    requests: u64,
    /// Keep loaded backend copies on disk while loaded (for `perf` symbol resolution).
    pub keep_lib_copies: bool,
}

fn key(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// One backend run over a frame range.
struct RunOut {
    frames: Vec<FrameRow>,
    total: Sample,
    results: Value,
    misses: Vec<u64>,
}

#[derive(Clone, Debug, Serialize)]
struct FrameRow {
    frame: usize,
    events: usize,
    wall_ms: f64,
    cpu_ms: Option<f64>,
    instructions: Option<u64>,
    stages_ms: BTreeMap<String, f64>,
}

fn stage_ns(results: &Value) -> BTreeMap<String, u64> {
    results["stages"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| Some((s["name"].as_str()?.to_string(), s["wall_ns"].as_u64()?)))
                .collect()
        })
        .unwrap_or_default()
}

impl Server {
    pub fn new(default_backend: Option<PathBuf>, temp_dir: PathBuf) -> Self {
        Self {
            traces: BTreeMap::new(),
            libs: BTreeMap::new(),
            default_backend,
            temp_dir,
            next_lib_id: 0,
            counter: InstructionCounter::new(),
            started: Instant::now(),
            requests: 0,
            keep_lib_copies: false,
        }
    }

    /// Maps a trace (no-op if already mapped). Returns its key and the open time in ms.
    pub fn load_trace(&mut self, path: &Path) -> Result<(PathBuf, f64)> {
        let k = key(path);
        if self.traces.contains_key(&k) {
            return Ok((k, 0.0));
        }
        let t = Instant::now();
        let trace = Trace::open(&k).map_err(|e| Error::Trace(e.to_string()))?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.traces.insert(k.clone(), trace);
        Ok((k, ms))
    }

    /// Loads (or refreshes) a backend library. Returns (key, reloaded).
    pub fn load_backend(&mut self, path: &Path) -> Result<(PathBuf, bool)> {
        let k = key(path);
        if let Some(lib) = self.libs.get_mut(&k) {
            let reloaded = lib.refresh()?;
            return Ok((k, reloaded));
        }
        self.next_lib_id += 1;
        let lib =
            BackendLib::open_with(&k, &self.temp_dir, self.next_lib_id, self.keep_lib_copies)?;
        self.libs.insert(k.clone(), lib);
        Ok((k, true))
    }

    fn backend_path(&self, p: Option<&PathBuf>) -> Result<PathBuf> {
        p.or(self.default_backend.as_ref()).cloned().ok_or_else(|| {
            Error::Usage("no backend library given (server --backend or request backend)".into())
        })
    }

    fn frame_range(trace: &Trace, frames: Option<(usize, usize)>) -> Result<(usize, usize)> {
        let n = trace.frames().len();
        let (a, b) = frames.unwrap_or((0, n));
        if a >= b || b > n {
            return Err(Error::Usage(format!("frames {a}..{b} not in 0..{n}")));
        }
        Ok((a, b))
    }

    fn encode_frame(trace: &Trace, f: usize) -> (Vec<u8>, usize) {
        let fr = trace.frames()[f];
        let ev: Vec<IntakeEvent> = (fr.first_seq..fr.end_seq)
            .filter_map(|s| trace.event(s))
            .map(|e| intake_event(&e))
            .collect();
        (IntakeEvent::encode_all(&ev), ev.len())
    }

    /// One backend context over frames `[a, b)`; per-frame measurements when `per_frame`.
    fn run_once(
        lib: &BackendLib,
        trace: &Trace,
        frames: &[(usize, Vec<u8>, usize)],
        config: &[u8],
        counter: &mut Option<InstructionCounter>,
    ) -> Result<RunOut> {
        let host = HostMemory::new(trace);
        let mut inst = lib.instance(&host, config)?;
        let mut rows = Vec::new();
        let mut total = Sample {
            wall_ns: 0,
            cpu_ns: Some(0),
            instructions: Some(0),
            cycles: Some(0),
        };
        let mut prev_stages: BTreeMap<String, u64> = BTreeMap::new();
        let mut results = Value::Null;
        for (f, bytes, n) in frames {
            inst.feed(bytes)?;
            let (r, s) = measure(counter.as_mut(), || inst.run());
            r?;
            results = serde_json::from_slice(&inst.results()?)
                .map_err(|e| Error::Backend(format!("results: {e}")))?;
            let st = stage_ns(&results);
            let stages_ms = st
                .iter()
                .map(|(k, v)| (k.clone(), ms(v - prev_stages.get(k).copied().unwrap_or(0))))
                .collect();
            prev_stages = st;
            total.wall_ns += s.wall_ns;
            total.cpu_ns = total.cpu_ns.zip(s.cpu_ns).map(|(a, b)| a + b);
            total.instructions = total.instructions.zip(s.instructions).map(|(a, b)| a + b);
            total.cycles = total.cycles.zip(s.cycles).map(|(a, b)| a + b);
            rows.push(FrameRow {
                frame: *f,
                events: *n,
                wall_ms: ms(s.wall_ns),
                cpu_ms: s.cpu_ns.map(ms),
                instructions: s.instructions,
                stages_ms,
            });
        }
        drop(inst);
        Ok(RunOut {
            frames: rows,
            total,
            results,
            misses: host.take_misses().into_iter().collect(),
        })
    }

    pub fn handle(&mut self, req: Request) -> Result<Value> {
        self.requests += 1;
        match req {
            Request::Load { trace } => {
                let (k, ms) = self.load_trace(&trace)?;
                let t = &self.traces[&k];
                Ok(json!({
                    "trace": k, "open_ms": ms, "events": t.num_events(), "pages": t.num_pages(),
                    "deltas": t.num_deltas(), "frames": t.frames().len(), "bytes": t.file_bytes(),
                }))
            }
            Request::Status => Ok(json!({
                "uptime_s": self.started.elapsed().as_secs_f64(),
                "requests": self.requests,
                "traces": self.traces.keys().collect::<Vec<_>>(),
                "backends": self.libs.iter().map(|(k, l)| json!({"path": k, "generation": l.generation()})).collect::<Vec<_>>(),
                "instruction_counter": self.counter.is_some(),
            })),
            Request::Shutdown => Ok(json!({"shutdown": true})),
            Request::Verify {
                trace,
                oracle,
                frames,
                repeat,
                backend,
                config,
                load,
            } => self.handle(Request::Run {
                trace,
                frames,
                repeat,
                backend,
                segments: false,
                misses_out: None,
                verify_oracle: Some(oracle),
                config,
                load,
            }),
            Request::Run {
                trace,
                frames,
                repeat,
                backend,
                segments,
                misses_out,
                verify_oracle,
                config: extra,
                load,
            } => {
                let t_req = Instant::now();
                let bpath = self.backend_path(backend.as_ref())?;
                let (bk, reloaded) = self.load_backend(&bpath)?;
                let (tk, open_ms) = self.load_trace(&trace)?;
                let (lib, tr) = (&self.libs[&bk], &self.traces[&tk]);
                let (a, b) = Self::frame_range(tr, frames)?;
                let enc: Vec<(usize, Vec<u8>, usize)> = (a..b)
                    .map(|f| {
                        let (bytes, n) = Self::encode_frame(tr, f);
                        (f, bytes, n)
                    })
                    .collect();
                let mut cfg = json!({ "segments": segments });
                if let Some(o) = &verify_oracle {
                    cfg["verify_oracle"] = json!(key(o));
                }
                if let Some(Value::Object(m)) = extra {
                    for (k, v) in m {
                        cfg[k] = v;
                    }
                }
                let config = serde_json::to_vec(&cfg).unwrap_or_default();
                let mut runs = Vec::new();
                let background = crate::load::Load::start(load);
                for _ in 0..repeat.max(1) {
                    runs.push(Self::run_once(lib, tr, &enc, &config, &mut self.counter)?);
                }
                let load_info = background.info.clone();
                let load_work = background.work();
                drop(background);
                let digests: Vec<&str> = runs
                    .iter()
                    .map(|r| r.results["digest"].as_str().unwrap_or(""))
                    .collect();
                let deterministic = digests.windows(2).all(|w| w[0] == w[1]);
                let last = runs.last().ok_or_else(|| Error::Backend("no run".into()))?;
                let mut misses_written = None;
                if let Some(p) = misses_out {
                    let text: String = last.misses.iter().map(|m| format!("{m:#x}\n")).collect();
                    std::fs::write(&p, text).map_err(|e| Error::Io(p.clone(), e))?;
                    misses_written = Some(p);
                }
                let walls: Vec<f64> = runs.iter().map(|r| ms(r.total.wall_ns)).collect();
                let cpus: Vec<f64> = runs.iter().filter_map(|r| r.total.cpu_ns.map(ms)).collect();
                let instr: Vec<f64> = runs
                    .iter()
                    .filter_map(|r| r.total.instructions.map(|i| i as f64))
                    .collect();
                let cycles: Vec<f64> = runs
                    .iter()
                    .filter_map(|r| r.total.cycles.map(|i| i as f64))
                    .collect();
                let c = &last.results["counters"];
                let ops =
                    c["ops.draw"].as_u64().unwrap_or(0) + c["ops.dispatch"].as_u64().unwrap_or(0);
                let per_op = |v: &[f64]| {
                    if ops == 0 || v.is_empty() {
                        Value::Null
                    } else {
                        json!(stats::median(v) / ops as f64)
                    }
                };
                let per_frame: Vec<Value> = (0..enc.len())
                    .map(|i| {
                        let w: Vec<f64> = runs.iter().map(|r| r.frames[i].wall_ms).collect();
                        let mut stage_med: BTreeMap<String, f64> = BTreeMap::new();
                        for k in runs[0].frames[i].stages_ms.keys() {
                            let v: Vec<f64> = runs.iter().filter_map(|r| r.frames[i].stages_ms.get(k).copied()).collect();
                            stage_med.insert(k.clone(), stats::median(&v));
                        }
                        json!({
                            "frame": enc[i].0, "events": enc[i].2, "wall_ms": stats::summary(&w),
                            "cpu_ms_median": stats::median(&runs.iter().filter_map(|r| r.frames[i].cpu_ms).collect::<Vec<_>>()),
                            "instructions_median": stats::median(&runs.iter().filter_map(|r| r.frames[i].instructions.map(|x| x as f64)).collect::<Vec<_>>()),
                            "stages_ms_median": stage_med,
                        })
                    })
                    .collect();
                Ok(json!({
                    "backend": { "path": bk, "name": last.results["backend"], "generation": lib.generation(),
                                 "reloaded": reloaded, "load_ms": if reloaded { lib.last_load_time.as_secs_f64() * 1e3 } else { 0.0 } },
                    "trace": { "path": tk, "open_ms": open_ms },
                    "frames": [a, b],
                    "repeat": runs.len(),
                    "wall_ms": stats::summary(&walls),
                    "cpu_ms": stats::summary(&cpus),
                    "instructions": stats::summary(&instr),
                    "cycles": stats::summary(&cycles),
                    "ops": ops,
                    "instructions_per_op": per_op(&instr),
                    "cycles_per_op": per_op(&cycles),
                    "load": { "threads": load_info.threads, "replay_cpu": load_info.replay_cpu,
                              "sibling_cpus": load_info.sibling_cpus, "pinned": load_info.pinned,
                              "note": load_info.note, "work_units": load_work },
                    "per_frame": per_frame,
                    "counters": last.results["counters"],
                    "digest": last.results["digest"],
                    "deterministic_across_repeats": deterministic,
                    "segments": if segments { last.results["segments"].clone() } else { Value::Null },
                    "scan_ns_per_op": last.results["scan_ns_per_op"],
                    "self_containment": last.results["self_containment"],
                    "verify": last.results.get("verify").cloned().unwrap_or(Value::Null),
                    "misses": last.misses.len(),
                    "misses_written": misses_written,
                    "request_ms": t_req.elapsed().as_secs_f64() * 1e3,
                }))
            }
            Request::Ab {
                trace,
                a,
                b,
                frames,
                rounds,
            } => {
                let t_req = Instant::now();
                let (ka, ra) = self.load_backend(&a)?;
                let (kb, rb) = self.load_backend(&b)?;
                if ka == kb {
                    return Err(Error::Usage("A and B are the same library file".into()));
                }
                let (tk, _) = self.load_trace(&trace)?;
                let tr = &self.traces[&tk];
                let (fa, fb) = Self::frame_range(tr, frames)?;
                let enc: Vec<(usize, Vec<u8>, usize)> = (fa..fb)
                    .map(|f| {
                        let (bytes, n) = Self::encode_frame(tr, f);
                        (f, bytes, n)
                    })
                    .collect();
                let mut arms: [Vec<Sample>; 2] = [Vec::new(), Vec::new()];
                let mut digests: [Option<String>; 2] = [None, None];
                let mut names: [Value; 2] = [Value::Null, Value::Null];
                let order = [0usize, 1, 1, 0];
                for _ in 0..rounds.max(1) {
                    for &arm in &order {
                        let lib = &self.libs[if arm == 0 { &ka } else { &kb }];
                        let r = Self::run_once(lib, tr, &enc, b"{}", &mut self.counter)?;
                        let d = r.results["digest"].as_str().unwrap_or("").to_string();
                        if digests[arm].as_ref().is_some_and(|x| *x != d) {
                            return Err(Error::Backend(format!("arm {arm} is not deterministic")));
                        }
                        digests[arm] = Some(d);
                        names[arm] = r.results["backend"].clone();
                        arms[arm].push(r.total);
                    }
                }
                let wall = |i: usize| arms[i].iter().map(|s| ms(s.wall_ns)).collect::<Vec<_>>();
                let cpu = |i: usize| {
                    arms[i]
                        .iter()
                        .filter_map(|s| s.cpu_ns.map(ms))
                        .collect::<Vec<_>>()
                };
                let ins = |i: usize| {
                    arms[i]
                        .iter()
                        .filter_map(|s| s.instructions.map(|x| x as f64))
                        .collect::<Vec<_>>()
                };
                let instr_cmp = if ins(0).is_empty() {
                    Value::Null
                } else {
                    json!(stats::compare(&ins(0), &ins(1)))
                };
                Ok(json!({
                    "a": { "path": ka, "name": names[0], "reloaded": ra, "digest": digests[0] },
                    "b": { "path": kb, "name": names[1], "reloaded": rb, "digest": digests[1] },
                    "frames": [fa, fb],
                    "rounds": rounds.max(1),
                    "order": "ABBA",
                    "outputs_identical": digests[0] == digests[1],
                    "wall_ms": stats::compare(&wall(0), &wall(1)),
                    "cpu_ms": stats::compare(&cpu(0), &cpu(1)),
                    "instructions": instr_cmp,
                    "request_ms": t_req.elapsed().as_secs_f64() * 1e3,
                }))
            }
        }
    }

    /// Handles one JSON request line; returns the JSON response and whether to shut down.
    pub fn handle_line(&mut self, line: &str) -> (Value, bool) {
        match serde_json::from_str::<Request>(line) {
            Err(e) => (
                json!({"ok": false, "error": format!("bad request: {e}")}),
                false,
            ),
            Ok(req) => {
                let shutdown = matches!(req, Request::Shutdown);
                match self.handle(req) {
                    Ok(v) => (json!({"ok": true, "result": v}), shutdown),
                    Err(e) => (json!({"ok": false, "error": e.to_string()}), false),
                }
            }
        }
    }
}
