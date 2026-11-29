//! The backend context: queued intake events, the stage pipeline (intake -> scan), accumulated
//! results.

use crate::stage::{Stage, StageCx};
use crate::stages::{IntakeStage, ScanStage, ScanStageConfig, SegmentSummary};
use crate::{BACKEND_NAME, Error};
use psvi_host::{IntakeEvent, MemoryTimeline};
use psvi_ir::{RegRef, RegSpace};
use psvi_scan::verify::{OracleDump, VerifyReport};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

/// Backend configuration (JSON over the C interface; every field optional).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Include per-segment records in the results (counters are always included).
    pub segments: bool,
    /// Scan switches (production defaults: verification outputs off, see [`ScanStageConfig`]).
    pub scan: ScanStageConfig,
    /// A KytyPS5 oracle dump directory (PSVIORACLE format v1): compare the scan with it as it
    /// runs. Only paths given by the caller; nothing is looked up.
    pub verify_oracle: Option<String>,
}

impl Config {
    pub fn from_json(b: &[u8]) -> Result<Self, Error> {
        if b.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::default());
        }
        serde_json::from_slice(b).map_err(|e| Error::Config(e.to_string()))
    }
}

/// Wall time of one stage (not deterministic).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StageTime {
    pub name: String,
    pub calls: u64,
    pub items: u64,
    pub wall_ns: u64,
}

/// The self-containment report (ARCHITECTURE §12): could segments be scanned independently?
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfContainment {
    /// Whether the check ran (`scan.self_containment`).
    pub checked: bool,
    pub segments: u64,
    /// Segments with at least one draw or dispatch.
    pub segments_with_ops: u64,
    /// Segments with ops whose consumed registers were all written inside the segment (or
    /// never written before).
    pub self_contained: u64,
    /// Registers read before written, summed over segments.
    pub reads_before_write: u64,
    /// The registers most often read before written: ("cx:0x1234", segments), up to 16.
    pub top_registers: Vec<(String, u64)>,
}

/// Verification against an oracle dump (plain data for the results JSON).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyResult {
    pub oracle: String,
    pub oracle_ops: u64,
    pub oracle_boundaries: u64,
    pub ops_compared: u64,
    pub op_mismatches: u64,
    pub oracle_ops_unmatched: u64,
    pub boundaries_compared: u64,
    pub boundary_mismatches: u64,
    pub segments_without_record: u64,
    /// Oracle queue -> scan queue.
    pub queue_map: Vec<(u32, u32)>,
    pub ok: bool,
    /// Readable report (summary line, first op and first boundary mismatch with register diff).
    pub report: String,
}

impl VerifyResult {
    fn of(path: &str, oracle_ops: u64, oracle_boundaries: u64, r: &VerifyReport) -> Self {
        Self {
            oracle: path.to_string(),
            oracle_ops,
            oracle_boundaries,
            ops_compared: r.ops_compared,
            op_mismatches: r.op_mismatches,
            oracle_ops_unmatched: r.oracle_ops_unmatched,
            boundaries_compared: r.segments_compared,
            boundary_mismatches: r.segment_mismatches,
            segments_without_record: r.segments_without_record,
            queue_map: r.queue_map.clone(),
            ok: r.ok(),
            report: r.render(),
        }
    }
}

/// What `psvi_backend_results` returns (as JSON).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Results {
    pub backend: String,
    /// Deterministic counters: the scan's (`psvi_scan::C` names, packet kinds, unsupported
    /// reasons) plus `intake.*`.
    pub counters: BTreeMap<String, u64>,
    pub stages: Vec<StageTime>,
    /// Scan wall time per draw / dispatch (not deterministic).
    pub scan_ns_per_op: f64,
    pub self_containment: SelfContainment,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<SegmentSummary>,
    /// Hex xxh3 over the counters and every segment's identity, end, op counts and register
    /// hashes: equal digests = equal deterministic output.
    pub digest: String,
}

/// The stages, in order.
struct Pipeline {
    intake: IntakeStage,
    scan: ScanStage,
}

/// Intake counters kept by the backend.
#[derive(Clone, Debug, Default)]
struct IntakeCounters {
    received: u64,
    walks: u64,
    flips: u64,
    suspend_points: u64,
    shaders: u64,
    invalid: u64,
    orphan_releases: u64,
}

/// A backend context. Everything the backend knows lives here.
pub struct Backend<'h> {
    memory: Box<dyn MemoryTimeline + 'h>,
    config: Config,
    oracle_sizes: (u64, u64),
    pending: VecDeque<IntakeEvent>,
    pipeline: Pipeline,
    intake: IntakeCounters,
    digest: xxhash_rust::xxh3::Xxh3,
    stages: Vec<StageTime>,
    segments: Vec<SegmentSummary>,
    rbw: BTreeMap<RegRef, u64>,
    sc: SelfContainment,
    verify: Option<VerifyReport>,
    /// Full scan outputs (with `scan.full_outputs`), for hosts that run later stages.
    outputs: Vec<psvi_ir::SegmentOutput>,
}

fn timed<S: Stage>(
    times: &mut Vec<StageTime>,
    stage: &mut S,
    cx: &StageCx<'_>,
    input: S::Input,
) -> Result<S::Output, Error> {
    let items = stage.items(&input);
    let t = Instant::now();
    let out = stage.run(cx, input);
    let ns = t.elapsed().as_nanos() as u64;
    let name = stage.name();
    match times.iter_mut().find(|s| s.name == name) {
        Some(s) => {
            s.calls += 1;
            s.items += items;
            s.wall_ns += ns;
        }
        None => times.push(StageTime {
            name: name.to_string(),
            calls: 1,
            items,
            wall_ns: ns,
        }),
    }
    out
}

fn reg_name(r: &RegRef) -> String {
    let s = match r.space {
        RegSpace::Context => "cx",
        RegSpace::Sh => "sh",
        RegSpace::Uconfig => "uc",
    };
    format!("{s}:{:#06x}", r.offset)
}

impl<'h> Backend<'h> {
    /// A context over `memory`. Fails only when the configured oracle dump cannot be read.
    pub fn try_new(memory: Box<dyn MemoryTimeline + 'h>, config: Config) -> Result<Self, Error> {
        let oracle = match &config.verify_oracle {
            Some(p) => Some(
                OracleDump::open(p).map_err(|e| Error::Config(format!("oracle dump {p}: {e}")))?,
            ),
            None => None,
        };
        let oracle_sizes = oracle
            .as_ref()
            .map_or((0, 0), |o| (o.ops.len() as u64, o.segments.len() as u64));
        let pipeline = Pipeline {
            intake: IntakeStage,
            scan: ScanStage::new(config.scan.clone(), oracle),
        };
        Ok(Self {
            memory,
            sc: SelfContainment {
                checked: config.scan.self_containment,
                ..Default::default()
            },
            config,
            oracle_sizes,
            pending: VecDeque::new(),
            pipeline,
            intake: IntakeCounters::default(),
            digest: xxhash_rust::xxh3::Xxh3::new(),
            stages: Vec::new(),
            segments: Vec::new(),
            rbw: BTreeMap::new(),
            verify: None,
            outputs: Vec::new(),
        })
    }

    /// A context without an oracle (infallible).
    pub fn new(memory: Box<dyn MemoryTimeline + 'h>, mut config: Config) -> Self {
        config.verify_oracle = None;
        match Self::try_new(memory, config) {
            Ok(b) => b,
            Err(_) => unreachable!("no oracle to open"),
        }
    }

    pub fn feed(&mut self, events: impl IntoIterator<Item = IntakeEvent>) {
        self.pending.extend(events);
    }

    /// Feeds events encoded as by [`IntakeEvent::encode_all`].
    pub fn feed_bytes(&mut self, b: &[u8]) -> Result<(), Error> {
        let ev = IntakeEvent::decode_all(b)
            .ok_or_else(|| Error::Events("length is not a multiple of the event size".into()))?;
        self.feed(ev);
        Ok(())
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Processes up to `max` queued events through the pipeline; returns how many.
    pub fn step(&mut self, max: usize) -> Result<usize, Error> {
        let n = max.min(self.pending.len());
        if n == 0 {
            return Ok(0);
        }
        let batch: Vec<IntakeEvent> = self.pending.drain(..n).collect();
        let cx = StageCx {
            memory: &*self.memory,
        };
        let intake = timed(&mut self.stages, &mut self.pipeline.intake, &cx, batch)?;
        let c = &mut self.intake;
        c.received += intake.received;
        c.walks += intake.walks;
        c.flips += intake.flips;
        c.suspend_points += intake.suspend_points;
        c.shaders += intake.shaders;
        c.invalid += intake.invalid;
        c.orphan_releases += intake.orphan_releases;
        let scan = timed(
            &mut self.stages,
            &mut self.pipeline.scan,
            &cx,
            intake.events,
        )?;
        if self.config.scan.full_outputs {
            self.outputs.extend(scan.outputs);
        }
        for s in scan.segments {
            let h = &mut self.digest;
            for v in [
                u64::from(s.seq),
                s.event_seq,
                u64::from(s.queue),
                s.addr,
                u64::from(s.packets),
                u64::from(s.ops),
                u64::from(s.draws),
                u64::from(s.dispatches),
                s.reg_hashes.cx,
                s.reg_hashes.sh,
                s.reg_hashes.uc,
                s.reg_hashes.written,
                s.read_before_write.len() as u64,
            ] {
                h.update(&v.to_le_bytes());
            }
            h.update(format!("{:?}", s.end).as_bytes());
            let sc = &mut self.sc;
            sc.segments += 1;
            if s.draws + s.dispatches > 0 {
                sc.segments_with_ops += 1;
                sc.self_contained += u64::from(s.read_before_write.is_empty());
            }
            sc.reads_before_write += s.read_before_write.len() as u64;
            for r in &s.read_before_write {
                *self.rbw.entry(*r).or_default() += 1;
            }
            if self.config.segments {
                self.segments.push(s);
            }
        }
        if self.pipeline.scan.verifying() {
            self.verify = self.pipeline.scan.verify_report(&cx)?;
        }
        Ok(n)
    }

    /// Processes every queued event.
    pub fn run(&mut self) -> Result<usize, Error> {
        self.step(usize::MAX)
    }

    fn counters(&self) -> BTreeMap<String, u64> {
        let mut m: BTreeMap<String, u64> = self
            .pipeline
            .scan
            .scanner()
            .counters()
            .entries()
            .into_iter()
            .collect();
        let c = &self.intake;
        for (k, v) in [
            ("intake.received", c.received),
            ("intake.walks", c.walks),
            ("intake.flips", c.flips),
            ("intake.suspend_points", c.suspend_points),
            ("intake.shaders", c.shaders),
            ("intake.invalid", c.invalid),
            ("intake.orphan_releases", c.orphan_releases),
        ] {
            m.insert(k.to_string(), v);
        }
        m
    }

    /// The results so far.
    pub fn results(&self) -> Results {
        let counters = self.counters();
        let digest = {
            let mut h = self.digest.clone();
            h.update(&serde_json::to_vec(&counters).unwrap_or_default());
            format!("{:016x}", h.digest())
        };
        let ops = counters.get("ops.draw").copied().unwrap_or(0)
            + counters.get("ops.dispatch").copied().unwrap_or(0);
        let scan_ns = self
            .stages
            .iter()
            .find(|s| s.name == "scan")
            .map_or(0, |s| s.wall_ns);
        let mut sc = self.sc.clone();
        let mut top: Vec<(&RegRef, &u64)> = self.rbw.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        sc.top_registers = top
            .into_iter()
            .take(16)
            .map(|(r, n)| (reg_name(r), *n))
            .collect();
        Results {
            backend: BACKEND_NAME.to_string(),
            counters,
            stages: self.stages.clone(),
            scan_ns_per_op: if ops == 0 {
                0.0
            } else {
                scan_ns as f64 / ops as f64
            },
            self_containment: sc,
            verify: self.verify.as_ref().map(|r| {
                VerifyResult::of(
                    self.config.verify_oracle.as_deref().unwrap_or(""),
                    self.oracle_sizes.0,
                    self.oracle_sizes.1,
                    r,
                )
            }),
            segments: self.segments.clone(),
            digest,
        }
    }

    /// The scan stage's counters (cheap: no copy; for hosts that react per event).
    pub fn scan_counters(&self) -> &psvi_scan::Counters {
        self.pipeline.scan.scanner().counters()
    }

    /// Takes the per-segment records collected so far (with `segments` in the config), so a
    /// long-running host can consume them incrementally instead of letting them accumulate.
    pub fn take_segments(&mut self) -> Vec<SegmentSummary> {
        std::mem::take(&mut self.segments)
    }

    /// Takes the full scan outputs collected so far (only with `scan.full_outputs` in the
    /// config), in publish order: the input of resolve and complete on a live host.
    pub fn take_outputs(&mut self) -> Vec<psvi_ir::SegmentOutput> {
        std::mem::take(&mut self.outputs)
    }

    /// Clears results and stage state; keeps the configuration (and re-reads the oracle).
    pub fn reset(&mut self) -> Result<(), Error> {
        let memory = std::mem::replace(
            &mut self.memory,
            Box::new(psvi_host::FlatGuestMemory::default()),
        );
        *self = Self::try_new(memory, self.config.clone())?;
        Ok(())
    }
}
