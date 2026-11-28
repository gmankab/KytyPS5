//! The backend context: queued intake events, the stage pipeline, accumulated results.

use crate::stage::{Stage, StageCx};
use crate::stages::{Event, IntakeStage, SegmentStats, WalkStatsStage};
use crate::{BACKEND_NAME, Error};
use psvi_host::{IntakeEvent, MemoryTimeline};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

/// Backend configuration (JSON over the C interface; every field optional).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Include per-segment records in the results (counters are always included).
    pub segments: bool,
}

impl Config {
    pub fn from_json(b: &[u8]) -> Result<Self, Error> {
        if b.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::default());
        }
        serde_json::from_slice(b).map_err(|e| Error::Config(e.to_string()))
    }
}

/// Deterministic counters (same trace + same backend -> same values).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    pub events: u64,
    pub walk_jobs: u64,
    pub packets: u64,
    pub dwords: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub reg_writes: u64,
    pub table_faults: u64,
    pub walks_not_ending_at_rewind: u64,
    pub flips: u64,
    pub suspend_points: u64,
    pub shaders: u64,
    pub unknown_ranges: u64,
    /// xxh3 over every segment's (seq, packets, draws, dispatches, end, register hash).
    pub segment_digest: u64,
}

/// Wall time of one stage (not deterministic).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StageTime {
    pub name: String,
    pub calls: u64,
    pub items: u64,
    pub wall_ns: u64,
}

/// What `psvi_backend_results` returns (as JSON).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Results {
    pub backend: String,
    pub counters: Counters,
    pub stages: Vec<StageTime>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<SegmentStats>,
    /// Hex xxh3 of the counters: equal digests = equal deterministic output.
    pub digest: String,
}

/// The stages, in order.
#[derive(Default)]
struct Pipeline {
    intake: IntakeStage,
    walk: WalkStatsStage,
}

/// A backend context. Everything the backend knows lives here.
pub struct Backend<'h> {
    memory: Box<dyn MemoryTimeline + 'h>,
    config: Config,
    pending: VecDeque<IntakeEvent>,
    pipeline: Pipeline,
    counters: Counters,
    digest: xxhash_rust::xxh3::Xxh3,
    stages: Vec<StageTime>,
    segments: Vec<SegmentStats>,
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

impl<'h> Backend<'h> {
    pub fn new(memory: Box<dyn MemoryTimeline + 'h>, config: Config) -> Self {
        Self {
            memory,
            config,
            pending: VecDeque::new(),
            pipeline: Pipeline::default(),
            counters: Counters::default(),
            digest: xxhash_rust::xxh3::Xxh3::new(),
            stages: Vec::new(),
            segments: Vec::new(),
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
        let batch: Vec<Event> = self.pending.drain(..n).map(Event::from).collect();
        let cx = StageCx {
            memory: &*self.memory,
        };
        let intake = timed(&mut self.stages, &mut self.pipeline.intake, &cx, batch)?;
        let c = &mut self.counters;
        c.events += intake.events;
        c.walk_jobs += intake.jobs.len() as u64;
        c.flips += intake.flips;
        c.suspend_points += intake.suspend_points;
        c.shaders += intake.shaders;
        c.unknown_ranges += intake.unknown_ranges;
        let walk = timed(&mut self.stages, &mut self.pipeline.walk, &cx, intake.jobs)?;
        for s in walk.segments {
            let c = &mut self.counters;
            c.packets += s.packets;
            c.dwords += s.dwords;
            c.draws += u64::from(s.draws);
            c.dispatches += u64::from(s.dispatches);
            c.reg_writes += u64::from(s.reg_writes);
            c.table_faults += u64::from(s.table_faults);
            c.walks_not_ending_at_rewind += u64::from(s.end != "rewind");
            for v in [
                s.seq,
                s.packets,
                u64::from(s.draws),
                u64::from(s.dispatches),
                s.reg_hash,
            ] {
                self.digest.update(&v.to_le_bytes());
            }
            self.digest.update(s.end.as_bytes());
            if self.config.segments {
                self.segments.push(s);
            }
        }
        self.counters.segment_digest = self.digest.digest();
        Ok(n)
    }

    /// Processes every queued event.
    pub fn run(&mut self) -> Result<usize, Error> {
        self.step(usize::MAX)
    }

    /// The results so far.
    pub fn results(&self) -> Results {
        let counters = self.counters.clone();
        let digest = {
            let mut h = xxhash_rust::xxh3::Xxh3::new();
            h.update(&serde_json::to_vec(&counters).unwrap_or_default());
            format!("{:016x}", h.digest())
        };
        Results {
            backend: BACKEND_NAME.to_string(),
            counters,
            stages: self.stages.clone(),
            segments: self.segments.clone(),
            digest,
        }
    }

    /// Clears results and stage state (shadows); keeps the configuration.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.pipeline = Pipeline::default();
        self.counters = Counters::default();
        self.digest = xxhash_rust::xxh3::Xxh3::new();
        self.stages.clear();
        self.segments.clear();
    }
}
