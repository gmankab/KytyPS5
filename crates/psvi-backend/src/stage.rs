//! The stage abstraction: a stage is a function from a plain-data input to a plain-data output
//! (both serde-serialisable, ARCHITECTURE §4.4 rule 2), plus whatever state it keeps between
//! batches. Serialisable I/O is what makes `--stage X` replays and per-stage diffs possible.

use crate::Error;
use psvi_host::MemoryTimeline;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// What a stage may use besides its input: the host's guest memory over time.
pub struct StageCx<'a> {
    pub memory: &'a dyn MemoryTimeline,
}

pub trait Stage {
    type Input: Serialize + DeserializeOwned;
    type Output: Serialize + DeserializeOwned;

    fn name(&self) -> &'static str;

    fn run(&mut self, cx: &StageCx<'_>, input: Self::Input) -> Result<Self::Output, Error>;

    /// Number of items in an input (for µs-per-item counters).
    fn items(&self, _input: &Self::Input) -> u64 {
        0
    }
}

/// A stage driven through serialised bytes (JSON): for `--stage` replays and tooling.
pub trait DynStage {
    fn name(&self) -> &'static str;
    fn run_json(&mut self, cx: &StageCx<'_>, input: &[u8]) -> Result<Vec<u8>, Error>;
}

impl<S: Stage> DynStage for S {
    fn name(&self) -> &'static str {
        Stage::name(self)
    }

    fn run_json(&mut self, cx: &StageCx<'_>, input: &[u8]) -> Result<Vec<u8>, Error> {
        let input: S::Input =
            serde_json::from_slice(input).map_err(|e| Error::Serde(e.to_string()))?;
        let out = self.run(cx, input)?;
        serde_json::to_vec(&out).map_err(|e| Error::Serde(e.to_string()))
    }
}
