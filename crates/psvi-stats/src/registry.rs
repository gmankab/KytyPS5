//! Counter registry.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::StatsError;
use crate::summary::{GAUGE_KEYS, REFERENCE_COUNTER_KEYS};

/// A monotonically increasing counter. Clone it into the stage that counts.
#[derive(Clone, Debug)]
pub struct Counter(Arc<AtomicU64>);

impl Counter {
    #[inline]
    pub fn add(&self, value: u64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc(&self) {
        self.add(1);
    }

    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// A level; each report shows the highest level set since the previous report (reference
/// `PerfSummary::SetGauge`), the total line the run's highest.
#[derive(Clone, Debug)]
pub struct Gauge {
    interval: Arc<AtomicU64>,
    run: Arc<AtomicU64>,
}

impl Gauge {
    #[inline]
    pub fn set(&self, value: u64) {
        self.interval.fetch_max(value, Ordering::Relaxed);
        self.run.fetch_max(value, Ordering::Relaxed);
    }

    /// The interval peak so far (without resetting it).
    pub fn peak(&self) -> u64 {
        self.interval.load(Ordering::Relaxed)
    }

    pub fn run_peak(&self) -> u64 {
        self.run.load(Ordering::Relaxed)
    }
}

/// Number of histogram buckets: bucket 0 holds the value 0, bucket `i` (1..=64) the values in
/// `[2^(i-1), 2^i)`.
pub const HISTOGRAM_BUCKETS: usize = 65;

#[derive(Debug)]
struct HistInner {
    buckets: [AtomicU64; HISTOGRAM_BUCKETS],
    sum: AtomicU64,
    max: AtomicU64,
}

/// A log2 histogram of u64 samples (for example microseconds per operation).
#[derive(Clone, Debug)]
pub struct Histogram(Arc<HistInner>);

impl Histogram {
    fn new() -> Self {
        Self(Arc::new(HistInner {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }))
    }

    /// Bucket index of a value.
    pub fn bucket_of(value: u64) -> usize {
        (64 - value.leading_zeros()) as usize
    }

    #[inline]
    pub fn record(&self, value: u64) {
        self.0.buckets[Self::bucket_of(value)].fetch_add(1, Ordering::Relaxed);
        self.0.sum.fetch_add(value, Ordering::Relaxed);
        self.0.max.fetch_max(value, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> HistogramSnapshot {
        HistogramSnapshot {
            buckets: std::array::from_fn(|i| self.0.buckets[i].load(Ordering::Relaxed)),
            sum: self.0.sum.load(Ordering::Relaxed),
            max: self.0.max.load(Ordering::Relaxed),
        }
    }
}

/// Plain copy of a histogram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistogramSnapshot {
    pub buckets: [u64; HISTOGRAM_BUCKETS],
    pub sum: u64,
    /// Largest sample since the start (not per interval).
    pub max: u64,
}

impl HistogramSnapshot {
    pub fn count(&self) -> u64 {
        self.buckets.iter().sum()
    }

    /// Samples between `earlier` and `self` (the max stays the later one's).
    pub fn delta(&self, earlier: &Self) -> Self {
        Self {
            buckets: std::array::from_fn(|i| self.buckets[i].saturating_sub(earlier.buckets[i])),
            sum: self.sum.saturating_sub(earlier.sum),
            max: self.max,
        }
    }

    /// Upper bound of the bucket holding quantile `q` (0..=1); 0 when empty.
    pub fn quantile_upper(&self, q: f64) -> u64 {
        let n = self.count();
        if n == 0 {
            return 0;
        }
        let target = ((q.clamp(0.0, 1.0) * n as f64).ceil() as u64).max(1);
        let mut seen = 0;
        for (i, &c) in self.buckets.iter().enumerate() {
            seen += c;
            if seen >= target {
                return if i == 0 {
                    0
                } else if i >= 64 {
                    u64::MAX
                } else {
                    (1u64 << i) - 1
                };
            }
        }
        u64::MAX
    }

    pub fn mean(&self) -> f64 {
        let n = self.count();
        if n == 0 {
            0.0
        } else {
            self.sum as f64 / n as f64
        }
    }
}

#[derive(Debug, Default)]
struct Tables {
    counters: Vec<(String, Arc<AtomicU64>)>,
    gauges: Vec<(String, Arc<AtomicU64>, Arc<AtomicU64>)>,
    histograms: Vec<(String, Histogram)>,
}

/// The registry. Cloning shares it (it is an `Arc`). Registration takes a lock; counting never.
#[derive(Clone, Debug)]
pub struct Registry {
    tables: Arc<RwLock<Tables>>,
}

/// Counter values and interval gauge peaks at one moment, in registration order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub counters: Vec<u64>,
    pub gauges: Vec<u64>,
}

impl Snapshot {
    /// `self - earlier` per counter (counters registered after `earlier` count from 0).
    pub fn delta(&self, earlier: &Snapshot) -> Vec<u64> {
        self.counters
            .iter()
            .enumerate()
            .map(|(i, v)| v.saturating_sub(earlier.counters.get(i).copied().unwrap_or(0)))
            .collect()
    }
}

fn valid_key(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// A registry holding the reference's counters (same names and order as KytyPS5's
    /// `g_names`) and gauges, so every emitted line carries every key the reference tooling
    /// may look for; PSVI's own counters follow in registration order.
    pub fn new() -> Self {
        let r = Self::empty();
        for k in REFERENCE_COUNTER_KEYS {
            r.counter(k).expect("reference keys are valid");
        }
        for k in GAUGE_KEYS {
            r.gauge(k).expect("reference keys are valid");
        }
        r
    }

    /// A registry without the reference keys.
    pub fn empty() -> Self {
        Self {
            tables: Arc::new(RwLock::new(Tables::default())),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Tables> {
        self.tables.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Tables> {
        self.tables.write().unwrap_or_else(|e| e.into_inner())
    }

    /// The counter `name`, created on first use.
    pub fn counter(&self, name: &str) -> Result<Counter, StatsError> {
        if !valid_key(name) {
            return Err(StatsError::BadName(name.into()));
        }
        if let Some((_, c)) = self.read().counters.iter().find(|(n, _)| n == name) {
            return Ok(Counter(c.clone()));
        }
        let mut t = self.write();
        if let Some((_, c)) = t.counters.iter().find(|(n, _)| n == name) {
            return Ok(Counter(c.clone()));
        }
        let c = Arc::new(AtomicU64::new(0));
        t.counters.push((name.into(), c.clone()));
        Ok(Counter(c))
    }

    /// The gauge `name`, created on first use.
    pub fn gauge(&self, name: &str) -> Result<Gauge, StatsError> {
        if !valid_key(name) {
            return Err(StatsError::BadName(name.into()));
        }
        let mut t = self.write();
        if let Some((_, i, r)) = t.gauges.iter().find(|(n, _, _)| n == name) {
            return Ok(Gauge {
                interval: i.clone(),
                run: r.clone(),
            });
        }
        let g = Gauge {
            interval: Arc::new(AtomicU64::new(0)),
            run: Arc::new(AtomicU64::new(0)),
        };
        t.gauges
            .push((name.into(), g.interval.clone(), g.run.clone()));
        Ok(g)
    }

    /// The histogram `name`, created on first use.
    pub fn histogram(&self, name: &str) -> Result<Histogram, StatsError> {
        if !valid_key(name) {
            return Err(StatsError::BadName(name.into()));
        }
        let mut t = self.write();
        if let Some((_, h)) = t.histograms.iter().find(|(n, _)| n == name) {
            return Ok(h.clone());
        }
        let h = Histogram::new();
        t.histograms.push((name.into(), h.clone()));
        Ok(h)
    }

    /// The stage set for `stage` (`<stage>_ops`, `<stage>_us`, `<stage>_qdepth_peak`,
    /// histogram `<stage>_op_us`).
    pub fn stage(&self, stage: &str) -> Result<StageStats, StatsError> {
        Ok(StageStats {
            ops: self.counter(&format!("{stage}_ops"))?,
            busy_us: self.counter(&format!("{stage}_us"))?,
            queue_depth: self.gauge(&format!("{stage}_qdepth_peak"))?,
            op_us: self.histogram(&format!("{stage}_op_us"))?,
        })
    }

    pub fn counter_names(&self) -> Vec<String> {
        self.read()
            .counters
            .iter()
            .map(|(n, _)| n.clone())
            .collect()
    }

    pub fn gauge_names(&self) -> Vec<String> {
        self.read()
            .gauges
            .iter()
            .map(|(n, _, _)| n.clone())
            .collect()
    }

    /// Index of a counter in [`Snapshot::counters`].
    pub fn counter_index(&self, name: &str) -> Option<usize> {
        self.read().counters.iter().position(|(n, _)| n == name)
    }

    /// Current counter values and interval gauge peaks (gauges are not reset).
    pub fn snapshot(&self) -> Snapshot {
        let t = self.read();
        Snapshot {
            counters: t
                .counters
                .iter()
                .map(|(_, c)| c.load(Ordering::Relaxed))
                .collect(),
            gauges: t
                .gauges
                .iter()
                .map(|(_, i, _)| i.load(Ordering::Relaxed))
                .collect(),
        }
    }

    /// Like [`Self::snapshot`], and resets the interval gauge peaks (one reporter calls this).
    pub fn take(&self) -> Snapshot {
        let t = self.read();
        Snapshot {
            counters: t
                .counters
                .iter()
                .map(|(_, c)| c.load(Ordering::Relaxed))
                .collect(),
            gauges: t
                .gauges
                .iter()
                .map(|(_, i, _)| i.swap(0, Ordering::Relaxed))
                .collect(),
        }
    }

    /// Run peaks of the gauges.
    pub fn run_peaks(&self) -> Vec<u64> {
        self.read()
            .gauges
            .iter()
            .map(|(_, _, r)| r.load(Ordering::Relaxed))
            .collect()
    }

    pub fn histograms(&self) -> Vec<(String, HistogramSnapshot)> {
        self.read()
            .histograms
            .iter()
            .map(|(n, h)| (n.clone(), h.snapshot()))
            .collect()
    }
}

/// Counters of one pipeline stage (ARCHITECTURE §4.1: "each has its own counters").
#[derive(Clone, Debug)]
pub struct StageStats {
    pub ops: Counter,
    pub busy_us: Counter,
    pub queue_depth: Gauge,
    pub op_us: Histogram,
}

impl StageStats {
    /// One batch of `ops` operations that took `micros`.
    #[inline]
    pub fn record(&self, ops: u64, micros: u64) {
        self.ops.add(ops);
        self.busy_us.add(micros);
        if let Some(per_op) = micros.checked_div(ops) {
            self.op_us.record(per_op);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_are_shared_and_ordered() {
        let r = Registry::new();
        let a = r.counter("draws").unwrap();
        let b = r.counter("draws").unwrap();
        a.add(3);
        b.inc();
        assert_eq!(r.counter("draws").unwrap().get(), 4);
        assert_eq!(r.counter_index("flips"), Some(0));
        assert_eq!(r.counter_index("draws"), Some(1));
        let s = r.stage("scan").unwrap();
        s.record(10, 50);
        let names = r.counter_names();
        assert_eq!(names[names.len() - 2], "scan_ops");
        assert!(r.counter("Bad Name").is_err());
    }

    #[test]
    fn counting_from_threads() {
        let r = Registry::empty();
        let c = r.counter("x").unwrap();
        std::thread::scope(|s| {
            for _ in 0..4 {
                let c = c.clone();
                s.spawn(move || (0..10_000).for_each(|_| c.inc()));
            }
        });
        assert_eq!(c.get(), 40_000);
    }

    #[test]
    fn gauges_peak_and_reset() {
        let r = Registry::empty();
        let g = r.gauge("q").unwrap();
        g.set(5);
        g.set(2);
        assert_eq!(r.take().gauges, vec![5]);
        assert_eq!(r.take().gauges, vec![0]);
        assert_eq!(r.run_peaks(), vec![5]);
    }

    #[test]
    fn histogram_buckets() {
        assert_eq!(Histogram::bucket_of(0), 0);
        assert_eq!(Histogram::bucket_of(1), 1);
        assert_eq!(Histogram::bucket_of(3), 2);
        assert_eq!(Histogram::bucket_of(u64::MAX), 64);
        let h = Histogram::new();
        for v in [1, 2, 3, 100, 1000] {
            h.record(v);
        }
        let s = h.snapshot();
        assert_eq!(s.count(), 5);
        assert_eq!(s.sum, 1106);
        assert_eq!(s.quantile_upper(0.5), 3);
        assert_eq!(s.quantile_upper(1.0), 1023);
    }
}
