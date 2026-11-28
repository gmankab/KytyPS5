//! Per-frame aggregation: the counter deltas of each guest frame (flip to flip).

use std::collections::VecDeque;

use crate::registry::{Registry, Snapshot};

/// The counter deltas of one frame, in registry order.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRecord {
    /// Frame number (flips seen by this aggregator, from 1).
    pub frame: u64,
    /// Caller clock at the flip (seconds).
    pub at_s: f64,
    pub deltas: Vec<u64>,
}

/// Mean and maximum per counter over the frames in the window.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowStats {
    pub frames: usize,
    pub names: Vec<String>,
    pub mean: Vec<f64>,
    pub max: Vec<u64>,
    /// Frame times (seconds between consecutive flips) of the window: mean and maximum.
    pub frame_time_mean_s: f64,
    pub frame_time_max_s: f64,
}

impl WindowStats {
    pub fn mean_of(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.mean[i])
    }

    pub fn max_of(&self, name: &str) -> Option<u64> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.max[i])
    }
}

/// Keeps the last `capacity` frames. Call [`Self::on_flip`] from the thread that sees flips.
#[derive(Debug)]
pub struct FrameAggregator {
    registry: Registry,
    capacity: usize,
    last: Snapshot,
    last_at: Option<f64>,
    frames: u64,
    ring: VecDeque<FrameRecord>,
    times: VecDeque<f64>,
}

impl FrameAggregator {
    pub fn new(registry: Registry, capacity: usize) -> Self {
        let last = registry.snapshot();
        Self {
            registry,
            capacity: capacity.max(1),
            last,
            last_at: None,
            frames: 0,
            ring: VecDeque::new(),
            times: VecDeque::new(),
        }
    }

    /// Closes the current frame at `at_s` and returns its record.
    pub fn on_flip(&mut self, at_s: f64) -> &FrameRecord {
        let now = self.registry.snapshot();
        self.frames += 1;
        let record = FrameRecord {
            frame: self.frames,
            at_s,
            deltas: now.delta(&self.last),
        };
        self.last = now;
        if let Some(prev) = self.last_at {
            if self.times.len() == self.capacity {
                self.times.pop_front();
            }
            self.times.push_back((at_s - prev).max(0.0));
        }
        self.last_at = Some(at_s);
        if self.ring.len() == self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(record);
        self.ring.back().expect("just pushed")
    }

    pub fn frames(&self) -> impl Iterator<Item = &FrameRecord> {
        self.ring.iter()
    }

    pub fn window(&self) -> WindowStats {
        let names = self.registry.counter_names();
        let n = names.len();
        let mut sum = vec![0u128; n];
        let mut max = vec![0u64; n];
        for r in &self.ring {
            for (i, &v) in r.deltas.iter().enumerate().take(n) {
                sum[i] += v as u128;
                max[i] = max[i].max(v);
            }
        }
        let f = self.ring.len();
        let mean = sum
            .iter()
            .map(|&s| if f == 0 { 0.0 } else { s as f64 / f as f64 })
            .collect();
        let tn = self.times.len();
        WindowStats {
            frames: f,
            names,
            mean,
            max,
            frame_time_mean_s: if tn == 0 {
                0.0
            } else {
                self.times.iter().sum::<f64>() / tn as f64
            },
            frame_time_max_s: self.times.iter().copied().fold(0.0, f64::max),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltas_per_frame() {
        let r = Registry::empty();
        let d = r.counter("draws").unwrap();
        let mut a = FrameAggregator::new(r.clone(), 2);
        d.add(10);
        assert_eq!(a.on_flip(0.0).deltas, vec![10]);
        d.add(30);
        a.on_flip(0.033);
        d.add(50);
        // A counter registered mid-run counts from zero.
        r.counter("late").unwrap().add(7);
        let rec = a.on_flip(0.066).clone();
        assert_eq!(rec.deltas, vec![50, 7]);
        let w = a.window();
        assert_eq!(w.frames, 2);
        assert_eq!(w.mean_of("draws"), Some(40.0));
        assert_eq!(w.max_of("draws"), Some(50));
        assert!((w.frame_time_mean_s - 0.033).abs() < 1e-9);
    }
}
