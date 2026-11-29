//! Optional thread placement for PSVI's threads (drive mode, option `affinity`).
//!
//! Measured before: PSVI's threads share physical cores with ~2.7 cores of game threads, and
//! SMT sharing costs 1.5-1.7x per instruction. Policy: every report interval, sample the CPU
//! time of every thread of the process (`/proc/self/task/*/stat`, fields utime+stime and the
//! last CPU), charge each thread's CPU time since the last sample to the physical core it last
//! ran on (SMT siblings from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`),
//! leave out PSVI's own threads, and pin the calling PSVI thread to both siblings of the
//! physical core with the least game load. Off: the thread may run anywhere again.
//!
//! Linux only; elsewhere every call is a no-op (the policy is a measurement aid, not a
//! requirement).

#![allow(unsafe_code)]

use std::collections::HashMap;

/// One placement decision (for the log).
#[derive(Clone, Debug, Default)]
pub struct Placement {
    pub cpus: Vec<usize>,
    /// Game CPU time charged to the chosen core in the last interval (ms) and the busiest core's.
    pub chosen_load_ms: f64,
    pub max_load_ms: f64,
    pub threads_seen: usize,
}

#[derive(Default)]
pub struct Affinity {
    // (`new` below)
    last: HashMap<u64, u64>,
    siblings: Vec<Vec<usize>>,
    pub on: bool,
}

impl Affinity {
    pub fn new(on: bool) -> Self {
        Self {
            on,
            ..Default::default()
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;

    fn read_siblings() -> Vec<Vec<usize>> {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut cores: Vec<Vec<usize>> = Vec::new();
        for cpu in 0..n.max(1) * 2 {
            let p = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            let Ok(s) = std::fs::read_to_string(p) else {
                continue;
            };
            let mut sib: Vec<usize> = Vec::new();
            for part in s.trim().split(',') {
                let mut it = part.split('-').filter_map(|x| x.parse::<usize>().ok());
                match (it.next(), it.next()) {
                    (Some(a), Some(b)) => sib.extend(a..=b),
                    (Some(a), None) => sib.push(a),
                    _ => {}
                }
            }
            sib.sort_unstable();
            if !sib.is_empty() && !cores.contains(&sib) {
                cores.push(sib);
            }
        }
        cores
    }

    /// (tid, cpu time in ticks, last cpu, comm) of every thread.
    fn threads() -> Vec<(u64, u64, usize, String)> {
        let mut v = Vec::new();
        let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
            return v;
        };
        for e in dir.flatten() {
            let Ok(tid) = e.file_name().to_string_lossy().parse::<u64>() else {
                continue;
            };
            let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else {
                continue;
            };
            // comm is in parentheses and may contain spaces.
            let (Some(l), Some(r)) = (stat.find('('), stat.rfind(')')) else {
                continue;
            };
            let comm = stat[l + 1..r].to_string();
            let f: Vec<&str> = stat[r + 2..].split(' ').collect();
            // After ")": field 3 is index 0, so utime (14) = 11, stime (15) = 12, cpu (39) = 36.
            let num = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
            v.push((tid, num(11) + num(12), num(36) as usize, comm));
        }
        v
    }

    fn set(cpus: &[usize]) -> bool {
        // SAFETY: a zeroed cpu_set_t is a valid empty set; CPU_SET writes inside it; the call
        // affects only the calling thread (pid 0).
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                if c < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(c, &mut set);
                }
            }
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    impl Affinity {
        /// Re-evaluates and applies the policy for the calling thread. `own` names PSVI's
        /// threads (left out of the game load).
        pub fn apply(&mut self, own: &[&str]) -> Option<Placement> {
            if self.siblings.is_empty() {
                self.siblings = read_siblings();
            }
            let all: Vec<usize> = self.siblings.iter().flatten().copied().collect();
            if !self.on {
                set(&all);
                return None;
            }
            let mut load = vec![0u64; self.siblings.len()];
            let ts = threads();
            let mut seen = HashMap::with_capacity(ts.len());
            for (tid, t, cpu, comm) in &ts {
                let d = t.saturating_sub(self.last.get(tid).copied().unwrap_or(*t));
                seen.insert(*tid, *t);
                if own.iter().any(|o| comm.starts_with(o)) {
                    continue;
                }
                if let Some(k) = self.siblings.iter().position(|s| s.contains(cpu)) {
                    load[k] += d;
                }
            }
            self.last = seen;
            let (k, &min) = load.iter().enumerate().min_by_key(|(_, l)| **l)?;
            let max = load.iter().copied().max().unwrap_or(0);
            let cpus = self.siblings[k].clone();
            set(&cpus);
            // Ticks are 1/100 s on Linux (USER_HZ).
            Some(Placement {
                cpus,
                chosen_load_ms: min as f64 * 10.0,
                max_load_ms: max as f64 * 10.0,
                threads_seen: ts.len(),
            })
        }
    }
}

#[cfg(not(target_os = "linux"))]
impl Affinity {
    pub fn apply(&mut self, _own: &[&str]) -> Option<Placement> {
        let _ = (&self.last, &self.siblings);
        None
    }
}
