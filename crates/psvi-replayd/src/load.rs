//! Background load on the SMT siblings of the replay thread (`--load N`).
//!
//! A quiet replay runs the scan alone on its physical core; in the live game, game threads
//! share that core through SMT and the scan retires 1.5-1.7x fewer instructions per cycle.
//! Load on other cores changes little (~10%). To reproduce live cycles per instruction, the
//! replay thread is pinned to one logical CPU and N busy threads are pinned to the other
//! logical CPU(s) of the same physical core. Linux only (sysfs topology, sched_setaffinity);
//! elsewhere the threads run unpinned and the report says so.

#![allow(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;

/// Where the load runs.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct LoadInfo {
    pub threads: u32,
    /// Logical CPU the replay thread was pinned to.
    pub replay_cpu: Option<usize>,
    /// SMT siblings the load threads were pinned to.
    pub sibling_cpus: Vec<usize>,
    pub pinned: bool,
    pub note: String,
}

/// Running load threads; stopped (and the replay thread's affinity restored) on drop.
pub struct Load {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
    /// Work units the threads completed (shows they really ran).
    work: Arc<AtomicU64>,
    #[cfg(target_os = "linux")]
    saved: Option<libc::cpu_set_t>,
    pub info: LoadInfo,
}

/// Parses a sysfs CPU list ("2,10" or "2-3").
pub fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    v.extend(a..=b.min(a + 4096));
                }
            }
            None => {
                if let Ok(a) = part.parse() {
                    v.push(a);
                }
            }
        }
    }
    v
}

/// SMT siblings of `cpu` (excluding it).
pub fn siblings_of(cpu: usize) -> Vec<usize> {
    let p = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    std::fs::read_to_string(p)
        .map(|s| {
            parse_cpu_list(&s)
                .into_iter()
                .filter(|&c| c != cpu)
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn current_cpu() -> Option<usize> {
    // SAFETY: sched_getcpu takes no arguments and returns a CPU number or -1.
    let c = unsafe { libc::sched_getcpu() };
    (c >= 0).then_some(c as usize)
}

#[cfg(target_os = "linux")]
fn get_affinity() -> Option<libc::cpu_set_t> {
    // SAFETY: cpu_set_t is plain data; zeroed is a valid empty set. pid 0 = calling thread.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    (r == 0).then_some(set)
}

#[cfg(target_os = "linux")]
fn set_affinity(set: &libc::cpu_set_t) -> bool {
    // SAFETY: `set` is a valid cpu_set_t of the given size; pid 0 = calling thread.
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set) == 0 }
}

#[cfg(target_os = "linux")]
fn pin_to(cpu: usize) -> bool {
    // SAFETY: as in get_affinity; CPU_SET only writes inside the set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: CPU_SET sets bit `cpu` of `set` through a bounds-checked array index (it can
    // panic for cpu >= 1024, never write outside); cpus come from sysfs / sched_getcpu.
    unsafe { libc::CPU_SET(cpu, &mut set) };
    set_affinity(&set)
}

/// The busy loop: integer arithmetic plus a walk over a 1 MiB buffer (shares the core's
/// execution units and its L1/L2 like a game thread would).
fn busy(stop: &AtomicBool, work: &AtomicU64) {
    let mut buf = vec![0u64; 1 << 17];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut i = 0usize;
    while !stop.load(Ordering::Relaxed) {
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            i = (i + (x as usize & 63) + 1) & (buf.len() - 1);
            buf[i] = buf[i].wrapping_add(x);
        }
        work.fetch_add(1, Ordering::Relaxed);
    }
    std::hint::black_box(&buf);
}

impl Load {
    /// Pins the calling (replay) thread to its current CPU and starts `n` busy threads on that
    /// CPU's SMT siblings. `n == 0` does nothing.
    pub fn start(n: u32) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let work = Arc::new(AtomicU64::new(0));
        let mut info = LoadInfo {
            threads: n,
            ..Default::default()
        };
        #[cfg(target_os = "linux")]
        let mut saved = None;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut targets: Vec<Option<usize>> = vec![None; n as usize];
        #[cfg(target_os = "linux")]
        if n > 0 {
            saved = get_affinity();
            match current_cpu() {
                Some(cpu) => {
                    let sib = siblings_of(cpu);
                    if sib.is_empty() {
                        info.note = format!("cpu {cpu} has no SMT sibling; load threads unpinned");
                    } else if pin_to(cpu) {
                        info.replay_cpu = Some(cpu);
                        info.sibling_cpus = sib.clone();
                        info.pinned = true;
                        for (k, t) in targets.iter_mut().enumerate() {
                            *t = Some(sib[k % sib.len()]);
                        }
                    } else {
                        info.note = "sched_setaffinity failed; load threads unpinned".into();
                    }
                }
                None => info.note = "sched_getcpu failed; load threads unpinned".into(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        if n > 0 {
            info.note = "pinning is Linux-only; load threads unpinned".into();
        }
        let handles = targets
            .into_iter()
            .map(|cpu| {
                let (stop, work) = (stop.clone(), work.clone());
                std::thread::spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(c) = cpu {
                        pin_to(c);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = cpu;
                    busy(&stop, &work);
                })
            })
            .collect();
        Self {
            stop,
            handles,
            work,
            #[cfg(target_os = "linux")]
            saved,
            info,
        }
    }

    /// Work units completed so far.
    pub fn work(&self) -> u64 {
        self.work.load(Ordering::Relaxed)
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        #[cfg(target_os = "linux")]
        if let Some(s) = &self.saved {
            set_affinity(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists() {
        assert_eq!(parse_cpu_list("2,10\n"), vec![2, 10]);
        assert_eq!(parse_cpu_list("0-3"), vec![0, 1, 2, 3]);
        assert!(parse_cpu_list("x").is_empty());
    }

    #[test]
    fn load_runs_and_stops() {
        let l = Load::start(1);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(l.work() > 0);
        drop(l);
        let none = Load::start(0);
        assert!(none.handles.is_empty());
    }
}
