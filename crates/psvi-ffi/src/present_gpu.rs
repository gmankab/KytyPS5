//! The live window's GPU present path (`PSVI_PRESENT_GPU`, default on; `=0`: the CPU path for
//! every flip, for A/B runs).
//!
//! CPU path (before): the unit reads the flipped target back into a new host buffer and waits
//! for the queue, the bytes are converted to RGBA8 on the CPU, copied into a staging buffer,
//! uploaded and blitted by the window presenter. GPU path: the unit's readback of the target
//! goes into a device-local slot of the presenter (`psvi_window::gpu`), the renderer does not
//! wait, and the presenter copies the slot into its frame image and blits it into the
//! swapchain on the same queue.
//!
//! A flip keeps the CPU path when its pixels are needed on the CPU (a PNG screenshot is due,
//! `PSVI_PRESENT_TRACE` hashes them), when it is not shown in the window, when the format has
//! no GPU conversion (float formats: the CPU path encodes linear to sRGB) or the device cannot
//! blit it, or when every slot is still in use. Each reason is logged once and counted.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::host::HostLog;

/// Why a flip keeps the CPU path before the presenter is asked (`None`: try the GPU path).
#[must_use]
pub fn cpu_reason(enabled: bool, to_window: bool, shot: bool, trace: bool) -> Option<&'static str> {
    if !enabled {
        Some("PSVI_PRESENT_GPU=0")
    } else if !to_window {
        Some("not shown in the window")
    } else if shot {
        Some("PNG screenshot due (PSVI_RENDER_OUT)")
    } else if trace {
        Some("PSVI_PRESENT_TRACE hashes the pixels")
    } else {
        None
    }
}

/// Counters and switches of the GPU present path (cumulative; the report line shows deltas).
#[derive(Debug)]
pub struct GpuPresent {
    pub enabled: bool,
    /// Flips handed to the window through the GPU path / read back for the CPU path.
    pub gpu: u64,
    pub cpu: u64,
    /// Renderer time per path (ns): GPU = slot + hand-over; CPU = readback wait and read +
    /// conversion + hand-over (and PNG / trace work when due).
    pub gpu_ns: u64,
    pub cpu_ns: u64,
    /// CPU-path flips by reason.
    pub why: BTreeMap<&'static str, u64>,
    /// Values at the previous report line: (gpu, cpu, gpu_ns, cpu_ns).
    last: (u64, u64, u64, u64),
}

impl Default for GpuPresent {
    fn default() -> Self {
        Self {
            enabled: true,
            gpu: 0,
            cpu: 0,
            gpu_ns: 0,
            cpu_ns: 0,
            why: BTreeMap::new(),
            last: (0, 0, 0, 0),
        }
    }
}

impl GpuPresent {
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var("PSVI_PRESENT_GPU").as_deref() != Ok("0"),
            ..Self::default()
        }
    }

    /// Counts a CPU-path flip by reason; the first one of each reason is logged.
    pub fn fallback(&mut self, why: &'static str, log: HostLog) {
        let n = self.why.entry(why).or_insert(0);
        *n += 1;
        if *n == 1 {
            log.line(&format!("PSVI-RENDER: present: CPU path for flips where: {why} (logged once)"));
        }
    }

    /// The slot a flip's readback goes into, or `None` (the CPU path; reason counted).
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &mut self,
        window: Option<&psvi_window::WindowPresenter>,
        ctx: &psvi_vk::Context,
        format: ash::vk::Format,
        width: u32,
        height: u32,
        to_window: bool,
        shot: bool,
        trace: bool,
        log: HostLog,
    ) -> Option<psvi_window::GpuSlot> {
        if let Some(why) = cpu_reason(self.enabled, to_window, shot, trace) {
            // A disabled path is the requested state, not a fallback worth a line per run.
            if self.enabled {
                self.fallback(why, log);
            }
            return None;
        }
        let Some(w) = window else {
            self.fallback("no window", log);
            return None;
        };
        if let Err(why) = w.gpu_path(ctx, format) {
            self.fallback(why, log);
            return None;
        }
        let Some(bytes) = psvi_window::gpu_frame_bytes(format, width, height) else {
            self.fallback("display format without a GPU conversion", log);
            return None;
        };
        match w.gpu_slot(bytes) {
            Some(s) => Some(s),
            None => {
                self.fallback("every GPU present slot still in use", log);
                None
            }
        }
    }

    pub fn note_gpu(&mut self, took: Duration) {
        self.gpu += 1;
        self.gpu_ns += took.as_nanos() as u64;
    }

    pub fn note_cpu(&mut self, took: Duration) {
        self.cpu += 1;
        self.cpu_ns += took.as_nanos() as u64;
    }

    /// The report line's part: this interval's presents per path and the renderer's time per
    /// present, the CPU-path reasons (cumulative), and the window presenter's counters
    /// (cumulative: presents per path and its time per present).
    pub fn report(&mut self, window: Option<&psvi_window::WindowPresenter>) -> String {
        let (g0, c0, gn0, cn0) = self.last;
        let (g, c) = (self.gpu - g0, self.cpu - c0);
        let ms = |ns: u64, n: u64| if n == 0 { 0.0 } else { ns as f64 / 1e6 / n as f64 };
        let mut s = format!(
            " | present gpu={g} cpu={c} ms/present gpu={:.3} cpu={:.2} gpu_path={}",
            ms(self.gpu_ns - gn0, g),
            ms(self.cpu_ns - cn0, c),
            if self.enabled { "on" } else { "off" },
        );
        if !self.why.is_empty() {
            let w: Vec<String> = self.why.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            s.push_str(&format!(" cpu_why=[{}]", w.join("; ")));
        }
        if let Some(w) = window {
            use std::sync::atomic::Ordering::Relaxed;
            let st = &w.stats;
            let (gp, cp) = (st.gpu_presented.load(Relaxed), st.cpu_presented.load(Relaxed));
            let us = |t: u64, n: u64| if n == 0 { 0.0 } else { t as f64 / n as f64 };
            s.push_str(&format!(
                " | window_paths gpu={gp} cpu={cp} us/present gpu={:.0} cpu={:.0} minimized={}",
                us(st.gpu_present_us.load(Relaxed), gp),
                us(st.cpu_present_us.load(Relaxed), cp),
                st.minimized.load(Relaxed),
            ));
        }
        self.last = (self.gpu, self.cpu, self.gpu_ns, self.cpu_ns);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixels_needed_on_the_cpu_keep_the_cpu_path() {
        assert_eq!(cpu_reason(true, true, false, false), None);
        assert_eq!(cpu_reason(false, true, false, false), Some("PSVI_PRESENT_GPU=0"));
        assert!(cpu_reason(true, false, false, false).is_some_and(|w| w.contains("window")));
        assert!(cpu_reason(true, true, true, false).is_some_and(|w| w.contains("screenshot")));
        assert!(cpu_reason(true, true, false, true).is_some_and(|w| w.contains("TRACE")));
        // A shot due with tracing on: the shot is named (both need pixels).
        assert!(cpu_reason(true, true, true, true).is_some_and(|w| w.contains("screenshot")));
    }

    #[test]
    fn report_shows_interval_counts_and_times() {
        let mut p = GpuPresent::default();
        p.note_gpu(Duration::from_micros(30));
        p.note_gpu(Duration::from_micros(10));
        p.note_cpu(Duration::from_millis(20));
        p.why.insert("PNG screenshot due (PSVI_RENDER_OUT)", 1);
        let s = p.report(None);
        assert!(s.contains("present gpu=2 cpu=1 ms/present gpu=0.020 cpu=20.00 gpu_path=on"), "{s}");
        assert!(s.contains("cpu_why=[PNG screenshot due (PSVI_RENDER_OUT): 1]"), "{s}");
        let s = p.report(None);
        assert!(s.contains("present gpu=0 cpu=0 ms/present gpu=0.000 cpu=0.00"), "{s}");
    }
}
