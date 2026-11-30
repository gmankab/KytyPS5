//! GPU safety: CPU-side caps of guest-derived counts, the kernel-log watch, host visibility of
//! readbacks.

use std::process::Command;
use std::time::Duration;

use ash::vk;
use psvi_record::input::DrawArgs;
use psvi_vk::Context;

use crate::Error;

/// Largest vertex/index count of one draw accepted for submission.
pub const MAX_VERTICES: u32 = 1 << 24;
/// Largest instance count.
pub const MAX_INSTANCES: u32 = 1 << 16;
/// Largest workgroup count in y and z (the Vulkan minimum; RADV allows 2^32-1 in x).
pub const MAX_GROUPS: u32 = 65_535;
/// Largest workgroup count in x.
pub const MAX_GROUPS_X: u32 = 1 << 22;
/// Largest total workgroups of one dispatch.
pub const MAX_TOTAL_GROUPS: u64 = 1 << 22;

/// Kernel-log lines that report a ring timeout, GPU reset or wedged GPU in the last 2 minutes.
pub fn kernel_hits() -> Vec<String> {
    kernel_hits_since(std::time::SystemTime::now() - std::time::Duration::from_secs(120))
}

/// Kernel-log GPU trouble lines since `since`.
#[cfg(not(windows))]
pub fn kernel_hits_since(since: std::time::SystemTime) -> Vec<String> {
    let at = since
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let Ok(out) = Command::new("journalctl")
        .args(["-k", "--since", &format!("@{at}"), "--no-pager"])
        .output()
    else {
        return vec!["journalctl could not run".into()];
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| {
            let l = l.to_ascii_lowercase();
            (l.contains("ring") && l.contains("timeout"))
                || l.contains("gpu reset")
                || l.contains("wedged")
        })
        .map(str::to_string)
        .collect()
}

/// Windows: GPU trouble events of the System log since `since`: display-driver errors
/// (`nvlddmkm`, `amdkmdag`, `amdwddmg`, `igfx`: level critical / error, e.g. nvlddmkm 153 /
/// 13 / 14) and TDR recoveries (`Display` 4101), one line per event (time, source, id, text).
#[cfg(windows)]
pub fn kernel_hits_since(since: std::time::SystemTime) -> Vec<String> {
    let ms = std::time::SystemTime::now()
        .duration_since(since)
        .map_or(0, |d| d.as_millis())
        .max(1);
    let query = format!(
        "*[System[((Provider[@Name='nvlddmkm' or @Name='amdkmdag' or @Name='amdwddmg' or @Name='igfx'] \
         and (Level=1 or Level=2)) or (Provider[@Name='Display'] and EventID=4101)) \
         and TimeCreated[timediff(@SystemTime) <= {ms}]]]"
    );
    let Ok(out) = Command::new("wevtutil")
        .args(["qe", "System", &format!("/q:{query}"), "/f:text", "/c:50"])
        .output()
    else {
        return vec!["wevtutil could not run".into()];
    };
    if !out.status.success() {
        return vec![format!(
            "wevtutil failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )];
    }
    // `/f:text`: one "Event[i]:" block per event, "  Key: value" lines, the description last.
    let text = String::from_utf8_lossy(&out.stdout);
    let mut hits = Vec::new();
    for block in text.split("Event[").skip(1) {
        let mut date = "";
        let mut source = "";
        let mut id = "";
        let mut desc = Vec::new();
        let mut in_desc = false;
        for l in block.lines().skip(1) {
            let t = l.trim();
            if in_desc {
                if !t.is_empty() {
                    desc.push(t);
                }
            } else if let Some(v) = t.strip_prefix("Date:") {
                date = v.trim();
            } else if let Some(v) = t.strip_prefix("Source:") {
                source = v.trim();
            } else if let Some(v) = t.strip_prefix("Event ID:") {
                id = v.trim();
            } else if t.starts_with("Description:") {
                in_desc = true;
            }
        }
        hits.push(format!("{date} {source} {id}: {}", desc.join(" ")));
    }
    hits
}

pub fn check_draw(op: u64, a: &DrawArgs) -> Result<(), Error> {
    let bad = |w: String| {
        Err(Error::Input(format!(
            "op {op}: refused before submission: {w}"
        )))
    };
    match *a {
        DrawArgs::Direct {
            vertex_count: v,
            instance_count: i,
            ..
        }
        | DrawArgs::Quads {
            vertex_count: v,
            instance_count: i,
            ..
        } => {
            if v > MAX_VERTICES || i > MAX_INSTANCES {
                return bad(format!("vertex count {v} / instances {i} over the cap"));
            }
        }
        DrawArgs::Indexed {
            index_count: v,
            instance_count: i,
            ..
        } => {
            if v > MAX_VERTICES || i > MAX_INSTANCES {
                return bad(format!("index count {v} / instances {i} over the cap"));
            }
        }
        DrawArgs::Mesh { x, y, z } => {
            if u64::from(x) * u64::from(y) * u64::from(z) > MAX_TOTAL_GROUPS {
                return bad(format!("mesh groups {x}x{y}x{z} over the cap"));
            }
        }
        // Launch read from a guard slot: clamped on the GPU by the indirect guard.
        DrawArgs::MeshIndirect { .. } | DrawArgs::MeshTask { .. } => {}
        DrawArgs::Indirect { .. } | DrawArgs::IndirectCount { .. } => {
            return bad("indirect draws are not wired".into());
        }
    }
    Ok(())
}

pub fn check_dispatch(op: u64, g: &[u32; 3]) -> Result<(), Error> {
    let total = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
    if g[0] > MAX_GROUPS_X || g[1] > MAX_GROUPS || g[2] > MAX_GROUPS || total > MAX_TOTAL_GROUPS {
        return Err(Error::Input(format!(
            "op {op}: refused before submission: dispatch {g:?} over the cap"
        )));
    }
    Ok(())
}

/// Pre-submit log (GPU rule 5): before every submit the pass and op range about to run are
/// written to stderr and to `<out>/presubmit.log`, flushed and synced, so a hang is
/// attributable even when the process dies with the device.
pub struct PresubmitLog(Option<std::sync::Mutex<std::fs::File>>);

impl PresubmitLog {
    pub fn open(dir: Option<&std::path::Path>) -> Self {
        let f = dir.and_then(|d| {
            let _ = std::fs::create_dir_all(d);
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(d.join("presubmit.log"))
                .ok()
        });
        Self(f.map(std::sync::Mutex::new))
    }

    pub fn note(&self, line: &str) {
        use std::io::Write;
        eprintln!("[psvi-firstpix] submit: {line}");
        if let Some(f) = &self.0
            && let Ok(mut f) = f.lock()
        {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis());
            let _ = writeln!(f, "{t} {line}");
            let _ = f.flush();
            let _ = f.sync_data();
        }
    }
}

/// The current shader clock of the first DRM card that reports one (sysfs `pp_dpm_sclk`, the
/// line marked `*`).
pub fn gpu_sclk() -> Option<String> {
    for i in 0..4 {
        let p = format!("/sys/class/drm/card{i}/device/pp_dpm_sclk");
        if let Ok(t) = std::fs::read_to_string(&p) {
            return t
                .lines()
                .find(|l| l.contains('*'))
                .map(|l| l.trim().to_string());
        }
    }
    None
}

/// Makes transfer writes visible to the host (one barrier batch, waited for).
pub fn host_visibility(ctx: &Context) -> Result<(), Error> {
    let e = |w: &str, x: psvi_vk::VkError| Error::Stage(format!("{w}: {x}"));
    let mut pool = psvi_vk::CommandPool::new(ctx, "host").map_err(|x| e("pool", x))?;
    let mut r = pool.begin_primary().map_err(|x| e("begin", x))?;
    r.memory_barrier(psvi_vk::MemoryDependency {
        src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let v = ctx
        .queue()
        .submit(psvi_vk::Batch::new().with(r.finish().map_err(|x| e("finish", x))?))
        .map_err(|x| e("submit", x))?;
    ctx.queue()
        .wait(v, Some(Duration::from_secs(20)))
        .map_err(|x| e("wait", x))?;
    Ok(())
}

/// Resident and peak resident memory of this process in MiB (`/proc/self/status` VmRSS /
/// VmHWM; zeros where unavailable). For the RSS lines of the drive and the run.
pub fn rss_mib() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kib| kib >> 10)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// `"RSS <stage>: <rss> MiB (anon <a>, file <f>; peak <hwm> MiB)"`: file-backed pages are the
/// mapped trace/capture files (reclaimable), anonymous ones the process's own data.
pub fn rss_line(stage: &str) -> String {
    let (r, h) = rss_mib();
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kib| kib >> 10)
    };
    format!(
        "RSS {stage}: {r} MiB (anon {}, file {}; peak {h} MiB)",
        field("RssAnon:"),
        field("RssFile:")
    )
}

/// The default stop (the fixed limit of earlier runs).
const VRAM_STOP_DEFAULT: u64 = 12 << 30;
/// Headroom kept under the size of the device-local heaps by `PSVI_VRAM_STOP_MIB=auto`.
const VRAM_STOP_MARGIN: u64 = 512 << 20;

/// Device-local use (bytes, `VK_EXT_memory_budget` usage of this process) above which a GPU run
/// stops. `stop_mib`: `PSVI_VRAM_STOP_MIB`.
/// - unset (or not understood): 12 GiB, as before. On a card with 12 GiB or less it does not
///   trip; such a run spills (RADV) or is demoted (WDDM) and still finishes.
/// - `auto`: the size of the device-local heaps less 512 MiB (12 GiB when no device-local heap
///   is reported), for runs that should stop before the card is full.
/// - a number of MiB above 0: that limit.
///
/// Never the driver's budget: it is an estimate that moves with what the OS and other processes
/// ask for, and WDDM reports it below the process's own use while most of the heap is free
/// (RTX 5080: budget 5072 MiB at a use of 5738 MiB). Going over it costs performance (the OS
/// demotes allocations), it does not make the device fail; the heap size is fixed.
#[must_use]
pub fn vram_stop_limit(device_local_size: u64, stop_mib: Option<&str>) -> u64 {
    match stop_mib.map(str::trim) {
        Some("auto") if device_local_size > 0 => {
            device_local_size.saturating_sub(VRAM_STOP_MARGIN)
        }
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|m| *m > 0)
            .map_or(VRAM_STOP_DEFAULT, |m| m << 20),
        None => VRAM_STOP_DEFAULT,
    }
}

/// [`vram_stop_limit`] of the device's heaps with `PSVI_VRAM_STOP_MIB` from the environment.
#[must_use]
pub fn vram_stop(budget: &psvi_vk::MemoryBudget) -> u64 {
    vram_stop_limit(
        budget.device_local_size(),
        std::env::var("PSVI_VRAM_STOP_MIB").ok().as_deref(),
    )
}

/// Bytes this process uses in heaps that are not device-local (system RAM), from the budget.
#[must_use]
pub fn host_heap_usage(budget: &psvi_vk::MemoryBudget) -> u64 {
    budget
        .heaps
        .iter()
        .filter(|h| !h.device_local)
        .map(|h| h.usage)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_stop_default_auto_and_explicit() {
        const G: u64 = 1 << 30;
        const M: u64 = 1 << 20;
        // Default: 12 GiB on every card, as before (8 and 12 GiB cards included).
        for size in [8 * G, 12 * G, 16 * G, 24 * G, 0] {
            assert_eq!(vram_stop_limit(size, None), 12 * G);
        }
        // auto: the heaps' size less 512 MiB.
        assert_eq!(vram_stop_limit(12 * G, Some("auto")), 12 * G - 512 * M);
        assert_eq!(vram_stop_limit(16 * G, Some(" auto ")), 16 * G - 512 * M);
        assert_eq!(vram_stop_limit(256 * M, Some("auto")), 0);
        assert_eq!(vram_stop_limit(0, Some("auto")), 12 * G);
        // A number: that limit, also above the heap; junk and 0 keep the default.
        assert_eq!(vram_stop_limit(16 * G, Some("9728")), 9728 * M);
        assert_eq!(vram_stop_limit(8 * G, Some("20000")), 20000 * M);
        assert_eq!(vram_stop_limit(16 * G, Some("x")), 12 * G);
        assert_eq!(vram_stop_limit(16 * G, Some("0")), 12 * G);
    }

    #[test]
    fn vram_stop_ignores_a_budget_below_the_use() {
        const M: u64 = 1 << 20;
        // RTX 5080 under WDDM: 16 GiB heap, budget 5072 MiB at a use of 5738 MiB. A stop from
        // the budget (5072 - 512 MiB) would stop this run with most of the heap free; neither
        // the default nor auto reads the budget.
        let b = psvi_vk::MemoryBudget {
            heaps: vec![
                psvi_vk::HeapBudget {
                    size: 16 << 30,
                    budget: 5072 * M,
                    usage: 5738 * M,
                    device_local: true,
                    host_visible: true,
                },
                psvi_vk::HeapBudget {
                    size: 32 << 30,
                    budget: 16 << 30,
                    usage: 64 * M,
                    device_local: false,
                    host_visible: true,
                },
            ],
            from_extension: true,
        };
        for mode in [None, Some("auto")] {
            let stop = vram_stop_limit(b.device_local_size(), mode);
            assert!(stop >= 12 << 30, "{mode:?}: {stop}");
            assert!(b.device_local_usage() <= stop);
        }
    }

    #[test]
    fn caps_refuse_huge_counts() {
        assert!(
            check_draw(
                1,
                &DrawArgs::Direct {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0
                }
            )
            .is_ok()
        );
        assert!(
            check_draw(
                1,
                &DrawArgs::Direct {
                    vertex_count: u32::MAX,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0
                }
            )
            .is_err()
        );
        assert!(check_dispatch(1, &[18432, 1, 1]).is_ok());
        assert!(check_dispatch(1, &[552_960, 1, 1]).is_ok());
        assert!(check_dispatch(1, &[1, 65536, 1]).is_err());
        assert!(check_dispatch(1, &[4096, 4096, 1]).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_kernel_watch_runs() {
        let since = std::time::SystemTime::now() - Duration::from_secs(1);
        let h = kernel_hits_since(since);
        assert!(!h.iter().any(|l| l.starts_with("wevtutil")), "{h:?}");
    }
}
