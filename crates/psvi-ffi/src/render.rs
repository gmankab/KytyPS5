//! Live rendering switch for drive mode: `PSVI_RENDER=1` renders the title through the shared
//! path (`psvi_backend::render::Renderer` behind `psvi_backend::chain::RenderSlot`). OFF by
//! default; with the switch on, drive mode starts only when every precondition holds, otherwise
//! [`Runtime::start_with`](crate::Runtime::start_with) fails with the full list (fail loud: the
//! emulator gets an error, never a silently unrendered or wrongly rendered frame).
//!
//! Environment:
//! - `PSVI_RENDER` = `0` / unset (off, default) or `1` (on).
//! - `PSVI_RENDER_GPU_DEPENDENT` = `refuse` (only accepted value, also the default): ops whose
//!   walk read GPU-written memory (`ShaderWork::gpu_dependent`) go to the safe lane and taint
//!   what they write, so no shader variant chosen from stale memory can run. The offline-only
//!   shortcuts (late-memory re-resolve, oracle module checks, trace seeds) do not exist here.
//! - `PSVI_RENDER_UNIT_OPS` = largest planning unit in ops (default 4096).
//! - `PSVI_ALLOW_REAL_GPU=1` and `PSVI_SHADER_STORE` (the translator's store) are required.

/// Settings of the live renderer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderConfig {
    pub unit_ops: usize,
    pub store: std::path::PathBuf,
}

/// The switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderSwitch {
    Off,
    On(RenderConfig),
}

/// What the live path lacks today for rendering, each a hard precondition of `PSVI_RENDER=1`
/// (removed from this list as the pieces land).
pub const MISSING: &[&str] = &[
    "live shader mappings: the drive intake carries (address, type, code bytes) of a shader \
     registration; resolve needs the user-data header pointer, input semantics and scratch size \
     (psvi_resolve::derive::ShaderMapping) -> emulator ABI v5 (registration record) or a reader \
     of the shader header in guest memory",
    "live resolve slot: psvi_resolve::stage::ResolveStage::run over the live memory \
     (GuestReader/GuestBytes/TableReader adapters of LiveMemory) as a chain ResolveSlot, with \
     the register facts of render::RegFacts taken from resolve's snapshot store",
    "pipelines: a host PipelineSource over psvi-compile's service (first-seen policy Wait) on a \
     psvi_pipeline::device::PipelineDevice adopting the rendering context",
    "presentation: psvi-window owns its own device; rendered flip targets live on the rendering \
     device (present from the rendering context or share the image; REVIEW-2 D10), and the flip \
     buffer address of a FlipRequest (video-out registration) is not in the drive table",
    "completion: drive mode completes host ops right after scan (CompleteStage::run_scan); with \
     rendering they must wait for the unit's timeline value (Chain::complete, or a synchronous \
     wait per released batch as a first step)",
];

/// Reads the switch from the environment. Errors on values that are not accepted.
pub fn from_env() -> Result<RenderSwitch, String> {
    parse(|k| std::env::var(k).ok())
}

fn parse(get: impl Fn(&str) -> Option<String>) -> Result<RenderSwitch, String> {
    match get("PSVI_RENDER").as_deref() {
        None | Some("") | Some("0") => return Ok(RenderSwitch::Off),
        Some("1") => {}
        Some(v) => return Err(format!("PSVI_RENDER={v}: expected 0 or 1")),
    }
    match get("PSVI_RENDER_GPU_DEPENDENT").as_deref() {
        None | Some("") | Some("refuse") => {}
        Some(v) => {
            return Err(format!(
                "PSVI_RENDER_GPU_DEPENDENT={v}: only `refuse` is allowed live (no late memory, \
                 no oracle: a GPU-dependent walk could select a wrong shader variant)"
            ));
        }
    }
    let unit_ops = match get("PSVI_RENDER_UNIT_OPS") {
        None => 4096,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("PSVI_RENDER_UNIT_OPS={v}: expected a positive number"))?,
    };
    let store = get("PSVI_SHADER_STORE")
        .map(std::path::PathBuf::from)
        .ok_or("PSVI_RENDER=1 needs PSVI_SHADER_STORE (the translator's store)")?;
    Ok(RenderSwitch::On(RenderConfig { unit_ops, store }))
}

/// Checks every precondition of live rendering; `Err` lists all that fail.
pub fn preflight(cfg: &RenderConfig) -> Result<(), Vec<String>> {
    let mut missing: Vec<String> = Vec::new();
    if std::env::var(psvi_vk_allow_env()).ok().as_deref() != Some("1") {
        missing.push(format!("{}=1 (real GPU) is not set", psvi_vk_allow_env()));
    }
    if !cfg.store.is_dir() {
        missing.push(format!(
            "PSVI_SHADER_STORE {} is not a directory",
            cfg.store.display()
        ));
    }
    missing.extend(MISSING.iter().map(|s| (*s).to_string()));
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

fn psvi_vk_allow_env() -> &'static str {
    "PSVI_ALLOW_REAL_GPU"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(kv: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| kv.iter().find(|(a, _)| *a == k).map(|(_, v)| (*v).to_string())
    }

    #[test]
    fn off_by_default_and_strict_values() {
        assert_eq!(parse(env(&[])), Ok(RenderSwitch::Off));
        assert_eq!(parse(env(&[("PSVI_RENDER", "0")])), Ok(RenderSwitch::Off));
        assert!(parse(env(&[("PSVI_RENDER", "yes")])).is_err());
        assert!(parse(env(&[("PSVI_RENDER", "1")])).is_err(), "needs the store");
        assert!(
            parse(env(&[
                ("PSVI_RENDER", "1"),
                ("PSVI_SHADER_STORE", "/x"),
                ("PSVI_RENDER_GPU_DEPENDENT", "render")
            ]))
            .is_err(),
            "GPU-dependent ops can only be refused live"
        );
        let on = parse(env(&[("PSVI_RENDER", "1"), ("PSVI_SHADER_STORE", "/x")])).unwrap();
        assert_eq!(
            on,
            RenderSwitch::On(RenderConfig {
                unit_ops: 4096,
                store: "/x".into()
            })
        );
    }

    #[test]
    fn preflight_lists_what_is_missing() {
        let e = preflight(&RenderConfig {
            unit_ops: 1,
            store: "/nonexistent".into(),
        })
        .unwrap_err();
        assert!(e.len() >= MISSING.len());
    }
}
