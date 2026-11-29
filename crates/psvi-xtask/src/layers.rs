//! The layer table of ARCHITECTURE §4.4 (revised after REVIEW-1), in one place. Edit this file
//! when a crate is added.
//!
//! | Layer | May depend on |
//! |---|---|
//! | 0 formats | nothing of ours (except the format edges in [`SAME_LAYER_EDGES`]) |
//! | 1 contracts | layer 0 (and `psvi-host` -> `psvi-ir`) |
//! | 2 device | layers 0-1 (and the wrapper edges below) |
//! | 3 stages | layers 0-2; never each other (only through `psvi-ir` / `psvi-host`) |
//! | 4 assembly | layers 0-3 |
//! | 5 hosts and tools | everything (the translator and guest mapping live here, in the
//! long-lived host process) |

pub const LAYER_NAMES: [&str; 6] = [
    "formats",
    "contracts",
    "device",
    "stages",
    "assembly",
    "hosts",
];

/// Workspace crate -> layer (ARCHITECTURE §4.4 table).
pub const LAYERS: &[(&str, u8)] = &[
    // 0. Formats
    ("psvi-pm4", 0),
    ("psvi-capture", 0),
    ("psvi-trace", 0),
    ("psvi-oracle", 0),
    ("psvi-shc-decode", 0),
    ("psvi-shc-ir", 0),
    ("psvi-shc-translate", 0),
    ("psvi-shc-plan", 0),
    ("psvi-shc-spirv", 0),
    // 1. Contracts
    ("psvi-ir", 1),
    ("psvi-host", 1),
    ("psvi-title", 1),
    // 2. Device
    ("psvi-vk", 2),
    ("psvi-pipeline", 2),
    ("psvi-desc", 2),
    ("psvi-detile", 2),
    ("psvi-imageheap-core", 2),
    // 3. Stages
    ("psvi-scan", 3),
    ("psvi-resolve", 3),
    ("psvi-plan", 3),
    ("psvi-record", 3),
    ("psvi-sync", 3),
    ("psvi-compile", 3),
    ("psvi-cache", 3),
    ("psvi-coherence", 3),
    ("psvi-present", 3),
    ("psvi-gputime", 3),
    ("psvi-stats", 3),
    ("psvi-imageheap", 3),
    // 4. Assembly
    ("psvi-backend", 4),
    // 5. Hosts and tools
    ("psvi-ffi", 5),
    ("psvi-replayd", 5),
    ("psvi-cli", 5),
    ("psvi-verify", 5),
    ("psvi-shader-sys", 5),
    ("psvi-shader", 5),
    ("psvi-shc", 5),
    ("psvi-guestmap", 5),
    ("psvi-gpustat", 5),
    ("psvi-xtask", 5),
    ("psvi-chainprobe", 5),
    ("psvi-firstpix", 5),
    ("psvi-window", 5),
    ("psvi-shc-sem", 5),
    ("psvi-gpudep", 5),
    ("psvi-shc-review", 5),
    ("psvi-shc-gpu", 5),
];

/// Layers each layer may depend on.
pub fn allowed_layers(layer: u8) -> &'static [u8] {
    match layer {
        0 => &[],
        1 => &[0],
        2 => &[0, 1],
        3 => &[0, 1, 2],
        4 => &[0, 1, 2, 3],
        _ => &[0, 1, 2, 3, 4, 5],
    }
}

/// Edges inside one layer that the design allows: (crate, dependency, why).
pub const SAME_LAYER_EDGES: &[(&str, &str, &str)] = &[
    (
        "psvi-capture",
        "psvi-pm4",
        "a capture view is the walker's command memory",
    ),
    ("psvi-trace", "psvi-capture", "the converter reads captures"),
    (
        "psvi-trace",
        "psvi-pm4",
        "the converter walks the command chain",
    ),
    (
        "psvi-host",
        "psvi-ir",
        "host traits carry the intake event defined in the contract crate",
    ),
    (
        "psvi-pipeline",
        "psvi-vk",
        "pipelines and layouts on top of the Vulkan wrapper (one GPU-object lifetime model)",
    ),
    (
        "psvi-desc",
        "psvi-detile",
        "descriptor decoding shares the tiling tables",
    ),
    (
        "psvi-shc-ir",
        "psvi-shc-decode",
        "shader IR carries decoded ISA opcodes and image dimensions",
    ),
    (
        "psvi-shc-translate",
        "psvi-shc-decode",
        "ISA-to-IR translator consumes decoded instructions",
    ),
    (
        "psvi-shc-translate",
        "psvi-shc-ir",
        "ISA-to-IR translator builds and optimizes shader IR",
    ),
    (
        "psvi-shc-plan",
        "psvi-shc-ir",
        "resource plan is compiled from IR resource tables",
    ),
    (
        "psvi-shc-spirv",
        "psvi-shc-ir",
        "SPIR-V emitter lowers optimized shader IR",
    ),
];

/// Violations that exist today. They are NOT allowed by ARCHITECTURE: each one fails
/// `check-deps` and names the owner who must remove it: (crate, dependency, owner, fix). The
/// workspace test fails only on violations missing from this list (new debt), and reports
/// entries that no longer occur so they can be removed.
pub const OPEN_VIOLATIONS: &[(&str, &str, &str, &str)] = &[
    (
        "psvi-coherence",
        "psvi-cache",
        "COHERENCE",
        "move the Coherence trait (cache coherence.rs) into psvi-host; coherence implements it, cache consumes it, psvi-backend wires them",
    ),
    (
        "psvi-compile",
        "psvi-shader",
        "unowned (was COMPILE)",
        "replace ModuleTranslator/LibraryTranslator by psvi_host::ShaderTranslator; the library implementation moves to the host (psvi-replayd / psvi-ffi)",
    ),
    (
        "psvi-imageheap",
        "psvi-shader",
        "IMAGEHEAP",
        "heap kinds through psvi_host::ShaderTranslator (host-implemented), like resolve",
    ),
    (
        "psvi-imageheap-core",
        "psvi-shader",
        "FRAME5",
        "heap request/view types and the heap-kind rule move to psvi-ir (or behind psvi_host::ShaderTranslator); the CPU mirror then needs no translator crate",
    ),
    (
        "psvi-record",
        "psvi-compile",
        "RECORD",
        "take pipelines as handles from the backend (pipeline slots behind a trait / psvi-ir type), not from the compile crate",
    ),
    (
        "psvi-record",
        "psvi-gputime",
        "RECORD",
        "timing categories / query pools handed in by psvi-backend",
    ),
    (
        "psvi-record",
        "psvi-plan",
        "RECORD",
        "use psvi_ir::plan::{input, output} (the plan types moved there)",
    ),
    (
        "psvi-record",
        "psvi-sync",
        "RECORD",
        "label scheduling belongs to submit/complete in psvi-backend (LabelTarget from PlanInput::label_of)",
    ),
    (
        "psvi-resolve",
        "psvi-guestmap",
        "RESOLVE4",
        "harness modules (run, chain, census, oracle, bin) to a host/tool crate; the stage reads guest memory through psvi_host::GuestMemory (GuestMapping::AtGuestAddress for the walker)",
    ),
    (
        "psvi-resolve",
        "psvi-scan",
        "RESOLVE4",
        "harness-only: move with the harness to a tool crate",
    ),
    (
        "psvi-resolve",
        "psvi-shader",
        "RESOLVE4",
        "call the translator through psvi_host::ShaderTranslator (host-implemented)",
    ),
];

pub fn layer_of(name: &str) -> Option<u8> {
    LAYERS.iter().find(|(n, _)| *n == name).map(|(_, l)| *l)
}
