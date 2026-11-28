//! The layer table of ARCHITECTURE §4.4, in one place. Edit this file when a crate is added.
//!
//! | Layer | May depend on |
//! |---|---|
//! | 0 formats | nothing of ours (except the format edges in [`SAME_LAYER_EDGES`]) |
//! | 1 contracts | layer 0 (and `psvi-host` -> `psvi-ir`) |
//! | 2 stages | layers 0-1; never each other |
//! | 3 platform | layer 0 (and the wrapper edges below) |
//! | 4 assembly | layers 0-3 (the table names 1-3; layer 0 is reachable through them anyway) |
//! | 5 tools | everything |

pub const LAYER_NAMES: [&str; 6] = [
    "formats",
    "contracts",
    "stages",
    "platform",
    "assembly",
    "tools",
];

/// Workspace crate -> layer.
pub const LAYERS: &[(&str, u8)] = &[
    // 0. Formats
    ("psvi-pm4", 0),
    ("psvi-capture", 0),
    ("psvi-trace", 0),
    ("psvi-desc", 0),
    ("psvi-detile", 0),
    // 1. Contracts
    ("psvi-ir", 1),
    ("psvi-host", 1),
    ("psvi-title", 1),
    ("psvi-stats", 1),
    // 2. Stages
    ("psvi-scan", 2),
    ("psvi-resolve", 2),
    ("psvi-plan", 2),
    ("psvi-record", 2),
    ("psvi-sync", 2),
    ("psvi-compile", 2),
    ("psvi-cache", 2),
    ("psvi-coherence", 2),
    // 3. Platform
    ("psvi-vk", 3),
    ("psvi-shader-sys", 3),
    ("psvi-shader", 3),
    ("psvi-guestmap", 3),
    ("psvi-pipeline", 3),
    ("psvi-present", 3),
    ("psvi-gputime", 3),
    // 4. Assembly
    ("psvi-backend", 4),
    ("psvi-ffi", 4),
    // 5. Tools
    ("psvi-replayd", 5),
    ("psvi-cli", 5),
    ("psvi-gpustat", 5),
    ("psvi-xtask", 5),
];

/// Layers each layer may depend on.
pub fn allowed_layers(layer: u8) -> &'static [u8] {
    match layer {
        0 => &[],
        1 => &[0],
        2 => &[0, 1],
        3 => &[0],
        4 => &[0, 1, 2, 3],
        _ => &[0, 1, 2, 3, 4],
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
        "psvi-shader",
        "psvi-shader-sys",
        "safe wrapper over the raw bindings",
    ),
    (
        "psvi-gputime",
        "psvi-vk",
        "timing on top of the Vulkan wrapper",
    ),
    (
        "psvi-pipeline",
        "psvi-vk",
        "translator output to Vulkan objects",
    ),
    (
        "psvi-pipeline",
        "psvi-shader",
        "translator output to Vulkan objects",
    ),
    (
        "psvi-present",
        "psvi-vk",
        "swapchain on top of the Vulkan wrapper",
    ),
];

/// Violations that exist and are reported but do not fail the check yet: (crate, dependency,
/// note). Each entry is debt for the crate's owner; the check reports entries that no longer
/// occur so they can be removed.
pub const KNOWN_EXCEPTIONS: &[(&str, &str, &str)] = &[
    (
        "psvi-resolve",
        "psvi-shader",
        "stage uses the translator directly; §4.4 wants it behind psvi-host's ShaderTranslation",
    ),
    (
        "psvi-resolve",
        "psvi-guestmap",
        "stage maps guest memory itself; §4.4 wants guest memory behind psvi-host",
    ),
    (
        "psvi-compile",
        "psvi-shader",
        "compile service calls the translator directly (platform crate)",
    ),
    (
        "psvi-compile",
        "psvi-pipeline",
        "compile service builds Vulkan pipelines (platform crate)",
    ),
];

pub fn layer_of(name: &str) -> Option<u8> {
    LAYERS.iter().find(|(n, _)| *n == name).map(|(_, l)| *l)
}
