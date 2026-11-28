//! The dependency-direction check: on synthetic metadata, and on this workspace.

use psvi_xtask::{check_metadata, check_workspace};
use serde_json::json;
use std::path::Path;

fn pkg(name: &str, deps: &[(&str, Option<&str>)]) -> serde_json::Value {
    json!({
        "name": name,
        "dependencies": deps.iter().map(|(d, k)| json!({"name": d, "kind": k})).collect::<Vec<_>>(),
    })
}

#[test]
fn flags_upward_and_sideways_edges() {
    let meta = json!({"packages": [
        pkg("psvi-pm4", &[("psvi-scan", None)]),             // format -> stage: violation
        pkg("psvi-scan", &[("psvi-pm4", None), ("psvi-ir", None), ("psvi-sync", None)]), // stage -> stage
        pkg("psvi-ir", &[]),
        pkg("psvi-sync", &[]),
        pkg("psvi-vk", &[("psvi-sync", None), ("psvi-scan", Some("dev"))]), // device -> stage; dev ignored
        pkg("psvi-backend", &[("psvi-vk", None), ("psvi-scan", None), ("serde", None)]),
        pkg("psvi-cli", &[("psvi-backend", Some("build"))]),
        pkg("psvi-newcrate", &[("psvi-pm4", None)]),
    ]});
    let r = check_metadata(&meta).unwrap();
    let v: Vec<String> = r
        .failures()
        .map(|v| format!("{}->{}", v.krate, v.dep))
        .collect();
    assert_eq!(
        v,
        [
            "psvi-pm4->psvi-scan",
            "psvi-scan->psvi-sync",
            "psvi-vk->psvi-sync"
        ]
    );
    assert!(!r.ok());
    assert_eq!(r.unclassified, ["psvi-newcrate"]);
    assert!(
        r.render()
            .contains("VIOLATION (new): psvi-vk (layer 2 device) depends on psvi-sync")
    );
}

#[test]
fn tracked_violations_still_fail_the_check_and_stale_ones_are_listed() {
    let meta = json!({"packages": [
        pkg("psvi-resolve", &[("psvi-shader", None)]),
        pkg("psvi-shader", &[]),
        pkg("psvi-compile", &[]),
        pkg("psvi-backend", &[("psvi-vk", None)]),
        pkg("psvi-vk", &[]),
        pkg("psvi-cache", &[("psvi-vk", None)]), // stage -> device: allowed now
    ]});
    let r = check_metadata(&meta).unwrap();
    assert!(!r.ok(), "{}", r.render());
    assert!(r.no_new_violations(), "{}", r.render());
    assert_eq!(r.violations.len(), 1);
    assert_eq!(r.violations[0].tracked.map(|t| t.0), Some("RESOLVE2"));
    // psvi-resolve no longer uses psvi-guestmap here, psvi-compile none of its exceptions.
    assert!(
        r.stale_exceptions
            .contains(&("psvi-resolve", "psvi-guestmap"))
    );
    assert!(
        r.stale_exceptions
            .contains(&("psvi-compile", "psvi-shader"))
    );
}

/// The real workspace (the one this crate is built in) must have no unexplained violation.
#[test]
fn workspace_dependency_direction() {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    let r = match check_workspace(&cargo, &manifest) {
        Ok(r) => r,
        Err(e) => {
            // Another crate's half-written manifest must not hide this crate's own tests.
            eprintln!("skipped: workspace metadata unavailable: {e}");
            return;
        }
    };
    eprint!("{}", r.render());
    // Tracked violations fail `check-deps` (ARCHITECTURE allows none) but not this test; a
    // violation not in OPEN_VIOLATIONS does.
    assert!(r.no_new_violations(), "{}", r.render());
}
