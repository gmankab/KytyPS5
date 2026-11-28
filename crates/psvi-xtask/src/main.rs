//! `psvi-xtask check-deps [--manifest-path <Cargo.toml>] [--strict]`: the dependency-direction
//! check (ARCHITECTURE §4.4). Exit status 1 on a violation (with `--strict` also on
//! unclassified crates and stale exceptions).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("check-deps") {
        eprintln!("usage: psvi-xtask check-deps [--manifest-path <Cargo.toml>] [--strict]");
        return ExitCode::from(2);
    }
    let manifest = args
        .iter()
        .position(|a| a == "--manifest-path")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("Cargo.toml"));
    let strict = args.iter().any(|a| a == "--strict");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    match psvi_xtask::check_workspace(&cargo, &manifest) {
        Ok(r) => {
            print!("{}", r.render());
            let strict_fail =
                strict && (!r.unclassified.is_empty() || !r.stale_exceptions.is_empty());
            if r.ok() && !strict_fail {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("psvi-xtask: {e}");
            ExitCode::FAILURE
        }
    }
}
