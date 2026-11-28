//! `psvi-replayd`: the replay server. Keeps traces mapped and the backend library loaded;
//! reloads the library when its file changes (checked at every request).

#![forbid(unsafe_code)]

use psvi_replayd::{Endpoint, Server, transport};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: psvi-replayd [--socket unix:<path>|tcp:127.0.0.1:<port>] [--backend <libpsvi_backend.so>] [--trace <trace dir>]... [--temp-dir <dir>] [--keep-lib-copies]";

fn main() -> ExitCode {
    let t0 = Instant::now();
    let mut ep = Endpoint::default_endpoint();
    let mut backend: Option<PathBuf> = None;
    let mut traces: Vec<PathBuf> = Vec::new();
    let mut temp_dir = std::env::temp_dir().join(format!("psvi-replayd-{}", std::process::id()));
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let keep_copies = match args.iter().position(|a| a == "--keep-lib-copies") {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    };
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned();
        match (args[i].as_str(), v) {
            ("--socket", Some(v)) => ep = Endpoint::parse(&v),
            ("--backend", Some(v)) => backend = Some(v.into()),
            ("--trace", Some(v)) => traces.push(v.into()),
            ("--temp-dir", Some(v)) => temp_dir = v.into(),
            _ => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }
    let mut server = Server::new(backend.clone(), temp_dir.clone());
    server.keep_lib_copies = keep_copies;
    let mut detail = Vec::new();
    for t in &traces {
        match server.load_trace(t) {
            Ok((_, ms)) => detail.push(format!("trace {ms:.1} ms")),
            Err(e) => {
                eprintln!("psvi-replayd: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(b) = &backend {
        let t = Instant::now();
        if let Err(e) = server.load_backend(b) {
            eprintln!("psvi-replayd: {e}");
            return ExitCode::FAILURE;
        }
        detail.push(format!("backend {:.1} ms", t.elapsed().as_secs_f64() * 1e3));
    }
    eprintln!(
        "psvi-replayd: ready on {ep} in {:.1} ms ({})",
        t0.elapsed().as_secs_f64() * 1e3,
        detail.join(", ")
    );
    let r = transport::serve(&ep, &mut server, |m| eprintln!("psvi-replayd: {m}"));
    let _ = std::fs::remove_dir_all(&temp_dir);
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("psvi-replayd: {e}");
            ExitCode::FAILURE
        }
    }
}
