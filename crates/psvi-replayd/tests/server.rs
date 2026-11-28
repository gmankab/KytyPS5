//! Replay server: hot reload (two builds of a tiny test backend swapped under the server),
//! deterministic output, A/B, the socket transport, and (if built) the real backend library.

use psvi_capture::Capture;
use psvi_replayd::{Endpoint, Request, Server, transport};
use psvi_trace::convert::{self, ConvertOptions, PageMode};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-replayd-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn dylib_name(stem: &str) -> String {
    format!(
        "{}{stem}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Compiles the mini backend fixture (variant A or B) with rustc.
fn build_mini(out_dir: &Path, variant_b: bool) -> PathBuf {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mini_backend.rs");
    let out = out_dir.join(dylib_name(if variant_b { "mini_b" } else { "mini_a" }));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let mut cmd = Command::new(rustc);
    cmd.args([
        "--edition",
        "2024",
        "--crate-type",
        "cdylib",
        "--crate-name",
        "mini_backend",
        "-C",
        "opt-level=0",
        "-o",
    ])
    .arg(&out)
    .arg(&src);
    if variant_b {
        cmd.args(["--cfg", "variant_b"]);
    }
    let st = cmd.status().expect("run rustc");
    assert!(st.success(), "building the mini backend failed");
    out
}

fn synth_trace(dir: &Path) -> PathBuf {
    psvi_trace::testing::write_synth_capture(&dir.join("capture")).unwrap();
    let cap = Capture::open_with(
        dir.join("capture"),
        &psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        },
    )
    .unwrap();
    let t = dir.join("trace");
    convert::convert(
        &cap,
        &t,
        &ConvertOptions {
            pages: PageMode::Walked,
            threads: 1,
            golden: false,
        },
    )
    .unwrap();
    t
}

fn run(server: &mut Server, trace: &Path, repeat: u32) -> serde_json::Value {
    server
        .handle(Request::Run {
            trace: trace.into(),
            frames: None,
            repeat,
            backend: None,
            segments: false,
            misses_out: None,
            verify_oracle: None,
            config: None,
            load: 0,
        })
        .unwrap()
}

#[test]
fn hot_reload_swaps_builds() {
    let dir = tmp("reload");
    let trace = synth_trace(&dir);
    let a = build_mini(&dir, false);
    let b = build_mini(&dir, true);
    let lib = dir.join(dylib_name("backend_under_test"));
    std::fs::copy(&a, &lib).unwrap();
    let mut server = Server::new(Some(lib.clone()), dir.join("tmp"));

    let r = run(&mut server, &trace, 3);
    assert_eq!(r["backend"]["name"], "mini-A");
    assert_eq!(r["backend"]["generation"], 1);
    assert_eq!(r["deterministic_across_repeats"], true);
    assert_eq!(
        r["counters"]["misses"], 0,
        "the host memory callback serves the walked pages"
    );
    assert_eq!(r["counters"]["events"], 6); // two frames: 3 + 3 events
    let digest_a = r["digest"].clone();

    // Unchanged file: no reload.
    let r = run(&mut server, &trace, 1);
    assert_eq!(r["backend"]["reloaded"], false);
    assert_eq!(r["digest"], digest_a);

    // Overwrite the library like cargo does; the next request runs the new build.
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::copy(&b, &lib).unwrap();
    let r = run(&mut server, &trace, 1);
    assert_eq!(r["backend"]["name"], "mini-B");
    assert_eq!(r["backend"]["reloaded"], true);
    assert_eq!(r["backend"]["generation"], 2);
    assert_ne!(r["digest"], digest_a);

    // And back.
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::copy(&a, &lib).unwrap();
    let r = run(&mut server, &trace, 1);
    assert_eq!(r["backend"]["name"], "mini-A");
    assert_eq!(r["digest"], digest_a);
    // Temp copies are cleaned up (Unix: right after load).
    #[cfg(unix)]
    assert_eq!(std::fs::read_dir(dir.join("tmp")).unwrap().count(), 0);
}

#[test]
fn ab_and_errors() {
    let dir = tmp("ab");
    let trace = synth_trace(&dir);
    let a = build_mini(&dir, false);
    let b = build_mini(&dir, true);
    let mut server = Server::new(None, dir.join("tmp"));
    let r = server
        .handle(Request::Ab {
            trace: trace.clone(),
            a: a.clone(),
            b: b.clone(),
            frames: Some((0, 2)),
            rounds: 3,
        })
        .unwrap();
    assert_eq!(r["outputs_identical"], false);
    assert_eq!(r["wall_ms"]["a"]["n"], 6);
    assert_eq!(r["wall_ms"]["b"]["n"], 6);
    assert_eq!(r["a"]["name"], "mini-A");
    assert_eq!(r["b"]["name"], "mini-B");
    // No default backend, bad frames, same library twice: errors, not panics.
    let (resp, _) = server.handle_line(&json!({"cmd": "run", "trace": trace}).to_string());
    assert_eq!(resp["ok"], false);
    let (resp, _) = server.handle_line(
        &json!({"cmd": "run", "trace": trace, "backend": a, "frames": [1, 5]}).to_string(),
    );
    assert_eq!(resp["ok"], false);
    assert!(
        server
            .handle(Request::Ab {
                trace: trace.clone(),
                a: a.clone(),
                b: a.clone(),
                frames: None,
                rounds: 1
            })
            .is_err()
    );
    let (resp, _) = server.handle_line("garbage");
    assert_eq!(resp["ok"], false);
    let (resp, shutdown) = server.handle_line(r#"{"cmd":"shutdown"}"#);
    assert!(resp["ok"].as_bool().unwrap() && shutdown);
}

#[cfg(unix)]
#[test]
fn socket_round_trip() {
    let dir = tmp("socket");
    let trace = synth_trace(&dir);
    let a = build_mini(&dir, false);
    let sock = std::env::temp_dir().join(format!("psvi-replayd-test-{}.sock", std::process::id()));
    let ep = Endpoint::Unix(sock.clone());
    let ep2 = ep.clone();
    let tmpd = dir.join("tmp");
    let h = std::thread::spawn(move || {
        let mut server = Server::new(Some(a), tmpd);
        transport::serve(&ep2, &mut server, |_| {}).unwrap();
    });
    let mut status = None;
    for _ in 0..200 {
        if let Ok(r) = transport::request(&ep, &json!({"cmd": "status"})) {
            status = Some(r);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(status.unwrap()["ok"], true);
    let r = transport::request(&ep, &json!({"cmd": "run", "trace": trace, "repeat": 2})).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["result"]["backend"]["name"], "mini-A");
    let r = transport::request(&ep, &json!({"cmd": "shutdown"})).unwrap();
    assert_eq!(r["ok"], true);
    h.join().unwrap();
    assert!(!sock.exists());
}

#[test]
fn tcp_fallback_round_trip() {
    let dir = tmp("tcp");
    let trace = synth_trace(&dir);
    let a = build_mini(&dir, false);
    // Find a free port.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let ep = Endpoint::parse(&format!("tcp:127.0.0.1:{port}"));
    let ep2 = ep.clone();
    let tmpd = dir.join("tmp");
    // Requests only after the server is listening: a connect to a loopback port nobody
    // listens on yet can occupy that port (self-connect) and make the server's bind fail.
    let (tx, rx) = std::sync::mpsc::channel();
    let h = std::thread::spawn(move || {
        let mut server = Server::new(Some(a), tmpd);
        transport::serve(&ep2, &mut server, |m| {
            if m.starts_with("listening") {
                let _ = tx.send(());
            }
        })
        .unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("server did not start listening");
    let mut ok = false;
    for _ in 0..200 {
        if let Ok(r) = transport::request(&ep, &json!({"cmd": "run", "trace": trace})) {
            ok = r["ok"] == true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(ok);
    transport::request(&ep, &json!({"cmd": "shutdown"})).unwrap();
    h.join().unwrap();
}

/// The real psvi-backend cdylib, if it was built into this target dir
/// (`cargo build -p psvi-backend`): deterministic across repeats and server instances.
#[test]
fn real_backend_library_is_deterministic() {
    let exe = std::env::current_exe().unwrap();
    let lib = exe
        .parent()
        .and_then(Path::parent)
        .map(|d| d.join(dylib_name("psvi_backend")));
    let Some(lib) = lib.filter(|l| l.exists()) else {
        eprintln!(
            "skipped: psvi-backend cdylib not built in this target dir (cargo build -p psvi-backend)"
        );
        return;
    };
    let dir = tmp("real-backend");
    let trace = synth_trace(&dir);
    let mut digests = Vec::new();
    for i in 0..2 {
        let mut server = Server::new(Some(lib.clone()), dir.join(format!("tmp{i}")));
        let r = run(&mut server, &trace, 3);
        assert_eq!(r["deterministic_across_repeats"], true);
        assert_eq!(r["counters"]["ops.draw"], 3);
        assert_eq!(r["counters"]["ops.dispatch"], 1);
        assert_eq!(r["self_containment"]["segments"], 3);
        assert!(r["verify"].is_null());
        assert_eq!(r["misses"], 0);
        digests.push(r["digest"].clone());
    }
    assert_eq!(digests[0], digests[1]);

    // Verification plumbing: an (empty) oracle dump is compared in the loop; a missing one is
    // an error, not a crash. The real comparison is the env-gated `oracle_regression` test.
    let mut server = Server::new(Some(lib.clone()), dir.join("tmp-verify"));
    let empty = dir.join("empty-oracle");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::write(empty.join("ops.bin"), b"").unwrap();
    let r = server
        .handle(Request::Verify {
            trace: trace.clone(),
            oracle: empty,
            frames: None,
            repeat: 1,
            backend: None,
            config: Some(json!({"scan": {"self_containment": false}})),
            load: 1,
        })
        .unwrap();
    assert_eq!(r["load"]["threads"], 1, "{r}");
    assert!(r["load"]["work_units"].as_u64().is_some());
    assert_eq!(r["verify"]["ok"], false);
    assert_eq!(r["verify"]["oracle_ops"], 0);
    assert_eq!(r["verify"]["op_mismatches"], 4, "{r}");
    assert_eq!(r["self_containment"]["checked"], false);
    let e = server.handle(Request::Verify {
        trace,
        oracle: dir.join("no-such-oracle"),
        frames: None,
        repeat: 1,
        backend: None,
        config: None,
        load: 0,
    });
    assert!(e.is_err());
}
