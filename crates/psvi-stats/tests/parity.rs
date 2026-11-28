//! Output compatibility with the reference emulator's tooling.
//!
//! A simulated run drives the registry, the [`PerfSummary`] reporter and the [`Toggles`]
//! reader with a fake clock. Each A/B arm changes the per-second rates of the simulated work,
//! and the arms are switched by writing the toggle file the way the reference scripts write it.
//! The log is then fed to the scripts' own parsing code:
//!
//! - `abrun.sh`: its embedded python block (extracted from the script at test time, run with
//!   `python3 -I -`), which reads `out.txt` and `arms.txt`;
//! - `abrun_multi.sh --report <dir>` (the script itself, report mode);
//! - `replay.sh` line 48 (the grep pipeline over the `PerfSummary total` line);
//! - `abrun_multi.sh` `content()` and `abrun.sh`'s `echo "$G=$v"` for the toggle files.
//!
//! The scripts are read-only references; their directory comes from `PSVI_KYTY_TOOLS` (tests
//! skip with a message when it is unset). Without it, `rust_port_*` re-implements the regexes
//! (abrun.sh python block line `re.match(r'PerfSummary t=(\d+) secs=([\d.]+) (.*)'`,
//! abrun_multi.sh `report()` `(.*?)(?: \| |$)`) and checks the same values.

use std::path::{Path, PathBuf};
use std::process::Command;

use psvi_stats::{CostSample, PerfSummary, Registry, Toggles};

fn tools_dir() -> Option<PathBuf> {
    match std::env::var_os("PSVI_KYTY_TOOLS") {
        Some(d) if !d.is_empty() => Some(PathBuf::from(d)),
        _ => {
            eprintln!(
                "skipped: PSVI_KYTY_TOOLS (directory with abrun.sh, abrun_multi.sh, replay.sh) is unset"
            );
            None
        }
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("psvi-stats-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Per-second work of one arm.
#[derive(Clone, Copy, Debug)]
struct Rates {
    flips: u64,
    draws: u64,
    dispatches: u64,
    barriers: u64,
    rb_wait_us: u64,
    gpu_ms: u64,
    instr: u64,
}

const ARM0: Rates = Rates {
    flips: 3,
    draws: 1200,
    dispatches: 600,
    barriers: 150,
    rb_wait_us: 3000,
    gpu_ms: 60,
    instr: 90_000_000,
};
const ARM1: Rates = Rates {
    flips: 3,
    draws: 1200,
    dispatches: 600,
    barriers: 90,
    rb_wait_us: 1500,
    gpu_ms: 45,
    instr: 60_000_000,
};

/// Simulates `seconds` of a run. `switch(t, toggle_path)` is called right after each summary
/// line (and at t=0) and may rewrite the toggle file; the simulated feature reads toggle
/// `toggle` through [`Toggles`] (ticked every simulated 0.25 s) and picks ARM1 when it is 1.
fn simulate(
    dir: &Path,
    period: u32,
    seconds: u64,
    toggle: &str,
    mut switch: impl FnMut(u64, &Path),
) -> String {
    let toggle_file = dir.join("run.toggles");
    std::fs::write(&toggle_file, "").unwrap();
    switch(0, &toggle_file);
    let reg = Registry::new();
    let flips = reg.counter("flips").unwrap();
    let draws = reg.counter("draws").unwrap();
    let dispatches = reg.counter("dispatches").unwrap();
    let barriers = reg.counter("barriers").unwrap();
    let rb_wait = reg.counter("rb_wait_us").unwrap();
    // PSVI's own stage counters ride along in the same line.
    let scan = reg.stage("scan").unwrap();
    let mut toggles = Toggles::new(Some(&toggle_file));
    let mut cost = CostSample {
        gpu_cpu_ms: Some(0.0),
        gpu_instr_user: Some(0),
        gpu_instr_kernel: Some(0),
        ..Default::default()
    };
    let mut summary = PerfSummary::new(reg.clone(), period, 0.0, cost);
    let mut out =
        String::from("PerfSummary: GPU thread tid 1, instruction counters: user on, kernel on\n");
    for q in 0..seconds * 4 {
        let now = q as f64 * 0.25;
        if let Some(text) = toggles.tick(now) {
            out += &format!("Runtime toggles: {text}\n");
        }
        if q % 4 == 0 {
            // One simulated second of work at the rates of the arm the toggle selects.
            let r = if toggles.snapshot().get(toggle) {
                ARM1
            } else {
                ARM0
            };
            flips.add(r.flips);
            draws.add(r.draws);
            dispatches.add(r.dispatches);
            barriers.add(r.barriers);
            rb_wait.add(r.rb_wait_us);
            scan.record(r.draws + r.dispatches, 1000);
            cost.gpu_cpu_ms = Some(cost.gpu_cpu_ms.unwrap() + r.gpu_ms as f64);
            cost.gpu_instr_user = Some(cost.gpu_instr_user.unwrap() + r.instr);
            cost.gpu_instr_kernel = Some(cost.gpu_instr_kernel.unwrap() + r.instr / 100);
        }
        let end = (q + 1) as f64 * 0.25;
        if let Some(line) = summary.tick(end, || cost) {
            out += &line;
            let t: u64 = line["PerfSummary t=".len()..]
                .split(' ')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            switch(t, &toggle_file);
        }
    }
    out += &summary.total(seconds as f64, cost).unwrap();
    std::fs::write(dir.join("out.txt"), &out).unwrap();
    out
}

fn bash(script: &str, envs: &[(&str, &Path)]) -> String {
    let mut c = Command::new("bash");
    c.arg("-c").arg(script);
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().expect("bash");
    assert!(
        o.status.success(),
        "bash failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

/// Expected abrun_multi figures of one arm: (gpu_cpu ms/f, instr/op, Ginstr/s, barr/f, fps,
/// cb_wait ms/f, ops/f), from the rates (all intervals of an arm are identical).
fn multi_expect(r: Rates) -> [f64; 7] {
    let ops = (r.draws + r.dispatches) as f64;
    let f = r.flips as f64;
    [
        r.gpu_ms as f64 / f,
        r.instr as f64 / ops,
        r.instr as f64 / r.gpu_ms as f64 * 1e3 / 1e9,
        r.barriers as f64 / f,
        f,
        r.rb_wait_us as f64 / 1e3 / f,
        ops / f,
    ]
}

/// The abrun_multi switch schedule for arms [baseline, x=1] (START 50, PERIOD 20), as its
/// switcher writes it: "t label changed".
fn multi_switch(arms_txt: PathBuf) -> impl FnMut(u64, &Path) {
    let arms = ["baseline", "flip_test=1"];
    let (mut k, mut next, mut prev) = (0usize, 50u64, String::new());
    move |t: u64, toggle_file: &Path| {
        if t == 0 || t < next {
            return;
        }
        let n = arms.len();
        let r = k / n;
        let mut j = k % n;
        if r % 2 == 1 {
            j = n - 1 - j;
        }
        let lab = arms[j];
        let ch = if lab == prev || (prev.is_empty() && lab == arms[0]) {
            0
        } else {
            1
        };
        // content(): baseline = empty file, else the arm with ',' -> '\n'.
        let content = if lab == "baseline" {
            String::new()
        } else {
            lab.replace(',', "\n") + "\n"
        };
        std::fs::write(toggle_file, content).unwrap();
        let mut a = std::fs::read_to_string(&arms_txt).unwrap_or_default();
        a += &format!("{t} {lab} {ch}\n");
        std::fs::write(&arms_txt, a).unwrap();
        prev = lab.into();
        k += 1;
        next = t + 20;
    }
}

fn close(a: f64, b: f64, decimals: i32) -> bool {
    (a - b).abs() <= 0.5 * 10f64.powi(-decimals) + 1e-9
}

#[test]
fn abrun_multi_report_reads_psvi_log() {
    let Some(tools) = tools_dir() else { return };
    let dir = temp_dir("multi");
    simulate(
        &dir,
        5,
        180,
        "flip_test",
        multi_switch(dir.join("arms.txt")),
    );
    let report = bash(
        &format!(
            "bash {} --report \"$RUN\"",
            tools.join("abrun_multi.sh").display()
        ),
        &[("RUN", &dir)],
    );
    eprintln!("{report}");
    let mut rows = 0;
    for line in report.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let expect = match f.first() {
            Some(&"baseline") => multi_expect(ARM0),
            Some(&"flip_test=1") => multi_expect(ARM1),
            _ => continue,
        };
        if f.len() != 9 {
            continue;
        }
        rows += 1;
        assert!(
            f[1].parse::<u32>().unwrap() >= 2,
            "too few intervals kept: {line}"
        );
        let got: Vec<f64> = f[2..9].iter().map(|v| v.parse().unwrap()).collect();
        let decimals = [2, 0, 2, 0, 1, 2, 0];
        for i in 0..7 {
            assert!(
                close(got[i], expect[i], decimals[i]),
                "column {i}: {line} vs {expect:?}"
            );
        }
    }
    assert_eq!(rows, 2, "both arms in the report");
    assert!(!report.contains("dropped with under 500 draws/s"));
}

#[test]
fn abrun_python_block_reads_psvi_log() {
    let Some(tools) = tools_dir() else { return };
    let script = std::fs::read_to_string(tools.join("abrun.sh")).unwrap();
    let start = script.find("<<'PY'\n").expect("python block") + "<<'PY'\n".len();
    let end = start + script[start..].find("\nPY\n").expect("python block end");
    let python = &script[start..end];
    let dir = temp_dir("abrun");
    // abrun.sh: "$G=0" at start (and "0 0" in arms), flips at START=60 then every PERIOD=20 s.
    let arms_txt = dir.join("arms.txt");
    std::fs::write(&arms_txt, "0 0\n").unwrap();
    let mut v = 0;
    let mut next = 60;
    simulate(&dir, 10, 180, "flip_test", |t, toggle_file| {
        if t == 0 {
            bash(
                "echo \"$G=0\" > \"$F\"",
                &[("G", Path::new("flip_test")), ("F", toggle_file)],
            );
            return;
        }
        if t < next {
            return;
        }
        v = 1 - v;
        // The script's own write: echo "$G=$v" > $F.tmp && mv $F.tmp $F
        let g = format!("flip_test={v}");
        bash(
            "echo \"$L\" > \"$F.tmp\" && mv \"$F.tmp\" \"$F\"",
            &[("L", Path::new(&g)), ("F", toggle_file)],
        );
        let mut a = std::fs::read_to_string(&arms_txt).unwrap();
        a += &format!("{t} {v}\n");
        std::fs::write(&arms_txt, a).unwrap();
        next = t + 20;
    });
    let o = Command::new("python3")
        .args(["-I", "-", dir.to_str().unwrap(), "flip_test"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(python.as_bytes())?;
            c.wait_with_output()
        })
        .expect("python3");
    let out = String::from_utf8(o.stdout).unwrap();
    eprintln!("{out}");
    assert!(o.status.success());
    for (arm, r) in [(0, ARM0), (1, ARM1)] {
        let line = out
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("flip_test={arm}: ")))
            .expect("arm line");
        assert!(!line.contains("no complete intervals"), "{line}");
        let ops = (r.draws + r.dispatches) as f64;
        let num = |key: &str| -> f64 {
            let at = line.find(key).unwrap() + key.len();
            line[at..]
                .trim_start()
                .split([',', ' '])
                .next()
                .unwrap()
                .parse()
                .unwrap()
        };
        assert!(
            close(num("gpu_instr_user/op"), r.instr as f64 / ops, 0),
            "{line}"
        );
        assert!(
            close(num("gpu_cpu_us/op"), r.gpu_ms as f64 * 1e3 / ops, 1),
            "{line}"
        );
        assert!(close(num("ops/interval"), ops * 10.0, 0), "{line}");
    }
    let change = out
        .lines()
        .find(|l| l.contains("change with flip_test=1"))
        .expect("change line");
    let want = 100.0 * (ARM1.instr as f64 - ARM0.instr as f64) / ARM0.instr as f64;
    assert!(change.contains(&format!("{want:+.1}%")), "{change}");
}

#[test]
fn replay_sh_total_grep_reads_psvi_log() {
    let Some(tools) = tools_dir() else { return };
    let script = std::fs::read_to_string(tools.join("replay.sh")).unwrap();
    let line = script
        .lines()
        .find(|l| l.starts_with("grep -a '^PerfSummary total'"))
        .expect("line 48");
    let pipeline = &line[..line.find("; echo").unwrap()];
    let dir = temp_dir("replay");
    simulate(&dir, 10, 30, "unused", |_, _| {});
    let got = bash(pipeline, &[("O", &dir)]);
    // 30 s at ARM0 rates. "dispatches=" also matches inside "indirect_dispatches=" (the
    // reference grep does the same on KytyPS5 logs).
    let r = ARM0;
    let want = format!(
        "total t=30 flips={} draws={} dispatches={} dispatches=0 gpu_cpu_ms={} gpu_instr_user={} ",
        30 * r.flips,
        30 * r.draws,
        30 * r.dispatches,
        30 * r.gpu_ms,
        30 * r.instr
    );
    assert_eq!(got, want);
}

#[test]
fn toggle_files_written_by_the_scripts() {
    let Some(tools) = tools_dir() else { return };
    let script = std::fs::read_to_string(tools.join("abrun_multi.sh")).unwrap();
    let content_fn = script
        .lines()
        .find(|l| l.starts_with("content() {"))
        .expect("content()");
    let dir = temp_dir("toggles");
    let file = dir.join("t.toggles");
    // Arms from abrun_multi.sh's header comment.
    let cases: &[(&str, &[(&str, i32)])] = &[
        ("baseline", &[("recorder", -1), ("rb_tick_wait", -1)]),
        ("recorder=0", &[("recorder", 0), ("park_off", -1)]),
        (
            "rb_tick_wait=0,park_off=1",
            &[("rb_tick_wait", 0), ("park_off", 1), ("recorder", -1)],
        ),
    ];
    for (i, (arm, want)) in cases.iter().enumerate() {
        bash(
            &format!("{content_fn}\ncontent \"$ARM\" > \"$F.tmp.$$\" && mv \"$F.tmp.$$\" \"$F\""),
            &[("ARM", Path::new(arm)), ("F", &file)],
        );
        let mut t = Toggles::new(Some(&file));
        t.tick(i as f64);
        let s = t.snapshot();
        for (name, v) in *want {
            assert_eq!(s.find(name), *v, "arm {arm}, toggle {name}");
        }
    }
    // abrun.sh: echo "$G=$v".
    bash(
        "echo \"$G=1\" > \"$F\"",
        &[("G", Path::new("gpu_timing_ops")), ("F", &file)],
    );
    let mut t = Toggles::new(Some(&file));
    t.tick(0.0);
    assert!(t.snapshot().get("gpu_timing_ops"));
    // Re-read only after the interval; a change is reported once.
    std::fs::write(&file, "gpu_timing_ops=0\n").unwrap();
    assert!(t.tick(0.1).is_none());
    assert!(t.snapshot().get("gpu_timing_ops"));
    assert_eq!(t.tick(0.3), Some("gpu_timing_ops=0\n"));
    assert!(t.tick(0.6).is_none());
    assert_eq!(t.snapshot().find("gpu_timing_ops"), 0);
}

#[test]
fn reference_key_list_matches_source() {
    let Some(src) = std::env::var_os("PSVI_KYTY_SRC").filter(|s| !s.is_empty()) else {
        eprintln!("skipped: PSVI_KYTY_SRC (KytyPS5 src directory) is unset");
        return;
    };
    let text = std::fs::read_to_string(Path::new(&src).join("common/perfSummary.cpp")).unwrap();
    let names_at = text.find("g_names = {").unwrap();
    let body = &text[names_at..names_at + text[names_at..].find("};").unwrap()];
    let names: Vec<&str> = body.split('"').skip(1).step_by(2).collect();
    assert_eq!(names, psvi_stats::REFERENCE_COUNTER_KEYS);
    let gauges_at = text.find("g_gauge_names = {").unwrap();
    let body = &text[gauges_at..gauges_at + text[gauges_at..].find("};").unwrap()];
    let gauges: Vec<&str> = body.split('"').skip(1).step_by(2).collect();
    assert_eq!(gauges, psvi_stats::GAUGE_KEYS);
}

/// The abrun_multi.sh `report()` parse, ported: `PerfSummary t=(\d+) secs=([\d.]+) (.*?)(?: \| |$)`
/// then `k=v` tokens of the first segment as floats.
type Parsed = (u64, f64, Vec<(String, f64)>);

fn port_multi_parse(line: &str) -> Option<Parsed> {
    let rest = line.strip_prefix("PerfSummary t=")?;
    let (t, rest) = rest.split_once(" secs=")?;
    let t: u64 = t.parse().ok()?;
    let (secs, rest) = rest.split_once(' ')?;
    let secs: f64 = secs.parse().ok()?;
    let first = rest
        .split(" | ")
        .next()
        .unwrap_or("")
        .trim_end_matches('\n');
    let kv = first
        .split_whitespace()
        .filter_map(|x| x.split_once('='))
        .filter_map(|(k, v)| v.parse::<f64>().ok().map(|v| (k.to_string(), v)))
        .collect();
    Some((t, secs, kv))
}

#[test]
fn rust_port_of_the_parsers_reads_emitted_values() {
    let dir = temp_dir("port");
    let out = simulate(&dir, 5, 20, "x", |_, _| {});
    let mut n = 0;
    for line in out.lines() {
        let Some((t, secs, kv)) = port_multi_parse(line) else {
            continue;
        };
        n += 1;
        assert_eq!(t, 5 * n);
        assert_eq!(secs, 5.0);
        let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert_eq!(get("flips"), Some(15.0));
        assert_eq!(get("draws"), Some(6000.0));
        assert_eq!(get("dispatches"), Some(3000.0));
        assert_eq!(get("gpu_cpu_ms"), Some(300.0));
        assert_eq!(get("gpu_instr_user"), Some(450_000_000.0));
        assert_eq!(get("barriers"), Some(750.0));
        assert_eq!(get("rb_wait_us"), Some(15000.0));
        assert_eq!(get("scan_ops"), Some(9000.0));
        // Per-frame keys are behind the first " | " and not part of this parse.
        assert_eq!(get("fps"), None);
        // abrun.sh reads every token: the per-op keys.
        let all: Vec<(&str, &str)> = line
            .split_whitespace()
            .filter_map(|x| x.split_once('='))
            .collect();
        let op = |k: &str| {
            all.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.parse::<f64>().unwrap())
        };
        assert_eq!(op("gpu_instr_user/op"), Some(50000.0));
        assert_eq!(op("gpu_cpu_us/op"), Some(33.3));
    }
    assert_eq!(n, 4);
}
