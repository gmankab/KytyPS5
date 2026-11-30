// GPL-2.0-only. One semantic case: a guest program (prologue that loads the inputs, the
// instructions under test, an epilogue that exposes mask words), its inputs, and the expected
// final state. Per-lane VGPR inputs come from LDS (`ds_read_b32` at lane*4 of a per-input array),
// uniform inputs from user data. The translated IR is executed by `interp`.

use crate::asm;
use crate::interp::{Env, Lowering, Val, Wave};
use psvi_shc_decode::decode_program;
use psvi_shc_ir::{ComputeMeta, IrProgram, Stage, ValueId};
use psvi_shc_translate::{FinalState, TranslateConfig, translate_program_with_state};
use std::fmt::Write as _;

pub const LANES: usize = 64;
/// user-data registers given to every case (s0..s23); s19..s23 are the harness's
pub const USER_COUNT: u32 = 24;
pub const S_SCC_IN: u32 = 19;
pub const S_EXEC_IN: u32 = 20;
pub const S_VCC_IN: u32 = 22;
/// LDS byte offset of the per-lane input arrays (256 bytes each)
pub const IN_BASE: u32 = 0x4000;
pub const LDS_DWORDS: u32 = 8192;
/// SGPRs the epilogue copies mask words into
pub const S_VCC_WORDS: u32 = 100;
pub const S_EXEC_WORDS: u32 = 102;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    ValuFloat,
    ValuInt,
    Salu,
    Compare,
    Convert,
    CrossLane,
    LaneMask,
    Lds,
    ScalarMem,
    Buffer,
    Global,
    ControlFlow,
}

impl Class {
    pub const ALL: [Class; 12] = [
        Class::ValuFloat,
        Class::ValuInt,
        Class::Salu,
        Class::Compare,
        Class::Convert,
        Class::CrossLane,
        Class::LaneMask,
        Class::Lds,
        Class::ScalarMem,
        Class::Buffer,
        Class::Global,
        Class::ControlFlow,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Class::ValuFloat => "VALU float",
            Class::ValuInt => "VALU int/bit",
            Class::Salu => "SALU",
            Class::Compare => "compare/class",
            Class::Convert => "conversion/pack",
            Class::CrossLane => "cross-lane/DPP/SDWA",
            Class::LaneMask => "lane mask/EXEC",
            Class::Lds => "LDS",
            Class::ScalarMem => "scalar memory",
            Class::Buffer => "buffer",
            Class::Global => "global/flat",
            Class::ControlFlow => "control flow",
        }
    }
}

/// How a 32-bit result is compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Exact,
    /// floats: any NaN matches an expected NaN, otherwise exact bits
    NanAny,
    /// floats: any NaN for NaN, else within n ulps (same sign; +-0 / inf exact)
    Ulp(u32),
}

#[derive(Clone, Debug)]
pub enum Expect {
    /// VGPR value in every lane
    Vgpr(u32, Vec<u32>, Cmp),
    /// uniform SGPR value (all lanes must agree)
    Sgpr(u32, u32),
    Scc(bool),
    /// per-lane VCC and the VCC words
    Vcc(u64),
    /// per-lane EXEC and the EXEC words
    Exec(u64),
    /// LDS dword at a byte offset
    Lds(u32, u32),
    /// guest memory dword
    Mem(u64, u32),
}

#[derive(Clone, Debug, Default)]
pub struct Setup {
    pub user: Vec<(u32, u32)>,
    pub vin: Vec<(u32, Vec<u32>)>,
    pub exec: Option<u64>,
    pub vcc: Option<u64>,
    pub scc: Option<bool>,
    pub lds: Vec<(u32, u32)>,
    pub mem: Vec<(u64, Vec<u32>)>,
    /// MODE-dependent float semantics the case is translated with (default: the reference's)
    pub mode: psvi_shc_ir::ModeSemantics,
    /// host invocations launched (a partial wave: the others are inactive SPIR-V invocations,
    /// a shuffle from them is undefined); `None`: all
    pub launched: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub class: Class,
    /// decoder opcode name (frequency weighting), e.g. "VMinF32"
    pub opcode: &'static str,
    /// the reference's definition, file:line under src/graphics/shader/recompiler/
    pub cite: &'static str,
    pub lines: Vec<String>,
    pub setup: Setup,
    pub expect: Vec<Expect>,
}

impl Case {
    pub fn new(name: impl Into<String>, class: Class, opcode: &'static str, cite: &'static str) -> Self {
        Self { name: name.into(), class, opcode, cite, lines: vec![], setup: Setup::default(), expect: vec![] }
    }
    pub fn asm(mut self, l: &[&str]) -> Self {
        self.lines.extend(l.iter().map(|s| s.to_string()));
        self
    }
    pub fn asm_s(mut self, l: Vec<String>) -> Self {
        self.lines.extend(l);
        self
    }
    /// Translates the case with the given MODE semantics.
    pub fn mode(mut self, m: psvi_shc_ir::ModeSemantics) -> Self {
        self.setup.mode = m;
        self
    }
    pub fn user(mut self, reg: u32, v: u32) -> Self {
        self.setup.user.push((reg, v));
        self
    }
    pub fn vin(mut self, reg: u32, v: Vec<u32>) -> Self {
        self.setup.vin.push((reg, v));
        self
    }
    /// Launches only the host invocations of `m` (implies EXEC = `m` unless set).
    pub fn launched(mut self, m: u64) -> Self {
        self.setup.launched = Some(m);
        self
    }
    pub fn exec(mut self, m: u64) -> Self {
        self.setup.exec = Some(m);
        self
    }
    pub fn vcc_in(mut self, m: u64) -> Self {
        self.setup.vcc = Some(m);
        self
    }
    pub fn scc_in(mut self, b: bool) -> Self {
        self.setup.scc = Some(b);
        self
    }
    pub fn lds(mut self, byte: u32, v: u32) -> Self {
        self.setup.lds.push((byte, v));
        self
    }
    pub fn mem(mut self, addr: u64, v: Vec<u32>) -> Self {
        self.setup.mem.push((addr, v));
        self
    }
    pub fn want(mut self, e: Expect) -> Self {
        self.expect.push(e);
        self
    }
    /// Initial value of a VGPR in every lane (input or 0).
    pub fn vgpr_init(&self, reg: u32) -> Vec<u32> {
        self.setup.vin.iter().find(|(r, _)| *r == reg).map(|(_, v)| v.clone()).unwrap_or_else(|| vec![0; LANES])
    }
    pub fn exec_mask(&self) -> u64 {
        self.setup.exec.unwrap_or(u64::MAX)
    }

    /// Full program text: prologue, body, epilogue.
    pub fn program(&self) -> Vec<String> {
        let mut p = Vec::new();
        if !self.setup.vin.is_empty() {
            p.push("v_lshlrev_b32 v250, 2, v0".to_string());
            for (k, (reg, _)) in self.setup.vin.iter().enumerate() {
                p.push(format!("ds_read_b32 v{reg}, v250 offset:{}", IN_BASE + 256 * k as u32));
            }
        }
        if self.setup.vcc.is_some() {
            p.push(format!("s_mov_b64 vcc, s[{}:{}]", S_VCC_IN, S_VCC_IN + 1));
        }
        if self.setup.exec.is_some() {
            p.push(format!("s_mov_b64 exec, s[{}:{}]", S_EXEC_IN, S_EXEC_IN + 1));
        }
        if self.setup.scc.is_some() {
            p.push(format!("s_cmp_eq_u32 s{S_SCC_IN}, 1"));
        }
        p.extend(self.lines.iter().cloned());
        if self.expect.iter().any(|e| matches!(e, Expect::Vcc(_))) {
            p.push(format!("s_mov_b32 s{S_VCC_WORDS}, vcc_lo"));
            p.push(format!("s_mov_b32 s{}, vcc_hi", S_VCC_WORDS + 1));
        }
        if self.expect.iter().any(|e| matches!(e, Expect::Exec(_))) {
            p.push(format!("s_mov_b32 s{S_EXEC_WORDS}, exec_lo"));
            p.push(format!("s_mov_b32 s{}, exec_hi", S_EXEC_WORDS + 1));
        }
        p
    }

    pub fn env(&self) -> Env {
        let mut user = vec![0u32; USER_COUNT as usize];
        for &(r, v) in &self.setup.user {
            user[r as usize] = v;
        }
        if let Some(m) = self.setup.exec {
            user[S_EXEC_IN as usize] = m as u32;
            user[S_EXEC_IN as usize + 1] = (m >> 32) as u32;
        }
        if let Some(m) = self.setup.vcc {
            user[S_VCC_IN as usize] = m as u32;
            user[S_VCC_IN as usize + 1] = (m >> 32) as u32;
        }
        if let Some(b) = self.setup.scc {
            user[S_SCC_IN as usize] = u32::from(b);
        }
        let mut env = Env::new(user);
        if let Some(m) = self.setup.launched {
            env.launched = m;
        }
        env.lds = vec![0; LDS_DWORDS as usize];
        for (k, (_, v)) in self.setup.vin.iter().enumerate() {
            for l in 0..LANES {
                env.lds[((IN_BASE + 256 * k as u32) / 4) as usize + l] = v[l % v.len()];
            }
        }
        for &(byte, v) in &self.setup.lds {
            env.lds[(byte / 4) as usize] = v;
        }
        for (addr, words) in &self.setup.mem {
            for (i, w) in words.iter().enumerate() {
                env.mem.write_u32(addr + 4 * i as u64, *w);
            }
        }
        env
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Pass,
    /// the compiler rejected the program (SafeReason)
    NoTranslate(String),
    /// the harness could not build the program (missing encoding, decode error)
    Harness(String),
    /// execution trapped
    Trap(String),
    /// mismatches (first few)
    Fail(Vec<String>),
}

impl Outcome {
    pub fn is_pass(&self) -> bool {
        matches!(self, Outcome::Pass)
    }
    pub fn short(&self) -> String {
        match self {
            Outcome::Pass => "pass".into(),
            Outcome::NoTranslate(r) => format!("cannot translate: {r}"),
            Outcome::Harness(r) => format!("harness: {r}"),
            Outcome::Trap(r) => format!("trap: {r}"),
            Outcome::Fail(m) => format!("{} mismatches; first: {}", m.len(), m.first().cloned().unwrap_or_default()),
        }
    }
}

/// Result of a case under both lowerings and with/without the optimizer.
#[derive(Clone, Debug)]
pub struct Report {
    pub emitter: Outcome,
    pub intent: Outcome,
    /// the optimized IR, checked only on memory-observable expectations (LDS / guest memory):
    /// final register values are not side effects, so DCE may remove them (None = no such
    /// expectation)
    pub optimized: Option<Outcome>,
}

pub fn config() -> TranslateConfig {
    TranslateConfig {
        stage: Stage::Compute,
        wave_size: 64,
        user_data_count: USER_COUNT,
        compute: ComputeMeta { workgroup_size: [64, 1, 1], lds_size_dwords: LDS_DWORDS, inputs: None },
        run_optimizations: false,
        ..TranslateConfig::default()
    }
}

pub fn translate(case: &Case, optimize: bool) -> Result<(IrProgram, FinalState), Outcome> {
    let words = asm::assemble(&case.program()).map_err(Outcome::Harness)?;
    let prog = decode_program(&words).map_err(|e| Outcome::Harness(format!("decode: {e:?}")))?;
    let cfg = TranslateConfig { run_optimizations: optimize, mode: case.setup.mode, ..config() };
    translate_program_with_state(&prog, &cfg).map_err(|r| Outcome::NoTranslate(format!("{r:?}")))
}

fn ulps(a: u32, b: u32) -> u32 {
    let k = |x: u32| if x & 0x8000_0000 != 0 { 0x8000_0000u32.wrapping_sub(x & 0x7fff_ffff) } else { x.wrapping_add(0x8000_0000) };
    k(a).abs_diff(k(b))
}

fn cmp_ok(want: u32, got: u32, c: Cmp) -> bool {
    let nan = |x: u32| x & 0x7fff_ffff > 0x7f80_0000;
    match c {
        Cmp::Exact => want == got,
        Cmp::NanAny => want == got || (nan(want) && nan(got)),
        Cmp::Ulp(n) => {
            if nan(want) || nan(got) {
                nan(want) && nan(got)
            } else if want & 0x7fff_ffff == 0 || want & 0x7fff_ffff == 0x7f80_0000 {
                want == got || (want & 0x7fff_ffff == 0 && got & 0x7fff_ffff == 0 && n > 0 && want == got)
            } else {
                (want ^ got) & 0x8000_0000 == 0 && ulps(want, got) <= n
            }
        }
    }
}

fn show(v: Val) -> String {
    match v {
        Val::U(x) => format!("{x:#010x}"),
        Val::B(b) => format!("{b}"),
        Val::Q(q) => format!("{q:#x}"),
        Val::V(n, w) => format!("vec{n}{:x?}", &w[..usize::from(n)]),
        Val::X(r) => format!("UNDEFINED ({r})"),
    }
}

/// Describes the inputs of lane `l` (for failure reports).
fn lane_inputs(case: &Case, l: usize) -> String {
    let mut s = String::new();
    for (r, v) in &case.setup.vin {
        let _ = write!(s, "v{r}={:#010x} ", v[l % v.len()]);
    }
    s
}

fn lanes_of(w: &Wave<'_>, v: Option<ValueId>, what: &str) -> Result<Vec<Val>, String> {
    let v = v.ok_or_else(|| format!("{what} not written by the program"))?;
    w.get(v).cloned().map_err(|t| t.0)
}

/// Executes the translated program and checks every expectation.
pub fn check(case: &Case, ir: &IrProgram, st: &FinalState, lowering: Lowering) -> Outcome {
    let mut env = case.env();
    env.lowering = lowering;
    let mut w = Wave::new(ir, env);
    if let Err(t) = w.run() {
        return Outcome::Trap(t.0);
    }
    let mut mism = Vec::new();
    let exec = case.exec_mask();
    for e in &case.expect {
        match e {
            Expect::Vgpr(reg, want, c) => {
                let got = match st.vgpr.get(reg) {
                    Some(&v) => match w.get(v) {
                        Ok(x) => x.clone(),
                        Err(t) => return Outcome::Trap(t.0),
                    },
                    None => vec![Val::U(0); LANES],
                };
                let launched = case.setup.launched.unwrap_or(u64::MAX);
                for l in (0..LANES).filter(|&l| launched >> l & 1 != 0) {
                    let ok = match got[l] {
                        Val::X(_) => false,
                        g => g.u().is_ok_and(|g| cmp_ok(want[l], g, *c)),
                    };
                    if !ok {
                        mism.push(format!(
                            "v{reg} lane {l}{}: inputs {}expected {:#010x} got {}",
                            if exec >> l & 1 == 0 { " (EXEC off)" } else { "" },
                            lane_inputs(case, l),
                            want[l],
                            show(got[l])
                        ));
                    }
                }
            }
            Expect::Sgpr(reg, want) => match st.sgpr.get(reg) {
                Some(&v) => match w.get(v) {
                    Ok(x) => {
                        let bad: Vec<usize> = (0..LANES).filter(|&l| x[l].u() != Ok(*want)).collect();
                        if let Some(&l) = bad.first() {
                            mism.push(format!("s{reg}: expected {want:#010x} got {} (lane {l}; {} lanes differ)", show(x[l]), bad.len()));
                        }
                    }
                    Err(t) => return Outcome::Trap(t.0),
                },
                None => {
                    if *want != 0 {
                        mism.push(format!("s{reg}: expected {want:#010x}, register never written"));
                    }
                }
            },
            Expect::Scc(want) => match lanes_of(&w, st.scc, "SCC") {
                Ok(x) => {
                    if x[0].b() != Ok(*want) {
                        mism.push(format!("SCC: expected {want} got {}", show(x[0])));
                    }
                }
                Err(e) => mism.push(e),
            },
            Expect::Vcc(m) | Expect::Exec(m) => {
                let is_vcc = matches!(e, Expect::Vcc(_));
                let (name, v, words) = if is_vcc { ("VCC", st.vcc, S_VCC_WORDS) } else { ("EXEC", st.exec, S_EXEC_WORDS) };
                match lanes_of(&w, v, name) {
                    Ok(x) => {
                        for (l, xl) in x.iter().enumerate().take(LANES) {
                            let want = m >> l & 1 != 0;
                            if xl.b() != Ok(want) {
                                mism.push(format!("{name} lane {l}: inputs {}expected {want} got {}", lane_inputs(case, l), show(*xl)));
                            }
                        }
                    }
                    Err(e) => mism.push(e),
                }
                for (i, half) in [(0u32, *m as u32), (1, (m >> 32) as u32)] {
                    let got = st.sgpr.get(&(words + i)).and_then(|&v| w.get(v).ok()).map(|x| x[0]);
                    if got.and_then(|g| g.u().ok()) != Some(half) {
                        mism.push(format!("{name} word {i}: expected {half:#010x} got {}", got.map_or("none".into(), show)));
                    }
                }
            }
            Expect::Lds(byte, want) => {
                let got = w.env.lds[(*byte / 4) as usize];
                if got != *want {
                    mism.push(format!("LDS[{byte:#x}]: expected {want:#010x} got {got:#010x}"));
                }
                // The write log names LDS byte offsets (Write::addr): every logged LDS write lies
                // inside LDS, and the expected dword was logged at its own offset.
                let lds_bytes = (w.env.lds.len() * 4) as u64;
                for wr in w.writes.iter().filter(|wr| wr.space == crate::interp::Space::Lds) {
                    if wr.addr >= lds_bytes {
                        mism.push(format!("LDS write logged at {:#x}, outside LDS ({lds_bytes:#x} bytes)", wr.addr));
                    }
                }
                if !logged_at(&w, *byte, *want) {
                    mism.push(format!("LDS[{byte:#x}] = {want:#010x} not in the write log at that offset"));
                }
            }
            Expect::Mem(addr, want) => {
                let got = w.env.mem.read_u32(*addr);
                if got != Some(*want) {
                    mism.push(format!("mem[{addr:#x}]: expected {want:#010x} got {got:x?}"));
                }
            }
        }
    }
    if mism.is_empty() { Outcome::Pass } else { Outcome::Fail(mism) }
}

/// Runs a case: emitter lowering (the verdict), intent lowering (locates emitter vs translator
/// bugs) and the optimized IR (locates optimizer bugs).
pub fn run(case: &Case) -> Report {
    let (emitter, intent) = match translate(case, false) {
        Ok((ir, st)) => (check(case, &ir, &st, Lowering::Emitter), check(case, &ir, &st, Lowering::Intent)),
        Err(o) => (o.clone(), o),
    };
    let mem: Vec<Expect> = case.expect.iter().filter(|e| matches!(e, Expect::Lds(..) | Expect::Mem(..))).cloned().collect();
    let optimized = if mem.is_empty() {
        None
    } else {
        let mut c = case.clone();
        c.expect = mem;
        Some(match translate(&c, true) {
            Ok((ir, st)) => check(&c, &ir, &st, Lowering::Emitter),
            Err(o) => o,
        })
    };
    Report { emitter, intent, optimized }
}

/// Repeats `vals` to 64 lanes.
pub fn lanes(vals: &[u32]) -> Vec<u32> {
    (0..LANES).map(|l| vals[l % vals.len()]).collect()
}

/// Deterministic xorshift for input generation.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn pick(&mut self, v: &[u32]) -> u32 {
        v[(self.next_u64() % v.len() as u64) as usize]
    }
}

/// Whether the write log holds `value` at LDS byte offset `byte` (or nothing was logged there,
/// when the expected value is the initial content).
fn logged_at(w: &crate::interp::Wave<'_>, byte: u32, value: u32) -> bool {
    let at: Vec<u32> = w
        .writes
        .iter()
        .filter(|wr| wr.space == crate::interp::Space::Lds && wr.addr == u64::from(byte))
        .map(|wr| wr.value)
        .collect();
    at.is_empty() || at.contains(&value)
}
