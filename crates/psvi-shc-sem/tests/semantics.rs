// GPL-2.0-only. The semantic suite: every case must pass, or fail and be listed in
// `psvi_shc_sem::bugs::EXPECTED` (by name prefix) with its bug-report number. An entry none of
// whose cases fails any more fails this test loudly, so the compiler change that fixed it also
// removes the mark. CPU only, seconds.

use psvi_shc_sem::harness::{self, Outcome};
use psvi_shc_sem::{bugs, cases};
use std::collections::BTreeMap;

#[test]
fn instruction_semantics() {
    let mut unexpected = Vec::new();
    let mut harness_errors = Vec::new();
    // entry prefix -> (cases matched, cases failing)
    let mut entries: BTreeMap<&'static str, (u32, usize, usize)> = BTreeMap::new();
    let all = cases::all();
    assert!(all.len() > 1000, "case tables shrank: {}", all.len());
    for c in &all {
        let r = harness::run(c);
        if let Outcome::Harness(e) = &r.emitter {
            harness_errors.push(format!("{}: {e}", c.name));
            continue;
        }
        if let Some((p, n)) = bugs::entry(&c.name) {
            let e = entries.entry(p).or_insert((n, 0, 0));
            e.1 += 1;
            if !r.emitter.is_pass() {
                e.2 += 1;
            }
        }
        if !r.emitter.is_pass() && bugs::expected(&c.name).is_none() {
            unexpected.push(format!("{} [{}]: {} ({})", c.name, c.opcode, r.emitter.short(), c.cite));
        }
    }
    let fixed: Vec<String> = entries
        .iter()
        .filter(|(_, (n, _, failing))| *n != 0 && *failing == 0)
        .map(|(p, (n, total, _))| format!("\"{p}\" ({total} cases; bug {n}: {})", bugs::title(*n)))
        .collect();
    let stale: Vec<&&str> = bugs::EXPECTED.iter().map(|(p, _)| p).filter(|p| !entries.contains_key(*p)).collect();
    assert!(stale.is_empty(), "EXPECTED entries that match no case: {stale:?}");
    assert!(harness_errors.is_empty(), "harness errors (regenerate encodings?):\n{}", harness_errors.join("\n"));
    assert!(
        fixed.is_empty(),
        "every case of these expected-failure entries now PASSES: remove them from bugs::EXPECTED:\n{}",
        fixed.join("\n")
    );
    assert!(unexpected.is_empty(), "unexpected failures:\n{}", unexpected.join("\n"));
}

/// The harness itself: inputs loaded from LDS reach the instruction, EXEC presets apply, and a
/// plain move round-trips in every lane (guards against harness bugs masking compiler bugs).
#[test]
fn harness_self_check() {
    use psvi_shc_sem::harness::{Case, Class, Cmp, Expect, lanes};
    let v: Vec<u32> = (0..64u32).map(|l| l.wrapping_mul(0x9e37_79b9)).collect();
    let c = Case::new("self", Class::ValuInt, "VMovB32", "-")
        .asm(&["v_mov_b32 v10, v1"])
        .vin(1, v.clone())
        .exec(0xffff_0000_0000_ffff)
        .want(Expect::Vgpr(10, (0..64).map(|l| if (0xffff_0000_0000_ffffu64 >> l) & 1 != 0 { v[l] } else { 0 }).collect(), Cmp::Exact))
        .want(Expect::Exec(0xffff_0000_0000_ffff));
    assert_eq!(harness::run(&c).emitter, Outcome::Pass);
    let c = Case::new("self-sgpr", Class::Salu, "SMovB32", "-").asm(&["s_and_b32 s30, s0, s1"]).user(0, 0xf0f0).user(1, 0x3c3c).want(Expect::Sgpr(30, 0x3030));
    assert_eq!(harness::run(&c).emitter, Outcome::Pass);
    let _ = lanes(&[1]);
}

/// A dynamic computed-PC jump stays refused: the PC register is user data (not an
/// `s_getpc_b64` result), so no block is statically known and the CFG keeps it an indirect branch.
#[test]
fn dynamic_setpc_is_refused() {
    use psvi_shc_sem::harness::{Case, Class};
    let c = Case::new("s_setpc_b64 dynamic", Class::ControlFlow, "SSetpcB64", "-")
        .asm(&["s_setpc_b64 s6"])
        .user(6, 0x10);
    assert!(matches!(harness::run(&c).emitter, Outcome::NoTranslate(_)), "dynamic S_SETPC_B64 must not translate");
}

/// Models agree with known values from the reference's own reasoning (spot checks).
#[test]
fn model_spot_checks() {
    use psvi_shc_sem::model as m;
    assert_eq!(m::fminmax(0x7fc0_0000, 0x3f80_0000, false), 0x3f80_0000); // NaN src0 -> src1
    assert_eq!(m::fminmax(0x3f80_0000, 0x7fc0_0000, true), 0x3f80_0000); // NaN src1 -> src0
    assert_eq!(m::fminmax(0x0000_0000, 0x8000_0000, false), 0x8000_0000);
    assert_eq!(m::cvt_f32_to_int(0xbf80_0000, false), 0);
    assert_eq!(m::cvt_f32_to_int(0x7fc0_0000, true), 0);
    assert_eq!(m::cvt_f32_to_int(0x4f80_0000, false), u32::MAX);
    assert_eq!(m::f32_to_f16_rte(0x3f80_0000), 0x3c00);
    assert_eq!(m::f32_to_f16_rte(0x4780_0000), 0x7c00); // 65536 -> inf
    assert_eq!(m::f32_to_f16_rtz(0x4780_0000), 0x7bff); // RTZ saturates
    assert_eq!(m::f32_to_f16_rte(0x3380_0000), 0x0001); // 2^-24
    assert_eq!(m::f16_to_f32(0x0001), 0x3380_0000);
    assert_eq!(m::bfe(0xdead_beef, 36, 8, false), 0xee); // offset & 31 = 4
    assert_eq!(m::ffbh_u(1), 31);
    assert_eq!(m::ffbh_i(u32::MAX), u32::MAX);
    assert!(m::FCmp::Nlt.eval(0, 0x7fc0_0000, false));
    assert!(!m::FCmp::Lg.eval(0, 0x7fc0_0000, false));
}
