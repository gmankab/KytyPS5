//! Tests of the loop-fuel pass on hand-built modules (a small interpreter runs them).

use super::*;

// Ids of the hand-built test modules.
const VOID: u32 = 1;
const FNTY: u32 = 2;
const UINT: u32 = 3;
const BOOL: u32 = 4;
const C0: u32 = 5;
const C10: u32 = 6;
const MAIN: u32 = 7;
const PTR: u32 = 8;
const X: u32 = 9;

fn header(bound: u32, body: &[u32]) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    word(17, &[1], &mut w); // OpCapability Shader
    word(14, &[0, 1], &mut w); // OpMemoryModel Logical GLSL450
    word(op::ENTRY_POINT, &[5, MAIN, 0x6e69_616d, 0], &mut w); // GLCompute "main"
    word(16, &[MAIN, 17, 1, 1, 1], &mut w); // LocalSize 1 1 1
    word(19, &[VOID], &mut w);
    word(33, &[FNTY, VOID], &mut w);
    word(op::TYPE_INT, &[UINT, 32, 0], &mut w);
    word(op::TYPE_BOOL, &[BOOL], &mut w);
    word(op::CONSTANT, &[UINT, C0, 0], &mut w);
    word(op::CONSTANT, &[UINT, C10, 10], &mut w);
    word(op::TYPE_POINTER, &[PTR, SC_FUNCTION, UINT], &mut w);
    word(op::FUNCTION, &[VOID, MAIN, 0, FNTY], &mut w);
    w.extend_from_slice(body);
    word(op::FUNCTION_END, &[], &mut w);
    w
}

/// `x = 0; for (;;) { c = load x < 10; if (!c) break; x = x; }` in the shape of the hung
/// module: the header branches on, the test block breaks to the merge block.
fn break_loop() -> Vec<u32> {
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::VARIABLE, &[PTR, X, SC_FUNCTION, C0], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::LOOP_MERGE, &[24, 23, 0], &mut b);
    word(op::BRANCH, &[22], &mut b);
    word(op::LABEL, &[22], &mut b);
    word(op::LOAD, &[UINT, 30, X], &mut b);
    word(op::ULESS_THAN, &[BOOL, 31, 30, C10], &mut b);
    word(op::BRANCH_CONDITIONAL, &[31, 23, 24], &mut b);
    word(op::LABEL, &[23], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[24], &mut b);
    word(op::RETURN, &[], &mut b);
    header(40, &b)
}

/// `while (cond) {}` with the test in the header; `exit_on_true` swaps the targets.
fn header_loop(exit_on_true: bool) -> Vec<u32> {
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::VARIABLE, &[PTR, X, SC_FUNCTION, C0], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::LOAD, &[UINT, 30, X], &mut b);
    // Stays in the loop while x < 10 either way.
    let cmp = if exit_on_true {
        op::UGREATER_THAN_EQUAL
    } else {
        op::ULESS_THAN
    };
    word(cmp, &[BOOL, 31, 30, C10], &mut b);
    word(op::LOOP_MERGE, &[24, 23, 0], &mut b);
    let t = if exit_on_true {
        [31, 24, 23]
    } else {
        [31, 23, 24]
    };
    word(op::BRANCH_CONDITIONAL, &t, &mut b);
    word(op::LABEL, &[23], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[24], &mut b);
    word(op::RETURN, &[], &mut b);
    header(40, &b)
}

/// A loop whose only way out is a return in its body: no exit edge to the merge block.
fn return_loop() -> Vec<u32> {
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::VARIABLE, &[PTR, X, SC_FUNCTION, C0], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::LOOP_MERGE, &[24, 23, 0], &mut b);
    word(op::BRANCH, &[23], &mut b);
    word(op::LABEL, &[23], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[24], &mut b);
    word(op::UNREACHABLE, &[], &mut b);
    header(40, &b)
}

const CFG: FuelConfig = FuelConfig {
    cap: 4096,
    report_binding: Some(REPORT_BINDING_BASE),
};

/// Runs the module's entry function on the CPU (the opcodes of the test modules and of the
/// pass): returns (iterations of back edges, report words).
fn run(w: &[u32], limit: u64) -> Option<(u64, [u32; 2])> {
    let m = parse(w).unwrap();
    let f = &m.functions[0];
    let mut val: HashMap<u32, u32> = m.uint_consts.clone();
    let mut mem: HashMap<u32, u32> = HashMap::new();
    let mut chain: HashMap<u32, u32> = HashMap::new();
    let mut report = [0u32; 2];
    let mut b = 0usize;
    let mut back = 0u64;
    loop {
        let mut at = f.blocks[b].start;
        loop {
            let (o, n) = inst(w, at).unwrap();
            let a = &w[at + 1..at + n];
            let g: Vec<u32> = a
                .iter()
                .map(|id| val.get(id).copied().unwrap_or(0))
                .collect();
            let v = |k: usize| g[k];
            match o {
                op::VARIABLE => {
                    mem.insert(a[1], if a.len() > 3 { v(3) } else { 0 });
                }
                op::LOAD => {
                    let x = mem[&a[2]];
                    val.insert(a[1], x);
                }
                op::STORE => {
                    let x = v(1);
                    match chain.get(&a[0]) {
                        Some(&i) => report[i as usize] = x,
                        None => {
                            mem.insert(a[0], x);
                        }
                    }
                }
                op::ACCESS_CHAIN => {
                    chain.insert(a[1], v(4));
                }
                op::IADD => {
                    val.insert(a[1], v(2).wrapping_add(v(3)));
                }
                op::ULESS_THAN => {
                    val.insert(a[1], u32::from(v(2) < v(3)));
                }
                op::UGREATER_THAN => {
                    val.insert(a[1], u32::from(v(2) > v(3)));
                }
                op::UGREATER_THAN_EQUAL => {
                    val.insert(a[1], u32::from(v(2) >= v(3)));
                }
                op::LOGICAL_AND => {
                    val.insert(a[1], v(2) & v(3));
                }
                op::LOGICAL_OR => {
                    val.insert(a[1], v(2) | v(3));
                }
                op::SELECT => {
                    val.insert(a[1], if v(2) != 0 { v(3) } else { v(4) });
                }
                op::BRANCH | op::BRANCH_CONDITIONAL => {
                    let t = match o {
                        op::BRANCH => a[0],
                        _ if v(0) != 0 => a[1],
                        _ => a[2],
                    };
                    let nb = f.blocks.iter().position(|x| x.label == t).unwrap();
                    if f.blocks[nb].loop_merge.is_some() && f.dominates(nb, b) {
                        back += 1;
                        if back > limit {
                            return None;
                        }
                    }
                    b = nb;
                    break;
                }
                op::RETURN | op::UNREACHABLE => return Some((back, report)),
                _ => {}
            }
            at += n;
        }
    }
}

#[test]
fn an_endless_loop_ends_at_the_cap_and_reports() {
    for w in [break_loop(), header_loop(false), header_loop(true)] {
        // x stays 0: the loop's own test never fails.
        assert_eq!(run(&w, 1_000_000), None, "the input spins");
        assert!(matches!(
            verify(&w, u32::MAX),
            Err(FuelError::NotFueled { .. })
        ));
        let (o, s) = instrument(&w, &CFG).unwrap();
        assert_eq!(
            (s.loops, s.fueled, s.unreachable, s.report),
            (1, 1, 0, true)
        );
        let v = verify(&o, CFG.cap).unwrap();
        assert_eq!((v.loops, v.fueled), (1, 1));
        let (back, report) = run(&o, 1_000_000).expect("ends");
        assert_eq!(back, u64::from(CFG.cap));
        assert_eq!(report[0], 1, "the fired cap is reported");
        // The proof's cap limit is checked.
        assert!(matches!(
            verify(&o, CFG.cap - 1),
            Err(FuelError::NotFueled { .. })
        ));
    }
}

#[test]
fn a_loop_within_the_cap_runs_as_before_and_reports_nothing() {
    // Bound 10 through the module's own constant: make x count by storing the pass-free
    // increment (x = x + 1 through the loop's own code).
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::VARIABLE, &[PTR, X, SC_FUNCTION, C0], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::LOOP_MERGE, &[24, 23, 0], &mut b);
    word(op::BRANCH, &[22], &mut b);
    word(op::LABEL, &[22], &mut b);
    word(op::LOAD, &[UINT, 30, X], &mut b);
    word(op::ULESS_THAN, &[BOOL, 31, 30, C10], &mut b);
    word(op::BRANCH_CONDITIONAL, &[31, 23, 24], &mut b);
    word(op::LABEL, &[23], &mut b);
    word(op::LOAD, &[UINT, 32, X], &mut b);
    word(op::IADD, &[UINT, 33, 32, C10], &mut b);
    word(op::STORE, &[X, 33], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[24], &mut b);
    word(op::RETURN, &[], &mut b);
    let w = header(40, &b);
    let before = run(&w, 1000).unwrap();
    let (o, _) = instrument(&w, &CFG).unwrap();
    verify(&o, CFG.cap).unwrap();
    let after = run(&o, 1000).unwrap();
    assert_eq!(before.0, 1);
    assert_eq!(after.0, 1);
    assert_eq!(after.1[0], 0, "no report below the cap");
}

#[test]
fn a_loop_without_an_exit_edge_is_refused() {
    assert_eq!(
        instrument(&return_loop(), &CFG).unwrap_err(),
        FuelError::NoExit {
            header: 21,
            merge: 24
        }
    );
}

#[test]
fn a_cycle_without_loop_merge_is_refused() {
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::BRANCH, &[21], &mut b);
    let w = header(40, &b);
    assert_eq!(
        instrument(&w, &CFG).unwrap_err(),
        FuelError::Cycle { block: 21 }
    );
    assert_eq!(
        verify(&w, u32::MAX).unwrap_err(),
        FuelError::Cycle { block: 21 }
    );
}

#[test]
fn a_module_without_loops_is_untouched() {
    let mut b = Vec::new();
    word(op::LABEL, &[20], &mut b);
    word(op::RETURN, &[], &mut b);
    let w = header(40, &b);
    let (o, s) = instrument(&w, &CFG).unwrap();
    assert_eq!(o, w);
    assert_eq!((s.loops, s.report), (0, false));
    assert!(!has_loops(&w) && has_loops(&break_loop()));
}

#[test]
fn the_report_buffer_is_declared_and_listed_by_the_entry_point() {
    let (o, _) = instrument(&break_loop(), &CFG).unwrap();
    let m = parse(&o).unwrap();
    // One more interface id than the input's entry point (SPIR-V 1.6).
    let ep = m.entry_points[0];
    assert_eq!(o[ep] >> 16, 6);
    let var = o[ep + 5];
    let mut found = (false, false);
    let mut at = 5;
    while at < o.len() {
        let (c, n) = inst(&o, at).unwrap();
        if c == op::DECORATE && o[at + 1] == var {
            found.0 |= o[at + 2] == 33 && o[at + 3] == REPORT_BINDING_BASE;
            found.1 |= o[at + 2] == 34 && o[at + 3] == 0;
        }
        assert!(
            c != op::DECORATE || at < m.types_at,
            "annotations stay before the types"
        );
        at += n;
    }
    assert_eq!(found, (true, true));
    // Without a report binding nothing is declared.
    let (o2, s2) = instrument(
        &break_loop(),
        &FuelConfig {
            cap: 16,
            report_binding: None,
        },
    )
    .unwrap();
    assert!(!s2.report);
    assert_eq!(parse(&o2).unwrap().entry_points.len(), 1);
    assert_eq!(o2[parse(&o2).unwrap().entry_points[0]] >> 16, 5);
    assert_eq!(run(&o2, 1000).unwrap().0, 16);
}

/// A `break` under an `if`, in the shape of the frame's pass-54 modules: the block every
/// iteration passes (22) selects the block (23) whose conditional branch leaves the loop;
/// neither condition ever lets the loop out. `flip` swaps the polarity of both branches.
fn nested_break_loop(flip: bool) -> Vec<u32> {
    let mut b = Vec::new();
    // false / true without a bool constant: 10 < 0, 10 >= 0.
    let (never, into) = if flip {
        (op::UGREATER_THAN_EQUAL, [31, 24, 23])
    } else {
        (op::ULESS_THAN, [31, 23, 24])
    };
    let out = if flip { [32, 27, 26] } else { [32, 26, 27] };
    word(op::LABEL, &[20], &mut b);
    word(op::VARIABLE, &[PTR, X, SC_FUNCTION, C0], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[21], &mut b);
    word(op::LOOP_MERGE, &[26, 25, 0], &mut b);
    word(op::BRANCH, &[22], &mut b);
    word(op::LABEL, &[22], &mut b);
    word(never, &[BOOL, 31, C10, C0], &mut b);
    word(op::SELECTION_MERGE, &[24, 0], &mut b);
    word(op::BRANCH_CONDITIONAL, &into, &mut b);
    word(op::LABEL, &[23], &mut b);
    word(never, &[BOOL, 32, C10, C0], &mut b);
    word(op::BRANCH_CONDITIONAL, &out, &mut b);
    word(op::LABEL, &[27], &mut b);
    word(op::BRANCH, &[24], &mut b);
    word(op::LABEL, &[24], &mut b);
    word(op::BRANCH, &[25], &mut b);
    word(op::LABEL, &[25], &mut b);
    word(op::BRANCH, &[21], &mut b);
    word(op::LABEL, &[26], &mut b);
    word(op::RETURN, &[], &mut b);
    header(40, &b)
}

#[test]
fn a_break_inside_a_selection_is_forced_from_the_block_every_iteration_passes() {
    for flip in [false, true] {
        let w = nested_break_loop(flip);
        assert_eq!(run(&w, 1_000_000), None, "the input spins");
        let (o, s) = instrument(&w, &CFG).unwrap();
        assert_eq!((s.loops, s.fueled, s.nested_exit), (1, 1, 1));
        let v = verify(&o, CFG.cap).unwrap();
        assert_eq!((v.loops, v.fueled, v.nested_exit), (1, 1, 1));
        let (back, report) = run(&o, 1_000_000).expect("ends");
        assert_eq!(back, u64::from(CFG.cap));
        assert_eq!(report[0], 1);
        // One of the two forced branches put back: the proof fails.
        let m = parse(&o).unwrap();
        let f = &m.functions[0];
        for label in [22, 23] {
            let b = f.blocks.iter().find(|b| b.label == label).unwrap();
            let mut bad = o.clone();
            bad[b.term + 1] = if label == 22 { 31 } else { 32 };
            assert!(
                matches!(verify(&bad, CFG.cap), Err(FuelError::NotFueled { .. })),
                "{label}"
            );
        }
    }
}
