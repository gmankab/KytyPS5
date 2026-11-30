// GPL-2.0-only. fold_constants on integer compares, boolean ops and selects on a constant
// condition (the shape the translator's 64-bit shifts by a constant leave: shift64 compares the
// amount with 32 and selects). CPU only.

use psvi_shc_ir::opt::fold_constants;
use psvi_shc_ir::{BlockId, IrOp, IrProgram, IrType, Stage, Uniformity, ValueId};

fn op(ir: &IrProgram, v: ValueId) -> IrOp {
    ir.blocks.iter().flat_map(|b| &b.insts).find(|i| i.id == v).unwrap().op.clone()
}

#[test]
fn compares_bools_and_constant_selects_fold() {
    let mut ir = IrProgram::new(Stage::Compute, 0, 64);
    let b: BlockId = ir.add_block();
    let e = |ir: &mut IrProgram, ty, o| ir.emit(b, ty, Uniformity::Uniform, o);
    let c3 = e(&mut ir, IrType::U32, IrOp::ConstU32(3));
    let c32 = e(&mut ir, IrType::U32, IrOp::ConstU32(32));
    let neg = e(&mut ir, IrType::U32, IrOp::ConstU32(u32::MAX));
    let zero = e(&mut ir, IrType::U32, IrOp::ConstU32(0));
    let x = e(&mut ir, IrType::U32, IrOp::GetUserData(0));
    let ge = e(&mut ir, IrType::Bool, IrOp::CmpGeU(c3, c32)); // 3 >= 32: false
    let lts = e(&mut ir, IrType::Bool, IrOp::CmpLtS(neg, zero)); // -1 < 0 signed: true
    let ltu = e(&mut ir, IrType::Bool, IrOp::CmpLtU(neg, zero)); // 0xffffffff < 0: false
    let ne = e(&mut ir, IrType::Bool, IrOp::CmpNe(c3, zero));
    let and = e(&mut ir, IrType::Bool, IrOp::BoolAnd(ge, ne));
    let or = e(&mut ir, IrType::Bool, IrOp::BoolOr(ge, ne));
    let pick_const = e(&mut ir, IrType::U32, IrOp::Select { cond: ge, if_true: x, if_false: c3 });
    let pick_var = e(&mut ir, IrType::U32, IrOp::Select { cond: lts, if_true: x, if_false: c3 });
    let var_cmp = e(&mut ir, IrType::Bool, IrOp::CmpEq(x, c3));
    let n = fold_constants(&mut ir);
    assert_eq!(op(&ir, ge), IrOp::ConstBool(false));
    assert_eq!(op(&ir, lts), IrOp::ConstBool(true));
    assert_eq!(op(&ir, ltu), IrOp::ConstBool(false));
    assert_eq!(op(&ir, ne), IrOp::ConstBool(true));
    assert_eq!(op(&ir, and), IrOp::ConstBool(false));
    assert_eq!(op(&ir, or), IrOp::ConstBool(true));
    assert_eq!(op(&ir, pick_const), IrOp::ConstU32(3));
    // the chosen arm is not a constant: left for matchers to look through
    assert!(matches!(op(&ir, pick_var), IrOp::Select { .. }));
    assert!(matches!(op(&ir, var_cmp), IrOp::CmpEq(..)));
    assert_eq!(n, 7);
}
