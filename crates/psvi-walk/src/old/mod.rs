//! Front end A: walk programs from the C++ translator's resource plans (the bytes of
//! `kyty_shader_plan_serialize`).

pub mod decode;
pub mod lower;
#[rustfmt::skip]
pub mod opcodes;

pub use lower::{Coverage, lower};

const fn eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The ordinal of an opcode name (compile-time; a missing name fails the build).
const fn find(name: &str) -> u16 {
    let mut i = 0;
    while i < opcodes::OPCODES.len() {
        if eq(opcodes::OPCODES[i].0, name) {
            return i as u16;
        }
        i += 1;
    }
    panic!("opcode not in the table")
}

/// Opcode ordinals the front end needs.
#[allow(non_upper_case_globals)]
pub mod op {
    use super::find;
    macro_rules! ops {
        ($($n:ident),* $(,)?) => { $(pub const $n: u16 = find(stringify!($n));)* };
    }
    pub const PHI: u16 = find("Phi");
    pub const IDENTITY: u16 = find("Identity");
    ops!(
        ConditionRef,
        BitCastU32F32,
        BitCastF32U32,
        ConvertU32F32,
        ConvertS32F32,
        ConvertF32U32,
        CompositeConstructU64,
        CompositeExtractU64,
        CompositeConstructU32x2,
        CompositeExtractU32x2,
        BitFieldInsert,
        BitFieldUExtract,
        BitFieldSExtract,
        IAdd32,
        IAdd64,
        ISub32,
        ISub64,
        IMul32,
        UMulHi,
        UMin32,
        UMax32,
        SMin32,
        SMax32,
        ShiftLeftLogical32,
        ShiftLeftLogical64,
        ShiftRightLogical32,
        ShiftRightLogical64,
        ShiftRightArithmetic32,
        ShiftRightArithmetic64,
        BitwiseAnd32,
        BitwiseAnd64,
        BitwiseOr32,
        BitwiseXor32,
        BitwiseNot32,
        SelectU1,
        SelectU32,
        SelectF32,
        ULessThan32,
        ULessThanEqual32,
        IEqual32,
        IEqual64,
        UGreaterThan32,
        SGreaterThanEqual32,
        INotEqual32,
        INotEqual64,
        LogicalOr,
        LogicalAnd,
        LogicalXor,
        LogicalNot,
        FPOrdLessThanEqual32,
        FPOrdGreaterThanEqual32,
        FPIsNan32,
        FPMul32,
        FPRecipIFlag32,
        FPTrunc32,
        ReadFirstLane,
        GetUserData,
        GetShaderBase,
        LoadAddressU32,
        ReadConstBuffer,
        LoadBufferU32,
        ReadConst,
        LoadAddressU8,
        LoadAddressU16,
    );
}
