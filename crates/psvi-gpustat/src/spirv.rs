//! Minimal SPIR-V word-stream parser and writer (no validation beyond structure).

use crate::error::{GpustatError, Result};

/// SPIR-V magic number.
pub const MAGIC: u32 = 0x0723_0203;

/// Opcodes this crate looks at (numbers from the SPIR-V unified headers).
#[allow(missing_docs)]
pub mod op {
    pub const NAME: u16 = 5;
    pub const EXT_INST: u16 = 12;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const COPY_MEMORY: u16 = 63;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 94;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_FORMAT: u16 = 101;
    pub const IMAGE_QUERY_SAMPLES: u16 = 107;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const COPY_OBJECT: u16 = 83;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_MOD: u16 = 141;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const U_LESS_THAN: u16 = 176;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX: u16 = 207;
    pub const FWIDTH_COARSE: u16 = 215;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
    pub const IMAGE_SPARSE_READ: u16 = 320;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const DEMOTE_TO_HELPER: u16 = 5380;
    pub const ATOMIC_F_MIN_EXT: u16 = 5614;
    pub const ATOMIC_F_MAX_EXT: u16 = 5615;
    pub const ATOMIC_F_ADD_EXT: u16 = 6035;
    pub const RAY_QUERY_FIRST: u16 = 4472;
    pub const RAY_QUERY_LAST: u16 = 4477;
}

/// Storage classes.
#[allow(missing_docs)]
pub mod sc {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// Decorations.
#[allow(missing_docs)]
pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const BUFFER_BLOCK: u32 = 3;
    pub const BUILT_IN: u32 = 11;
    pub const FLAT: u32 = 14;
    pub const VOLATILE: u32 = 21;
    pub const COHERENT: u32 = 23;
    pub const LOCATION: u32 = 30;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
}

/// One instruction: opcode and its operand words (without the leading count/opcode word).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inst {
    /// Opcode.
    pub op: u16,
    /// Operand words.
    pub w: Vec<u32>,
}

impl Inst {
    /// Operand word `i`, 0 when absent (guest-derived input: never panics).
    pub fn at(&self, i: usize) -> u32 {
        self.w.get(i).copied().unwrap_or(0)
    }
}

/// A parsed module.
#[derive(Clone, Debug)]
pub struct Module {
    /// The five header words.
    pub header: [u32; 5],
    /// Instructions in order.
    pub insts: Vec<Inst>,
}

impl Module {
    /// Parses a word stream.
    pub fn parse(words: &[u32]) -> Result<Module> {
        if words.len() < 5 {
            return Err(GpustatError::BadSpirv("shorter than the header".into()));
        }
        if words[0] != MAGIC {
            return Err(GpustatError::BadSpirv(format!("magic {:#x}", words[0])));
        }
        let mut header = [0u32; 5];
        header.copy_from_slice(&words[..5]);
        let mut insts = Vec::with_capacity(words.len() / 4);
        let mut i = 5usize;
        while i < words.len() {
            let first = words[i];
            let count = (first >> 16) as usize;
            let opcode = (first & 0xffff) as u16;
            if count == 0 || i + count > words.len() {
                return Err(GpustatError::BadSpirv(format!(
                    "bad word count {count} at word {i}"
                )));
            }
            insts.push(Inst {
                op: opcode,
                w: words[i + 1..i + count].to_vec(),
            });
            i += count;
        }
        Ok(Module { header, insts })
    }

    /// Parses little-endian bytes.
    pub fn parse_bytes(bytes: &[u8]) -> Result<Module> {
        if bytes.len() % 4 != 0 {
            return Err(GpustatError::BadSpirv(
                "byte length not a multiple of 4".into(),
            ));
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Module::parse(&words)
    }

    /// Serialises back to words.
    pub fn to_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.insts.len() * 4 + 5);
        out.extend_from_slice(&self.header);
        for inst in &self.insts {
            out.push((((inst.w.len() + 1) as u32) << 16) | inst.op as u32);
            out.extend_from_slice(&inst.w);
        }
        out
    }

    /// Serialises to little-endian bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_words()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }

    /// The id bound (header word 3).
    pub fn bound(&self) -> u32 {
        self.header[3]
    }

    /// Allocates a fresh id.
    pub fn fresh_id(&mut self) -> u32 {
        let id = self.header[3];
        self.header[3] += 1;
        id
    }
}

/// Whether the opcode has a result type operand (word 0) and result id (word 1).
/// Covers the instructions that occur inside function bodies of the translator's output.
pub fn has_result_type(opc: u16) -> bool {
    use op::*;
    match opc {
        LABEL | BRANCH | BRANCH_CONDITIONAL | SWITCH | KILL | RETURN | RETURN_VALUE
        | UNREACHABLE | LOOP_MERGE | SELECTION_MERGE | STORE | COPY_MEMORY | CONTROL_BARRIER
        | MEMORY_BARRIER | IMAGE_WRITE | FUNCTION_END | TERMINATE_INVOCATION | DEMOTE_TO_HELPER => {
            false
        }
        // OpAtomicStore
        228 => false,
        // ray query procedures without result
        4473..=4476 => false,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_errors() {
        let words = vec![
            MAGIC,
            0x10300,
            0,
            10,
            0,
            (2 << 16) | 17,
            1,
            (3 << 16) | 14,
            0,
            1,
        ];
        let m = Module::parse(&words).unwrap();
        assert_eq!(m.insts.len(), 2);
        assert_eq!(m.to_words(), words);
        assert!(Module::parse(&words[..3]).is_err());
        let mut bad = words.clone();
        bad[5] = (40 << 16) | 17;
        assert!(Module::parse(&bad).is_err());
        let mut zero = words;
        zero[5] = 17;
        assert!(Module::parse(&zero).is_err());
    }
}
