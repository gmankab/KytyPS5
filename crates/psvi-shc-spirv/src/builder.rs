// GPL-2.0-only. Low-level SPIR-V 1.5 binary builder (pure Rust, zero unsafe).

/// SPIR-V magic number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word.
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

/// Selected SPIR-V opcodes used by the emitter.
#[allow(dead_code)]
pub mod op {
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const EXTENSION: u16 = 10;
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
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const ALL: u16 = 155;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const U_DIV: u16 = 134;
    pub const U_MOD: u16 = 137;
    pub const F_MUL: u16 = 133;
    pub const F_DIV: u16 = 136;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const ORDERED: u16 = 162;
    pub const UNORDERED: u16 = 163;
    pub const F_CONVERT: u16 = 115;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const DOT: u16 = 148;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    // SPV_KHR_ray_query / SPV_KHR_ray_tracing (Khronos SPIRV-Headers spirv.hpp)
    pub const CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR: u16 = 4447;
    pub const TYPE_RAY_QUERY_KHR: u16 = 4472;
    pub const RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
    pub const RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
    pub const RAY_QUERY_PROCEED_KHR: u16 = 4477;
    pub const TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
    pub const RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
    pub const RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
    pub const RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR: u16 = 6021;
    pub const RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
    pub const RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
    pub const RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;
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
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
}

/// GLSL.std.450 extended instruction numbers.
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const POW: u32 = 26;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const N_CLAMP: u32 = 81;
    pub const FMA: u32 = 50;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const PACK_DOUBLE_2X32: u32 = 59;
    pub const UNPACK_DOUBLE_2X32: u32 = 65;
    pub const UNPACK_SNORM_2X16: u32 = 60;
    pub const UNPACK_UNORM_2X16: u32 = 61;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_U_MSB: u32 = 75;
}

/// SPIR-V capability constants.
pub mod cap {
    pub const SHADER: u32 = 1;
    pub const INT64: u32 = 11;
    pub const SHADER_CLOCK_KHR: u32 = 60;
    pub const FLOAT64: u32 = 10;
    pub const INT64_ATOMICS: u32 = 12;
    pub const WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR: u32 = 4428;
    pub const IMAGE_QUERY: u32 = 50;
    pub const MIN_LOD: u32 = 42;
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const CLIP_DISTANCE: u32 = 32;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5304;
    pub const STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5305;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    pub const STORAGE_BUFFER_16_BIT_ACCESS: u32 = 4433;
    pub const STORAGE_BUFFER_8_BIT_ACCESS: u32 = 4448;
    pub const RAY_QUERY_KHR: u32 = 4472;
}

/// SPIR-V storage classes.
pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const FUNCTION: u32 = 7;
    pub const INPUT: u32 = 1;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// SPIR-V decorations.
pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const NON_WRITABLE: u32 = 24;
    pub const RESTRICT: u32 = 19;
    pub const ALIASED: u32 = 20;
    pub const NO_CONTRACTION: u32 = 42;
    pub const LOCATION: u32 = 30;
    pub const INDEX: u32 = 32;
    pub const FLAT: u32 = 14;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const PER_VERTEX_KHR: u32 = 5285;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NON_UNIFORM: u32 = 5300;
}

/// SPIR-V built-in IDs.
pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const FRAG_COORD: u32 = 15;
    pub const FRONT_FACING: u32 = 17;
    pub const FRAG_DEPTH: u32 = 22;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const BARY_COORD_KHR: u32 = 5286;
    pub const BARY_COORD_NO_PERSP_KHR: u32 = 5287;
}

/// SPIR-V execution models.
pub mod exec_model {
    pub const VERTEX: u32 = 0;
    pub const FRAGMENT: u32 = 4;
    pub const GL_COMPUTE: u32 = 5;
}

/// SPIR-V execution modes.
pub mod exec_mode {
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const DEPTH_REPLACING: u32 = 12;
    pub const EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const LOCAL_SIZE: u32 = 17;
}

/// Structured multi-section SPIR-V binary builder.
#[derive(Default)]
pub struct SpirvBuilder {
    next_id: u32,
    pub capabilities: Vec<u32>,
    pub extensions: Vec<u32>,
    pub ext_imports: Vec<u32>,
    pub memory_model: Vec<u32>,
    pub entry_points: Vec<u32>,
    pub execution_modes: Vec<u32>,
    pub annotations: Vec<u32>,
    pub types_globals: Vec<u32>,
    pub functions: Vec<u32>,
}

impl SpirvBuilder {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Self::default()
        }
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn emit_into(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let word_count = (1 + operands.len()) as u32;
        buf.push((word_count << 16) | u32::from(opcode));
        buf.extend_from_slice(operands);
    }

    pub fn emit_string_words(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let word_len = (bytes.len() + 1).div_ceil(4);
        let mut words = vec![0u32; word_len];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    pub fn capability(&mut self, c: u32) {
        if self.capabilities.chunks(2).any(|w| w.get(1) == Some(&c)) {
            return;
        }
        Self::emit_into(&mut self.capabilities, op::CAPABILITY, &[c]);
    }

    pub fn extension(&mut self, name: &str) {
        let words = Self::emit_string_words(name);
        let header = ((1 + words.len()) as u32) << 16 | u32::from(op::EXTENSION);
        let mut i = 0;
        while i < self.extensions.len() {
            let wc = (self.extensions[i] >> 16) as usize;
            if wc == 0 || i + wc > self.extensions.len() {
                break;
            }
            if self.extensions[i] == header && self.extensions[i + 1..i + wc] == words[..] {
                return;
            }
            i += wc;
        }
        Self::emit_into(&mut self.extensions, op::EXTENSION, &words);
    }

    pub fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.alloc_id();
        let mut ops = vec![id];
        ops.extend(Self::emit_string_words(name));
        Self::emit_into(&mut self.ext_imports, op::EXT_INST_IMPORT, &ops);
        id
    }

    pub fn memory_model(&mut self, addressing: u32, memory: u32) {
        Self::emit_into(&mut self.memory_model, op::MEMORY_MODEL, &[addressing, memory]);
    }

    pub fn entry_point(&mut self, model: u32, func: u32, name: &str, interfaces: &[u32]) {
        let mut ops = vec![model, func];
        ops.extend(Self::emit_string_words(name));
        ops.extend_from_slice(interfaces);
        Self::emit_into(&mut self.entry_points, op::ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, func: u32, mode: u32, literals: &[u32]) {
        let mut ops = vec![func, mode];
        ops.extend_from_slice(literals);
        Self::emit_into(&mut self.execution_modes, op::EXECUTION_MODE, &ops);
    }

    pub fn decorate(&mut self, target: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, decoration];
        ops.extend_from_slice(literals);
        Self::emit_into(&mut self.annotations, op::DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, target: u32, member: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, member, decoration];
        ops.extend_from_slice(literals);
        Self::emit_into(&mut self.annotations, op::MEMBER_DECORATE, &ops);
    }

    pub fn finish(self) -> Vec<u32> {
        let total = 5
            + self.capabilities.len()
            + self.extensions.len()
            + self.ext_imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.execution_modes.len()
            + self.annotations.len()
            + self.types_globals.len()
            + self.functions.len();
        let mut out = Vec::with_capacity(total);
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(0); // generator
        out.push(self.next_id);
        out.push(0); // schema
        out.extend_from_slice(&self.capabilities);
        out.extend_from_slice(&self.extensions);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.execution_modes);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.types_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}
