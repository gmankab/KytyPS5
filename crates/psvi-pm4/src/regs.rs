//! Register spaces, file sizes and the registers PSVI's tools name, as KytyPS5 defines them
//! (`src/graphics/guest_gpu/pm4.h`), plus the AGC driver user-data tags (`src/libs/agc.cpp`).

/// A register file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RegSpace {
    /// Context registers (SET_CONTEXT_REG, offset from 0xA000).
    Context,
    /// Persistent shader registers (SET_SH_REG, offset from 0x2C00).
    Sh,
    /// User-config registers (SET_UCONFIG_REG, offset from 0xC000).
    Uconfig,
}

impl RegSpace {
    pub const ALL: [RegSpace; 3] = [RegSpace::Context, RegSpace::Sh, RegSpace::Uconfig];

    /// Number of registers KytyPS5 models in this file.
    pub const fn size(self) -> usize {
        match self {
            Self::Context => CX_NUM,
            Self::Sh => SH_NUM,
            Self::Uconfig => UC_NUM,
        }
    }

    /// The register offset KytyPS5 treats as "no register" in this file.
    pub const fn nop_offset(self) -> u32 {
        match self {
            Self::Context => CX_NOP,
            Self::Sh => SH_NOP,
            Self::Uconfig => UC_NOP,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Context => "CX",
            Self::Sh => "SH",
            Self::Uconfig => "UC",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Context => 0,
            Self::Sh => 1,
            Self::Uconfig => 2,
        }
    }
}

pub const CX_NUM: usize = 0x400;
pub const SH_NUM: usize = 0x300;
pub const UC_NUM: usize = 0x4000;
pub const CX_NOP: u32 = 0xDB;
pub const SH_NOP: u32 = 0x280;
pub const UC_NOP: u32 = 0xA2;

/// Bits 28..30 of a register offset dword select a register "index" mode; KytyPS5 masks them off
/// (`NormalizeRegisterOffset`).
pub const REGISTER_SELECTOR_MASK: u32 = 0x7000_0000;

pub const fn normalize_offset(raw: u32) -> u32 {
    raw & !REGISTER_SELECTOR_MASK
}

// Context registers.
pub const DB_Z_INFO: u32 = 0x10;
pub const DB_Z_READ_BASE: u32 = 0x12;
pub const DB_Z_WRITE_BASE: u32 = 0x14;
pub const CB_TARGET_MASK: u32 = 0x8E;
pub const DB_DEPTH_CONTROL: u32 = 0x200;
pub const VGT_SHADER_STAGES_EN: u32 = 0x2D5;
pub const CB_COLOR0_BASE: u32 = 0x318;
/// Stride between the CB_COLORn register groups.
pub const CB_COLOR_STRIDE: u32 = 0xF;
pub const CB_COLOR0_INFO: u32 = 0x31C;

// Shader registers.
pub const SPI_SHADER_PGM_LO_PS: u32 = 0x8;
pub const SPI_SHADER_PGM_HI_PS: u32 = 0x9;
pub const SPI_SHADER_USER_DATA_PS_0: u32 = 0xC;
pub const SPI_SHADER_PGM_LO_GS: u32 = 0x88;
pub const SPI_SHADER_USER_DATA_GS_0: u32 = 0x8C;
pub const SPI_SHADER_PGM_LO_ES: u32 = 0xC8;
pub const SPI_SHADER_PGM_LO_HS: u32 = 0x108;
pub const SPI_SHADER_USER_DATA_HS_0: u32 = 0x10C;
pub const SPI_SHADER_PGM_LO_LS: u32 = 0x148;
pub const COMPUTE_NUM_THREAD_X: u32 = 0x207;
pub const COMPUTE_PGM_LO: u32 = 0x20C;
pub const COMPUTE_PGM_HI: u32 = 0x20D;
pub const COMPUTE_USER_DATA_0: u32 = 0x240;

// User-config registers.
pub const VGT_PRIMITIVE_TYPE: u32 = 0x242;
pub const VGT_INDEX_TYPE: u32 = 0x243;
pub const GE_CNTL: u32 = 0x25B;
/// AGC driver user data: a tag in bits 24..31 names an operation (flip, wait-flip-done, queue
/// reset) or brackets a driver packet sequence.
pub const SQ_THREAD_TRACE_USERDATA_2: u32 = 0x342;

/// Shader stages whose program address registers (PGM_LO, PGM_HI = LO + 1) PSVI tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Ps,
    Gs,
    Es,
    Hs,
    Ls,
    Cs,
}

impl Stage {
    pub const ALL: [Stage; 6] = [Stage::Ps, Stage::Gs, Stage::Es, Stage::Hs, Stage::Ls, Stage::Cs];
    pub const GRAPHICS: [Stage; 5] = [Stage::Ps, Stage::Gs, Stage::Es, Stage::Hs, Stage::Ls];

    pub const fn pgm_lo(self) -> u32 {
        match self {
            Self::Ps => SPI_SHADER_PGM_LO_PS,
            Self::Gs => SPI_SHADER_PGM_LO_GS,
            Self::Es => SPI_SHADER_PGM_LO_ES,
            Self::Hs => SPI_SHADER_PGM_LO_HS,
            Self::Ls => SPI_SHADER_PGM_LO_LS,
            Self::Cs => COMPUTE_PGM_LO,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ps => "PS",
            Self::Gs => "GS",
            Self::Es => "ES",
            Self::Hs => "HS",
            Self::Ls => "LS",
            Self::Cs => "CS",
        }
    }
}

// AGC driver user-data tags (SET_UCONFIG_REG of SQ_THREAD_TRACE_USERDATA_2).
pub const USERDATA_TAG_FLIP: u32 = 0xC700_0000;
pub const USERDATA_TAG_WAIT_FLIP_DONE: u32 = 0xCB00_0000;
pub const USERDATA_TAG_RESET_QUEUE: u32 = 0xCE00_0000;
/// A flip block (tag, WRITE_DATA, RELEASE_MEM, NOP padding) is this many dwords.
pub const FLIP_PACKET_DW: usize = 64;
/// A wait-flip-done block (tag, WAIT_REG_MEM_64 or NOP, end tag, NOP padding).
pub const WAIT_FLIP_DONE_PACKET_DW: usize = 32;

pub const AGC_DRAW_INDEX_IND_MULTI_BEGIN_TAG: u32 = 0xc600_0005;
pub const AGC_DRAW_INDEX_MULTI_INST_BEGIN_TAG: u32 = 0xc600_0006;
pub const AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG: u32 = 0xc600_0008;
pub const AGC_DRAW_END_TAG: u32 = 0xc600_0000;
pub const AGC_WAIT_USER_DATA_BEGIN_32_TAG: u32 = 0xc801_0000;
pub const AGC_WAIT_USER_DATA_BEGIN_64_TAG: u32 = 0xc802_0000;
pub const AGC_WAIT_USER_DATA_END_TAG: u32 = 0xc800_0000;
pub const AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG: u32 = 0xc901_0000;
pub const AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG: u32 = 0xc902_0000;
pub const AGC_MEM_SEMAPHORE_END_TAG: u32 = 0xc900_0000;
/// Packet size (dwords, with header) of the "begin" user-data packet of a wait or semaphore.
pub const AGC_WAIT_USER_DATA_BEGIN_DW: usize = 4;
/// Packet size of the other AGC internal user-data packets.
pub const AGC_INTERNAL_DATA_PACKET_SIZE_DW: usize = 3;

/// Queue reset operation bits (the tag's low 16 bits).
pub mod reset_queue_op {
    pub const CX_STATE: u32 = 1 << 0;
    pub const SH_STATE: u32 = 1 << 1;
    pub const UC_STATE: u32 = 1 << 2;
    pub const INSTANCE_COUNT: u32 = 1 << 3;
    pub const INDEX_ATTRIBUTES: u32 = 1 << 4;
    pub const BASE_INDIRECT_POINTERS: u32 = 1 << 5;
    pub const FLUSH_CACHES: u32 = 1 << 6;
    pub const POP_CONTEXT: u32 = 1 << 10;
}
