//! PM4 type-3 opcodes, NOP sub-codes and header helpers, as KytyPS5 defines them
//! (`src/graphics/guest_gpu/pm4.h`).

pub const IT_NOP: u8 = 0x10;
pub const IT_SET_BASE: u8 = 0x11;
pub const IT_CLEAR_STATE: u8 = 0x12;
pub const IT_INDEX_BUFFER_SIZE: u8 = 0x13;
pub const IT_DISPATCH_DIRECT: u8 = 0x15;
pub const IT_DISPATCH_INDIRECT: u8 = 0x16;
pub const IT_SET_PREDICATION: u8 = 0x20;
pub const IT_COND_EXEC: u8 = 0x22;
pub const IT_DRAW_INDIRECT: u8 = 0x24;
pub const IT_DRAW_INDEX_INDIRECT: u8 = 0x25;
pub const IT_INDEX_BASE: u8 = 0x26;
pub const IT_DRAW_INDEX_2: u8 = 0x27;
pub const IT_CONTEXT_CONTROL: u8 = 0x28;
pub const IT_INDEX_TYPE: u8 = 0x2A;
pub const IT_DRAW_INDIRECT_MULTI: u8 = 0x2C;
pub const IT_DRAW_INDEX_AUTO: u8 = 0x2D;
pub const IT_NUM_INSTANCES: u8 = 0x2F;
pub const IT_DRAW_INDEX_OFFSET_2: u8 = 0x35;
pub const IT_WRITE_DATA: u8 = 0x37;
pub const IT_DRAW_INDEX_INDIRECT_MULTI: u8 = 0x38;
pub const IT_MEM_SEMAPHORE: u8 = 0x39;
pub const IT_DRAW_INDEX_MULTI_INST: u8 = 0x3A;
pub const IT_WAIT_REG_MEM: u8 = 0x3C;
pub const IT_INDIRECT_BUFFER: u8 = 0x3F;
pub const IT_COPY_DATA: u8 = 0x40;
pub const IT_CP_DMA: u8 = 0x41;
pub const IT_PFP_SYNC_ME: u8 = 0x42;
pub const IT_SURFACE_SYNC: u8 = 0x43;
pub const IT_EVENT_WRITE: u8 = 0x46;
pub const IT_RELEASE_MEM: u8 = 0x49;
pub const IT_DMA_DATA: u8 = 0x50;
pub const IT_ACQUIRE_MEM: u8 = 0x58;
pub const IT_REWIND: u8 = 0x59;
pub const IT_SET_SH_REG_INDIRECT: u8 = 0x63;
pub const IT_SET_UCONFIG_REG_INDIRECT: u8 = 0x64;
pub const IT_SET_CONFIG_REG: u8 = 0x68;
pub const IT_SET_CONTEXT_REG: u8 = 0x69;
pub const IT_SET_SH_REG: u8 = 0x76;
pub const IT_SET_QUEUE_REG: u8 = 0x78;
pub const IT_SET_UCONFIG_REG: u8 = 0x79;
pub const IT_SET_UCONFIG_REG_INDEX: u8 = 0x7A;
pub const IT_DISPATCH_DRAW: u8 = 0x8D;
pub const IT_GET_LOD_STATS: u8 = 0x8E;
pub const IT_WAIT_REG_MEM_64: u8 = 0x93;
pub const IT_SET_CONTEXT_REG_INDIRECT: u8 = 0x9F;

/// KytyPS5's custom operations carried by a type-3 NOP in the header's R field (bits 2..7).
pub const R_ZERO: u8 = 0x00;
pub const R_PUSH_MARKER: u8 = 0x0B;
pub const R_POP_MARKER: u8 = 0x0C;
pub const R_CONTEXT_STATE: u8 = 0x1A;
pub const R_PSSR: u8 = 0x1B;

/// Opcodes KytyPS5's command processor executes (it stops on any other).
pub const HANDLED: &[u8] = &[
    IT_NOP,
    IT_SET_BASE,
    IT_CLEAR_STATE,
    IT_INDEX_BUFFER_SIZE,
    IT_DISPATCH_DIRECT,
    IT_DISPATCH_INDIRECT,
    IT_SET_PREDICATION,
    IT_COND_EXEC,
    IT_DRAW_INDIRECT,
    IT_DRAW_INDEX_INDIRECT,
    IT_INDEX_BASE,
    IT_DRAW_INDEX_2,
    IT_INDEX_TYPE,
    IT_DRAW_INDIRECT_MULTI,
    IT_DRAW_INDEX_AUTO,
    IT_NUM_INSTANCES,
    IT_DRAW_INDEX_OFFSET_2,
    IT_WRITE_DATA,
    IT_DRAW_INDEX_INDIRECT_MULTI,
    IT_MEM_SEMAPHORE,
    IT_DRAW_INDEX_MULTI_INST,
    IT_WAIT_REG_MEM,
    IT_INDIRECT_BUFFER,
    IT_COPY_DATA,
    IT_PFP_SYNC_ME,
    IT_EVENT_WRITE,
    IT_RELEASE_MEM,
    IT_DMA_DATA,
    IT_ACQUIRE_MEM,
    IT_REWIND,
    IT_SET_SH_REG_INDIRECT,
    IT_SET_UCONFIG_REG_INDIRECT,
    IT_SET_CONTEXT_REG,
    IT_SET_SH_REG,
    IT_SET_UCONFIG_REG,
    IT_SET_UCONFIG_REG_INDEX,
    IT_GET_LOD_STATS,
    IT_WAIT_REG_MEM_64,
    IT_SET_CONTEXT_REG_INDIRECT,
];

/// The opcode's name, or `None` for opcodes KytyPS5 does not define.
pub fn opcode_name(op: u8) -> Option<&'static str> {
    Some(match op {
        IT_NOP => "NOP",
        IT_SET_BASE => "SET_BASE",
        IT_CLEAR_STATE => "CLEAR_STATE",
        IT_INDEX_BUFFER_SIZE => "INDEX_BUFFER_SIZE",
        IT_DISPATCH_DIRECT => "DISPATCH_DIRECT",
        IT_DISPATCH_INDIRECT => "DISPATCH_INDIRECT",
        IT_SET_PREDICATION => "SET_PREDICATION",
        IT_COND_EXEC => "COND_EXEC",
        IT_DRAW_INDIRECT => "DRAW_INDIRECT",
        IT_DRAW_INDEX_INDIRECT => "DRAW_INDEX_INDIRECT",
        IT_INDEX_BASE => "INDEX_BASE",
        IT_DRAW_INDEX_2 => "DRAW_INDEX_2",
        IT_CONTEXT_CONTROL => "CONTEXT_CONTROL",
        IT_INDEX_TYPE => "INDEX_TYPE",
        IT_DRAW_INDIRECT_MULTI => "DRAW_INDIRECT_MULTI",
        IT_DRAW_INDEX_AUTO => "DRAW_INDEX_AUTO",
        IT_NUM_INSTANCES => "NUM_INSTANCES",
        IT_DRAW_INDEX_OFFSET_2 => "DRAW_INDEX_OFFSET_2",
        IT_WRITE_DATA => "WRITE_DATA",
        IT_DRAW_INDEX_INDIRECT_MULTI => "DRAW_INDEX_INDIRECT_MULTI",
        IT_MEM_SEMAPHORE => "MEM_SEMAPHORE",
        IT_DRAW_INDEX_MULTI_INST => "DRAW_INDEX_MULTI_INST",
        IT_WAIT_REG_MEM => "WAIT_REG_MEM",
        IT_INDIRECT_BUFFER => "INDIRECT_BUFFER",
        IT_COPY_DATA => "COPY_DATA",
        IT_CP_DMA => "CP_DMA",
        IT_PFP_SYNC_ME => "PFP_SYNC_ME",
        IT_SURFACE_SYNC => "SURFACE_SYNC",
        IT_EVENT_WRITE => "EVENT_WRITE",
        IT_RELEASE_MEM => "RELEASE_MEM",
        IT_DMA_DATA => "DMA_DATA",
        IT_ACQUIRE_MEM => "ACQUIRE_MEM",
        IT_REWIND => "REWIND",
        IT_SET_SH_REG_INDIRECT => "SET_SH_REG_INDIRECT",
        IT_SET_UCONFIG_REG_INDIRECT => "SET_UCONFIG_REG_INDIRECT",
        IT_SET_CONFIG_REG => "SET_CONFIG_REG",
        IT_SET_CONTEXT_REG => "SET_CONTEXT_REG",
        IT_SET_SH_REG => "SET_SH_REG",
        IT_SET_QUEUE_REG => "SET_QUEUE_REG",
        IT_SET_UCONFIG_REG => "SET_UCONFIG_REG",
        IT_SET_UCONFIG_REG_INDEX => "SET_UCONFIG_REG_INDEX",
        IT_DISPATCH_DRAW => "DISPATCH_DRAW",
        IT_GET_LOD_STATS => "GET_LOD_STATS",
        IT_WAIT_REG_MEM_64 => "WAIT_REG_MEM_64",
        IT_SET_CONTEXT_REG_INDIRECT => "SET_CONTEXT_REG_INDIRECT",
        _ => return None,
    })
}

/// A type-3 header: `0xC0000000 | (len - 2) << 16 | op << 8 | r << 2` (KytyPS5 `KYTY_PM4`);
/// `len` counts the header.
pub const fn header(len: u32, op: u8, r: u8) -> u32 {
    0xC000_0000 | ((len.wrapping_sub(2) & 0x3fff) << 16) | ((op as u32) << 8) | (((r as u32) & 0x3f) << 2)
}

/// Packet type (bits 30..31).
pub const fn header_type(h: u32) -> u32 {
    h >> 30
}

pub const fn header_opcode(h: u32) -> u8 {
    (h >> 8) as u8
}

/// The R field (bits 2..7): KytyPS5's custom NOP code, the SET_BASE shader type (bits 1..2
/// overlap it) and the driver user-data marker (R = 1 in a DCB).
pub const fn header_r(h: u32) -> u8 {
    ((h >> 2) & 0x3f) as u8
}

/// Packet size in dwords including the header, per the header's count field.
pub const fn header_len(h: u32) -> u32 {
    ((h >> 16) & 0x3fff) + 2
}

/// Bit 0: the packet is predicated (skipped while predication is active).
pub const fn header_predicated(h: u32) -> bool {
    h & 1 != 0
}

/// One-dword fillers KytyPS5 steps over: the type-2 filler `0x80000000` and the 1-dword NOP
/// form (`header & 0x3fffff00 == 0x3fff1000`, KytyPS5 `Pm4::PacketSizeDw`).
pub const fn is_filler(h: u32) -> bool {
    h == 0x8000_0000 || (h & 0x3fff_ff00) == 0x3fff_1000
}
