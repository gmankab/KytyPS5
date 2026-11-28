//! Register state as immutable, independently versioned groups.
//!
//! The register files are partitioned into [`Group`]s (every context register and every non
//! user-data shader register belongs to exactly one group; user-config registers in
//! [`UC_WINDOW`] form one group). A [`GroupVersion`] is the full content of one group at one
//! point; a [`StateSnapshot`] is one version handle per group. Evidence says ~17 register writes
//! separate two ops, ~70% of them user data (carried per record, not in groups), and only 86-99
//! render-target changes happen per frame (E3 §1, §3), so consecutive ops share almost all
//! groups and most ops share the whole snapshot.
//!
//! Versions and snapshots are delta-coded in the stream: a segment output carries only the
//! versions and snapshots created in it; ids are global and increase monotonically, so a consumer
//! keeps an id -> content map.

use serde::{Deserialize, Serialize};

/// A register file (offsets as in PM4 packets: context from 0xA000, SH from 0x2C00, user
/// config from 0xC000).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegSpace {
    Context,
    Sh,
    Uconfig,
}

impl RegSpace {
    pub const ALL: [RegSpace; 3] = [RegSpace::Context, RegSpace::Sh, RegSpace::Uconfig];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Context => "CX",
            Self::Sh => "SH",
            Self::Uconfig => "UC",
        }
    }
}

/// Modelled register file sizes (as KytyPS5 models them).
pub const CX_NUM: u32 = 0x400;
pub const SH_NUM: u32 = 0x300;
pub const UC_NUM: u32 = 0x4000;
/// The user-config registers that are part of the state groups.
pub const UC_WINDOW: (u32, u32) = (0x200, 0x400);

/// One register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RegRef {
    pub space: RegSpace,
    pub offset: u16,
}

/// Registers `[start, end)` of one file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegRange {
    pub space: RegSpace,
    pub start: u16,
    pub end: u16,
}

const fn r(space: RegSpace, start: u16, end: u16) -> RegRange {
    RegRange { space, start, end }
}

impl RegRange {
    pub const fn len(&self) -> usize {
        (self.end - self.start) as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub const fn contains(&self, space: RegSpace, offset: u32) -> bool {
        self.space as u8 == space as u8 && offset >= self.start as u32 && offset < self.end as u32
    }
}

/// Shader stages that receive user data (as KytyPS5 models them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum UdStage {
    Ps,
    /// The GS hardware stage (NGG: the ES program's user data). // E3 §1 (user data GS 4-11)
    Gs,
    Hs,
    Cs,
}

impl UdStage {
    pub const ALL: [UdStage; 4] = [UdStage::Ps, UdStage::Gs, UdStage::Hs, UdStage::Cs];
    pub const GRAPHICS: [UdStage; 3] = [UdStage::Ps, UdStage::Gs, UdStage::Hs];

    /// SH offset of user-data word 0.
    pub const fn base(self) -> u32 {
        match self {
            Self::Ps => 0x00C,
            Self::Gs => 0x08C,
            Self::Hs => 0x10C,
            Self::Cs => 0x240,
        }
    }

    /// Number of user-data registers.
    pub const fn words(self) -> u32 {
        match self {
            Self::Cs => 16,
            _ => 32,
        }
    }

    /// SH offset of the stage's PGM_RSRC2 (USER_SGPR in bits 1..5, USER_SGPR_MSB in bit 27 for
    /// the graphics stages).
    pub const fn rsrc2(self) -> u32 {
        match self {
            Self::Ps => 0x00B,
            Self::Gs => 0x08B,
            Self::Hs => 0x10B,
            Self::Cs => 0x213,
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ps => "PS",
            Self::Gs => "GS",
            Self::Hs => "HS",
            Self::Cs => "CS",
        }
    }

    /// The stage whose user data holds SH register `offset`, with the word index.
    pub const fn of_sh(offset: u32) -> Option<(UdStage, u32)> {
        let mut i = 0;
        while i < 4 {
            let s = Self::ALL[i];
            if offset >= s.base() && offset < s.base() + s.words() {
                return Some((s, offset - s.base()));
            }
            i += 1;
        }
        None
    }
}

/// A state group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Group {
    /// Colour targets (CB_COLOR0-7 incl. extended / attrib registers), depth target (DB_*),
    /// CB_TARGET_MASK / CB_SHADER_MASK.
    RenderTargets,
    /// Window / screen / viewport scissors, viewport transforms, guard band.
    Viewport,
    /// Raster, blend, depth-stencil, multisample state.
    Raster,
    /// Graphics shader SH registers (without user data) that rarely change between draws
    /// (everything not in [`Group::GfxPrograms`]).
    GfxShaders,
    /// Compute shader SH registers (without user data) outside [`Group::ComputeProgram`].
    Compute,
    /// All other context registers.
    MiscContext,
    /// User-config registers in [`UC_WINDOW`].
    Uconfig,
    /// The graphics program registers that change with almost every shader switch (program
    /// addresses and resource words of the PS, ES/GS and VS-side stages): split out of
    /// `GfxShaders` so a program change versions 40 words, not 500 (measured churn on the
    /// reference traces, contract C2).
    GfxPrograms,
    /// Context registers that configure shader interfaces: SPI_PS_INPUT_* and
    /// VGT_SHADER_STAGES_EN.
    PsInterface,
    /// Compute program registers (thread counts, program address, resource words): split out
    /// of `Compute` for the same reason as `GfxPrograms`.
    ComputeProgram,
}

pub const GROUP_COUNT: usize = 10;

use RegSpace::{Context as CX, Sh as SH, Uconfig as UC};

const RT: &[RegRange] = &[
    r(CX, 0x000, 0x020),
    r(CX, 0x08E, 0x090),
    r(CX, 0x318, 0x3C0),
];
const VIEWPORT: &[RegRange] = &[
    r(CX, 0x080, 0x08E),
    r(CX, 0x090, 0x0D4),
    r(CX, 0x10F, 0x187),
    r(CX, 0x2FA, 0x2FE),
];
const RASTER: &[RegRange] = &[
    r(CX, 0x100, 0x10F),
    r(CX, 0x1E0, 0x1E8),
    r(CX, 0x200, 0x210),
    r(CX, 0x280, 0x284),
    r(CX, 0x292, 0x294),
    r(CX, 0x2DC, 0x2E4),
    r(CX, 0x2F5, 0x2FA),
    r(CX, 0x2FE, 0x310),
];
const GFX_SHADERS: &[RegRange] = &[
    r(SH, 0x02C, 0x080),
    r(SH, 0x0AC, 0x0C0),
    r(SH, 0x0D0, 0x10C),
    r(SH, 0x12C, 0x200),
];
const GFX_PROGRAMS: &[RegRange] = &[
    r(SH, 0x000, 0x00C),
    r(SH, 0x080, 0x08C),
    r(SH, 0x0C0, 0x0D0),
];
const PS_INTERFACE: &[RegRange] = &[r(CX, 0x191, 0x1E0), r(CX, 0x2D5, 0x2D6)];
const COMPUTE: &[RegRange] = &[r(SH, 0x230, 0x240), r(SH, 0x250, 0x300)];
const COMPUTE_PROGRAM: &[RegRange] = &[r(SH, 0x200, 0x230)];
const MISC_CX: &[RegRange] = &[
    r(CX, 0x020, 0x080),
    r(CX, 0x0D4, 0x100),
    r(CX, 0x187, 0x191),
    r(CX, 0x1E8, 0x200),
    r(CX, 0x210, 0x280),
    r(CX, 0x284, 0x292),
    r(CX, 0x294, 0x2D5),
    r(CX, 0x2D6, 0x2DC),
    r(CX, 0x2E4, 0x2F5),
    r(CX, 0x310, 0x318),
    r(CX, 0x3C0, 0x400),
];
const UCONFIG: &[RegRange] = &[r(UC, UC_WINDOW.0 as u16, UC_WINDOW.1 as u16)];

impl Group {
    pub const ALL: [Group; GROUP_COUNT] = [
        Group::RenderTargets,
        Group::Viewport,
        Group::Raster,
        Group::GfxShaders,
        Group::Compute,
        Group::MiscContext,
        Group::Uconfig,
        Group::GfxPrograms,
        Group::PsInterface,
        Group::ComputeProgram,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> Option<Group> {
        Self::ALL.get(i).copied()
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::RenderTargets => "render-targets",
            Self::Viewport => "viewport",
            Self::Raster => "raster",
            Self::GfxShaders => "gfx-shaders",
            Self::Compute => "compute",
            Self::MiscContext => "misc-context",
            Self::Uconfig => "uconfig",
            Self::GfxPrograms => "gfx-programs",
            Self::PsInterface => "ps-interface",
            Self::ComputeProgram => "compute-program",
        }
    }

    /// The registers of the group; a version's values are these ranges' values concatenated.
    pub const fn ranges(self) -> &'static [RegRange] {
        match self {
            Self::RenderTargets => RT,
            Self::Viewport => VIEWPORT,
            Self::Raster => RASTER,
            Self::GfxShaders => GFX_SHADERS,
            Self::Compute => COMPUTE,
            Self::MiscContext => MISC_CX,
            Self::Uconfig => UCONFIG,
            Self::GfxPrograms => GFX_PROGRAMS,
            Self::PsInterface => PS_INTERFACE,
            Self::ComputeProgram => COMPUTE_PROGRAM,
        }
    }

    /// Number of registers (= values per version).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(self) -> usize {
        self.ranges().iter().map(|r| r.len()).sum()
    }

    /// The group holding a register (`None`: user data, or user config outside the window).
    pub fn of(space: RegSpace, offset: u32) -> Option<Group> {
        Self::ALL
            .into_iter()
            .find(|g| g.ranges().iter().any(|r| r.contains(space, offset)))
    }

    /// Index of a register inside a version's values.
    pub fn position(self, space: RegSpace, offset: u32) -> Option<usize> {
        let mut at = 0;
        for rg in self.ranges() {
            if rg.contains(space, offset) {
                return Some(at + (offset - u32::from(rg.start)) as usize);
            }
            at += rg.len();
        }
        None
    }
}

/// Handle of a group version (global, increasing).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct GroupId(pub u32);

/// Handle of a snapshot (global, increasing).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct SnapshotId(pub u32);

/// The content of one group at one point: `len` values in the output's `group_values` from
/// `start`, in [`Group::ranges`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupVersion {
    pub group: Group,
    pub id: GroupId,
    pub start: u32,
    pub len: u32,
}

/// Immutable register state (without user data): one version per group, indexed by
/// [`Group::index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub groups: [GroupId; GROUP_COUNT],
}

impl StateSnapshot {
    pub fn group(&self, g: Group) -> GroupId {
        self.groups[g.index()]
    }
}

/// Well-known registers the consumed-register rules use.
pub mod regs {
    /// CB_TARGET_MASK (context): 4 bits per colour slot.
    pub const CB_TARGET_MASK: u32 = 0x08E;
    /// CB_COLOR0_BASE (context); slot n's main group is at `+ n * CB_COLOR_STRIDE`.
    pub const CB_COLOR0_BASE: u32 = 0x318;
    pub const CB_COLOR_STRIDE: u32 = 0xF;
    /// Extended per-slot registers: 6 arrays of 8 (BASE_EXT, CMASK_BASE_EXT, FMASK_BASE_EXT,
    /// DCC_BASE_EXT, ATTRIB2, ATTRIB3).
    pub const CB_COLOR0_EXT_FIRST: u32 = 0x390;
    pub const CB_COLOR_EXT_ARRAYS: u32 = 6;
    /// VGT_SHADER_STAGES_EN (context), HS_EN = bit 2.
    pub const VGT_SHADER_STAGES_EN: u32 = 0x2D5;
    pub const DB_Z_INFO: u32 = 0x010;
    pub const DB_Z_READ_BASE: u32 = 0x012;
}

/// The colour slot a context register belongs to, if it is a per-slot CB register.
pub const fn color_slot(offset: u32) -> Option<u32> {
    if offset >= regs::CB_COLOR0_BASE && offset < regs::CB_COLOR0_BASE + 8 * regs::CB_COLOR_STRIDE {
        return Some((offset - regs::CB_COLOR0_BASE) / regs::CB_COLOR_STRIDE);
    }
    let ext_end = regs::CB_COLOR0_EXT_FIRST + 8 * regs::CB_COLOR_EXT_ARRAYS;
    if offset >= regs::CB_COLOR0_EXT_FIRST && offset < ext_end {
        return Some((offset - regs::CB_COLOR0_EXT_FIRST) % 8);
    }
    None
}

/// Which registers an op consumes, so comparisons can ignore don't-care registers (K3 §3):
/// colour-target registers of slots the target mask disables, and user-data words beyond the
/// count the bound shader declares (PGM_RSRC2.USER_SGPR).
///
/// Rules:
/// - draw: every context register except per-slot CB registers of slots not in `color_slots`;
///   every graphics SH register in `[0x000, 0x200)` except user data, plus user-data words
///   `[0, user_data[stage])` of PS, GS and (if enabled) HS; every user-config register in
///   [`UC_WINDOW`];
/// - dispatch: compute SH registers in `[0x200, 0x300)` except user data, plus CS user-data words
///   `[0, user_data[Cs])`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Consumed {
    pub dispatch: bool,
    /// Bit n: colour slot n is enabled in CB_TARGET_MASK.
    pub color_slots: u8,
    /// User-data words used, indexed by [`UdStage::index`] (0 for stages not used).
    pub user_data: [u8; 4],
}

impl Consumed {
    pub fn contains(&self, space: RegSpace, offset: u32) -> bool {
        match space {
            RegSpace::Context => {
                !self.dispatch
                    && color_slot(offset).is_none_or(|s| self.color_slots & (1 << s) != 0)
            }
            RegSpace::Sh => {
                if let Some((stage, word)) = UdStage::of_sh(offset) {
                    return (stage == UdStage::Cs) == self.dispatch
                        && word < u32::from(self.user_data[stage.index()]);
                }
                if self.dispatch {
                    (0x200..0x300).contains(&offset)
                } else {
                    offset < 0x200
                }
            }
            RegSpace::Uconfig => !self.dispatch && offset >= UC_WINDOW.0 && offset < UC_WINDOW.1,
        }
    }

    /// The colour-slot mask of a CB_TARGET_MASK value.
    pub fn slots_of_target_mask(mask: u32) -> u8 {
        (0..8)
            .filter(|i| (mask >> (4 * i)) & 0xf != 0)
            .fold(0u8, |m, i| m | (1 << i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_partition_the_files() {
        for space in [RegSpace::Context, RegSpace::Sh] {
            let n = if space == RegSpace::Context {
                CX_NUM
            } else {
                SH_NUM
            };
            for o in 0..n {
                let owners = Group::ALL
                    .iter()
                    .filter(|g| g.ranges().iter().any(|r| r.contains(space, o)))
                    .count();
                let ud = space == RegSpace::Sh && UdStage::of_sh(o).is_some();
                assert_eq!(owners, usize::from(!ud), "{space:?} {o:#x}");
            }
        }
        for o in 0..UC_NUM {
            let inside = (UC_WINDOW.0..UC_WINDOW.1).contains(&o);
            assert_eq!(Group::of(RegSpace::Uconfig, o).is_some(), inside);
        }
        let total: usize = Group::ALL.iter().map(|g| g.len()).sum();
        let ud: u32 = UdStage::ALL.iter().map(|s| s.words()).sum();
        assert_eq!(
            total as u32,
            CX_NUM + SH_NUM - ud + (UC_WINDOW.1 - UC_WINDOW.0)
        );
        for g in Group::ALL {
            for rg in g.ranges() {
                for o in rg.start..rg.end {
                    let p = g.position(rg.space, u32::from(o)).unwrap();
                    assert!(p < g.len());
                }
            }
        }
    }

    #[test]
    fn color_slots_and_consumed() {
        assert_eq!(color_slot(0x318), Some(0));
        assert_eq!(color_slot(0x318 + 0xF * 3 + 2), Some(3));
        assert_eq!(color_slot(0x3B3), Some(3)); // CB_COLOR3_ATTRIB2 (K3 §3)
        assert_eq!(color_slot(0x3BC), Some(4)); // CB_COLOR4_ATTRIB3
        assert_eq!(color_slot(0x200), None);
        assert_eq!(Consumed::slots_of_target_mask(0x0000_00f1), 0b11);
        let c = Consumed {
            dispatch: false,
            color_slots: 0b1,
            user_data: [8, 12, 0, 0],
        };
        assert!(c.contains(RegSpace::Context, 0x318));
        assert!(!c.contains(RegSpace::Context, 0x354)); // CB_COLOR4_BASE
        assert!(c.contains(RegSpace::Sh, 0x00C + 7));
        assert!(!c.contains(RegSpace::Sh, 0x00C + 8)); // SPI_SHADER_USER_DATA_PS_8 (K3 §3)
        assert!(!c.contains(RegSpace::Sh, 0x240));
        assert!(!c.contains(RegSpace::Sh, 0x20C));
        let d = Consumed {
            dispatch: true,
            color_slots: 0,
            user_data: [0, 0, 0, 4],
        };
        assert!(d.contains(RegSpace::Sh, 0x243));
        assert!(!d.contains(RegSpace::Sh, 0x244));
        assert!(d.contains(RegSpace::Sh, 0x20C));
        assert!(!d.contains(RegSpace::Context, 0x200));
    }
}
