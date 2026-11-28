//! Register files of one draw/dispatch, rebuilt from the scan stage's state snapshots
//! (`psvi_ir::StateSnapshot` = one version per register group). The resolve stage takes every
//! register it needs from here: shader addresses, resource registers, render-target and
//! pipeline-state registers. User data is not in the groups; it comes with each op record.

use psvi_ir::state::{CX_NUM, GROUP_COUNT, Group, GroupId, RegSpace, SH_NUM, SnapshotId};
use psvi_ir::{GroupVersion, SegmentOutput};
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

/// User-config registers kept per snapshot (the state groups' window is 0x200..0x400).
pub const UC_KEPT: u32 = 0x400;

/// Full context and SH files, and the user-config registers below `UC_KEPT` (the groups' window
/// lies inside); SH user data and other user-config registers read 0.
#[derive(Clone, Debug)]
pub struct RegFile {
    pub cx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uc: Vec<u32>,
}

impl Default for RegFile {
    fn default() -> Self {
        Self {
            cx: vec![0; CX_NUM as usize],
            sh: vec![0; SH_NUM as usize],
            uc: vec![0; UC_KEPT as usize],
        }
    }
}

impl RegFile {
    pub fn cx(&self, off: u32) -> u32 {
        self.cx.get(off as usize).copied().unwrap_or(0)
    }
    pub fn sh(&self, off: u32) -> u32 {
        self.sh.get(off as usize).copied().unwrap_or(0)
    }
    pub fn uc(&self, off: u32) -> u32 {
        self.uc.get(off as usize).copied().unwrap_or(0)
    }

    fn apply(&mut self, group: Group, values: &[u32]) {
        let mut at = 0usize;
        for r in group.ranges() {
            let file = match r.space {
                RegSpace::Context => &mut self.cx,
                RegSpace::Sh => &mut self.sh,
                RegSpace::Uconfig => &mut self.uc,
            };
            let n = r.len();
            if let (Some(dst), Some(src)) = (
                file.get_mut(r.start as usize..r.start as usize + n),
                values.get(at..at + n),
            ) {
                dst.copy_from_slice(src);
            }
            at += n;
        }
    }
}

/// Group versions and snapshots seen so far, and register files per snapshot (built on first use).
#[derive(Default)]
pub struct SnapshotStore {
    groups: HashMap<GroupId, (Group, Arc<[u32]>)>,
    snaps: HashMap<SnapshotId, [GroupId; GROUP_COUNT]>,
    files: HashMap<SnapshotId, Arc<RegFile>>,
    /// The previous segment's watermark, applied when the next segment arrives (so the ops of
    /// the segment that carried it are resolved first).
    pending: Option<psvi_ir::RetireWatermark>,
    /// Ignore watermarks (a harness that revisits old ops).
    pub keep_all: bool,
}

impl SnapshotStore {
    /// Takes the versions and snapshots a segment created.
    pub fn add_segment(&mut self, out: &SegmentOutput) {
        if let Some(w) = self.pending.take() {
            self.retire(&w);
        }
        if !self.keep_all && out.retire != psvi_ir::RetireWatermark::default() {
            self.pending = Some(out.retire);
        }
        for v in &out.groups {
            self.add_version(v, out.group_values(v));
        }
        for s in &out.snapshots {
            self.snaps.insert(s.id, s.groups);
        }
    }

    fn add_version(&mut self, v: &GroupVersion, values: &[u32]) {
        self.groups.insert(v.id, (v.group, values.into()));
    }

    /// The register files of a snapshot; `None` for an unknown id.
    pub fn file(&mut self, id: SnapshotId) -> Option<Arc<RegFile>> {
        if let Some(f) = self.files.get(&id) {
            return Some(f.clone());
        }
        let ids = self.snaps.get(&id)?;
        let mut f = RegFile::default();
        for gid in ids {
            if let Some((g, vals)) = self.groups.get(gid) {
                f.apply(*g, vals);
            }
        }
        let f = Arc::new(f);
        self.files.insert(id, f.clone());
        Some(f)
    }

    /// Frees the versions, snapshots and register files no later op references.
    pub fn retire(&mut self, w: &psvi_ir::RetireWatermark) {
        self.groups.retain(|id, (g, _)| !w.group_dead(*g, *id));
        self.snaps.retain(|id, _| !w.snapshot_dead(*id));
        self.files.retain(|id, _| !w.snapshot_dead(*id));
    }

    /// Entries held: (group versions, snapshots, register files).
    pub fn len(&self) -> (usize, usize, usize) {
        (self.groups.len(), self.snaps.len(), self.files.len())
    }

    pub fn is_empty(&self) -> bool {
        self.snaps.is_empty()
    }

    /// Forgets the cached files (keeps versions and snapshots).
    pub fn trim_files(&mut self) {
        self.files.clear();
    }
}
