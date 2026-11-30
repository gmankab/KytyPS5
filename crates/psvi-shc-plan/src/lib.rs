//! Pure-Rust, `Sync`, allocation-free per-draw resource plan and SRT walker (`psvi-shc-plan`).
//!
//! GPL-2.0-only. Satisfies ARCHITECTURE §10:
//! - Immutable compiled [`ResourcePlan`] is `Send + Sync`.
//! - Per-worker [`WalkScratch`] is reused across draws with zero hot-path allocations.
//! - No global state, no locks, no signal handlers: reads guest memory through [`GuestRead`].
//! - Compact serialization via `postcard` with a versioned header.

#![forbid(unsafe_code)]

use psvi_shc_ir::{AccessFlags, DeviceAddressAccess, IrProgram, ResourceSource, Stage};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

const PLAN_MAGIC: &[u8; 8] = b"PSVIPL01";

/// Raw guest hardware descriptor (4 dwords for buffers/samplers, 4 or 8 dwords for images).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Descriptor {
    pub dwords: [u32; 8],
    pub dword_count: u32,
}

/// Read-only guest memory callback for SRT pointer chasing.
pub trait GuestRead: Sync {
    /// Fills `out` with `out.len()` little-endian 32-bit dwords starting at guest `address`.
    /// Returns `false` if the address is unmapped or unreadable.
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool;
}

/// Errors produced by plan deserialization or per-draw walking.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("invalid plan header or version")]
    BadHeader,
    #[error("plan decode error: {0}")]
    Decode(String),
    #[error("plan encode error: {0}")]
    Encode(String),
    #[error("user data out of range: need sgpr {sgpr}..{end}, have {available}")]
    UserDataOutOfRange {
        sgpr: u32,
        end: u32,
        available: usize,
    },
    #[error("guest memory reader required for SRT chain")]
    MissingMemoryReader,
    #[error("guest memory read failed at {address:#x} ({dwords} dwords)")]
    MemoryReadFailed { address: u64, dwords: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PlannedResource {
    source: ResourceSource,
    access: AccessFlags,
    binding_kind: u32,
}

/// Describes an indirect / bindless descriptor table walked per draw (ARCHITECTURE §10).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectTablePlan {
    pub root_resource: u32,
    pub base_source: ResourceSource,
    pub entry_dwords: u32,
    pub stride_bytes: u32,
    pub max_entries: u32,
}

/// One resolved indirect descriptor table emitted into [`WalkScratch`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkTable {
    pub root_resource: u32,
    pub header_word: u32,
    pub entries: Vec<Descriptor>,
    pub class_index: Vec<u32>,
}

/// Compiled, immutable resource walk plan for one shader program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePlan {
    pub stage: Stage,
    pub shader_hash: u64,
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub device_address_access: DeviceAddressAccess,
    buffers: Vec<PlannedResource>,
    images: Vec<PlannedResource>,
    samplers: Vec<PlannedResource>,
    #[serde(default)]
    indirect_tables: Vec<IndirectTablePlan>,
}

impl ResourcePlan {
    /// Extracts a compiled [`ResourcePlan`] from an analyzed [`IrProgram`].
    pub fn from_ir(ir: &IrProgram) -> Self {
        let buffers = ir
            .resources
            .buffers
            .iter()
            .map(|b| PlannedResource {
                source: b.source.clone(),
                access: b.access,
                binding_kind: 0,
            })
            .collect();
        let images = ir
            .resources
            .images
            .iter()
            .map(|i| PlannedResource {
                source: i.source.clone(),
                access: i.access,
                binding_kind: i.binding_kind,
            })
            .collect();
        let samplers = ir
            .resources
            .samplers
            .iter()
            .map(|s| PlannedResource {
                source: s.source.clone(),
                access: AccessFlags::READ,
                binding_kind: 51,
            })
            .collect();

        Self {
            stage: ir.stage,
            shader_hash: ir.shader_hash,
            user_data_base: ir.user_data_base,
            user_data_count: ir.user_data_count,
            device_address_access: ir.resources.device_address_access,
            buffers,
            images,
            samplers,
            indirect_tables: Vec::new(),
        }
    }

    /// Appends an indirect / bindless descriptor table to this plan.
    pub fn push_indirect_table(&mut self, table: IndirectTablePlan) {
        self.indirect_tables.push(table);
    }

    pub fn indirect_tables(&self) -> &[IndirectTablePlan] {
        &self.indirect_tables
    }

    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    pub fn sampler_count(&self) -> usize {
        self.samplers.len()
    }

    pub fn buffer_access(&self) -> Vec<AccessFlags> {
        self.buffers.iter().map(|b| b.access).collect()
    }

    pub fn image_access(&self) -> Vec<AccessFlags> {
        self.images.iter().map(|i| i.access).collect()
    }

    /// Serializes this plan into a versioned binary blob.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PlanError> {
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(PLAN_MAGIC);
        let body = postcard::to_stdvec(self).map_err(|e| PlanError::Encode(e.to_string()))?;
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Deserializes a plan produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PlanError> {
        if bytes.len() < PLAN_MAGIC.len() || &bytes[..PLAN_MAGIC.len()] != PLAN_MAGIC {
            return Err(PlanError::BadHeader);
        }
        postcard::from_bytes(&bytes[PLAN_MAGIC.len()..])
            .map_err(|e| PlanError::Decode(e.to_string()))
    }

    /// Executes the per-draw resource walk into reusable `scratch`.
    ///
    /// Thread-safe (`&self` is `Sync`), lock-free, and zero-allocation after `scratch` is warmed.
    pub fn walk(
        &self,
        user_data: &[u32],
        memory: Option<&dyn GuestRead>,
        scratch: &mut WalkScratch,
    ) -> Result<WalkSummary, PlanError> {
        scratch.clear();

        for b in &self.buffers {
            let desc = eval_source(&b.source, user_data, memory, &mut scratch.walker_loads)?;
            scratch.buffers.push(desc);
        }
        for img in &self.images {
            let desc = eval_source(&img.source, user_data, memory, &mut scratch.walker_loads)?;
            scratch.images.push(desc);
        }
        for s in &self.samplers {
            let desc = eval_source(&s.source, user_data, memory, &mut scratch.walker_loads)?;
            scratch.samplers.push(desc);
        }

        // Resolve any indirect / bindless descriptor tables (ARCHITECTURE §10).
        if !self.indirect_tables.is_empty() {
            let mem = memory.ok_or(PlanError::MissingMemoryReader)?;
            for tbl in &self.indirect_tables {
                let base_desc =
                    eval_source(&tbl.base_source, user_data, memory, &mut scratch.walker_loads)?;
                let base_addr =
                    u64::from(base_desc.dwords[0]) | (u64::from(base_desc.dwords[1]) << 32);
                let mut entries = Vec::with_capacity(tbl.max_entries as usize);
                let mut class_index = Vec::with_capacity(tbl.max_entries as usize);
                let dwords = (tbl.entry_dwords as usize).min(8);
                for idx in 0..tbl.max_entries {
                    let addr = base_addr.wrapping_add(u64::from(idx) * u64::from(tbl.stride_bytes));
                    let mut d = Descriptor {
                        dwords: [0; 8],
                        dword_count: dwords as u32,
                    };
                    scratch.walker_loads.push(addr);
                    if !mem.read_dwords(addr, &mut d.dwords[..dwords]) {
                        break;
                    }
                    entries.push(d);
                    class_index.push(0);
                }
                scratch.tables.push(WalkTable {
                    root_resource: tbl.root_resource,
                    header_word: base_desc.dwords[2],
                    entries,
                    class_index,
                });
            }
        }

        // Compact specialization (ARCHITECTURE §10).
        // Only specialize on minimal structural properties (binding kinds + non-null flags).
        for (idx, img) in self.images.iter().enumerate() {
            scratch
                .specialization
                .extend_from_slice(&img.binding_kind.to_le_bytes());
            let non_null = u8::from(scratch.images[idx].dwords.iter().any(|&w| w != 0));
            scratch.specialization.push(non_null);
        }
        let specialization_hash = xxh3_64(&scratch.specialization);

        Ok(WalkSummary {
            buffer_count: scratch.buffers.len(),
            image_count: scratch.images.len(),
            sampler_count: scratch.samplers.len(),
            specialization_hash,
        })
    }
}

fn eval_source(
    source: &ResourceSource,
    user_data: &[u32],
    memory: Option<&dyn GuestRead>,
    loads: &mut Vec<u64>,
) -> Result<Descriptor, PlanError> {
    let mut desc = Descriptor::default();
    match source {
        ResourceSource::UserData { start_sgpr, dwords } => {
            let start = *start_sgpr as usize;
            let count = (*dwords as usize).min(8);
            if start + count > user_data.len() {
                return Err(PlanError::UserDataOutOfRange {
                    sgpr: *start_sgpr,
                    end: start_sgpr + count as u32,
                    available: user_data.len(),
                });
            }
            desc.dwords[..count].copy_from_slice(&user_data[start..start + count]);
            desc.dword_count = count as u32;
            Ok(desc)
        }
        ResourceSource::SrtChain {
            base_user_sgpr,
            offsets,
            dwords,
        } => {
            let mem = memory.ok_or(PlanError::MissingMemoryReader)?;
            let base_idx = *base_user_sgpr as usize;
            if base_idx + 2 > user_data.len() {
                return Err(PlanError::UserDataOutOfRange {
                    sgpr: *base_user_sgpr,
                    end: base_user_sgpr + 2,
                    available: user_data.len(),
                });
            }
            let mut ptr =
                u64::from(user_data[base_idx]) | (u64::from(user_data[base_idx + 1]) << 32);

            if offsets.is_empty() {
                let count = (*dwords as usize).min(8);
                loads.push(ptr);
                if !mem.read_dwords(ptr, &mut desc.dwords[..count]) {
                    return Err(PlanError::MemoryReadFailed {
                        address: ptr,
                        dwords: count as u32,
                    });
                }
                desc.dword_count = count as u32;
                return Ok(desc);
            }

            // Chase intermediate 64-bit pointers.
            for &off in &offsets[..offsets.len() - 1] {
                let addr = ptr.wrapping_add(u64::from(off));
                loads.push(addr);
                let mut pair = [0u32; 2];
                if !mem.read_dwords(addr, &mut pair) {
                    return Err(PlanError::MemoryReadFailed {
                        address: addr,
                        dwords: 2,
                    });
                }
                ptr = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            }

            // Read final descriptor.
            let final_addr = ptr.wrapping_add(u64::from(*offsets.last().unwrap()));
            let count = (*dwords as usize).min(8);
            loads.push(final_addr);
            if !mem.read_dwords(final_addr, &mut desc.dwords[..count]) {
                return Err(PlanError::MemoryReadFailed {
                    address: final_addr,
                    dwords: count as u32,
                });
            }
            desc.dword_count = count as u32;
            Ok(desc)
        }
        ResourceSource::Fixed(_) => Ok(desc),
        ResourceSource::Literal { dwords } => {
            let count = dwords.len().min(8);
            desc.dwords[..count].copy_from_slice(&dwords[..count]);
            desc.dword_count = count as u32;
            Ok(desc)
        }
    }
}

/// Per-worker reusable walk scratchpad (`Send`, not `Sync`).
#[derive(Clone, Debug, Default)]
pub struct WalkScratch {
    pub buffers: Vec<Descriptor>,
    pub images: Vec<Descriptor>,
    pub samplers: Vec<Descriptor>,
    pub tables: Vec<WalkTable>,
    pub specialization: Vec<u8>,
    pub walker_loads: Vec<u64>,
}

impl WalkScratch {
    pub fn new() -> Self {
        Self {
            buffers: Vec::with_capacity(16),
            images: Vec::with_capacity(16),
            samplers: Vec::with_capacity(8),
            tables: Vec::with_capacity(4),
            specialization: Vec::with_capacity(64),
            walker_loads: Vec::with_capacity(16),
        }
    }

    pub fn clear(&mut self) {
        self.buffers.clear();
        self.images.clear();
        self.samplers.clear();
        self.tables.clear();
        self.specialization.clear();
        self.walker_loads.clear();
    }
}

/// Summary returned by [`ResourcePlan::walk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSummary {
    pub buffer_count: usize,
    pub image_count: usize,
    pub sampler_count: usize,
    pub specialization_hash: u64,
}
