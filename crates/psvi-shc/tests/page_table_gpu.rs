//! Real-GPU Vulkan verification and timing for Layout v0 inline + wave-hoisted BDA page-table
//! lowering (`psvi-shc-spirv`).
//!
//! GPL-2.0-only.
//!
//! Reference (KytyPS5 C++ translator, GPL-2.0, read-only `ref/`):
//! - Page-table & bitmap geometry: `ref/src/graphics/shader_capi/bufferCacheLayout.h:20-36`,
//!   `ref/src/graphics/shader/recompiler/ir/ShaderIR.h:47,397`,
//!   `crates/psvi-cache/src/buffers.rs:129-152` (`PageTableLayout::page_index`).
//! - Descriptor bindings: `ref/src/graphics/shader/recompiler/backend/spirv/spirvEmitterModule.cpp:285-289,396-404`
//!   (binding 53 = `bda_pagetable` `NonWritable`/`Restrict` `u64[]`, binding 54 = `fault_buffer` `u32[]`).
//! - Helper function, fault recording, load/store, and write-bitmap semantics:
//!   `ref/src/graphics/shader/recompiler/backend/spirv/spirvEmitterMemory.cpp:208-219` (`RecordBdaFault`),
//!   `:241-276` (`LoadBdaDword`),
//!   `:1251-1305` (`RecordBdaWrite`, `StoreBdaDword`),
//!   `:1806-1811` (`GetBdaPointer`),
//!   `:1877-1939` (`DefineGetBdaPointer`).
//!
//! All tests are `#[ignore]` so default `cargo test` remains CPU-only.
//! Run on a real GPU with:
//! `PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test page_table_gpu -- --ignored --nocapture --test-threads=1`

#![forbid(unsafe_code)]

use psvi_shc::ir::{
    AccessFlags, DeviceAddressAccess, HostProfile, IrOp, IrProgram, IrTerminator, IrType,
    LayoutVersion, ResourceSource, Stage, Uniformity,
};
use psvi_shc::spirv::builder::{SpirvBuilder, builtin, cap, deco, exec_mode, exec_model, op, storage};
use psvi_shc::spirv::{
    EmittedModule, KIND_BDA_PAGETABLE, KIND_BUFFERS, KIND_FAULT_BUFFER, emit_spirv,
    native_binding, page_table, verify_spirv_structure,
};
use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig,
    Descriptor, DescriptorSetLayout, DevicePolicy, Layout, MemoryClass, MemoryDependency,
    SetLayoutKind, TimestampPool, vk,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

const WAIT: Option<Duration> = Some(Duration::from_secs(30));

// Reference BufferCacheLayout geometry (`ref/src/graphics/shader_capi/bufferCacheLayout.h:20-36`).
const LOWER_ADDRESS_SIZE: u64 = page_table::LOWER_ADDRESS_SIZE; // 1 TiB
const EXTENDED_MEMORY_BASE: u64 = page_table::EXTENDED_MEMORY_BASE; // 8 TiB
const EXTENDED_MEMORY_SIZE: u64 = page_table::EXTENDED_MEMORY_SIZE; // 512 GiB
const EXTENDED_FOLD: u64 = page_table::EXTENDED_FOLD; // 7 TiB
const CACHING_PAGE_BITS: u32 = page_table::CACHING_PAGE_BITS; // 14 (16 KiB pages)
const CACHING_PAGE_SIZE: u64 = page_table::CACHING_PAGE_SIZE;
const CACHING_PAGE_MASK: u64 = page_table::CACHING_PAGE_MASK;
const CACHING_NUM_PAGES: u64 = page_table::CACHING_NUM_PAGES; // 0x0600_0000
const WRITE_BITMAP_OFFSET: u64 = page_table::WRITE_BITMAP_OFFSET; // 0x00E0_4000
const WRITE_BITMAP_DWORD_OFFSET: u32 = page_table::WRITE_BITMAP_DWORD_OFFSET; // 0x0038_1000
// `bufferCacheLayout.h:35-36`
const WRITE_BITMAP_BYTES: u64 = CACHING_NUM_PAGES.div_ceil(128) * 16; // 0x00C0_0000 (12 MiB)
const FAULT_BUFFER_BYTES: u64 = WRITE_BITMAP_OFFSET + WRITE_BITMAP_BYTES; // 0x01A0_4000 (~26 MiB)
const FAULT_BUFFER_DWORDS: usize = (FAULT_BUFFER_BYTES / 4) as usize;

// Extended memory starts at page index `LOWER_ADDRESS_SIZE >> 14 = 0x0400_0000`.
// Sizing the GPU page table to `EXTENDED_FIRST_PAGE + 64` (~512 MiB in VRAM) covers both low
// lower-range pages and extended-memory pages >= EXTENDED_MEMORY_BASE.
const EXTENDED_FIRST_PAGE: u32 = (LOWER_ADDRESS_SIZE >> CACHING_PAGE_BITS) as u32; // 0x0400_0000
const TEST_PT_PAGES: u64 = EXTENDED_FIRST_PAGE as u64 + 64;
const TEST_PT_BYTES: u64 = TEST_PT_PAGES * 8;

const BACKING_SLOTS: u64 = 4;
const BACKING_BYTES: u64 = BACKING_SLOTS * CACHING_PAGE_SIZE;
const PAGE_DWORDS: usize = (CACHING_PAGE_SIZE / 4) as usize;

// SPIR-V opcodes for structure assertions and the test-local helper baseline.
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_CALL: u16 = 57;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_VARIABLE: u16 = 59;
const OP_LOOP_MERGE: u16 = 246;
const OP_RETURN_VALUE: u16 = 254;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;

// ------------------------------------------------------------------------------------------------
// CPU Reference Oracle (mirrors ref/ bufferCacheLayout.h + spirvEmitterMemory.cpp + PageTableLayout)
// ------------------------------------------------------------------------------------------------

/// Maps a 64-bit guest address to its page-table index, returning `None` for out-of-range
/// addresses including the unmapped hole `[LOWER_ADDRESS_SIZE, EXTENDED_MEMORY_BASE)`.
///
/// Reference:
/// - `ref/src/graphics/shader_capi/bufferCacheLayout.h:20-27`
/// - `ref/src/graphics/shader/recompiler/backend/spirv/spirvEmitterMemory.cpp:1892-1907`
/// - `crates/psvi-cache/src/buffers.rs:129-152` (`PageTableLayout::page_index`)
fn ref_page_index(guest_addr: u64) -> Option<u32> {
    if guest_addr < LOWER_ADDRESS_SIZE {
        Some((guest_addr >> CACHING_PAGE_BITS) as u32)
    } else if guest_addr >= EXTENDED_MEMORY_BASE {
        let page64 = (guest_addr - EXTENDED_FOLD) >> CACHING_PAGE_BITS;
        (page64 < CACHING_NUM_PAGES).then_some(page64 as u32)
    } else {
        None
    }
}

/// CPU reference state for `bda_pagetable`, backing pages, and `fault_buffer` (fault bitmap +
/// write bitmap).
#[derive(Default)]
struct CpuBdaModel {
    /// Mapped page index -> 4096 dwords (16 KiB backing page).
    pages: BTreeMap<u32, Vec<u32>>,
    /// Non-zero dwords in `fault_buffer` (dword index -> bitmask).
    fault_buffer: BTreeMap<usize, u32>,
}

impl CpuBdaModel {
    fn map_page(&mut self, page: u32, words: Vec<u32>) {
        assert_eq!(words.len(), PAGE_DWORDS);
        self.pages.insert(page, words);
    }

    fn clear_fault_buffer(&mut self) {
        self.fault_buffer.clear();
    }

    /// Reference `RecordBdaFault(page)` (`spirvEmitterMemory.cpp:208-219`).
    fn record_fault(&mut self, page: u32) {
        let word = (page >> 5) as usize;
        let bit = 1u32 << (page & 31);
        *self.fault_buffer.entry(word).or_insert(0) |= bit;
    }

    /// Reference `RecordBdaWrite(page)` (`spirvEmitterMemory.cpp:1251-1282`,
    /// `bufferCacheLayout.h:32-36`).
    fn record_write(&mut self, page: u32) {
        let word = WRITE_BITMAP_DWORD_OFFSET as usize + (page >> 5) as usize;
        let bit = 1u32 << (page & 31);
        *self.fault_buffer.entry(word).or_insert(0) |= bit;
    }

    /// Reference `LoadBdaDword` + `DefineGetBdaPointer` (`spirvEmitterMemory.cpp:241-276, 1877-1939`).
    fn load_dword(&mut self, guest_addr: u64) -> u32 {
        let aligned = guest_addr & !3u64;
        let Some(page) = ref_page_index(aligned) else {
            return 0;
        };
        if let Some(backing) = self.pages.get(&page) {
            let dword_in_page = ((aligned & CACHING_PAGE_MASK) >> 2) as usize;
            backing[dword_in_page]
        } else {
            self.record_fault(page);
            0
        }
    }

    /// Reference `StoreBdaDword` + `RecordBdaWrite` + `DefineGetBdaPointer`
    /// (`spirvEmitterMemory.cpp:1251-1305, 1877-1939`).
    fn store_dword(&mut self, guest_addr: u64, value: u32) {
        let aligned = guest_addr & !3u64;
        let Some(page) = ref_page_index(aligned) else {
            return;
        };
        if let Some(backing) = self.pages.get_mut(&page) {
            let dword_in_page = ((aligned & CACHING_PAGE_MASK) >> 2) as usize;
            backing[dword_in_page] = value;
            self.record_write(page);
        } else {
            self.record_fault(page);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Real-GPU Vulkan Harness (`psvi-vk`)
// ------------------------------------------------------------------------------------------------

fn gpu_context(name: &str) -> Option<Context> {
    if std::env::var("PSVI_ALLOW_REAL_GPU").ok().as_deref() != Some("1") {
        eprintln!("SKIP {name}: set PSVI_ALLOW_REAL_GPU=1 to run real-GPU page-table tests");
        return None;
    }
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-shc-pt-{name}"),
        policy: DevicePolicy::RealGpuIfAllowed,
        validation: false,
        print_validation: false,
        sync_validation: false,
    })
    .expect("create Vulkan context");
    eprintln!(
        "{name}: running on {} ({})",
        ctx.caps().device_name,
        ctx.caps().device_type
    );
    Some(ctx)
}

struct PageTableGpuEnv {
    ctx: Context,
    pool: CommandPool,
    pt_buf: Buffer,
    fault_buf: Buffer,
    fault_rb: Buffer,
    backing_buf: Buffer,
    backing_rb: Buffer,
    backing_bda: u64,
}

impl PageTableGpuEnv {
    fn new(ctx: Context, name: &str) -> Self {
        let pool = CommandPool::new(&ctx, name).expect("cmd pool");
        let pt_buf = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "pt.bda_pagetable",
                size: TEST_PT_BYTES,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::GpuOnly,
            },
        )
        .expect("bda_pagetable buffer");
        let fault_buf = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "pt.fault_buffer",
                size: FAULT_BUFFER_BYTES,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::GpuOnly,
            },
        )
        .expect("fault_buffer");
        let fault_rb = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "pt.fault_readback",
                size: FAULT_BUFFER_BYTES,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .expect("fault_readback");
        let backing_buf = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "pt.backing",
                size: BACKING_BYTES,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::GpuOnly,
            },
        )
        .expect("backing buffer");
        let backing_rb = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "pt.backing_readback",
                size: BACKING_BYTES,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .expect("backing_readback");
        let backing_bda = backing_buf.device_address().expect("backing device address");
        assert_eq!(backing_bda & 3, 0, "backing BDA must be 4-byte aligned");

        let mut env = Self {
            ctx,
            pool,
            pt_buf,
            fault_buf,
            fault_rb,
            backing_buf,
            backing_rb,
            backing_bda,
        };
        env.clear_page_table_and_backing();
        env
    }

    fn slot_bda(&self, slot: u64) -> u64 {
        assert!(slot < BACKING_SLOTS);
        self.backing_bda + slot * CACHING_PAGE_SIZE
    }

    fn clear_page_table_and_backing(&mut self) {
        let mut rec = self.pool.begin_primary().expect("begin");
        rec.fill_buffer(&self.pt_buf, 0, TEST_PT_BYTES, 0).expect("fill pt");
        rec.fill_buffer(&self.fault_buf, 0, FAULT_BUFFER_BYTES, 0).expect("fill fault");
        rec.fill_buffer(&self.backing_buf, 0, BACKING_BYTES, 0).expect("fill backing");
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        });
        let list = rec.finish().expect("finish");
        let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
        self.ctx.queue().wait(t, WAIT).expect("wait");
    }

    /// Maps `page` -> backing `slot` and initializes that 16 KiB backing page with `words`.
    fn map_page(&mut self, page: u32, slot: u64, words: &[u32]) {
        assert!((page as u64) < TEST_PT_PAGES, "page {page:#x} exceeds test table");
        assert_eq!(words.len(), PAGE_DWORDS);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let host_bda = self.slot_bda(slot);

        let mut rec = self.pool.begin_primary().expect("begin");
        rec.update_buffer(&self.backing_buf, slot * CACHING_PAGE_SIZE, &bytes)
            .expect("upload backing page");
        rec.update_buffer(&self.pt_buf, u64::from(page) * 8, &host_bda.to_le_bytes())
            .expect("write page-table entry");
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        });
        let list = rec.finish().expect("finish");
        let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
        self.ctx.queue().wait(t, WAIT).expect("wait");
    }

    /// Reads back the entire 16 KiB backing page at `slot`.
    fn read_backing_slot(&mut self, slot: u64) -> Vec<u32> {
        let mut rec = self.pool.begin_primary().expect("begin");
        rec.copy_buffer(
            &self.backing_buf,
            slot * CACHING_PAGE_SIZE,
            &self.backing_rb,
            slot * CACHING_PAGE_SIZE,
            CACHING_PAGE_SIZE,
        )
        .expect("copy backing");
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish().expect("finish");
        let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
        self.ctx.queue().wait(t, WAIT).expect("wait");

        let mapped = self
            .backing_rb
            .mapped(slot * CACHING_PAGE_SIZE, CACHING_PAGE_SIZE)
            .expect("mapped backing");
        bytes_to_u32s(mapped)
    }

    /// Builds a Vulkan compute pipeline for a Layout v0 SPIR-V module using bindings
    /// `{0 (optional), 53, 54}` and a 128-byte push-constant range.
    fn build_pipeline(&self, name: &str, spirv: &[u32], has_out_buf: bool) -> ComputePipeline {
        let mut binding_descs = Vec::new();
        if has_out_buf {
            binding_descs.push(BindingDesc::new(
                native_binding(Stage::Compute, KIND_BUFFERS),
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ));
        }
        binding_descs.push(BindingDesc::new(
            native_binding(Stage::Compute, KIND_BDA_PAGETABLE),
            vk::DescriptorType::STORAGE_BUFFER,
            vk::ShaderStageFlags::COMPUTE,
        ));
        binding_descs.push(BindingDesc::new(
            native_binding(Stage::Compute, KIND_FAULT_BUFFER),
            vk::DescriptorType::STORAGE_BUFFER,
            vk::ShaderStageFlags::COMPUTE,
        ));
        let set_layout = Arc::new(
            DescriptorSetLayout::new(&self.ctx, name, SetLayoutKind::Push, &binding_descs)
                .expect("descriptor set layout"),
        );
        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 128,
        }];
        let pipe_layout = Arc::new(
            Layout::with_sets(&self.ctx, name, &[set_layout], &pc_range).expect("pipeline layout"),
        );
        let spirv_bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        ComputePipeline::new(&self.ctx, pipe_layout, name, &spirv_bytes)
            .expect("vkCreateComputePipelines")
    }

    /// Zeroes `fault_buffer`, dispatches `pipe` with push constants, and returns
    /// `(output_dwords, nonzero_fault_buffer_dwords)`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_and_readback(
        &mut self,
        pipe: &ComputePipeline,
        has_out_buf: bool,
        out_dwords: usize,
        pc_dwords: &[u32],
        workgroups_x: u32,
    ) -> (Vec<u32>, BTreeMap<usize, u32>) {
        let out_bytes = (out_dwords.max(1) * 4) as u64;
        let out_buf = Buffer::new(
            &self.ctx,
            &BufferDesc {
                name: "pt.out",
                size: out_bytes,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .expect("out buffer");

        let pc = pack_push_constants(pc_dwords);
        let mut descs = Vec::new();
        if has_out_buf {
            descs.push(Descriptor::storage(
                native_binding(Stage::Compute, KIND_BUFFERS),
                &out_buf,
                0,
                vk::WHOLE_SIZE,
            ));
        }
        descs.push(Descriptor::storage(
            native_binding(Stage::Compute, KIND_BDA_PAGETABLE),
            &self.pt_buf,
            0,
            vk::WHOLE_SIZE,
        ));
        descs.push(Descriptor::storage(
            native_binding(Stage::Compute, KIND_FAULT_BUFFER),
            &self.fault_buf,
            0,
            vk::WHOLE_SIZE,
        ));

        let mut rec = self.pool.begin_primary().expect("begin");
        rec.fill_buffer(&self.fault_buf, 0, FAULT_BUFFER_BYTES, 0).expect("clear fault");
        if has_out_buf {
            rec.fill_buffer(&out_buf, 0, out_bytes, 0xCCCD_CCCD).expect("poison out");
        }
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        });
        rec.bind_compute(pipe);
        rec.push_descriptor_slice(vk::PipelineBindPoint::COMPUTE, pipe.layout(), 0, &descs)
            .expect("push descriptors");
        rec.push_constants(pipe.layout(), 0, &pc).expect("push constants");
        rec.dispatch(workgroups_x, 1, 1).expect("dispatch");
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_stage: vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ,
        });
        rec.copy_buffer(&self.fault_buf, 0, &self.fault_rb, 0, FAULT_BUFFER_BYTES)
            .expect("copy fault buffer");
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::TRANSFER,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish().expect("finish");
        let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
        self.ctx.queue().wait(t, WAIT).expect("wait");

        let out_words = if has_out_buf {
            let mapped = out_buf.mapped(0, out_bytes).expect("mapped out");
            bytes_to_u32s(mapped)
        } else {
            Vec::new()
        };
        let fault_mapped = self.fault_rb.mapped(0, FAULT_BUFFER_BYTES).expect("mapped fault");
        let mut nonzero = BTreeMap::new();
        for (i, chunk) in fault_mapped.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if w != 0 {
                nonzero.insert(i, w);
            }
        }
        assert_eq!(fault_mapped.len() / 4, FAULT_BUFFER_DWORDS);
        (out_words, nonzero)
    }

    /// Runs `warmup` unmeasured dispatches followed by `iters` timestamp-timed dispatches of
    /// `pipe`, returning `(median_us, all_samples_us, final_output_dwords, nonzero_fault_dwords)`.
    #[allow(clippy::too_many_arguments)]
    fn time_dispatches(
        &mut self,
        name: &str,
        pipe: &ComputePipeline,
        out_dwords: usize,
        pc_dwords: &[u32],
        workgroups_x: u32,
        warmup: usize,
        iters: usize,
    ) -> (f64, Vec<f64>, Vec<u32>, BTreeMap<usize, u32>) {
        let out_bytes = (out_dwords * 4) as u64;
        let out_buf = Buffer::new(
            &self.ctx,
            &BufferDesc {
                name: "pt.bench_out",
                size: out_bytes,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )
        .expect("bench out buffer");
        let pc = pack_push_constants(pc_dwords);
        let ts = TimestampPool::new(&self.ctx, name, 2).expect("timestamp pool");

        let descs = [
            Descriptor::storage(
                native_binding(Stage::Compute, KIND_BUFFERS),
                &out_buf,
                0,
                vk::WHOLE_SIZE,
            ),
            Descriptor::storage(
                native_binding(Stage::Compute, KIND_BDA_PAGETABLE),
                &self.pt_buf,
                0,
                vk::WHOLE_SIZE,
            ),
            Descriptor::storage(
                native_binding(Stage::Compute, KIND_FAULT_BUFFER),
                &self.fault_buf,
                0,
                vk::WHOLE_SIZE,
            ),
        ];

        // Clear fault buffer once before benchmark loop.
        {
            let mut rec = self.pool.begin_primary().expect("begin");
            rec.fill_buffer(&self.fault_buf, 0, FAULT_BUFFER_BYTES, 0).expect("clear fault");
            rec.fill_buffer(&out_buf, 0, out_bytes, 0).expect("clear out");
            rec.memory_barrier(MemoryDependency {
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            });
            let list = rec.finish().expect("finish");
            let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
            self.ctx.queue().wait(t, WAIT).expect("wait");
        }

        let mut samples_us = Vec::with_capacity(iters);
        for step in 0..(warmup + iters) {
            ts.reset(0, 2).expect("reset timestamps");
            let mut rec = self.pool.begin_primary().expect("begin");
            rec.bind_compute(pipe);
            rec.push_descriptor_slice(vk::PipelineBindPoint::COMPUTE, pipe.layout(), 0, &descs)
                .expect("push descriptors");
            rec.push_constants(pipe.layout(), 0, &pc).expect("push constants");
            rec.write_timestamp(&ts, 0, vk::PipelineStageFlags2::ALL_COMMANDS)
                .expect("ts begin");
            rec.dispatch(workgroups_x, 1, 1).expect("dispatch");
            rec.write_timestamp(&ts, 1, vk::PipelineStageFlags2::ALL_COMMANDS)
                .expect("ts end");
            if step + 1 == warmup + iters {
                rec.memory_barrier(MemoryDependency {
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                    dst_access: vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ,
                });
                rec.copy_buffer(&self.fault_buf, 0, &self.fault_rb, 0, FAULT_BUFFER_BYTES)
                    .expect("copy fault");
                rec.memory_barrier(MemoryDependency {
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::HOST,
                    dst_access: vk::AccessFlags2::HOST_READ,
                });
            }
            let list = rec.finish().expect("finish");
            let t = self.ctx.queue().submit(Batch::new().with(list)).expect("submit");
            self.ctx.queue().wait(t, WAIT).expect("wait");
            if step >= warmup {
                let reg = ts.region(0).expect("query region").expect("timestamp ready");
                samples_us.push(reg.nanoseconds / 1_000.0);
            }
        }

        let mut sorted = samples_us.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median_us = sorted[sorted.len() / 2];

        let out_words = bytes_to_u32s(out_buf.mapped(0, out_bytes).expect("mapped out"));
        let fault_mapped = self.fault_rb.mapped(0, FAULT_BUFFER_BYTES).expect("mapped fault");
        let mut nonzero = BTreeMap::new();
        for (i, chunk) in fault_mapped.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if w != 0 {
                nonzero.insert(i, w);
            }
        }
        (median_us, samples_us, out_words, nonzero)
    }
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pack_push_constants(dwords: &[u32]) -> [u8; 128] {
    let mut pc = [0u8; 128];
    for (i, &w) in dwords.iter().take(32).enumerate() {
        pc[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    pc
}

/// Formats Layout v0 push-constant shader-data words (`user_data` followed by buffer byte offset 0
/// and buffer byte size `out_dwords * 4` at `module.memory_offset_dword`).
fn build_v0_pc(module: &EmittedModule, user_data: &[u32], out_dwords: usize) -> Vec<u32> {
    assert_eq!(module.layout_version, LayoutVersion::V0);
    assert_eq!(module.push_data_start_dword, 0);
    let has_buf = (module.descriptor_mask & (1u64 << KIND_BUFFERS)) != 0;
    let total = if has_buf {
        (module.memory_offset_dword as usize + 2).max(user_data.len())
    } else {
        user_data.len()
    };
    let mut pc = vec![0u32; total];
    pc[..user_data.len()].copy_from_slice(user_data);
    if has_buf {
        let mo = module.memory_offset_dword as usize;
        pc[mo] = 0; // buffer 0 byte offset = 0
        pc[mo + 1] = (out_dwords * 4) as u32; // buffer 0 size in bytes
    }
    pc
}

fn parse_spirv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push(((words[i] & 0xffff) as u16, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn find_var_at_binding(ins: &[(u16, Vec<u32>)], set: u32, binding: u32) -> Option<u32> {
    let mut sets = BTreeMap::new();
    let mut bindings = BTreeMap::new();
    for (opc, args) in ins {
        if *opc == OP_DECORATE && args.len() >= 3 {
            if args[1] == deco::DESCRIPTOR_SET {
                sets.insert(args[0], args[2]);
            } else if args[1] == deco::BINDING {
                bindings.insert(args[0], args[2]);
            }
        }
    }
    for (opc, args) in ins {
        if *opc == OP_VARIABLE && args.len() >= 3 {
            let id = args[1];
            if sets.get(&id) == Some(&set) && bindings.get(&id) == Some(&binding) {
                return Some(id);
            }
        }
    }
    None
}

fn emit_v0_checked(ir: &IrProgram) -> EmittedModule {
    let module = emit_spirv(ir, &HostProfile::default()).expect("emit_spirv V0");
    verify_spirv_structure(&module.spirv).expect("verify_spirv_structure");
    assert_eq!(module.layout_version, LayoutVersion::V0);
    assert!(
        !module.gaps.iter().any(|g| g.contains("page-table")),
        "unexpected page-table gap: {:?}",
        module.gaps
    );
    let ins = parse_spirv_insts(&module.spirv);
    assert_eq!(
        ins.iter().filter(|(opc, _)| *opc == OP_FUNCTION_CALL).count(),
        0,
        "branch emitter must inline page-table lookup with zero OpFunctionCall"
    );
    module
}

// ------------------------------------------------------------------------------------------------
// IR Builders for Correctness and Loop Workloads
// ------------------------------------------------------------------------------------------------

/// Wave-uniform `DeviceAddrLoad` at `(u0, u1)` -> `out[tid]`.
fn build_uniform_load_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0x9001, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let addr_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let val = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Uniform,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 0, count: 1 },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );
    ir
}

/// Per-lane varying `DeviceAddrLoad` at `(u0 + tid * 4, u1)` -> `out[tid]`.
fn build_varying_load_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0x9002, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let base_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let base_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let byte_off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, two));
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_lo, byte_off));
    let val = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi: base_hi, byte_offset: 0, count: 1 },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );
    ir
}

/// Mixed wave: even lanes read `(u0 + tid * 4, 0)`, odd lanes read `(u1 + tid * 4, 0)` -> `out[tid]`.
fn build_mixed_lanes_load_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0x9003, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );
    let even_base = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let odd_base = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let zero = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let bit0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(tid, one));
    let is_odd = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpNe(bit0, zero));
    let base_lo = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::Select { cond: is_odd, if_true: odd_base, if_false: even_base },
    );
    let byte_off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, two));
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_lo, byte_off));
    let val = ir.emit(
        bb,
        IrType::U32,
        Uniformity::Varying,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi: zero, byte_offset: 0, count: 1 },
    );
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: tid, values: vec![val] },
    );
    ir
}

/// Per-lane varying `DeviceAddrStore` writing `u2 + tid` to `(u0 + tid * 4, u1)`.
fn build_varying_store_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0x9004, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadWrite;
    let bb = ir.add_block();
    let base_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let base_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let seed = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let byte_off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(tid, two));
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(base_lo, byte_off));
    let val = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(seed, tid));
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Varying,
        IrOp::DeviceAddrStore { addr_lo, addr_hi: base_hi, byte_offset: 0, values: vec![val] },
    );
    ir
}

/// Wave-uniform `DeviceAddrStore` writing `u2` to `(u0, u1)`.
fn build_uniform_store_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0x9005, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadWrite;
    let bb = ir.add_block();
    let addr_lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(0));
    let addr_hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(1));
    let val = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
    ir.emit(
        bb,
        IrType::Void,
        Uniformity::Uniform,
        IrOp::DeviceAddrStore { addr_lo, addr_hi, byte_offset: 0, values: vec![val] },
    );
    ir
}

/// Loop workload IR:
/// ```text
/// for i in 0..u2:
///     v0 = load_bda_u32(addr + 0)
///     v1 = load_bda_u32(addr + 4)
///     acc += v0 + v1
/// out[gid] = acc
/// ```
/// When `addr_uniformity == Uniformity::Uniform`, the branch emitter hoists both page-table
/// lookups out of the loop into `b0` with `OpGroupNonUniformElect` + `BroadcastFirst`.
/// When `addr_uniformity == Uniformity::Varying`, hoisting is disabled and both inline per-lane
/// page-table lookups remain inside the loop body `b2`.
fn build_loop_workload_ir(addr_uniformity: Uniformity) -> IrProgram {
    let mut ir = IrProgram::new(
        Stage::Compute,
        if addr_uniformity == Uniformity::Uniform { 0x9010 } else { 0x9011 },
        64,
    );
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let b0 = ir.add_block(); // preheader
    let b1 = ir.add_block(); // loop header
    let b2 = ir.add_block(); // loop body
    let b3 = ir.add_block(); // loop continue
    let b4 = ir.add_block(); // exit

    let out_buf = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );

    let addr_lo = ir.emit(b0, IrType::U32, addr_uniformity, IrOp::GetUserData(0));
    let addr_hi = ir.emit(b0, IrType::U32, addr_uniformity, IrOp::GetUserData(1));
    let limit = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(2));
    let zero = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let one = ir.emit(b0, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let gid = ir.emit(b0, IrType::U32, Uniformity::Varying, IrOp::GetGlobalInvocationId(0));
    ir.blocks[b0.0 as usize].terminator = IrTerminator::Branch(b1);

    ir.blocks[b1.0 as usize].is_loop_header = true;
    ir.blocks[b1.0 as usize].continue_bb = Some(b3);
    ir.blocks[b1.0 as usize].merge_bb = Some(b4);
    let idx_phi = ir.emit(b1, IrType::U32, Uniformity::Uniform, IrOp::Phi { incoming: vec![(b0, zero)] });
    let acc_phi = ir.emit(b1, IrType::U32, Uniformity::Uniform, IrOp::Phi { incoming: vec![(b0, zero)] });
    let cond = ir.emit(b1, IrType::Bool, Uniformity::Uniform, IrOp::CmpLtU(idx_phi, limit));
    ir.blocks[b1.0 as usize].terminator = IrTerminator::CondBranch {
        cond,
        true_bb: b2,
        false_bb: b4,
        merge_bb: Some(b4),
    };

    let v0 = ir.emit(
        b2,
        IrType::U32,
        addr_uniformity,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 0, count: 1 },
    );
    let v1 = ir.emit(
        b2,
        IrType::U32,
        addr_uniformity,
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset: 4, count: 1 },
    );
    let s0 = ir.emit(b2, IrType::U32, addr_uniformity, IrOp::IAdd(acc_phi, v0));
    let s1 = ir.emit(b2, IrType::U32, addr_uniformity, IrOp::IAdd(s0, v1));
    ir.blocks[b2.0 as usize].terminator = IrTerminator::Branch(b3);

    let next_idx = ir.emit(b3, IrType::U32, Uniformity::Uniform, IrOp::IAdd(idx_phi, one));
    ir.blocks[b3.0 as usize].terminator = IrTerminator::Branch(b1);

    for inst in &mut ir.blocks[b1.0 as usize].insts {
        if inst.id == idx_phi {
            inst.op = IrOp::Phi { incoming: vec![(b0, zero), (b3, next_idx)] };
        } else if inst.id == acc_phi {
            inst.op = IrOp::Phi { incoming: vec![(b0, zero), (b3, s1)] };
        }
    }

    ir.emit(
        b4,
        IrType::Void,
        Uniformity::Varying,
        IrOp::BufferStore { buffer: out_buf, dword_offset: gid, values: vec![acc_phi] },
    );
    ir
}

/// Test-local SPIR-V 1.5 baseline for variant (a): identical compute loop workload to
/// `build_loop_workload_ir`, but defines a standalone `get_bda_pointer(u64) -> u64` helper
/// function matching `DefineGetBdaPointer` (`spirvEmitterMemory.cpp:1877-1939`,
/// `FunctionControlNone`) and calls it through `OpFunctionCall` (`GetBdaPointer`, `:1806-1811`)
/// at both load sites inside the loop (`LoadBdaDword`, `:241-276`).
///
/// Uses the exact same descriptor set layout (binding 0 = output SSBO array[1], binding 53 =
/// `bda_pagetable` `NonWritable`+`Restrict` `u64[]`, binding 54 = `fault_buffer` `u32[]`) and
/// push-constant layout (`u0 = addr_lo`, `u1 = addr_hi`, `u2 = limit`, `u3 = mem_offset`,
/// `u4 = mem_size_bytes`) as `emit_spirv` for Layout v0.
fn build_helper_function_baseline_spirv() -> Vec<u32> {
    let mut b = SpirvBuilder::new();
    b.capability(cap::SHADER);
    b.capability(cap::INT64);
    b.capability(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(5348, 1); // PhysicalStorageBuffer64, GLSL450

    // Core scalar & vector types
    let ty_void = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VOID, &[ty_void]);
    let ty_bool = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[ty_u32, 32, 0]);
    let ty_u64 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_INT, &[ty_u64, 64, 0]);
    let ty_v3u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);

    let ty_fn_void = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    let ty_fn_bda = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_FUNCTION, &[ty_fn_bda, ty_u64, ty_u64]);

    let const_u32 = |b: &mut SpirvBuilder, v: u32| -> u32 {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u32, id, v]);
        id
    };
    let const_u64 = |b: &mut SpirvBuilder, v: u64| -> u32 {
        let id = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::CONSTANT,
            &[ty_u64, id, v as u32, (v >> 32) as u32],
        );
        id
    };

    let c0_u32 = const_u32(&mut b, 0);
    let c1_u32 = const_u32(&mut b, 1);
    let c2_u32 = const_u32(&mut b, 2);
    let c4_u32 = const_u32(&mut b, 4);
    let c5_u32 = const_u32(&mut b, 5);
    let c14_u32 = const_u32(&mut b, CACHING_PAGE_BITS);
    let c31_u32 = const_u32(&mut b, 31);
    let c32_u32 = const_u32(&mut b, 32);

    let c0_u64 = const_u64(&mut b, 0);
    let c4_u64 = const_u64(&mut b, 4);
    let c_align_mask = const_u64(&mut b, !3u64);
    let c_lower_size = const_u64(&mut b, LOWER_ADDRESS_SIZE);
    let c_ext_base = const_u64(&mut b, EXTENDED_MEMORY_BASE);
    let c_ext_fold = const_u64(&mut b, EXTENDED_FOLD);
    let c_num_pages = const_u64(&mut b, CACHING_NUM_PAGES);
    let c_page_mask = const_u64(&mut b, CACHING_PAGE_MASK);

    // Push constant block: u32[32] (matching `psvi-shc-spirv` Layout v0)
    let ty_push_arr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_push_arr, ty_u32, c32_u32]);
    b.decorate(ty_push_arr, deco::ARRAY_STRIDE, &[4]);
    let ty_push_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_push_struct, ty_push_arr]);
    b.decorate(ty_push_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_push_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_push_block = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_push_block, storage::PUSH_CONSTANT, ty_push_struct],
    );
    let ty_ptr_push_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_push_u32, storage::PUSH_CONSTANT, ty_u32],
    );
    let var_push = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::VARIABLE,
        &[ty_ptr_push_block, var_push, storage::PUSH_CONSTANT],
    );

    // Storage buffer u32[] struct (shared by output buffer binding 0 and fault_buffer binding 54)
    let ty_rt_u32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    b.decorate(ty_rt_u32, deco::ARRAY_STRIDE, &[4]);
    let ty_ssbo_u32_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_ssbo_u32_struct, ty_rt_u32]);
    b.decorate(ty_ssbo_u32_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_ssbo_u32_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_ssbo_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u32, storage::STORAGE_BUFFER, ty_u32],
    );

    // Output buffer array[1] at binding 0 (matches V0 `KIND_BUFFERS`)
    let ty_buf_arr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_ARRAY,
        &[ty_buf_arr, ty_ssbo_u32_struct, c1_u32],
    );
    let ty_ptr_buf_arr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_buf_arr, storage::STORAGE_BUFFER, ty_buf_arr],
    );
    let var_out_bufs = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::VARIABLE,
        &[ty_ptr_buf_arr, var_out_bufs, storage::STORAGE_BUFFER],
    );
    b.decorate(var_out_bufs, deco::DESCRIPTOR_SET, &[0]);
    b.decorate(var_out_bufs, deco::BINDING, &[native_binding(Stage::Compute, KIND_BUFFERS)]);

    // `bda_pagetable` u64[] at binding 53 (`NonWritable`, `Restrict`; `spirvEmitterModule.cpp:396-400`)
    let ty_rt_u64 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u64, ty_u64]);
    b.decorate(ty_rt_u64, deco::ARRAY_STRIDE, &[8]);
    let ty_ssbo_u64_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_ssbo_u64_struct, ty_rt_u64]);
    b.decorate(ty_ssbo_u64_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_ssbo_u64_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_ssbo_u64_block = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u64_block, storage::STORAGE_BUFFER, ty_ssbo_u64_struct],
    );
    let ty_ptr_ssbo_u64 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u64, storage::STORAGE_BUFFER, ty_u64],
    );
    let var_pagetable = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::VARIABLE,
        &[ty_ptr_ssbo_u64_block, var_pagetable, storage::STORAGE_BUFFER],
    );
    b.decorate(var_pagetable, deco::DESCRIPTOR_SET, &[0]);
    b.decorate(var_pagetable, deco::BINDING, &[native_binding(Stage::Compute, KIND_BDA_PAGETABLE)]);
    b.decorate(var_pagetable, deco::NON_WRITABLE, &[]);
    b.decorate(var_pagetable, deco::RESTRICT, &[]);

    // `fault_buffer` u32[] at binding 54 (`spirvEmitterModule.cpp:401-404`)
    let ty_ptr_ssbo_u32_block = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u32_block, storage::STORAGE_BUFFER, ty_ssbo_u32_struct],
    );
    let var_fault_buffer = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::VARIABLE,
        &[ty_ptr_ssbo_u32_block, var_fault_buffer, storage::STORAGE_BUFFER],
    );
    b.decorate(var_fault_buffer, deco::DESCRIPTOR_SET, &[0]);
    b.decorate(var_fault_buffer, deco::BINDING, &[native_binding(Stage::Compute, KIND_FAULT_BUFFER)]);

    // PhysicalStorageBuffer u32 block pointer (`OpConvertUToPtr` -> `OpAccessChain` -> `OpLoad Aligned 4`)
    let ty_psb_struct = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_psb_struct, ty_u32]);
    b.decorate(ty_psb_struct, deco::BLOCK, &[]);
    b.member_decorate(ty_psb_struct, 0, deco::OFFSET, &[0]);
    let ty_ptr_psb_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_psb_u32, storage::PHYSICAL_STORAGE_BUFFER, ty_psb_struct],
    );
    let ty_ptr_psb_elem_u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_psb_elem_u32, storage::PHYSICAL_STORAGE_BUFFER, ty_u32],
    );

    // BuiltIn GlobalInvocationId
    let ty_ptr_in_v3u32 = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::TYPE_POINTER,
        &[ty_ptr_in_v3u32, storage::INPUT, ty_v3u32],
    );
    let var_gid = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.types_globals,
        op::VARIABLE,
        &[ty_ptr_in_v3u32, var_gid, storage::INPUT],
    );
    b.decorate(var_gid, deco::BUILT_IN, &[builtin::GLOBAL_INVOCATION_ID]);

    let fn_get_bda = b.alloc_id();
    let fn_main = b.alloc_id();
    b.entry_point(
        exec_model::GL_COMPUTE,
        fn_main,
        "main",
        &[var_gid, var_push, var_out_bufs, var_pagetable, var_fault_buffer],
    );
    b.execution_mode(fn_main, exec_mode::LOCAL_SIZE, &[64, 1, 1]);

    // --------------------------------------------------------------------------------------------
    // Helper function: `get_bda_pointer(address: u64) -> u64`
    // Matches `DefineGetBdaPointer` (`spirvEmitterMemory.cpp:1877-1939`) with the hole-free range
    // check (`PageTableLayout::page_index`, `crates/psvi-cache/src/buffers.rs:129-152`) so ALU
    // work matches variants (b) and (c).
    // --------------------------------------------------------------------------------------------
    SpirvBuilder::emit_into(&mut b.functions, OP_FUNCTION, &[ty_u64, fn_get_bda, 0, ty_fn_bda]);
    let param_addr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, OP_FUNCTION_PARAMETER, &[ty_u64, param_addr]);
    let fn_entry = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[fn_entry]);

    let extended = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::U_GREATER_THAN_EQUAL,
        &[ty_bool, extended, param_addr, c_ext_base],
    );
    let folded = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_SUB, &[ty_u64, folded, param_addr, c_ext_fold]);
    let packed = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u64, packed, extended, folded, param_addr]);
    let page64 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u64, page64, packed, c14_u32]);
    let in_lower = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, in_lower, param_addr, c_lower_size]);
    let page_ok = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, page_ok, page64, c_num_pages]);
    let in_ext = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_AND, &[ty_bool, in_ext, extended, page_ok]);
    let in_range = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_OR, &[ty_bool, in_range, in_lower, in_ext]);
    let page32 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u32, page32, page64]);
    let page = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, page, in_range, page32, c0_u32]);

    let entry_ptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u64, entry_ptr, var_pagetable, c0_u32, page],
    );
    let entry = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u64, entry, entry_ptr]);

    let is_zero = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_EQUAL, &[ty_bool, is_zero, entry, c0_u64]);
    let not_in_range = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT, &[ty_bool, not_in_range, in_range]);
    let unbacked = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_OR, &[ty_bool, unbacked, is_zero, not_in_range]);

    let fault_l = b.alloc_id();
    let merge_l = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[unbacked, fault_l, merge_l]);

    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[fault_l]);
    let rec_l = b.alloc_id();
    let ret_l = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[ret_l, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[in_range, rec_l, ret_l]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[rec_l]);
    // RecordBdaFault (`spirvEmitterMemory.cpp:208-219`)
    let fword = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, fword, page, c5_u32]);
    let fbit_idx = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u32, fbit_idx, page, c31_u32]);
    let fbit = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, fbit, c1_u32, fbit_idx]);
    let fptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, fptr, var_fault_buffer, c0_u32, fword],
    );
    let fold = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::ATOMIC_OR, &[ty_u32, fold, fptr, c1_u32, c0_u32, fbit]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[ret_l]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[ret_l]);
    SpirvBuilder::emit_into(&mut b.functions, OP_RETURN_VALUE, &[c0_u64]);

    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
    let offset = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, offset, param_addr, c_page_mask]);
    let resolved = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, resolved, entry, offset]);
    SpirvBuilder::emit_into(&mut b.functions, OP_RETURN_VALUE, &[resolved]);
    SpirvBuilder::emit_into(&mut b.functions, op::FUNCTION_END, &[]);

    // --------------------------------------------------------------------------------------------
    // Entry point `main()` — identical loop to `build_loop_workload_ir`
    // --------------------------------------------------------------------------------------------
    SpirvBuilder::emit_into(&mut b.functions, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    let b0 = b.alloc_id();
    let b1 = b.alloc_id();
    let b2 = b.alloc_id();
    let b3 = b.alloc_id();
    let b4 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[b0]);

    let load_pc = |b: &mut SpirvBuilder, idx_c: u32| -> u32 {
        let p = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_push_u32, p, var_push, c0_u32, idx_c]);
        let v = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, v, p]);
        v
    };
    let addr_lo = load_pc(&mut b, c0_u32);
    let addr_hi = load_pc(&mut b, c1_u32);
    let limit = load_pc(&mut b, c2_u32);
    let buf_size_bytes = load_pc(&mut b, c4_u32);
    let buf_len = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, buf_len, buf_size_bytes, c2_u32]);

    let gid_v3 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_v3u32, gid_v3, var_gid]);
    let gid = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[ty_u32, gid, gid_v3, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[b1]);

    // Loop header
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[b1]);
    let idx_phi = b.alloc_id();
    let next_idx = b.alloc_id();
    let acc_phi = b.alloc_id();
    let s1 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, idx_phi, c0_u32, b0, next_idx, b3]);
    SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, acc_phi, c0_u32, b0, s1, b3]);
    let cond = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, cond, idx_phi, limit]);
    SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[b4, b3, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[cond, b2, b4]);

    // Loop body: two `LoadBdaDword` calls via `OpFunctionCall %get_bda_pointer`
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[b2]);
    let mut cur_label = b2;
    let emit_helper_load = |b: &mut SpirvBuilder, add_four: bool, cur_label: &mut u32| -> u32 {
        let lo64 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, lo64, addr_lo]);
        let hi64 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, hi64, addr_hi]);
        let hi_sh = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c32_u32]);
        let base = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, base, lo64, hi_sh]);
        let raw = if add_four {
            let sum = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, sum, base, c4_u64]);
            sum
        } else {
            base
        };
        let aligned = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_AND, &[ty_u64, aligned, raw, c_align_mask]);
        // `GetBdaPointer` (`spirvEmitterMemory.cpp:1806-1811`)
        let bda = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, OP_FUNCTION_CALL, &[ty_u64, bda, fn_get_bda, aligned]);
        // `LoadBdaDword` (`spirvEmitterMemory.cpp:244-275`)
        let present = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::I_NOT_EQUAL, &[ty_bool, present, bda, c0_u64]);
        let pre_l = *cur_label;
        let then_l = b.alloc_id();
        let merge_l = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[present, then_l, merge_l]);
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
        let psb_ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, bda]);
        let elem_ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, c0_u32]);
        let loaded = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, loaded, elem_ptr, 0x2, 4]);
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
        *cur_label = merge_l;
        let res = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::PHI, &[ty_u32, res, loaded, then_l, c0_u32, pre_l]);
        res
    };
    let v0 = emit_helper_load(&mut b, false, &mut cur_label);
    let v1 = emit_helper_load(&mut b, true, &mut cur_label);
    let s0 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, s0, acc_phi, v0]);
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, s1, s0, v1]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[b3]);

    // Loop continue
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[b3]);
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u32, next_idx, idx_phi, c1_u32]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[b1]);

    // Exit block: bounds-checked `BufferStore` to `out_buf[gid]`
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[b4]);
    let inb = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, inb, gid, buf_len]);
    let st_then = b.alloc_id();
    let st_merge = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[st_merge, 0]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[inb, st_then, st_merge]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[st_then]);
    let out_ptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, out_ptr, var_out_bufs, c0_u32, c0_u32, gid],
    );
    SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[out_ptr, acc_phi]);
    SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[st_merge]);
    SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[st_merge]);
    SpirvBuilder::emit_into(&mut b.functions, op::RETURN, &[]);
    SpirvBuilder::emit_into(&mut b.functions, op::FUNCTION_END, &[]);

    let words = b.finish();
    verify_spirv_structure(&words).expect("helper baseline SPIR-V structure");
    words
}

// ------------------------------------------------------------------------------------------------
// Real-GPU Tests
// ------------------------------------------------------------------------------------------------

/// Correctness Part 1: real-GPU Layout v0 BDA loads through `emit_spirv` covering:
/// - in-range mapped lower page (wave-uniform & per-lane varying),
/// - unmapped lower page -> exact fault bit recorded in `fault_buffer`,
/// - mixed wave (even lanes mapped, odd lanes unmapped),
/// - out-of-range hole `[1 TiB, 8 TiB)` and high `>= 8.5 TiB` -> 0 output, 0 faults,
/// - extended-memory mapped load (`>= 8 TiB`, folded to page `0x0400_0005`),
/// - extended-memory unmapped load (`>= 8 TiB`, folded to page `0x0400_0009`) -> exact fault bit.
#[test]
#[ignore = "real-GPU test; run with PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test page_table_gpu -- --ignored --nocapture --test-threads=1"]
fn gpu_v0_page_table_loads_and_faults() {
    let Some(ctx) = gpu_context("pt_loads_and_faults") else {
        return;
    };
    let mut env = PageTableGpuEnv::new(ctx, "pt_loads");
    let mut cpu = CpuBdaModel::default();

    const PAGE_LOWER_MAPPED: u32 = 3;
    const PAGE_LOWER_UNMAPPED: u32 = 7;
    const PAGE_LOWER_MIXED_UNMAPPED: u32 = 8;
    const PAGE_EXT_MAPPED: u32 = EXTENDED_FIRST_PAGE + 5;
    const PAGE_EXT_UNMAPPED: u32 = EXTENDED_FIRST_PAGE + 9;

    let lower_words: Vec<u32> = (0..PAGE_DWORDS as u32)
        .map(|i| 0xA100_0000u32 ^ i.wrapping_mul(0x0101_0003))
        .collect();
    let ext_words: Vec<u32> = (0..PAGE_DWORDS as u32)
        .map(|i| 0xE500_0000u32 ^ i.wrapping_mul(0x0011_0007))
        .collect();

    env.map_page(PAGE_LOWER_MAPPED, 0, &lower_words);
    cpu.map_page(PAGE_LOWER_MAPPED, lower_words);
    env.map_page(PAGE_EXT_MAPPED, 1, &ext_words);
    cpu.map_page(PAGE_EXT_MAPPED, ext_words);

    let mod_uniform = emit_v0_checked(&build_uniform_load_ir());
    let mod_varying = emit_v0_checked(&build_varying_load_ir());
    let mod_mixed = emit_v0_checked(&build_mixed_lanes_load_ir());

    let pipe_uniform = env.build_pipeline("pt_load_uniform", &mod_uniform.spirv, true);
    let pipe_varying = env.build_pipeline("pt_load_varying", &mod_varying.spirv, true);
    let pipe_mixed = env.build_pipeline("pt_load_mixed", &mod_mixed.spirv, true);

    // 1a. Wave-uniform mapped lower page
    {
        let guest_addr = u64::from(PAGE_LOWER_MAPPED) * CACHING_PAGE_SIZE + 0x120;
        cpu.clear_fault_buffer();
        let expected_word = cpu.load_dword(guest_addr);
        let pc = build_v0_pc(&mod_uniform, &[guest_addr as u32, (guest_addr >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_uniform, true, 64, &pc, 1);
        assert_eq!(out, vec![expected_word; 64], "uniform mapped lower load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "uniform mapped lower load fault_buffer mismatch");
        println!("PASS uniform_mapped_lower: word={expected_word:#010x} faults=0");
    }

    // 1b. Per-lane varying mapped lower page
    {
        let base = u64::from(PAGE_LOWER_MAPPED) * CACHING_PAGE_SIZE + 0x200;
        cpu.clear_fault_buffer();
        let expected: Vec<u32> = (0..64u64).map(|lane| cpu.load_dword(base + lane * 4)).collect();
        let pc = build_v0_pc(&mod_varying, &[base as u32, (base >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_varying, true, 64, &pc, 1);
        assert_eq!(out, expected, "varying mapped lower load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "varying mapped lower load fault_buffer mismatch");
        println!("PASS varying_mapped_lower: out[0]={:#010x} out[63]={:#010x} faults=0", out[0], out[63]);
    }

    // 1c. Unmapped in-range lower page -> returns 0 and records exact fault bit
    {
        let guest_addr = u64::from(PAGE_LOWER_UNMAPPED) * CACHING_PAGE_SIZE + 0x40;
        cpu.clear_fault_buffer();
        let expected_word = cpu.load_dword(guest_addr);
        let pc = build_v0_pc(&mod_uniform, &[guest_addr as u32, (guest_addr >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_uniform, true, 64, &pc, 1);
        assert_eq!(out, vec![expected_word; 64], "unmapped lower load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "unmapped lower load fault_buffer mismatch");
        assert_eq!(faults.get(&0), Some(&(1u32 << PAGE_LOWER_UNMAPPED)));
        println!(
            "PASS unmapped_lower_fault: out=0 fault_word[0]={:#010x}",
            faults[&0]
        );
    }

    // 1d. Mixed wave: even lanes mapped, odd lanes unmapped
    {
        let even_base = u64::from(PAGE_LOWER_MAPPED) * CACHING_PAGE_SIZE + 0x400;
        let odd_base = u64::from(PAGE_LOWER_MIXED_UNMAPPED) * CACHING_PAGE_SIZE + 0x400;
        cpu.clear_fault_buffer();
        let expected: Vec<u32> = (0..64u64)
            .map(|lane| {
                let addr = if lane & 1 == 1 { odd_base } else { even_base } + lane * 4;
                cpu.load_dword(addr)
            })
            .collect();
        let pc = build_v0_pc(&mod_mixed, &[even_base as u32, odd_base as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_mixed, true, 64, &pc, 1);
        assert_eq!(out, expected, "mixed wave load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "mixed wave fault_buffer mismatch");
        println!(
            "PASS mixed_wave_mapped_and_unmapped: out[0]={:#010x} out[1]={:#010x} fault_word[0]={:#010x}",
            out[0], out[1], faults[&0]
        );
    }

    // 1e. Out-of-range hole [1 TiB, 8 TiB) and high >= 8.5 TiB -> 0 output, 0 faults
    for (label, guest_addr) in [
        ("hole_oor", LOWER_ADDRESS_SIZE + 0x2000),
        ("high_oor", EXTENDED_MEMORY_BASE + EXTENDED_MEMORY_SIZE + 0x1000),
    ] {
        cpu.clear_fault_buffer();
        let expected_word = cpu.load_dword(guest_addr);
        let pc = build_v0_pc(&mod_uniform, &[guest_addr as u32, (guest_addr >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_uniform, true, 64, &pc, 1);
        assert_eq!(out, vec![expected_word; 64], "{label} output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "{label} fault_buffer mismatch");
        assert!(faults.is_empty(), "{label} must not record any fault");
        println!("PASS {label}: addr={guest_addr:#x} out=0 faults=0");
    }

    // 1f. Extended-memory mapped load (`EXTENDED_MEMORY_BASE + 5 * 16 KiB + 0x80`)
    {
        let base = EXTENDED_MEMORY_BASE + 5 * CACHING_PAGE_SIZE + 0x80;
        assert_eq!(ref_page_index(base), Some(PAGE_EXT_MAPPED));
        cpu.clear_fault_buffer();
        let expected: Vec<u32> = (0..64u64).map(|lane| cpu.load_dword(base + lane * 4)).collect();
        let pc = build_v0_pc(&mod_varying, &[base as u32, (base >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_varying, true, 64, &pc, 1);
        assert_eq!(out, expected, "extended mapped load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "extended mapped load fault_buffer mismatch");
        println!(
            "PASS extended_mapped_load: addr={base:#x} page={PAGE_EXT_MAPPED:#x} out[0]={:#010x} faults=0",
            out[0]
        );
    }

    // 1g. Extended-memory unmapped load (`EXTENDED_MEMORY_BASE + 9 * 16 KiB + 0x20`) -> fault bit
    {
        let guest_addr = EXTENDED_MEMORY_BASE + 9 * CACHING_PAGE_SIZE + 0x20;
        assert_eq!(ref_page_index(guest_addr), Some(PAGE_EXT_UNMAPPED));
        cpu.clear_fault_buffer();
        let expected_word = cpu.load_dword(guest_addr);
        let pc = build_v0_pc(&mod_uniform, &[guest_addr as u32, (guest_addr >> 32) as u32], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_uniform, true, 64, &pc, 1);
        assert_eq!(out, vec![expected_word; 64], "extended unmapped load output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "extended unmapped load fault_buffer mismatch");
        let fword = (PAGE_EXT_UNMAPPED >> 5) as usize;
        assert_eq!(faults.get(&fword), Some(&(1u32 << (PAGE_EXT_UNMAPPED & 31))));
        println!(
            "PASS extended_unmapped_fault: addr={guest_addr:#x} page={PAGE_EXT_UNMAPPED:#x} fault_word[{fword:#x}]={:#010x}",
            faults[&fword]
        );
    }
}

/// Correctness Part 2: real-GPU Layout v0 BDA stores, write bitmap (`WRITE_BITMAP_DWORD_OFFSET`),
/// unmapped store fault, and pre-loop hoisted 0-iteration no-fault check.
#[test]
#[ignore = "real-GPU test; run with PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test page_table_gpu -- --ignored --nocapture --test-threads=1"]
fn gpu_v0_page_table_stores_and_write_bitmap() {
    let Some(ctx) = gpu_context("pt_stores_and_write_bitmap") else {
        return;
    };
    let mut env = PageTableGpuEnv::new(ctx, "pt_stores");
    let mut cpu = CpuBdaModel::default();

    const PAGE_LOWER_STORE: u32 = 5;
    const PAGE_EXT_STORE: u32 = EXTENDED_FIRST_PAGE + 6;
    const PAGE_UNMAPPED_STORE: u32 = 11;
    const PAGE_ZERO_ITER_UNMAPPED: u32 = 13;
    const PAGE_LOOP_MAPPED: u32 = 3;

    env.map_page(PAGE_LOWER_STORE, 0, &vec![0u32; PAGE_DWORDS]);
    cpu.map_page(PAGE_LOWER_STORE, vec![0u32; PAGE_DWORDS]);
    env.map_page(PAGE_EXT_STORE, 1, &vec![0u32; PAGE_DWORDS]);
    cpu.map_page(PAGE_EXT_STORE, vec![0u32; PAGE_DWORDS]);
    let mut loop_page = vec![0u32; PAGE_DWORDS];
    loop_page[0x100 / 4] = 0x0000_0015;
    loop_page[0x104 / 4] = 0x0000_0029;
    env.map_page(PAGE_LOOP_MAPPED, 2, &loop_page);
    cpu.map_page(PAGE_LOOP_MAPPED, loop_page);

    let mod_var_store = emit_v0_checked(&build_varying_store_ir());
    let mod_uni_store = emit_v0_checked(&build_uniform_store_ir());
    let mod_loop = emit_v0_checked(&build_loop_workload_ir(Uniformity::Uniform));

    let pipe_var_store = env.build_pipeline("pt_store_varying", &mod_var_store.spirv, false);
    let pipe_uni_store = env.build_pipeline("pt_store_uniform", &mod_uni_store.spirv, false);
    let pipe_loop = env.build_pipeline("pt_loop_hoisted_check", &mod_loop.spirv, true);

    // 2a. Lower mapped per-lane store -> backing memory + write bitmap
    {
        let base = u64::from(PAGE_LOWER_STORE) * CACHING_PAGE_SIZE + 0x80;
        let seed = 0xDEAD_0000u32;
        cpu.clear_fault_buffer();
        for lane in 0..64u32 {
            cpu.store_dword(base + u64::from(lane) * 4, seed.wrapping_add(lane));
        }
        let pc = build_v0_pc(&mod_var_store, &[base as u32, (base >> 32) as u32, seed], 0);
        let (_, faults) = env.dispatch_and_readback(&pipe_var_store, false, 0, &pc, 1);
        let backing = env.read_backing_slot(0);
        assert_eq!(backing, cpu.pages[&PAGE_LOWER_STORE], "lower store backing mismatch");
        assert_eq!(faults, cpu.fault_buffer, "lower store write-bitmap / fault_buffer mismatch");
        let wb_word = WRITE_BITMAP_DWORD_OFFSET as usize + (PAGE_LOWER_STORE >> 5) as usize;
        assert_eq!(faults.get(&wb_word), Some(&(1u32 << (PAGE_LOWER_STORE & 31))));
        println!(
            "PASS lower_store_write_bitmap: backing[0x20]={:#010x} wb_word[{wb_word:#x}]={:#010x}",
            backing[0x20], faults[&wb_word]
        );
    }

    // 2b. Extended-memory mapped wave-uniform store -> backing memory + extended write bitmap
    {
        let guest_addr = EXTENDED_MEMORY_BASE + 6 * CACHING_PAGE_SIZE + 0x40;
        assert_eq!(ref_page_index(guest_addr), Some(PAGE_EXT_STORE));
        let magic = 0xCAFE_BEEFu32;
        cpu.clear_fault_buffer();
        cpu.store_dword(guest_addr, magic);
        let pc = build_v0_pc(&mod_uni_store, &[guest_addr as u32, (guest_addr >> 32) as u32, magic], 0);
        let (_, faults) = env.dispatch_and_readback(&pipe_uni_store, false, 0, &pc, 1);
        let backing = env.read_backing_slot(1);
        assert_eq!(backing, cpu.pages[&PAGE_EXT_STORE], "extended store backing mismatch");
        assert_eq!(faults, cpu.fault_buffer, "extended store write-bitmap mismatch");
        let wb_word = WRITE_BITMAP_DWORD_OFFSET as usize + (PAGE_EXT_STORE >> 5) as usize;
        assert_eq!(faults.get(&wb_word), Some(&(1u32 << (PAGE_EXT_STORE & 31))));
        println!(
            "PASS extended_store_write_bitmap: addr={guest_addr:#x} val={:#010x} wb_word[{wb_word:#x}]={:#010x}",
            backing[0x10], faults[&wb_word]
        );
    }

    // 2c. Unmapped store -> fault recorded, write bitmap stays all-zero
    {
        let guest_addr = u64::from(PAGE_UNMAPPED_STORE) * CACHING_PAGE_SIZE + 0x10;
        cpu.clear_fault_buffer();
        cpu.store_dword(guest_addr, 0x1234_5678);
        let pc = build_v0_pc(
            &mod_uni_store,
            &[guest_addr as u32, (guest_addr >> 32) as u32, 0x1234_5678],
            0,
        );
        let (_, faults) = env.dispatch_and_readback(&pipe_uni_store, false, 0, &pc, 1);
        assert_eq!(faults, cpu.fault_buffer, "unmapped store fault_buffer mismatch");
        assert_eq!(faults.get(&0), Some(&(1u32 << PAGE_UNMAPPED_STORE)));
        println!(
            "PASS unmapped_store_fault_no_write_bitmap: fault_word[0]={:#010x}",
            faults[&0]
        );
    }

    // 2d. Pre-loop hoisted loop with 0 iterations on unmapped page -> 0 output, 0 faults
    {
        let guest_addr = u64::from(PAGE_ZERO_ITER_UNMAPPED) * CACHING_PAGE_SIZE + 0x100;
        cpu.clear_fault_buffer();
        let pc = build_v0_pc(&mod_loop, &[guest_addr as u32, (guest_addr >> 32) as u32, 0], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_loop, true, 64, &pc, 1);
        assert_eq!(out, vec![0u32; 64], "0-iteration loop output mismatch");
        assert!(faults.is_empty(), "0-iteration hoisted loop must record 0 faults, got {faults:?}");
        println!("PASS hoisted_loop_zero_iterations_no_fault: out=0 faults=0");
    }

    // 2e. Pre-loop hoisted loop with 16 iterations on mapped page -> exact CPU reference sum
    {
        let guest_addr = u64::from(PAGE_LOOP_MAPPED) * CACHING_PAGE_SIZE + 0x100;
        cpu.clear_fault_buffer();
        let mut expected = 0u32;
        for _ in 0..16 {
            expected = expected
                .wrapping_add(cpu.load_dword(guest_addr))
                .wrapping_add(cpu.load_dword(guest_addr + 4));
        }
        let pc = build_v0_pc(&mod_loop, &[guest_addr as u32, (guest_addr >> 32) as u32, 16], 64);
        let (out, faults) = env.dispatch_and_readback(&pipe_loop, true, 64, &pc, 1);
        assert_eq!(out, vec![expected; 64], "16-iteration hoisted loop output mismatch");
        assert_eq!(faults, cpu.fault_buffer, "16-iteration hoisted loop fault mismatch");
        println!("PASS hoisted_loop_16_iters: out={expected} faults=0");
    }
}

/// Timing comparison (median of 21 dispatches, no timing threshold assertions) across three
/// variants of the same compute loop workload (4096 workgroups x 64 lanes x 256 iterations,
/// 2 dword BDA loads per iteration):
/// - (a) helper-function baseline: test-local SPIR-V module calling `get_bda_pointer` through
///   `OpFunctionCall` (matching `ref/.../spirvEmitterMemory.cpp:1806-1811, 1877-1939`),
/// - (b) inline per lane (hoisting disabled): emitted by `emit_spirv` (Layout v0) with `addr_lo`/
///   `addr_hi` marked `Uniformity::Varying` so both lookups stay inline per lane inside the loop,
/// - (c) inline + wave-hoisted (branch default): emitted by `emit_spirv` (Layout v0) with
///   `Uniformity::Uniform` so both lookups hoist before the loop with `Elect` + `BroadcastFirst`.
///
/// Asserts bit-identical outputs across all 262,144 threads and all three variants.
#[test]
#[ignore = "real-GPU timing test; run with PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test page_table_gpu -- --ignored --nocapture --test-threads=1"]
fn gpu_v0_page_table_loop_timing_three_variants() {
    let Some(ctx) = gpu_context("pt_loop_timing") else {
        return;
    };
    let mut env = PageTableGpuEnv::new(ctx, "pt_timing");

    const PAGE_BENCH: u32 = 3;
    const WORKGROUPS: u32 = 4096;
    const LANES: usize = WORKGROUPS as usize * 64; // 262,144 threads
    const LOOP_ITERS: u32 = 256;
    const WARMUP: usize = 3;
    const TIMED_DISPATCHES: usize = 21;
    const WORD0: u32 = 17;
    const WORD1: u32 = 25;

    let mut page_words = vec![0u32; PAGE_DWORDS];
    page_words[0x100 / 4] = WORD0;
    page_words[0x104 / 4] = WORD1;
    env.map_page(PAGE_BENCH, 0, &page_words);

    let guest_addr = u64::from(PAGE_BENCH) * CACHING_PAGE_SIZE + 0x100;
    let expected_sum = LOOP_ITERS.wrapping_mul(WORD0.wrapping_add(WORD1));

    // Variant (a): helper-function baseline (`OpFunctionCall` `get_bda_pointer`)
    let spv_helper = build_helper_function_baseline_spirv();
    {
        let ins = parse_spirv_insts(&spv_helper);
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_FUNCTION).count(), 2);
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_FUNCTION_CALL).count(), 2);
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_GROUP_NON_UNIFORM_ELECT).count(), 0);
    }

    // Variant (b): inline per lane (hoisting disabled via Varying address operands)
    let mod_inline = emit_v0_checked(&build_loop_workload_ir(Uniformity::Varying));
    {
        let ins = parse_spirv_insts(&mod_inline.spirv);
        let pt_var = find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).expect("pt var");
        let loop_pos = ins.iter().position(|(o, _)| *o == OP_LOOP_MERGE).expect("loop merge");
        let pt_pos: Vec<usize> = ins
            .iter()
            .enumerate()
            .filter(|(_, (o, a))| *o == OP_ACCESS_CHAIN && a.get(2) == Some(&pt_var))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_GROUP_NON_UNIFORM_ELECT).count(), 0);
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST).count(), 0);
        assert_eq!(pt_pos.len(), 2, "inline per-lane should keep 2 page-table lookups");
        assert!(pt_pos.iter().all(|&p| p > loop_pos), "inline per-lane lookups must stay inside loop");
    }

    // Variant (c): inline + wave-hoisted (branch default)
    let mod_hoisted = emit_v0_checked(&build_loop_workload_ir(Uniformity::Uniform));
    {
        let ins = parse_spirv_insts(&mod_hoisted.spirv);
        let pt_var = find_var_at_binding(&ins, 0, KIND_BDA_PAGETABLE).expect("pt var");
        let loop_pos = ins.iter().position(|(o, _)| *o == OP_LOOP_MERGE).expect("loop merge");
        let pt_pos: Vec<usize> = ins
            .iter()
            .enumerate()
            .filter(|(_, (o, a))| *o == OP_ACCESS_CHAIN && a.get(2) == Some(&pt_var))
            .map(|(i, _)| i)
            .collect();
        assert!(ins.iter().filter(|(o, _)| *o == OP_GROUP_NON_UNIFORM_ELECT).count() >= 2);
        assert_eq!(ins.iter().filter(|(o, _)| *o == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST).count(), 2);
        assert_eq!(pt_pos.len(), 2, "hoisted variant should have 2 pre-loop lookups");
        assert!(pt_pos.iter().all(|&p| p < loop_pos), "hoisted lookups must precede OpLoopMerge");
    }

    let pipe_helper = env.build_pipeline("pt_bench_helper", &spv_helper, true);
    let pipe_inline = env.build_pipeline("pt_bench_inline", &mod_inline.spirv, true);
    let pipe_hoisted = env.build_pipeline("pt_bench_hoisted", &mod_hoisted.spirv, true);

    let ud = [guest_addr as u32, (guest_addr >> 32) as u32, LOOP_ITERS];
    // Helper baseline uses the same push-constant slots: u0=addr_lo, u1=addr_hi, u2=limit,
    // u3=mem_offset(0), u4=mem_size_bytes.
    let pc_helper = vec![ud[0], ud[1], ud[2], 0, (LANES * 4) as u32];
    let pc_inline = build_v0_pc(&mod_inline, &ud, LANES);
    let pc_hoisted = build_v0_pc(&mod_hoisted, &ud, LANES);
    assert_eq!(pc_helper, pc_inline);
    assert_eq!(pc_inline, pc_hoisted);

    let (med_helper, _, out_helper, faults_helper) = env.time_dispatches(
        "ts_helper",
        &pipe_helper,
        LANES,
        &pc_helper,
        WORKGROUPS,
        WARMUP,
        TIMED_DISPATCHES,
    );
    let (med_inline, _, out_inline, faults_inline) = env.time_dispatches(
        "ts_inline",
        &pipe_inline,
        LANES,
        &pc_inline,
        WORKGROUPS,
        WARMUP,
        TIMED_DISPATCHES,
    );
    let (med_hoisted, _, out_hoisted, faults_hoisted) = env.time_dispatches(
        "ts_hoisted",
        &pipe_hoisted,
        LANES,
        &pc_hoisted,
        WORKGROUPS,
        WARMUP,
        TIMED_DISPATCHES,
    );

    assert!(faults_helper.is_empty(), "helper baseline recorded unexpected faults: {faults_helper:?}");
    assert!(faults_inline.is_empty(), "inline per-lane recorded unexpected faults: {faults_inline:?}");
    assert!(faults_hoisted.is_empty(), "inline+wave-hoisted recorded unexpected faults: {faults_hoisted:?}");
    assert!(
        out_helper.iter().all(|&v| v == expected_sum),
        "helper output mismatch: expected {expected_sum}, got first={}",
        out_helper[0]
    );
    assert_eq!(out_helper, out_inline, "helper vs inline per-lane output mismatch");
    assert_eq!(out_inline, out_hoisted, "inline per-lane vs inline+wave-hoisted output mismatch");

    println!(
        "TIMING workload: {WORKGROUPS} workgroups x 64 lanes x {LOOP_ITERS} iters (2 BDA loads/iter), median of {TIMED_DISPATCHES} dispatches (output={expected_sum} across {LANES} lanes)"
    );
    println!("TIMING (a) helper-function OpFunctionCall baseline : {med_helper:.2} us");
    println!("TIMING (b) inline per lane (hoisting disabled)     : {med_inline:.2} us");
    println!("TIMING (c) inline + wave-hoisted (branch default)  : {med_hoisted:.2} us");
}
