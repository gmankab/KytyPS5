//! Real-GPU differential correctness and timing verification for hardware buffer bounds checks
//! (`HostProfile::robust_buffer_access` + `HostProfile::read_only_buffers` + `nullDescriptor` +
//! exact descriptor ranges).
//!
//! Run explicitly on a GPU with `VK_EXT_robustness2`:
//! ```powershell
//! $env:PSVI_ALLOW_REAL_GPU='1'
//! cargo test -p psvi-shc-gpu --test hw_bounds_gpu -- --ignored --nocapture
//! ```

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use psvi_record::device::supports_hw_buffer_bounds;
use psvi_shc::ir::{
    AccessFlags, HostProfile, IrOp, IrProgram, IrTerminator, IrType, ResourceSource, Stage,
    Uniformity,
};
use psvi_shc::spirv::{KIND_BUFFERS, emit_spirv, verify_spirv_structure};
use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig,
    DescriptorPool, DescriptorSetLayout, DeviceOptions, DevicePolicy, Layout, MemoryClass,
    MemoryDependency, PipelineFlags, SetLayoutKind, ShaderModule, ShaderStage, TimestampPool,
};

const TIMEOUT: Duration = Duration::from_secs(8);

fn make_ctx(want_validation: bool) -> (Context, bool) {
    let opts = DeviceOptions {
        robust_buffer_access2: true,
        robust_image_access2: false,
        ..Default::default()
    };
    let make = |validation: bool| {
        Context::with_options(
            &ContextConfig {
                app_name: "hw-bounds-gpu".into(),
                policy: DevicePolicy::RealGpuIfAllowed,
                validation,
                print_validation: validation,
                sync_validation: false,
            },
            &opts,
        )
    };
    let (ctx, used_validation) = match make(want_validation) {
        Ok(c) => (c, want_validation),
        Err(psvi_vk::VkError::MissingValidationLayer) if want_validation => {
            (make(false).expect("create Vulkan context (set PSVI_ALLOW_REAL_GPU=1)"), false)
        }
        Err(e) => panic!("create Vulkan context (set PSVI_ALLOW_REAL_GPU=1): {e}"),
    };
    assert!(!ctx.caps().is_cpu, "CPU device selected; set PSVI_ALLOW_REAL_GPU=1");
    (ctx, used_validation)
}

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn make_pipeline(
    ctx: &Context,
    layout: &Arc<Layout>,
    name: &str,
    spirv: &[u32],
) -> ComputePipeline {
    let bytes = words_to_bytes(spirv);
    let m = ShaderModule::new(ctx, name, &bytes).expect("shader module");
    ComputePipeline::with_stage(
        ctx,
        Arc::clone(layout),
        name,
        &ShaderStage::new(vk::ShaderStageFlags::COMPUTE, &m),
        PipelineFlags {
            capture_statistics: ctx.features().pipeline_executable_properties,
            capture_internal_representations: false,
        },
    )
    .expect("compute pipeline")
}

/// Differential correctness on a real GPU with validation ON:
/// - Slot 0 (RO, exact range = 6 bytes inside 64-byte backing buffer): tests in-bounds dword 0,
///   partially OOB dword 1 (bytes 4..8 vs range 6), fully OOB dword 2, 32-bit byte-offset wrap
///   dword `0x4000_0000`, and partial vec4 OOB `[0, 1, 2, 3]`.
/// - Slot 1 (RW, exact range = 64 bytes inside 128-byte backing buffer with sentinel `0xCAFEBABE`
///   past byte 64): writes results to dwords `0..10`, attempts OOB store at dword 16 and wrapped
///   store at dword `0x4000_0000` (must be discarded without corrupting sentinel or dword 0).
/// - Slot 2 (null descriptor `VK_NULL_HANDLE`, offset 0, `VK_WHOLE_SIZE`): writes `0xDEAD1234`
///   then loads dword 0 (must return 0).
#[test]
#[ignore = "requires real Vulkan GPU with PSVI_ALLOW_REAL_GPU=1"]
fn gpu_differential_oob_partial_wrap_and_null_descriptor() {
    let (ctx, validation) = make_ctx(true);
    let caps = ctx.caps();
    eprintln!(
        "GPU: {} ({}), validation={validation}, robustBufferAccess2={}, nullDescriptor={}, robustStorageBufferAccessSizeAlignment={}",
        caps.device_name,
        caps.driver_info,
        caps.enabled.robust_buffer_access2,
        caps.enabled.null_descriptor,
        caps.limits.robust_storage_buffer_access_size_alignment
    );
    assert!(
        supports_hw_buffer_bounds(&ctx),
        "device must support robustBufferAccess2 + nullDescriptor + alignment 1"
    );

    // Build IR: 1 workgroup of 1 lane (local_size 64, only lane 0 writes).
    let mut ir = IrProgram::new(Stage::Compute, 0xe1, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let b_ro = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
        AccessFlags::READ,
        false,
        false,
    );
    let b_rw = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::READ_WRITE,
        false,
        false,
    );
    let b_null = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 8, dwords: 4 },
        AccessFlags::READ_WRITE,
        false,
        false,
    );
    let bb = ir.add_block();
    let tid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let c0 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let c1 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let c2 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let c3 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(3));
    let c4 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(4));
    let c5 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(5));
    let c6 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(6));
    let c7 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(7));
    let c8 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(8));
    let c16 = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(16));
    let cwrap = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0x4000_0000));
    let cpoison = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xDEAD_1234));
    let is_lane0 = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpEq(tid, c0));

    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredBegin(is_lane0));
    // 1. Scalar dword loads on 6-byte RO buffer: elem 0 (in), elem 1 (partial OOB), elem 2 (OOB), elem 0x4000_0000 (wrap)
    let r_in = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: c0, count: 1, unchecked_bounds: false });
    let r_partial = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: c1, count: 1, unchecked_bounds: false });
    let r_oob = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: c2, count: 1, unchecked_bounds: false });
    let r_wrap = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: cwrap, count: 1, unchecked_bounds: false });
    // 2. Partial vec4 load starting at byte 0 (MUBUF LShr(_, 2) form)
    let dw0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(c0, c2));
    let v4 = ir.emit(bb, IrType::Vec4U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: dw0, count: 4, unchecked_bounds: false });
    let v4_0 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 0 });
    let v4_1 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 1 });
    let v4_2 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 2 });
    let v4_3 = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 3 });
    // 3. Write then read null descriptor (slot 2)
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_null, dword_offset: c0, values: vec![cpoison] });
    let r_null = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_null, dword_offset: c0, count: 1, unchecked_bounds: false });
    // 4. Store all 9 observed results into output buffer dwords 0..9
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c0, values: vec![r_in] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c1, values: vec![r_partial] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c2, values: vec![r_oob] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c3, values: vec![r_wrap] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c4, values: vec![v4_0] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c5, values: vec![v4_1] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c6, values: vec![v4_2] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c7, values: vec![v4_3] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c8, values: vec![r_null] });
    // 5. OOB store at dword 16 (past 64-byte range) and wrapped store at 0x4000_0000 (must NOT clobber dword 0 or sentinel!)
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: c16, values: vec![cpoison] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: cwrap, values: vec![cpoison] });
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::PredEnd);

    let m_sw = emit_spirv(&ir, &HostProfile { robust_buffer_access: false, read_only_buffers: false, ..HostProfile::default() }).unwrap();
    let m_hw = emit_spirv(&ir, &HostProfile { robust_buffer_access: true, read_only_buffers: true, ..HostProfile::default() }).unwrap();
    verify_spirv_structure(&m_sw.spirv).unwrap();
    verify_spirv_structure(&m_hw.spirv).unwrap();

    // Descriptor layout: binding 0 = STORAGE_BUFFER[3], 128-byte push constants
    let set_layout = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "hwbounds.set0",
            SetLayoutKind::Normal,
            &[BindingDesc::new(KIND_BUFFERS, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::COMPUTE).count(3)],
        )
        .unwrap(),
    );
    let push_range = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: 128,
    }];
    let layout = Arc::new(Layout::with_sets(&ctx, "hwbounds.layout", &[Arc::clone(&set_layout)], &push_range).unwrap());
    let p_sw = make_pipeline(&ctx, &layout, "hwbounds.sw", &m_sw.spirv);
    let p_hw = make_pipeline(&ctx, &layout, "hwbounds.hw", &m_hw.spirv);

    // Backing buffers
    let mut b_in = Buffer::new(&ctx, &BufferDesc { name: "in", size: 64, usage: vk::BufferUsageFlags::STORAGE_BUFFER, class: MemoryClass::Upload }).unwrap();
    let mut in_words = vec![0xDEAD_BEEFu32; 16];
    in_words[0] = 0x1122_3344;
    in_words[1] = 0xAABB_5566; // low 2 bytes (0x5566) are inside the 6-byte descriptor, high 2 bytes outside!
    b_in.write(0, &words_to_bytes(&in_words)).unwrap();

    let mut b_out = Buffer::new(&ctx, &BufferDesc { name: "out", size: 128, usage: vk::BufferUsageFlags::STORAGE_BUFFER, class: MemoryClass::Upload }).unwrap();

    let dpool = DescriptorPool::new(
        &ctx,
        "hwbounds.dpool",
        2,
        &[vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 6,
        }],
        false,
    )
    .unwrap();
    let ds = dpool.allocate(&set_layout, None).unwrap();
    // Write descriptor array matching `BindOptions::hw_buffer_bounds`:
    // [0] = b_in (guest size 6, unformatted -> range = 6 & !3 = 4 bytes! shader_data still carries 6),
    // [1] = b_out (range = 64 bytes),
    // [2] = VK_NULL_HANDLE (nullDescriptor; also used for unformatted buffers with size + adj < 4)
    let infos = [
        vk::DescriptorBufferInfo { buffer: b_in.raw(), offset: 0, range: 6 & !3 },
        vk::DescriptorBufferInfo { buffer: b_out.raw(), offset: 0, range: 64 },
        vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE },
    ];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(ds.raw())
        .dst_binding(KIND_BUFFERS)
        .dst_array_element(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&infos);
    // SAFETY: descriptor set and buffers live for the duration of the test; nullDescriptor is enabled.
    unsafe { ctx.raw_device().update_descriptor_sets(&[write], &[]) };

    // Push data: memory_offset_dword = 0 (1 dword: offsets 0,0,0), memory_size_dword = 1 (3 dwords: 6, 64, 0), strides = 0
    let mut push = vec![0u32; 32];
    let ps = m_sw.push_data_start_dword as usize;
    let mo = m_sw.memory_offset_dword as usize;
    push[ps + mo] = 0; // byte offsets: 0, 0, 0
    push[ps + mo + 1] = 6;  // slot 0 byte size = 6
    push[ps + mo + 2] = 64; // slot 1 byte size = 64
    push[ps + mo + 3] = 0;  // slot 2 byte size = 0 (null)

    let mut pool = CommandPool::new(&ctx, "hwbounds.pool").unwrap();
    let run_one = |pool: &mut CommandPool, p: &ComputePipeline, b_out: &mut Buffer| -> Vec<u32> {
        let init = vec![0xCAFE_BABEu32; 32];
        b_out.write(0, &words_to_bytes(&init)).unwrap();
        let mut rec = pool.begin_primary().unwrap();
        rec.bind_compute(p);
        rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, &layout, 0, &[&ds], &[]).unwrap();
        rec.push_constants(&layout, 0, &words_to_bytes(&push)).unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish().unwrap();
        let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
        ctx.queue().wait(v, Some(TIMEOUT)).unwrap();
        bytes_to_words(&b_out.read(0, 128).unwrap())
    };

    let out_sw = run_one(&mut pool, &p_sw, &mut b_out);
    let out_hw = run_one(&mut pool, &p_hw, &mut b_out);

    assert_eq!(ctx.validation().error_count(), 0, "validation errors: {:?}", ctx.validation().messages());
    assert_eq!(out_sw, out_hw, "SW and HW outputs must be bit-for-bit identical");
    // Expected outputs for dwords 0..9:
    assert_eq!(out_hw[0], 0x1122_3344, "in-bounds dword 0");
    assert_eq!(out_hw[1], 0, "partially OOB dword 1 (bytes 4..8 vs range 6) must return 0");
    assert_eq!(out_hw[2], 0, "fully OOB dword 2 must return 0");
    assert_eq!(out_hw[3], 0, "32-bit wrap dword 0x4000_0000 must return 0 (no wrap to 0)");
    assert_eq!(&out_hw[4..8], &[0x1122_3344, 0, 0, 0], "partial vec4 OOB");
    assert_eq!(out_hw[8], 0, "null descriptor write+read must return 0");
    assert!(out_hw[16..32].iter().all(|&w| w == 0xCAFE_BABE), "sentinel past 64-byte range untouched");
    eprintln!("PASS: SW and HW+RO outputs bit-for-bit identical (0 validation errors)");
}

/// Real GPU timing comparison (validation OFF, TimestampPool, alternating dispatches):
/// Compares SW explicit bounds vs HW robustBufferAccess2 vs HW robustBufferAccess2 + NonWritable RO alias
/// on a compute kernel performing 64 * 4 = 256 raw 32-bit buffer loads + 1 store per invocation across
/// 1024 workgroups (65,536 invocations = 16.77M loads / dispatch).
#[test]
#[ignore = "requires real Vulkan GPU with PSVI_ALLOW_REAL_GPU=1"]
fn gpu_timing_sw_vs_hw_bounds_and_ro() {
    let (ctx, _) = make_ctx(false);
    assert!(supports_hw_buffer_bounds(&ctx));

    // Build compute IR with a 64-iteration loop doing 4 buffer loads per iteration from slot 0 (RO)
    // and storing the accumulated result to slot 1 (RW).
    let mut ir = IrProgram::new(Stage::Compute, 0xe2, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    let b_ro = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 0, dwords: 4 },
        AccessFlags::READ,
        false,
        false,
    );
    let b_rw = ir.resources.get_or_insert_buffer(
        ResourceSource::UserData { start_sgpr: 4, dwords: 4 },
        AccessFlags::WRITE,
        false,
        false,
    );

    let bb_entry = ir.add_block();
    let bb_hdr = ir.add_block();
    let bb_body = ir.add_block();
    let bb_cont = ir.add_block();
    let bb_exit = ir.add_block();

    // Entry: gid = workgroup_id.x * 64 + local_id.x
    let wg = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::GetWorkgroupId(0));
    let lid = ir.emit(bb_entry, IrType::U32, Uniformity::Varying, IrOp::GetLocalInvocationId(0));
    let c64 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(64));
    let c256 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(256));
    let c0 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let c1 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
    let c2 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let c4 = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(4));
    let cmask = ir.emit(bb_entry, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0x3fff));
    let wbase = ir.emit(bb_entry, IrType::U32, Uniformity::Varying, IrOp::IMul(wg, c64));
    let gid = ir.emit(bb_entry, IrType::U32, Uniformity::Varying, IrOp::IAdd(wbase, lid));
    ir.blocks[bb_entry.0 as usize].terminator = IrTerminator::Branch(bb_hdr);

    // Loop header: i in 0..256, acc = sum
    let phi_i = ir.emit(bb_hdr, IrType::U32, Uniformity::Varying, IrOp::Phi { incoming: vec![(bb_entry, c0)] });
    let phi_acc = ir.emit(bb_hdr, IrType::U32, Uniformity::Varying, IrOp::Phi { incoming: vec![(bb_entry, c0)] });
    let cond = ir.emit(bb_hdr, IrType::Bool, Uniformity::Varying, IrOp::CmpLtU(phi_i, c256));
    ir.blocks[bb_hdr.0 as usize].is_loop_header = true;
    ir.blocks[bb_hdr.0 as usize].merge_bb = Some(bb_exit);
    ir.blocks[bb_hdr.0 as usize].continue_bb = Some(bb_cont);
    ir.blocks[bb_hdr.0 as usize].terminator = IrTerminator::CondBranch { cond, true_bb: bb_body, false_bb: bb_exit, merge_bb: None };

    // Body: load vec4 at ((gid + i * 4) & 0x3fff) * 4 bytes (LShr(_, 2) MUBUF form)
    let i4 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IMul(phi_i, c4));
    let idx0 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IAdd(gid, i4));
    let idx = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::BitAnd(idx0, cmask));
    let baddr = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::Shl(idx, c2));
    let dw = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::LShr(baddr, c2));
    let v4 = ir.emit(bb_body, IrType::Vec4U32, Uniformity::Varying, IrOp::BufferLoad { buffer: b_ro, dword_offset: dw, count: 4, unchecked_bounds: false });
    let e0 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 0 });
    let e1 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 1 });
    let e2 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 2 });
    let e3 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: v4, index: 3 });
    let s01 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IAdd(e0, e1));
    let s23 = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IAdd(e2, e3));
    let s = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IAdd(s01, s23));
    let next_acc = ir.emit(bb_body, IrType::U32, Uniformity::Varying, IrOp::IAdd(phi_acc, s));
    ir.blocks[bb_body.0 as usize].terminator = IrTerminator::Branch(bb_cont);

    // Continue block
    let next_i = ir.emit(bb_cont, IrType::U32, Uniformity::Varying, IrOp::IAdd(phi_i, c1));
    ir.blocks[bb_cont.0 as usize].terminator = IrTerminator::Branch(bb_hdr);

    // Wire loop back-edges into header phis
    if let IrOp::Phi { incoming } = &mut ir.blocks[bb_hdr.0 as usize].insts[0].op {
        incoming.push((bb_cont, next_i));
    }
    if let IrOp::Phi { incoming } = &mut ir.blocks[bb_hdr.0 as usize].insts[1].op {
        incoming.push((bb_cont, next_acc));
    }

    // Exit: store accumulated sum to slot 1[gid]
    let out_baddr = ir.emit(bb_exit, IrType::U32, Uniformity::Varying, IrOp::Shl(gid, c2));
    let out_dw = ir.emit(bb_exit, IrType::U32, Uniformity::Varying, IrOp::LShr(out_baddr, c2));
    ir.emit(bb_exit, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: b_rw, dword_offset: out_dw, values: vec![phi_acc] });

    let m_sw = emit_spirv(&ir, &HostProfile { robust_buffer_access: false, read_only_buffers: false, ..HostProfile::default() }).unwrap();
    let m_hw = emit_spirv(&ir, &HostProfile { robust_buffer_access: true, read_only_buffers: false, ..HostProfile::default() }).unwrap();
    let m_hw_ro = emit_spirv(&ir, &HostProfile { robust_buffer_access: true, read_only_buffers: true, ..HostProfile::default() }).unwrap();

    let set_layout = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "hwbounds.bench.set0",
            SetLayoutKind::Normal,
            &[BindingDesc::new(KIND_BUFFERS, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::COMPUTE).count(2)],
        )
        .unwrap(),
    );
    let push_range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 128 }];
    let layout = Arc::new(Layout::with_sets(&ctx, "hwbounds.bench.layout", &[Arc::clone(&set_layout)], &push_range).unwrap());

    let p_sw = make_pipeline(&ctx, &layout, "bench.sw", &m_sw.spirv);
    let p_hw = make_pipeline(&ctx, &layout, "bench.hw", &m_hw.spirv);
    let p_hw_ro = make_pipeline(&ctx, &layout, "bench.hw_ro", &m_hw_ro.spirv);

    let in_bytes: u64 = 65536; // 16384 dwords (exact fit for mask 0x3fff; indices 0x3ffd..0x3fff partially OOB on vec4!)
    let out_bytes: u64 = 4096 * 64 * 4; // 262144 dwords
    let mut b_in = Buffer::new(&ctx, &BufferDesc { name: "bench.in", size: in_bytes, usage: vk::BufferUsageFlags::STORAGE_BUFFER, class: MemoryClass::Upload }).unwrap();
    let data: Vec<u32> = (0..(in_bytes / 4) as u32).map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a_a5a5).collect();
    b_in.write(0, &words_to_bytes(&data)).unwrap();
    let b_out = Buffer::new(&ctx, &BufferDesc { name: "bench.out", size: out_bytes, usage: vk::BufferUsageFlags::STORAGE_BUFFER, class: MemoryClass::Upload }).unwrap();

    let dpool = DescriptorPool::new(
        &ctx,
        "bench.dpool",
        2,
        &[vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4,
        }],
        false,
    )
    .unwrap();
    let ds = dpool.allocate(&set_layout, None).unwrap();
    let infos = [
        vk::DescriptorBufferInfo { buffer: b_in.raw(), offset: 0, range: in_bytes },
        vk::DescriptorBufferInfo { buffer: b_out.raw(), offset: 0, range: out_bytes },
    ];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(ds.raw())
        .dst_binding(KIND_BUFFERS)
        .dst_array_element(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&infos);
    // SAFETY: descriptor set and buffers live for the duration of the test.
    unsafe { ctx.raw_device().update_descriptor_sets(&[write], &[]) };

    let mut push = vec![0u32; 32];
    let ps = m_sw.push_data_start_dword as usize;
    let mo = m_sw.memory_offset_dword as usize;
    push[ps + mo] = 0;
    push[ps + mo + 1] = in_bytes as u32;
    push[ps + mo + 2] = out_bytes as u32;

    let mut pool = CommandPool::new(&ctx, "bench.pool").unwrap();
    let ts = TimestampPool::new(&ctx, "bench.ts", 2).unwrap();

    let dispatch = |pool: &mut CommandPool, p: &ComputePipeline| -> f64 {
        ts.reset(0, 2).unwrap();
        let mut rec = pool.begin_primary().unwrap();
        rec.bind_compute(p);
        rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, &layout, 0, &[&ds], &[]).unwrap();
        rec.push_constants(&layout, 0, &words_to_bytes(&push)).unwrap();
        rec.write_timestamp(&ts, 0, vk::PipelineStageFlags2::TOP_OF_PIPE).unwrap();
        rec.dispatch(4096, 1, 1).unwrap();
        rec.write_timestamp(&ts, 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE).unwrap();
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = rec.finish().unwrap();
        let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
        ctx.queue().wait(v, Some(TIMEOUT)).unwrap();
        ts.region(0).unwrap().expect("timestamp").nanoseconds / 1000.0
    };

    // Warm-up + verify bit-for-bit identical output
    dispatch(&mut pool, &p_sw);
    let r_sw = b_out.read(0, out_bytes).unwrap();
    dispatch(&mut pool, &p_hw);
    let r_hw = b_out.read(0, out_bytes).unwrap();
    dispatch(&mut pool, &p_hw_ro);
    let r_hw_ro = b_out.read(0, out_bytes).unwrap();
    assert_eq!(r_sw, r_hw, "SW vs HW output mismatch");
    assert_eq!(r_sw, r_hw_ro, "SW vs HW+RO output mismatch");

    let (mut t_sw, mut t_hw, mut t_hw_ro) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..21 {
        t_sw.push(dispatch(&mut pool, &p_sw));
        t_hw.push(dispatch(&mut pool, &p_hw));
        t_hw_ro.push(dispatch(&mut pool, &p_hw_ro));
    }
    let median = |v: &mut [f64]| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let msw = median(&mut t_sw);
    let mhw = median(&mut t_hw);
    let mro = median(&mut t_hw_ro);
    let sw_words = m_sw.spirv.len();
    let hw_words = m_hw.spirv.len();
    let ro_words = m_hw_ro.spirv.len();
    eprintln!(
        "TIMING (median of 21, 4096x64 invocs x 256x4 loads): SW={msw:.2} us ({sw_words} spv words), HW={mhw:.2} us ({hw_words} spv words, {:.2}x), HW+RO={mro:.2} us ({ro_words} spv words, {:.2}x)",
        msw / mhw,
        msw / mro,
    );
}
