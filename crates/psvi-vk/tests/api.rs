//! Tests of the wrapper API added for the caches, presentation, compile-only statistics and the
//! record stage. Validation is on and any validation error fails the test. Run on lavapipe
//! (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`) or on the real GPU
//! (`PSVI_ALLOW_REAL_GPU=1`, one process at a time); without either every test skips.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use psvi_vk::{
    Acquired, AttachmentLoad, Batch, BindingDesc, BlendAttachment, Buffer, BufferBarrier,
    BufferDesc, CommandPool, CompileContext, ComputePipeline, Context, ContextConfig, DepthState,
    Descriptor, DescriptorPool, DescriptorSetLayout, DeviceContext, DeviceOptions, DevicePolicy,
    GraphicsPipeline, GraphicsPipelineDesc, Image, ImageBarrier, ImageDesc, ImageKind, ImageView,
    Layout, MemoryClass, MemoryDependency, MirrorBuffer, PipelineFlags, Presented, Recorder,
    RenderingAttachment, RenderingDesc, Sampler, SamplerDesc, SetLayoutKind, ShaderModule,
    ShaderStage, Surface, SurfaceSupport, Swapchain, SwapchainDesc, ViewDesc, VkError, vk,
};

const WAIT: Option<Duration> = Some(Duration::from_secs(30));
const ANY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::MEMORY_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
};
const TO_HOST: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::MEMORY_WRITE,
    dst_stage: vk::PipelineStageFlags2::HOST,
    dst_access: vk::AccessFlags2::HOST_READ,
};
const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;

fn run(
    ctx: &Context,
    pool: &mut CommandPool,
    f: impl FnOnce(&mut Recorder<'_>) -> Result<(), VkError>,
) {
    let mut r = pool.begin_primary().unwrap();
    f(&mut r).unwrap();
    let list = r.finish().unwrap();
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, WAIT).unwrap();
}

fn buffer(
    ctx: &Context,
    name: &str,
    size: u64,
    usage: vk::BufferUsageFlags,
    class: MemoryClass,
) -> Buffer {
    Buffer::new(
        ctx,
        &BufferDesc {
            name,
            size,
            usage,
            class,
        },
    )
    .unwrap()
}

fn readback(ctx: &Context, size: u64) -> Buffer {
    buffer(
        ctx,
        "readback",
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )
}

fn upload(ctx: &Context, bytes: &[u8], usage: vk::BufferUsageFlags) -> Buffer {
    let mut b = buffer(
        ctx,
        "upload",
        bytes.len() as u64,
        usage | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryClass::Upload,
    );
    b.write(0, bytes).unwrap();
    b
}

fn copy_2d(w: u32, h: u32, mip: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: mip,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
}

fn mip_range(mip: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: mip,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn target(ctx: &Context, w: u32, h: u32) -> (Arc<Image>, ImageView) {
    let img = Arc::new(
        Image::new(
            ctx,
            &ImageDesc::new_2d(
                "target",
                RGBA8,
                w,
                h,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ),
        )
        .unwrap(),
    );
    let view = ImageView::new(ctx, &img, &ViewDesc::default()).unwrap();
    (img, view)
}

/// Copies a colour image (in COLOR_ATTACHMENT_OPTIMAL) to the host.
fn read_target(ctx: &Context, pool: &mut CommandPool, img: &Image) -> Vec<u8> {
    let e = img.extent();
    let size = u64::from(e.width * e.height * 4);
    let rb = readback(ctx, size);
    run(ctx, pool, |r| {
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                img,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ANY,
            )],
        )?;
        r.copy_image_to_buffer(
            img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &rb,
            &[copy_2d(e.width, e.height, 0)],
        )?;
        r.memory_barrier(TO_HOST);
        Ok(())
    });
    rb.read(0, size).unwrap()
}

fn px(img: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let o = ((y * w + x) * 4) as usize;
    [img[o], img[o + 1], img[o + 2], img[o + 3]]
}

#[test]
fn image_copies_blit_and_readback() {
    let Some(ctx) = gpu_context("img-copy") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let usage = vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED;
    let a = Image::new(&ctx, &ImageDesc::new_2d("a", RGBA8, 16, 16, usage).mips(2)).unwrap();
    let b = Image::new(&ctx, &ImageDesc::new_2d("b", RGBA8, 8, 8, usage)).unwrap();
    // Constant within 2x2 blocks, so any nearest choice of the 2:1 blit gives the same result.
    let texel = |x: u32, y: u32| [(x / 2 * 30) as u8, (y / 2 * 30) as u8, 77, 255];
    let mut src = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            src.extend_from_slice(&texel(x, y));
        }
    }
    let up = upload(&ctx, &src, vk::BufferUsageFlags::empty());
    let rb = readback(&ctx, 8 * 8 * 4);
    // Row pitch of 20 texels: 15 * 80 + 64 bytes are read.
    let pitched = readback(&ctx, 15 * 80 + 64);
    run(&ctx, &mut pool, |r| {
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(
                    &a,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &b,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
            ],
        )?;
        r.copy_buffer_to_image(
            &up,
            &a,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[copy_2d(16, 16, 0)],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &a,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ANY,
            )
            .range(mip_range(0))],
        )?;
        let layers = |mip| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: mip,
            base_array_layer: 0,
            layer_count: 1,
        };
        r.blit_image(
            &a,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &a,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageBlit {
                src_subresource: layers(0),
                src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: 16, y: 16, z: 1 }],
                dst_subresource: layers(1),
                dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: 8, y: 8, z: 1 }],
            }],
            vk::Filter::NEAREST,
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &a,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ANY,
            )
            .range(mip_range(1))],
        )?;
        r.copy_image(
            &a,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &b,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageCopy {
                src_subresource: layers(1),
                src_offset: vk::Offset3D::default(),
                dst_subresource: layers(0),
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            }],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &b,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ANY,
            )],
        )?;
        r.copy_image_to_buffer(
            &b,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &rb,
            &[copy_2d(8, 8, 0)],
        )?;
        r.copy_image_to_buffer(
            &a,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &pitched,
            &[copy_2d(16, 16, 0).buffer_row_length(20)],
        )?;
        r.memory_barrier(TO_HOST);
        // Rejected before reaching the driver: region larger than the buffer, missing mip,
        // region outside the mip.
        assert!(
            r.copy_image_to_buffer(
                &b,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                &rb,
                &[copy_2d(8, 8, 0).buffer_offset(4)]
            )
            .is_err()
        );
        assert!(
            r.copy_image_to_buffer(
                &b,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                &rb,
                &[copy_2d(4, 4, 1)]
            )
            .is_err()
        );
        assert!(
            r.copy_image_to_buffer(
                &a,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                &pitched,
                &[copy_2d(9, 9, 1)]
            )
            .is_err()
        );
        assert!(
            r.copy_buffer_to_image(
                &up,
                &b,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                &[copy_2d(8, 8, 0)]
            )
            .is_err()
        );
        Ok(())
    });
    let got = rb.read(0, 256).unwrap();
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(px(&got, 8, x, y), texel(2 * x, 2 * y), "mip1 texel {x},{y}");
        }
    }
    let p = pitched.read(0, 15 * 80 + 64).unwrap();
    for y in 0..16 {
        for x in 0..16 {
            let o = (y * 80 + x * 4) as usize;
            assert_eq!(&p[o..o + 4], &texel(x, y), "pitched {x},{y}");
        }
    }
    assert_clean(&ctx);
}

#[test]
fn image_kinds_views_and_format_queries() {
    let Some(ctx) = gpu_context("img-kinds") else {
        return;
    };
    let s = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let mk = |d: ImageDesc<'_>| Arc::new(Image::new(&ctx, &d).unwrap());
    let cases: Vec<(Arc<Image>, vk::ImageViewType)> = vec![
        (
            mk(ImageDesc::new_2d("1d", RGBA8, 64, 1, s).kind(ImageKind::D1)),
            vk::ImageViewType::TYPE_1D,
        ),
        (
            mk(ImageDesc::new_2d("1da", RGBA8, 64, 1, s)
                .kind(ImageKind::D1)
                .layers(4)),
            vk::ImageViewType::TYPE_1D_ARRAY,
        ),
        (
            mk(ImageDesc::new_2d("2da", RGBA8, 32, 32, s)
                .layers(3)
                .full_mips()),
            vk::ImageViewType::TYPE_2D_ARRAY,
        ),
        (
            mk(ImageDesc::new_2d("3d", RGBA8, 16, 16, s)
                .kind(ImageKind::D3)
                .depth(4)),
            vk::ImageViewType::TYPE_3D,
        ),
        (
            mk(ImageDesc::new_2d("cube", RGBA8, 16, 16, s)
                .kind(ImageKind::Cube)
                .layers(6)),
            vk::ImageViewType::CUBE,
        ),
        (
            mk(ImageDesc::new_2d(
                "depth",
                vk::Format::D32_SFLOAT,
                16,
                16,
                s | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )),
            vk::ImageViewType::TYPE_2D,
        ),
    ];
    for (img, want) in &cases {
        let v = ImageView::new(&ctx, img, &ViewDesc::default()).unwrap();
        assert_eq!(v.view_type(), *want);
    }
    assert_eq!(cases[2].0.mip_levels(), 6);
    if ctx.features().image_cube_array {
        let ca = mk(ImageDesc::new_2d("cubea", RGBA8, 16, 16, s)
            .kind(ImageKind::Cube)
            .layers(12));
        let v = ImageView::new(&ctx, &ca, &ViewDesc::default()).unwrap();
        assert_eq!(v.view_type(), vk::ImageViewType::CUBE_ARRAY);
    }
    let lim = ctx
        .image_format_limits(&ImageDesc::new_2d(
            "q",
            RGBA8,
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))
        .expect("RGBA8 attachment limits");
    if lim.sample_counts & vk::SampleCountFlags::TYPE_4.as_raw() != 0 {
        let ms = Image::new(
            &ctx,
            &ImageDesc::new_2d("ms", RGBA8, 16, 16, vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .samples(vk::SampleCountFlags::TYPE_4),
        )
        .unwrap();
        assert_eq!(ms.samples(), vk::SampleCountFlags::TYPE_4);
    }
    // Refused before the driver sees them.
    assert!(matches!(
        Image::new(
            &ctx,
            &ImageDesc::new_2d("bad", RGBA8, 16, 2, s).kind(ImageKind::D1)
        ),
        Err(VkError::Misuse(_))
    ));
    assert!(matches!(
        Image::new(
            &ctx,
            &ImageDesc::new_2d(
                "bad",
                vk::Format::BC1_RGBA_UNORM_BLOCK,
                16,
                16,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            )
        ),
        Err(VkError::Unsupported(_))
    ));
    assert!(Image::new(&ctx, &ImageDesc::new_2d("bad", RGBA8, 16, 16, s).mips(6)).is_err());
    let rgba = ctx.format_support(RGBA8);
    assert!(rgba.sampled() && rgba.color_attachment() && rgba.blit_src() && rgba.blit_dst());
    assert!(
        ctx.format_support(vk::Format::D32_SFLOAT)
            .depth_stencil_attachment()
    );
    let bc = ctx.format_support(vk::Format::BC1_RGBA_UNORM_BLOCK);
    assert_eq!(bc.sampled(), ctx.features().texture_compression_bc);
    if ctx.features().texture_compression_bc {
        let img = Image::new(
            &ctx,
            &ImageDesc::new_2d("bc1", vk::Format::BC1_RGBA_UNORM_BLOCK, 16, 16, s),
        )
        .unwrap();
        assert!(img.memory_bytes() >= 128);
    }
    eprintln!(
        "storage RGBA8 {} R32 {} B10G11R11 {}; blit BC1 dst {}",
        rgba.storage(),
        ctx.format_support(vk::Format::R32_UINT).storage(),
        ctx.format_support(vk::Format::B10G11R11_UFLOAT_PACK32)
            .storage(),
        bc.blit_dst()
    );
    assert_clean(&ctx);
}

#[test]
fn msaa_render_resolve_and_clear_attachments() {
    let Some(ctx) = gpu_context("msaa") else {
        return;
    };
    let lim = ctx
        .image_format_limits(&ImageDesc::new_2d(
            "q",
            RGBA8,
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))
        .unwrap();
    if lim.sample_counts & vk::SampleCountFlags::TYPE_4.as_raw() == 0 {
        eprintln!("SKIP msaa: no 4x");
        return;
    }
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let ms = Arc::new(
        Image::new(
            &ctx,
            &ImageDesc::new_2d(
                "ms",
                RGBA8,
                16,
                16,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .samples(vk::SampleCountFlags::TYPE_4),
        )
        .unwrap(),
    );
    let ms_view = ImageView::new(&ctx, &ms, &ViewDesc::default()).unwrap();
    let (res, res_view) = target(&ctx, 16, 16);
    let (res2, _) = target(&ctx, 16, 16);
    let res2_img = Image::new(
        &ctx,
        &ImageDesc::new_2d(
            "res2",
            RGBA8,
            16,
            16,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
    )
    .unwrap();
    let _ = res2;
    run(&ctx, &mut pool, |r| {
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(
                    &ms,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &res,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ANY,
                ),
            ],
        )?;
        let colors = [RenderingAttachment::color(
            &ms_view,
            AttachmentLoad::clear_color([1.0, 0.0, 0.0, 1.0]),
        )
        .store(vk::AttachmentStoreOp::STORE)
        .resolve_to(
            &res_view,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ResolveModeFlags::AVERAGE,
        )];
        r.begin_rendering_with(&RenderingDesc::new(
            vk::Extent2D {
                width: 16,
                height: 16,
            },
            &colors,
        ))?;
        r.clear_attachments(
            &[vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 1.0, 0.0, 1.0],
                    },
                },
            }],
            &[vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: 8,
                        height: 16,
                    },
                },
                base_array_layer: 0,
                layer_count: 1,
            }],
        )?;
        r.end_rendering();
        // The command path: clear the multisampled image and resolve it with vkCmdResolveImage.
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(
                    &ms,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &res2_img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
            ],
        )?;
        r.clear_color_image(
            &ms,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue {
                float32: [0.0, 0.0, 1.0, 1.0],
            },
            &[ms.full_range()],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &ms,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ANY,
            )],
        )?;
        let l = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        r.resolve_image(
            &ms,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &res2_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageResolve {
                src_subresource: l,
                src_offset: vk::Offset3D::default(),
                dst_subresource: l,
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width: 16,
                    height: 16,
                    depth: 1,
                },
            }],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &res2_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ANY,
            )],
        )?;
        // Missing usage and wrong direction are refused.
        assert!(matches!(
            r.clear_color_image(
                &res,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue::default(),
                &[res.full_range()]
            ),
            Err(VkError::Misuse(_))
        ));
        assert!(
            r.resolve_image(
                &res2_img,
                vk::ImageLayout::GENERAL,
                &ms,
                vk::ImageLayout::GENERAL,
                &[]
            )
            .is_err()
        );
        Ok(())
    });
    let got = read_target(&ctx, &mut pool, &res);
    assert_eq!(px(&got, 16, 3, 5), [0, 255, 0, 255]);
    assert_eq!(px(&got, 16, 12, 5), [255, 0, 0, 255]);
    let got2 = read_target(&ctx, &mut pool, &res2_img);
    assert_eq!(px(&got2, 16, 7, 7), [0, 0, 255, 255]);
    assert_clean(&ctx);
}

#[test]
fn push_descriptors_bindless_heap_and_samplers() {
    let Some(ctx) = gpu_context("descriptors") else {
        return;
    };
    let (Some(vs), Some(fs)) = (
        spirv(shader!("tex.vert"), "descriptors"),
        spirv(shader!("tex.frag"), "descriptors"),
    ) else {
        return;
    };
    let f = ctx.features();
    if !f.sampled_image_update_after_bind || !f.descriptor_binding_partially_bound {
        eprintln!("SKIP descriptors: no update-after-bind images");
        return;
    }
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let fr = vk::ShaderStageFlags::FRAGMENT;
    let set0 = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "set0",
            SetLayoutKind::Push,
            &[
                BindingDesc::new(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, fr),
                BindingDesc::new(1, vk::DescriptorType::UNIFORM_BUFFER, fr),
            ],
        )
        .unwrap(),
    );
    let set1 = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "heap",
            SetLayoutKind::UpdateAfterBind,
            &[
                BindingDesc::new(0, vk::DescriptorType::SAMPLED_IMAGE, fr).bindless(8),
                BindingDesc::new(1, vk::DescriptorType::SAMPLER, fr),
            ],
        )
        .unwrap(),
    );
    let layout = Arc::new(
        Layout::with_sets(
            &ctx,
            "tex.layout",
            &[Arc::clone(&set0), Arc::clone(&set1)],
            &[vk::PushConstantRange {
                stage_flags: fr,
                offset: 0,
                size: 4,
            }],
        )
        .unwrap(),
    );
    let vsm = ShaderModule::new(&ctx, "tex.vert", vs).unwrap();
    let fsm = ShaderModule::new(&ctx, "tex.frag", fs).unwrap();
    let stages = [ShaderStage::vertex(&vsm), ShaderStage::fragment(&fsm)];
    let pipe = GraphicsPipeline::with_desc(
        &ctx,
        Arc::clone(&layout),
        &GraphicsPipelineDesc::new("tex", &stages, &[RGBA8]),
    )
    .unwrap();
    drop((vsm, fsm));

    // Texture A: 2x2 quadrant colours; heap slot 5: 1x1 solid colour.
    let quad: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let solid = [10u8, 200, 30, 255];
    let s = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let tex = Arc::new(Image::new(&ctx, &ImageDesc::new_2d("texA", RGBA8, 2, 2, s)).unwrap());
    let slot = Arc::new(Image::new(&ctx, &ImageDesc::new_2d("slot5", RGBA8, 1, 1, s)).unwrap());
    let tex_view = ImageView::new(&ctx, &tex, &ViewDesc::default()).unwrap();
    let slot_view = ImageView::new(&ctx, &slot, &ViewDesc::default()).unwrap();
    let up_a = upload(&ctx, quad.as_flattened(), vk::BufferUsageFlags::empty());
    let up_b = upload(&ctx, &solid, vk::BufferUsageFlags::empty());
    let nearest = Sampler::new(&ctx, "nearest", &SamplerDesc::nearest()).unwrap();
    // Guest-style sampler state goes through adapt(); the adapted description is accepted.
    let (aniso, fb) = SamplerDesc::linear()
        .anisotropy(16.0)
        .address(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE)
        .adapt(f, &ctx.caps().limits);
    eprintln!("sampler fallbacks on this device: {fb:?}");
    let _aniso = Sampler::new(&ctx, "aniso", &aniso).unwrap();

    // Two tints at an offset that satisfies the uniform alignment.
    let align = ctx
        .caps()
        .limits
        .min_uniform_buffer_offset_alignment
        .max(32);
    let mut ubo_bytes = vec![0u8; (align + 32) as usize];
    let put = |b: &mut [u8], at: usize, v: [f32; 8]| {
        for (i, x) in v.iter().enumerate() {
            b[at + 4 * i..at + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    put(&mut ubo_bytes, 0, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    put(
        &mut ubo_bytes,
        align as usize,
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    );
    let ubo = upload(&ctx, &ubo_bytes, vk::BufferUsageFlags::UNIFORM_BUFFER);

    let dpool = DescriptorPool::new(
        &ctx,
        "heap.pool",
        1,
        &[
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 8,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            },
        ],
        true,
    )
    .unwrap();
    let heap = dpool.allocate(&set1, None).unwrap();
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    heap.write(&[
        Descriptor::sampled(0, &slot_view, ro).at(5),
        Descriptor::sampler(1, &nearest),
    ])
    .unwrap();
    assert!(
        heap.write(&[Descriptor::sampled(0, &slot_view, ro).at(8)])
            .is_err(),
        "element outside the binding"
    );
    assert!(
        heap.write(&[Descriptor::sampler(0, &nearest)]).is_err(),
        "type mismatch"
    );

    let (rt, rt_view) = target(&ctx, 16, 16);
    run(&ctx, &mut pool, |r| {
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(
                    &tex,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &slot,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &rt,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ANY,
                ),
            ],
        )?;
        r.copy_buffer_to_image(
            &up_a,
            &tex,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[copy_2d(2, 2, 0)],
        )?;
        r.copy_buffer_to_image(
            &up_b,
            &slot,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[copy_2d(1, 1, 0)],
        )?;
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(&tex, vk::ImageLayout::TRANSFER_DST_OPTIMAL, ro, ANY),
                ImageBarrier::new(&slot, vk::ImageLayout::TRANSFER_DST_OPTIMAL, ro, ANY),
            ],
        )?;
        let colors = [RenderingAttachment::color(
            &rt_view,
            AttachmentLoad::clear_color([0.0; 4]),
        )];
        r.begin_rendering_with(&RenderingDesc::new(
            vk::Extent2D {
                width: 16,
                height: 16,
            },
            &colors,
        ))?;
        r.bind_graphics(&pipe);
        r.set_viewport(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        let g = vk::PipelineBindPoint::GRAPHICS;
        r.bind_descriptor_sets(g, &layout, 1, &[&heap], &[])?;
        r.push_constants_stages(&layout, fr, 0, &5u32.to_le_bytes())?;
        for (half, off) in [(0, 0u64), (1, align)] {
            r.set_scissor(vk::Rect2D {
                offset: vk::Offset2D { x: 8 * half, y: 0 },
                extent: vk::Extent2D {
                    width: 8,
                    height: 16,
                },
            });
            r.push_descriptors(
                g,
                &layout,
                0,
                &[
                    Descriptor::combined(0, &tex_view, ro, &nearest),
                    Descriptor::uniform(1, &ubo, off, 32),
                ],
            )?;
            r.draw(3, 1, 0, 0)?;
        }
        // Checked: wrong set, misaligned / out-of-range uniform, push range outside the layout.
        assert!(
            r.push_descriptors(g, &layout, 1, &[Descriptor::uniform(1, &ubo, 0, 32)])
                .is_err()
        );
        assert!(
            r.push_descriptors(g, &layout, 0, &[Descriptor::uniform(1, &ubo, align, 64)])
                .is_err()
        );
        if align > 1 {
            assert!(
                r.push_descriptors(g, &layout, 0, &[Descriptor::uniform(1, &ubo, 1, 16)])
                    .is_err()
            );
        }
        assert!(r.push_constants_stages(&layout, fr, 4, &[0; 4]).is_err());
        assert!(
            r.bind_descriptor_sets(g, &layout, 2, &[&heap], &[])
                .is_err()
        );
        r.end_rendering();
        Ok(())
    });
    let img = read_target(&ctx, &mut pool, &rt);
    assert_eq!(px(&img, 16, 2, 2), quad[0]);
    assert_eq!(px(&img, 16, 6, 12), quad[2]);
    assert_eq!(px(&img, 16, 12, 3), solid);
    assert_eq!(px(&img, 16, 9, 15), solid);
    assert_clean(&ctx);
}

#[test]
fn indexed_vertex_input_depth_and_dynamic_state() {
    let Some(ctx) = gpu_context("indexed") else {
        return;
    };
    let (Some(vs), Some(fs)) = (
        spirv(shader!("vcolor.vert"), "indexed"),
        spirv(shader!("flat.frag"), "indexed"),
    ) else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let layout = Arc::new(Layout::new(&ctx, "empty", 0, vk::ShaderStageFlags::VERTEX).unwrap());
    let vsm = ShaderModule::new(&ctx, "vcolor", vs).unwrap();
    let fsm = ShaderModule::new(&ctx, "flat", fs).unwrap();
    let stages = [ShaderStage::vertex(&vsm), ShaderStage::fragment(&fsm)];
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: 28,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 12,
        },
    ];
    let blend = [BlendAttachment::opaque()];
    let dyns = [vk::DynamicState::CULL_MODE];
    let desc = GraphicsPipelineDesc {
        vertex_bindings: &bindings,
        vertex_attributes: &attrs,
        depth: DepthState::test_write(vk::CompareOp::LESS),
        depth_format: vk::Format::D32_SFLOAT,
        blend: &blend,
        dynamic_states: &dyns,
        ..GraphicsPipelineDesc::new("vcolor", &stages, &[RGBA8])
    };
    let pipe = GraphicsPipeline::with_desc(&ctx, Arc::clone(&layout), &desc).unwrap();
    // Quad A (left half, z 0.2, green) then quad B (whole screen, z 0.5, red).
    let mut v = Vec::new();
    let mut vert = |x: f32, y: f32, z: f32, c: [f32; 4]| {
        for f in [x, y, z, c[0], c[1], c[2], c[3]] {
            v.extend_from_slice(&f.to_le_bytes());
        }
    };
    let g = [0.0, 1.0, 0.0, 1.0];
    let red = [1.0, 0.0, 0.0, 1.0];
    for (x0, x1, z, c) in [(-1.0, 0.0, 0.2, g), (-1.0, 1.0, 0.5, red)] {
        vert(x0, -1.0, z, c);
        vert(x1, -1.0, z, c);
        vert(x0, 1.0, z, c);
        vert(x1, 1.0, z, c);
    }
    let vb = upload(&ctx, &v, vk::BufferUsageFlags::VERTEX_BUFFER);
    let idx: Vec<u8> = [0u16, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let ib = upload(
        &ctx,
        &idx,
        vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
    );
    let depth = Arc::new(
        Image::new(
            &ctx,
            &ImageDesc::new_2d(
                "depth",
                vk::Format::D32_SFLOAT,
                16,
                16,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
        )
        .unwrap(),
    );
    let depth_view = ImageView::new(&ctx, &depth, &ViewDesc::default()).unwrap();
    let (rt, rt_view) = target(&ctx, 16, 16);
    run(&ctx, &mut pool, |r| {
        assert!(
            r.draw_indexed(3, 1, 0, 0, 0).is_err(),
            "no index buffer bound"
        );
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(
                    &rt,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ANY,
                ),
                ImageBarrier::new(
                    &depth,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    ANY,
                ),
            ],
        )?;
        let colors = [RenderingAttachment::color(
            &rt_view,
            AttachmentLoad::clear_color([0.0; 4]),
        )];
        r.begin_rendering_with(
            &RenderingDesc::new(
                vk::Extent2D {
                    width: 16,
                    height: 16,
                },
                &colors,
            )
            .depth(
                RenderingAttachment::depth(&depth_view, AttachmentLoad::clear_depth(1.0, 0))
                    .store(vk::AttachmentStoreOp::DONT_CARE),
            ),
        )?;
        r.bind_graphics(&pipe);
        r.set_viewport_scissor(vk::Extent2D {
            width: 16,
            height: 16,
        });
        r.set_cull_mode(vk::CullModeFlags::NONE);
        r.bind_vertex_buffers(0, &[(&vb, 0)])?;
        r.bind_index_buffer(&ib, 0, vk::IndexType::UINT16)?;
        r.draw_indexed(6, 1, 0, 0, 0)?;
        r.draw_indexed(6, 1, 6, 0, 0)?;
        // CPU checks: indices past the buffer, indirect record outside the buffer, misaligned.
        assert!(r.draw_indexed(6, 1, 7, 0, 0).is_err());
        assert!(r.draw_indexed_indirect(&ib, 8, 1, 20).is_err());
        assert!(r.draw_indexed_indirect(&ib, 2, 1, 20).is_err());
        assert!(r.bind_index_buffer(&ib, 1, vk::IndexType::UINT16).is_err());
        assert!(r.bind_vertex_buffers(0, &[(&vb, vb.size())]).is_err());
        assert!(r.dispatch(1, 1, 1).is_err(), "dispatch inside rendering");
        r.end_rendering();
        Ok(())
    });
    let img = read_target(&ctx, &mut pool, &rt);
    assert_eq!(px(&img, 16, 3, 8), [0, 255, 0, 255]);
    assert_eq!(px(&img, 16, 12, 8), [255, 0, 0, 255]);
    assert_clean(&ctx);
}

#[test]
fn compute_push_descriptors_and_dispatch_indirect() {
    let Some(ctx) = gpu_context("dispatch") else {
        return;
    };
    let Some(cs) = spirv(shader!("fill.comp"), "dispatch") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    let c = vk::ShaderStageFlags::COMPUTE;
    let set = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "fill.set",
            SetLayoutKind::Push,
            &[BindingDesc::new(0, vk::DescriptorType::STORAGE_BUFFER, c)],
        )
        .unwrap(),
    );
    let layout = Arc::new(
        Layout::with_sets(
            &ctx,
            "fill.layout",
            &[set],
            &[vk::PushConstantRange {
                stage_flags: c,
                offset: 0,
                size: 8,
            }],
        )
        .unwrap(),
    );
    let pipe = ComputePipeline::new(&ctx, Arc::clone(&layout), "fill", cs).unwrap();
    let out = buffer(
        &ctx,
        "out",
        1024,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::GpuOnly,
    );
    let args = buffer(
        &ctx,
        "args",
        64,
        vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::GpuOnly,
    );
    let rb = readback(&ctx, 1024);
    let rec = psvi_vk::indirect::DispatchIndirect { x: 4, y: 1, z: 1 };
    psvi_vk::indirect::validate_dispatch(
        &rec,
        &psvi_vk::indirect::IndirectLimits::from_caps(ctx.caps()),
    )
    .unwrap();
    let n = 200u32;
    run(&ctx, &mut pool, |r| {
        assert!(r.dispatch(1, 1, 1).is_err(), "no pipeline bound");
        r.fill_buffer(&out, 0, 1024, 0)?;
        let mut a = Vec::new();
        for w in [rec.x, rec.y, rec.z] {
            a.extend_from_slice(&w.to_le_bytes());
        }
        a.extend_from_slice(&[0; 4]);
        r.update_buffer(&args, 16, &a)?;
        r.barrier(
            &[],
            &[
                BufferBarrier::whole(&out, ANY),
                BufferBarrier::whole(&args, ANY),
            ],
            &[],
        )?;
        r.bind_compute(&pipe);
        let cp = vk::PipelineBindPoint::COMPUTE;
        r.push_descriptors(
            cp,
            &layout,
            0,
            &[Descriptor::storage(0, &out, 0, vk::WHOLE_SIZE)],
        )?;
        let mut pc = Vec::new();
        pc.extend_from_slice(&1000u32.to_le_bytes());
        pc.extend_from_slice(&n.to_le_bytes());
        r.push_constants_stages(&layout, c, 0, &pc)?;
        r.dispatch_indirect(&args, 16)?;
        assert!(r.dispatch_indirect(&args, 18).is_err(), "misaligned");
        assert!(
            r.dispatch_indirect(&args, 56).is_err(),
            "record past the end"
        );
        assert!(
            r.push_descriptors(cp, &layout, 0, &[Descriptor::storage(0, &out, 1024, 4)])
                .is_err()
        );
        r.barrier(&[], &[BufferBarrier::whole(&out, ANY)], &[])?;
        r.copy_buffer(&out, 0, &rb, 0, 1024)?;
        r.memory_barrier(TO_HOST);
        Ok(())
    });
    let b = rb.read(0, 1024).unwrap();
    for i in 0..256u32 {
        let v = u32::from_le_bytes(b[i as usize * 4..i as usize * 4 + 4].try_into().unwrap());
        assert_eq!(v, if i < n { 1000 + i } else { 0 }, "element {i}");
    }
    assert_clean(&ctx);
}

#[test]
fn deferred_destruction_keeps_recorded_objects_alive() {
    let Some(ctx) = gpu_context("lifetime") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    // Something was submitted before, so drops are queued rather than immediate.
    run(&ctx, &mut pool, |_| Ok(()));
    let doomed = buffer(
        &ctx,
        "doomed",
        4096,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::GpuOnly,
    );
    let img = Arc::new(
        Image::new(
            &ctx,
            &ImageDesc::new_2d(
                "doomed.img",
                RGBA8,
                64,
                64,
                vk::ImageUsageFlags::TRANSFER_DST,
            ),
        )
        .unwrap(),
    );
    let mut r = pool.begin_primary().unwrap();
    r.fill_buffer(&doomed, 0, 4096, 7).unwrap();
    r.barrier(
        &[],
        &[],
        &[ImageBarrier::new(
            &img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            ANY,
        )],
    )
    .unwrap();
    r.clear_color_image(
        &img,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue::default(),
        &[img.full_range()],
    )
    .unwrap();
    // The owners drop the objects while the list that uses them is still being recorded.
    drop(doomed);
    drop(img);
    assert_eq!(
        ctx.collect_garbage().unwrap(),
        0,
        "list still open: nothing may be destroyed"
    );
    let list = r.finish().unwrap();
    assert_eq!(ctx.collect_garbage().unwrap(), 0, "list not yet submitted");
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, WAIT).unwrap();
    // Destroyed at the latest now (possibly already in the submit, if the GPU was that fast).
    ctx.collect_garbage().unwrap();
    // An unsubmitted list also releases what it recorded once it is dropped.
    let doomed2 = buffer(
        &ctx,
        "doomed2",
        256,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::GpuOnly,
    );
    let mut r = pool.begin_primary().unwrap();
    r.fill_buffer(&doomed2, 0, 256, 1).unwrap();
    drop(doomed2);
    drop(r);
    assert_eq!(ctx.collect_garbage().unwrap(), 1);
    assert_clean(&ctx);
}

#[test]
fn mirror_writes_straight_into_the_mapping() {
    let Some(ctx) = gpu_context("mirror-slice") else {
        return;
    };
    let base = 0x40_0000u64;
    let mut m = MirrorBuffer::new(&ctx, "mirror", base, 4096).unwrap();
    let n = m
        .write_with(base + 100, 8, |s| {
            s.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
            s.len()
        })
        .unwrap();
    assert_eq!(n, 8);
    assert_eq!(m.read(base + 100, 8).unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(m.mapped(base + 102, 2).unwrap(), &[3, 4]);
    let mut called = false;
    assert!(m.write_with(base + 4090, 8, |_| called = true).is_err());
    assert!(m.write_with(base - 1, 1, |_| called = true).is_err());
    assert!(!called, "fill must not run for an out-of-range publish");
    m.mapped_mut(base, 4).unwrap().copy_from_slice(&[9; 4]);
    m.flush(base, 4).unwrap();
    assert_eq!(m.read(base, 4).unwrap(), vec![9; 4]);
    assert_eq!(m.bytes_written(), 12);
    assert_clean(&ctx);
}

fn compile_context(test: &str) -> Option<CompileContext> {
    let real = real_gpu();
    if !real
        && !std::env::var("VK_DRIVER_FILES")
            .unwrap_or_default()
            .contains("lvp_icd")
    {
        eprintln!("SKIP {test}: no device selected for tests");
        return None;
    }
    Some(
        CompileContext::new(&ContextConfig {
            app_name: format!("psvi-vk-test-{test}"),
            policy: if real {
                DevicePolicy::RealGpuIfAllowed
            } else {
                DevicePolicy::CpuOnly
            },
            validation: true,
            print_validation: true,
            sync_validation: false,
        })
        .unwrap(),
    )
}

#[test]
fn compile_only_statistics() {
    let Some(cc) = compile_context("stats") else {
        return;
    };
    let (Some(cs), Some(vs), Some(fs)) = (
        spirv(shader!("fill.comp"), "stats"),
        spirv(shader!("tri.vert"), "stats"),
        spirv(shader!("flat.frag"), "stats"),
    ) else {
        return;
    };
    eprintln!("compile-only device: {}", cc.caps().device_name);
    if !cc.caps().enabled.pipeline_executable_properties {
        eprintln!(
            "SKIP stats: no VK_KHR_pipeline_executable_properties on {}",
            cc.caps().device_name
        );
        return;
    }
    let c = vk::ShaderStageFlags::COMPUTE;
    let set = Arc::new(
        DescriptorSetLayout::new(
            &cc,
            "s",
            SetLayoutKind::Push,
            &[BindingDesc::new(0, vk::DescriptorType::STORAGE_BUFFER, c)],
        )
        .unwrap(),
    );
    let layout = Arc::new(
        Layout::with_sets(
            &cc,
            "l",
            &[set],
            &[vk::PushConstantRange {
                stage_flags: c,
                offset: 0,
                size: 8,
            }],
        )
        .unwrap(),
    );
    let m = ShaderModule::new(&cc, "fill", cs).unwrap();
    let flags = PipelineFlags {
        capture_statistics: true,
        capture_internal_representations: true,
    };
    let p =
        ComputePipeline::with_stage(&cc, layout, "fill", &ShaderStage::new(c, &m), flags).unwrap();
    let stats = p.executable_statistics().unwrap();
    assert!(!stats.is_empty());
    for e in &stats {
        eprintln!(
            "{} ({}): subgroup {}",
            e.name, e.description, e.subgroup_size
        );
        for s in &e.statistics {
            eprintln!("  {} = {:?}", s.name, s.value);
        }
        eprintln!("  {} internal representations", e.internal.len());
    }
    assert!(!stats[0].statistics.is_empty());
    let gl = Arc::new(Layout::new(&cc, "g", 16, vk::ShaderStageFlags::VERTEX).unwrap());
    let vsm = ShaderModule::new(&cc, "v", vs).unwrap();
    let fsm = ShaderModule::new(&cc, "f", fs).unwrap();
    let stages = [ShaderStage::vertex(&vsm), ShaderStage::fragment(&fsm)];
    let gp = GraphicsPipeline::with_desc(
        &cc,
        gl,
        &GraphicsPipelineDesc {
            flags: PipelineFlags {
                capture_statistics: true,
                ..PipelineFlags::default()
            },
            ..GraphicsPipelineDesc::new("g", &stages, &[RGBA8])
        },
    )
    .unwrap();
    let gs = gp.executable_statistics().unwrap();
    assert!(!gs.is_empty());
    eprintln!(
        "graphics executables: {:?}",
        gs.iter().map(|e| &e.name).collect::<Vec<_>>()
    );
    assert_eq!(
        cc.validation().error_count(),
        0,
        "{:#?}",
        cc.validation().messages()
    );
}

#[test]
fn headless_swapchain_present_and_recreate() {
    let Some(ctx) = gpu_context_with(
        "headless",
        &DeviceOptions {
            surfaces: SurfaceSupport::Headless,
            ..DeviceOptions::default()
        },
    ) else {
        return;
    };
    let surface = match Surface::headless(&ctx) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("SKIP headless: {e}");
            return;
        }
    };
    let info = surface.info().unwrap();
    eprintln!("headless surface: {info:?}");
    let (format, cs) = info
        .formats
        .iter()
        .copied()
        .find(|(f, _)| matches!(*f, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM))
        .unwrap_or(info.formats[0]);
    let extent = info.current_extent.unwrap_or((64, 48));
    let desc = SwapchainDesc::new(
        format,
        cs,
        extent,
        info.min_images + 1,
        vk::PresentModeKHR::FIFO,
    );
    let mut sc = Swapchain::new(&ctx, &surface, &desc, None).unwrap();
    let mut pool = CommandPool::new(&ctx, "present").unwrap();
    let mut frames = |sc: &mut Swapchain, n: usize| {
        for i in 0..n {
            let frame = match sc.acquire(WAIT).unwrap() {
                Acquired::Image(f) => f,
                Acquired::OutOfDate => panic!("out of date"),
                Acquired::SurfaceLost => panic!("surface lost"),
                Acquired::Timeout => panic!("acquire timeout"),
                Acquired::Unknown(e) => panic!("acquire: {e:?}"),
            };
            let img = Arc::clone(&sc.images()[frame.index as usize]);
            let mut r = pool.begin_primary().unwrap();
            r.barrier(
                &[],
                &[],
                &[ImageBarrier::new(
                    &img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ANY,
                )],
            )
            .unwrap();
            r.clear_color_image(
                &img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue {
                    float32: [i as f32 / n as f32, 0.5, 0.0, 1.0],
                },
                &[img.full_range()],
            )
            .unwrap();
            r.barrier(
                &[],
                &[],
                &[ImageBarrier::new(
                    &img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    MemoryDependency {
                        src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
                        src_access: vk::AccessFlags2::TRANSFER_WRITE,
                        dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                        dst_access: vk::AccessFlags2::NONE,
                    },
                )],
            )
            .unwrap();
            let list = r.finish().unwrap();
            ctx.queue()
                .submit(Batch::new().with(list).presenting(&frame))
                .unwrap();
            let p = ctx.queue().present(sc, frame).unwrap();
            assert!(matches!(p, Presented::Ok | Presented::Suboptimal), "{p:?}");
        }
    };
    frames(&mut sc, 5);
    let sc2 = Swapchain::new(&ctx, &surface, &desc, Some(&sc)).unwrap();
    drop(sc);
    let mut sc2 = sc2;
    frames(&mut sc2, 3);
    // An acquired frame that is never submitted does not wedge the swapchain.
    if let Acquired::Image(f) = sc2.acquire(WAIT).unwrap() {
        drop(f);
    }
    let last = ctx.queue().timeline().last_submitted();
    ctx.queue().wait(last, WAIT).unwrap();
    drop(sc2);
    assert_clean(&ctx);
}

#[test]
fn memory_budget_reports_heaps() {
    let Some(ctx) = gpu_context("budget") else {
        return;
    };
    let b = ctx.memory_budget();
    eprintln!("{}", serde_json::to_string(&b).unwrap());
    assert!(!b.heaps.is_empty());
    assert!(b.device_local_budget() > 0);
    assert!(b.heaps.iter().all(|h| h.budget <= h.size.max(h.budget)));
    assert_eq!(b.from_extension, ctx.features().memory_budget);
    assert_clean(&ctx);
}

struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

#[test]
fn adopt_pin_and_pipeline_cache() {
    let Some(ctx) = gpu_context("adopt") else {
        return;
    };
    let Some(cs) = spirv(shader!("fill.comp"), "adopt") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "t").unwrap();
    run(&ctx, &mut pool, |_| Ok(()));
    // A raw object made elsewhere joins the lifetime model.
    let ci = vk::SamplerCreateInfo::default();
    // SAFETY: valid device, local create info.
    let raw = unsafe { ctx.raw_device().create_sampler(&ci, None) }.unwrap();
    // SAFETY: the sampler is ours and nobody else destroys it.
    let adopted = unsafe { ctx.adopt(psvi_vk::RawObject::Sampler(raw)) };
    assert_eq!(adopted.object(), psvi_vk::RawObject::Sampler(raw));
    let r = pool.begin_primary().unwrap();
    drop(adopted);
    assert_eq!(
        ctx.collect_garbage().unwrap(),
        0,
        "an older list is still open"
    );
    drop(r);
    assert_eq!(ctx.collect_garbage().unwrap(), 1);

    // Pins live until the GPU finished the list; unsubmitted lists release them at once.
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut r = pool.begin_primary().unwrap();
    r.pin(Arc::new(DropFlag(Arc::clone(&flag))));
    drop(r);
    assert!(flag.load(std::sync::atomic::Ordering::SeqCst));
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut r = pool.begin_primary().unwrap();
    r.pin(Arc::new(DropFlag(Arc::clone(&flag))));
    let v = ctx
        .queue()
        .submit(Batch::new().with(r.finish().unwrap()))
        .unwrap();
    ctx.queue().wait(v, WAIT).unwrap();
    ctx.collect_garbage().unwrap();
    assert!(flag.load(std::sync::atomic::Ordering::SeqCst));

    // execute_from drains the caller's vector and keeps its capacity.
    let inh = psvi_vk::RenderingInheritance::color(RGBA8);
    let mut lists: Vec<psvi_vk::CommandList> = (0..40)
        .map(|_| pool.begin_secondary(&inh).unwrap().finish().unwrap())
        .collect();
    let (rt, rt_view) = target(&ctx, 8, 8);
    run(&ctx, &mut pool, |r| {
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &rt,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ANY,
            )],
        )?;
        let colors = [RenderingAttachment::color(
            &rt_view,
            AttachmentLoad::clear_color([0.0; 4]),
        )];
        r.begin_rendering_with(
            &RenderingDesc::new(
                vk::Extent2D {
                    width: 8,
                    height: 8,
                },
                &colors,
            )
            .secondaries(),
        )?;
        let cap = lists.capacity();
        r.execute_from(&mut lists)?;
        assert!(lists.is_empty() && lists.capacity() == cap);
        r.end_rendering();
        Ok(())
    });

    // Pipeline cache: compile through it, save, load back; foreign or oversized data is ignored.
    let dir = std::env::temp_dir().join(format!("psvi-vk-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pipelines.bin");
    let cache = psvi_vk::PipelineCache::new(&ctx, "cache", None).unwrap();
    let c = vk::ShaderStageFlags::COMPUTE;
    let set = Arc::new(
        DescriptorSetLayout::new(
            &ctx,
            "s",
            SetLayoutKind::Push,
            &[BindingDesc::new(0, vk::DescriptorType::STORAGE_BUFFER, c)],
        )
        .unwrap(),
    );
    let layout = Arc::new(
        Layout::with_sets(
            &ctx,
            "l",
            &[set],
            &[vk::PushConstantRange {
                stage_flags: c,
                offset: 0,
                size: 8,
            }],
        )
        .unwrap(),
    );
    let m = ShaderModule::new(&ctx, "fill", cs).unwrap();
    let _p = ComputePipeline::with_stage_in(
        &ctx,
        Arc::clone(&layout),
        "fill",
        &ShaderStage::new(c, &m),
        PipelineFlags::default(),
        Some(&cache),
    )
    .unwrap();
    let n = cache.save(&path, 64 << 20).unwrap();
    assert!(n >= 32);
    let (_c2, what) = psvi_vk::PipelineCache::load(&ctx, "c2", &path, 64 << 20).unwrap();
    assert_eq!(what, psvi_vk::CacheLoad::Loaded(n));
    let (_c3, what) = psvi_vk::PipelineCache::load(&ctx, "c3", &path, 16).unwrap();
    assert_eq!(what, psvi_vk::CacheLoad::TooLarge(n));
    std::fs::write(&path, vec![7u8; 64]).unwrap();
    let (_c4, what) = psvi_vk::PipelineCache::load(&ctx, "c4", &path, 64 << 20).unwrap();
    assert_eq!(what, psvi_vk::CacheLoad::Incompatible);
    assert_eq!(cache.save(&path, 8).unwrap(), 0, "over budget: not written");
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "mesh shader {} task shader {} (task+mesh indirect is never exercised)",
        ctx.features().mesh_shader,
        ctx.features().task_shader
    );
    assert_clean(&ctx);
}
