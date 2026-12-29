use super::*;
/// Three command buffers: a lease holds at most two.
fn command_buffers(
    queue: &crate::Queue,
) -> ([crate::resources::Commands; 2], [vk::CommandBuffer; 3]) {
    use crate::resources::Commands;
    let pair = Commands::new(queue, 2).unwrap();
    let single = Commands::new(queue, 1).unwrap();
    let buffers = [pair.buffers[0], pair.buffers[1], single.buffers[0]];
    ([pair, single], buffers)
}
/// A startup upload from its own allocation domains.
fn upload_rgba(
    queue: &mut crate::Queue,
    size: [u32; 2],
    rgba: &[u8],
) -> crate::Result<Arc<crate::graphics::NativeImage>> {
    use crate::graphics::{MemoryAllocationDomain, MemoryPoolClass};
    let domain =
        |class| MemoryAllocationDomain::new(queue.device().clone(), class, Default::default());
    let images = domain(MemoryPoolClass::OptimalImage);
    let staging = domain(MemoryPoolClass::Buffer);
    images.upload_rgba_for_startup(&staging, queue, size, rgba)
}
fn frame() -> UiFrame {
    UiFrame {
        commands: vec![],
        draws: vec![UiDraw {
            mesh: Arc::new(UiMesh {
                vertices: vec![
                    UiVertex {
                        position: [0.0; 2],
                        color: [255; 4],
                        tex_coord: [0.0; 2]
                    };
                    3
                ],
                indices: vec![0, 1, 2],
            }),
            texture: None,
            translation: [0.0; 2],
            transform: identity(),
            scissor: None,
        }],
    }
}
fn identity() -> [f32; 16] {
    [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]
}
#[test]
fn rejects_invalid_geometry_and_nonfinite_input() {
    assert!(frame().validate().is_ok());
    let mut f = frame();
    Arc::make_mut(&mut f.draws[0].mesh).indices[2] = 3;
    assert!(f.validate().is_err());
    let mut f = frame();
    Arc::make_mut(&mut f.draws[0].mesh).indices.pop();
    assert!(f.validate().is_err());
    let mut f = frame();
    Arc::make_mut(&mut f.draws[0].mesh).vertices[0].tex_coord[0] = f32::NAN;
    assert!(f.validate().is_err());
    let mut f = frame();
    f.draws[0].transform[7] = f32::INFINITY;
    assert!(f.validate().is_err());
    let mut f = frame();
    f.draws[0].translation[1] = f32::NAN;
    assert!(f.validate().is_err());
    let mut f = frame();
    f.draws[0].scissor = Some([0, 0, -1, 1]);
    assert!(f.validate().is_err());
}
#[test]
fn bounds_textures_and_clips_signed_scissors_without_overflow() {
    for (width, height, rgba) in [(0, 1, vec![]), (1, 1, vec![]), (u32::MAX, u32::MAX, vec![])] {
        let mut f = frame();
        f.draws[0].texture = Some(Arc::new(UiTexture {
            width,
            height,
            rgba,
        }));
        assert!(f.validate().is_err());
    }
    assert_eq!(
        scissor(Some([-2, -4, 5, 7]), [8, 8]),
        Some(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 3,
                height: 3
            }
        })
    );
    assert!(scissor(Some([i32::MAX, 0, i32::MAX, 8]), [8, 8]).is_none());
    assert!(scissor(Some([0, 0, 0, 8]), [8, 8]).is_none());
}

fn quad(texture: Arc<UiTexture>) -> UiFrame {
    let vertices = [
        (0., 0., 0., 0.),
        (4., 0., 1., 0.),
        (4., 4., 1., 1.),
        (0., 4., 0., 1.),
    ]
    .into_iter()
    .map(|(x, y, u, v)| UiVertex {
        position: [x, y],
        tex_coord: [u, v],
        color: [128; 4],
    })
    .collect();
    let mut transform = identity();
    transform[0] = 2.;
    transform[12] = 1.;
    UiFrame {
        commands: vec![],
        draws: vec![UiDraw {
            mesh: Arc::new(UiMesh {
                vertices,
                indices: vec![0, 1, 2, 0, 2, 3],
            }),
            texture: Some(texture),
            translation: [1., 1.],
            transform,
            scissor: Some([4, 2, 6, 2]),
        }],
    }
}

fn begin_capture_target(
    device: &Arc<Device>,
    command: vk::CommandBuffer,
    format: vk::Format,
    extent: [u32; 2],
) -> (
    Arc<crate::graphics::NativeImage>,
    Arc<crate::graphics::ImageView>,
    crate::resources::Buffer,
) {
    use crate::{
        graphics::{ImageInfo, NativeImage},
        resources::{Buffer, barrier},
    };
    let target = NativeImage::self_managed(
        device.clone(),
        ImageInfo {
            format,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ..ImageInfo::color(extent)
        },
    )
    .unwrap();
    let view = target.full_view().unwrap();
    let capture = Buffer::new(
        device.clone(),
        u64::from(extent[0]) * u64::from(extent[1]) * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
    )
    .unwrap();
    // SAFETY: newly created target and caller's idle command buffer used solely by this test.
    unsafe {
        device
            .raw
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        barrier(
            &device.raw,
            command,
            target.handle,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::empty(),
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        );
    }
    (target, view, capture)
}

fn end_capture_target(
    device: &Device,
    command: vk::CommandBuffer,
    target: &crate::graphics::NativeImage,
    capture: &crate::resources::Buffer,
    extent: [u32; 2],
) {
    use crate::resources::{barrier, color_layers};
    // SAFETY: `command` finished rendering to `target`; transitions to transfer src and ends recording.
    unsafe {
        barrier(
            &device.raw,
            command,
            target.handle,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        device.raw.cmd_copy_image_to_buffer(
            command,
            target.handle,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            capture.handle,
            &[vk::BufferImageCopy::default()
                .image_subresource(color_layers())
                .image_extent(vk::Extent3D {
                    width: extent[0],
                    height: extent[1],
                    depth: 1,
                })],
        );
        device.raw.end_command_buffer(command).unwrap();
    }
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_pixels_texture_transform_scissor_alpha_and_retirement() {
    use crate::{
        Frame, Instance,
        composition::Compositor,
        resources::{Fence, FencePurpose},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let source = upload_rgba(&mut queue, [1, 1], &[0, 0, 255, 255]).unwrap();
    let background = Frame::full(source.full_view().unwrap())
        .unwrap()
        .with_aspect(crate::Aspect::Stretch)
        .unwrap();
    for format in [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB,
    ] {
        let compositor = Compositor::new(device.clone()).unwrap();
        let mut renderer = UiRenderer::new(device.clone()).unwrap();
        let texture = Arc::new(UiTexture {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 255],
        });
        renderer.set_frame(quad(texture)).unwrap();
        let (_leases, buffers) = command_buffers(&queue);
        let abandoned = buffers[2];
        unsafe {
            device
                .raw
                .begin_command_buffer(abandoned, &vk::CommandBufferBeginInfo::default())
                .unwrap();
        }
        renderer
            .prepare(OverlayPrepareContext {
                device: &device,
                command_buffer: abandoned,
                format,
                extent: [16, 8],
                frame_slot: 0,
                generation: 1,
                background: None,
            })
            .unwrap();
        let cached_texture = Arc::downgrade(&renderer.prepared.as_ref().unwrap().draws[0].texture);
        unsafe {
            device
                .raw
                .reset_command_buffer(abandoned, vk::CommandBufferResetFlags::empty())
                .unwrap();
        }

        let mut targets = Vec::new();
        let mut captures = Vec::new();
        let mut bundles = Vec::new();
        let mut fences = Vec::new();
        let mut first_texture = None;
        for (slot, &command) in buffers[..2].iter().enumerate() {
            let extent = if slot == 0 { [16, 8] } else { [24, 12] };
            let (target, view, capture) = begin_capture_target(&device, command, format, extent);
            let bundle = compositor
                .record(
                    command,
                    view.handle,
                    format,
                    vk::Extent2D {
                        width: extent[0],
                        height: extent[1],
                    },
                    slot,
                    1,
                    &background,
                    Some(&mut renderer),
                )
                .unwrap();
            assert!(Weak::ptr_eq(
                &cached_texture,
                &Arc::downgrade(&renderer.prepared.as_ref().unwrap().draws[0].texture)
            ));
            if slot == 0 {
                first_texture = Some(Arc::downgrade(
                    &renderer.prepared.as_ref().unwrap().draws[0].texture,
                ));
            }
            end_capture_target(&device, command, &target, &capture, extent);
            targets.push((target, view));
            captures.push(capture);
            bundles.push(bundle);
            fences.push(Fence::new(device.clone(), false, FencePurpose::Render).unwrap());
            // Failed snapshot validation leaves the current frame usable and
            // cannot release resources referenced by earlier recorded frames.
            let mut invalid = frame();
            invalid.draws[0].translation[0] = f32::NAN;
            assert!(renderer.set_frame(invalid).is_err());
        }
        assert!(
            renderer
                .prepare(OverlayPrepareContext {
                    device: &device,
                    command_buffer: abandoned,
                    format,
                    extent: [0, 8],
                    frame_slot: 0,
                    generation: 1,
                    background: None,
                })
                .is_err()
        );
        renderer.set_frame(UiFrame::default()).unwrap();
        drop(renderer);
        assert!(first_texture.as_ref().unwrap().upgrade().is_some());
        // Both frames are recorded before either submission; no renderer owner
        // remains. The host frame bundles are their sole GPU lifetime owners.
        for (buffer, fence) in buffers.iter().zip(&fences) {
            unsafe {
                device
                    .raw
                    .queue_submit(
                        *queue.lock(),
                        &[vk::SubmitInfo::default().command_buffers(&[*buffer])],
                        fence.handle,
                    )
                    .unwrap();
            }
        }
        for fence in &fences {
            fence.wait().unwrap();
        }
        let mut pixels = captures[0].read().unwrap();
        if matches!(
            format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        ) {
            for p in pixels.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
        }
        let pixel = |x: usize, y: usize| &pixels[(y * 16 + x) * 4..(y * 16 + x + 1) * 4];
        let srgb = gpu::srgb_target(format).unwrap();
        let expected = if srgb { 188i16 } else { 128 };
        let check = |got: &[u8], want: [i16; 4]| {
            for i in 0..4 {
                assert!(
                    (i16::from(got[i]) - want[i]).abs() <= 2,
                    "{format:?}: {got:?} != {want:?}"
                );
            }
        };
        check(
            pixel(4, 2),
            [expected, 0, if srgb { 187 } else { 127 }, 255],
        );
        check(
            pixel(9, 3),
            [0, expected, if srgb { 187 } else { 127 }, 255],
        );
        for (x, y) in [(3, 2), (10, 2), (4, 1), (4, 4), (0, 0), (15, 7)] {
            check(pixel(x, y), [0, 0, 255, 255]);
        }
        let resized = captures[1].read().unwrap();
        let original = captures[0].read().unwrap();
        for y in 0..8 {
            assert_eq!(
                &original[y * 16 * 4..(y + 1) * 16 * 4],
                &resized[y * 24 * 4..(y * 24 + 16) * 4],
                "resize must preserve framebuffer coordinates with cached resources"
            );
        }
        bundles.clear();
        assert!(first_texture.unwrap().upgrade().is_none());
    }
    drop((background, source, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
fn rejects_invalid_layer_streams_and_blur_inputs() {
    let mut f = frame();
    f.commands = vec![UiCommand::PopLayer];
    assert!(f.validate().is_err());
    f.commands = vec![UiCommand::PushLayer {
        id: 1,
        scissor: None,
    }];
    assert!(f.validate().is_err());
    f.commands = vec![UiCommand::Draw(99)];
    assert!(f.validate().is_err());
    f.commands = vec![UiCommand::EnableClip(true), UiCommand::Draw(0)];
    assert!(f.validate().is_err());
    f.commands = vec![UiCommand::Clip {
        operation: UiClipOperation::Intersect,
        draw: 0,
    }];
    assert!(f.validate().is_err());
    f.commands = vec![UiCommand::Composite {
        source: 1,
        destination: 0,
        blend: UiBlendMode::Blend,
        filters: vec![],
        scissor: None,
    }];
    assert!(f.validate().is_err());
    for sigma in [f32::NAN, -1., 257.] {
        f.commands = vec![UiCommand::Composite {
            source: 0,
            destination: 0,
            blend: UiBlendMode::Replace,
            filters: vec![UiFilter::Blur { sigma }],
            scissor: None,
        }];
        assert!(f.validate().is_err());
    }
    f.commands = vec![
        UiCommand::PushLayer {
            id: 1,
            scissor: None,
        },
        UiCommand::Composite {
            source: 0,
            destination: 1,
            blend: UiBlendMode::Blend,
            filters: vec![UiFilter::Blur { sigma: 2. }],
            scissor: Some([2, 2, 20, 10]),
        },
        UiCommand::PopLayer,
    ];
    assert!(f.validate().is_ok());
}

fn rectangle(bounds: [f32; 4], color: [u8; 4]) -> UiDraw {
    let [x, y, w, h] = bounds;
    UiDraw {
        mesh: Arc::new(UiMesh {
            vertices: [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                .into_iter()
                .map(|(x, y)| UiVertex {
                    position: [x, y],
                    color,
                    tex_coord: [0.; 2],
                })
                .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
        }),
        texture: None,
        translation: [0.; 2],
        transform: identity(),
        scissor: None,
    }
}
fn srgb_encode(value: f32) -> f32 {
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1. / 2.4) - 0.055
    }
}
fn srgb_decode(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}
fn layered_frame() -> UiFrame {
    let mut mask = rectangle([2., 4., 3., 4.], [255; 4]);
    mask.transform[12] = 1.;
    UiFrame {
        draws: vec![
            rectangle([14., 6., 4., 4.], [255, 0, 0, 255]),
            mask,
            rectangle([0., 0., 40., 20.], [0, 255, 0, 255]),
            rectangle([4., 0., 2., 16.], [255; 4]),
            rectangle([29., 0., 2., 4.], [255; 4]),
            rectangle([28., 0., 4., 4.], [0, 0, 255, 255]),
            // Premultiplied grey at half alpha, over the blurred layer.
            rectangle([16., 10., 4., 2.], [64, 64, 64, 128]),
        ],
        commands: vec![
            UiCommand::PushLayer {
                id: 1,
                scissor: Some([2, 0, 28, 16]),
            },
            UiCommand::Composite {
                source: 0,
                destination: 1,
                blend: UiBlendMode::Blend,
                filters: vec![UiFilter::Blur { sigma: 2. }],
                scissor: Some([2, 0, 28, 16]),
            },
            UiCommand::Draw(6),
            UiCommand::Composite {
                source: 1,
                destination: 0,
                blend: UiBlendMode::Replace,
                filters: vec![],
                scissor: Some([8, 2, 16, 12]),
            },
            UiCommand::PopLayer,
            UiCommand::Draw(0),
            UiCommand::EnableClip(true),
            UiCommand::Clip {
                operation: UiClipOperation::Set,
                draw: 1,
            },
            UiCommand::Clip {
                operation: UiClipOperation::Intersect,
                draw: 3,
            },
            UiCommand::Draw(2),
            UiCommand::Clip {
                operation: UiClipOperation::SetInverse,
                draw: 4,
            },
            UiCommand::Draw(5),
            UiCommand::EnableClip(false),
        ],
    }
}
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_layer_blur_clip_pixels_resize_abandonment_and_retirement() {
    use crate::{
        Frame, Instance,
        composition::Compositor,
        resources::{Fence, FencePurpose},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let source_bytes: Vec<_> = (0..16)
        .flat_map(|_| (0..32).flat_map(|x| if x < 16 { [0, 0, 0, 255] } else { [255; 4] }))
        .collect();
    let source = upload_rgba(&mut queue, [32, 16], &source_bytes).unwrap();
    for format in [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB,
    ] {
        let compositor = Compositor::new(device.clone()).unwrap();
        let mut renderer = UiRenderer::new(device.clone()).unwrap();
        renderer.set_frame(layered_frame()).unwrap();
        let (_leases, buffers) = command_buffers(&queue);
        let mut retained = Vec::new();
        let mut first = None;
        // The first complete composition is discarded. Retrying must upload and
        // initialize every resource needed by the later submitted frames.
        for (index, extent) in [[32, 16], [32, 16], [40, 20]].into_iter().enumerate() {
            let slot = index.saturating_sub(1);
            let background = Frame::new(
                source.full_view().unwrap(),
                [8, 0, 24, 16],
                [slot == 1, false],
            )
            .unwrap()
            .with_aspect(crate::Aspect::Stretch)
            .unwrap();
            let command = buffers[index];
            let (target, view, capture) = begin_capture_target(&device, command, format, extent);
            let bundle = compositor
                .record(
                    command,
                    view.handle,
                    format,
                    vk::Extent2D {
                        width: extent[0],
                        height: extent[1],
                    },
                    slot,
                    3,
                    &background,
                    Some(&mut renderer),
                )
                .unwrap();
            let weak = Arc::downgrade(
                &renderer
                    .prepared
                    .as_ref()
                    .unwrap()
                    .composition
                    .as_ref()
                    .unwrap()
                    .output
                    .texture,
            );
            if index == 0 {
                unsafe {
                    device
                        .raw
                        .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
                        .unwrap();
                }
                continue;
            }
            if index == 1 {
                first = Some(weak);
            }
            end_capture_target(&device, command, &target, &capture, extent);
            retained.push((
                target,
                view,
                capture,
                bundle,
                Fence::new(device.clone(), false, FencePurpose::Render).unwrap(),
                extent,
            ));
        }
        renderer.set_frame(UiFrame::default()).unwrap();
        drop(renderer);
        assert!(first.as_ref().unwrap().upgrade().is_some());
        for (index, (_, _, _, _, fence, _)) in retained.iter().enumerate() {
            unsafe {
                device
                    .raw
                    .queue_submit(
                        *queue.lock(),
                        &[vk::SubmitInfo::default().command_buffers(&[buffers[index + 1]])],
                        fence.handle,
                    )
                    .unwrap();
            }
        }
        for (slot, (_, _, capture, _, fence, extent)) in retained.iter().enumerate() {
            fence.wait().unwrap();
            let mut bytes = capture.read().unwrap();
            if matches!(
                format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
            ) {
                for p in bytes.chunks_exact_mut(4) {
                    p.swap(0, 2);
                }
            }
            let pixel = |x: usize, y: usize| &bytes[(y * extent[0] as usize + x) * 4..][..4];
            assert_eq!(
                pixel(14, 6),
                [255, 0, 0, 255],
                "foreground must remain sharp: {format:?}"
            );
            assert_eq!(
                pixel(4, 4),
                [0, 255, 0, 255],
                "transformed stencil intersection inside"
            );
            assert_ne!(
                pixel(3, 4),
                [0, 255, 0, 255],
                "stencil intersection outside"
            );
            assert_eq!(
                pixel(28, 1),
                [0, 0, 255, 255],
                "inverse stencil outside shape"
            );
            assert_ne!(
                pixel(29, 1),
                [0, 0, 255, 255],
                "inverse stencil inside shape"
            );
            assert_ne!(pixel(2, 4), [0, 255, 0, 255], "transformed stencil outside");
            for x in [8usize, 11, 13, 18, 21, 23] {
                let mut value = 0f32;
                let mut total = 0f32;
                for offset in -6i32..=6 {
                    let weight = (-0.5 * (offset * offset) as f32 / 4.).exp();
                    total += weight;
                    let position = (x as f32 + offset as f32 + 0.5) * 24. / extent[0] as f32;
                    let source_x = if slot == 0 {
                        8. + position
                    } else {
                        32. - position
                    };
                    let white = source_x >= 16.;
                    if white {
                        value += weight;
                    }
                }
                value /= total;
                if gpu::srgb_target(format).unwrap() {
                    value = srgb_encode(value);
                }
                let want = (value * 255.).round() as i16;
                for &got in &pixel(x, 3)[..3] {
                    assert!(
                        (i16::from(got) - want).abs() <= 3,
                        "CPU Gaussian {format:?} slot{slot} x{x}: {:?} expected{want}",
                        pixel(x, 3)
                    );
                }
            }
            // Rows 3 and 10 hold the same blurred value; row 10 has the grey over it.
            let srgb = gpu::srgb_target(format).unwrap();
            for (&got, &under) in pixel(17, 10)[..3].iter().zip(&pixel(17, 3)[..3]) {
                let under = f32::from(under) / 255.;
                let alpha = 128. / 255.;
                let want = if srgb {
                    srgb_encode(alpha * srgb_decode(0.5) + (1. - alpha) * srgb_decode(under))
                } else {
                    64. / 255. + (1. - alpha) * under
                };
                let want = (want * 255.).round() as i16;
                assert!(
                    (i16::from(got) - want).abs() <= 2,
                    "{format:?} slot{slot}: {got} != {want}"
                );
            }
            assert_eq!(
                pixel(7, 2),
                if slot == 0 { [0, 0, 0, 255] } else { [255; 4] },
                "output scissor"
            );
        }
        drop(retained);
        assert!(first.unwrap().upgrade().is_none());
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_intermediates_reuse_only_after_recorded_frame_retirement() {
    use crate::{
        Frame, Instance,
        composition::Compositor,
        graphics::{ImageInfo, NativeImage},
        resources::{Fence, FencePurpose, barrier},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let source = upload_rgba(&mut queue, [1, 1], &[0, 0, 255, 255]).unwrap();
    let background = Frame::full(source.full_view().unwrap())
        .unwrap()
        .with_aspect(crate::Aspect::Stretch)
        .unwrap();
    let compositor = Compositor::new(device.clone()).unwrap();
    let mut renderer = UiRenderer::new(device.clone()).unwrap();
    renderer.set_frame(layered_frame()).unwrap();
    let (_leases, buffers) = command_buffers(&queue);
    let mut frames = Vec::new();
    let mut first = None;
    for index in 0..3 {
        if index == 2 {
            for (_, _, _, fence) in &frames {
                let fence: &Fence = fence;
                fence.wait().unwrap();
            }
            frames.clear();
            unsafe {
                device
                    .raw
                    .reset_command_buffer(buffers[0], vk::CommandBufferResetFlags::empty())
                    .unwrap();
            }
        }
        let target = NativeImage::self_managed(device.clone(), ImageInfo::color([32, 16])).unwrap();
        let view = target.full_view().unwrap();
        let command = buffers[index];
        unsafe {
            device
                .raw
                .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            barrier(
                &device.raw,
                command,
                target.handle,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::empty(),
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            );
        }
        let bundle = compositor
            .record(
                command,
                view.handle,
                vk::Format::R8G8B8A8_UNORM,
                vk::Extent2D {
                    width: 32,
                    height: 16,
                },
                index % 2,
                9,
                &background,
                Some(&mut renderer),
            )
            .unwrap();
        let lease = &renderer
            .prepared
            .as_ref()
            .unwrap()
            .composition
            .as_ref()
            .unwrap()
            .output
            .texture;
        match index {
            0 => first = Some(Arc::downgrade(lease)),
            1 => assert!(
                !Weak::ptr_eq(first.as_ref().unwrap(), &Arc::downgrade(lease)),
                "recorded frame still owns its intermediates"
            ),
            2 => assert!(
                Weak::ptr_eq(first.as_ref().unwrap(), &Arc::downgrade(lease)),
                "retired group should be reused"
            ),
            _ => unreachable!(),
        }
        unsafe {
            device.raw.end_command_buffer(command).unwrap();
        }
        let fence = Fence::new(device.clone(), false, FencePurpose::Render).unwrap();
        unsafe {
            device
                .raw
                .queue_submit(
                    *queue.lock(),
                    &[vk::SubmitInfo::default().command_buffers(&[command])],
                    fence.handle,
                )
                .unwrap();
        }
        frames.push((target, view, bundle, fence));
    }
    drop(renderer);
    assert!(first.as_ref().unwrap().upgrade().is_some());
    for (_, _, _, fence) in &frames {
        fence.wait().unwrap();
    }
    frames.clear();
    assert!(first.unwrap().upgrade().is_none());
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// The pixels of `ui_frame` over `behind` and the background.
fn render_and_capture(
    extent: [u32; 2],
    background_bytes: &[u8],
    behind: UiFrame,
    ui_frame: UiFrame,
) -> Vec<u8> {
    use crate::{
        Frame, Instance,
        composition::Compositor,
        resources::{Fence, FencePurpose},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let source = upload_rgba(&mut queue, extent, background_bytes).unwrap();
    let background = Frame::full(source.full_view().unwrap())
        .unwrap()
        .with_aspect(crate::Aspect::Stretch)
        .unwrap();
    let compositor = Compositor::new(device.clone()).unwrap();
    let mut renderer = UiRenderer::new(device.clone()).unwrap();
    renderer.set_frame(ui_frame).unwrap();
    let mut lower = UiRenderer::new(device.clone()).unwrap();
    lower.set_frame(behind).unwrap();
    let mut stack = crate::OverlayStack::new([Some(&mut lower), None], Some(&mut renderer));
    let (_leases, buffers) = command_buffers(&queue);
    let command = buffers[0];
    let format = vk::Format::R8G8B8A8_UNORM;
    let (target, view, capture) = begin_capture_target(&device, command, format, extent);
    let retained = compositor
        .record(
            command,
            view.handle,
            format,
            vk::Extent2D {
                width: extent[0],
                height: extent[1],
            },
            0,
            1,
            &background,
            stack.as_mut().map(|stack| stack as &mut dyn Overlay),
        )
        .unwrap();
    end_capture_target(&device, command, &target, &capture, extent);
    let fence = Fence::new(device.clone(), false, FencePurpose::Render).unwrap();
    // SAFETY: submits the recorded command buffer and waits on `fence` before teardown.
    unsafe {
        device
            .raw
            .queue_submit(
                *queue.lock(),
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence.handle,
            )
            .unwrap();
    }
    fence.wait().unwrap();
    let pixels = capture.read().unwrap();
    drop((
        retained, compositor, renderer, lower, target, view, capture, fence, _leases, background,
        source, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    pixels
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_downsampled_blur_and_mipmapped_minification() {
    let extent = [128u32, 64];
    // Left half black, right half white, to check a wide downsampled blur across the edge.
    let background: Vec<_> = (0..extent[1])
        .flat_map(|_| (0..extent[0]).flat_map(|x| if x < 64 { [0, 0, 0, 255] } else { [255; 4] }))
        .collect();
    // 32x32 1px checkerboard minified onto a 4x4 quad averages toward mid-grey.
    let checker_bytes: Vec<_> = (0..32)
        .flat_map(|y| {
            (0..32).flat_map(move |x| {
                if (x + y) % 2 == 0 {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
        })
        .collect();
    let checker_draw = UiDraw {
        mesh: Arc::new(UiMesh {
            vertices: [
                (0., 0., 0., 0.),
                (4., 0., 1., 0.),
                (4., 4., 1., 1.),
                (0., 4., 0., 1.),
            ]
            .into_iter()
            .map(|(x, y, u, v)| UiVertex {
                position: [x, y],
                color: [255; 4],
                tex_coord: [u, v],
            })
            .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
        }),
        texture: Some(Arc::new(UiTexture {
            width: 32,
            height: 32,
            rgba: checker_bytes,
        })),
        translation: [0.; 2],
        transform: identity(),
        scissor: None,
    };
    let pixels = render_and_capture(
        extent,
        &background,
        UiFrame::default(),
        UiFrame {
            draws: vec![checker_draw],
            commands: vec![
                UiCommand::PushLayer {
                    id: 1,
                    scissor: None,
                },
                UiCommand::Composite {
                    source: 0,
                    destination: 1,
                    blend: UiBlendMode::Replace,
                    filters: vec![UiFilter::Blur { sigma: 24.0 }],
                    scissor: None,
                },
                UiCommand::Composite {
                    source: 1,
                    destination: 0,
                    blend: UiBlendMode::Replace,
                    filters: vec![],
                    scissor: None,
                },
                UiCommand::PopLayer,
                UiCommand::Draw(0),
            ],
        },
    );
    let pixel = |x: usize, y: usize| pixels[(y * extent[0] as usize + x) * 4];
    let (left, center, right) = (pixel(40, 32), pixel(64, 32), pixel(88, 32));
    assert!(
        left > 10 && left < center && center < right && right < 245,
        "expected smooth wide blur across edge: left={left} center={center} right={right}"
    );
    let minified = pixel(2, 2);
    assert!(
        (96..=160).contains(&minified),
        "expected mipmapped checkerboard near mid-grey, got {minified}"
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_layered_interface_keeps_the_overlays_behind_it() {
    let extent = [16, 8];
    let background: Vec<_> = (0..16 * 8).flat_map(|_| [0, 0, 255, 255]).collect();
    let pixels = render_and_capture(
        extent,
        &background,
        UiFrame {
            draws: vec![rectangle([0., 0., 8., 8.], [0, 255, 0, 255])],
            commands: vec![],
        },
        UiFrame {
            draws: vec![
                rectangle([4., 0., 8., 4.], [255; 4]),
                rectangle([0., 0., 16., 8.], [255, 0, 0, 255]),
            ],
            commands: vec![
                UiCommand::EnableClip(true),
                UiCommand::Clip {
                    operation: UiClipOperation::Set,
                    draw: 0,
                },
                UiCommand::Draw(1),
                UiCommand::EnableClip(false),
            ],
        },
    );
    let pixel = |x: usize, y: usize| &pixels[(y * 16 + x) * 4..][..3];
    assert_eq!(pixel(6, 2), [255, 0, 0]);
    assert_eq!(pixel(2, 6), [0, 255, 0]);
    assert_eq!(pixel(12, 6), [0, 0, 255]);
}
