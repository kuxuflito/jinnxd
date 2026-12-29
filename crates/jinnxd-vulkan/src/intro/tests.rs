use super::*;
use crate::{
    Aspect, Frame, Instance, Queue,
    composition::Compositor,
    graphics::{ImageInfo, MemoryAllocationDomain, MemoryPoolClass, NativeImage},
    resources::{Buffer, Commands, Fence, FencePurpose, barrier, color_layers},
};
use std::path::Path;

const EXTENT: [u32; 2] = [1280, 720];
/// The times compared with the approved mock.
const TIMES: [f64; 5] = [1.5, 3.0, 4.6, 5.2, 6.0];

fn fonts() -> WordmarkFonts {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui");
    WordmarkFonts {
        letters: std::fs::read(assets.join("cinzel.ttf")).unwrap(),
        ligature: std::fs::read(assets.join("montserrat.ttf")).unwrap(),
    }
}

/// Steps simulated before a frame shaded at `time`, counting as the mock's
/// fixed-time render does.
fn steps_before(time: f64) -> u32 {
    let (mut simulated, mut steps) = (0.0, 0);
    while simulated < time {
        simulated += STEP;
        steps += 1;
    }
    steps
}

/// Composes one present over a black background into an RGBA8 target, as the
/// presenter does, and returns its pixels top row first.
fn present(
    device: &Arc<Device>,
    queue: &Queue,
    compositor: &Compositor,
    background: &Frame,
    overlay: &mut dyn Overlay,
) -> Vec<u8> {
    let commands = Commands::new(queue, 1).unwrap();
    let command = commands.buffers[0];
    let format = vk::Format::R8G8B8A8_UNORM;
    let target = NativeImage::self_managed(
        device.clone(),
        ImageInfo {
            format,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ..ImageInfo::color(EXTENT)
        },
    )
    .unwrap();
    let view = target.full_view().unwrap();
    let capture = Buffer::new(
        device.clone(),
        u64::from(EXTENT[0]) * u64::from(EXTENT[1]) * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
    )
    .unwrap();
    let fence = Fence::new(device.clone(), false, FencePurpose::Render).unwrap();
    // SAFETY: the command buffer and target are new and used by this function only.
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
    let retained = compositor
        .record(
            command,
            view.handle,
            format,
            vk::Extent2D {
                width: EXTENT[0],
                height: EXTENT[1],
            },
            0,
            1,
            background,
            Some(overlay),
        )
        .unwrap();
    // SAFETY: as above; the fence wait below ends the buffer's use.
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
                    width: EXTENT[0],
                    height: EXTENT[1],
                    depth: 1,
                })],
        );
        device.raw.end_command_buffer(command).unwrap();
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
    drop(retained);
    capture.read().unwrap()
}

fn write_ppm(path: &Path, rgba: &[u8]) {
    let mut bytes = format!("P6\n{} {}\n255\n", EXTENT[0], EXTENT[1]).into_bytes();
    for pixel in rgba.chunks_exact(4) {
        bytes.extend_from_slice(&pixel[..3]);
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn intro_records_frames_and_releases_memory_on_drop() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let domain = |class| MemoryAllocationDomain::new(device.clone(), class, Default::default());
    let source = domain(MemoryPoolClass::OptimalImage)
        .upload_rgba_for_startup(
            &domain(MemoryPoolClass::Buffer),
            &mut queue,
            [1, 1],
            &[0, 0, 0, 255],
        )
        .unwrap();
    let background = Frame::full(source.full_view().unwrap())
        .unwrap()
        .with_aspect(Aspect::Stretch)
        .unwrap();
    let compositor = Compositor::new(device.clone()).unwrap();
    let baseline = device.memory_stats();
    let output = std::env::var_os("JINNXD_UI_TEST_OUTPUT").map(std::path::PathBuf::from);
    let mut intro = IntroRenderer::new(device.clone(), fonts(), Opening::Smoke).unwrap();
    let mut still = IntroRenderer::new(device.clone(), fonts(), Opening::Still).unwrap();
    let held = Caption {
        text: "Loading translated code 1,234 / 5,000".into(),
        progress: Some(0.25),
    };
    // The approved mock's times, then a hold with its caption; the still
    // wordmark with a sweeping caption, and half way through its exit.
    let frames = TIMES
        .map(|time| (Opening::Smoke, time, None, None))
        .into_iter()
        .chain([
            (Opening::Smoke, 9.0, None, Some(held)),
            (
                Opening::Still,
                AUTOMATIC_EXIT + 0.5,
                None,
                Some(Caption {
                    text: "Opening the game".into(),
                    progress: None,
                }),
            ),
            (
                Opening::Still,
                AUTOMATIC_EXIT + 1.6,
                Some(AUTOMATIC_EXIT + 0.6),
                None,
            ),
        ]);
    for (opening, time, exit, caption) in frames {
        let renderer = match opening {
            Opening::Smoke => &mut intro,
            Opening::Still => &mut still,
        };
        let shown = caption.is_some() || exit.is_some();
        if let Some(caption) = caption {
            renderer.set_caption(caption);
        }
        let frame = IntroFrame {
            steps: match opening {
                Opening::Smoke => steps_before(time),
                Opening::Still => 0,
            },
            time,
            smoke_time: time,
            exit,
            caption: if shown { 1.0 } else { 0.0 },
        };
        let pixels = present(
            &device,
            &queue,
            &compositor,
            &background,
            &mut renderer.overlay(frame, None),
        );
        if let Some(directory) = &output {
            std::fs::create_dir_all(directory).unwrap();
            let name = format!("intro-{opening:?}-{time:.1}.ppm").to_lowercase();
            write_ppm(&directory.join(name), &pixels);
        }
    }
    assert!(!still.failed());
    drop(still);
    assert!(!intro.failed());
    assert_ne!(
        device.memory_stats().physical_bytes,
        baseline.physical_bytes
    );
    drop(intro);
    let released = device.memory_stats();
    assert_eq!(
        (released.blocks, released.physical_bytes),
        (baseline.blocks, baseline.physical_bytes)
    );
    drop((compositor, background, source, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
