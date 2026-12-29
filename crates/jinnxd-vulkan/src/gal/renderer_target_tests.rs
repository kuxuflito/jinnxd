use super::*;

fn color_view(renderer: &crate::gal::GalProducer) -> crate::gal::TextureView {
    let texture = renderer
        .create_texture_with_view_formats(
            crate::gal::TextureInfo {
                image: graphics::ImageInfo::color([2, 1]),
                format: crate::Format::R8G8B8A8Unorm,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    renderer
        .create_texture_view(
            texture,
            graphics::ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap()
}

fn solid_program(device: Arc<Device>, slot: u32) -> Arc<ShaderProgram> {
    use rspirv::{
        binary::Assemble,
        dr::Operand,
        spirv::{Decoration, Op},
    };
    let words = |bytes: &[u8]| {
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let mut fragment =
        rspirv::dr::load_words(words(include_bytes!("../../shaders/overlay.frag.spv"))).unwrap();
    let output = fragment
        .annotations
        .iter_mut()
        .find(|instruction| {
            instruction.class.opcode == Op::Decorate
                && matches!(
                    instruction.operands.get(1),
                    Some(Operand::Decoration(Decoration::Location))
                )
        })
        .unwrap();
    output.operands[2] = Operand::LiteralBit32(slot);
    // SAFETY: These maintained shaders use only VertexIndex and a 16-byte
    // fragment push constant. Only the fragment output location is changed.
    let vertex = unsafe {
        StageSource::new(
            vk::ShaderStageFlags::VERTEX,
            words(include_bytes!("../../shaders/fullscreen.vert.spv")).into(),
        )
    }
    .unwrap();
    // SAFETY: The output-location change preserves the shader's accesses and layout.
    let fragment =
        unsafe { StageSource::new(vk::ShaderStageFlags::FRAGMENT, fragment.assemble().into()) }
            .unwrap();
    ShaderProgram::new(
        device,
        vec![vertex, fragment],
        ShaderLayout {
            descriptors: vec![],
            push_constants: vec![
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .size(16),
            ],
        },
    )
    .unwrap()
}

fn solid_draw(
    consumer: &mut RenderLoop,
    program: Arc<ShaderProgram>,
    rgba: [f32; 4],
) -> crate::Result<()> {
    consumer.renderer.record_texture_draw(&graphics::Draw {
        program,
        state: vk::Viewport {
            width: 2.,
            height: 1.,
            max_depth: 1.,
            ..Default::default()
        },
        descriptors: vec![].into(),
        vertex_buffers: vec![],
        attributes: vec![],
        push_constants: vec![graphics::PushConstants {
            stages: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            bytes: rgba.into_iter().flat_map(f32::to_le_bytes).collect(),
        }],
        command: graphics::DrawCommand::Direct {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    })
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn masked_aliases_preserve_clears_and_mask_transitions() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let first = color_view(&renderer);
    let alias = renderer
        .create_texture_view(
            first.texture().clone(),
            graphics::ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap();
    let views = [first, color_view(&renderer), alias];
    let programs = [0, 3, 4].map(|slot| solid_program(device.clone(), slot));
    let pipeline = renderer.pipeline();
    let output = renderer
        .create_buffer(80, BufferAccess::HOST_MEMORY)
        .unwrap();
    let masks = |active: &[usize]| {
        let mut masks = [vk::ColorComponentFlags::empty(); 8];
        for &slot in active {
            masks[slot] = vk::ColorComponentFlags::RGBA;
        }
        pipeline.set_color_masks(masks).unwrap();
    };
    let bind = |targets: &[(u32, usize)]| {
        let targets: Vec<_> = targets
            .iter()
            .map(|&(slot, view)| crate::gal::ColorTarget {
                slot,
                view: views[view].id(),
            })
            .collect();
        pipeline
            .set_render_targets(&targets, None, [2, 1], 1)
            .unwrap();
    };
    let scissor = |x, width| {
        pipeline
            .set_scissors(&[vk::Rect2D {
                offset: vk::Offset2D { x, y: 0 },
                extent: vk::Extent2D { width, height: 1 },
            }])
            .unwrap();
    };
    let clear = |slot, mask, rgba| {
        pipeline
            .clear_render_target_color(slot, 0, 1, mask, vk::ClearColorValue { float32: rgba })
            .unwrap();
    };
    let copy = |view: usize, offset| {
        pipeline
            .copy_texture_to_buffer(
                views[view].id(),
                BufferRange::new(output, offset, 8),
                [0; 3],
                [2, 1, 1],
                0,
                0,
            )
            .unwrap();
    };

    masks(&[]);
    bind(&[(0, 0), (3, 0), (4, 2), (6, 1)]);
    clear(6, vk::ColorComponentFlags::RGBA, [0., 0., 1., 1.]);
    clear(3, vk::ColorComponentFlags::RGBA, [1., 0., 0., 1.]);
    copy(0, 0);
    copy(1, 8);
    scissor(1, 1);
    clear(4, vk::ColorComponentFlags::R, [0.; 4]);
    copy(0, 16);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert_eq!(consumer.renderer.original_color_targets().len(), 4);

    // No Targets command: a previously omitted logical slot becomes writable.
    masks(&[3]);
    scissor(0, 1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert_eq!(
        consumer
            .renderer
            .state
            .colors
            .iter()
            .map(|color| color.slot)
            .collect::<Vec<_>>(),
        [3, 6]
    );
    assert_eq!(consumer.renderer.state.color_slots, 7);
    solid_draw(&mut consumer, programs[1].clone(), [0., 1., 0., 1.]).unwrap();
    copy(0, 24);
    copy(1, 32);
    assert!(consumer.poll(&mut NoWindow).unwrap());

    masks(&[4]);
    scissor(1, 1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert_eq!(
        consumer
            .renderer
            .state
            .colors
            .iter()
            .map(|color| color.slot)
            .collect::<Vec<_>>(),
        [4, 6]
    );
    solid_draw(&mut consumer, programs[2].clone(), [1., 1., 0., 1.]).unwrap();
    copy(0, 40);
    assert!(consumer.poll(&mut NoWindow).unwrap());

    bind(&[(0, 1)]);
    masks(&[0]);
    scissor(0, 2);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert!(consumer.renderer.state.original_colors.is_none());
    solid_draw(&mut consumer, programs[0].clone(), [1., 0., 1., 1.]).unwrap();
    copy(1, 48);
    copy(0, 56);
    assert!(consumer.poll(&mut NoWindow).unwrap());

    masks(&[0, 3]);
    bind(&[(0, 0), (3, 0)]);
    clear(3, vk::ColorComponentFlags::RGBA, [0., 1., 1., 1.]);
    copy(0, 64);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    masks(&[3]);
    scissor(0, 1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    assert_eq!(
        consumer
            .renderer
            .state
            .colors
            .iter()
            .map(|color| color.slot)
            .collect::<Vec<_>>(),
        [3]
    );
    assert_eq!(consumer.renderer.state.color_slots, 4);
    solid_draw(&mut consumer, programs[1].clone(), [1.; 4]).unwrap();
    copy(0, 72);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    masks(&[0, 3]);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let error = solid_draw(&mut consumer, programs[0].clone(), [1.; 4]).unwrap_err();
    let message = error.to_string();
    assert!(
        message.starts_with("graphics attachments alias one image:"),
        "{message}"
    );
    assert!(
        message.contains("draws 1, draw write mask bits [0xf, 0xf]"),
        "{message}"
    );

    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 80];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(&actual[0..8], &[255, 0, 0, 255].repeat(2));
    assert_eq!(&actual[8..16], &[0, 0, 255, 255].repeat(2));
    assert_eq!(&actual[16..24], &[255, 0, 0, 255, 0, 0, 0, 255]);
    assert_eq!(&actual[24..32], &[0, 255, 0, 255, 0, 0, 0, 255]);
    assert_eq!(&actual[32..40], &[0, 0, 255, 255].repeat(2));
    assert_eq!(&actual[40..48], &[0, 255, 0, 255, 255, 255, 0, 255]);
    assert_eq!(&actual[48..56], &[255, 0, 255, 255].repeat(2));
    assert_eq!(&actual[56..64], &[0, 255, 0, 255, 255, 255, 0, 255]);
    assert_eq!(&actual[64..72], &[0, 255, 255, 255].repeat(2));
    assert_eq!(&actual[72..80], &[255, 255, 255, 255, 0, 255, 255, 255]);
    drop((programs, views, consumer, renderer, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

fn draw_triangle(renderer: &crate::gal::GalProducer) {
    let pipeline = renderer.pipeline();
    pipeline
        .set_viewports(&[vk::Viewport {
            width: 2.,
            height: 1.,
            max_depth: 1.,
            ..Default::default()
        }])
        .unwrap();
    pipeline
        .set_scissors(&[vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 2,
                height: 1,
            },
        }])
        .unwrap();
    // One triangle covering the whole viewport.
    let positions: Vec<u8> = [[-1f32, -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]]
        .into_iter()
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect();
    let vertices = renderer
        .create_buffer(positions.len() as i32, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(vertices, 0, &positions).unwrap();
    pipeline
        .set_vertex_buffers(&[crate::gal::VertexBuffer {
            binding: 0,
            range: BufferRange::new(vertices, 0, positions.len() as i32),
            stride: 16,
            rate: vk::VertexInputRate::VERTEX,
            divisor: 1,
        }])
        .unwrap();
    pipeline
        .set_vertex_attributes(&[crate::gal::VertexAttribute {
            location: 0,
            binding: 0,
            format: crate::Format::R32G32B32A32Float,
            offset: 0,
        }])
        .unwrap();
    pipeline
        .draw(crate::gal::Draw::Direct {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        })
        .unwrap();
}

/// One image bound to color slots 0 and 1 with full write masks, drawn with a
/// guest fragment shader that writes only target 0, takes the draw's color:
/// slot 1 has no fragment output and is left unbound instead of stopping the
/// renderer on the alias.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn alias_without_fragment_output_leaves_written_slot() {
    use crate::compute::ProgramSelection;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    // The fragment shader writes opaque red to target 0 only.
    let ticket = admit_demand(
        &compiler,
        maxwell_graphics::capture(device.capabilities().shader_host()),
    );
    let ProgramSelection::Linked(linked) = renderer.select_program(&ticket).unwrap() else {
        panic!("ready graphics metadata");
    };
    let pipeline = renderer.pipeline();
    pipeline.set_program(linked.program()).unwrap();
    let view = color_view(&renderer);
    pipeline
        .set_render_targets(
            &[0, 1].map(|slot| crate::gal::ColorTarget {
                slot,
                view: view.id(),
            }),
            None,
            [2, 1],
            1,
        )
        .unwrap();
    pipeline
        .set_color_masks([vk::ColorComponentFlags::RGBA; 8])
        .unwrap();
    draw_triangle(&renderer);
    let output = renderer
        .create_buffer(8, BufferAccess::HOST_MEMORY)
        .unwrap();
    pipeline
        .copy_texture_to_buffer(
            view.id(),
            BufferRange::new(output, 0, 8),
            [0; 3],
            [2, 1, 1],
            0,
            0,
        )
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 8];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(actual, [255, 0, 0, 255, 255, 0, 0, 255]);
    drop((linked, ticket, view, consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A mesh program without a task program draws a red triangle over the
/// whole target through `vkCmdDrawMeshTasksEXT`.
#[test]
#[ignore = "requires native shader objects, VK_EXT_mesh_shader and Khronos validation"]
fn mesh_draw_covers_the_target() {
    use crate::compute::ProgramSelection;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert!(
        device.capabilities().mesh_shaders.is_some(),
        "VK_EXT_mesh_shader"
    );
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let ticket = admit_demand(
        &compiler,
        mesh_graphics::red_triangle(
            maxwell_graphics::state(),
            device.capabilities().shader_host(),
            maxwell_graphics::policy(),
        ),
    );
    let ProgramSelection::Linked(linked) = renderer.select_program(&ticket).unwrap() else {
        panic!("ready mesh metadata");
    };
    let pipeline = renderer.pipeline();
    pipeline.set_program(linked.program()).unwrap();
    let view = color_view(&renderer);
    pipeline
        .set_render_targets(
            &[crate::gal::ColorTarget {
                slot: 0,
                view: view.id(),
            }],
            None,
            [2, 1],
            1,
        )
        .unwrap();
    pipeline
        .set_color_masks([vk::ColorComponentFlags::RGBA; 8])
        .unwrap();
    pipeline
        .set_viewports(&[vk::Viewport {
            width: 2.,
            height: 1.,
            max_depth: 1.,
            ..Default::default()
        }])
        .unwrap();
    pipeline
        .set_scissors(&[vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 2,
                height: 1,
            },
        }])
        .unwrap();
    pipeline
        .draw(crate::gal::Draw::MeshTasks { groups: 1 })
        .unwrap();
    let output = renderer
        .create_buffer(8, BufferAccess::HOST_MEMORY)
        .unwrap();
    pipeline
        .copy_texture_to_buffer(
            view.id(),
            BufferRange::new(output, 0, 8),
            [0; 3],
            [2, 1, 1],
            0,
            0,
        )
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    let mut actual = [0; 8];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(actual, [255, 0, 0, 255, 255, 0, 0, 255]);
    drop((linked, ticket, view, consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// IPA.IDX reads the complete AL2P address; direct IPA reads its immediate.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn indexed_interpolation_uses_the_complete_attribute_address() {
    use crate::compute::ProgramSelection;
    use jinnxd_shader::Stage;
    use maxwell_graphics::{EXIT, group, mov, stage, state};

    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let vertex = stage(
        Stage::Vertex,
        &[
            0xefd9_8000_0807_ff00,
            0xeff1_8000_0707_ff00,
            mov(4, 0.25f32.to_bits()),
            0xeff0_0000_0987_ff04,
            mov(4, 0.75f32.to_bits()),
            0xeff0_0000_1287_ff04,
            EXIT,
        ],
        state(),
        0,
        0,
    );
    let fragment = stage(
        Stage::Fragment,
        &[
            mov(10, 0),
            // AL2P P1, R12, R10, 0x98; IPA.IDX R0, a[R12], R1, P1.
            0xefa0_1000_0987_0a0c,
            mov(1, 1f32.to_bits()),
            0xe040_ffc9_0017_0c00,
            // Direct IPA R2, a[0x128], R1 reads the contrasting varying.
            0xe043_ff92_8017_ff02,
            mov(1, 0),
            mov(3, 1f32.to_bits()),
            EXIT,
        ],
        state(),
        15,
        0,
    );
    let ticket = admit_demand(
        &compiler,
        group(device.capabilities().shader_host(), vertex, fragment),
    );
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let ProgramSelection::Linked(linked) = renderer.select_program(&ticket).unwrap() else {
        panic!("ready graphics metadata");
    };
    let pipeline = renderer.pipeline();
    pipeline.set_program(linked.program()).unwrap();
    let view = color_view(&renderer);
    pipeline
        .set_render_targets(
            &[crate::gal::ColorTarget {
                slot: 0,
                view: view.id(),
            }],
            None,
            [2, 1],
            1,
        )
        .unwrap();
    draw_triangle(&renderer);
    let output = renderer
        .create_buffer(8, BufferAccess::HOST_MEMORY)
        .unwrap();
    pipeline
        .copy_texture_to_buffer(
            view.id(),
            BufferRange::new(output, 0, 8),
            [0; 3],
            [2, 1, 1],
            0,
            0,
        )
        .unwrap();
    renderer.close();
    while consumer.poll(&mut NoWindow).unwrap() {}
    let mut actual = [0; 8];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    assert_eq!(actual, [64, 0, 191, 255, 64, 0, 191, 255]);
    drop((linked, ticket, view, consumer, renderer, compiler, device));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
