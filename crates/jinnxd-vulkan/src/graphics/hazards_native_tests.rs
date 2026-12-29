use super::*;
use crate::{Instance, graphics::*};
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::*,
};

fn source(stage: vk::ShaderStageFlags, bytes: &[u8]) -> StageSource {
    unsafe {
        StageSource::new(
            stage,
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
                .into(),
        )
    }
    .unwrap()
}
fn image_program(device: Arc<Device>, write: bool, fragment: bool) -> Arc<ShaderProgram> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let float = b.type_float(32, None);
    let vector = b.type_vector(float, 4);
    let int = b.type_int(32, 1);
    let coordinate_type = b.type_vector(int, 2);
    let zero = b.constant_bit32(int, 0);
    let coordinate = b.constant_composite(coordinate_type, [zero; 2]);
    let image_type = b.type_image(float, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Rgba8, None);
    let image_pointer = b.type_pointer(None, StorageClass::UniformConstant, image_type);
    let image = b.variable(image_pointer, None, StorageClass::UniformConstant, None);
    b.decorate(image, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(image, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let storage = if fragment {
        StorageClass::Output
    } else {
        StorageClass::StorageBuffer
    };
    let output_pointer = b.type_pointer(None, storage, vector);
    let output = if write {
        None
    } else if fragment {
        let output = b.variable(output_pointer, None, storage, None);
        b.decorate(output, Decoration::Location, [Operand::LiteralBit32(0)]);
        Some(output)
    } else {
        let block = b.type_struct([vector]);
        b.decorate(block, Decoration::Block, []);
        b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let pointer = b.type_pointer(None, storage, block);
        let output = b.variable(pointer, None, storage, None);
        b.decorate(
            output,
            Decoration::DescriptorSet,
            [Operand::LiteralBit32(0)],
        );
        b.decorate(output, Decoration::Binding, [Operand::LiteralBit32(1)]);
        Some(output)
    };
    let fzero = b.constant_bit32(float, 0f32.to_bits());
    let one = b.constant_bit32(float, 1f32.to_bits());
    let red = b.constant_composite(vector, [one, fzero, fzero, one]);
    let function = b.type_function(void, []);
    let main = b
        .begin_function(void, None, FunctionControl::NONE, function)
        .unwrap();
    if fragment {
        b.entry_point(ExecutionModel::Fragment, main, "main", [output.unwrap()]);
        b.execution_mode(main, ExecutionMode::OriginUpperLeft, []);
    } else {
        b.entry_point(ExecutionModel::GLCompute, main, "main", []);
        b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]);
    }
    b.begin_block(None).unwrap();
    let loaded = b.load(image_type, None, image, None, []).unwrap();
    if write {
        b.image_write(loaded, coordinate, red, None, []).unwrap();
    } else {
        let value = b
            .image_read(vector, None, loaded, coordinate, None, [])
            .unwrap();
        let pointer = if fragment {
            output.unwrap()
        } else {
            b.access_chain(output_pointer, None, output.unwrap(), [zero])
                .unwrap()
        };
        b.store(pointer, value, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    let stage = if fragment {
        vk::ShaderStageFlags::FRAGMENT
    } else {
        vk::ShaderStageFlags::COMPUTE
    };
    let mut stages = vec![];
    if fragment {
        stages.push(source(
            vk::ShaderStageFlags::VERTEX,
            include_bytes!("../../shaders/fullscreen.vert.spv"),
        ));
    }
    stages.push(unsafe { StageSource::new(stage, b.module().assemble().into()) }.unwrap());
    let mut descriptors = vec![DescriptorDeclaration {
        set: 0,
        binding: 0,
        kind: vk::DescriptorType::STORAGE_IMAGE,
        count: 1,
        stages: stage,
        min_size: 0,
    }];
    if !write && !fragment {
        descriptors.push(DescriptorDeclaration {
            set: 0,
            binding: 1,
            kind: vk::DescriptorType::STORAGE_BUFFER,
            count: 1,
            stages: stage,
            min_size: 16,
        });
    }
    ShaderProgram::with_guest_barriers(
        ShaderProgram::new(
            device,
            stages,
            ShaderLayout {
                descriptors,
                push_constants: vec![],
            },
        )
        .unwrap(),
    )
}
fn image_binding(view: Arc<ImageView>) -> DescriptorBinding {
    DescriptorBinding {
        set: 0,
        binding: 0,
        elements: vec![DescriptorElement::Image {
            view,
            sampler: None,
        }],
    }
}
fn pass(
    program: Arc<ShaderProgram>,
    descriptors: Vec<DescriptorBinding>,
    view: Arc<ImageView>,
    push_constants: Vec<PushConstants>,
) -> RenderCommand {
    RenderCommand::HelperRender {
        pass: RenderPass {
            extent: [1, 1],
            layers: 1,
            color_slots: 1,
            colors: vec![ColorAttachment {
                slot: 0,
                view,
                clear: None,
            }],
            depth_stencil: None,
            transform_feedback: vec![],
            draws: vec![Draw {
                program,
                descriptors: descriptors.into(),
                state: RenderState::new([1, 1], 1),
                vertex_buffers: vec![],
                attributes: vec![],
                push_constants,
                command: DrawCommand::Direct {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }],
        },
        queries: crate::graphics::HelperQueryParticipation::Included,
    }
}
#[test]
#[ignore = "requires Vulkan shader objects and synchronization validation"]
fn image_writes_transfers_and_multiple_readers_preserve_pixels() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let upload_domain = crate::graphics::MemoryAllocationDomain::new(
        device.clone(),
        crate::graphics::MemoryPoolClass::Buffer,
        Default::default(),
    );
    let view = || {
        crate::image_fixture::create(
            &queue,
            ImageInfo {
                usage: ImageInfo::color([1, 1]).usage | vk::ImageUsageFlags::STORAGE,
                ..ImageInfo::color([1, 1])
            },
            &[],
            false,
        )
        .unwrap()
        .full_view()
        .unwrap()
    };
    let original = view();
    let copied = view();
    let rendered = view();
    let output = upload_domain.upload(&[0; 16]).unwrap();
    let mut batch = RenderBatch::new(device.clone());
    batch.commands.extend([
        RenderCommand::Dispatch(Dispatch {
            program: image_program(device.clone(), true, false),
            descriptors: vec![image_binding(original.clone())].into(),
            push_constants: vec![],
            command: DispatchCommand::Direct { groups: [1, 1, 1] },
        }),
        RenderCommand::CopyImage {
            source: original.clone(),
            destination: copied.clone(),
        },
        pass(
            image_program(device.clone(), false, true),
            vec![image_binding(copied.clone())],
            rendered.clone(),
            vec![],
        ),
        RenderCommand::Dispatch(Dispatch {
            program: image_program(device.clone(), false, false),
            descriptors: vec![
                image_binding(copied.clone()),
                DescriptorBinding {
                    set: 0,
                    binding: 1,
                    elements: vec![DescriptorElement::Buffer(
                        BufferRange::new(output.clone(), 0, 16).unwrap(),
                    )],
                },
            ]
            .into(),
            push_constants: vec![],
            command: DispatchCommand::Direct { groups: [1, 1, 1] },
        }),
    ]);
    batch.readbacks.push(rendered.clone());
    let result = batch.submit(&mut queue).unwrap().wait().unwrap();
    assert_eq!(result.readbacks[0], [255, 0, 0, 255]);
    assert_eq!(
        output.staging_buffer().read().unwrap(),
        [1f32, 0., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    drop((
        result,
        output,
        original,
        copied,
        rendered,
        upload_domain,
        queue,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
#[test]
#[ignore = "requires Vulkan shader objects and synchronization validation"]
fn descriptor_storage_read_orders_attachment_overwrite() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let input = crate::image_fixture::create(
        &queue,
        ImageInfo {
            usage: ImageInfo::color([1, 1]).usage | vk::ImageUsageFlags::STORAGE,
            ..ImageInfo::color([1, 1])
        },
        &[],
        false,
    )
    .unwrap()
    .full_view()
    .unwrap();
    let target = crate::image_fixture::create(
        &queue,
        ImageInfo {
            usage: ImageInfo::color([1, 1]).usage | vk::ImageUsageFlags::STORAGE,
            ..ImageInfo::color([1, 1])
        },
        &[],
        false,
    )
    .unwrap()
    .full_view()
    .unwrap();
    let bindings = [BoundImage {
        image: input.image.clone(),
        stages: vk::PipelineStageFlags::FRAGMENT_SHADER,
    }];
    let mut state = BarrierState::default();
    // SAFETY: The fixture owns the canonical main queue.
    state.bindings(
        &bindings,
        crate::graphics::render_access(None, &mut queue).unwrap(),
    );
    state.image_access(
        &input,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        true,
        // SAFETY: The fixture owns the canonical main queue.
        crate::graphics::render_access(None, &mut queue).unwrap(),
    );
    let barrier = &state.image_barriers[0];
    assert!(
        barrier
            .source
            .contains(vk::PipelineStageFlags::FRAGMENT_SHADER)
    );
    assert!(
        barrier
            .native
            .src_access_mask
            .contains(vk::AccessFlags::SHADER_READ)
    );
    assert_eq!(barrier.native.image, input.image.handle);
    assert_eq!(
        barrier.native.subresource_range.level_count,
        input.image.info.mip_levels
    );
    assert_eq!(
        barrier.native.subresource_range.layer_count,
        input.image.info.layers
    );
    let mut initialize = RenderBatch::new(device.clone());
    initialize.commands.push(RenderCommand::ClearColor {
        view: input.clone(),
        color: vk::ClearColorValue {
            float32: [1., 0., 0., 1.],
        },
    });
    initialize.submit(&mut queue).unwrap().wait().unwrap();
    let solid = ShaderProgram::new(
        device.clone(),
        vec![
            source(
                vk::ShaderStageFlags::VERTEX,
                include_bytes!("../../shaders/fullscreen.vert.spv"),
            ),
            source(
                vk::ShaderStageFlags::FRAGMENT,
                include_bytes!("../../shaders/overlay.frag.spv"),
            ),
        ],
        ShaderLayout {
            descriptors: vec![],
            push_constants: vec![
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .size(16),
            ],
        },
    )
    .unwrap();
    let mut batch = RenderBatch::new(device.clone());
    batch.commands.extend([
        pass(
            image_program(device.clone(), false, true),
            vec![image_binding(input.clone())],
            target.clone(),
            vec![],
        ),
        pass(
            solid,
            vec![],
            input.clone(),
            vec![PushConstants {
                stages: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                bytes: [0f32, 1., 0., 1.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            }],
        ),
    ]);
    batch.readbacks.extend([target.clone(), input.clone()]);
    let result = batch.submit(&mut queue).unwrap().wait().unwrap();
    assert_eq!(result.readbacks[0], [255, 0, 0, 255]);
    assert_eq!(result.readbacks[1], [0, 255, 0, 255]);
    drop((
        result, bindings, state, input, target, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
