use super::{
    BufferRange, DescriptorElement, ImageView, NativeBuffer, NativeBufferView, NativeSampler,
};
use ash::vk;
use std::sync::Arc;

pub(in crate::graphics) mod maxwell;
mod templates;
mod updater;
pub(crate) use maxwell::DeclaredView;
pub(crate) use templates::DescriptorTemplates;
pub(crate) use updater::{
    BufferBindingRef, DescriptorRef, DescriptorSetUpdater, DriverElement, check_buffer_range,
    resolve_driver_element,
};
pub(super) use updater::{DescriptorResolver, FeedbackHazards, PreparedDescriptors, RetainedArray};

/// One descriptor of template data. Every member is Vulkan POD. A template
/// reads only the member matching its declaration; union alignment and
/// stride cover buffer, image and view infos.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union TemplateElement {
    buffer: vk::DescriptorBufferInfo,
    image: vk::DescriptorImageInfo,
    view: vk::BufferView,
}
// Texture writes without a template read image infos in place.
const _: () = assert!(size_of::<TemplateElement>() == size_of::<vk::DescriptorImageInfo>());
/// A descriptor element as it is resolved, borrowed from the bound
/// references or the defaults.
#[derive(Clone, Copy)]
pub(in crate::graphics) enum ElementRef<'a> {
    Buffer(&'a BufferRange),
    AbsentBuffer(Option<&'a Arc<NativeBuffer>>),
    TexelBuffer(&'a Arc<NativeBufferView>),
    NullTexelBuffer,
    Sampler(&'a Arc<NativeSampler>),
    Image {
        view: &'a Arc<ImageView>,
        sampler: Option<&'a Arc<NativeSampler>>,
    },
}
impl<'a> ElementRef<'a> {
    pub(in crate::graphics) fn of(element: &'a DescriptorElement) -> Self {
        match element {
            DescriptorElement::Buffer(range) => Self::Buffer(range),
            DescriptorElement::AbsentBuffer(buffer) => Self::AbsentBuffer(buffer.as_ref()),
            DescriptorElement::EmptyBuffer(_) => Self::AbsentBuffer(None),
            DescriptorElement::TexelBuffer(view) => Self::TexelBuffer(view),
            DescriptorElement::NullTexelBuffer => Self::NullTexelBuffer,
            DescriptorElement::Sampler(sampler) => Self::Sampler(sampler),
            DescriptorElement::Image { view, sampler } => Self::Image {
                view,
                sampler: sampler.as_ref(),
            },
        }
    }
}
impl TemplateElement {
    /// Reads the image/sampler descriptor info variant.
    ///
    /// # Safety
    /// The caller must guarantee this element was initialized as an image or sampler descriptor.
    pub(crate) unsafe fn image_info(self) -> vk::DescriptorImageInfo {
        // SAFETY: Caller guarantees the `image` union variant is active.
        unsafe { self.image }
    }
    /// Padding-free cache key for this descriptor element according to its Vulkan descriptor type.
    ///
    /// # Safety
    /// The caller must guarantee this element was initialized for `kind`.
    pub(crate) unsafe fn cache_key(self, kind: vk::DescriptorType) -> [u64; 3] {
        use ash::vk::Handle;
        match kind {
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                // SAFETY: Caller guarantees the `buffer` union variant is active for buffer kinds.
                let info = unsafe { self.buffer };
                [info.buffer.as_raw(), info.offset, info.range]
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                // SAFETY: The caller guarantees that `view` is the active union variant for
                // texel buffer kinds.
                let view = unsafe { self.view };
                [view.as_raw(), 0, 0]
            }
            _ => {
                // SAFETY: The caller guarantees that `image` is the active union variant for
                // image and sampler kinds.
                let info = unsafe { self.image };
                [
                    info.sampler.as_raw(),
                    info.image_view.as_raw(),
                    info.image_layout.as_raw() as u64,
                ]
            }
        }
    }
    /// The descriptor of `element`, with buffers at their source range.
    pub(super) fn of(element: ElementRef<'_>) -> Self {
        match element {
            ElementRef::AbsentBuffer(buffer) => Self {
                buffer: absent_buffer_info(buffer),
            },
            ElementRef::Buffer(range) => Self::buffer(range),
            ElementRef::TexelBuffer(view) => Self { view: view.handle },
            ElementRef::NullTexelBuffer => Self {
                view: vk::BufferView::null(),
            },
            ElementRef::Sampler(sampler) => Self {
                image: vk::DescriptorImageInfo::default().sampler(sampler.handle),
            },
            ElementRef::Image { view, sampler } => Self {
                image: vk::DescriptorImageInfo::default()
                    .image_view(view.handle)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .sampler(sampler.map_or(vk::Sampler::null(), |sampler| sampler.handle)),
            },
        }
    }
    pub(super) fn buffer(range: &BufferRange) -> Self {
        Self {
            buffer: vk::DescriptorBufferInfo::default()
                .buffer(range.buffer.inner.handle)
                .offset(range.offset)
                .range(range.size),
        }
    }
}
/// The buffer info of a buffer binding nothing is bound to: `buffer` whole, or none.
pub(crate) fn absent_buffer_info(buffer: Option<&Arc<NativeBuffer>>) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default()
        .buffer(buffer.map_or(vk::Buffer::null(), |buffer| buffer.inner.handle))
        .offset(0)
        .range(vk::WHOLE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::super::{DescriptorBinding, DescriptorElement, ShaderProgram};
    use ash::vk;
    use std::sync::Arc;
    #[test]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    fn descriptor_readback_and_layout_cache_survive_eviction() {
        use super::super::{BufferRange, DescriptorDeclaration, ShaderLayout, StageSource};
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let words: Vec<u32> = include_bytes!("../../tests/shaders/specialization.comp.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let source =
            unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into()) }.unwrap();
        let program = ShaderProgram::new(
            device.clone(),
            vec![source.clone()],
            ShaderLayout {
                descriptors: vec![DescriptorDeclaration {
                    set: 0,
                    binding: 0,
                    kind: vk::DescriptorType::STORAGE_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 8,
                }],
                push_constants: vec![],
            },
        )
        .unwrap();
        let compatible = ShaderProgram::new(
            device.clone(),
            vec![source.clone()],
            program.info.declaration.clone(),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&program.descriptors, &compatible.descriptors));
        let buffer = upload_domain.upload(&[77; 8]).unwrap();
        let replacement = upload_domain.upload(&[33; 8]).unwrap();
        let mut batch = super::super::RenderBatch::new(device.clone());
        batch.commands.push(super::super::RenderCommand::Dispatch(
            super::super::Dispatch {
                program: compatible.clone(),
                descriptors: vec![DescriptorBinding {
                    set: 0,
                    binding: 0,
                    elements: vec![DescriptorElement::Buffer(BufferRange {
                        buffer: replacement.clone(),
                        offset: 0,
                        size: 8,
                    })],
                }]
                .into(),
                push_constants: vec![],
                command: super::super::DispatchCommand::Direct { groups: [1, 1, 1] },
            },
        ));
        batch.submit(&mut queue).unwrap().wait().unwrap();
        assert_eq!(buffer.staging_buffer().read().unwrap(), vec![77; 8]);
        assert_eq!(replacement.staging_buffer().read().unwrap(), vec![0; 8]);
        let declaration = program.info.declaration.clone();
        let allocator = Arc::downgrade(&program.descriptors);
        drop((program, compatible));
        assert!(
            allocator.upgrade().is_some(),
            "device retains warmed layout after program eviction"
        );
        let program = ShaderProgram::new(device.clone(), vec![source], declaration).unwrap();
        assert!(Arc::ptr_eq(
            &allocator.upgrade().unwrap(),
            &program.descriptors
        ));
        drop((replacement, buffer, upload_domain, program, queue, device));
        assert!(
            allocator.upgrade().is_none(),
            "device teardown releases layout cache"
        );
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    fn buffer_order_sets_program(device: &Arc<crate::Device>) -> Arc<ShaderProgram> {
        use super::super::{DescriptorDeclaration, ShaderLayout, StageSource};
        use rspirv::{binary::Assemble, dr::Operand, spirv::Decoration};
        let words = include_bytes!("../../tests/shaders/buffer-order.comp.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut module = rspirv::dr::load_words(words).unwrap();
        // Give the maintained shader's three bindings their own descriptor sets.
        let bindings: std::collections::HashMap<_, _> = module
            .annotations
            .iter()
            .filter_map(|annotation| match annotation.operands.as_slice() {
                [
                    Operand::IdRef(id),
                    Operand::Decoration(Decoration::Binding),
                    Operand::LiteralBit32(binding),
                ] => Some((*id, *binding)),
                _ => None,
            })
            .collect();
        for annotation in &mut module.annotations {
            if let [
                Operand::IdRef(id),
                Operand::Decoration(Decoration::DescriptorSet),
                set,
            ] = annotation.operands.as_mut_slice()
            {
                *set = Operand::LiteralBit32(bindings[&*id]);
            }
        }
        // SAFETY: Only DescriptorSet decorations change; the shader sums two
        // vec4 inputs into the declared writable output.
        let source =
            unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, module.assemble().into()) }
                .unwrap();
        ShaderProgram::new(
            device.clone(),
            vec![source],
            ShaderLayout {
                descriptors: [
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                ]
                .into_iter()
                .enumerate()
                .map(|(index, kind)| DescriptorDeclaration {
                    set: index as u32,
                    binding: index as u32,
                    kind,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 16,
                })
                .collect(),
                push_constants: vec![],
            },
        )
        .unwrap()
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    fn contiguous_and_sparse_sets_preserve_compute_inputs() {
        use super::super::{
            BindingsRef, BufferRange, DispatchCommand, DispatchRef, MemoryAllocationDomain,
            MemoryPoolClass, RenderRecorder,
        };
        use crate::resources::FencePurpose;
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let program = buffer_order_sets_program(&device);
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let buffer = |words: [u32; 4]| {
            staging
                .upload(
                    &words
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
        };
        let input = buffer([2, 3, 4, 5]);
        let uniforms = [buffer([1, 2, 3, 4]), buffer([10, 20, 30, 40])];
        let outputs = [buffer([0; 4]), buffer([0; 4])];
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        let command = DispatchCommand::Direct { groups: [1; 3] };
        for index in 0..2 {
            let bindings = [(0, &uniforms[index]), (1, &input), (2, &outputs[index])];
            for (set, buffer) in bindings {
                if index == 1 && set == 1 {
                    continue;
                }
                let element =
                    DescriptorElement::Buffer(BufferRange::new(buffer.clone(), 0, 16).unwrap());
                let reference = if set == 2 {
                    super::DescriptorRef::Written(element)
                } else {
                    super::DescriptorRef::Element(element)
                };
                recorder
                    .descriptors()
                    .graphics()
                    .set_binding(set, set, std::iter::once(Ok(reference)))
                    .unwrap();
            }
            recorder
                .dispatch_resolving(
                    DispatchRef {
                        program: &program,
                        descriptors: BindingsRef::Renderer,
                        push_constants: &[],
                        command: &command,
                    },
                    crate::gal::BindPoint::Graphics,
                    &staging,
                    None,
                )
                .unwrap();
        }
        recorder.submit(&mut queue).unwrap().wait().unwrap();
        for (output, expected) in outputs.iter().zip([[3u32, 5, 7, 9], [12, 23, 34, 45]]) {
            assert_eq!(
                output.staging_buffer().read().unwrap(),
                expected
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>()
            );
        }
        drop((
            outputs, uniforms, input, staging, program, queue, device, instance,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    #[test]
    #[ignore = "requires Vulkan shader objects, push descriptors and Khronos validation"]
    fn pushed_uniforms_follow_binding_program_and_layout_changes() {
        use super::super::{
            BufferRange, ColorAttachment, DescriptorDeclaration, Draw, DrawCommand, ImageInfo,
            LayoutKind, NativeBuffer, ProgramMetadata, RenderBatch, RenderCommand, RenderPass,
            RenderState, ShaderLayout, StageSource,
        };
        use crate::descriptor_pool::LayoutBinding;
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let source = |stage, bytes: &[u8]| {
            // SAFETY: Maintained test shaders match the uniform layout below.
            unsafe {
                StageSource::new(
                    stage,
                    bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect(),
                )
            }
            .unwrap()
        };
        let sources = vec![
            source(
                vk::ShaderStageFlags::VERTEX,
                include_bytes!("../../shaders/fullscreen.vert.spv"),
            ),
            source(
                vk::ShaderStageFlags::FRAGMENT,
                include_bytes!("../../tests/shaders/uniform-sum.frag.spv"),
            ),
        ];
        // The fragment shader reads uniform bindings 0 and 1. A second program
        // also uses binding 2; both declare the same vertex and fragment
        // uniform ranges.
        let layout = |bindings: u32| ShaderLayout {
            descriptors: (0..bindings)
                .map(|binding| DescriptorDeclaration {
                    set: 0,
                    binding,
                    kind: vk::DescriptorType::UNIFORM_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::FRAGMENT,
                    min_size: 16,
                })
                .collect(),
            push_constants: vec![],
        };
        let guest = |bindings: u32| {
            ShaderProgram::create(
                device.clone(),
                sources.clone(),
                Arc::new(ProgramMetadata::new(
                    layout(bindings),
                    vec![],
                    None,
                    None,
                    None,
                )),
                LayoutKind::Guest {
                    declared: (0..37)
                        .map(|binding| LayoutBinding {
                            set: 0,
                            binding,
                            kind: vk::DescriptorType::UNIFORM_BUFFER,
                            count: 1,
                            stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        })
                        .collect(),
                    buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                },
                None,
            )
            .unwrap()
        };
        let (first, second) = (guest(2), guest(3));
        let helper = ShaderProgram::new(device.clone(), sources.clone(), layout(2)).unwrap();
        assert!(first.descriptors.pushes(0) && !helper.descriptors.pushes(0));
        assert!(Arc::ptr_eq(&first.descriptors, &second.descriptors));
        let color = |value: [f32; 4]| {
            upload_domain
                .upload(
                    &value
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
        };
        let red = color([1., 0., 0., 1.]);
        let green = color([0., 1., 0., 0.]);
        let blue = color([0., 0., 1., 1.]);
        let zero = color([0.; 4]);
        let view = crate::image_fixture::create(&queue, ImageInfo::color([5, 1]), &[], false)
            .unwrap()
            .full_view()
            .unwrap();
        let draw = |pixel: i32, program: &Arc<ShaderProgram>, uniforms: &[&Arc<NativeBuffer>]| {
            let mut state = RenderState::new([5, 1], 1);
            state.scissors[0].offset.x = pixel;
            state.scissors[0].extent.width = 1;
            Draw {
                program: program.clone(),
                state,
                descriptors: uniforms
                    .iter()
                    .zip(0..)
                    .map(|(&uniform, binding)| DescriptorBinding {
                        set: 0,
                        binding,
                        elements: vec![DescriptorElement::Buffer(
                            BufferRange::new(uniform.clone(), 0, 16).unwrap(),
                        )],
                    })
                    .collect::<Vec<_>>()
                    .into(),
                vertex_buffers: vec![],
                attributes: vec![],
                push_constants: vec![],
                command: DrawCommand::Direct {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            }
        };
        // Changed bindings, a program with other uniform usage on the same
        // layout entry, an allocated uniform set disturbing the push, then the
        // push repeated in full.
        let draws = vec![
            draw(0, &first, &[&red, &zero]),
            draw(1, &first, &[&red, &green]),
            draw(2, &second, &[&blue, &green, &red]),
            draw(3, &helper, &[&red, &zero]),
            draw(4, &first, &[&blue, &green]),
        ];
        let mut batch = RenderBatch::new(device.clone());
        batch.commands.push(RenderCommand::HelperRender {
            pass: RenderPass {
                extent: [5, 1],
                layers: 1,
                color_slots: 1,
                colors: vec![ColorAttachment {
                    slot: 0,
                    view: view.clone(),
                    clear: Some(vk::ClearColorValue { float32: [0.; 4] }),
                }],
                depth_stencil: None,
                draws,
                transform_feedback: vec![],
            },
            queries: super::super::HelperQueryParticipation::Included,
        });
        batch.readbacks.push(view.clone());
        let result = batch.submit(&mut queue).unwrap().wait().unwrap();
        let pixels = [[255, 0, 0, 255], [255, 255, 0, 255], [0, 255, 255, 255]];
        let [red, yellow, cyan] = pixels.map(Vec::from);
        assert_eq!(
            result.readbacks[0],
            [red.clone(), yellow, cyan.clone(), red, cyan].concat()
        );
        drop((
            result,
            view,
            first,
            second,
            helper,
            upload_domain,
            queue,
            device,
            instance,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    #[test]
    #[ignore = "requires Vulkan shader objects, push descriptors and Khronos validation"]
    fn a_draw_that_records_nothing_leaves_its_sets_to_the_next_draw() {
        use super::super::{
            BufferRange, ColorAttachment, DescriptorDeclaration, Draw, DrawCommand, ImageInfo,
            LayoutKind, MemoryAllocationDomain, MemoryPoolClass, ProgramMetadata, RenderBatch,
            RenderCommand, RenderPass, RenderState, ShaderLayout, StageSource,
            submission::RenderRecorder,
        };
        use crate::{descriptor_pool::LayoutBinding, resources::FencePurpose};
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let source = |stage, bytes: &[u8]| {
            // SAFETY: Maintained test shaders match the uniform layout below.
            unsafe {
                StageSource::new(
                    stage,
                    bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect(),
                )
            }
            .unwrap()
        };
        // A guest program pushes its uniform set where the device allows it.
        let program = ShaderProgram::create(
            device.clone(),
            vec![
                source(
                    vk::ShaderStageFlags::VERTEX,
                    include_bytes!("../../shaders/fullscreen.vert.spv"),
                ),
                source(
                    vk::ShaderStageFlags::FRAGMENT,
                    include_bytes!("../../tests/shaders/uniform-sum.frag.spv"),
                ),
            ],
            Arc::new(ProgramMetadata::new(
                ShaderLayout {
                    descriptors: (0..2)
                        .map(|binding| DescriptorDeclaration {
                            set: 0,
                            binding,
                            kind: vk::DescriptorType::UNIFORM_BUFFER,
                            count: 1,
                            stages: vk::ShaderStageFlags::FRAGMENT,
                            min_size: 16,
                        })
                        .collect(),
                    push_constants: vec![],
                },
                vec![],
                None,
                None,
                None,
            )),
            LayoutKind::Guest {
                declared: (0..37)
                    .map(|binding| LayoutBinding {
                        set: 0,
                        binding,
                        kind: vk::DescriptorType::UNIFORM_BUFFER,
                        count: 1,
                        stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    })
                    .collect(),
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            },
            None,
        )
        .unwrap();
        let uniform = |value: [f32; 4]| {
            staging
                .upload(
                    &value
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
        };
        let (red, zero) = (uniform([1., 0., 0., 1.]), uniform([0.; 4]));
        let view = crate::image_fixture::create(&queue, ImageInfo::color([1, 1]), &[], false)
            .unwrap()
            .full_view()
            .unwrap();
        let draw = |vertices| Draw {
            program: program.clone(),
            state: RenderState::new([1, 1], 1),
            descriptors: [&red, &zero]
                .iter()
                .zip(0..)
                .map(|(&uniform, binding)| DescriptorBinding {
                    set: 0,
                    binding,
                    elements: vec![DescriptorElement::Buffer(
                        BufferRange::new(uniform.clone(), 0, 16).unwrap(),
                    )],
                })
                .collect::<Vec<_>>()
                .into(),
            vertex_buffers: vec![],
            attributes: vec![],
            push_constants: vec![],
            command: DrawCommand::Direct {
                vertices,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        };
        let pass = |draws| RenderPass {
            extent: [1, 1],
            layers: 1,
            color_slots: 1,
            colors: vec![ColorAttachment {
                slot: 0,
                view: view.clone(),
                clear: Some(vk::ClearColorValue { float32: [0.; 4] }),
            }],
            depth_stencil: None,
            draws,
            transform_feedback: vec![],
        };
        // The renderer's draws read the references bound to its pipeline:
        // the skipped first draw leaves the sets they dirtied to the next.
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        for (uniform, binding) in [&red, &zero].into_iter().zip(0..) {
            let element =
                DescriptorElement::Buffer(BufferRange::new(uniform.clone(), 0, 16).unwrap());
            recorder
                .descriptors()
                .graphics()
                .set_binding(
                    0,
                    binding,
                    std::iter::once(Ok(super::DescriptorRef::Element(element))),
                )
                .unwrap();
        }
        for vertices in [0, 3] {
            let draw = draw(vertices);
            let mut borrowed = draw.borrow();
            borrowed.descriptors = super::super::BindingsRef::Renderer;
            let owned = pass(vec![]);
            let mut pass = owned.borrow();
            pass.draws = super::super::DrawsRef::Borrowed(std::slice::from_ref(&borrowed));
            recorder.draw(pass, &staging).unwrap();
        }
        recorder.submit(&mut queue).unwrap().wait().unwrap();
        let mut batch = RenderBatch::new(device.clone());
        batch.readbacks.push(view.clone());
        let result = batch.submit(&mut queue).unwrap().wait().unwrap();
        assert_eq!(result.readbacks[0], [255, 0, 0, 255]);
        // A helper pass with a skipped draw before a recorded one.
        let mut batch = RenderBatch::new(device.clone());
        batch.commands.push(RenderCommand::HelperRender {
            pass: pass(vec![draw(0), draw(3)]),
            queries: super::super::HelperQueryParticipation::Included,
        });
        batch.readbacks.push(view.clone());
        let result = batch.submit(&mut queue).unwrap().wait().unwrap();
        assert_eq!(result.readbacks[0], [255, 0, 0, 255]);
        drop((
            result, view, red, zero, program, staging, queue, device, instance,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
