use super::*;
use crate::gal::SyncSubmission;

struct PresentationBoundary {
    composition: Option<graphics::Draw>,
    upload: Option<Arc<graphics::NativeBuffer>>,
    failure: Option<crate::fault::FaultPoint>,
}
impl WindowPresenter for PresentationBoundary {
    fn drain(&mut self, _: &mut Queue) -> crate::Result<()> {
        Ok(())
    }
    fn present(
        &mut self,
        queue: &mut Queue,
        main: &mut impl crate::gal::PresentationCommands,
        texture: Arc<graphics::ImageView>,
        _: ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    ) -> crate::Result<()> {
        main.acquired(queue)?;
        let uploaded = if let Some(source) = &self.upload {
            let images = graphics::MemoryAllocationDomain::new(
                queue.device().clone(),
                graphics::MemoryPoolClass::OptimalImage,
                Default::default(),
            );
            let allocation =
                images.allocate_image_uninitialized(graphics::ImageInfo::color([1; 2]), &[])?;
            if matches!(self.failure, Some(crate::fault::FaultPoint::ImageView)) {
                crate::fault::fail_once(crate::fault::FaultPoint::ImageView);
            }
            Some(
                main.image_creation(|| unreachable!())?
                    .initialize_uploaded(
                        allocation,
                        &graphics::BufferRange::new(source.clone(), 0, 4)?,
                    )?,
            )
        } else {
            None
        };
        if matches!(self.failure, Some(crate::fault::FaultPoint::Submit)) {
            crate::fault::fail_once(crate::fault::FaultPoint::Submit);
        }
        main.before_submit(queue)?;
        let mut batch = graphics::RenderBatch::new(queue.device().clone());
        if let Some(draw) = self.composition.take() {
            batch.commands.push(graphics::RenderCommand::HelperRender {
                pass: graphics::RenderPass {
                    extent: [1; 2],
                    layers: 1,
                    colors: vec![graphics::ColorAttachment {
                        slot: 0,
                        view: texture,
                        clear: None,
                    }],
                    color_slots: 1,
                    depth_stencil: None,
                    draws: vec![draw],
                    transform_feedback: vec![],
                },
                queries: graphics::HelperQueryParticipation::Excluded,
            });
        }
        if let Some(view) = uploaded {
            batch.readbacks.push(view);
        }
        let result = batch.submit(queue)?.wait()?;
        if self.upload.is_some() {
            assert_eq!(result.readbacks[0], [17, 43, 91, 255]);
        }
        swap();
        Ok(())
    }
}

fn presentation_view(renderer: &crate::gal::GalProducer) -> crate::gal::TextureView {
    let texture = renderer
        .create_texture_with_view_formats(
            crate::gal::TextureInfo {
                image: graphics::ImageInfo::color([1; 2]),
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

fn report_samples(
    renderer: &crate::gal::GalProducer,
) -> crate::gal::CounterConsumer<graphics::CounterRead> {
    let (event, reader) = crate::gal::CounterEvent::new(graphics::CounterRead::default());
    renderer
        .register_counter_report(graphics::CounterKind::SamplesPassed, || {
            Ok::<_, crate::Error>(event)
        })
        .unwrap()
        .submit()
        .unwrap();
    reader
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn query_intervals_span_flushes_and_exclude_composition() {
    const SUBMISSIONS: u64 = 40;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler.clone()).unwrap();
    let program = uniform_sum_program(device.clone());
    let (handle, creation) = Program::pending_creation(None);
    creation.complete(Ok(program.clone()));
    handle.bind_renderer(&renderer.shared);
    renderer.pipeline().set_program(&handle).unwrap();
    let view = presentation_view(&renderer);
    let source = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    renderer.set_buffer_data(source, 0, &[0; 16]).unwrap();
    renderer
        .pipeline()
        .update_bindings(
            &mut program
                .info
                .declaration
                .descriptors
                .iter()
                .map(|declaration| DescriptorBinding {
                    set: declaration.set,
                    binding: declaration.binding,
                    elements: smallvec::smallvec![Binding::Buffer(BufferRange::new(source, 0, 16))],
                })
                .collect(),
        )
        .unwrap();
    renderer
        .pipeline()
        .set_viewports(&[vk::Viewport {
            width: 1.,
            height: 1.,
            max_depth: 1.,
            ..Default::default()
        }])
        .unwrap();
    renderer
        .pipeline()
        .set_scissors(&[vk::Rect2D {
            offset: Default::default(),
            extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
        }])
        .unwrap();
    renderer
        .pipeline()
        .set_render_targets(
            &[crate::gal::ColorTarget {
                slot: 0,
                view: view.id(),
            }],
            None,
            [1; 2],
            1,
        )
        .unwrap();
    let draw = |instances| {
        renderer
            .pipeline()
            .draw(crate::gal::Draw::Direct {
                vertices: 3,
                instances,
                first_vertex: 0,
                first_instance: 0,
            })
            .unwrap()
    };
    renderer
        .reset_counter(graphics::CounterKind::SamplesPassed)
        .unwrap();
    draw(3);
    for id in 1..=SUBMISSIONS {
        renderer.create_sync(id, SyncSubmission::Immediate).unwrap();
        if id < SUBMISSIONS {
            draw(1);
        }
    }
    renderer
        .create_sync(SUBMISSIONS + 1, SyncSubmission::Immediate)
        .unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());
    renderer.wait_sync(SUBMISSIONS + 1).unwrap();
    let mut predecessor = report_samples(&renderer);
    draw(2);
    renderer.flush_pending_query().unwrap();
    draw(1);
    assert!(consumer.poll(&mut NoWindow).unwrap());
    let mut state = graphics::RenderState::new([1; 2], 1);
    state.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    let program = consumer
        .renderer
        .state
        .bound_program
        .as_ref()
        .unwrap()
        .clone();
    let descriptors = program
        .info
        .declaration
        .descriptors
        .iter()
        .map(|declaration| {
            assert!(matches!(
                declaration.kind,
                vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
            ));
            let size = declaration.min_size.max(16);
            let buffer = renderer
                .buffer_domain()
                .upload(&vec![0; size as usize])
                .unwrap();
            graphics::DescriptorBinding {
                set: declaration.set,
                binding: declaration.binding,
                elements: vec![
                    graphics::DescriptorElement::Buffer(
                        graphics::BufferRange::new(buffer, 0, size).unwrap()
                    );
                    declaration.count as usize
                ],
            }
        })
        .collect::<Vec<_>>()
        .into();
    let mut presenter = PresentationBoundary {
        composition: Some(graphics::Draw {
            program,
            state,
            descriptors,
            vertex_buffers: vec![],
            attributes: vec![],
            push_constants: vec![],
            command: graphics::DrawCommand::Direct {
                vertices: 3,
                instances: 7,
                first_vertex: 0,
                first_instance: 0,
            },
        }),
        upload: None,
        failure: None,
    };
    renderer
        .window()
        .present(view.id(), ImageCrop::default(), || {})
        .unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    let mut across_presentation = report_samples(&renderer);
    renderer
        .window()
        .present(view.id(), ImageCrop::default(), || {})
        .unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    draw(1);
    let mut resumed = report_samples(&renderer);
    renderer
        .create_sync(SUBMISSIONS + 2, SyncSubmission::Immediate)
        .unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
    renderer.wait_sync(SUBMISSIONS + 2).unwrap();
    let context = renderer.counter_context();
    for (reader, expected) in [
        (&mut predecessor, SUBMISSIONS + 2),
        (&mut across_presentation, 3),
        (&mut resumed, 1),
    ] {
        let actual = reader
            .with_reader(&context, |mut reader| reader.poll().unwrap())
            .unwrap()
            .unwrap();
        let graphics::CounterStatus::Ready(actual) = actual else {
            panic!("completed query")
        };
        assert_eq!(actual.value, expected);
    }
    renderer.close();
    assert!(!consumer.poll(&mut presenter).unwrap());
    drop((
        predecessor,
        across_presentation,
        resumed,
        context,
        presenter,
        consumer,
        renderer,
        compiler,
        device,
    ));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn presentation_preload_pixels_and_failures_use_the_main_owner() {
    for (preload, failure) in [
        (true, None),
        (true, Some(crate::fault::FaultPoint::ImageView)),
        (true, Some(crate::fault::FaultPoint::Submit)),
        (false, Some(crate::fault::FaultPoint::Submit)),
    ] {
        let instance = Instance::new(&[], true).unwrap();
        let validation = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
        let view = presentation_view(&renderer);
        let upload = renderer.buffer_domain().upload(&[17, 43, 91, 255]).unwrap();
        let mut presenter = PresentationBoundary {
            composition: None,
            upload: preload.then_some(upload),
            failure,
        };
        renderer
            .window()
            .present(view.id(), ImageCrop::default(), || {})
            .unwrap();
        let result = consumer.poll(&mut presenter);
        if failure.is_some() {
            assert!(matches!(
                result,
                Err(crate::Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            ));
        } else {
            assert!(result.unwrap());
            renderer.close();
            assert!(!consumer.poll(&mut presenter).unwrap());
        }
        drop((presenter, consumer, renderer));
        assert!(
            validation.messages().is_empty(),
            "{:?}",
            validation.messages()
        );
    }
}

pub(super) fn present_without_draw(renderer: &crate::gal::GalProducer, consumer: &mut RenderLoop) {
    let view = presentation_view(renderer);
    let mut presenter = PresentationBoundary {
        composition: None,
        upload: None,
        failure: None,
    };
    renderer
        .window()
        .present(view.id(), ImageCrop::default(), || {})
        .unwrap();
    assert!(consumer.poll(&mut presenter).unwrap());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn polling_yields_between_continuously_queued_frames() {
    const FRAMES: usize = 16;
    struct StreamingPresenter {
        boundary: PresentationBoundary,
        queued: std::sync::mpsc::Receiver<()>,
        frames: usize,
    }
    impl WindowPresenter for StreamingPresenter {
        fn drain(&mut self, queue: &mut Queue) -> crate::Result<()> {
            self.boundary.drain(queue)
        }
        fn present(
            &mut self,
            queue: &mut Queue,
            main: &mut impl crate::gal::PresentationCommands,
            texture: Arc<graphics::ImageView>,
            crop: ImageCrop,
            swap: Box<dyn FnOnce() + Send>,
        ) -> crate::Result<()> {
            self.boundary.present(queue, main, texture, crop, swap)?;
            self.frames += 1;
            if self.frames < FRAMES {
                // Keep the next frame queued before this one returns.
                self.queued
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
            }
            Ok(())
        }
    }
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (renderer, mut consumer) = new_renderer(queue, compiler).unwrap();
    let view = presentation_view(&renderer);
    let (queued, receive) = std::sync::mpsc::channel();
    let producer = std::thread::spawn(move || {
        renderer.bind_gpu_thread();
        for _ in 0..FRAMES {
            renderer
                .window()
                .present(view.id(), ImageCrop::default(), || {})
                .unwrap();
            queued.send(()).unwrap();
        }
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let mut presenter = StreamingPresenter {
        boundary: PresentationBoundary {
            composition: None,
            upload: None,
            failure: None,
        },
        queued: receive,
        frames: 0,
    };
    assert!(consumer.poll(&mut presenter).unwrap());
    let first_poll_frames = presenter.frames;
    while presenter.frames < FRAMES {
        assert!(consumer.poll(&mut presenter).unwrap());
    }
    producer.join().unwrap();
    consumer.close();
    assert!(!consumer.poll(&mut presenter).unwrap());
    drop((presenter, consumer));
    assert_eq!(
        first_poll_frames, 1,
        "poll must return while a producer keeps frames queued"
    );
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
