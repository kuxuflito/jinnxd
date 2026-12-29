use crate::{
    Aspect, Error, Frame, Queue, Result,
    compute::{CompileRejectReason, ComputeCompiler},
    graphics::{
        EffectCommands, HelperCommands, HelperPipeline, ImageCreation, ImageInfo, ImageView,
        Postprocess, PostprocessKind, PostprocessPrepareError, PostprocessRect, PostprocessStatus,
        PostprocessTicket, QueueRecording, RenderCommand, RenderSubmission, SmaaQuality, ViewInfo,
    },
};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AntiAliasing {
    #[default]
    None,
    Fxaa,
    Smaa(SmaaQuality),
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScalingFilter {
    Nearest,
    #[default]
    Bilinear,
    Area,
    Fsr,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresentationSettings {
    pub anti_aliasing: AntiAliasing,
    pub scaling_filter: ScalingFilter,
    pub scaling_level: f32,
}
impl Default for PresentationSettings {
    fn default() -> Self {
        Self {
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_level: 80.0,
        }
    }
}
#[derive(Clone, Debug)]
pub enum PresentationEffectStatus {
    Disabled,
    Preparing,
    Ready,
    Unavailable(&'static str),
    Failed(Arc<Error>),
    Cancelled,
}
struct Preparation {
    kind: Option<PostprocessKind>,
    ticket: Option<PostprocessTicket>,
    ready: Option<Postprocess>,
    reconfigure: bool,
}
impl Preparation {
    fn new() -> Self {
        Self {
            kind: None,
            ticket: None,
            ready: None,
            reconfigure: false,
        }
    }
    fn poll(
        &mut self,
        compiler: &ComputeCompiler,
        kind: Option<PostprocessKind>,
        images: &Arc<crate::graphics::MemoryAllocationDomain>,
        staging: &Arc<crate::graphics::MemoryAllocationDomain>,
    ) -> std::result::Result<bool, PresentationEffectStatus> {
        if self.kind != kind {
            let reuse = matches!(
                (self.kind, kind),
                (
                    Some(PostprocessKind::Smaa { .. }),
                    Some(PostprocessKind::Smaa { .. })
                )
            );
            self.kind = kind;
            self.ticket = None;
            if !reuse {
                self.ready = None;
            }
            self.reconfigure = self.ready.is_some();
        }
        let Some(kind) = kind else { return Ok(true) };
        if self.ready.is_some() && !self.reconfigure {
            return Ok(true);
        }
        if self.ticket.is_none() {
            match Postprocess::prepare(compiler, kind, images.clone(), staging.clone()) {
                Ok(ticket) => self.ticket = Some(ticket),
                Err(PostprocessPrepareError::Compile(rejected)) => {
                    return match rejected.reason {
                        CompileRejectReason::Closed => Err(PresentationEffectStatus::Cancelled),
                        CompileRejectReason::InvalidInput => Err(
                            PresentationEffectStatus::Unavailable("presentation effect input"),
                        ),
                        _ => Ok(false),
                    };
                }
                Err(PostprocessPrepareError::Unsupported(reason)) => {
                    return Err(PresentationEffectStatus::Unavailable(reason));
                }
            }
        }
        match self.ticket.as_ref().unwrap().poll() {
            PostprocessStatus::Pending => Ok(false),
            PostprocessStatus::Ready(effect) => {
                if let Some(owner) = &mut self.ready {
                    owner
                        .reconfigure(effect)
                        .map_err(|error| PresentationEffectStatus::Failed(Arc::new(error)))?;
                } else {
                    self.ready = Some(effect);
                }
                self.reconfigure = false;
                self.ticket = None;
                Ok(true)
            }
            PostprocessStatus::Failed(error) => Err(PresentationEffectStatus::Failed(error)),
            PostprocessStatus::Cancelled => Err(PresentationEffectStatus::Cancelled),
        }
    }
}
struct Output {
    sampled: Arc<ImageView>,
    storage: Arc<ImageView>,
}
impl Output {
    fn new(
        images: &crate::graphics::MemoryAllocationDomain,
        creation: &mut ImageCreation<'_>,
        extent: [u32; 2],
        format: vk::Format,
    ) -> Result<Self> {
        let mut info = ImageInfo::color(extent);
        info.format = format;
        info.usage |= vk::ImageUsageFlags::STORAGE;
        let image = creation.allocate(images, info, &[vk::Format::R8G8B8A8_UNORM])?;
        let sampled = image.full_view()?;
        let storage = image.view_with_format(
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
            vk::Format::R8G8B8A8_UNORM,
        )?;
        Ok(Self { sampled, storage })
    }
    fn matches(&self, extent: [u32; 2], format: vk::Format) -> bool {
        self.sampled.extent() == [extent[0], extent[1], 1] && self.sampled.format() == format
    }
}
pub(super) struct EffectOutput<'a>(&'a Frame);
impl EffectOutput<'_> {
    pub(super) fn frame(&self) -> &Frame {
        self.0
    }
}
pub(super) enum Stage {
    Prepared {
        settings: PresentationSettings,
    },
    Compose {
        capture: bool,
    },
    Scale {
        settings: PresentationSettings,
        scaler: std::result::Result<bool, PresentationEffectStatus>,
    },
}
pub(super) enum Composition {
    Prepared {
        frame: Frame,
        settings: PresentationSettings,
    },
    Recorded,
    Game {
        frame: Frame,
        effect: bool,
        settings: PresentationSettings,
        scaler: std::result::Result<bool, PresentationEffectStatus>,
    },
    Ready(Frame),
}
pub(super) struct Effects {
    pub(super) compiler: Arc<ComputeCompiler>,
    images: Arc<crate::graphics::MemoryAllocationDomain>,
    staging: Arc<crate::graphics::MemoryAllocationDomain>,
    settings: PresentationSettings,
    aa: Preparation,
    scaler: Preparation,
    aa_output: [Option<Output>; 2],
    aa_source: Option<([u32; 2], vk::Format)>,
    scaled_output: [Option<Output>; 2],
    pending: VecDeque<RenderSubmission>,
    status: PresentationEffectStatus,
}
impl Effects {
    pub(super) fn new(
        compiler: Arc<ComputeCompiler>,
        settings: PresentationSettings,
        images: Arc<crate::graphics::MemoryAllocationDomain>,
        staging: Arc<crate::graphics::MemoryAllocationDomain>,
    ) -> Result<Self> {
        let mut owner = Self {
            compiler,
            images,
            staging,
            settings: PresentationSettings::default(),
            aa: Preparation::new(),
            scaler: Preparation::new(),
            aa_output: [None, None],
            aa_source: None,
            scaled_output: [None, None],
            pending: VecDeque::new(),
            status: PresentationEffectStatus::Disabled,
        };
        owner.configure(settings)?;
        Ok(owner)
    }
    pub(super) fn configure(&mut self, settings: PresentationSettings) -> Result<()> {
        if !settings.scaling_level.is_finite() {
            return Err(Error::Unsupported("presentation scaling level"));
        }
        if self.settings.anti_aliasing != settings.anti_aliasing
            || matches!(settings.anti_aliasing, AntiAliasing::Smaa(_))
        {
            if matches!(
                (self.settings.anti_aliasing, settings.anti_aliasing),
                (AntiAliasing::Smaa(_), AntiAliasing::Smaa(_))
            ) {
                self.aa.ticket = None;
                self.aa.reconfigure = self.aa.ready.is_some();
            } else {
                self.aa = Preparation::new();
            }
            self.aa_output = [None, None];
            self.aa_source = None;
        }
        if self.settings.scaling_filter != settings.scaling_filter {
            self.scaler = Preparation::new();
        }
        self.settings = settings;
        self.status = if settings.anti_aliasing == AntiAliasing::None
            && matches!(
                settings.scaling_filter,
                ScalingFilter::Nearest | ScalingFilter::Bilinear
            ) {
            PresentationEffectStatus::Disabled
        } else {
            PresentationEffectStatus::Preparing
        };
        Ok(())
    }
    pub(super) fn status(&self) -> PresentationEffectStatus {
        self.status.clone()
    }
    pub(super) fn pending(&self) -> bool {
        matches!(self.status, PresentationEffectStatus::Preparing)
    }
    fn retire(&mut self) -> Result<()> {
        while let Some(submission) = self.pending.front_mut() {
            let result = submission.try_complete()?;
            if result.is_none() {
                break;
            }
            self.pending.pop_front();
        }
        Ok(())
    }
    /// Completes accepted effect dispatches without waiting, so the source they
    /// read can be released. Prepared effect programs stay ready.
    pub(super) fn try_quiesce(&mut self) -> Result<bool> {
        self.retire()?;
        Ok(self.pending.is_empty())
    }
    /// Forgets the retired source's last frame and the outputs sized for it.
    /// The next frame allocates its own.
    pub(super) fn reset_source(&mut self) {
        for effect in [&mut self.aa, &mut self.scaler] {
            if let Some(effect) = &mut effect.ready {
                effect.release_source();
            }
        }
        self.aa_output = [None, None];
        self.scaled_output = [None, None];
        self.aa_source = None;
    }
    pub(super) fn finish_effect(&mut self, nonblocking: bool) -> Result<bool> {
        if nonblocking {
            self.retire()?;
        } else if let Some(submission) = self.pending.pop_back() {
            submission.wait()?;
            self.retire()?;
        }
        Ok(self.pending.is_empty())
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "effect recording needs the source frame, target configuration and retirement slot for this stage"
    )]
    pub(super) fn frame(
        &mut self,
        queue: &mut Queue,
        source: Frame,
        extent: [u32; 2],
        target_format: vk::Format,
        slot: usize,
        stage: Stage,
        target: &mut impl super::recording::FrameTarget,
    ) -> Result<Option<Composition>> {
        let mut output = source;
        let (settings, capture, prepared, scaling, resume) = match stage {
            Stage::Compose { capture } => {
                self.retire()?;
                (self.settings, capture, None, false, false)
            }
            Stage::Prepared { settings } => (settings, false, Some(Ok(true)), false, true),
            Stage::Scale { settings, scaler } => {
                self.retire()?;
                (settings, false, Some(scaler), true, false)
            }
        };
        let aa_kind = match if scaling {
            AntiAliasing::None
        } else {
            settings.anti_aliasing
        } {
            AntiAliasing::None => None,
            AntiAliasing::Fxaa => Some(PostprocessKind::Fxaa),
            AntiAliasing::Smaa(quality) => Some(PostprocessKind::Smaa {
                quality,
                extent: output.extent,
            }),
        };
        let scale_kind = match settings.scaling_filter {
            ScalingFilter::Area => Some(PostprocessKind::Area),
            ScalingFilter::Fsr => Some(PostprocessKind::Fsr),
            _ => None,
        };
        output.linear = settings.scaling_filter == ScalingFilter::Bilinear;
        if output.linear {
            linear(&output.view)?;
        }
        if aa_kind.is_none() && scale_kind.is_none() {
            self.status = if scaling {
                PresentationEffectStatus::Ready
            } else {
                PresentationEffectStatus::Disabled
            };
            return Ok(Some(Composition::Ready(output)));
        }
        let ready = if scaling || (resume && self.aa.kind == aa_kind && !self.aa.reconfigure) {
            Ok(true)
        } else {
            self.aa
                .poll(&self.compiler, aa_kind, &self.images, &self.staging)
        };
        let scaler = match prepared {
            Some(ready @ (Ok(true) | Err(_)))
                if self.scaler.kind == scale_kind && !self.scaler.reconfigure =>
            {
                ready
            }
            _ => self
                .scaler
                .poll(&self.compiler, scale_kind, &self.images, &self.staging),
        };
        if (aa_kind.is_some() || scale_kind == Some(PostprocessKind::Fsr))
            && !matches!(
                output.view.format(),
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
            )
        {
            self.status =
                PresentationEffectStatus::Unavailable("presentation effect source format");
            return Ok(Some(Composition::Ready(output)));
        }
        if aa_kind.is_some()
            && self.aa_source.is_some_and(|(extent, format)| {
                extent == output.extent && format != output.view.format()
            })
        {
            self.status = PresentationEffectStatus::Unavailable(
                "presentation AA creation-time format transition",
            );
            return Ok(Some(Composition::Ready(output)));
        }
        match ready {
            Ok(false) => {
                self.status = PresentationEffectStatus::Preparing;
                return Ok(Some(Composition::Ready(output)));
            }
            Err(status) => {
                self.status = status;
                return Ok(Some(Composition::Ready(output)));
            }
            Ok(true) => {}
        }
        if !capture {
            match scaler {
                Ok(false) => {
                    self.status = PresentationEffectStatus::Preparing;
                    return Ok(Some(Composition::Ready(output)));
                }
                Err(status) => {
                    self.status = status;
                    return Ok(Some(Composition::Ready(output)));
                }
                Ok(true) => {}
            }
        }
        if !capture && !target.ready()? {
            return Ok(Some(if scaling {
                Composition::Game {
                    frame: output,
                    effect: false,
                    settings,
                    scaler,
                }
            } else {
                Composition::Prepared {
                    frame: output,
                    settings,
                }
            }));
        }
        let mut recording = QueueRecording::new(queue, &self.staging);
        if !scaling && let Some(aa) = &mut self.aa.ready {
            aa.initialize(&mut EffectRecording {
                recording: &mut recording,
                target,
            })?;
            if self
                .aa_source
                .is_none_or(|(extent, _)| extent != output.extent)
            {
                self.aa_output = [None, None];
                self.aa_source = Some((output.extent, output.view.format()));
            }
            let cached = &mut self.aa_output[slot];
            if cached
                .as_ref()
                .is_none_or(|view| !view.matches(output.extent, output.view.format()))
            {
                *cached = Some(Output::new(
                    &self.images,
                    &mut target.image_creation(|| recording.image_creation())?,
                    output.extent,
                    output.view.format(),
                )?);
            }
            let view = cached.as_ref().unwrap();
            aa.anti_alias(
                &mut EffectRecording {
                    recording: &mut recording,
                    target,
                },
                output.view.clone(),
                view.storage.clone(),
            )?;
            output.view = view.sampled.clone();
        }
        if capture {
            let effect = self.aa.ready.is_some();
            let submissions = if effect {
                recording.finish_before_submit(|queue| target.effect_capture(queue))
            } else {
                recording.finish()
            };
            self.pending.extend(submissions?);
            return Ok(Some(Composition::Game {
                frame: output,
                effect,
                settings,
                scaler,
            }));
        }
        self.status = PresentationEffectStatus::Ready;
        if let Some(scaler) = &mut self.scaler.ready {
            // Sampling SRGB bytes before writing an SRGB target preserves helper
            // code values. A UNORM target instead samples those bytes as UNORM.
            let format = match target_format {
                vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_SRGB,
                _ => vk::Format::R8G8B8A8_UNORM,
            };
            let cached = &mut self.scaled_output[slot];
            if cached
                .as_ref()
                .is_none_or(|view| !view.matches(extent, format))
            {
                *cached = Some(Output::new(
                    &self.images,
                    &mut target.image_creation(|| recording.image_creation())?,
                    extent,
                    format,
                )?);
            }
            let view = cached.as_ref().unwrap();
            recording.record(RenderCommand::ClearColor {
                view: view.sampled.clone(),
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })?;
            let (input, destination) = rectangles(&output, extent)?;
            match settings.scaling_filter {
                ScalingFilter::Area => scaler.area(
                    &mut EffectRecording {
                        recording: &mut recording,
                        target,
                    },
                    output.view.clone(),
                    view.storage.clone(),
                    input,
                    destination,
                )?,
                ScalingFilter::Fsr => scaler.fsr(
                    &mut EffectRecording {
                        recording: &mut recording,
                        target,
                    },
                    output.view.clone(),
                    view.storage.clone(),
                    input,
                    destination,
                    settings.scaling_level,
                )?,
                _ => unreachable!(),
            }
            output = Frame::full(view.sampled.clone())?.with_aspect(Aspect::Stretch)?;
        }
        self.pending
            .extend(recording.finish_before_submit(|queue| {
                target.record_effect(queue, EffectOutput(&output))
            })?);
        Ok(Some(Composition::Recorded))
    }
}
struct EffectRecording<'a, 'queue, T> {
    recording: &'a mut QueueRecording<'queue>,
    target: &'a mut T,
}
impl<T: super::recording::FrameTarget> HelperCommands for EffectRecording<'_, '_, T> {
    fn device(&self) -> &Arc<crate::Device> {
        self.recording.device()
    }
    fn record(&mut self, command: RenderCommand) -> Result<()> {
        self.recording.record(command)
    }
    fn finish_helper(&mut self) {
        self.recording.finish_helper();
    }
    fn parameters(&mut self, words: &[u32]) -> Result<crate::graphics::BufferRange> {
        self.recording.parameters(words)
    }
    fn render_access(&mut self) -> Option<&mut crate::graphics::RenderAccess> {
        self.recording.render_access()
    }
}
impl<T: super::recording::FrameTarget> EffectCommands for EffectRecording<'_, '_, T> {
    fn record_on(&mut self, command: RenderCommand, pipeline: &mut HelperPipeline) -> Result<()> {
        self.recording.record_on(command, pipeline)
    }
    fn image_creation(&mut self) -> Result<ImageCreation<'_>> {
        self.target
            .image_creation(|| self.recording.image_creation())
    }
}
fn linear(view: &ImageView) -> Result<()> {
    let device = view.image().device();
    let properties = unsafe {
        device
            .instance
            .raw
            .get_physical_device_format_properties(device.physical, view.format())
    };
    if !properties
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    {
        return Err(Error::Unsupported("presentation linear sampling format"));
    }
    Ok(())
}
fn rectangles(frame: &Frame, extent: [u32; 2]) -> Result<(PostprocessRect, PostprocessRect)> {
    let [x, y, w, h] = frame.crop;
    let (bounds, [width, height]) = frame.destination_bounds(extent);
    if width == 0 || height == 0 {
        return Err(Error::Unsupported("presentation scaled aspect extent"));
    }
    let [x1, y1, x2, y2] = bounds.map(|value| value as i32);
    Ok((
        PostprocessRect {
            x1: x as i32,
            x2: (x + w) as i32,
            y1: y as i32,
            y2: (y + h) as i32,
        },
        PostprocessRect {
            x1: if frame.flip[0] { x2 } else { x1 },
            x2: if frame.flip[0] { x1 } else { x2 },
            y1: if frame.flip[1] { y1 } else { y2 },
            y2: if frame.flip[1] { y2 } else { y1 },
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device, Instance, Queue,
        compute::CompileLimits,
        graphics::{DescriptorElement, EffectCommands, HelperPipeline},
    };
    use std::time::{Duration, Instant};

    fn upload(
        queue: &mut Queue,
        size: [u32; 2],
        bytes: &[u8],
    ) -> Result<Arc<crate::graphics::NativeImage>> {
        let images = allocations(
            queue.device().clone(),
            crate::graphics::MemoryPoolClass::OptimalImage,
        );
        let staging = allocations(
            queue.device().clone(),
            crate::graphics::MemoryPoolClass::Buffer,
        );
        images.upload_rgba_for_startup(&staging, queue, size, bytes)
    }
    fn allocations(
        device: Arc<Device>,
        class: crate::graphics::MemoryPoolClass,
    ) -> Arc<crate::graphics::MemoryAllocationDomain> {
        Arc::new(crate::graphics::MemoryAllocationDomain::new(
            device,
            class,
            Default::default(),
        ))
    }
    #[derive(Default)]
    struct Standalone {
        frame: Option<Frame>,
    }
    impl super::super::recording::FrameTarget for Standalone {
        fn ready(&mut self) -> Result<bool> {
            Ok(true)
        }
        fn effect_capture(&mut self, _: &mut Queue) -> Result<()> {
            Ok(())
        }
        fn record_effect(&mut self, _: &mut Queue, output: EffectOutput<'_>) -> Result<()> {
            self.frame = Some(output.frame().clone());
            Ok(())
        }
    }
    fn drive(effects: &mut Effects, queue: &mut Queue, source: &Frame) -> Frame {
        let end = Instant::now() + Duration::from_secs(20);
        let mut target = Standalone::default();
        loop {
            if let Some(Composition::Recorded) = effects
                .frame(
                    queue,
                    source.clone(),
                    [64, 64],
                    vk::Format::B8G8R8A8_SRGB,
                    0,
                    Stage::Compose { capture: false },
                    &mut target,
                )
                .unwrap()
                && matches!(effects.status, PresentationEffectStatus::Ready)
            {
                return target.frame.take().unwrap();
            }
            assert!(Instant::now() < end);
            std::thread::yield_now();
        }
    }
    /// The commands an effect issues, collected instead of recorded.
    struct Issued<'a> {
        creation: QueueRecording<'a>,
        staging: Arc<crate::graphics::MemoryAllocationDomain>,
        commands: Vec<RenderCommand>,
    }
    impl HelperCommands for Issued<'_> {
        fn device(&self) -> &Arc<Device> {
            self.staging.device()
        }
        fn record(&mut self, command: RenderCommand) -> Result<()> {
            self.commands.push(command);
            Ok(())
        }
        fn finish_helper(&mut self) {}
        fn parameters(&mut self, words: &[u32]) -> Result<crate::graphics::BufferRange> {
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
            crate::graphics::BufferRange::new(self.staging.upload(&bytes)?, 0, bytes.len() as u64)
        }
        fn render_access(&mut self) -> Option<&mut crate::graphics::RenderAccess> {
            None
        }
    }
    impl EffectCommands for Issued<'_> {
        fn image_creation(&mut self) -> Result<ImageCreation<'_>> {
            self.creation.image_creation()
        }
        fn record_on(&mut self, command: RenderCommand, _: &mut HelperPipeline) -> Result<()> {
            self.record(command)
        }
    }
    fn lookup(effects: &mut Effects, source: &Frame, queue: &mut Queue) -> Arc<ImageView> {
        let destination = effects.aa_output[0].as_ref().unwrap().storage.clone();
        let mut issued = Issued {
            creation: QueueRecording::new(queue, &effects.staging),
            staging: effects.staging.clone(),
            commands: Vec::new(),
        };
        effects
            .aa
            .ready
            .as_mut()
            .unwrap()
            .anti_alias(&mut issued, source.view.clone(), destination)
            .unwrap();
        issued
            .commands
            .iter()
            .find_map(|command| {
                let RenderCommand::Dispatch(draw) = command else {
                    return None;
                };
                draw.descriptors.iter().find_map(|(_, binding, elements)| {
                    if binding != 3 {
                        return None;
                    }
                    let DescriptorElement::Image { view, .. } = &elements[0] else {
                        return None;
                    };
                    (view.extent() == [160, 560, 1]).then(|| view.clone())
                })
            })
            .unwrap()
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and validation layers"]
    fn smaa_settings_and_extent_reuse_uploaded_lookup_resources() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let bytes: Vec<_> = [128, 64, 32, 255]
            .into_iter()
            .cycle()
            .take(64 * 64 * 4)
            .collect();
        let image = upload(&mut queue, [64, 64], &bytes).unwrap();
        let source = Frame::full(image.full_view().unwrap()).unwrap();
        let settings = PresentationSettings {
            anti_aliasing: AntiAliasing::Smaa(SmaaQuality::High),
            ..Default::default()
        };
        let mut effects = Effects::new(
            compiler.clone(),
            settings,
            allocations(
                device.clone(),
                crate::graphics::MemoryPoolClass::OptimalImage,
            ),
            allocations(device.clone(), crate::graphics::MemoryPoolClass::Buffer),
        )
        .unwrap();
        let initial = drive(&mut effects, &mut queue, &source);
        let table = lookup(&mut effects, &source, &mut queue);
        let same_extent = drive(&mut effects, &mut queue, &source);
        assert!(Arc::ptr_eq(&initial.view, &same_extent.view));
        effects.configure(settings).unwrap();
        let recreated = drive(&mut effects, &mut queue, &source);
        assert!(
            !Arc::ptr_eq(&initial.view, &recreated.view),
            "source quality setter must recreate scratch/output"
        );
        assert!(
            Arc::ptr_eq(&table, &lookup(&mut effects, &source, &mut queue)),
            "quality must preserve uploaded lookup images"
        );
        effects
            .configure(PresentationSettings {
                anti_aliasing: AntiAliasing::Smaa(SmaaQuality::Low),
                ..settings
            })
            .unwrap();
        let low = drive(&mut effects, &mut queue, &source);
        assert!(!Arc::ptr_eq(&recreated.view, &low.view));
        assert!(Arc::ptr_eq(
            &table,
            &lookup(&mut effects, &source, &mut queue)
        ));
        let bytes: Vec<_> = [128, 64, 32, 255]
            .into_iter()
            .cycle()
            .take(128 * 64 * 4)
            .collect();
        let resized = upload(&mut queue, [128, 64], &bytes).unwrap();
        let resized = Frame::full(resized.full_view().unwrap()).unwrap();
        let output = drive(&mut effects, &mut queue, &resized);
        assert_eq!(output.view.extent(), [128, 64, 1]);
        assert!(
            Arc::ptr_eq(&table, &lookup(&mut effects, &resized, &mut queue)),
            "extent must preserve uploaded lookup images"
        );
        let mut info = ImageInfo::color([128, 64]);
        info.format = vk::Format::R8G8B8A8_SRGB;
        let changed = crate::image_fixture::create(&queue, info, &[], false).unwrap();
        let changed = Frame::full(changed.full_view().unwrap()).unwrap();
        let fallback = effects
            .frame(
                &mut queue,
                changed.clone(),
                [64, 64],
                vk::Format::B8G8R8A8_SRGB,
                0,
                Stage::Compose { capture: false },
                &mut Standalone::default(),
            )
            .unwrap()
            .unwrap();
        let Composition::Ready(fallback) = fallback else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(&fallback.view, &changed.view));
        assert!(matches!(
            effects.status(),
            PresentationEffectStatus::Unavailable(
                "presentation AA creation-time format transition"
            )
        ));
        assert!(Arc::ptr_eq(
            &table,
            &lookup(&mut effects, &resized, &mut queue)
        ));
        compiler.close();
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan shader objects and validation layers"]
    fn cancelled_effects_return_source_without_output_allocation() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let compiler =
            Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
        let image = upload(&mut queue, [1, 1], &[128, 64, 32, 255]).unwrap();
        let source = Frame::full(image.full_view().unwrap()).unwrap();
        let mut effects = Effects::new(
            compiler.clone(),
            PresentationSettings {
                anti_aliasing: AntiAliasing::Fxaa,
                ..Default::default()
            },
            allocations(
                device.clone(),
                crate::graphics::MemoryPoolClass::OptimalImage,
            ),
            allocations(device.clone(), crate::graphics::MemoryPoolClass::Buffer),
        )
        .unwrap();
        compiler.close();
        let frame = effects
            .frame(
                &mut queue,
                source.clone(),
                [64, 64],
                vk::Format::B8G8R8A8_SRGB,
                0,
                Stage::Compose { capture: false },
                &mut Standalone::default(),
            )
            .unwrap()
            .unwrap();
        let Composition::Ready(frame) = frame else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(&frame.view, &source.view));
        assert!(matches!(
            effects.status(),
            PresentationEffectStatus::Cancelled
        ));
        assert!(!effects.pending());
        assert!(effects.aa_output.iter().all(Option::is_none));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
