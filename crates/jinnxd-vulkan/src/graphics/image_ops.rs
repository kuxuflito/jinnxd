use super::*;
use crate::{
    Device, Error, Result,
    compute::{ComputeCompiler, Priority, ProgramCompileTicket, ProgramSource, ProgramStatus},
};
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageHelperKind {
    PlanarToGuest,
    ReinterpretWidening,
    ReinterpretShortening,
    ColorResolveConsole,
    ColorFromMs,
    DepthFromMs,
    StencilFromMs,
    ColorFromMs1x,
    DepthFromMs1x,
    StencilFromMs1x,
    ColorToMs,
    DepthToMs,
    StencilToMs,
    ClearFloat,
    ClearSint,
    ClearUint,
    ClearDepthStencil,
    ColorBlit,
    ColorBlitMs,
    DepthBlit,
    DepthBlitMs,
    StencilBlit,
    StencilBlitMs,
}

/// Transfers between a guest's single-sample grid and its native multisample image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SampleCopy {
    ToMultisample,
    FromMultisample,
    FromSingleSample,
}
impl SampleCopy {
    /// The unpacking shader's sampler must match the physical source sample count.
    pub fn from_native(samples: vk::SampleCountFlags) -> Self {
        if samples == vk::SampleCountFlags::TYPE_1 {
            Self::FromSingleSample
        } else {
            Self::FromMultisample
        }
    }
    /// The primary shader and the stencil shader of a combined depth/stencil transfer.
    pub fn helpers(
        self,
        aspects: vk::ImageAspectFlags,
    ) -> (ImageHelperKind, Option<ImageHelperKind>) {
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            let stencil = aspects
                .contains(vk::ImageAspectFlags::STENCIL)
                .then(|| self.helper(vk::ImageAspectFlags::STENCIL));
            (self.helper(vk::ImageAspectFlags::DEPTH), stencil)
        } else {
            (self.helper(aspects), None)
        }
    }
    fn helper(self, aspect: vk::ImageAspectFlags) -> ImageHelperKind {
        use ImageHelperKind::*;
        match (aspect, self) {
            (vk::ImageAspectFlags::DEPTH, Self::ToMultisample) => DepthToMs,
            (vk::ImageAspectFlags::DEPTH, Self::FromMultisample) => DepthFromMs,
            (vk::ImageAspectFlags::DEPTH, Self::FromSingleSample) => DepthFromMs1x,
            (vk::ImageAspectFlags::STENCIL, Self::ToMultisample) => StencilToMs,
            (vk::ImageAspectFlags::STENCIL, Self::FromMultisample) => StencilFromMs,
            (vk::ImageAspectFlags::STENCIL, Self::FromSingleSample) => StencilFromMs1x,
            (_, Self::ToMultisample) => ColorToMs,
            (_, Self::FromMultisample) => ColorFromMs,
            (_, Self::FromSingleSample) => ColorFromMs1x,
        }
    }
}

/// Guest depth/stencil encodings produced from planar readback data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PlanarGuestMode {
    EmulatedD24S8 = 0,
    Z32S8 = 1,
    NativeD24S8 = 2,
    NativeD24 = 3,
}
impl PlanarGuestMode {
    fn bytes(self) -> u64 {
        if self == Self::Z32S8 { 8 } else { 4 }
    }
}
impl ImageHelperKind {
    pub(crate) const COUNT: usize = Self::StencilBlitMs as usize + 1;
    pub(crate) fn supported(device: &Device) -> Vec<Self> {
        use ImageHelperKind::*;
        let stencil_export = device.capabilities().shader_stencil_export;
        let sample_rate = device.features().sample_rate_shading != 0;
        let mut kinds = vec![
            PlanarToGuest,
            ColorBlit,
            DepthBlit,
            ReinterpretWidening,
            ReinterpretShortening,
            ColorFromMs,
            ColorFromMs1x,
            DepthFromMs,
            DepthFromMs1x,
            ClearFloat,
            ClearSint,
            ClearUint,
            ClearDepthStencil,
        ];
        // The console resolve writes an unformatted storage image.
        if device.features().shader_storage_image_write_without_format != 0 {
            kinds.push(ColorResolveConsole);
        }
        if stencil_export {
            kinds.extend([StencilBlit, StencilFromMs, StencilFromMs1x]);
        }
        if sample_rate {
            kinds.extend([ColorBlitMs, DepthBlitMs, ColorToMs, DepthToMs]);
            if stencil_export {
                kinds.extend([StencilBlitMs, StencilToMs]);
            }
        }
        kinds
    }

    fn is_from_ms(self) -> bool {
        matches!(
            self,
            Self::ColorFromMs
                | Self::DepthFromMs
                | Self::StencilFromMs
                | Self::ColorFromMs1x
                | Self::DepthFromMs1x
                | Self::StencilFromMs1x
        )
    }
    fn single_sample_from_ms(self) -> bool {
        matches!(
            self,
            Self::ColorFromMs1x | Self::DepthFromMs1x | Self::StencilFromMs1x
        )
    }
    fn sample_copy(self) -> bool {
        self.to_ms() || self.is_from_ms()
    }
    fn to_ms(self) -> bool {
        matches!(self, Self::ColorToMs | Self::DepthToMs | Self::StencilToMs)
    }
    fn reinterpret(self) -> bool {
        matches!(
            self,
            Self::ReinterpretWidening | Self::ReinterpretShortening
        )
    }
    /// Selects a clear program for the view's component type.
    pub(crate) fn color_clear(view: &ImageView) -> Self {
        if !view.integer_color() {
            Self::ClearFloat
        } else if super::transfer::signed_integer(view.format()) {
            Self::ClearSint
        } else {
            Self::ClearUint
        }
    }
    fn clear(self) -> bool {
        matches!(
            self,
            Self::ClearFloat | Self::ClearSint | Self::ClearUint | Self::ClearDepthStencil
        )
    }
    fn depth(self) -> bool {
        matches!(
            self,
            Self::DepthBlit
                | Self::DepthBlitMs
                | Self::DepthToMs
                | Self::DepthFromMs
                | Self::DepthFromMs1x
        )
    }
    fn stencil(self) -> bool {
        matches!(
            self,
            Self::StencilBlit
                | Self::StencilBlitMs
                | Self::StencilToMs
                | Self::StencilFromMs
                | Self::StencilFromMs1x
        )
    }
    fn multisampled(self) -> bool {
        matches!(
            self,
            Self::ColorBlitMs
                | Self::DepthBlitMs
                | Self::StencilBlitMs
                | Self::ColorToMs
                | Self::DepthToMs
                | Self::StencilToMs
        )
    }
}
#[derive(Debug)]
pub(crate) enum ImageHelperPrepareError {
    Unsupported(&'static str),
    Compile,
}
/// Nearest and linear samplers created once and shared by every image helper.
pub(crate) struct HelperSamplers {
    nearest: Arc<NativeSampler>,
    linear: Arc<NativeSampler>,
}
impl HelperSamplers {
    pub(crate) fn new(device: &Arc<crate::Device>) -> Result<Arc<Self>> {
        // Clamp to the edges and sample level zero only.
        let sampler = |filter| {
            NativeSampler::new(
                device.clone(),
                &SamplerInfo {
                    mag: filter,
                    min: filter,
                    lod: [0.0, 0.0],
                    ..Default::default()
                },
            )
        };
        Ok(Arc::new(Self {
            nearest: sampler(vk::Filter::NEAREST)?,
            linear: sampler(vk::Filter::LINEAR)?,
        }))
    }
}
/// Pending captures remain owned by the caller. Polling never submits GPU work.
pub(crate) struct ImageHelperTicket {
    ticket: ProgramCompileTicket,
    kind: ImageHelperKind,
    staging: Arc<super::MemoryAllocationDomain>,
    samplers: Arc<HelperSamplers>,
}
impl ImageHelperTicket {
    fn poll(&self) -> ProgramStatus {
        self.ticket.poll()
    }
    fn try_ready(&self) -> Option<ImageHelper> {
        match self.poll() {
            ProgramStatus::Ready(program) => Some(self.helper(Some(program))),
            _ => None,
        }
    }
    /// A failed program keeps a helper that validates arguments but emits no
    /// commands. Its blits, clears and conversions write nothing; processing
    /// continues after the compiler logs the failure.
    fn try_unlinked(&self) -> Option<ImageHelper> {
        matches!(self.poll(), ProgramStatus::Failed(_)).then(|| self.helper(None))
    }
    fn helper(&self, program: Option<Arc<ShaderProgram>>) -> ImageHelper {
        ImageHelper {
            program: OnceLock::from(match program {
                Some(program) => ProgramStatus::Ready(program),
                None => self.poll(),
            }),
            ticket: Mutex::new(None),
            device: self.staging.device().clone(),
            kind: self.kind,
            staging: self.staging.clone(),
            samplers: self.samplers.clone(),
        }
    }
    pub(crate) fn into_pending_helper(self) -> ImageHelper {
        if let Some(helper) = self.try_ready().or_else(|| self.try_unlinked()) {
            return helper;
        }

        ImageHelper {
            program: OnceLock::new(),
            ticket: Mutex::new(Some(self.ticket)),
            device: self.staging.device().clone(),
            kind: self.kind,
            staging: self.staging,
            samplers: self.samplers,
        }
    }
}
/// An image helper prepared by compilation workers that captures native draws.
pub(crate) struct ImageHelper {
    /// A failed program keeps an unlinked helper, whose uses skip native work.
    program: OnceLock<ProgramStatus>,
    // Consumer and background queue operations can share one helper. Only
    // the first use takes its ticket; completed uses read the immutable result.
    ticket: Mutex<Option<ProgramCompileTicket>>,
    device: Arc<crate::Device>,
    kind: ImageHelperKind,
    staging: Arc<super::MemoryAllocationDomain>,
    samplers: Arc<HelperSamplers>,
}
impl ImageHelper {
    fn program(&self) -> Result<Option<&Arc<ShaderProgram>>> {
        let status = self.program.get_or_init(|| {
            let ticket = self.ticket.lock().unwrap().take().unwrap();
            ticket.wait()
        });
        match status {
            ProgramStatus::Ready(program) => Ok(Some(program)),
            ProgramStatus::Failed(_) => Ok(None),
            ProgramStatus::Cancelled => {
                Err(Error::Unsupported("image helper compilation cancelled"))
            }
            ProgramStatus::CaptureRequired(_) => Err(Error::Unsupported(
                "trusted image helper requested guest capture",
            )),
            ProgramStatus::Pending => unreachable!("helper wait completes the compiler job"),
        }
    }
    pub(crate) fn kind(&self) -> ImageHelperKind {
        self.kind
    }

    pub(crate) fn prepare(
        compiler: &ComputeCompiler,
        kind: ImageHelperKind,
        staging: Arc<super::MemoryAllocationDomain>,
        samplers: Arc<HelperSamplers>,
    ) -> std::result::Result<ImageHelperTicket, ImageHelperPrepareError> {
        let device = compiler
            .native_device()
            .ok_or(ImageHelperPrepareError::Unsupported(
                "native image helpers require a device",
            ))?;
        if staging.class() != super::MemoryPoolClass::Buffer
            || !Arc::ptr_eq(staging.device(), device)
        {
            return Err(ImageHelperPrepareError::Unsupported(
                "image helper staging owner",
            ));
        }
        if kind.stencil() && !device.capabilities().shader_stencil_export {
            return Err(ImageHelperPrepareError::Unsupported(
                "shader stencil export",
            ));
        }
        if kind.multisampled() && device.features().sample_rate_shading == 0 {
            return Err(ImageHelperPrepareError::Unsupported(
                "sample-rate image helper shading",
            ));
        }
        if kind.reinterpret()
            || matches!(
                kind,
                ImageHelperKind::PlanarToGuest
                    | ImageHelperKind::ColorFromMs
                    | ImageHelperKind::ColorFromMs1x
                    | ImageHelperKind::ColorResolveConsole
            )
        {
            return Self::prepare_compute(compiler, kind, staging, samplers);
        }
        let vertex = if kind.sample_copy() {
            include_bytes!("../../shaders/image-helpers/to-ms.vert.spv").as_slice()
        } else if kind.clear() {
            include_bytes!("../../shaders/image-helpers/clear.vert.spv").as_slice()
        } else {
            include_bytes!("../../shaders/image-helpers/blit.vert.spv").as_slice()
        };
        let fragment = match kind {
            ImageHelperKind::DepthFromMs => {
                include_bytes!("../../shaders/image-helpers/from-ms-depth.frag.spv").as_slice()
            }
            ImageHelperKind::StencilFromMs => {
                include_bytes!("../../shaders/image-helpers/from-ms-stencil.frag.spv").as_slice()
            }
            ImageHelperKind::DepthFromMs1x => {
                include_bytes!("../../shaders/image-helpers/from-ms-1x-depth.frag.spv").as_slice()
            }
            ImageHelperKind::StencilFromMs1x => {
                include_bytes!("../../shaders/image-helpers/from-ms-1x-stencil.frag.spv").as_slice()
            }
            ImageHelperKind::PlanarToGuest
            | ImageHelperKind::ColorFromMs
            | ImageHelperKind::ColorFromMs1x
            | ImageHelperKind::ColorResolveConsole => unreachable!(),
            ImageHelperKind::ColorToMs => {
                include_bytes!("../../shaders/image-helpers/to-ms-color.frag.spv").as_slice()
            }
            ImageHelperKind::DepthToMs => {
                include_bytes!("../../shaders/image-helpers/to-ms-depth.frag.spv").as_slice()
            }
            ImageHelperKind::StencilToMs => {
                include_bytes!("../../shaders/image-helpers/to-ms-stencil.frag.spv").as_slice()
            }
            ImageHelperKind::ReinterpretWidening | ImageHelperKind::ReinterpretShortening => {
                unreachable!()
            }
            ImageHelperKind::ClearFloat => {
                include_bytes!("../../shaders/image-helpers/clear-float.frag.spv").as_slice()
            }
            ImageHelperKind::ClearSint => {
                include_bytes!("../../shaders/image-helpers/clear-sint.frag.spv").as_slice()
            }
            ImageHelperKind::ClearUint => {
                include_bytes!("../../shaders/image-helpers/clear-uint.frag.spv").as_slice()
            }
            ImageHelperKind::ClearDepthStencil => {
                include_bytes!("../../shaders/image-helpers/clear-depth-stencil.frag.spv")
                    .as_slice()
            }
            ImageHelperKind::ColorBlit => {
                include_bytes!("../../shaders/image-helpers/blit-color.frag.spv").as_slice()
            }
            ImageHelperKind::ColorBlitMs => {
                include_bytes!("../../shaders/image-helpers/blit-color-ms.frag.spv").as_slice()
            }
            ImageHelperKind::DepthBlit => {
                include_bytes!("../../shaders/image-helpers/blit-depth.frag.spv").as_slice()
            }
            ImageHelperKind::DepthBlitMs => {
                include_bytes!("../../shaders/image-helpers/blit-depth-ms.frag.spv").as_slice()
            }
            ImageHelperKind::StencilBlit => {
                include_bytes!("../../shaders/image-helpers/blit-stencil.frag.spv").as_slice()
            }
            ImageHelperKind::StencilBlitMs => {
                include_bytes!("../../shaders/image-helpers/blit-stencil-ms.frag.spv").as_slice()
            }
        };
        let mut descriptors = vec![DescriptorDeclaration {
            set: 0,
            binding: if kind.sample_copy() { 0 } else { 1 },
            kind: vk::DescriptorType::UNIFORM_BUFFER,
            count: 1,
            stages: if kind.sample_copy() {
                vk::ShaderStageFlags::FRAGMENT
            } else {
                vk::ShaderStageFlags::VERTEX
            },
            min_size: 16,
        }];
        if !kind.clear() {
            descriptors.push(DescriptorDeclaration {
                set: 2,
                binding: 0,
                kind: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                count: 1,
                stages: vk::ShaderStageFlags::FRAGMENT,
                min_size: 0,
            });
        }
        // These embedded modules declare only the captured layout. Optional
        // sample-rate and stencil-export features were admitted above.
        let stages = [
            (vk::ShaderStageFlags::VERTEX, vertex),
            (vk::ShaderStageFlags::FRAGMENT, fragment),
        ]
        .into_iter()
        .map(|(stage, bytes)| unsafe {
            StageSource::new(
                stage,
                bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect(),
            )
            .expect("maintained image helper stage")
        })
        .collect();
        let source = unsafe {
            ProgramSource::new(
                stages,
                ShaderLayout {
                    descriptors,
                    push_constants: vec![],
                },
                None,
            )
        }
        .expect("maintained image helper layout");
        compiler
            .try_prepare_program(source, Priority::Demand)
            .map(|ticket| ImageHelperTicket {
                ticket,
                kind,
                staging,
                samplers,
            })
            .map_err(|_| ImageHelperPrepareError::Compile)
    }
    fn prepare_compute(
        compiler: &ComputeCompiler,
        kind: ImageHelperKind,
        staging: Arc<super::MemoryAllocationDomain>,
        samplers: Arc<HelperSamplers>,
    ) -> std::result::Result<ImageHelperTicket, ImageHelperPrepareError> {
        let bytes = match kind {
            ImageHelperKind::PlanarToGuest => {
                include_bytes!("../../shaders/image-helpers/planar-to-guest.comp.spv").as_slice()
            }
            ImageHelperKind::ReinterpretWidening => {
                include_bytes!("../../shaders/image-helpers/reinterpret-widen.comp.spv").as_slice()
            }
            ImageHelperKind::ReinterpretShortening => {
                include_bytes!("../../shaders/image-helpers/reinterpret-shorten.comp.spv")
                    .as_slice()
            }
            ImageHelperKind::ColorFromMs => {
                include_bytes!("../../shaders/image-helpers/from-ms-color.comp.spv").as_slice()
            }
            ImageHelperKind::ColorFromMs1x => {
                include_bytes!("../../shaders/image-helpers/from-ms-1x-color.comp.spv").as_slice()
            }
            ImageHelperKind::ColorResolveConsole => {
                include_bytes!("../../shaders/image-helpers/resolve-console.comp.spv").as_slice()
            }
            _ => unreachable!(),
        };
        let mut descriptors = vec![
            DescriptorDeclaration {
                set: 0,
                binding: 0,
                kind: vk::DescriptorType::UNIFORM_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 16,
            },
            DescriptorDeclaration {
                set: 2,
                binding: 0,
                kind: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 0,
            },
            DescriptorDeclaration {
                set: 3,
                binding: 0,
                kind: vk::DescriptorType::STORAGE_IMAGE,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 0,
            },
        ];
        if kind == ImageHelperKind::PlanarToGuest {
            descriptors.truncate(1);
            descriptors.extend([1, 2].map(|binding| DescriptorDeclaration {
                set: 1,
                binding,
                kind: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 4,
            }));
        }
        // Image modules use unformatted unsigned storage writes, admitted by
        // destination format. The planar module reads/writes storage buffers.
        let stage = unsafe {
            StageSource::new(
                vk::ShaderStageFlags::COMPUTE,
                bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect(),
            )
        }
        .expect("maintained image compute stage");
        let source = unsafe {
            ProgramSource::new(
                vec![stage],
                ShaderLayout {
                    descriptors,
                    push_constants: vec![],
                },
                Some(if kind == ImageHelperKind::PlanarToGuest {
                    [64, 1, 1]
                } else {
                    [32, 32, 1]
                }),
            )
        }
        .expect("maintained image compute layout");
        compiler
            .try_prepare_program(source, Priority::Demand)
            .map(|ticket| ImageHelperTicket {
                ticket,
                kind,
                staging,
                samplers,
            })
            .map_err(|_| ImageHelperPrepareError::Compile)
    }
    /// The validated pack of depth words followed by stencil bytes. Both the
    /// packing shader's unconditional stencil read and its signed arithmetic
    /// require bounded 8N input.
    fn pack_depth_stencil(
        &self,
        input: BufferRange,
        destination: BufferRange,
        pixel_count: u32,
        mode: PlanarGuestMode,
    ) -> Result<PlanarPack> {
        if self.kind != ImageHelperKind::PlanarToGuest || pixel_count == 0 {
            return Err(Error::Unsupported(
                "planar image helper kind or pixel count",
            ));
        }
        for range in [&input, &destination] {
            if !Arc::ptr_eq(range.buffer.device(), &self.device) {
                return Err(Error::Message("planar buffer device mismatch".into()));
            }
            range.buffer.range(range.offset, range.size)?;
            range.buffer.require_ready()?;
        }
        let limits = self.device.limits();
        let input_bytes = u64::from(pixel_count) * 8;
        let output_bytes = u64::from(pixel_count) * mode.bytes();
        let alignment = limits.min_storage_buffer_offset_alignment.max(1);
        let base = destination.offset - destination.offset % alignment;
        let relative = destination.offset - base;
        let binding_bytes = relative
            .checked_add(output_bytes)
            .ok_or(Error::Unsupported("planar output binding overflow"))?;
        // The packing shader uses signed 32-bit offsets and 64 invocations
        // per workgroup. Bound both the byte range and the dispatch arithmetic.
        let groups = 1 + input_bytes / 3200;
        if input_bytes > i32::MAX as u64
            || groups > u64::from(limits.max_compute_work_group_count[0])
            || groups * 64 > i32::MAX as u64
            || input_bytes > u64::from(limits.max_storage_buffer_range)
            || binding_bytes > u64::from(limits.max_storage_buffer_range)
            || relative / 4 + output_bytes / 4 - 1 > i32::MAX as u64
            || input.size < input_bytes
            || destination.size < output_bytes
            || !input.offset.is_multiple_of(alignment)
            || !destination.offset.is_multiple_of(4)
            || input.buffer.overlaps_ranges(
                input.offset,
                input_bytes,
                &destination.buffer,
                destination.offset,
                output_bytes,
            )
            || destination
                .buffer
                .has_aliased_bytes(destination.offset, output_bytes)
        {
            return Err(Error::Unsupported(
                "planar buffer bounds, alignment or aliasing",
            ));
        }
        Ok(PlanarPack {
            words: [pixel_count, (relative / 4) as u32, mode as u32, 0],
            input: DescriptorBinding {
                set: 1,
                binding: 1,
                elements: vec![DescriptorElement::Buffer(BufferRange::new(
                    input.buffer,
                    input.offset,
                    input_bytes,
                )?)],
            },
            output: DescriptorBinding {
                set: 1,
                binding: 2,
                elements: vec![DescriptorElement::Buffer(BufferRange::new(
                    destination.buffer,
                    base,
                    binding_bytes,
                )?)],
            },
            groups: groups as u32,
        })
    }

    /// Reads the full selected mip/slice, then packs guest depth/stencil data.
    /// Larger imported strides do not fit its fixed planar scratch layout.
    pub(crate) fn copy_depth_stencil_to_buffer(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        scratch: BufferRange,
        destination: BufferRange,
        mode: PlanarGuestMode,
        stride: u32,
    ) -> Result<()> {
        let stencil = mode != PlanarGuestMode::NativeD24;
        let format = match mode {
            PlanarGuestMode::EmulatedD24S8 | PlanarGuestMode::Z32S8 => {
                vk::Format::D32_SFLOAT_S8_UINT
            }
            PlanarGuestMode::NativeD24S8 => vk::Format::D24_UNORM_S8_UINT,
            PlanarGuestMode::NativeD24 => vk::Format::X8_D24_UNORM_PACK32,
        };
        let required = vk::ImageAspectFlags::DEPTH
            | if stencil {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::empty()
            };
        if !Arc::ptr_eq(source.image.device(), &self.device)
            || self.kind != ImageHelperKind::PlanarToGuest
            || source.range.level_count != 1
            || source.image.info.samples != vk::SampleCountFlags::TYPE_1
            || source.image.info.format != format
            || !source.range.aspect_mask.contains(required)
        {
            return Err(Error::Unsupported(
                "planar image format, aspect, mip or samples",
            ));
        }
        let [width, height, depth] = source.extent();
        let volume = source.image.info.kind == vk::ImageType::TYPE_3D;
        let count = if source.depth_slices() {
            source.range.layer_count
        } else if volume {
            depth
        } else {
            source.range.layer_count
        };
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|n| n.checked_mul(u64::from(count)))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Error::Unsupported("planar image pixel count overflow"))?;
        let tight_stride = u64::from(width) * mode.bytes();
        if stride != 0 && u64::from(stride) != tight_stride {
            return Err(Error::Unsupported(
                "planar image requires tight guest stride",
            ));
        }
        let input_bytes = u64::from(pixels) * 8;
        scratch.buffer.range(scratch.offset, scratch.size)?;
        if scratch.size < input_bytes {
            return Err(Error::Unsupported("planar scratch buffer bounds"));
        }
        // Both planes must survive until packing reads the admitted 8N temporary.
        if scratch
            .buffer
            .has_aliased_bytes(scratch.offset, input_bytes)
        {
            return Err(Error::Unsupported("planar scratch buffer aliasing"));
        }
        // Validate the pack before recording either image copy. Failure
        // leaves the caller's destination and native queue unchanged.
        let pack = self.pack_depth_stencil(scratch.clone(), destination, pixels, mode)?;
        // Without a program nothing is packed, so the planes are not copied.
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let plane = |aspect| {
            source.image.view_with_format(
                ViewInfo {
                    kind: source.kind,
                    aspect,
                    mips: source.range.base_mip_level..source.range.base_mip_level + 1,
                    layers: source.range.base_array_layer
                        ..source.range.base_array_layer + source.range.layer_count,
                    components: vk::ComponentMapping::default(),
                },
                source.image.info.format,
            )
        };
        let extent = [width, height, if volume { count } else { 1 }];
        let depth = plane(vk::ImageAspectFlags::DEPTH)?;
        let depth_output = BufferRange::new(
            scratch.buffer.clone(),
            scratch.offset,
            u64::from(pixels) * 4,
        )?;
        let _ = super::transfer::image_to_buffer(&depth, &depth_output, [0; 3], extent, 0, 0)?;
        let mut stencil_copy = None;
        if stencil {
            let source = plane(vk::ImageAspectFlags::STENCIL)?;
            let destination = BufferRange::new(
                scratch.buffer.clone(),
                scratch.offset + u64::from(pixels) * 4,
                u64::from(pixels),
            )?;
            let _ = super::transfer::image_to_buffer(&source, &destination, [0; 3], extent, 0, 0)?;
            stencil_copy = Some(RenderCommand::CopyImageToBuffer {
                source,
                destination,
                source_offset: [0; 3],
                extent,
                row_length: 0,
                image_height: 0,
            });
        }
        commands.record(RenderCommand::CopyImageToBuffer {
            source: depth,
            destination: depth_output,
            source_offset: [0; 3],
            extent,
            row_length: 0,
            image_height: 0,
        })?;
        if let Some(copy) = stencil_copy {
            commands.record(copy)?;
        }
        let parameters = Self::parameters(commands, 0, pack.words)?;
        commands.record(RenderCommand::Dispatch(Dispatch {
            program: program.clone(),
            descriptors: vec![parameters, pack.input, pack.output].into(),
            push_constants: vec![],
            command: DispatchCommand::Direct {
                groups: [pack.groups, 1, 1],
            },
        }))?;
        commands.finish_helper();
        Ok(())
    }
    fn view(&self, view: &ImageView) -> Result<()> {
        if !Arc::ptr_eq(view.image.device(), &self.device) {
            return Err(Error::Message("image helper device mismatch".into()));
        }
        if view.image.info.kind != vk::ImageType::TYPE_2D || !view.identity_components() {
            return Err(Error::Unsupported(
                "image helpers require identity 2D views",
            ));
        }
        Ok(())
    }
    fn clear_view(&self, view: &ImageView) -> Result<()> {
        self.attachment_view(view)?;
        if view.range.level_count != 1 {
            return Err(Error::Unsupported("image clear helpers require one mip"));
        }
        Ok(())
    }
    fn attachment_view(&self, view: &ImageView) -> Result<()> {
        if !Arc::ptr_eq(view.image.device(), &self.device) {
            return Err(Error::Message("image helper device mismatch".into()));
        }
        if !view.identity_components()
            || !matches!(
                view.kind,
                vk::ImageViewType::TYPE_1D
                    | vk::ImageViewType::TYPE_1D_ARRAY
                    | vk::ImageViewType::TYPE_2D
                    | vk::ImageViewType::TYPE_2D_ARRAY
            )
        {
            return Err(Error::Unsupported("image helper attachment view"));
        }
        Ok(())
    }
    /// Reserves helper parameters on the recording command buffer, bound at
    /// `binding` of set zero.
    fn parameters(
        commands: &mut dyn HelperCommands,
        binding: u32,
        words: [u32; 4],
    ) -> Result<DescriptorBinding> {
        Ok(DescriptorBinding {
            set: 0,
            binding,
            elements: vec![DescriptorElement::Buffer(commands.parameters(&words)?)],
        })
    }
    fn draw<S>(
        &self,
        program: &Arc<ShaderProgram>,
        state: S,
        descriptors: Vec<DescriptorBinding>,
    ) -> Draw<S> {
        Draw {
            program: program.clone(),
            state,
            descriptors: descriptors.into(),
            vertex_buffers: vec![],
            attributes: vec![],
            push_constants: vec![],
            command: DrawCommand::Direct {
                vertices: 4,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        }
    }
    fn pass(
        &self,
        program: &Arc<ShaderProgram>,
        view: Arc<ImageView>,
        state: RenderState,
        descriptors: Vec<DescriptorBinding>,
    ) -> RenderCommand {
        let e = view.extent();
        let color = view.range.aspect_mask == vk::ImageAspectFlags::COLOR;
        RenderCommand::HelperRender {
            queries: if self.kind.sample_copy() {
                HelperQueryParticipation::Included
            } else {
                HelperQueryParticipation::Excluded
            },
            pass: RenderPass {
                extent: [e[0], e[1]],
                layers: 1,
                color_slots: usize::from(color),
                colors: if color {
                    vec![ColorAttachment {
                        slot: 0,
                        view: view.clone(),
                        clear: None,
                    }]
                } else {
                    vec![]
                },
                depth_stencil: if color {
                    None
                } else {
                    Some(DepthAttachment {
                        view,
                        clear_depth: None,
                        clear_stencil: None,
                    })
                },
                draws: vec![self.draw(program, state, descriptors)],
                transform_feedback: Vec::new(),
            },
        }
    }
    pub(crate) fn clear_color(
        &self,
        commands: &mut dyn HelperCommands,
        destination: Arc<ImageView>,
        color: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
        scissor: vk::Rect2D,
    ) -> Result<()> {
        self.clear_view(&destination)?;
        if self.kind != ImageHelperKind::color_clear(&destination)
            || destination.range.aspect_mask != vk::ImageAspectFlags::COLOR
            || !vk::ColorComponentFlags::RGBA.contains(mask)
        {
            return Err(Error::Message(
                "image clear helper color class or mask mismatch".into(),
            ));
        }
        let extent = destination.extent();
        let mut state = RenderState::new([extent[0], extent[1]], 1);
        state.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        state.scissors = smallvec::smallvec![scissor];
        state.blend[0].write_mask = mask;
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        // SAFETY: Every clear-color union variant initializes four 32-bit words;
        // reading their bits preserves the selected color format's representation.
        let parameters = Self::parameters(commands, 1, unsafe { color.uint32 })?;
        commands.record(self.pass(program, destination, state, vec![parameters]))?;
        commands.finish_helper();
        Ok(())
    }
    pub(crate) fn clear_depth_stencil(
        &self,
        commands: &mut dyn HelperCommands,
        destination: Arc<ImageView>,
        values: crate::gal::DepthStencilValues,
        scissor: vk::Rect2D,
    ) -> Result<()> {
        let crate::gal::DepthStencilValues {
            depth,
            depth_mask: depth_write,
            stencil,
            stencil_mask,
        } = values;
        self.clear_view(&destination)?;
        if self.kind != ImageHelperKind::ClearDepthStencil
            || destination.range.aspect_mask == vk::ImageAspectFlags::COLOR
            || !depth.is_finite()
            || !(0.0..=1.0).contains(&depth)
        {
            return Err(Error::Message("invalid depth-stencil helper clear".into()));
        }
        let e = destination.extent();
        let mut state = RenderState::new([e[0], e[1]], 0);
        state.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        state.scissors = smallvec::smallvec![scissor];
        state.depth_test = destination
            .range
            .aspect_mask
            .contains(vk::ImageAspectFlags::DEPTH);
        state.depth_write = depth_write && state.depth_test;
        if stencil_mask != 0
            && destination
                .range
                .aspect_mask
                .contains(vk::ImageAspectFlags::STENCIL)
        {
            state.stencil = Some([stencil_state(stencil, stencil_mask); 2]);
        }
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let parameters = Self::parameters(commands, 1, [depth.to_bits(), 0, 0, 0])?;
        commands.record(self.pass(program, destination, state, vec![parameters]))?;
        commands.finish_helper();
        Ok(())
    }
    /// The unsigned formats both sides are viewed with and the log2 texel size
    /// ratio. The component size is the smaller texel size, at most four bytes;
    /// the helper kind matches the copy direction.
    fn reinterpret_formats(
        kind: ImageHelperKind,
        source: &ImageView,
        destination: &ImageView,
    ) -> Result<([vk::Format; 2], u32)> {
        let src_bytes = color_bytes(source)?;
        let dst_bytes = color_bytes(destination)?;
        let widening = src_bytes < dst_bytes;
        let expected = if widening {
            ImageHelperKind::ReinterpretWidening
        } else {
            ImageHelperKind::ReinterpretShortening
        };
        if kind != expected
            || source.image.info.samples != vk::SampleCountFlags::TYPE_1
            || destination.image.info.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(Error::Unsupported("reinterpret helper kind or samples"));
        }
        let component = src_bytes.min(dst_bytes).min(4);
        let formats = [
            unsigned_format(component, src_bytes / component)?,
            unsigned_format(component, dst_bytes / component)?,
        ];
        Ok((
            formats,
            (src_bytes.max(dst_bytes) / src_bytes.min(dst_bytes)).ilog2(),
        ))
    }

    /// Reinterprets adjacent unsigned texels with four-fetch widening or
    /// four-store shortening, one dispatch per mip and layer covering
    /// the smaller of the two extents.
    pub(crate) fn copy_incompatible(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    ) -> Result<()> {
        self.copy_views(&source, &destination)?;
        let ([src_format, dst_format], ratio) =
            Self::reinterpret_formats(self.kind, &source, &destination)?;
        self.copy_usage(
            &source,
            vk::ImageUsageFlags::SAMPLED,
            src_format,
            vk::FormatFeatureFlags2::SAMPLED_IMAGE,
        )?;
        self.copy_usage(
            &destination,
            vk::ImageUsageFlags::STORAGE,
            dst_format,
            vk::FormatFeatureFlags2::STORAGE_IMAGE
                | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT,
        )?;
        let levels = source.range.level_count.min(destination.range.level_count);
        let layers = source.range.layer_count.min(destination.range.layer_count);
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let sampler = self.samplers.nearest.clone();
        let parameters = Self::parameters(commands, 0, [ratio, 0, 0, 0])?;
        for mip in 0..levels {
            for layer in 0..layers {
                let src = typed_single_layer_view(
                    &source,
                    mip,
                    layer,
                    vk::ImageAspectFlags::COLOR,
                    src_format,
                )?;
                let dst = typed_single_layer_view(
                    &destination,
                    mip,
                    layer,
                    vk::ImageAspectFlags::COLOR,
                    dst_format,
                )?;
                let se = src.extent();
                let de = dst.extent();
                commands.record(RenderCommand::Dispatch(Dispatch {
                    program: program.clone(),
                    descriptors: vec![
                        parameters.clone(),
                        DescriptorBinding {
                            set: 2,
                            binding: 0,
                            elements: vec![DescriptorElement::Image {
                                view: src,
                                sampler: Some(sampler.clone()),
                            }],
                        },
                        DescriptorBinding {
                            set: 3,
                            binding: 0,
                            elements: vec![DescriptorElement::Image {
                                view: dst,
                                sampler: None,
                            }],
                        },
                    ]
                    .into(),
                    push_constants: vec![],
                    command: DispatchCommand::Direct {
                        groups: [
                            se[0].min(de[0]).div_ceil(32),
                            se[1].min(de[1]).div_ceil(32),
                            1,
                        ],
                    },
                }))?;
            }
        }
        commands.finish_helper();
        Ok(())
    }
    /// Unpack the source sample grid into the destination's actual samples.
    /// The requested count remains separate from the host count, including 1x fallback.
    pub(crate) fn copy_to_ms(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        requested_samples: vk::SampleCountFlags,
    ) -> Result<()> {
        self.copy_views(&source, &destination)?;
        if !self.kind.to_ms() || source.image.info.samples != vk::SampleCountFlags::TYPE_1 {
            return Err(Error::Unsupported(
                "non-MS to MS helper kind or source samples",
            ));
        }
        let requested = sample_grid(requested_samples)?;
        let actual = sample_grid(destination.image.info.samples)?;
        if actual[0] > requested[0] || actual[1] > requested[1] {
            return Err(Error::Unsupported("non-MS to MS sample count"));
        }
        let src_extent = source.extent();
        let dst_extent = destination.extent();
        if dst_extent[0]
            .checked_mul(1 << requested[0])
            .is_none_or(|width| src_extent[0] < width)
            || dst_extent[1]
                .checked_mul(1 << requested[1])
                .is_none_or(|height| src_extent[1] < height)
        {
            return Err(Error::Unsupported("non-MS to MS sample tile bounds"));
        }
        let aspect = if self.kind.depth() {
            vk::ImageAspectFlags::DEPTH
        } else if self.kind.stencil() {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::COLOR
        };
        if !source.range.aspect_mask.contains(aspect)
            || !destination.range.aspect_mask.contains(aspect)
        {
            return Err(Error::Unsupported("non-MS to MS image aspects"));
        }
        let (src_format, dst_format) = if aspect == vk::ImageAspectFlags::COLOR {
            let bytes = color_bytes(&source)?;
            if color_bytes(&destination)? != bytes {
                return Err(Error::Unsupported("non-MS to MS color byte size"));
            }
            let format = unsigned_format(bytes.min(4), bytes / bytes.min(4))?;
            (format, format)
        } else {
            (source.format(), destination.format())
        };
        self.copy_usage(
            &source,
            vk::ImageUsageFlags::SAMPLED,
            src_format,
            vk::FormatFeatureFlags2::SAMPLED_IMAGE,
        )?;
        let color = aspect == vk::ImageAspectFlags::COLOR;
        self.copy_usage(
            &destination,
            if color {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
            dst_format,
            if color {
                vk::FormatFeatureFlags2::COLOR_ATTACHMENT
            } else {
                vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT
            },
        )?;
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let sampler = self.samplers.nearest.clone();
        let parameters = Self::parameters(
            commands,
            0,
            [requested[0], requested[1], actual[0], actual[1]],
        )?;
        for layer in 0..source.range.layer_count.min(destination.range.layer_count) {
            let src = typed_single_layer_view(&source, 0, layer, aspect, src_format)?;
            let dst = typed_single_layer_view(
                &destination,
                0,
                layer,
                destination.range.aspect_mask,
                dst_format,
            )?;
            let mut state = RenderState::new([dst_extent[0], dst_extent[1]], usize::from(color));
            state.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
            if self.kind.depth() {
                state.depth_test = true;
                state.depth_write = true;
            }
            if self.kind.stencil() {
                state.stencil = Some([stencil_state(0, 255); 2]);
            }
            commands.record(self.pass(
                program,
                dst,
                state,
                vec![
                    parameters.clone(),
                    DescriptorBinding {
                        set: 2,
                        binding: 0,
                        elements: vec![DescriptorElement::Image {
                            view: src,
                            sampler: Some(sampler.clone()),
                        }],
                    },
                ],
            ))?;
        }
        commands.finish_helper();
        Ok(())
    }
    /// Resolves full 8-bit UNORM texels with the embedded shader's byte rounding.
    /// Views select relative mip zero; requested and actual source counts must match.
    pub(crate) fn resolve_console(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        requested_samples: vk::SampleCountFlags,
    ) -> Result<()> {
        self.copy_views(&source, &destination)?;
        if self.kind != ImageHelperKind::ColorResolveConsole
            || !super::copy_to::console_rounded(source.format())
            || source.format() != destination.format()
            || source.format() != source.image.info.format
            || destination.format() != destination.image.info.format
            || source.extent() != destination.extent()
            || source.image.info.samples != requested_samples
            || destination.image.info.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(Error::Unsupported("full UNORM resolve views or samples"));
        }
        let samples = requested_samples.as_raw();
        let (mask, count) = match samples {
            2 | 4 | 16 => ((1u32 << samples) - 1, samples),
            8 => (0x4b, 4),
            // The 32-sample case uses an empty selection mask and divisor 32.
            32 => (0, 32),
            // The 64-sample shader loop would shift by at least 32 bits.
            _ => {
                return Err(Error::Unsupported(
                    "full UNORM resolve requested sample count",
                ));
            }
        };
        let bytes = color_bytes(&source)?;
        let format = unsigned_format(bytes, 1)?;
        self.copy_usage(
            &source,
            vk::ImageUsageFlags::SAMPLED,
            format,
            vk::FormatFeatureFlags2::SAMPLED_IMAGE,
        )?;
        self.copy_usage(
            &destination,
            vk::ImageUsageFlags::STORAGE,
            format,
            vk::FormatFeatureFlags2::STORAGE_IMAGE
                | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT,
        )?;
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let sampler = self.samplers.nearest.clone();
        let parameters = Self::parameters(commands, 0, [samples, mask, count, 0])?;
        let extent = destination.extent();
        for layer in 0..source.range.layer_count.min(destination.range.layer_count) {
            let src =
                typed_single_layer_view(&source, 0, layer, vk::ImageAspectFlags::COLOR, format)?;
            let dst = typed_single_layer_view(
                &destination,
                0,
                layer,
                vk::ImageAspectFlags::COLOR,
                format,
            )?;
            commands.record(RenderCommand::Dispatch(Dispatch {
                program: program.clone(),
                descriptors: vec![
                    parameters.clone(),
                    DescriptorBinding {
                        set: 2,
                        binding: 0,
                        elements: vec![DescriptorElement::Image {
                            view: src,
                            sampler: Some(sampler.clone()),
                        }],
                    },
                    DescriptorBinding {
                        set: 3,
                        binding: 0,
                        elements: vec![DescriptorElement::Image {
                            view: dst,
                            sampler: None,
                        }],
                    },
                ]
                .into(),
                push_constants: vec![],
                command: DispatchCommand::Direct {
                    groups: [extent[0].div_ceil(32), extent[1].div_ceil(32), 1],
                },
            }))?;
        }
        commands.finish_helper();
        Ok(())
    }

    /// Pack native samples into the requested source grid in a single-sample image.
    /// Source and destination views select their own relative mip zero.
    pub(crate) fn copy_from_ms(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        requested_samples: vk::SampleCountFlags,
    ) -> Result<()> {
        self.copy_views(&source, &destination)?;
        if !self.kind.is_from_ms()
            || (source.image.info.samples == vk::SampleCountFlags::TYPE_1)
                != self.kind.single_sample_from_ms()
            || destination.image.info.samples != vk::SampleCountFlags::TYPE_1
        {
            // The prepared sampler declaration must match the physical image type.
            return Err(Error::Unsupported(
                "MS to non-MS helper kind or native samples",
            ));
        }
        let requested = sample_grid(requested_samples)?;
        let actual = sample_grid(source.image.info.samples)?;
        if actual[0] > requested[0] || actual[1] > requested[1] {
            return Err(Error::Unsupported("MS to non-MS requested sample count"));
        }
        let src_extent = source.extent();
        let dst_extent = destination.extent();
        if src_extent[0]
            .checked_mul(1 << requested[0])
            .is_none_or(|width| dst_extent[0] > width)
            || src_extent[1]
                .checked_mul(1 << requested[1])
                .is_none_or(|height| dst_extent[1] > height)
        {
            return Err(Error::Unsupported("MS to non-MS sample tile bounds"));
        }
        let aspect = if self.kind.depth() {
            vk::ImageAspectFlags::DEPTH
        } else if self.kind.stencil() {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::COLOR
        };
        if !source.range.aspect_mask.contains(aspect)
            || !destination.range.aspect_mask.contains(aspect)
        {
            return Err(Error::Unsupported("MS to non-MS image aspects"));
        }
        let color = aspect == vk::ImageAspectFlags::COLOR;
        let (src_format, dst_format) = if color {
            let bytes = color_bytes(&source)?;
            if color_bytes(&destination)? != bytes {
                return Err(Error::Unsupported("MS to non-MS color byte size"));
            }
            let format = unsigned_format(bytes.min(4), bytes / bytes.min(4))?;
            (format, format)
        } else {
            (source.format(), destination.format())
        };
        self.copy_usage(
            &source,
            vk::ImageUsageFlags::SAMPLED,
            src_format,
            vk::FormatFeatureFlags2::SAMPLED_IMAGE,
        )?;
        self.copy_usage(
            &destination,
            if color {
                vk::ImageUsageFlags::STORAGE
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
            dst_format,
            if color {
                vk::FormatFeatureFlags2::STORAGE_IMAGE
                    | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT
            } else {
                vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT
            },
        )?;
        let Some(program) = self.program()? else {
            commands.finish_helper();
            return Ok(());
        };
        let sampler = self.samplers.nearest.clone();
        let parameters = Self::parameters(
            commands,
            0,
            [requested[0], requested[1], actual[0], actual[1]],
        )?;
        for layer in 0..source.range.layer_count.min(destination.range.layer_count) {
            let src = typed_single_layer_view(&source, 0, layer, aspect, src_format)?;
            let dst = typed_single_layer_view(
                &destination,
                0,
                layer,
                destination.range.aspect_mask,
                dst_format,
            )?;
            let mut descriptors = vec![
                parameters.clone(),
                DescriptorBinding {
                    set: 2,
                    binding: 0,
                    elements: vec![DescriptorElement::Image {
                        view: src,
                        sampler: Some(sampler.clone()),
                    }],
                },
            ];
            if color {
                descriptors.push(DescriptorBinding {
                    set: 3,
                    binding: 0,
                    elements: vec![DescriptorElement::Image {
                        view: dst,
                        sampler: None,
                    }],
                });
                commands.record(RenderCommand::Dispatch(Dispatch {
                    program: program.clone(),
                    descriptors: descriptors.into(),
                    push_constants: vec![],
                    command: DispatchCommand::Direct {
                        groups: [dst_extent[0].div_ceil(32), dst_extent[1].div_ceil(32), 1],
                    },
                }))?;
            } else {
                let mut state = RenderState::new([dst_extent[0], dst_extent[1]], 0);
                state.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
                if self.kind.depth() {
                    state.depth_test = true;
                    state.depth_write = true;
                }
                if self.kind.stencil() {
                    state.stencil = Some([stencil_state(0, 255); 2]);
                }
                commands.record(self.pass(program, dst, state, descriptors))?;
            }
        }
        commands.finish_helper();
        Ok(())
    }
    fn copy_views(&self, source: &ImageView, destination: &ImageView) -> Result<()> {
        self.view(source)?;
        self.view(destination)?;
        if Arc::ptr_eq(&source.image, &destination.image) {
            return Err(Error::Unsupported("image helper feedback"));
        }
        Ok(())
    }
    fn copy_usage(
        &self,
        view: &ImageView,
        usage: vk::ImageUsageFlags,
        format: vk::Format,
        features: vk::FormatFeatureFlags2,
    ) -> Result<()> {
        if !view.image.info.usage.contains(usage) {
            return Err(Error::Unsupported(
                "image helper usage or undeclared unsigned format",
            ));
        }
        let mut flags = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut flags);
        // SAFETY: the helper's device was selected from this instance and its
        // physical device, which both outlive the helper.
        unsafe {
            self.device
                .instance
                .raw
                .get_physical_device_format_properties2(
                    self.device.physical,
                    format,
                    &mut properties,
                );
        }
        if !flags.optimal_tiling_features.contains(features) {
            return Err(Error::Unsupported("image helper format features"));
        }
        Ok(())
    }
    /// Captures a texture draw in the caller's rendering pass. The texture's
    /// sampler, swizzle, blending, channel masks and first scissor remain active;
    /// culling and depth/stencil tests are disabled for this draw.
    /// None when the helper program failed to build.
    pub(crate) fn draw_texture(
        &self,
        source: Arc<ImageView>,
        sampler: Arc<NativeSampler>,
        source_region: [[f32; 2]; 2],
        destination_region: [[f32; 2]; 2],
        state: &RenderState,
    ) -> Result<Option<Draw<vk::Viewport>>> {
        if self.kind != ImageHelperKind::ColorBlit
            || !Arc::ptr_eq(source.image.device(), &self.device)
            || !Arc::ptr_eq(sampler.device(), &self.device)
            || source.kind != vk::ImageViewType::TYPE_2D
            || source.image.info.samples != vk::SampleCountFlags::TYPE_1
            || !matches!(
                source.range.aspect_mask,
                vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH
            )
            || !source.usage().contains(vk::ImageUsageFlags::SAMPLED)
            || source.integer_color()
            || sampler.comparison
            || sampler.unnormalized
            || sampler.integer_border == Some(true)
            || !sampler.supports_format(source.format())
            || state.scissors.is_empty()
            || source_region
                .into_iter()
                .flatten()
                .chain(destination_region.into_iter().flatten())
                .any(|value| !value.is_finite())
        {
            return Err(Error::Unsupported(
                "draw texture helper kind, image, sampler or region",
            ));
        }
        let required = vk::FormatFeatureFlags2::SAMPLED_IMAGE
            | if sampler.linear_filter {
                vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
            } else {
                vk::FormatFeatureFlags2::empty()
            };
        self.copy_usage(
            &source,
            vk::ImageUsageFlags::SAMPLED,
            source.format(),
            required,
        )?;
        let extent = source.extent();
        let mut coords = [
            source_region[0][0] / extent[0] as f32,
            source_region[1][0] / extent[0] as f32,
            source_region[0][1] / extent[1] as f32,
            source_region[1][1] / extent[1] as f32,
        ];
        if destination_region[0][0] > destination_region[1][0] {
            coords.swap(0, 1);
        }
        if destination_region[0][1] > destination_region[1][1] {
            coords.swap(2, 3);
        }
        let width = (destination_region[1][0] - destination_region[0][0]).abs();
        let height = (destination_region[1][1] - destination_region[0][1]).abs();
        let viewport = vk::Viewport {
            x: destination_region[0][0].min(destination_region[1][0]),
            y: destination_region[0][1].min(destination_region[1][1]),
            width: if width == 0.0 { 1.0 } else { width },
            height: if height == 0.0 { 1.0 } else { height },
            min_depth: 0.0,
            max_depth: 1.0,
        };
        state
            .borrow()
            .for_texture(&viewport)
            .validate(&self.device.limits())?;
        let Some(program) = self.program()? else {
            return Ok(None);
        };
        // Each texture draw retains its own uploaded region buffer.
        let region: Vec<_> = coords.into_iter().flat_map(f32::to_ne_bytes).collect();
        let region = BufferRange::new(self.staging.upload(&region)?, 0, 16)?;
        Ok(Some(self.draw(
            program,
            viewport,
            vec![
                DescriptorBinding {
                    set: 0,
                    binding: 1,
                    elements: vec![DescriptorElement::Buffer(region)],
                },
                DescriptorBinding {
                    set: 2,
                    binding: 0,
                    elements: vec![DescriptorElement::Image {
                        view: source,
                        sampler: Some(sampler),
                    }],
                },
            ],
        )))
    }
    /// Blits each selected mip and layer into the caller's command buffer.
    pub(crate) fn blit(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> Result<()> {
        let Some(setup) = self.blit_setup(&source, &destination, linear)? else {
            commands.finish_helper();
            return Ok(());
        };
        for mip in 0..source.range.level_count.min(destination.range.level_count) {
            let src = source_region.map(|p| p.map(|n| n >> mip));
            let dst = destination_region.map(|p| p.map(|n| n >> mip));
            for layer in 0..source.range.layer_count.min(destination.range.layer_count) {
                let pass = setup.pass(commands, &source, &destination, (mip, layer), src, dst)?;
                commands.record(pass)?;
                commands.finish_helper();
            }
        }
        Ok(())
    }
    /// A nearest blit of each selected mip and layer over the common extent,
    /// recorded in the current submission.
    pub(crate) fn copy_color(
        &self,
        commands: &mut dyn HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    ) -> Result<()> {
        let Some(setup) = self.blit_setup(&source, &destination, false)? else {
            for _ in 0..source.range.level_count.min(destination.range.level_count) {
                for _ in 0..source.range.layer_count.min(destination.range.layer_count) {
                    commands.finish_helper();
                }
            }
            return Ok(());
        };
        let [source_width, source_height, _] = source.extent();
        let [destination_width, destination_height, _] = destination.extent();
        for mip in 0..source.range.level_count.min(destination.range.level_count) {
            let extent = |source: u32, destination: u32| {
                (source >> mip).max(1).min((destination >> mip).max(1)) as i32
            };
            let region = [
                [0, 0],
                [
                    extent(source_width, destination_width),
                    extent(source_height, destination_height),
                ],
            ];
            for layer in 0..source.range.layer_count.min(destination.range.layer_count) {
                let pass = setup.pass(
                    commands,
                    &source,
                    &destination,
                    (mip, layer),
                    region,
                    region,
                )?;
                commands.record(pass)?;
                commands.finish_helper();
            }
        }
        Ok(())
    }
    /// Validates a blit and selects its program, sampler and aspects; `None`
    /// when the program failed to build.
    fn blit_setup(
        &self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        linear: bool,
    ) -> Result<Option<BlitSetup<'_>>> {
        self.view(source)?;
        self.attachment_view(destination)?;
        if !matches!(
            destination.kind,
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
        ) {
            return Err(Error::Unsupported("image helper blit destination view"));
        }
        if self.kind.clear()
            || self.kind.sample_copy()
            || self.kind.reinterpret()
            || self.kind == ImageHelperKind::ColorResolveConsole
            || self.kind == ImageHelperKind::PlanarToGuest
            || views_overlap(source, destination)
            || self.kind.multisampled()
                != (source.image.info.samples != vk::SampleCountFlags::TYPE_1)
            || destination.image.info.samples.as_raw() > source.image.info.samples.as_raw()
            || (!self.kind.multisampled()
                && destination.image.info.samples != vk::SampleCountFlags::TYPE_1)
        {
            return Err(Error::Unsupported(
                "image helper blit kind, sample count or feedback",
            ));
        }
        let aspect = if self.kind.depth() {
            vk::ImageAspectFlags::DEPTH
        } else if self.kind.stencil() {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let stencil = self.kind.stencil();
        let source_aspects = if stencil {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH
        };
        if !destination.range.aspect_mask.contains(aspect)
            || !source.range.aspect_mask.intersects(source_aspects)
            || (!stencil && source.integer_color())
            || (aspect == vk::ImageAspectFlags::COLOR && destination.integer_color())
        {
            return Err(Error::Unsupported(
                "image helper blit aspects or numeric class",
            ));
        }
        let sampled_aspect = if stencil {
            vk::ImageAspectFlags::STENCIL
        } else if source
            .range
            .aspect_mask
            .contains(vk::ImageAspectFlags::DEPTH)
        {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let linear = linear && aspect == vk::ImageAspectFlags::COLOR && !self.kind.multisampled();
        let features = unsafe {
            self.device
                .instance
                .raw
                .get_physical_device_format_properties(self.device.physical, source.format())
        }
        .optimal_tiling_features;
        if linear && !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
            return Err(Error::Unsupported("image helper linear filtering"));
        }
        let Some(program) = self.program()? else {
            return Ok(None);
        };
        Ok(Some(BlitSetup {
            helper: self,
            program,
            sampler: if linear {
                &self.samplers.linear
            } else {
                &self.samplers.nearest
            },
            aspect,
            sampled_aspect,
        }))
    }
}
/// A validated planar pack: its parameters, buffer bindings and groups.
struct PlanarPack {
    words: [u32; 4],
    input: DescriptorBinding,
    output: DescriptorBinding,
    groups: u32,
}
/// A validated blit's helper, program, sampler and aspects.
struct BlitSetup<'a> {
    helper: &'a ImageHelper,
    program: &'a Arc<ShaderProgram>,
    sampler: &'a Arc<NativeSampler>,
    aspect: vk::ImageAspectFlags,
    sampled_aspect: vk::ImageAspectFlags,
}
impl BlitSetup<'_> {
    /// Blits one mip and layer of a colour or depth/stencil image.
    fn pass(
        &self,
        commands: &mut dyn HelperCommands,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        (mip, layer): (u32, u32),
        src: [[i32; 2]; 2],
        dst: [[i32; 2]; 2],
    ) -> Result<RenderCommand> {
        let src_view = single_layer_view(source, mip, layer, self.sampled_aspect)?;
        let dst_view = single_layer_view(destination, mip, layer, destination.range.aspect_mask)?;
        let e = src_view.extent();
        let mut coords = [
            src[0][0] as f32 / e[0] as f32,
            src[1][0] as f32 / e[0] as f32,
            src[0][1] as f32 / e[1] as f32,
            src[1][1] as f32 / e[1] as f32,
        ];
        if dst[0][0] > dst[1][0] {
            coords.swap(0, 1);
        }
        if dst[0][1] > dst[1][1] {
            coords.swap(2, 3);
        }
        let parameters = ImageHelper::parameters(commands, 1, coords.map(f32::to_bits))?;
        let e = dst_view.extent();
        let mut state = RenderState::new(
            [e[0], e[1]],
            usize::from(self.aspect == vk::ImageAspectFlags::COLOR),
        );
        state.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        state.viewports[0].x = dst[0][0].min(dst[1][0]) as f32;
        state.viewports[0].y = dst[0][1].min(dst[1][1]) as f32;
        // Draw one pixel when a viewport extent collapses at a mip.
        state.viewports[0].width =
            (i64::from(dst[1][0]) - i64::from(dst[0][0])).abs().max(1) as f32;
        state.viewports[0].height =
            (i64::from(dst[1][1]) - i64::from(dst[0][1])).abs().max(1) as f32;
        if self.helper.kind.depth() {
            state.depth_test = true;
            state.depth_write = true;
        }
        if self.helper.kind.stencil() {
            state.stencil = Some([stencil_state(0, 255); 2]);
        }
        let texture = DescriptorBinding {
            set: 2,
            binding: 0,
            elements: vec![DescriptorElement::Image {
                view: src_view,
                sampler: Some(self.sampler.clone()),
            }],
        };
        Ok(self
            .helper
            .pass(self.program, dst_view, state, vec![parameters, texture]))
    }
}
/// Completes one sample-copy operation after its merged depth/stencil layers.
pub(crate) fn record_aspect_passes(
    commands: &mut dyn HelperCommands,
    depth: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
    stencil: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
) -> Result<()> {
    for command in collect_aspect_passes(commands, depth, stencil)? {
        commands.record(command)?;
    }
    commands.finish_helper();
    Ok(())
}
/// Records each merged depth/stencil blit as a separate command.
pub(super) fn record_aspect_blits(
    commands: &mut dyn HelperCommands,
    depth: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
    stencil: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
) -> Result<()> {
    for command in collect_aspect_passes(commands, depth, stencil)? {
        commands.record(command)?;
        commands.finish_helper();
    }
    Ok(())
}
type AspectCommands =
    std::iter::Chain<std::vec::IntoIter<RenderCommand>, std::vec::IntoIter<RenderCommand>>;
/// Draws the depth and then the stencil plane in one render pass per mip
/// and layer: `depth` and `stencil`
/// issue their passes into [`AspectPasses`], and each stencil pass's draws
/// join the depth pass at the same position before both are recorded. The
/// stencil passes are empty when its helper has no program.
fn collect_aspect_passes(
    commands: &mut dyn HelperCommands,
    depth: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
    stencil: impl FnOnce(&mut AspectPasses<'_>) -> Result<()>,
) -> Result<AspectCommands> {
    let mut depth_passes = AspectPasses::new(commands);
    depth(&mut depth_passes)?;
    let mut depth_passes = depth_passes.passes;
    let mut stencil_passes = AspectPasses::new(commands);
    stencil(&mut stencil_passes)?;
    let mut unmerged = Vec::new();
    {
        let mut passes = depth_passes.iter_mut().filter_map(|command| match command {
            RenderCommand::HelperRender { pass, .. } => Some(pass),
            _ => None,
        });
        for command in stencil_passes.passes {
            let RenderCommand::HelperRender { pass, queries } = command else {
                unmerged.push(command);
                continue;
            };
            match passes.next() {
                Some(depth) => depth.draws.extend(pass.draws),
                None => unmerged.push(RenderCommand::HelperRender { pass, queries }),
            }
        }
    }
    Ok(depth_passes.into_iter().chain(unmerged))
}
/// The passes one plane of [`record_aspect_passes`] issues; parameters are
/// reserved on the command buffer the passes are recorded into.
pub(crate) struct AspectPasses<'a> {
    commands: &'a mut dyn HelperCommands,
    passes: Vec<RenderCommand>,
}
impl<'a> AspectPasses<'a> {
    fn new(commands: &'a mut dyn HelperCommands) -> Self {
        Self {
            commands,
            passes: Vec::new(),
        }
    }
}
impl HelperCommands for AspectPasses<'_> {
    fn device(&self) -> &Arc<Device> {
        self.commands.device()
    }
    fn record(&mut self, command: RenderCommand) -> Result<()> {
        self.passes
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("helper pass metadata"))?;
        self.passes.push(command);
        Ok(())
    }
    // Plane completion belongs to the merged native operation.
    fn finish_helper(&mut self) {}
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        self.commands.parameters(words)
    }
    fn render_access(&mut self) -> Option<&mut super::RenderAccess> {
        self.commands.render_access()
    }
}
fn stencil_state(reference: u32, write_mask: u32) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(vk::StencilOp::REPLACE)
        .pass_op(vk::StencilOp::REPLACE)
        .depth_fail_op(vk::StencilOp::REPLACE)
        .compare_op(vk::CompareOp::ALWAYS)
        .compare_mask(255)
        .write_mask(write_mask)
        .reference(reference)
}
/// Whether `source` and `destination` refer to overlapping subresources of the same memory.
pub(crate) fn views_overlap(source: &ImageView, destination: &ImageView) -> bool {
    super::hazards::transfer_ranges_overlap(source, destination)
}

/// A 2D view of one mip and layer of `view`, in its format.
pub(crate) fn single_layer_view(
    view: &Arc<ImageView>,
    mip: u32,
    layer: u32,
    aspect: vk::ImageAspectFlags,
) -> Result<Arc<ImageView>> {
    typed_single_layer_view(view, mip, layer, aspect, view.format())
}

fn color_bytes(view: &ImageView) -> Result<u32> {
    if view.range.aspect_mask != vk::ImageAspectFlags::COLOR {
        return Err(Error::Unsupported("unsigned image copy requires color"));
    }
    let [width, height, bytes] = super::image_format::block(view.format())?;
    if width != 1 || height != 1 {
        return Err(Error::Unsupported(
            "unsigned image copy compressed geometry",
        ));
    }
    Ok(bytes)
}
fn unsigned_format(component: u32, count: u32) -> Result<vk::Format> {
    use vk::Format as F;
    Ok(match (component, count) {
        (1, 1) => F::R8_UINT,
        (1, 2) => F::R8G8_UINT,
        (1, 4) => F::R8G8B8A8_UINT,
        (2, 1) => F::R16_UINT,
        (2, 2) => F::R16G16_UINT,
        (2, 4) => F::R16G16B16A16_UINT,
        (4, 1) => F::R32_UINT,
        (4, 2) => F::R32G32_UINT,
        (4, 4) => F::R32G32B32A32_UINT,
        _ => return Err(Error::Unsupported("unsigned image copy component size")),
    })
}
fn sample_grid(samples: vk::SampleCountFlags) -> Result<[u32; 2]> {
    Ok(match samples {
        vk::SampleCountFlags::TYPE_1 => [0, 0],
        vk::SampleCountFlags::TYPE_2 => [1, 0],
        vk::SampleCountFlags::TYPE_4 => [1, 1],
        vk::SampleCountFlags::TYPE_8 => [2, 1],
        vk::SampleCountFlags::TYPE_16 => [2, 2],
        vk::SampleCountFlags::TYPE_32 => [3, 2],
        vk::SampleCountFlags::TYPE_64 => [3, 3],
        _ => return Err(Error::Unsupported("image copy requested sample count")),
    })
}
/// A 2D view of one mip and layer, or `view` itself when it already is that view.
fn typed_single_layer_view(
    view: &Arc<ImageView>,
    mip: u32,
    layer: u32,
    aspect: vk::ImageAspectFlags,
    format: vk::Format,
) -> Result<Arc<ImageView>> {
    if view.kind == vk::ImageViewType::TYPE_2D
        && mip == 0
        && layer == 0
        && view.range.level_count == 1
        && view.range.aspect_mask == aspect
        && view.format() == format
        && view.identity_components()
    {
        return Ok(view.clone());
    }
    view.image.view_with_format(
        ViewInfo {
            kind: vk::ImageViewType::TYPE_2D,
            aspect,
            mips: view.range.base_mip_level + mip..view.range.base_mip_level + mip + 1,
            layers: view.range.base_array_layer + layer..view.range.base_array_layer + layer + 1,
            components: vk::ComponentMapping::default(),
        },
        format,
    )
}
