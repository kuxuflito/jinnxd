//! FSR 1 upscaling of one image view into a larger one: EASU into an image of the destination's
//! size, then RCAS into the destination. The shaders (`FsrUpscaleEasu.glsl` and
//! `FsrUpscaleRcas.glsl` under `shaders/postprocessing/`) include the FSR 1 sources of
//! presentation's FSR effect. A converted copy (`ConvertedCopy.glsl`) is the bilinear scaled copy
//! between images whose values encode light differently, which a blit cannot convert.
//!
//! FSR 1 filters perceptual values from 0 to 1. Each side of an image operation names how its
//! values encode light (`LightEncoding`): an image of square roots of linear light, the gamma 2.0
//! encoding, or of perceptual unsigned normalized values is filtered as it is; an image of linear
//! light is read as its square roots and squared again before the store, the conversion FSR 1's
//! documentation gives for linear input.
use super::{Recorder, images::TransferTarget};
use crate::{
    Device, Format, FormatNumericClass, Result,
    graphics::{
        DescriptorDeclaration, HelperBinding, ImageInfo, ImageView, NativeSampler, SamplerInfo,
        ShaderLayout, ShaderProgram, StageSource,
    },
};
use ash::vk;
use std::sync::Arc;

/// RCAS sharpening in stops below the strongest: FSR 1's default.
const SHARPNESS_STOPS: f32 = 0.2;
/// The format of the EASU result RCAS reads.
const SCALED_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// The pixels along each side of the tile one workgroup filters.
const TILE_PIXELS: u32 = 16;
/// The pixels along each side of the tile one workgroup of a converted copy writes.
const COPY_TILE_PIXELS: u32 = 8;
/// The bindings both passes declare in set 0: their parameters, the image they sample and the
/// image they store.
const PARAMETERS: u32 = 0;
const SAMPLED: u32 = 1;
const STORED: u32 = 2;

/// How the values of one side of an image operation encode light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightEncoding {
    /// Linear light from 0 to 1.
    LinearLight,
    /// Square roots of linear light from 0 to 1, or perceptual values an unsigned normalized
    /// format holds: what FSR 1 filters.
    SquareRoots,
}
impl LightEncoding {
    /// The encoding of `view` when nothing else is known: linear light in a float format,
    /// perceptual values in an unsigned normalized one.
    pub fn of(view: &ImageView) -> Self {
        let float = Format::from_vulkan(view.format())
            .is_some_and(|format| format.numeric_class() == FormatNumericClass::Float);
        if float {
            Self::LinearLight
        } else {
            Self::SquareRoots
        }
    }
}

/// The programs of the two passes and of the converted copy, their samplers and the EASU result
/// of the last upscale's size.
pub(super) struct ImageOperations {
    easu: Arc<ShaderProgram>,
    rcas: Arc<ShaderProgram>,
    convert: Arc<ShaderProgram>,
    sampler: Arc<NativeSampler>,
    bilinear: Arc<NativeSampler>,
    scaled: Option<Arc<ImageView>>,
}

impl ImageOperations {
    fn new(device: &Arc<Device>) -> Result<Self> {
        Ok(Self {
            easu: program(
                device,
                include_bytes!("../../shaders/postprocessing/FsrUpscaleEasu.spv"),
                size_of::<u32>(),
            )?,
            rcas: program(
                device,
                include_bytes!("../../shaders/postprocessing/FsrUpscaleRcas.spv"),
                2 * size_of::<u32>(),
            )?,
            convert: program(
                device,
                include_bytes!("../../shaders/postprocessing/ConvertedCopy.spv"),
                2 * size_of::<u32>(),
            )?,
            sampler: NativeSampler::new(device.clone(), &SamplerInfo::default())?,
            bilinear: NativeSampler::new(
                device.clone(),
                &SamplerInfo {
                    mag: vk::Filter::LINEAR,
                    min: vk::Filter::LINEAR,
                    ..SamplerInfo::default()
                },
            )?,
            scaled: None,
        })
    }

    /// Whether `device` can upscale or copy with conversion `source` into `destination`:
    /// single-layer colour 2D views of formats FSR 1 filters, a sampled single-sample source and
    /// a destination it can store to without a declared format.
    pub(super) fn supports(device: &Device, source: &ImageView, destination: &ImageView) -> bool {
        let plain_2d = |view: &ImageView| {
            view.kind == vk::ImageViewType::TYPE_2D
                && view.range.layer_count == 1
                && view.range.aspect_mask == vk::ImageAspectFlags::COLOR
                && filtered(view)
        };
        let storable = Format::from_vulkan(destination.format()).is_some_and(|format| {
            device
                .formats()
                .optimal(vk::FormatFeatureFlags::STORAGE_IMAGE, &[format])
        });
        device
            .enabled_features()
            .shader_storage_image_write_without_format
            && plain_2d(source)
            && plain_2d(destination)
            && source.image().info().samples == vk::SampleCountFlags::TYPE_1
            && source.usage().contains(vk::ImageUsageFlags::SAMPLED)
            && destination.usage().contains(vk::ImageUsageFlags::STORAGE)
            && storable
    }

    /// The EASU result for a destination of `extent`, made again when the extent changes.
    fn scaled(&mut self, recorder: &mut Recorder, extent: [u32; 2]) -> Result<Arc<ImageView>> {
        if let Some(scaled) = &self.scaled
            && scaled.extent()[..2] == extent
        {
            return Ok(scaled.clone());
        }
        let info = ImageInfo {
            format: SCALED_FORMAT,
            usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            ..ImageInfo::color(extent)
        };
        let image = recorder
            .images
            .allocate_image_uninitialized(info, &[])?
            .into_image()?;
        recorder.initialize_image(image.clone())?;
        let scaled = image.full_view()?;
        self.scaled = Some(scaled.clone());
        Ok(scaled)
    }

    /// Records the two passes of an upscale that `supports` accepts, from `source` in the first
    /// encoding into `destination` in the second.
    fn record(
        &mut self,
        recorder: &mut Recorder,
        (source, destination): (&Arc<ImageView>, &Arc<ImageView>),
        encodings: [LightEncoding; 2],
    ) -> Result<()> {
        let [width, height, _] = destination.extent();
        let scaled = self.scaled(recorder, [width, height])?;
        let groups = [width.div_ceil(TILE_PIXELS), height.div_ceil(TILE_PIXELS), 1];
        let [source_linear, destination_linear] =
            encodings.map(|encoding| u32::from(encoding == LightEncoding::LinearLight));
        let easu = recorder.stage_words(&[source_linear])?;
        recorder.helper_dispatch(
            &self.easu,
            &[
                (PARAMETERS, HelperBinding::Buffer(&easu)),
                (SAMPLED, sampled(source, &self.sampler)),
                (STORED, HelperBinding::image(&scaled)),
            ],
            groups,
        )?;
        let rcas = recorder.stage_words(&[SHARPNESS_STOPS.to_bits(), destination_linear])?;
        recorder.helper_dispatch(
            &self.rcas,
            &[
                (PARAMETERS, HelperBinding::Buffer(&rcas)),
                (SAMPLED, sampled(&scaled, &self.sampler)),
                (STORED, HelperBinding::image(destination)),
            ],
            groups,
        )
    }

    /// Records a converted copy that `supports` accepts, from `source` in the first encoding into
    /// `destination` in the second.
    fn record_conversion(
        &self,
        recorder: &mut Recorder,
        (source, destination): (&Arc<ImageView>, &Arc<ImageView>),
        encodings: [LightEncoding; 2],
    ) -> Result<()> {
        let [width, height, _] = destination.extent();
        let groups = [
            width.div_ceil(COPY_TILE_PIXELS),
            height.div_ceil(COPY_TILE_PIXELS),
            1,
        ];
        let parameters = recorder.stage_words(
            &encodings.map(|encoding| u32::from(encoding == LightEncoding::LinearLight)),
        )?;
        recorder.helper_dispatch(
            &self.convert,
            &[
                (PARAMETERS, HelperBinding::Buffer(&parameters)),
                (SAMPLED, sampled(source, &self.bilinear)),
                (STORED, HelperBinding::image(destination)),
            ],
            groups,
        )
    }
}

/// What an image operation of [`Recorder::image_operation`] records.
#[derive(Clone, Copy)]
pub(super) enum ImageOperation {
    Upscale,
    ConvertedCopy,
}

impl Recorder {
    /// Upscales `source` in the first encoding into `destination` in the second with FSR 1, or
    /// copies it with conversion, in command order.
    pub(super) fn image_operation(
        &mut self,
        operation: ImageOperation,
        (source, destination): (Arc<ImageView>, Arc<ImageView>),
        encodings: [LightEncoding; 2],
    ) -> Result<()> {
        let mut operations = match self.image_operations.take() {
            Some(operations) => operations,
            None => ImageOperations::new(&self.device)?,
        };
        let recorded = self.with_transfers(TransferTarget::Main, |recorder| {
            let views = (&source, &destination);
            match operation {
                ImageOperation::Upscale => operations.record(recorder, views, encodings),
                ImageOperation::ConvertedCopy => {
                    operations.record_conversion(recorder, views, encodings)
                }
            }
        });
        self.image_operations = Some(operations);
        recorded
    }
}

/// Whether FSR 1 filters `view`'s format: unsigned normalized or float.
fn filtered(view: &ImageView) -> bool {
    Format::from_vulkan(view.format()).is_some_and(|format| {
        matches!(
            format.numeric_class(),
            FormatNumericClass::UnsignedNormalized | FormatNumericClass::Float
        )
    })
}

fn sampled<'a>(view: &'a Arc<ImageView>, sampler: &'a Arc<NativeSampler>) -> HelperBinding<'a> {
    HelperBinding::Image {
        view,
        sampler: Some(sampler),
    }
}

/// A pass's program from `spirv`, with parameters of `parameter_bytes`.
#[cold]
fn program(
    device: &Arc<Device>,
    spirv: &[u8],
    parameter_bytes: usize,
) -> Result<Arc<ShaderProgram>> {
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    // SAFETY: The words are a Vulkan 1.1 compute module `compile.sh` builds and validates. Its
    // only optional capability, storing to an image without a declared format, is a device
    // feature `ImageOperations::supports` requires, and the layout below declares the module's
    // three bindings with their kinds.
    let stage = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into()) }?;
    let declaration = |binding, kind, min_size| DescriptorDeclaration {
        set: 0,
        binding,
        kind,
        count: 1,
        stages: vk::ShaderStageFlags::COMPUTE,
        min_size,
    };
    ShaderProgram::new(
        device.clone(),
        vec![stage],
        ShaderLayout {
            descriptors: vec![
                declaration(
                    PARAMETERS,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    parameter_bytes as u64,
                ),
                declaration(SAMPLED, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 0),
                declaration(STORED, vk::DescriptorType::STORAGE_IMAGE, 0),
            ],
            push_constants: Vec::new(),
        },
    )
}
