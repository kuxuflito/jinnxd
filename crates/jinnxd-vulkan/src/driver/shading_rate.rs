//! Converts the indexed guest shading rate surface to the attachment's native rates.
use super::{DriverBinding, DriverDescriptor, DriverRange, DriverRecorder, Recorder};
use crate::{
    Error, Result,
    compute::{ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    device::FragmentRate,
    graphics::{
        BufferMemoryClass, DescriptorDeclaration, ImageInfo, ImageView, NativeBuffer, NativeImage,
        ShaderLayout, ShaderProgram, StageSource,
    },
};
use ash::vk;
use std::sync::Arc;

/// A palette packs sixteen rates of `RATE_BITS` each, the first for a constant surface.
const RATE_BITS: u32 = 4;
const RATE_MASK: u64 = (1 << RATE_BITS) - 1;
/// A value whose every rate is one, for spreading a rate to all sixteen entries.
const EVERY_RATE: u64 = 0x1111_1111_1111_1111;
/// NVN palette codes: 0 shades no fragment, 1 to 4 supersample and 5 to 11 are the coarse
/// rates, the first of them one invocation per pixel.
const NVN_NO_INVOCATIONS: u64 = 0;
const NVN_SUPERSAMPLE_RATES: std::ops::RangeInclusive<u64> = 1..=4;
const NVN_COARSE_RATES: std::ops::RangeInclusive<u64> = 5..=11;
const NVN_ONE_PER_PIXEL: u64 = *NVN_COARSE_RATES.start();
const FULL_RATE: u64 = NVN_ONE_PER_PIXEL * EVERY_RATE;
/// KHR attachment codes, (log2 width << 2) | log2 height, of the NVN coarse rates in order:
/// 1x1, 2x1, 1x2, 2x2, 4x2, 2x4 and 4x4.
const VK_COARSE_RATES: [u64; 7] = [0, 4, 1, 5, 9, 6, 10];
/// The low bits of a KHR attachment code that hold the log2 height.
const LOG2_HEIGHT_BITS: u64 = 2;
/// Above the coarse rates, the NV extension's codes: supersampling from 11 to 14, then 15 for no
/// invocations.
const VK_LAST_COARSE_RATE: u64 = 10;
/// The KHR codes of the NVN supersampling rates in order, 16 to 2 invocations per pixel.
const VK_SUPERSAMPLE_RATES: [u64; 4] = [14, 13, 12, 11];
const VK_NO_INVOCATIONS: u64 = 15;
const VIEWPORTS: usize = 16;
const GROUP_WORDS: u32 = 64;
/// Converted attachments kept for reuse, so a game that alternates between palettes converts
/// each once while its source stays unwritten.
const KEPT_ATTACHMENTS: usize = 4;

pub(super) struct Rates {
    source: Option<Arc<ImageView>>,
    palettes: [u64; VIEWPORTS],
    viewport_index: bool,
    /// A draw's program can write the viewport or a separate palette index.
    selection: Option<Selection>,
    check_program: bool,
    /// What the selection's draws need on the current targets, once decided.
    need: Option<Need>,
    has_rates: bool,
    compiler: Arc<ComputeCompiler>,
    program: Option<Arc<ShaderProgram>>,
    /// The converted attachments.
    attachments: Vec<Attachment>,
    /// The attachment of the last rendering instance of the current targets that had one.
    target_attachment: Option<usize>,
    /// The open or last rendering instance began with `target_attachment`.
    attached: bool,
    /// Counts the commands that may have written the source's texels.
    source_writes: u64,
    /// Counts the conversions, for choosing the attachment unused longest.
    conversions: u64,
    indices: Option<Arc<NativeBuffer>>,
    converted: Option<Arc<NativeBuffer>>,
}
/// A converted rate attachment and what it holds.
struct Attachment {
    view: Arc<ImageView>,
    parameters: RateParameters,
    /// `Rates::source_writes` at an indexed conversion, which read the source's texels.
    source_writes: Option<u64>,
    /// `Rates::conversions` at its last use.
    used: u64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Palette {
    Fixed(u8),
    Shader,
    Viewport,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Selection {
    palette: Palette,
    image_writes: bool,
}
/// How the selection's draws take their rates: from an attachment converted with `parameters`,
/// or as one fragment size, which ignores any attachment, where the device sets their uniform
/// rate without one.
struct Need {
    parameters: RateParameters,
    size: Option<vk::Extent2D>,
}
/// How a draw's program changed the selection.
enum SelectionChange {
    Unchanged,
    /// The palette stays: the attachment's rates do too.
    SamePalette,
    Palette,
}
impl Rates {
    pub(super) fn new(compiler: Arc<ComputeCompiler>) -> Self {
        Self {
            source: None,
            palettes: [FULL_RATE; VIEWPORTS],
            viewport_index: false,
            selection: None,
            check_program: false,
            need: None,
            has_rates: false,
            compiler,
            program: None,
            attachments: Vec::new(),
            target_attachment: None,
            attached: false,
            source_writes: 0,
            conversions: 0,
            indices: None,
            converted: None,
        }
    }
    fn update_selection(&mut self, program: &ShaderProgram) -> SelectionChange {
        self.check_program = false;
        let outputs = &program.metadata().shading_rate;
        let palette = if self.viewport_index {
            if outputs.viewport {
                Palette::Viewport
            } else {
                Palette::Fixed(0)
            }
        } else {
            outputs.fixed_index.map_or(Palette::Shader, Palette::Fixed)
        };
        let selection = Selection {
            palette,
            image_writes: outputs.image_writes,
        };
        if self.selection == Some(selection) {
            return SelectionChange::Unchanged;
        }
        // The program's image writes may have changed the source; a barrier, which ends
        // rendering, orders them before the attachment's reads, as on the console.
        if self.selection.is_some_and(|old| old.image_writes) {
            self.source_written();
        }
        let palette_changed = self.selection.is_none_or(|old| old.palette != palette);
        self.selection = Some(selection);
        match palette_changed {
            true => SelectionChange::Palette,
            false => SelectionChange::SamePalette,
        }
    }
    pub(super) fn program_changed(&mut self) {
        self.check_program = self.has_rates;
    }
    pub(super) fn source_may_change(&mut self) {
        self.source_written();
    }
    /// A command wrote `image` or bound its memory, which may change the source's texels.
    pub(super) fn image_written(&mut self, image: &NativeImage) {
        if self
            .source
            .as_ref()
            .is_some_and(|source| super::sparse::may_share_memory(&source.image, image))
        {
            self.source_written();
        }
    }
    /// A command may have written the source's texels: indexed conversions are stale.
    fn source_written(&mut self) {
        self.source_writes += 1;
    }
    pub(super) fn viewport_changed(&mut self) -> bool {
        let changes = self.viewport_dependent();
        if changes {
            self.need = None;
        }
        changes
    }
    /// The render targets changed after their rendering instance ended.
    pub(super) fn targets_changed(&mut self) {
        self.need = None;
        self.target_attachment = None;
    }
    /// The fragment rate of the selection's draws, or one pixel ignoring any open rate
    /// attachment when shading rates are off inside a rendering instance that began with one.
    pub(super) fn fragment_rate(&self) -> FragmentRate {
        if let Some(size) = self.need.as_ref().and_then(|need| need.size) {
            FragmentRate::Size(size)
        } else if !self.has_rates && self.attached {
            FragmentRate::Size(vk::Extent2D {
                width: 1,
                height: 1,
            })
        } else {
            FragmentRate::Attachment
        }
    }
    /// The `source_writes` an attachment converted with `parameters` reads the source at: only
    /// an indexed conversion reads its texels.
    fn conversion_source_writes(&self, parameters: &RateParameters) -> Option<u64> {
        (parameters.uniform.is_none() && self.source.is_some()).then_some(self.source_writes)
    }
    /// Whether attachment `index` holds the conversion with `parameters`.
    fn holds(&self, index: usize, parameters: &RateParameters) -> bool {
        let attachment = &self.attachments[index];
        attachment.parameters == *parameters
            && attachment.source_writes == self.conversion_source_writes(parameters)
    }
    /// The attachment of the current targets while it covers `tiles` and its conversion read
    /// the source's current texels, or the most recently used current kept attachment of `tiles`,
    /// so that a pass beginning with a uniform rate keeps the attachment ready for later draws.
    fn target_attachment_current(&self, tiles: [u32; 2]) -> Option<usize> {
        let is_current = |index: usize| {
            let attachment = &self.attachments[index];
            attachment.view.extent()[..2] == tiles
                && attachment
                    .source_writes
                    .is_none_or(|writes| writes == self.source_writes)
        };
        if let Some(index) = self.target_attachment.filter(|&index| is_current(index)) {
            return Some(index);
        }
        (0..self.attachments.len())
            .filter(|&index| is_current(index))
            .max_by_key(|&index| self.attachments[index].used)
    }
    pub(super) fn rendering_ended(&mut self, targets: &super::draw::Targets) {
        let Some(source) = &self.source else {
            return;
        };
        let writes = self
            .selection
            .is_some_and(|selection| selection.image_writes)
            || targets
                .colors
                .iter()
                .flatten()
                .any(|view| Arc::ptr_eq(&view.image, &source.image));
        if writes {
            self.source_written();
        }
    }
    fn viewport_dependent(&self) -> bool {
        self.selection
            .is_some_and(|selection| selection.palette == Palette::Viewport)
    }
}
/// Header words: source width and height, attachment width and height, tile size, viewports.
const HEADER: usize = 6;
const VIEWPORT_COUNT_WORD: usize = 5;
/// Viewport record words: the rectangle's corners and the 64-bit palette.
const ENTRY: usize = 6;

/// The conversion shader's header followed by one rectangle and packed palette per viewport.
#[derive(Clone, PartialEq, Eq)]
struct RateParameters {
    words: [u32; HEADER + VIEWPORTS * ENTRY],
    /// A single attachment value covers all selected source indices and viewports.
    uniform: Option<u32>,
}
impl RateParameters {
    fn used(&self) -> &[u32] {
        &self.words[..HEADER + self.words[VIEWPORT_COUNT_WORD] as usize * ENTRY]
    }
}
// Each attachment tile has one rate. An overlap cannot discard or supersample only one viewport.
fn check_overlap(previous: &[u32], rect: [u32; 4], rate: u64, tile: u32) -> Result<()> {
    for other in previous.chunks_exact(ENTRY) {
        let intersects = (0..2).all(|axis| {
            rect[axis] / tile < other[axis + 2].div_ceil(tile)
                && other[axis] / tile < rect[axis + 2].div_ceil(tile)
        });
        let other_rate = u64::from(other[4]) | (u64::from(other[5]) << 32);
        if rate != other_rate
            && intersects
            && (0..u64::BITS / RATE_BITS).any(|s| {
                let a = (rate >> (RATE_BITS * s)) & RATE_MASK;
                let b = (other_rate >> (RATE_BITS * s)) & RATE_MASK;
                a != b && a.max(b) > VK_LAST_COARSE_RATE
            })
        {
            return Err(Error::Unsupported(
                "overlapping viewports with distinct cull or supersample shading rates",
            ));
        }
    }
    Ok(())
}
impl Rates {
    fn parameters(
        &self,
        device: &crate::Device,
        selection: Selection,
        viewports: &[vk::Viewport],
        [width, height]: [u32; 2],
        tile: u32,
    ) -> Result<RateParameters> {
        let shared;
        let tables = match selection.palette {
            Palette::Viewport => &self.palettes[..viewports.len()],
            Palette::Fixed(table) => std::slice::from_ref(&self.palettes[usize::from(table)]),
            Palette::Shader => {
                shared = shared_palette(&self.palettes, self.source.is_some())?;
                std::slice::from_ref(&shared)
            }
        };
        let [sw, sh] = self.source.as_ref().map_or([0; 2], |v| {
            let [w, h, _] = v.extent();
            [w, h]
        });
        let mut words = [0u32; HEADER + VIEWPORTS * ENTRY];
        words[..HEADER].copy_from_slice(&[sw, sh, width, height, tile, tables.len() as u32]);
        let mut uniform = Some(0);
        for (i, &table) in tables.iter().enumerate() {
            // The conversion ignores the rectangle of a single record.
            let rect = if tables.len() > 1 {
                let v = viewports[i];
                [
                    v.x.min(v.x + v.width).floor() as u32,
                    v.y.min(v.y + v.height).floor() as u32,
                    v.x.max(v.x + v.width).ceil() as u32,
                    v.y.max(v.y + v.height).ceil() as u32,
                ]
            } else {
                [0; 4]
            };
            let rate = native_table(table, self.source.is_none(), device)?;
            let color = (rate & RATE_MASK) as u32;
            uniform = if (i == 0 || uniform == Some(color))
                && (self.source.is_none() || rate == u64::from(color) * EVERY_RATE)
            {
                Some(color)
            } else {
                None
            };
            let base = HEADER + i * ENTRY;
            words[base..base + 4].copy_from_slice(&rect);
            words[base + 4] = rate as u32;
            words[base + 5] = (rate >> 32) as u32;
            check_overlap(&words[HEADER..base], rect, rate, tile)?;
        }
        Ok(RateParameters { words, uniform })
    }
}
/// One KHR attachment texel serves every primitive at that tile. Keep rates the
/// shader's palettes agree on and shade at full rate where their coarse rates differ.
fn shared_palette(tables: &[u64], indexed: bool) -> Result<u64> {
    let used = if indexed { u64::MAX } else { RATE_MASK };
    let mut shared = tables[0] & used;
    for &table in &tables[1..] {
        let mut differences = (table ^ shared) & used;
        while differences != 0 {
            let shift = differences.trailing_zeros() / RATE_BITS * RATE_BITS;
            let a = (shared >> shift) & RATE_MASK;
            let b = (table >> shift) & RATE_MASK;
            if !NVN_COARSE_RATES.contains(&a) || !NVN_COARSE_RATES.contains(&b) {
                return Err(Error::Unsupported(
                    "shader-selected palettes with different culling or supersampling rates",
                ));
            }
            let nibble = RATE_MASK << shift;
            shared = (shared & !nibble) | (NVN_ONE_PER_PIXEL << shift);
            differences &= !nibble;
        }
    }
    Ok(shared)
}
impl DriverRecorder {
    /// Sets the indexed rate surface, its sixteen packed palettes and their selector.
    pub fn set_shading_rate(
        &mut self,
        source: Option<&Arc<ImageView>>,
        palettes: &[u64; VIEWPORTS],
        viewport_index: bool,
    ) {
        let source = source.cloned();
        self.send_with(palettes, &[] as &[u8], move |recorder, palettes, _| {
            let rates = &recorder.rates;
            let same_source = match (&rates.source, &source) {
                (Some(old), Some(new)) => Arc::ptr_eq(old, new),
                (None, None) => true,
                _ => false,
            };
            if same_source && rates.viewport_index == viewport_index && rates.palettes == palettes {
                return Ok(());
            }
            if rates.selection.is_some_and(|old| old.image_writes)
                || (recorder.targets.rendering
                    && rates.source.as_ref().is_some_and(|old| {
                        recorder
                            .targets
                            .colors
                            .iter()
                            .flatten()
                            .any(|view| Arc::ptr_eq(&view.image, &old.image))
                    }))
            {
                recorder.rates.source_written();
            }
            recorder.rates.source = source;
            recorder.rates.viewport_index = viewport_index;
            recorder.rates.palettes.copy_from_slice(palettes);
            recorder.rates.has_rates = if recorder.rates.source.is_some() {
                palettes.iter().any(|&table| table != FULL_RATE)
            } else {
                palettes
                    .iter()
                    .any(|&table| table & RATE_MASK != NVN_ONE_PER_PIXEL)
            };
            recorder.rates.selection = None;
            recorder.rates.need = None;
            if !same_source {
                recorder.rates.source_writes += 1;
            }
            recorder.rates.check_program = recorder.rates.has_rates;
            Ok(())
        });
    }
}
impl Recorder {
    /// Selects the palette of a draw's program. A palette whose draws need an attachment the
    /// open rendering instance does not have ends the instance; the next one begins with it.
    pub(super) fn select_rate_program(&mut self, program: &ShaderProgram) -> Result<()> {
        if !self.rates.check_program {
            if !self.rates.has_rates && self.rates.source.is_some() && program.writes_images() {
                self.rates.source_may_change();
            }
            return Ok(());
        }
        match self.rates.update_selection(program) {
            SelectionChange::Unchanged | SelectionChange::SamePalette => {}
            SelectionChange::Palette => {
                let need = self.selection_need()?;
                let served = need.size.is_some()
                    || self.rates.attached
                        && self
                            .rates
                            .target_attachment
                            .is_some_and(|index| self.rates.holds(index, &need.parameters));
                self.rates.need = Some(need);
                if self.targets.rendering && !served {
                    self.end_rendering_without_buffer_writes()?;
                }
            }
        }
        Ok(())
    }
    /// What the selection's draws need on the current targets and viewports: a fragment size
    /// for a uniform coarse rate the device sets without an attachment, otherwise an attachment.
    fn selection_need(&self) -> Result<Need> {
        let selection = self.rates.selection.expect("a program selected a palette");
        let tile = self.rate_tile();
        let parameters = self.rates.parameters(
            &self.device,
            selection,
            &self.state.viewports,
            self.targets.extent.map(|n| n.div_ceil(tile)),
            tile,
        )?;
        let pipeline_sizes = self
            .device
            .enabled_features()
            .pipeline_fragment_shading_rate;
        let size = parameters
            .uniform
            .and_then(|code| coarse_size(u64::from(code), pipeline_sizes));
        Ok(Need { parameters, size })
    }
    fn rate_tile(&self) -> u32 {
        self.device
            .capabilities()
            .shading_rate_tile
            .expect("a palette requires attachment shading rate")
    }
    /// The rate attachment a rendering instance of the current targets begins with: the one the
    /// selection needs, or for a fragment size the targets' attachment while it stays current,
    /// which the size ignores until a later draw of the instance needs it.
    pub(super) fn rate_attachment(
        &mut self,
        command: vk::CommandBuffer,
    ) -> Result<Option<vk::RenderingFragmentShadingRateAttachmentInfoKHR<'static>>> {
        self.rates.attached = false;
        if self.rates.selection.is_none() {
            return Ok(None);
        }
        let tile = self.rate_tile();
        let tiles = self.targets.extent.map(|n| n.div_ceil(tile));
        if self.rates.need.is_none() {
            self.rates.need = Some(self.selection_need()?);
        }
        let index = match &self.rates.need {
            Some(Need {
                parameters,
                size: None,
            }) => {
                let parameters = parameters.clone();
                self.converted_attachment(command, parameters, tiles)?
            }
            _ => {
                let Some(index) = self.rates.target_attachment_current(tiles) else {
                    return Ok(None);
                };
                self.rates.attachments[index].used = self.rates.conversions;
                index
            }
        };
        self.rates.target_attachment = Some(index);
        self.rates.attached = true;
        Ok(Some(self.attachment_info(index, tile)))
    }
    /// The attachment holding the conversion of `tiles` with `parameters`: a kept one that holds
    /// it, otherwise one converted now.
    fn converted_attachment(
        &mut self,
        command: vk::CommandBuffer,
        parameters: RateParameters,
        tiles: [u32; 2],
    ) -> Result<usize> {
        self.rates.conversions += 1;
        let used = self.rates.conversions;
        if let Some(index) =
            (0..self.rates.attachments.len()).find(|&index| self.rates.holds(index, &parameters))
        {
            self.rates.attachments[index].used = used;
            return Ok(index);
        }
        let source_writes = self.rates.conversion_source_writes(&parameters);
        let index = self.attachment_slot(tiles, parameters.clone(), source_writes, used)?;
        let view = self.rates.attachments[index].view.clone();
        self.order_conversion(command);
        if let Some(color) = parameters.uniform {
            // SAFETY: The part retains the transfer destination in GENERAL through completion.
            unsafe {
                self.device.raw.cmd_clear_color_image(
                    command,
                    view.image.handle,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue { uint32: [color; 4] },
                    &[view.range],
                )
            };
        } else {
            let source = self.rates.source.clone();
            self.convert_rates(command, source.as_ref(), &view, parameters.used())?;
        }
        self.order_attachment_reads(command, &view);
        Ok(index)
    }
    /// The attachment a new conversion of `extent` tiles with `parameters` writes, marked as
    /// holding them: a new one while fewer than `KEPT_ATTACHMENTS` exist, otherwise the one
    /// unused longest, replaced when its extent differs. `source_writes` and `used` are the
    /// conversion's `Attachment` fields.
    fn attachment_slot(
        &mut self,
        extent: [u32; 2],
        parameters: RateParameters,
        source_writes: Option<u64>,
        used: u64,
    ) -> Result<usize> {
        let attachments = &self.rates.attachments;
        let index = if attachments.len() < KEPT_ATTACHMENTS {
            attachments.len()
        } else {
            (0..attachments.len())
                .min_by_key(|&index| attachments[index].used)
                .expect("attachments are kept")
        };
        if let Some(attachment) = self.rates.attachments.get_mut(index)
            && attachment.view.extent()[..2] == extent
        {
            attachment.parameters = parameters;
            attachment.source_writes = source_writes;
            attachment.used = used;
            return Ok(index);
        }
        let image = NativeImage::self_managed(
            self.device.clone(),
            ImageInfo {
                format: vk::Format::R8_UINT,
                usage: vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
                ..ImageInfo::color(extent)
            },
        )?;
        let attachment = Attachment {
            view: image.full_view()?,
            parameters,
            source_writes,
            used,
        };
        self.initialize_image(image)?;
        if index == self.rates.attachments.len() {
            self.rates.attachments.push(attachment);
        } else {
            self.rates.attachments[index] = attachment;
        }
        Ok(index)
    }
    /// Orders a conversion after every earlier write of its source, which any command may have
    /// written, and after the earlier uses of its scratch buffers and attachment.
    fn order_conversion(&self, command: vk::CommandBuffer) {
        self.barrier_between(
            command,
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
            ),
            (
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            ),
        );
    }
    /// Orders the conversion's writes of `view` before rendering reads it as the attachment.
    fn order_attachment_reads(&self, command: vk::CommandBuffer, view: &ImageView) {
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(view.image.handle)
            .subresource_range(view.range);
        // SAFETY: Outside rendering in the open part; the part keeps the attachment.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }
    /// Orders the conversion's step from `source` writes to `destination` reads of `buffer`.
    fn order_scratch(
        &self,
        command: vk::CommandBuffer,
        buffer: vk::Buffer,
        (source_stage, source_access): (vk::PipelineStageFlags, vk::AccessFlags),
        (destination_stage, destination_access): (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(source_access)
            .dst_access_mask(destination_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        // SAFETY: Outside rendering in the open part, which keeps the scratch buffer.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                command,
                source_stage,
                destination_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
    }

    /// The rendering instance's description of attachment `index`, which the part keeps.
    fn attachment_info(
        &mut self,
        index: usize,
        tile: u32,
    ) -> vk::RenderingFragmentShadingRateAttachmentInfoKHR<'static> {
        let view = self.rates.attachments[index].view.clone();
        let info = vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
            .image_view(view.handle)
            .image_layout(vk::ImageLayout::GENERAL)
            .shading_rate_attachment_texel_size(vk::Extent2D {
                width: tile,
                height: tile,
            });
        self.kept().views.push(view);
        info
    }

    fn convert_rates(
        &mut self,
        command: vk::CommandBuffer,
        source: Option<&Arc<ImageView>>,
        target: &Arc<ImageView>,
        parameters: &[u32],
    ) -> Result<()> {
        let [sw, sh, width, height] = parameters[..4] else {
            unreachable!()
        };
        let input_size = u64::from(sw) * u64::from(sh);
        let output_size = u64::from(width) * u64::from(height);
        let input = scratch(
            &self.domain,
            &mut self.rates.indices,
            input_size.max(4).next_multiple_of(4),
        )?;
        let output = scratch(
            &self.domain,
            &mut self.rates.converted,
            output_size.next_multiple_of(4),
        )?;
        if let Some(view) = source {
            if view.image.info.kind != vk::ImageType::TYPE_2D
                || view.range.aspect_mask != vk::ImageAspectFlags::COLOR
                || view.image.info.samples != vk::SampleCountFlags::TYPE_1
                || view.transfer_block()? != [1, 1, 1]
                || view.range.layer_count != 1
            {
                return Err(Error::Unsupported(
                    "a shading rate image other than a single byte per tile in a 2D surface",
                ));
            }
            let region = copy_region(view, sw, sh);
            // SAFETY: The image is in GENERAL. The input holds all texels of the selected mip and layer.
            unsafe {
                self.device.raw.cmd_copy_image_to_buffer(
                    command,
                    view.image.handle,
                    vk::ImageLayout::GENERAL,
                    input.inner.handle,
                    &[region],
                );
            }
            self.kept().views.push(view.clone());
            self.order_scratch(
                command,
                input.inner.handle,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                ),
            );
        }
        if self.rates.program.is_none() {
            self.rates.program = Some(prepare(&self.rates.compiler)?);
        }
        let program = self.rates.program.as_ref().unwrap().clone();
        let params = self.stage_words(parameters)?;
        let buffers = [
            (&input, 0, input_size.max(4).next_multiple_of(4)),
            (&output, 0, output_size.next_multiple_of(4)),
            (&params.buffer, params.offset, params.size),
        ];
        let descriptors = std::array::from_fn::<_, 3, _>(|i| {
            let (buffer, offset, size) = buffers[i];
            DriverDescriptor {
                set: 1,
                binding: i as u32,
                value: DriverBinding::Buffer(DriverRange {
                    buffer: self.helper_buffer(i as u32, buffer),
                    offset,
                    size,
                }),
            }
        });
        // SAFETY: The recorder is outside rendering. The part keeps the shader and all descriptors.
        unsafe { program.bind(command) };
        self.bind_descriptors_at(
            command,
            &program,
            &descriptors,
            &[],
            vk::PipelineBindPoint::COMPUTE,
        )?;
        self.emitted.reset();
        let groups_x = width.div_ceil(4 * GROUP_WORDS);
        let groups_y = (output_size as u32).div_ceil(4 * GROUP_WORDS * groups_x);
        // SAFETY: The shader checks the final partial word, and each scratch range covers its extent.
        unsafe {
            self.device.raw.cmd_dispatch(command, groups_x, groups_y, 1);
            self.device.unbind_compute_shader(command);
        }
        self.keep_program(&program);
        self.order_scratch(
            command,
            output.inner.handle,
            (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
            ),
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            ),
        );
        // SAFETY: The output contains the target's packed R8 texels and the destination is in GENERAL.
        unsafe {
            self.device.raw.cmd_copy_buffer_to_image(
                command,
                output.inner.handle,
                target.image.handle,
                vk::ImageLayout::GENERAL,
                &[copy_region(target, width, height)],
            )
        };
        Ok(())
    }
}
fn copy_region(view: &ImageView, width: u32, height: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(view.range.base_mip_level)
                .base_array_layer(view.range.base_array_layer)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
}
fn scratch(
    domain: &crate::graphics::MemoryAllocationDomain,
    saved: &mut Option<Arc<NativeBuffer>>,
    size: u64,
) -> Result<Arc<NativeBuffer>> {
    if saved.as_ref().is_none_or(|buffer| buffer.size() < size) {
        *saved = Some(domain.allocate(size, BufferMemoryClass::DeviceLocal)?);
    }
    Ok(saved.as_ref().unwrap().clone())
}
/// The fragment size of KHR attachment code `code` when draws can take it without an
/// attachment: a coarse rate, and above one pixel only with `pipeline_sizes`.
fn coarse_size(code: u64, pipeline_sizes: bool) -> Option<vk::Extent2D> {
    (code <= VK_LAST_COARSE_RATE && (code == VK_COARSE_RATES[0] || pipeline_sizes)).then(|| {
        vk::Extent2D {
            width: 1 << (code >> LOG2_HEIGHT_BITS),
            height: 1 << (code & ((1 << LOG2_HEIGHT_BITS) - 1)),
        }
    })
}
/// The NVN codes in KHR attachment encoding.
fn native_table(table: u64, constant: bool, device: &crate::Device) -> Result<u64> {
    let features = device.enabled_features();
    let mut packed = 0;
    for i in 0..if constant { 1 } else { u64::BITS / RATE_BITS } {
        let code = (table >> (i * RATE_BITS)) & RATE_MASK;
        let rate = match code {
            NVN_NO_INVOCATIONS if features.no_invocation_fragment_shading_rates => {
                VK_NO_INVOCATIONS
            }
            NVN_NO_INVOCATIONS => {
                return Err(Error::Unsupported(
                    "a culling shading rate palette requires noInvocationFragmentShadingRates",
                ));
            }
            code if NVN_SUPERSAMPLE_RATES.contains(&code) => {
                if !features.supersample_fragment_shading_rates {
                    return Err(Error::Unsupported(
                        "a supersampling shading rate palette requires supersampleFragmentShadingRates",
                    ));
                }
                VK_SUPERSAMPLE_RATES[(code - NVN_SUPERSAMPLE_RATES.start()) as usize]
            }
            code if NVN_COARSE_RATES.contains(&code) => {
                VK_COARSE_RATES[(code - NVN_COARSE_RATES.start()) as usize]
            }
            _ => return Err(Error::Unsupported("reserved shading rate palette entry")),
        };
        packed |= rate << (i * RATE_BITS);
    }
    Ok(packed)
}
#[cold]
fn prepare(compiler: &ComputeCompiler) -> Result<Arc<ShaderProgram>> {
    let code = include_bytes!("../../shaders/image-helpers/shading-rate.comp.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let layout = ShaderLayout {
        descriptors: (0..3)
            .map(|binding| DescriptorDeclaration {
                set: 1,
                binding,
                min_size: 4,
                kind: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
            })
            .collect(),
        push_constants: vec![],
    };
    // SAFETY: The embedded shader declares these three buffers and this local size. The
    // recorder supplies their dimensions and the exact number of viewport records it stages.
    let source = unsafe {
        ProgramSource::new(
            vec![StageSource::new(vk::ShaderStageFlags::COMPUTE, code)?],
            layout,
            Some([GROUP_WORDS, 1, 1]),
        )?
    };
    let ticket = compiler
        .try_prepare_program(source, Priority::Demand)
        .map_err(|_| Error::Unsupported("shading rate helper admission"))?;
    match ticket.wait() {
        ProgramStatus::Ready(program) => Ok(program),
        ProgramStatus::Failed(error) | ProgramStatus::CaptureRequired(error) => Err(error.into()),
        _ => Err(Error::Unsupported("shading rate helper cancelled")),
    }
}
