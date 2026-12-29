//! Immutable guest bytes and specialization for asynchronous shader workers.
use crate::{GpuAddressSpace, MapError, TextureDescriptor};
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_shader::{
    BindingPolicy, CaptureError, ComparisonFunction, ComparisonMipmap, ComparisonTexel,
    CompilationInput, CompileOptions, ComputeState, GRAPHICS_HEADER_WORDS, HostCapabilities,
    ResourceCapture, SamplerComparison, ShaderComparison, ShaderIsa, Stage, StageCapture,
    TextureComparison, TextureState, TransformFeedback,
};
use jinnxd_vulkan::{Error as VulkanError, FormatNumericClass, compute::ProgramSource};

/// Initial page capture; further decoded words use recoverable capture requests.
pub const MAX_CODE_BYTES: usize = 4096;
pub const MAX_CONSTANT_BUFFER_BYTES: usize = 64 * 1024;

/// Where a program's code starts in guest memory, and which of its bytes a
/// translation capture keeps: a graphics stage's code follows its
/// instruction set's program header, of which a capture keeps the first 80
/// bytes, the part translation reads. A compute program has no header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProgramLayout {
    Compute,
    Graphics(ShaderIsa),
}
impl ProgramLayout {
    pub(crate) fn of(stage: Stage, isa: ShaderIsa) -> Self {
        if stage == Stage::Compute {
            Self::Compute
        } else {
            Self::Graphics(isa)
        }
    }
    /// The bytes from the program address to the code.
    pub(crate) fn code_offset(self) -> u64 {
        match self {
            Self::Compute => 0,
            Self::Graphics(isa) => isa.graphics_header_words() as u64 * 8,
        }
    }
    /// The header bytes a capture keeps before the code.
    fn captured_header_bytes(self) -> usize {
        match self {
            Self::Compute => 0,
            Self::Graphics(_) => GRAPHICS_HEADER_WORDS * 8,
        }
    }
    /// The guest addresses of a capture's first `length` bytes, for a
    /// program at `address`: the captured header, then the code. Each part
    /// is the guest address and the capture's byte range there.
    pub(crate) fn guest_ranges(
        self,
        address: u64,
        length: usize,
    ) -> [(u64, std::ops::Range<usize>); 2] {
        let header = self.captured_header_bytes().min(length);
        [
            (address, 0..header),
            (address.wrapping_add(self.code_offset()), header..length),
        ]
    }
    /// The smallest initial capture: the whole header, or one word of a
    /// compute program.
    fn minimum_capture(self) -> usize {
        match self {
            Self::Compute => 8,
            Self::Graphics(_) => self.code_offset() as usize,
        }
    }
}

#[derive(Debug)]
pub enum ShaderCaptureError {
    Memory(MapError),
    RequestedWindow {
        purpose: &'static str,
        address: u64,
        offset: u64,
        size: u64,
        source: MapError,
    },
    Capture(CaptureError),
    Program(VulkanError),
    Invalid(&'static str),
}
impl std::fmt::Display for ShaderCaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shader capture: {self:?}")
    }
}
impl std::error::Error for ShaderCaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RequestedWindow { source, .. } => Some(source),
            _ => None,
        }
    }
}
impl From<MapError> for ShaderCaptureError {
    fn from(e: MapError) -> Self {
        Self::Memory(e)
    }
}
impl From<CaptureError> for ShaderCaptureError {
    fn from(e: CaptureError) -> Self {
        Self::Capture(e)
    }
}
impl From<VulkanError> for ShaderCaptureError {
    fn from(e: VulkanError) -> Self {
        Self::Program(e)
    }
}

pub trait ShaderMemory {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), ShaderCaptureError>;
}
impl<F> ShaderMemory for F
where
    F: FnMut(u64, &mut [u8]) -> Result<(), ShaderCaptureError>,
{
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), ShaderCaptureError> {
        self(address, output)
    }
}
pub struct MappedShaderMemory<'a, 'b> {
    pub space: &'a GpuAddressSpace,
    pub memory: &'a DeviceMemoryView<'b>,
}
impl ShaderMemory for MappedShaderMemory<'_, '_> {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), ShaderCaptureError> {
        self.space
            .read_untracked(self.memory, address, output)
            .map_err(Into::into)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBuffer {
    pub address: u64,
    pub size: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceCaptureRequest {
    pub(crate) constant_buffers: [Option<ShaderBuffer>; 18],
    pub texture_pool_address: u64,
    pub texture_pool_length: usize,
    pub sampler_pool_length: u32,
    pub(crate) sampler_pool_address: u64,
    pub(crate) sampler_index: crate::SamplerIndex,
    pub texture_buffer_slot: u16,
    pub unaligned_storage_buffers: bool,
    pub transform_feedback: TransformFeedback,
}
pub(crate) fn declared_lengths(
    request: &ResourceCaptureRequest,
) -> Result<[Option<u32>; 18], ShaderCaptureError> {
    // An unbound uniform buffer has a zero-byte handle array.
    let mut lengths = [Some(0); 18];
    for (slot, buffer) in request.constant_buffers.iter().enumerate() {
        if let Some(buffer) = buffer {
            lengths[slot] =
                Some(u32::try_from(buffer.size / 8).map_err(|_| {
                    ShaderCaptureError::Invalid("declared CB array length overflows")
                })?);
        }
    }
    Ok(lengths)
}
fn initial_code_size(address: u64, layout: ProgramLayout) -> usize {
    (MAX_CODE_BYTES - (address as usize & (MAX_CODE_BYTES - 1))).max(layout.minimum_capture())
}
/// Snapshot the initial code page and at least one instruction. Guest worker
/// discovery requests exact additional words from retained selections.
pub fn capture_code(
    memory: &mut impl ShaderMemory,
    address: u64,
) -> Result<Vec<u64>, ShaderCaptureError> {
    let mut bytes = vec![0; initial_code_size(address, ProgramLayout::Compute)];
    memory.read(address, &mut bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
/// Bytes of `[address, address + size)` before the first unmapped guest CPU
/// page. A bulk constant buffer 1 snapshot keeps this readable prefix; a
/// requested word beyond it is captured separately.
pub(crate) fn mapped_cpu_prefix(memory: &DeviceMemoryView<'_>, address: u64, size: u64) -> u64 {
    let end = address.saturating_add(size);
    let mut next = address;
    while next < end && memory.is_mapped(next) {
        next = (next | (jinnxd_memory::PAGE_SIZE - 1))
            .saturating_add(1)
            .min(end);
    }
    next - address
}
fn cb1(
    memory: &mut impl ShaderMemory,
    buffer: Option<ShaderBuffer>,
) -> Result<Vec<u8>, ShaderCaptureError> {
    let Some(buffer) = buffer else {
        return Ok(vec![]);
    };
    let mut bytes = vec![0; buffer.size.min(MAX_CONSTANT_BUFFER_BYTES)];
    memory.read(buffer.address, &mut bytes)?;
    Ok(bytes)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeCaptureRequest {
    pub(crate) isa: jinnxd_shader::ShaderIsa,
    pub shader_address: u64,
    pub cb1: Option<ShaderBuffer>,
    pub cb1_cpu: Option<ShaderBuffer>,
    pub state: ComputeState,
}
pub fn texture_state(descriptor: &TextureDescriptor) -> Result<TextureState, ShaderCaptureError> {
    use rspirv::spirv::Dim;
    let (dimension, array) = match descriptor.target_encoding() {
        0 => (Dim::Dim1D, false),
        1 | 7 => (Dim::Dim2D, false),
        2 => (Dim::Dim3D, false),
        3 => (Dim::DimCube, false),
        4 => (Dim::Dim1D, true),
        5 => (Dim::Dim2D, true),
        6 => (Dim::DimBuffer, false),
        8 => (Dim::DimCube, true),
        _ => (Dim::Dim2D, false),
    };
    let format = shader_image_format(
        crate::lookup_texture_format(descriptor.format_encoding(), descriptor.is_srgb())
            .map(|info| info.format.vulkan()),
    );
    Ok(TextureState {
        dimension,
        array,
        multisample: false,
        shadow: false,
        format,
        normalized_coordinates: descriptor.coordinates_normalized(),
    })
}

/// How a comparison sample of `descriptor` is translated: native comparison for depth formats,
/// shader comparison or a plain read of the first channel for the others, by
/// [`comparison_read`]. The guest sampler is read only for the shader path.
pub(crate) fn texture_comparison<E>(
    descriptor: &TextureDescriptor,
    sampler: impl FnOnce() -> Result<SamplerComparison, E>,
) -> Result<TextureComparison, E> {
    let format = crate::lookup_texture_format(descriptor.format_encoding(), descriptor.is_srgb());
    let (clamp_reference, texel, compares) = match comparison_read(format) {
        ComparisonRead::Native => return Ok(TextureComparison::Native),
        ComparisonRead::Compare {
            clamp_reference,
            texel,
        } => (clamp_reference, texel, true),
        ComparisonRead::Plain { texel } => (false, texel, false),
    };
    let mut sampler = sampler()?;
    if !compares {
        sampler.function = ComparisonFunction::Disabled;
    }
    if texel == ComparisonTexel::IntegerBits {
        // Integer bits are not filtered: the nearest tap of the nearest level is returned.
        sampler.linear_magnification = false;
        sampler.linear_minification = false;
        if sampler.mipmap == ComparisonMipmap::Linear {
            sampler.mipmap = ComparisonMipmap::Nearest;
        }
    }
    Ok(TextureComparison::Shader(ShaderComparison {
        sampler,
        clamp_reference,
        one_dimensional: texture_state(descriptor)
            .is_ok_and(|state| state.dimension == rspirv::spirv::Dim::Dim1D),
        texel,
    }))
}

/// How a comparison sample reads a texture of one guest format.
#[derive(Clone, Copy)]
enum ComparisonRead {
    /// The host's depth comparison.
    Native,
    /// The shader compares the first channel with the reference.
    Compare {
        clamp_reference: bool,
        texel: ComparisonTexel,
    },
    /// The shader returns the filtered first channel without comparing.
    Plain { texel: ComparisonTexel },
}

/// The comparison read of each guest format. The rows marked console are measured on a
/// Switch 1; each other row follows the nearest measured row, except integer formats other than
/// R16, whose bits are returned because no conversion of them is measured. An unknown format
/// reads as its RGBA8 fallback view.
fn comparison_read(format: Option<crate::TextureFormatInfo>) -> ComparisonRead {
    use jinnxd_vulkan::Format;
    let compare = |clamp_reference, texel| ComparisonRead::Compare {
        clamp_reference,
        texel,
    };
    let Some(info) = format else {
        return ComparisonRead::Plain {
            texel: ComparisonTexel::Float,
        };
    };
    match (info.format, info.format.numeric_class(), info.components) {
        // A stencil-only view is an integer view: its bits are returned.
        (Format::S8Uint, ..) => ComparisonRead::Plain {
            texel: ComparisonTexel::IntegerBits,
        },
        // Console: Z16 and ZF32.
        (_, FormatNumericClass::DepthStencil, _) => ComparisonRead::Native,
        // Console.
        (Format::R16Unorm, ..) => compare(true, ComparisonTexel::Float),
        // Console: the reference is not clamped.
        (Format::R32Float, ..) => compare(false, ComparisonTexel::Float),
        // Console: compared as R16_Unorm; R16_Sint follows it.
        (Format::R16Uint | Format::R16Sint, ..) => compare(true, ComparisonTexel::Unorm16),
        // Console for RGBA8_Unorm; every other non-integer multi-channel or scaled format
        // follows it.
        (Format::R8G8B8A8Unorm, ..)
        | (
            _,
            FormatNumericClass::UnsignedNormalized
            | FormatNumericClass::SignedNormalized
            | FormatNumericClass::Float,
            2..,
        )
        | (_, FormatNumericClass::Scaled, _) => ComparisonRead::Plain {
            texel: ComparisonTexel::Float,
        },
        // Single-channel normalized formats follow R16_Unorm.
        (_, FormatNumericClass::UnsignedNormalized, _) => compare(true, ComparisonTexel::Float),
        // Single-channel signed normalized and float formats follow R32_Float.
        (_, FormatNumericClass::SignedNormalized | FormatNumericClass::Float, _) => {
            compare(false, ComparisonTexel::Float)
        }
        // No measured conversion: other integer formats return the texel's bits.
        (_, FormatNumericClass::Integer, _) => ComparisonRead::Plain {
            texel: ComparisonTexel::IntegerBits,
        },
    }
}

pub(crate) fn read_sampler_comparison(
    maps: &GpuAddressSpace,
    memory: &DeviceMemoryView<'_>,
    pool_address: u64,
    pool_length: u32,
    index: u32,
) -> Result<SamplerComparison, MapError> {
    if index < pool_length
        && let Some(base) = crate::shader_textures::translated_pool(maps, pool_address)?
    {
        let mut header = [0; 12];
        memory
            .read_untracked(base + u64::from(index) * 32, &mut header)
            .map_err(MapError::Backing)?;
        return Ok(crate::sampler::decode_sampling(&header).0);
    }
    Ok(SamplerComparison::UNBOUND)
}

/// The shader image format of the bound view; unsupported formats carry an unknown declaration.
pub fn shader_image_format(native: Option<ash::vk::Format>) -> rspirv::spirv::ImageFormat {
    use rspirv::spirv::ImageFormat;
    match native {
        Some(ash::vk::Format::R8_UNORM) => ImageFormat::R8,
        Some(ash::vk::Format::R8_SNORM) => ImageFormat::R8Snorm,
        Some(ash::vk::Format::R8_UINT) => ImageFormat::R8ui,
        Some(ash::vk::Format::R8_SINT) => ImageFormat::R8i,
        Some(ash::vk::Format::R16_SFLOAT) => ImageFormat::R16f,
        Some(ash::vk::Format::R16_UNORM) => ImageFormat::R16,
        Some(ash::vk::Format::R16_SNORM) => ImageFormat::R16Snorm,
        Some(ash::vk::Format::R16_UINT) => ImageFormat::R16ui,
        Some(ash::vk::Format::R16_SINT) => ImageFormat::R16i,
        Some(ash::vk::Format::R32_SFLOAT) => ImageFormat::R32f,
        Some(ash::vk::Format::R32_UINT) => ImageFormat::R32ui,
        Some(ash::vk::Format::R32_SINT) => ImageFormat::R32i,
        Some(ash::vk::Format::R8G8_UNORM) => ImageFormat::Rg8,
        Some(ash::vk::Format::R8G8_SNORM) => ImageFormat::Rg8Snorm,
        Some(ash::vk::Format::R8G8_UINT) => ImageFormat::Rg8ui,
        Some(ash::vk::Format::R8G8_SINT) => ImageFormat::Rg8i,
        Some(ash::vk::Format::R16G16_SFLOAT) => ImageFormat::Rg16f,
        Some(ash::vk::Format::R16G16_UNORM) => ImageFormat::Rg16,
        Some(ash::vk::Format::R16G16_SNORM) => ImageFormat::Rg16Snorm,
        Some(ash::vk::Format::R16G16_UINT) => ImageFormat::Rg16ui,
        Some(ash::vk::Format::R16G16_SINT) => ImageFormat::Rg16i,
        Some(ash::vk::Format::R32G32_SFLOAT) => ImageFormat::Rg32f,
        Some(ash::vk::Format::R32G32_UINT) => ImageFormat::Rg32ui,
        Some(ash::vk::Format::R32G32_SINT) => ImageFormat::Rg32i,
        Some(ash::vk::Format::R8G8B8A8_UNORM | ash::vk::Format::R8G8B8A8_SRGB) => {
            ImageFormat::Rgba8
        }
        Some(ash::vk::Format::R8G8B8A8_SNORM) => ImageFormat::Rgba8Snorm,
        Some(ash::vk::Format::R8G8B8A8_UINT) => ImageFormat::Rgba8ui,
        Some(ash::vk::Format::R8G8B8A8_SINT) => ImageFormat::Rgba8i,
        Some(ash::vk::Format::R16G16B16A16_SFLOAT) => ImageFormat::Rgba16f,
        Some(ash::vk::Format::R16G16B16A16_UNORM) => ImageFormat::Rgba16,
        Some(ash::vk::Format::R16G16B16A16_SNORM) => ImageFormat::Rgba16Snorm,
        Some(ash::vk::Format::R16G16B16A16_UINT) => ImageFormat::Rgba16ui,
        Some(ash::vk::Format::R16G16B16A16_SINT) => ImageFormat::Rgba16i,
        Some(ash::vk::Format::R32G32B32A32_SFLOAT) => ImageFormat::Rgba32f,
        Some(ash::vk::Format::R32G32B32A32_UINT) => ImageFormat::Rgba32ui,
        Some(ash::vk::Format::R32G32B32A32_SINT) => ImageFormat::Rgba32i,
        Some(ash::vk::Format::A2B10G10R10_UNORM_PACK32) => ImageFormat::Rgb10A2,
        Some(ash::vk::Format::A2B10G10R10_UINT_PACK32) => ImageFormat::Rgb10a2ui,
        Some(ash::vk::Format::B10G11R11_UFLOAT_PACK32) => ImageFormat::R11fG11fB10f,
        _ => ImageFormat::Unknown,
    }
}

/// Tracking invalidates retained values after guest stores; warm reuse also compares live bytes.
#[derive(Default)]
struct Watch {
    tracks: Vec<jinnxd_memory::RegionHandle>,
}
struct TrackedCapture<T> {
    value: T,
    mapping_revision: u64,
    tracks: Watch,
}
enum Freshness {
    Current,
    Stale,
}
impl<T> TrackedCapture<T> {
    fn new(value: T, mapping_revision: u64, tracks: Watch) -> Self {
        Self {
            value,
            mapping_revision,
            tracks,
        }
    }
    fn freshness(&self, maps: &GpuAddressSpace) -> Result<Freshness, ShaderCaptureError> {
        if self.mapping_revision != maps.revision() {
            return Ok(Freshness::Stale);
        }
        for track in &self.tracks.tracks {
            if track.dirty() {
                return Ok(Freshness::Stale);
            }
        }
        Ok(Freshness::Current)
    }
    fn unchanged(&self, maps: &GpuAddressSpace) -> Result<bool, ShaderCaptureError> {
        Ok(matches!(self.freshness(maps)?, Freshness::Current))
    }
}
/// The constant buffer words that translated programs read as texture handles
/// from one stage's slot. The texture slot also retains its first 128 words
/// to serve queries without another worker request. Refresh reads one
/// first-to-last span.
#[derive(Default)]
struct HandleWords {
    /// Word offsets, ascending. They stay when the slot binds another buffer,
    /// which is read at the same offsets.
    offsets: Vec<u32>,
    snapshot: Option<HandleSnapshot>,
    scratch: Vec<u8>,
}
/// The values of the retained offsets inside the bound buffer, as (offset,
/// value). The retained first-to-last span is refreshed from current memory.
type HandleSnapshot = (ShaderBuffer, TrackedCapture<Vec<(u32, u32)>>);
impl HandleWords {
    fn retain(&mut self, offset: u32) {
        if let Err(index) = self.offsets.binary_search(&offset) {
            self.offsets.insert(index, offset);
            // The snapshot lacks the newly retained word.
            self.snapshot = None;
        }
    }
    /// The current values of retained words inside `buffer`.
    /// Words past its end are absent.
    fn current(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        buffer: ShaderBuffer,
    ) -> Result<&[(u32, u32)], ShaderCaptureError> {
        let words = buffer.size.min(MAX_CONSTANT_BUFFER_BYTES) / 4;
        let offsets = &self.offsets[..self.offsets.partition_point(|&o| (o as usize) < words)];
        let (Some(&first), Some(&last)) = (offsets.first(), offsets.last()) else {
            self.snapshot = None;
            return Ok(&[]);
        };
        let freshness = match &self.snapshot {
            Some((previous, cached)) if *previous == buffer => Some(cached.freshness(maps)?),
            _ => None,
        };
        match freshness {
            Some(Freshness::Current) => {
                let (_, cached) = self.snapshot.as_mut().unwrap();
                read_handle_words(memory, buffer.address, &mut cached.value, &mut self.scratch)?;
            }
            Some(Freshness::Stale) | None => {
                let mut tracks = Watch::default();
                track_cpu(
                    memory,
                    word_address(buffer.address, first)?,
                    u64::from(last - first + 1) * 4,
                    &mut tracks,
                )?;
                let mut values: Vec<_> = offsets.iter().map(|&offset| (offset, 0)).collect();
                read_handle_words(memory, buffer.address, &mut values, &mut self.scratch)?;
                self.snapshot =
                    Some((buffer, TrackedCapture::new(values, maps.revision(), tracks)));
            }
        }
        Ok(&self.snapshot.as_ref().unwrap().1.value)
    }
}
/// Code retained for a shader selection.
struct SelectedCodeEntry {
    /// The initial window of the selection it was read from. A selection
    /// reaches the top of the GPU address space and is never retained whole.
    backing: crate::RetainedRange,
    captured: TrackedCapture<std::sync::Arc<[u64]>>,
}
fn selected_code_matches(
    maps: &GpuAddressSpace,
    selection: &ShaderCodeSelection,
    size: u64,
    entry: &SelectedCodeEntry,
) -> Result<bool, ShaderCaptureError> {
    let code = &entry.captured.value;
    if code.len() < size as usize / 8 || !selection.matches_backing(0, size, &entry.backing) {
        return Ok(false);
    }
    if matches!(entry.captured.freshness(maps)?, Freshness::Stale) {
        return Ok(false);
    }
    Ok(selected_code_equal(selection, code))
}
/// Unreadable ranges count as changed.
fn selected_code_equal(selection: &ShaderCodeSelection, code: &[u64]) -> bool {
    let mut bytes = [0; 4096];
    for (index, chunk) in code.chunks(bytes.len() / 8).enumerate() {
        let size = chunk.len() * 8;
        if selection
            .read((index * bytes.len()) as u64, &mut bytes[..size])
            .is_err()
            || bytes[..size]
                .chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
                .ne(chunk.iter().copied())
        {
            return false;
        }
    }
    true
}
type ComputeSnapshot = (
    ComputeCaptureRequest,
    ResourceCapture,
    HostCapabilities,
    BindingPolicy,
    std::sync::Arc<[u64]>,
    TrackedCapture<ProgramSource>,
);
/// One current specialization and up to eight shader byte snapshots. Guest
/// writes and GPU remaps invalidate them; warm requests clone retained data.
#[derive(Default)]
pub struct ShaderSnapshotCache {
    /// Indexed by stage, then constant buffer slot. Each stage keeps its own
    /// words, so stages that bind different buffers at one slot do not
    /// replace each other's snapshot.
    handle_words: [[HandleWords; 18]; Stage::ALL.len()],
    /// Shared by the bound slots of sparse captures, which hold no dense words.
    no_words: std::sync::Arc<[u32]>,
    code: Vec<(u64, TrackedCapture<std::sync::Arc<[u64]>>)>,
    selected_code: std::collections::HashMap<u64, SelectedCodeEntry>,
    compute: Option<ComputeSnapshot>,
    /// Stages and slots whose texture-slot prefix is retained.
    prefix_retained: [[bool; 18]; Stage::ALL.len()],
}
impl ShaderSnapshotCache {
    #[expect(
        clippy::too_many_arguments,
        reason = "selected code capture needs guest address mappings, capture inputs and host binding policy"
    )]
    pub fn capture_compute_selected(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        selection: &ShaderCodeSelection,
        request: ComputeCaptureRequest,
        resources: ResourceCapture,
        host: HostCapabilities,
        bindings: BindingPolicy,
    ) -> Result<ProgramSource, ShaderCaptureError> {
        if selection.address != request.shader_address {
            return Err(ShaderCaptureError::Invalid(
                "selected shader base does not match compute request",
            ));
        }
        let words = self.code_selected(maps, memory, selection)?;
        self.capture_compute_words(maps, memory, request, resources, host, bindings, words)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "snapshot reuse compares code, resource capture and host binding policy against guest memory"
    )]
    fn capture_compute_words(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        request: ComputeCaptureRequest,
        resources: ResourceCapture,
        host: HostCapabilities,
        bindings: BindingPolicy,
        words: std::sync::Arc<[u64]>,
    ) -> Result<ProgramSource, ShaderCaptureError> {
        if let Some((previous, specialization, old_host, old_bindings, old_words, cached)) =
            &self.compute
            && *previous == request
            && *specialization == resources
            && *old_host == host
            && *old_bindings == bindings
            && std::sync::Arc::ptr_eq(old_words, &words)
            && cached.unchanged(maps)?
            && compute_cb1_matches(maps, memory, &request, &cached.value)
        {
            return Ok(cached.value.clone());
        }
        let mut tracks = Watch::default();
        // Limit the bulk constant buffer 1 snapshot to mapped CPU pages.
        let mut request = request;
        request.cb1 = match request.cb1 {
            Some(buffer) => Some(ShaderBuffer {
                size: maps.mapped_copy_size(
                    memory,
                    buffer.address,
                    buffer.size.min(MAX_CONSTANT_BUFFER_BYTES) as u64,
                )? as usize,
                ..buffer
            }),
            None => None,
        };
        request.cb1_cpu = request.cb1_cpu.map(|buffer| ShaderBuffer {
            size: mapped_cpu_prefix(
                memory,
                buffer.address,
                buffer.size.min(MAX_CONSTANT_BUFFER_BYTES) as u64,
            ) as usize,
            ..buffer
        });
        if let Some(buffer) = request.cb1 {
            track_range(
                maps,
                memory,
                buffer.address,
                buffer.size.min(MAX_CONSTANT_BUFFER_BYTES) as u64,
                &mut tracks,
            )?;
        }
        if let Some(buffer) = request.cb1_cpu {
            if request.cb1.is_some() {
                return Err(ShaderCaptureError::Invalid(
                    "CB1 has both CPU and GPU coordinates",
                ));
            }
            track_cpu(
                memory,
                buffer.address,
                buffer.size.min(MAX_CONSTANT_BUFFER_BYTES) as u64,
                &mut tracks,
            )?;
        }
        let bytes = if let Some(buffer) = request.cb1_cpu {
            cb1(
                &mut |address, bytes: &mut [u8]| {
                    memory
                        .read_untracked(address, bytes)
                        .map_err(|e| ShaderCaptureError::Memory(MapError::Backing(e)))
                },
                Some(buffer),
            )?
        } else {
            cb1(
                &mut MappedShaderMemory {
                    space: maps,
                    memory,
                },
                request.cb1,
            )?
        };
        let stage = StageCapture::compute(
            request.isa,
            &words,
            &bytes,
            request.state,
            resources.clone(),
        )?;
        let source = ProgramSource::guest(CompilationInput::compute(
            stage,
            host,
            bindings,
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )?)?;
        self.compute = Some((
            request,
            resources,
            host,
            bindings,
            words,
            TrackedCapture::new(source.clone(), maps.revision(), tracks),
        ));
        Ok(source)
    }
    /// The specialization key of one stage's program: the retained
    /// texture-handle words of its constant buffers, including a bounded
    /// 128-word prefix of the texture slot. Translation reads everything else
    /// from live guest memory.
    pub fn resources_cpu(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        stage: Stage,
        request: &ResourceCaptureRequest,
    ) -> Result<ResourceCapture, ShaderCaptureError> {
        // Retain a bounded texture-slot prefix so those handle reads can
        // use this capture.
        if let Some(retained) = self.prefix_retained[stage as usize]
            .get_mut(usize::from(request.texture_buffer_slot))
            .filter(|retained| !**retained)
        {
            *retained = true;
            for offset in 0..128 {
                self.retain_texture_word(stage, request.texture_buffer_slot, offset);
            }
        }
        let mut buffers = std::array::from_fn(|_| None);
        let mut words = Vec::new();
        for (slot, (handles, buffer)) in self.handle_words[stage as usize]
            .iter_mut()
            .zip(&request.constant_buffers)
            .enumerate()
        {
            let slot = slot as u16;
            let Some(buffer) = *buffer else {
                // An unbound buffer supplies zero for every requested handle word.
                handles.snapshot = None;
                words.extend(handles.offsets.iter().map(|&offset| (slot, offset, 0)));
                continue;
            };
            buffers[usize::from(slot)] = Some(self.no_words.clone());
            let values = handles.current(maps, memory, buffer)?;
            words.extend(values.iter().map(|&(offset, value)| (slot, offset, value)));
        }
        Ok(ResourceCapture::capture_guest_sparse(
            buffers,
            request.unaligned_storage_buffers,
            request.texture_pool_length as u32,
            request.sampler_pool_length,
            request.texture_buffer_slot,
            request.transform_feedback.clone(),
        )?
        .with_texture_words(words)?
        .with_constant_buffer_array_lengths(declared_lengths(request)?))
    }
    /// Retain a constant buffer word that a program of `stage` read as a
    /// texture handle. Later captures of the stage include it.
    pub(crate) fn retain_texture_word(&mut self, stage: Stage, slot: u16, offset: u32) {
        if (offset as usize) < MAX_CONSTANT_BUFFER_BYTES / 4
            && let Some(handles) = self.handle_words[stage as usize].get_mut(usize::from(slot))
        {
            handles.retain(offset);
        }
    }
    pub fn code(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        address: u64,
    ) -> Result<std::sync::Arc<[u64]>, ShaderCaptureError> {
        if let Some((_, cached)) = self.code.iter().find(|(key, _)| *key == address)
            && cached.unchanged(maps)?
            && gpu_words_match(maps, memory, address, &cached.value)
        {
            return Ok(cached.value.clone());
        }
        let value: std::sync::Arc<[u64]> = capture_code(
            &mut MappedShaderMemory {
                space: maps,
                memory,
            },
            address,
        )?
        .into();
        let mut tracks = Watch::default();
        track_range(maps, memory, address, (value.len() * 8) as u64, &mut tracks)?;
        // Rearm before the final copy: subsequent writes leave invalidation debt.
        let mut bytes = vec![0; value.len() * 8];
        maps.read_untracked(memory, address, &mut bytes)?;
        let value: std::sync::Arc<[u64]> = bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
            .into();
        self.code.retain(|(key, _)| *key != address);
        if self.code.len() == 8 {
            self.code.remove(0);
        }
        self.code.push((
            address,
            TrackedCapture::new(value.clone(), maps.revision(), tracks),
        ));
        Ok(value)
    }
    /// Copy the initial page of a selection. Warm reuse compares the backing
    /// identity as well as the GPU virtual address.
    pub fn code_selected(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        selection: &ShaderCodeSelection,
    ) -> Result<std::sync::Arc<[u64]>, ShaderCaptureError> {
        self.code_selected_initial(maps, memory, selection, ProgramLayout::Compute)
    }
    pub(crate) fn code_selected_graphics(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        selection: &ShaderCodeSelection,
        isa: ShaderIsa,
    ) -> Result<std::sync::Arc<[u64]>, ShaderCaptureError> {
        self.code_selected_initial(maps, memory, selection, ProgramLayout::Graphics(isa))
    }
    fn code_selected_initial(
        &mut self,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        selection: &ShaderCodeSelection,
        layout: ProgramLayout,
    ) -> Result<std::sync::Arc<[u64]>, ShaderCaptureError> {
        let size = initial_code_size(selection.address, layout);
        selection.cpu_ranges(0, size as u64)?;
        if let Some(entry) = self.selected_entry(maps, selection, size as u64)? {
            return Ok(entry.captured.value.clone());
        }
        let mut tracks = Watch::default();
        for range in selection.cpu_ranges(0, size as u64)? {
            track_cpu(memory, range.address, range.size, &mut tracks)?;
        }
        let mut bytes = vec![0; size];
        selection.read(0, &mut bytes)?;
        let value: std::sync::Arc<[u64]> = bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
            .into();
        let backing = selection.window(0, size as u64)?;
        self.selected_code.insert(
            selection.address,
            SelectedCodeEntry {
                backing,
                captured: TrackedCapture::new(value.clone(), selection.mapping_revision, tracks),
            },
        );
        Ok(value)
    }
    /// The retained selection at this address, when its backing and words are
    /// still current.
    fn selected_entry(
        &self,
        maps: &GpuAddressSpace,
        selection: &ShaderCodeSelection,
        size: u64,
    ) -> Result<Option<&SelectedCodeEntry>, ShaderCaptureError> {
        let Some(entry) = self.selected_code.get(&selection.address) else {
            return Ok(None);
        };
        if !selected_code_matches(maps, selection, size, entry)? {
            return Ok(None);
        }
        Ok(Some(entry))
    }
    pub fn clear(&mut self) {
        self.code.clear();
        self.selected_code.clear();
        self.prefix_retained = Default::default();
        self.handle_words = Default::default();
        self.compute = None;
    }
}
fn word_address(buffer: u64, offset: u32) -> Result<u64, ShaderCaptureError> {
    buffer
        .checked_add(u64::from(offset) * 4)
        .ok_or(ShaderCaptureError::Invalid(
            "uniform word address overflows",
        ))
}

fn compute_cb1_matches(
    maps: &GpuAddressSpace,
    memory: &DeviceMemoryView<'_>,
    request: &ComputeCaptureRequest,
    source: &ProgramSource,
) -> bool {
    let Some(stage) = source
        .captured_input()
        .and_then(|input| input.stages().first())
    else {
        return false;
    };
    let expected = stage.discovery().constant_buffer_bytes();
    let Some(buffer) = request.cb1_cpu.or(request.cb1) else {
        return expected.is_empty();
    };
    bytes_match(expected, |offset, bytes| {
        let address = buffer.address + offset;
        if request.cb1_cpu.is_some() {
            memory
                .read_untracked(address, bytes)
                .map_err(|error| ShaderCaptureError::Memory(MapError::Backing(error)))
        } else {
            maps.read_untracked(memory, address, bytes)
                .map_err(Into::into)
        }
    })
}

fn bytes_match(
    expected: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), ShaderCaptureError>,
) -> bool {
    let mut bytes = [0; 4096];
    for (index, chunk) in expected.chunks(bytes.len()).enumerate() {
        if read((index * bytes.len()) as u64, &mut bytes[..chunk.len()]).is_err()
            || bytes[..chunk.len()] != *chunk
        {
            return false;
        }
    }
    true
}

fn gpu_words_match(
    maps: &GpuAddressSpace,
    memory: &DeviceMemoryView<'_>,
    address: u64,
    expected: &[u64],
) -> bool {
    let mut bytes = [0; 4096];
    for (index, chunk) in expected.chunks(bytes.len() / 8).enumerate() {
        let size = chunk.len() * 8;
        if maps
            .read_untracked(
                memory,
                address + (index * bytes.len()) as u64,
                &mut bytes[..size],
            )
            .is_err()
            || bytes[..size]
                .chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
                .ne(chunk.iter().copied())
        {
            return false;
        }
    }
    true
}

/// Read the bounded first-to-last span once, retaining only requested words.
fn read_handle_words(
    memory: &DeviceMemoryView<'_>,
    buffer: u64,
    words: &mut [(u32, u32)],
    bytes: &mut Vec<u8>,
) -> Result<(), ShaderCaptureError> {
    let (Some(&(first, _)), Some(&(last, _))) = (words.first(), words.last()) else {
        return Ok(());
    };
    let size = (last - first + 1) as usize * 4;
    bytes.resize(size, 0);
    memory
        .read_untracked(word_address(buffer, first)?, bytes)
        .map_err(|e| ShaderCaptureError::Memory(MapError::Backing(e)))?;
    for (offset, value) in words {
        let start = (*offset - first) as usize * 4;
        *value = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
    }
    Ok(())
}

fn track_range(
    maps: &GpuAddressSpace,
    memory: &DeviceMemoryView<'_>,
    address: u64,
    size: u64,
    tracks: &mut Watch,
) -> Result<(), ShaderCaptureError> {
    if size == 0 {
        return Ok(());
    }
    let end = address
        .checked_add(size)
        .ok_or(ShaderCaptureError::Invalid(
            "shader tracking range overflows",
        ))?;
    if end > 1 << 40 {
        return Err(ShaderCaptureError::Invalid(
            "shader tracking range exceeds GPU address space",
        ));
    }
    for run in maps.cpu_runs(address, end) {
        let cpu = run
            .cpu_address
            .ok_or(ShaderCaptureError::Memory(MapError::Unmapped { address }))?;
        track_cpu(memory, cpu, run.size, tracks)?;
    }
    Ok(())
}

/// Arms tracking before capturing guest values.
fn track_cpu(
    memory: &DeviceMemoryView<'_>,
    address: u64,
    size: u64,
    tracks: &mut Watch,
) -> Result<(), ShaderCaptureError> {
    if size == 0 {
        return Ok(());
    }
    if tracks.tracks.len() == 4096 {
        return Err(ShaderCaptureError::Invalid(
            "shader tracking metadata exceeds limit",
        ));
    }
    let backing = |e| ShaderCaptureError::Memory(MapError::Backing(e));
    let track = memory
        .begin_tracking(
            address,
            size,
            crate::tracking_ids::UNOWNED_RESOURCE,
            jinnxd_memory::RegionFlags::NONE,
        )
        .map_err(backing)?;
    track.reprotect(false).map_err(backing)?;
    tracks.tracks.push(track);
    Ok(())
}

/// Requested physical windows are pinned before asynchronous dependency waits.
/// Unrequested windows use live translations on first demand.
pub struct ShaderCodeSelection {
    pub address: u64,
    pub mapping_revision: u64,
    maps: GpuAddressSpace,
    purpose: &'static str,
    windows: std::collections::BTreeMap<u64, SelectedWindow>,
}
#[derive(Clone)]
struct SelectedWindow {
    offset: u64,
    ranges: Vec<jinnxd_memory::MemoryRange>,
    backing: std::sync::Arc<crate::RetainedRange>,
}
impl Clone for ShaderCodeSelection {
    fn clone(&self) -> Self {
        Self {
            address: self.address,
            mapping_revision: self.mapping_revision,
            maps: self.maps.read_view(),
            purpose: self.purpose,
            windows: self.windows.clone(),
        }
    }
}
impl ShaderCodeSelection {
    pub(crate) fn initial_code_size(&self, layout: ProgramLayout) -> u64 {
        initial_code_size(self.address, layout) as u64
    }
    pub(crate) fn capture_code(
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
        address: u64,
        layout: ProgramLayout,
    ) -> Result<Self, ShaderCaptureError> {
        let mut result = Self::empty(maps, address, "code")?;
        result.select_window(memory, 0, result.initial_code_size(layout))?;
        Ok(result)
    }
    fn empty(
        maps: &GpuAddressSpace,
        address: u64,
        purpose: &'static str,
    ) -> Result<Self, ShaderCaptureError> {
        if address >= 1 << 40 {
            return Err(ShaderCaptureError::Invalid(
                "shader address exceeds GPU address space",
            ));
        }
        Ok(Self {
            address,
            mapping_revision: maps.revision(),
            maps: maps.read_view(),
            purpose,
            windows: Default::default(),
        })
    }
    fn error(&self, offset: u64, size: u64, source: MapError) -> ShaderCaptureError {
        ShaderCaptureError::RequestedWindow {
            purpose: self.purpose,
            address: self.address,
            offset,
            size,
            source,
        }
    }
    /// Pin only missing portions, preserving owners already selected by an
    /// earlier request. The preparation owner calls this before waiting.
    pub fn select_window(
        &mut self,
        memory: &DeviceMemoryView<'_>,
        offset: u64,
        size: u64,
    ) -> Result<(), ShaderCaptureError> {
        let end = offset
            .checked_add(size)
            .filter(|&end| {
                self.address
                    .checked_add(end)
                    .is_some_and(|end| end <= 1 << 40)
            })
            .ok_or_else(|| self.error(offset, size, MapError::OutOfRange))?;
        let mut next = offset;
        let mut added = Vec::new();
        let start = self.window_start(offset);
        for (_, window) in self.windows.range(start..end) {
            if window.offset + window.backing.len() <= next {
                continue;
            }
            if next >= end {
                break;
            }
            if next < window.offset {
                self.append_window(memory, next, end.min(window.offset) - next, &mut added)?;
            }
            next = end.min(window.offset + window.backing.len());
        }
        if next < end {
            self.append_window(memory, next, end - next, &mut added)?;
        }
        if added.is_empty() {
            return Ok(());
        }
        self.windows
            .extend(added.into_iter().map(|window| (window.offset, window)));
        Ok(())
    }
    fn append_window(
        &self,
        memory: &DeviceMemoryView<'_>,
        offset: u64,
        size: u64,
        added: &mut Vec<SelectedWindow>,
    ) -> Result<(), ShaderCaptureError> {
        let ranges = self
            .maps
            .physical_ranges(self.address + offset, size)
            .map_err(|error| self.error(offset, size, error))?;
        let mut next = self.address + offset;
        for range in &ranges {
            if range.is_unmapped() {
                return Err(self.error(offset, size, MapError::Unmapped { address: next }));
            }
            next += range.size;
        }
        let backing = crate::RetainedRange::capture_cpu_ranges(memory, &ranges)
            .map_err(|error| self.error(offset, size, error))?;
        added.push(SelectedWindow {
            offset,
            ranges,
            backing: std::sync::Arc::new(backing),
        });
        Ok(())
    }
    fn window_start(&self, offset: u64) -> u64 {
        self.windows
            .range(..=offset)
            .next_back()
            .filter(|(_, window)| window.offset + window.backing.len() > offset)
            .map_or(offset, |(&start, _)| start)
    }
    fn visit_windows(
        &self,
        offset: u64,
        size: u64,
        mut visit: impl FnMut(&SelectedWindow, u64, u64) -> Result<(), MapError>,
    ) -> Result<(), MapError> {
        let end = offset
            .checked_add(size)
            .filter(|&end| {
                self.address
                    .checked_add(end)
                    .is_some_and(|end| end <= 1 << 40)
            })
            .ok_or(MapError::OutOfRange)?;
        let mut next = offset;
        let start = self.window_start(offset);
        for (_, window) in self.windows.range(start..end) {
            if next == end {
                break;
            }
            if window.offset + window.backing.len() <= next {
                continue;
            }
            if window.offset > next {
                return Err(MapError::Unmapped {
                    address: self.address + next,
                });
            }
            let count = (window.offset + window.backing.len()).min(end) - next;
            visit(window, next - window.offset, count)?;
            next += count;
        }
        if next == end {
            Ok(())
        } else {
            Err(MapError::Unmapped {
                address: self.address + next,
            })
        }
    }
    fn window(&self, offset: u64, size: u64) -> Result<crate::RetainedRange, ShaderCaptureError> {
        if let Some((_, window)) = self.windows.range(..=offset).next_back()
            && offset
                .checked_add(size)
                .is_some_and(|end| end <= window.offset + window.backing.len())
        {
            return window
                .backing
                .window(offset - window.offset, size)
                .map_err(|error| self.error(offset, size, error));
        }
        let mut parts = Vec::new();
        self.visit_windows(offset, size, |window, within, count| {
            parts.push(window.backing.window(within, count)?);
            Ok(())
        })
        .map_err(|error| self.error(offset, size, error))?;
        crate::RetainedRange::join(parts).map_err(|error| self.error(offset, size, error))
    }
    fn matches_backing(&self, offset: u64, size: u64, backing: &crate::RetainedRange) -> bool {
        let mut compared = 0;
        self.visit_windows(offset, size, |window, within, count| {
            if !backing.same_backing_ranges(compared, &window.backing, within, count) {
                return Err(MapError::OutOfRange);
            }
            compared += count;
            Ok(())
        })
        .is_ok()
    }
    pub fn read(&self, offset: u64, output: &mut [u8]) -> Result<(), ShaderCaptureError> {
        let size = output.len() as u64;
        let mut copied = 0;
        self.visit_windows(offset, size, |window, within, count| {
            window
                .backing
                .read(within, &mut output[copied..copied + count as usize])?;
            copied += count as usize;
            Ok(())
        })
        .map_err(|error| self.error(offset, size, error))
    }
    pub fn cpu_ranges(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<Vec<jinnxd_memory::MemoryRange>, ShaderCaptureError> {
        let mut output = Vec::new();
        self.visit_windows(offset, size, |window, within, count| {
            let mut skipped = 0;
            let end = within + count;
            for range in &window.ranges {
                let next = skipped + range.size;
                if skipped < end && next > within {
                    let from = within.saturating_sub(skipped);
                    output.push(jinnxd_memory::MemoryRange::new(
                        range.address + from,
                        next.min(end) - skipped - from,
                    ));
                }
                skipped = next;
                if skipped >= end {
                    break;
                }
            }
            Ok(())
        })
        .map_err(|error| self.error(offset, size, error))?;
        Ok(output)
    }
}
