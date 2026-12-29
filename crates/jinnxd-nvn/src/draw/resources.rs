//! A draw's resource bindings: uniform and storage buffers as ranges of the pools' host
//! buffers, the driver's constant and texture handle buffers, and textures and samplers from
//! the descriptor tables, in the binding layout of the translated program's metadata.
use super::{
    BindPoint, COMPUTE, DRAW_PARAMETER_BYTES, DRIVER_BUFFER_BYTES, Dispatch, Draw, DrawState,
    DrawWords, DriverBytes, FRAGMENT, GameStorage, PlacedDriverBuffer, ResolvedRange, STAGES,
    STORAGE_BINDINGS, Scratch, UNIFORM_BINDINGS,
    blocks::{BankRetention, BankWords, Dirty, Observed, ResolvedBank, StageTable},
    known,
    pipeline::compare,
    programs, word,
};
use crate::{
    descriptor_tables::{
        ResolvedTexelBuffer, ResolvedView, SamplerVariant, TexelViewKey, ViewUsage,
    },
    image_table::{Backing, Rebacking},
    images::{Access, AccessImageId, BlockView, CpuWrites, Reach, WrittenBytes, WrittenRegion},
    pools::{Containment, PoolSpan, RangeAccess, Reported, buffer_outside_pool},
    program,
    release::family::{BUFFER_DESCRIPTOR_BYTES, Family},
    sampler::SamplerState,
    stage_queries::{self, AccessError},
    texture::{self, Registration, View},
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_gpu::{HostDriverContext, HostDriverError, TextureHandleIds};
use jinnxd_memory::PAGE_SIZE;
use jinnxd_shader::{
    HandleWord, PoolTextureHandle, Stage, TextureKey, TextureShape, TextureState,
    blocks::{BANK_ALIGNMENT, PUSHED_STAGES},
    device_address::GlobalAddressUse,
};
use jinnxd_vulkan::{
    Device,
    compute::LinkedProgram,
    driver::{
        BufferImageDirection, BufferViewIndex, DriverBinding, DriverDescriptor, DriverPushed,
        DriverRange, DriverRecorder, DriverWord, PushedValues, SamplerIndex, TransferBytes,
        ViewIndex, texel_bytes,
    },
    gal::{BufferAccess, OwnedBuffer},
    graphics::{ImageView, SamplerBorderColor, SamplerInfo},
};
use rspirv::spirv::Dim;
use std::{ops::Range, sync::Arc};

mod segments;
mod windows;
pub(super) use segments::StorageExtent;

/// The bank slot of the indirect draw parameters.
const PARAMETERS_SLOT: usize = jinnxd_shader::spirv::INDIRECT_DRAW_PARAMETERS_SLOT as usize;

/// The base vertex and first instance words a direct draw writes in the driver constants of
/// NVN stage `nvn`, when the stage reads them (`reads`).
fn draw_parameter_words(parameters: Parameters, nvn: usize, reads: bool) -> Option<DrawWords> {
    let Parameters::Draw(draw) = parameters else {
        return None;
    };
    if nvn == FRAGMENT || !reads {
        return None;
    }
    match draw {
        Draw::Indexed {
            vertex_offset,
            first_instance,
            ..
        } => Some([vertex_offset as u32, first_instance]),
        Draw::Direct { first_instance, .. } => Some([0, first_instance]),
        Draw::Indirect { .. } | Draw::MeshTasks { .. } => None,
    }
}

/// What a stage's storage buffer bindings did.
#[derive(Default)]
struct StorageUse {
    /// A written storage buffer overlaps the indirect draw parameters.
    parameters_written: bool,
    /// A binding reads a composite span through a scratch copy that each draw gathers again.
    gathered: bool,
}

/// Where a stage's changed parts are resolved, kept between draws so that they allocate nothing
/// once grown.
struct ResolvedStage<'a> {
    words: &'a mut Vec<DriverWord>,
    descriptors: &'a mut Vec<DriverDescriptor>,
    elements: &'a mut Vec<DriverBinding>,
    buffer_writes: &'a mut Vec<PoolSpan>,
    image_writes: &'a mut ImageWrites,
}

/// What resolving a stage's changed parts found.
#[derive(Default)]
struct StageResolution {
    /// A word of the stage's block changed.
    changed: bool,
    /// The stage's texture, image or heap bindings changed.
    bindings_changed: bool,
    /// A written storage buffer overlaps the indirect draw parameters.
    parameters_written: bool,
    /// The indirect draw parameters' word offset in their bank word.
    parameter_offset: Option<u32>,
}

/// The host range of a shader buffer binding and the pool bytes it covers.
#[derive(Clone, Copy)]
pub(super) struct StorageRange {
    span: PoolSpan,
    range: DriverRange,
}

enum UniformRange {
    Cacheable(ResolvedRange),
    /// A composite range read through a scratch copy, gathered again at each draw.
    Gathered(DriverRange),
    /// No bytes: no pool holds the buffer's address.
    Unheld,
}

/// The Ampere graphics root tables, shared by all shader stages. Uploads remain valid for
/// their recorder epoch until the next write to that table.
pub(crate) struct RootTables {
    bytes: [[u8; 256]; 8],
    uploads: [Option<(u64, DriverRange)>; 8],
}
impl Default for RootTables {
    fn default() -> Self {
        Self {
            bytes: [[0; 256]; 8],
            uploads: [None; 8],
        }
    }
}
impl RootTables {
    pub(crate) fn word(&self, bank: u16, word: u32) -> Option<u32> {
        let table = u32::from(bank).checked_sub(jinnxd_shader::ROOT_TABLE_BANKS.start)?;
        let bytes = self.bytes.get(table as usize)?;
        let at = word as usize * 4;
        Some(
            bytes
                .get(at..at + 4)
                .map_or(0, |word| u32::from_le_bytes(word.try_into().unwrap())),
        )
    }
    fn binding(
        &mut self,
        table: usize,
        recorder: &mut DriverRecorder,
    ) -> Result<DriverRange, HostDriverError> {
        let epoch = recorder.epoch();
        if let Some((previous, range)) = self.uploads[table]
            && previous == epoch
        {
            return Ok(range);
        }
        let range = recorder.upload(&self.bytes[table])?;
        self.uploads[table] = Some((epoch, range));
        Ok(range)
    }
}
impl DrawState {
    /// Writes push data to a root table. The console's driver sends the table index masked to
    /// three bits and at most 0x100 bytes of data (`Length::GraphicsPushConstants`); no bound
    /// it applies to the offset is known, so a write past the table faults.
    pub(crate) fn push_graphics(
        &mut self,
        command: &crate::record::Command,
        data: &[u8],
    ) -> Result<(), HostDriverError> {
        if data.is_empty() {
            return Ok(());
        }
        let [table, offset] = command.arguments();
        let table = (table & 7) as usize;
        let offset = offset as u32 as usize;
        let target = self.queue.root_tables.bytes[table]
            .get_mut(offset..)
            .and_then(|bytes| bytes.get_mut(..data.len()))
            .ok_or_else(|| {
                unsupported(
                    "nvnCommandBufferPushGraphicsConstants",
                    format!(
                        "a write of {} bytes at {offset:#x} beyond the root table",
                        data.len()
                    ),
                )
            })?;
        target.copy_from_slice(data);
        self.queue.root_tables.uploads[table] = None;
        let slot = jinnxd_shader::ROOT_TABLE_BANKS.start as usize + table;
        for (nvn, _) in super::GRAPHICS {
            self.blocks.bank_changed(nvn, slot);
        }
        self.program_input_changed(super::Changed::ROOT_TABLES);
        Ok(())
    }
}

/// The console's hardware constant buffer slots; the host's indirect draw parameters take the
/// slot past them.
pub(super) const HARDWARE_SLOTS: usize =
    jinnxd_shader::spirv::INDIRECT_DRAW_PARAMETERS_SLOT as usize;

/// Lazy constant buffer slots for one shader stage during a draw or dispatch.
pub(super) struct StageSlots<'a> {
    pub(super) stage: usize,
    pub(super) shader: &'a program::Shader,
    slots: Option<[Option<(u64, u64)>; HARDWARE_SLOTS]>,
}

impl<'a> StageSlots<'a> {
    pub(super) fn new(stage: usize, shader: &'a program::Shader) -> Self {
        Self {
            stage,
            shader,
            slots: None,
        }
    }

    pub(super) fn get(&mut self, state: &DrawState) -> &[Option<(u64, u64)>; HARDWARE_SLOTS] {
        self.slots
            .get_or_insert_with(|| state.constant_buffers(self.stage, self.shader))
    }
}

/// What a constant buffer slot a shader reads holds under the game's family.
#[derive(Clone, Copy)]
pub(super) enum SlotRole {
    /// The driver's constant buffer (`DriverBuffer::Constants`).
    DriverConstants,
    /// The texture handle buffer (`DriverBuffer::Handles`).
    Handles,
    /// The indirect draw's parameters.
    IndirectParameters,
    RootTable(usize),
    /// Uniform binding `binding`.
    Uniform(usize),
    /// A range of process memory: the compiler's constants, or nothing bound.
    Memory,
}

/// The role of each constant buffer slot and the slots of the uniform bindings, resolved from
/// the family once at bind, so that a draw reads a slot's role rather than comparing the slot
/// with the family's.
pub(super) struct ConstantSlots {
    roles: [SlotRole; jinnxd_shader::ROOT_TABLE_BANKS.end as usize],
    /// The slots of the uniform bindings that fit the hardware's, from binding 0.
    uniforms: Range<usize>,
}
impl ConstantSlots {
    pub(super) fn new(family: &Family) -> Self {
        let first = family.constants.first_uniform_slot.min(HARDWARE_SLOTS);
        let uniforms = first..(first + UNIFORM_BINDINGS).min(HARDWARE_SLOTS);
        let mut roles = [SlotRole::Memory; jinnxd_shader::ROOT_TABLE_BANKS.end as usize];
        for (index, bank) in jinnxd_shader::ROOT_TABLE_BANKS.enumerate() {
            roles[bank as usize] = SlotRole::RootTable(index);
        }
        for (binding, slot) in uniforms.clone().enumerate() {
            roles[slot] = SlotRole::Uniform(binding);
        }
        // Where two roles name one slot the later assignment wins, so the driver's constants
        // take precedence.
        roles[usize::from(family.handles.slot)] = SlotRole::Handles;
        roles[HARDWARE_SLOTS] = SlotRole::IndirectParameters;
        roles[usize::from(family.constants.slot)] = SlotRole::DriverConstants;
        Self { roles, uniforms }
    }
    /// The slot of uniform binding `binding`, when it fits the hardware's.
    pub(super) fn uniform_slot(&self, binding: usize) -> Option<usize> {
        (binding < self.uniforms.len()).then(|| self.uniforms.start + binding)
    }
    /// The role of constant buffer slot `slot`.
    pub(super) fn role(&self, slot: u8) -> SlotRole {
        self.roles
            .get(usize::from(slot))
            .copied()
            .unwrap_or(SlotRole::Memory)
    }
}

/// Cached static bytes of each stage's driver constant buffer: storage descriptors and, for
/// compute, uniform descriptors. Per-draw words (`vertex_offset`/`first_instance` and compute
/// group counts) overwrite only their own bytes without rebuilding the whole buffer.
pub(super) struct DriverConstantsCache {
    bytes: Box<[DriverBytes; STAGES]>,
    /// Stages whose static storage and compute-uniform descriptors are populated.
    populated: u8,
}
impl Default for DriverConstantsCache {
    fn default() -> Self {
        Self {
            bytes: Box::new([[0; DRIVER_BUFFER_BYTES]; STAGES]),
            populated: 0,
        }
    }
}
impl DriverConstantsCache {
    pub(super) fn invalidate_stage(&mut self, stage: usize) {
        if stage < STAGES {
            self.populated &= !(1 << stage);
        }
    }
    pub(super) fn invalidate_all(&mut self) {
        self.populated = 0;
    }
}

/// The two buffers the driver fills for each stage, by their index in `driver_buffers`.
#[derive(Clone, Copy)]
pub(super) enum DriverBuffer {
    /// Slot 0: storage descriptors and, for a dispatch, group counts and uniform descriptors.
    Constants,
    /// Slot 2: the bound texture handles.
    Handles,
}
/// The size of the shared zero buffer in bytes.
const ZERO_BYTES: usize = 0x10000;
/// The most bytes of a uniform binding a shader reads, a hardware constant buffer's size.
const UNIFORM_BYTES: u64 = 0x10000;
/// The fewest bytes of a uniform binding a version holds: one word.
const WORD_BYTES: u64 = 4;
/// The largest uniform range a version copies, with updates waiting for their commit over the
/// bytes the program reads. A version's cost grows with its bytes: 222 versions of 64 KiB a frame
/// cost 12 ms of CPU time a frame more than as many commits. Programs read at most 1 KiB at known
/// offsets. A larger bank read at computed offsets has a version of the bytes around the updates
/// (`windows`); where those are more than this too, the updates commit.
const VERSION_BYTES: u64 = 0x1000;
/// The entries that bind uniform and storage buffers, which name a binding's faults.
const BIND_UNIFORM: &str = "nvnCommandBufferBindUniformBuffer";
pub(super) const BIND_TEXTURE: &str = "nvnCommandBufferBindTexture";
pub(super) const BIND_IMAGE: &str = "nvnCommandBufferBindImage";
const BIND_STORAGE: &str = "nvnCommandBufferBindStorageBuffer";
/// Names the request in a fault of the surface reloads after device-address stores, which
/// retire for every command before them rather than for one entry.
const ADDRESS_STORES: &str = "device-address stores";
/// The bytes of a storage buffer whose address a shader reads from a game uniform buffer, from
/// that address, before the cut at its pool's end: the emulated path's bound for a storage buffer
/// outside the driver's constant buffer.
const GAME_STORAGE_BYTES: u64 = 0x10_0000;

/// The bound buffers outside every pool that a warning names before the warnings stop.
const UNHELD_WARNINGS: usize = 64;

/// A uniform or storage binding of a stage, by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BufferBinding {
    Uniform(usize),
    Storage(usize),
}

/// A buffer the game bound: its NVN stage and binding, address and size.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct BoundBuffer {
    stage: usize,
    binding: BufferBinding,
    address: u64,
    size: u64,
}

/// Where a storage descriptor's buffer is.
enum StorageBinding {
    Driver {
        binding: BufferBinding,
        span: Option<(u64, u64)>,
        cache: Option<usize>,
    },
    /// The buffer at the address the shader reads at byte `offset` of uniform binding `binding`.
    Game { binding: usize, offset: u32 },
}

/// What a draw's storage image bindings have it finish.
#[derive(Default)]
pub(super) struct ImageWrites {
    /// The surfaces, their storage and the subresources the shaders write.
    surfaces: smallvec::SmallVec<[(u32, Range<u64>, vk::ImageSubresourceRange); 4]>,
    /// The access images the shaders read or write, loaded from their surfaces.
    access_images: smallvec::SmallVec<[AccessImageUse; 2]>,
}
impl ImageWrites {
    fn clear(&mut self) {
        self.surfaces.clear();
        self.access_images.clear();
    }
}
struct AccessImageUse {
    image: AccessImageId,
    store: Option<AccessStore>,
}
/// The stores of a command's shaders to an access image, which are copied into its surface.
struct AccessStore {
    /// The place of the copy's write in `ImageWrites::surfaces`.
    write: usize,
    reach: StoreReach,
}
/// Whether the shaders store to the image they can reach.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StoreReach {
    /// It is in a pool array whose handles the shader computes, which may store to another.
    Listed,
    /// A binding or a handle read at record time names it.
    Named,
}

/// Whether storage views of `range` and `other` of one surface share a layer: a storage view
/// shows the first of its levels.
fn storage_views_overlap(
    range: &vk::ImageSubresourceRange,
    other: &vk::ImageSubresourceRange,
) -> bool {
    range.base_mip_level == other.base_mip_level
        && range.base_array_layer < other.base_array_layer + other.layer_count
        && other.base_array_layer < range.base_array_layer + range.layer_count
}

/// Where a stage's storage writes are kept for the draw to finish them, and whether a write
/// overlaps the indirect draw parameters.
pub(super) struct StorageWriteTargets<'a> {
    buffer_writes: &'a mut Vec<PoolSpan>,
    image_writes: &'a mut ImageWrites,
    draw_parameters: Option<StorageRange>,
    parameters_written: &'a mut bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DescriptorLookup {
    Scalar,
    ArrayElement,
}

#[derive(Clone, Copy)]
struct StageLookup<'a> {
    nvn: usize,
    slots: &'a [Option<(u64, u64)>; HARDWARE_SLOTS],
    mode: DescriptorLookup,
}

/// The entry point that binds a texel buffer read with shader format `storage_format`, and the
/// texel usage of its view: a storage image of buffer shape, or a sampled buffer texture.
pub(super) fn texel_binding_kind(
    storage_format: Option<rspirv::spirv::ImageFormat>,
) -> (&'static str, vk::BufferUsageFlags) {
    match storage_format {
        Some(_) => (BIND_IMAGE, vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER),
        None => (BIND_TEXTURE, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER),
    }
}

/// The aspect, levels and layers of `range`, by which image writes are ordered.
fn subresource_key(range: &vk::ImageSubresourceRange) -> [u32; 5] {
    [
        range.aspect_mask.as_raw(),
        range.base_mip_level,
        range.level_count,
        range.base_array_layer,
        range.layer_count,
    ]
}

fn array_element_key(key: TextureKey, index: u32) -> TextureKey {
    TextureKey {
        constant_buffer_slot: key.constant_buffer_slot,
        handle: (key.handle as u32).wrapping_add(index.wrapping_mul(2)) as i32,
    }
}

/// A texture registration's view for one use (`DrawState::descriptor_view`).
struct DescriptorView {
    view: ViewIndex,
    /// The host image the view shows.
    image: u32,
    range: vk::ImageSubresourceRange,
    /// The access image the view shows in place of the surface.
    access: Option<AccessImageId>,
    /// The sampler variant a combined binding of a sampled view takes.
    sampler: SamplerVariant,
}

/// The command's parameters that shaders read from driver constants.
#[derive(Clone, Copy)]
pub(super) enum Parameters {
    Draw(Draw),
    Dispatch(Dispatch),
}

/// The two adjacent parameter words of an indirect draw's GPU record.
fn indirect_draw_parameters(parameters: Parameters) -> Option<StorageRange> {
    let Parameters::Draw(Draw::Indirect {
        commands,
        command_span,
        indices,
        ..
    }) = parameters
    else {
        return None;
    };
    let offset = if indices.is_some() {
        std::mem::offset_of!(vk::DrawIndexedIndirectCommand, vertex_offset) as u64
    } else {
        std::mem::offset_of!(vk::DrawIndirectCommand, first_vertex) as u64
    };
    let mut span = command_span.suffix(offset);
    span.size = DRAW_PARAMETER_BYTES;
    Some(StorageRange {
        span,
        range: DriverRange {
            offset: commands.offset + offset,
            size: DRAW_PARAMETER_BYTES,
            ..commands
        },
    })
}

impl DrawState {
    /// The hardware constant buffers of NVN stage `nvn` in process memory: the compiler's
    /// constants at slot 1 and the uniform bindings from slot 3. The driver's constants and the
    /// texture handles (slots 0 and 2) are host buffers (`driver_buffer`).
    pub(super) fn constant_buffers(
        &self,
        nvn: usize,
        shader: &program::Shader,
    ) -> [Option<(u64, u64)>; HARDWARE_SLOTS] {
        let mut slots = [None; HARDWARE_SLOTS];
        if shader.constants_size != 0 {
            slots[jinnxd_shader::COMPILER_CONSTANT_BANK as usize] =
                Some((shader.constants, u64::from(shader.constants_size)));
        }
        let uniforms = self.constant_slots.uniforms.clone();
        slots[uniforms.clone()].copy_from_slice(&self.queue.uniforms[nvn][..uniforms.len()]);
        slots
    }
    /// The texture registered at `index` of the texture pool, and its view.
    pub(super) fn registered(&self, index: u32) -> Option<(texture::Texture, View)> {
        let registration = self.descriptors.texture(self.queue.texture_pool?, index)?;
        Some((registration.texture, registration.view))
    }
    fn sampler_state(&self, id: u32) -> Option<SamplerState> {
        self.descriptors.sampler(self.queue.sampler_pool?, id)
    }
    pub(super) fn texture_state(&self, ids: TextureHandleIds) -> TextureState {
        let shadow = self
            .sampler_state(ids.sampler)
            .is_some_and(|sampler| sampler_bits(&sampler, crate::sampler::COMPARE_MODE) != 0);
        texture_state_of(self.registered(ids.texture), shadow)
    }
    pub(super) fn texture_ids(
        &self,
        nvn: usize,
        slots: &[Option<(u64, u64)>; HARDWARE_SLOTS],
        key: TextureKey,
    ) -> Result<TextureHandleIds, AccessError> {
        stage_queries::texture_ids(key, self.family.handles, |slot, word| {
            if nvn == COMPUTE
                && slot == self.family.constants.slot
                && let Some(handle) = self
                    .packed_compute
                    .bank(nvn)
                    .and_then(|bank| stage_queries::packed_word(bank, word))
            {
                return Ok(handle);
            }
            if let Some(value) = self.queue.root_tables.word(slot, word) {
                return Ok(value);
            }
            stage_queries::buffer_word(
                &self.pools,
                slots,
                self.family.handles,
                &self.queue.handles[nvn].words,
                slot,
                word,
            )?
            .ok_or(AccessError::UnboundBuffer(slot))
        })
    }

    /// A heap handle supplied by the driver or a bound constant buffer, or none for a handle only
    /// the shader knows. Shaders can read other handles from GPU memory.
    pub(super) fn pool_handle(
        &self,
        stage_slots: &mut StageSlots<'_>,
        source: PoolTextureHandle,
    ) -> Result<Option<u32>, HostDriverError> {
        match source {
            PoolTextureHandle::Immediate(handle) => Ok(Some(handle)),
            PoolTextureHandle::Word(word) => self.pool_handle_word(stage_slots, word),
            PoolTextureHandle::Combined([texture, sampler]) => {
                let texture = self.pool_handle_word(stage_slots, texture)?;
                let sampler = self.pool_handle_word(stage_slots, sampler)?;
                Ok(texture
                    .zip(sampler)
                    .map(|(texture, sampler)| texture | sampler))
            }
        }
    }

    /// The word of a heap handle at `slot` and `word`, or none for a word only the shader knows.
    fn pool_handle_word(
        &self,
        stage_slots: &mut StageSlots<'_>,
        HandleWord { slot, word }: HandleWord,
    ) -> Result<Option<u32>, HostDriverError> {
        let stage = stage_slots.stage;
        let handle = match self.constant_slots.role(slot) {
            SlotRole::Handles => Some(
                self.queue.handles[stage]
                    .words
                    .get(word as usize)
                    .copied()
                    .unwrap_or(0),
            ),
            SlotRole::RootTable(_) => self.queue.root_tables.word(u16::from(slot), word),
            SlotRole::DriverConstants => self
                .packed_compute
                .bank(stage)
                .and_then(|bank| stage_queries::packed_word(bank, word)),
            SlotRole::Uniform(binding) => {
                let Some((address, size)) =
                    self.queue.uniforms[stage].get(binding).copied().flatten()
                else {
                    return Ok(None);
                };
                self.read_pool_handle_word(address, size, word)?
            }
            SlotRole::Memory => {
                if u32::from(slot) != jinnxd_shader::COMPILER_CONSTANT_BANK
                    || stage_slots.shader.constants_size == 0
                {
                    return Ok(None);
                }
                self.read_pool_handle_word(
                    stage_slots.shader.constants,
                    u64::from(stage_slots.shader.constants_size),
                    word,
                )?
            }
            SlotRole::IndirectParameters => None,
        };
        Ok(handle)
    }

    /// Reads one 32-bit texture handle word from a constant buffer at `(address, size)`; offsets
    /// past the buffer read as zero, and unreadable bytes leave the handle to the shader.
    fn read_pool_handle_word(
        &self,
        address: u64,
        size: u64,
        word: u32,
    ) -> Result<Option<u32>, HostDriverError> {
        let byte = u64::from(word) * 4;
        if byte + 4 > size {
            return Ok(Some(0));
        }
        match self.pools.read_metadata::<4>(address + byte) {
            Ok(bytes) => Ok(Some(u32::from_le_bytes(bytes))),
            Err(AccessError::Readback(error)) => Err(error),
            // A word the host cannot read leaves the handle to the shader.
            Err(_) => Ok(None),
        }
    }

    /// What translation reads of the texture and sampler of `handle`.
    pub(super) fn handle_state(&self, handle: u32) -> TextureState {
        let encoding = self.family.encoding;
        self.texture_state(TextureHandleIds {
            texture: handle & encoding.texture_id_mask,
            sampler: handle >> encoding.sampler_id_shift,
        })
    }

    /// The stage blocks and texture bindings of each stage of `program` at `bind_point`: the
    /// parts a command changed are resolved, and the support word and the words of the stages
    /// that changed go into `scratch` for the draw's or dispatch's packet, with the pushed
    /// `values`. `parameters` supplies the driver constant words, and `entry` names the draw or
    /// dispatch in a fault of the address tables. A caller whose packet does not reach the
    /// recorder marks every shadow.
    pub(super) fn resource_bindings(
        &mut self,
        program: &programs::FoundProgram,
        (bind_point, parameters, values): (BindPoint, Parameters, PushedValues),
        scratch: &mut Scratch,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let Scratch {
            bindings,
            words,
            pushed,
            array_elements,
            buffer_writes,
            image_writes,
            resolved,
            bound_stages,
            ..
        } = scratch;
        words.clear();
        buffer_writes.clear();
        image_writes.clear();
        let mut resolved_stage = ResolvedStage {
            words: resolved,
            descriptors: bindings,
            elements: array_elements,
            buffer_writes,
            image_writes,
        };
        let point = usize::from(bind_point == BindPoint::Compute);
        *pushed = DriverPushed {
            values,
            ..DriverPushed::default()
        };
        self.apply_restored_slots();
        let observed = self.observed();
        self.blocks.observe(observed);
        self.blocks.follow(point, &program.tables);
        let stages = match bind_point {
            BindPoint::Graphics => self.queue.geometry_mode.resource_stages(),
            BindPoint::Compute => &[(COMPUTE, Stage::Compute)],
        };
        let draw_parameters = indirect_draw_parameters(parameters);
        let mut changed = [false; STAGES];
        let mut bindings_changed = [false; STAGES];
        let mut parameter_words = [None; STAGES];
        let mut parameter_offset = None;
        let mut parameters_written = false;
        for &(nvn, _) in stages {
            let (Some(table), Some(shader)) =
                (program.tables.stage(nvn), self.queue.programs.shaders[nvn])
            else {
                continue;
            };
            let dirty = self.draw_dirt(nvn, table, parameters, draw_parameters.is_some());
            if dirty.is_empty() {
                continue;
            }
            let resolution = self.resolve_stage(
                (nvn, &shader, table, &program.linked),
                dirty,
                (parameters, draw_parameters),
                &mut resolved_stage,
                context,
            )?;
            changed[nvn] = resolution.changed;
            bindings_changed[nvn] = resolution.bindings_changed;
            parameters_written |= resolution.parameters_written;
            if let Some(offset) = resolution.parameter_offset {
                parameter_words[nvn] = Some(table.bank_word(PARAMETERS_SLOT));
                parameter_offset = Some(offset);
            }
        }
        // After every stage's arrays are current, so a refusal met by this draw stops it.
        self.check_named_refusals(&program.linked, stages)?;
        if bind_point == BindPoint::Graphics {
            self.declare_target_reads(&program.linked, stages);
        }
        self.bind_draw_parameters(
            parameters,
            draw_parameters,
            (parameters_written, parameter_offset),
            parameter_words,
            context,
        );
        self.bind_global_addresses(program, entry, context)?;
        let support = self.support_range(bind_point, context)?;
        if self.blocks.support[point] != Some(support) {
            pushed.support = true;
            words.push(DriverWord::address(support));
            self.blocks.support[point] = Some(support);
        }
        // The recorder takes the changed stages' words in stage order.
        let mut sent = [None; PUSHED_STAGES];
        *bound_stages = 0;
        for &(nvn, _) in stages {
            let Some(table) = program.tables.stage(nvn) else {
                continue;
            };
            if self.queue.programs.shaders[nvn].is_none() {
                continue;
            }
            *bound_stages |= 1 << table.block;
            if bindings_changed[nvn] || !self.blocks.holds_bindings(point, table.block, nvn) {
                let shadow = &self.blocks.stages[nvn];
                let recorder = self.recorder.as_mut().expect("an active executor");
                recorder.set_stage_bindings(
                    (point == 1, table.block),
                    &shadow.descriptors,
                    &shadow.elements,
                )?;
                self.blocks.mark_bindings_sent(point, table.block, nvn);
            }
            if changed[nvn]
                || parameter_words[nvn].is_some()
                || !self.blocks.holds(point, table.block, nvn)
            {
                sent[table.block] = Some(nvn);
            }
        }
        for (block, nvn) in sent.into_iter().enumerate() {
            if let Some(nvn) = nvn {
                let stage_words = &self.blocks.stages[nvn].words;
                words.extend_from_slice(stage_words);
                pushed.change_stage(block, stage_words.len() as u16);
                self.blocks.mark_sent(point, block, nvn);
            }
        }
        Ok(())
    }
    /// The counters of the changes no bind command makes, as they are now.
    fn observed(&self) -> Observed {
        Observed {
            epoch: self.recording_epoch(),
            pools: self.pools.generation(),
            versions: self.pools.version_generation(),
            syncs: self.pools.cpu_write_syncs(),
            alias_refresh: self.images.sampled_alias_refresh(),
        }
    }
    /// The parts of NVN stage `nvn` this draw resolves: those a command changed, those resolved
    /// at every draw, those whose address segment ranges need attention, the driver's constants
    /// where the draw's base vertex or first instance changed, and an indirect draw's
    /// parameters.
    fn draw_dirt(
        &mut self,
        nvn: usize,
        table: &StageTable,
        parameters: Parameters,
        indirect: bool,
    ) -> Dirty {
        let draw_words = draw_parameter_words(parameters, nvn, table.reads_draw_parameter_words);
        let driver_slot = usize::from(self.family.constants.slot);
        let attended = self.attended_segment_words(nvn);
        let shadow = &mut self.blocks.stages[nvn];
        shadow.note_attended(attended, table.texture_banks, table.address_banks);
        let mut dirty = shadow
            .take_dirty()
            .union(shadow.redo)
            .union(table.every_draw)
            .union(attended);
        if attended.banks & table.address_banks != 0 {
            dirty = dirty.union(Dirty::part(Dirty::STORAGE));
        }
        if let Some(words) = draw_words
            && shadow.draw_words != Some(words)
        {
            shadow.draw_words = Some(words);
            shadow.invalidate_bank(driver_slot);
            dirty = dirty.union(Dirty::bank(driver_slot));
        }
        if indirect {
            dirty = dirty.union(Dirty::bank(PARAMETERS_SLOT));
        }
        dirty.within(table.reads)
    }
    /// Resolves the parts `dirty` of NVN stage `nvn` into its shadow.
    fn resolve_stage(
        &mut self,
        (nvn, shader, table, program): (usize, &program::Shader, &StageTable, &Arc<LinkedProgram>),
        dirty: Dirty,
        (parameters, draw_parameters): (Parameters, Option<StorageRange>),
        scratch: &mut ResolvedStage<'_>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<StageResolution, HostDriverError> {
        let ResolvedStage {
            words: resolved,
            descriptors,
            elements,
            buffer_writes,
            image_writes,
        } = scratch;
        let metadata = program
            .guest_metadata(table.stage)
            .expect("a stage table has its stage's metadata");
        let mut resolution = StageResolution::default();
        let mut redo = self.blocks.stages[nvn].redo.without(dirty);
        let mut dirty = dirty;
        let mut addresses_moved = false;
        for slot in dirty.bank_slots() {
            let (words, retention) = self.bank_words(
                (nvn, shader, table),
                slot,
                parameters,
                &mut resolution,
                context,
            )?;
            match retention {
                // A gathered range is read through a scratch copy that each draw gathers again.
                None => {
                    redo = redo.union(Dirty::bank(slot));
                    self.blocks.stages[nvn].invalidate_bank(slot);
                }
                Some(_) if slot == PARAMETERS_SLOT => {
                    self.blocks.stages[nvn].invalidate_bank(slot);
                }
                Some(retention) => {
                    self.blocks.stages[nvn].keep_bank(slot, ResolvedBank { words, retention })
                }
            }
            let mut changed = self.set_words(nvn, table.bank_word(slot), &[words.word]);
            if let Some(at) = table.computed_words(slot) {
                changed |= self.set_words(nvn, at, &words.computed());
            }
            resolution.changed |= changed;
            addresses_moved |= changed && Dirty::bank(slot).banks & table.address_banks != 0;
        }
        // The bytes of a bank that holds storage addresses changed when its word did, or when
        // the updates waiting over them were committed during this draw.
        let address_banks_resolved = dirty.banks & table.address_banks != 0;
        if address_banks_resolved
            && (addresses_moved
                || self.pools.version_generation() != self.blocks.observed_versions())
        {
            dirty = dirty.union(Dirty::part(Dirty::STORAGE));
        }
        if dirty.has(Dirty::STORAGE) {
            resolved.clear();
            let mut reads = std::mem::take(&mut self.blocks.stages[nvn].storage_reads);
            reads.clear();
            let storage = self.storage_words(
                nvn,
                metadata,
                draw_parameters,
                (resolved, &mut reads),
                buffer_writes,
                context,
            );
            self.blocks.stages[nvn].storage_reads = reads;
            let storage = storage?;
            self.attend_storage_addresses(nvn, metadata, context)?;
            if storage.gathered {
                redo = redo.union(Dirty::part(Dirty::STORAGE));
                self.blocks.stages[nvn].clear_valid(Dirty::STORAGE);
            } else {
                self.blocks.stages[nvn].mark_valid(Dirty::STORAGE);
            }
            resolution.parameters_written |= storage.parameters_written;
            resolution.changed |= self.set_words(nvn, table.storage.start, resolved);
        }
        if dirty.has(Dirty::HANDLES) {
            resolved.clear();
            self.handle_words(nvn, table, resolved);
            self.blocks.stages[nvn].mark_valid(Dirty::HANDLES);
            resolution.changed |= self.set_words(nvn, table.handles.start, resolved);
        }
        if dirty.has(Dirty::TEXTURES) {
            descriptors.clear();
            elements.clear();
            let mut writes = StorageWriteTargets {
                buffer_writes,
                image_writes,
                draw_parameters,
                parameters_written: &mut resolution.parameters_written,
            };
            let each_draw = self.stage_textures(
                (nvn, shader, table, program, metadata),
                (descriptors, elements),
                &mut writes,
                context,
            )?;
            let shadow = &mut self.blocks.stages[nvn];
            if shadow.descriptors != **descriptors || shadow.elements != **elements {
                std::mem::swap(&mut shadow.descriptors, *descriptors);
                std::mem::swap(&mut shadow.elements, *elements);
                resolution.bindings_changed = true;
            }
            if each_draw {
                redo = redo.union(Dirty::part(Dirty::TEXTURES));
                shadow.clear_valid(Dirty::TEXTURES);
            } else {
                shadow.mark_valid(Dirty::TEXTURES);
            }
        }
        self.blocks.stages[nvn].redo = redo;
        Ok(resolution)
    }
    /// Writes `words` into NVN stage `nvn`'s shadow from word `at`; whether any changed.
    fn set_words(&mut self, nvn: usize, at: usize, words: &[DriverWord]) -> bool {
        let target = &mut self.blocks.stages[nvn].words[at..at + words.len()];
        let changed = target != words;
        target.copy_from_slice(words);
        changed
    }
    /// The texture and image bindings of NVN stage `nvn` into `bindings`; whether one must be
    /// resolved again at each draw.
    fn stage_textures(
        &mut self,
        (nvn, shader, table, program, metadata): (
            usize,
            &program::Shader,
            &StageTable,
            &Arc<LinkedProgram>,
            &jinnxd_shader::spirv::ShaderMetadata,
        ),
        bindings: (&mut Vec<DriverDescriptor>, &mut Vec<DriverBinding>),
        writes: &mut StorageWriteTargets<'_>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        let (descriptors, elements) = bindings;
        let mut stage_slots = StageSlots::new(nvn, shader);
        let mut each_draw = self.texture_bindings(
            &mut stage_slots,
            table,
            program,
            metadata,
            (descriptors, elements),
            context,
        )?;
        if !metadata.images.is_empty() {
            each_draw |= self.image_bindings(
                &mut stage_slots,
                program,
                metadata,
                (descriptors, elements),
                writes,
                context,
            )?;
        }
        Ok(each_draw)
    }
    /// Stops the draw at a refused element that a bound handle of one of `stages` names.
    fn check_named_refusals(
        &mut self,
        program: &LinkedProgram,
        stages: &[(usize, Stage)],
    ) -> Result<(), HostDriverError> {
        self.recount_named_refusals();
        for &(nvn, stage) in stages {
            if self.pool_arrays.named_refusals[nvn] != 0 {
                self.check_bound_handles(nvn, program.guest_metadata(stage))?;
            }
        }
        Ok(())
    }

    /// Points the draw parameter words of the stages at the indirect draw parameters, at a
    /// snapshot when the draw also writes them, and tells the programs their offset.
    fn bind_draw_parameters(
        &mut self,
        parameters: Parameters,
        draw_parameters: Option<StorageRange>,
        (parameters_written, mut parameter_offset): (bool, Option<u32>),
        parameter_words: [Option<usize>; STAGES],
        context: &mut HostDriverContext<'_>,
    ) {
        if parameters_written && parameter_offset.is_some() {
            let source = draw_parameters.expect("written indirect parameters").range;
            let snapshot = self
                .indirect_parameters
                .as_ref()
                .map(|(_, range)| *range)
                .expect("the executor starts before drawing");
            // A draw that writes its record must keep the parameters sampled before that draw.
            self.recorder().copy_buffer(source, &snapshot);
            for (nvn, at) in parameter_words.into_iter().enumerate() {
                if let Some(at) = at {
                    self.blocks.stages[nvn].words[at] = DriverWord::address(snapshot);
                }
            }
            parameter_offset = Some(0);
        }
        if let Some(offset) = parameter_offset {
            let arrays = matches!(
                parameters,
                Parameters::Draw(Draw::Indirect { indices: None, .. })
            );
            let flags = if arrays {
                jinnxd_shader::spirv::INDIRECT_DRAW_PARAMETER_ZERO_VERTEX
            } else {
                0
            };
            context.set_indirect_draw_parameter_offset(offset | flags);
        }
    }

    /// Prepares the address tables or the address space of a program that reads or writes
    /// global memory through raw addresses. A program whose address accesses are all loads from
    /// storage buffers, whose bytes the stages attend (`attend_storage_addresses`), needs only
    /// the address space bound.
    fn bind_global_addresses(
        &mut self,
        program: &programs::FoundProgram,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let address_use = program.linked.global_addresses();
        if address_use == GlobalAddressUse::Read && !program.tables.unbound_addresses {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.pools.prepare_address_space(recorder, context)?;
            let epoch = recorder.epoch();
            self.pools.record_address_access(address_use, epoch);
            return Ok(());
        }
        if address_use != GlobalAddressUse::None {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.pools.prepare_addresses(entry, recorder, context)?;
            let epoch = recorder.epoch();
            self.pools.record_address_access(address_use, epoch);
            if address_use == GlobalAddressUse::Write {
                self.programs.note_memory_change();
                self.address_stores();
                if self.pools.has_resident_cpu_mappable_chunks() {
                    self.address_store_gate.record_write(self.pools.recording());
                }
            }
        }
        Ok(())
    }
    /// The draw or dispatch support data the programs read.
    fn support_range(
        &mut self,
        bind_point: BindPoint,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        let (index, (bytes, changed)) = match bind_point {
            BindPoint::Graphics => (0, context.support_data()),
            BindPoint::Compute => (1, context.compute_support_data()),
        };
        let cached = &mut self.support[index];
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let epoch = recorder.epoch();
        match cached {
            Some((at, range)) if !changed && *at == epoch => Ok(*range),
            _ => {
                let range = recorder.upload(bytes)?;
                *cached = Some((epoch, range));
                Ok(range)
            }
        }
    }

    /// The words of bank slot `slot` of NVN stage `nvn`'s block, and how they stay current
    /// (`BankRetention`). The indirect draw parameters' word offset goes into `resolution`.
    fn bank_words(
        &mut self,
        (nvn, shader, table): (usize, &program::Shader, &StageTable),
        slot: usize,
        parameters: Parameters,
        resolution: &mut StageResolution,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(BankWords, Option<BankRetention>), HostDriverError> {
        let read_extent = table.extent(slot);
        let (range, covered) = match self.constant_slots.role(slot as u8) {
            SlotRole::RootTable(table) => (
                self.queue.root_tables.binding(
                    table,
                    self.recorder
                        .as_mut()
                        .expect("the executor starts before drawing"),
                )?,
                None,
            ),
            SlotRole::DriverConstants => {
                let range = self.driver_constants_buffer(nvn, table, parameters, read_extent)?;
                let covered = if nvn == COMPUTE {
                    None
                } else {
                    let max_size =
                        self.graphics_constant_buffer_size
                            .unwrap_or(self.family.constants.bytes) as u64;
                    (range.size < max_size).then_some(range.size as u32)
                };
                (range, covered)
            }
            SlotRole::IndirectParameters => {
                if let Parameters::Draw(Draw::Indirect {
                    gpu_count: Some(_),
                    count: 2..,
                    indices,
                    ..
                }) = parameters
                {
                    let entry = if indices.is_some() {
                        "nvnCommandBufferMultiDrawElementsIndirectCount"
                    } else {
                        "nvnCommandBufferMultiDrawArraysIndirectCount"
                    };
                    return Err(unsupported(
                        entry,
                        "a stage reading dynamic per-draw constants",
                    ));
                }
                let Parameters::Draw(Draw::Indirect { .. }) = parameters else {
                    return Err(unsupported(
                        BIND_UNIFORM,
                        "draw parameters without an indirect record",
                    ));
                };
                // The stage reads this bank only at the word offset its support bytes give
                // (`parameter_offset`), never at a known offset, so it takes no line loads
                // and needs no more than the resource alignment.
                let alignment = self.resource_alignment;
                let source = indirect_draw_parameters(parameters)
                    .expect("an indirect draw's parameters")
                    .range;
                let offset = source.offset & !(alignment - 1);
                resolution.parameter_offset = Some(((source.offset - offset) / 4) as u32);
                (
                    DriverRange {
                        offset,
                        size: source.size + source.offset - offset,
                        ..source
                    },
                    None,
                )
            }
            SlotRole::Handles => {
                let range = self.handles_buffer(nvn, read_extent)?;
                let prefix = self.family.constants.bytes as u64;
                let covered = (range.size < prefix).then_some(range.size as u32);
                (range, covered)
            }
            role => {
                let (binding, span) = match role {
                    SlotRole::Uniform(binding) => (
                        Some(binding),
                        self.queue.uniforms[nvn].get(binding).copied().flatten(),
                    ),
                    _ => (
                        None,
                        (slot as u32 == jinnxd_shader::COMPILER_CONSTANT_BANK
                            && shader.constants_size != 0)
                            .then_some((shader.constants, u64::from(shader.constants_size))),
                    ),
                };
                let Some(span) = span else {
                    let zeros = BankWords::new(self.zero_buffer(context)?, None);
                    return Ok((zeros, Some(BankRetention::Marked)));
                };
                if table.takes_window(slot)
                    && let Some((words, retention)) = self.windowed_uniform(
                        nvn,
                        binding,
                        span,
                        table.known_extent(slot),
                        context,
                    )?
                {
                    return Ok((words, Some(retention)));
                }
                let (range, covered, retention) =
                    self.uniform_range(nvn, binding, span, read_extent, context)?;
                return Ok((BankWords::new(range, covered), retention));
            }
        };
        Ok((BankWords::new(range, covered), Some(BankRetention::Marked)))
    }

    /// The storage words of NVN stage `nvn`'s block: the aligned base of each storage buffer
    /// the stage reaches, in the order of its storage buffers.
    fn storage_words(
        &mut self,
        nvn: usize,
        metadata: &jinnxd_shader::spirv::ShaderMetadata,
        draw_parameters: Option<StorageRange>,
        (words, reads): (&mut Vec<DriverWord>, &mut Vec<(u64, u64)>),
        buffer_writes: &mut Vec<PoolSpan>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<StorageUse, HostDriverError> {
        let alignment = self.storage_alignment;
        let segments = self.has_address_segments();
        self.blocks.stages[nvn].storage_ranges.clear();
        let mut used = StorageUse::default();
        for (place, descriptor) in metadata.storage_buffers.iter().enumerate() {
            let access = match descriptor.write {
                true => {
                    self.programs.note_memory_change();
                    Access::Written
                }
                false => Access::Read,
            };
            let binding = self.storage_binding(
                nvn,
                (
                    descriptor.constant_buffer_slot,
                    descriptor.constant_buffer_offset,
                ),
                descriptor.write,
            )?;
            if segments
                && let Some(range) = self.segment_storage(
                    (nvn, place),
                    &binding,
                    access,
                    (draw_parameters, &mut *buffer_writes, &mut used),
                    context,
                )?
            {
                words.push(DriverWord::address(range));
                continue;
            }
            let bound = match binding {
                StorageBinding::Game { binding, offset } => self.game_storage_range(
                    (nvn, place),
                    (binding, offset),
                    access,
                    buffer_writes,
                    context,
                )?,
                StorageBinding::Driver {
                    binding,
                    span: Some(span),
                    cache,
                } => {
                    let range = self.storage_range(
                        (nvn, place),
                        (span, cache),
                        access,
                        buffer_writes,
                        context,
                    )?;
                    if range.is_none() {
                        self.warn_unheld(nvn, binding, span);
                    }
                    range.map(|range| (span.0, range))
                }
                StorageBinding::Driver { span: None, .. } => None,
            };
            let range = match bound {
                Some((address, StorageRange { span, range })) => {
                    reads.push(span.storage());
                    // A composite span is read through a scratch copy that each draw gathers
                    // again, after the GPU writes to its mapped runs before it. On a segments
                    // device, a range that fell back past a segment boundary re-syncs each draw
                    // rather than relying on `cpu_write_syncs`.
                    used.gathered |= span.is_composite() || segments;
                    if access == Access::Written {
                        let prefix = address % alignment;
                        let written_span = span.suffix(prefix);
                        self.note_buffer_write(written_span)?;
                        if written_span.is_composite() {
                            buffer_writes.push(written_span);
                        }
                        used.parameters_written |= self.indirect_parameters_written(
                            written_span,
                            range,
                            prefix,
                            draw_parameters,
                        );
                    }
                    range
                }
                None => self.absent_storage(access, context)?,
            };
            words.push(DriverWord::address(range));
        }
        Ok(used)
    }

    /// The handle words of NVN stage `nvn`'s block: words of its handle bank.
    fn handle_words(&self, nvn: usize, table: &StageTable, words: &mut Vec<DriverWord>) {
        let handles = &self.queue.handles[nvn];
        words.extend(
            table
                .handle_words
                .iter()
                .map(|&word| DriverWord::Value(handles.word(word as usize).into())),
        );
    }

    /// The storage image bindings of the stage of `stage_slots`, which keeps the images and
    /// texel buffers a store or atomic writes in `writes`; returns whether they must be resolved
    /// again at each draw: access images, which each draw loads.
    fn image_bindings(
        &mut self,
        stage_slots: &mut StageSlots<'_>,
        program: &LinkedProgram,
        metadata: &jinnxd_shader::spirv::ShaderMetadata,
        (bindings, array_elements): (&mut Vec<DriverDescriptor>, &mut Vec<DriverBinding>),
        writes: &mut StorageWriteTargets<'_>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        for image in &metadata.images {
            if programs::pool_indexed(image.key) {
                let heap = if image
                    .shape
                    .is_some_and(|shape| shape.dimension == Dim::DimBuffer)
                {
                    let written = image.usage.image_store || image.usage.image_atomic;
                    self.pool_texel_buffer_heap(
                        stage_slots,
                        image,
                        true,
                        program,
                        metadata,
                        written.then_some(&mut *writes),
                        context,
                    )?
                } else {
                    self.pool_image_heap(
                        stage_slots,
                        image,
                        program,
                        metadata,
                        writes.image_writes,
                        context,
                    )?
                };
                bindings.push(binding(
                    image.binding,
                    heap.map_or(DriverBinding::Missing, DriverBinding::Heap),
                ));
                continue;
            }
            let nvn = stage_slots.stage;
            let slots = stage_slots.get(self);
            let scalar = StageLookup {
                nvn,
                slots,
                mode: DescriptorLookup::Scalar,
            };
            if image.array_length != 1 {
                let first = array_elements.len() as u32;
                let array_lookup = StageLookup {
                    mode: DescriptorLookup::ArrayElement,
                    ..scalar
                };
                for index in 0..image.array_length {
                    let key = array_element_key(image.key, index);
                    let element =
                        self.storage_image_element(array_lookup, image, key, writes, context)?;
                    array_elements.push(element);
                }
                bindings.push(binding(
                    image.binding,
                    DriverBinding::Array {
                        first,
                        count: image.array_length,
                    },
                ));
                continue;
            }
            let element = self.storage_image_element(scalar, image, image.key, writes, context)?;
            bindings.push(binding(image.binding, element));
        }
        let access_images = !writes.image_writes.access_images.is_empty();
        if access_images {
            // Stages that store to images are resolved at every draw, so the last of them checks
            // the stores of all.
            self.check_access_stores(writes.image_writes)?;
        }
        Ok(access_images)
    }

    /// The texture bindings of the stage of `stage`; returns whether one must be resolved again
    /// at each draw: a texel buffer, whose pool bytes each draw tracks.
    fn texture_bindings(
        &mut self,
        stage: &mut StageSlots<'_>,
        table: &StageTable,
        program: &Arc<LinkedProgram>,
        metadata: &jinnxd_shader::spirv::ShaderMetadata,
        (bindings, array_elements): (&mut Vec<DriverDescriptor>, &mut Vec<DriverBinding>),
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        let mut resolved_each_draw = false;
        for (index, descriptor) in metadata.textures.iter().enumerate() {
            if programs::pool_indexed(descriptor.key) {
                let heap = if descriptor
                    .shape
                    .is_some_and(|shape| shape.dimension == Dim::DimBuffer)
                {
                    resolved_each_draw = true;
                    self.pool_texel_buffer_heap(
                        stage, descriptor, false, program, metadata, None, context,
                    )?
                } else {
                    // The renderer gives a sampler array's elements the comparison mode the
                    // program samples them with; each mode has its own array.
                    let comparison = table.sampler_comparison(index);
                    self.pool_heap(stage, descriptor, comparison, program, metadata, context)?
                };
                let element = match heap {
                    Some(heap) => DriverBinding::Heap(heap),
                    None => DriverBinding::Missing,
                };
                bindings.push(binding(descriptor.binding, element));
                continue;
            }
            let nvn = stage.stage;
            let slots = stage.get(self);
            let lookup = |mode| StageLookup { nvn, slots, mode };
            let texel_buffer = descriptor
                .shape
                .is_some_and(|shape| shape.dimension == Dim::DimBuffer);
            resolved_each_draw |= texel_buffer;
            if descriptor.array_length != 1 {
                let first = array_elements.len() as u32;
                for index in 0..descriptor.array_length {
                    let key = array_element_key(descriptor.key, index);
                    let element = self.sampled_texture_element(
                        lookup(DescriptorLookup::ArrayElement),
                        descriptor,
                        key,
                        context,
                    )?;
                    array_elements.push(element);
                }
                bindings.push(binding(
                    descriptor.binding,
                    DriverBinding::Array {
                        first,
                        count: descriptor.array_length,
                    },
                ));
                continue;
            }
            let element = self.sampled_texture_element(
                lookup(DescriptorLookup::Scalar),
                descriptor,
                descriptor.key,
                context,
            )?;
            bindings.push(binding(descriptor.binding, element));
        }
        Ok(resolved_each_draw)
    }

    /// The driver's constant buffer of NVN stage `nvn` for this draw or dispatch: with a direct
    /// draw's base vertex and first instance words, and an indirect dispatch's group counts,
    /// where the stage's program (`table`) reads them. Uploads only the prefix `read_extent`
    /// requires and reuses cached static descriptor bytes across per-draw word updates.
    fn driver_constants_buffer(
        &mut self,
        nvn: usize,
        table: &StageTable,
        parameters: Parameters,
        read_extent: Option<u32>,
    ) -> Result<DriverRange, HostDriverError> {
        if let Parameters::Dispatch(dispatch) = parameters
            && self.packed_compute.bank(nvn).is_some()
        {
            return self.packed_compute_constants(dispatch, table.reads_group_counts);
        }
        let words = draw_parameter_words(parameters, nvn, table.reads_draw_parameter_words);
        let constants = self.family.constants;
        let prefix = constants.bytes;
        let max_size = if nvn != COMPUTE
            && let Some(bound) = self.graphics_constant_buffer_size
        {
            bound
        } else {
            prefix
        };
        let min_size = if words.is_some() {
            constants.draw_base_vertex + 8
        } else if nvn == COMPUTE && table.reads_group_counts {
            constants.compute_groups + 12
        } else {
            WORD_BYTES as usize
        };
        let size = read_extent.map_or(max_size, |extent| {
            (extent as usize).max(min_size).min(max_size)
        });
        if nvn != COMPUTE
            && let Some(range) =
                self.placed_driver_buffer(nvn, DriverBuffer::Constants, size, words)
        {
            return Ok(range);
        }
        let epoch = self.recorder().epoch();
        let effective_words = if nvn == COMPUTE {
            None
        } else {
            words.or(self.blocks.stages[nvn].draw_words)
        };
        let bytes = &mut self.driver_constants_cache.bytes[nvn];
        if (self.driver_constants_cache.populated & (1 << nvn)) == 0 {
            bytes[..prefix].fill(0);
            let mut put = |at: usize, range: Option<(u64, u64)>| {
                if let Some((address, size)) = range {
                    bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
                    bytes[at + 8..at + 12].copy_from_slice(&(size as u32).to_le_bytes());
                }
            };
            let base = usize::from(constants.storage_base[nvn]);
            for (index, range) in self.queue.storage[nvn].iter().enumerate() {
                put(base + index * BUFFER_DESCRIPTOR_BYTES, *range);
            }
            if nvn == COMPUTE {
                for (index, range) in self.queue.uniforms[nvn].iter().enumerate() {
                    put(
                        constants.compute_uniform_base + index * BUFFER_DESCRIPTOR_BYTES,
                        *range,
                    );
                }
            }
            self.driver_constants_cache.populated |= 1 << nvn;
        }
        if nvn == COMPUTE {
            let groups = match parameters {
                Parameters::Dispatch(Dispatch::Direct { groups }) => groups,
                _ => [0; 3],
            };
            for (axis, count) in groups.into_iter().enumerate() {
                let at = constants.compute_groups + axis * 4;
                bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
        } else {
            let at = constants.draw_base_vertex;
            let [base_vertex, first_instance] = effective_words.unwrap_or([0, 0]);
            bytes[at..at + 4].copy_from_slice(&base_vertex.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&first_instance.to_le_bytes());
        }
        let contents = &bytes[..size.min(prefix)];
        let recorder = self.recorder.as_mut().unwrap();
        let range = if size > contents.len() {
            recorder.upload_with::<jinnxd_vulkan::Error>(size, |out| {
                let (head, padding) = out.split_at_mut(contents.len());
                head.copy_from_slice(contents);
                padding.fill(0);
                Ok(())
            })?
        } else {
            recorder.upload(contents)?
        };
        self.driver_buffers[nvn][DriverBuffer::Constants as usize] = Some(PlacedDriverBuffer {
            epoch,
            words: effective_words,
            range,
        });
        if let Parameters::Dispatch(Dispatch::Indirect { commands }) = parameters
            && table.reads_group_counts
        {
            let count_words = DriverRange {
                offset: range.offset + constants.compute_groups as u64,
                size: commands.size,
                ..range
            };
            self.recorder().copy_buffer(commands, &count_words);
        }
        Ok(range)
    }
    /// The storage binding whose address a shader reads at `offset` words of constant bank
    /// `slot`, and which it writes when `write` holds: in the driver's constant buffer, a
    /// storage or compute uniform binding, none for an unbound one; in a game uniform buffer, the
    /// buffer at the address the shader reads there (`game_storage_address`). A storage buffer
    /// whose address is anywhere else is not supported.
    fn storage_binding(
        &self,
        nvn: usize,
        (slot, offset): (u8, u16),
        write: bool,
    ) -> Result<StorageBinding, HostDriverError> {
        let offset = u32::from(offset) * 4;
        let constants = self.family.constants;
        let index = |base: usize, count: usize| {
            let offset = (offset as usize).checked_sub(base)?;
            let index = offset / BUFFER_DESCRIPTOR_BYTES;
            (offset.is_multiple_of(BUFFER_DESCRIPTOR_BYTES) && index < count).then_some(index)
        };
        let storage = |i| StorageBinding::Driver {
            binding: BufferBinding::Storage(i),
            span: self.queue.storage[nvn][i],
            cache: (nvn == COMPUTE).then_some(UNIFORM_BINDINGS + i),
        };
        let uniform = |i| StorageBinding::Driver {
            binding: BufferBinding::Uniform(i),
            span: self.queue.uniforms[nvn][i],
            cache: Some(i),
        };
        let driver = u16::from(slot) == constants.slot;
        if driver
            && nvn == COMPUTE
            && let crate::program::compute_bank::ComputeBank::Packed(layout) =
                self.queue.programs.compute_bank
        {
            let count = |start: u16, end: u16| usize::from(end - start) / BUFFER_DESCRIPTOR_BYTES;
            if let Some(i) = index(
                usize::from(layout.storage),
                count(layout.storage, layout.textures),
            ) {
                return Ok(storage(i));
            }
            // A global access reads the GPU address stored in a uniform binding's record.
            if let Some(i) = index(
                usize::from(layout.uniforms),
                count(layout.uniforms, layout.storage),
            ) {
                return Ok(uniform(i));
            }
            return Err(unsupported(
                BIND_STORAGE,
                format!("a compute storage address at packed constant byte {offset:#x}"),
            ));
        }
        if let Some(index) =
            index(usize::from(constants.storage_base[nvn]), STORAGE_BINDINGS).filter(|_| driver)
        {
            return Ok(storage(index));
        }
        if let Some(index) = index(constants.compute_uniform_base, UNIFORM_BINDINGS)
            .filter(|_| driver && nvn == COMPUTE && !write)
        {
            return Ok(uniform(index));
        }
        if let SlotRole::Uniform(binding) = self.constant_slots.role(slot) {
            return Ok(StorageBinding::Game { binding, offset });
        }
        Err(unsupported(
            "nvnCommandBufferBindStorageBuffer",
            format!(
                "a storage buffer address of stage {nvn} at constant buffer {slot} byte {offset:#x}"
            ),
        ))
    }
    /// The pool buffer range of the storage buffer at the address the shader reads at byte
    /// `offset` of uniform binding `binding` of NVN stage `nvn` (`game_storage_address`), with
    /// that address; none for no buffer. The range resolved for the descriptor at `place` of the
    /// program's storage buffers serves while the address and the range stand; a written buffer
    /// counts its GPU write at every draw, over saved texels (`save_under_storage_write`).
    fn game_storage_range(
        &mut self,
        (nvn, place): (usize, usize),
        (binding, offset): (usize, u32),
        access: Access,
        buffer_writes: &mut Vec<PoolSpan>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<(u64, StorageRange)>, HostDriverError> {
        let Some(address) = self.game_storage_address(nvn, binding, offset)? else {
            return Ok(None);
        };
        let alignment = self.storage_alignment;
        let resolved = self.queue.game_storage[nvn]
            .get_mut(place)
            .and_then(Option::as_mut)
            .filter(|game| game.address == address)
            .and_then(|game| game.resolved.stands(&self.pools).then_some(*game));
        let written = |span: PoolSpan| {
            let span = span.suffix(address % alignment);
            (span, WrittenBytes::Inferred(span.start, span.size))
        };
        if let Some(game) = resolved {
            if access == Access::Written {
                let written = written(game.span);
                let reported =
                    self.save_under_storage_write((nvn, place), written, buffer_writes)?;
                let recorder = self
                    .recorder
                    .as_mut()
                    .expect("the executor starts before drawing");
                self.pools
                    .gpu_written(game.span.storage(), reported, recorder)?;
            }
            return Ok(Some((
                address,
                StorageRange {
                    span: game.span,
                    range: game.resolved.range,
                },
            )));
        }
        let Some(span) =
            self.pools
                .inferred_storage((address, GAME_STORAGE_BYTES), alignment, BIND_STORAGE)
        else {
            return Ok(None);
        };
        let access = match access {
            Access::Read => RangeAccess::Read,
            Access::Written => RangeAccess::Written(self.save_under_storage_write(
                (nvn, place),
                written(span),
                buffer_writes,
            )?),
        };
        let range = self.place_storage(span, address % alignment, access, context)?;
        if !span.is_composite()
            && let Some(game) = self.queue.game_storage[nvn].get_mut(place)
        {
            *game = Some(GameStorage {
                address,
                span,
                resolved: ResolvedRange::new(range, span.storage(), span.id, None, &self.pools),
            });
        }
        Ok(Some((address, StorageRange { span, range })))
    }
    /// Reads the 64-bit address at `offset` in the bound uniform, including inline updates
    /// visible at this draw. An absent uniform, or an offset outside the bytes of it that its
    /// pool holds, has no address.
    fn game_storage_address(
        &mut self,
        nvn: usize,
        binding: usize,
        offset: u32,
    ) -> Result<Option<u64>, HostDriverError> {
        const ADDRESS_BYTES: u64 = 8;
        let Some(span) = self.queue.uniforms[nvn][binding] else {
            return Ok(None);
        };
        let held = match self.queue.uniform_held[nvn][binding] {
            Some((generation, held)) if generation == self.pools.generation() => held,
            _ => self.find_uniform_held(nvn, binding, span),
        };
        if u64::from(offset) + ADDRESS_BYTES > held {
            return Ok(None);
        }
        let at = span.0 + u64::from(offset);
        let bytes = self.pools.read_metadata::<{ ADDRESS_BYTES as usize }>(at)?;
        Ok(Some(u64::from_le_bytes(bytes)))
    }
    /// The bytes of uniform binding `binding` of NVN stage `nvn`, `span` in process memory, that
    /// its pool holds, none of them for a buffer in no pool. They stand for the pool generation.
    #[cold]
    fn find_uniform_held(&mut self, nvn: usize, binding: usize, span: (u64, u64)) -> u64 {
        let held = self
            .pools
            .resolve_bound(span, 1, BIND_UNIFORM)
            .map_or(0, |held| held.size);
        self.queue.uniform_held[nvn][binding] = Some((self.pools.generation(), held));
        held
    }
    /// Uploads the texture, sampler and image handle words of NVN stage `nvn` directly into the
    /// upload ring, reusing the epoch's upload while it covers `read_extent`.
    fn handles_buffer(
        &mut self,
        nvn: usize,
        read_extent: Option<u32>,
    ) -> Result<DriverRange, HostDriverError> {
        let prefix = self.family.constants.bytes;
        let size = read_extent.map_or(prefix, |extent| {
            (extent as usize).max(WORD_BYTES as usize).min(prefix)
        });
        if let Some(range) = self.placed_driver_buffer(nvn, DriverBuffer::Handles, size, None) {
            return Ok(range);
        }
        let epoch = self.recorder().epoch();
        let layout = self.family.handles;
        let handles = &self.queue.handles[nvn];
        let recorder = self.recorder.as_mut().unwrap();
        let range = recorder.upload_with::<jinnxd_vulkan::Error>(size, |out| {
            out.fill(0);
            for (word, handle) in handles
                .texture_words(layout)
                .chain(handles.sampler_words(layout))
                .chain(handles.image_words(layout))
            {
                let at = word * size_of::<u32>();
                if at + 4 <= out.len() {
                    out[at..at + 4].copy_from_slice(&handle.to_le_bytes());
                }
            }
            Ok(())
        })?;
        self.driver_buffers[nvn][DriverBuffer::Handles as usize] = Some(PlacedDriverBuffer {
            epoch,
            words: None,
            range,
        });
        Ok(range)
    }
    /// The upload of buffer `kind` of NVN stage `nvn` placed in this epoch, when it holds at
    /// least `size` bytes and, for draw words `words`, those words.
    fn placed_driver_buffer(
        &self,
        nvn: usize,
        kind: DriverBuffer,
        size: usize,
        words: Option<DrawWords>,
    ) -> Option<DriverRange> {
        let epoch = self.recorder.as_ref()?.epoch();
        self.driver_buffers[nvn][kind as usize]
            .filter(|placed| {
                placed.epoch == epoch
                    && (words.is_none() || placed.words == words)
                    && placed.range.size >= size as u64
            })
            .map(|placed| placed.range)
    }
    /// Forgets the upload of buffer `kind` of stage `stage`, whose binds changed.
    pub(super) fn forget_driver_buffer(&mut self, stage: usize, kind: DriverBuffer) {
        if stage == COMPUTE {
            self.packed_compute.invalidate();
        }
        if matches!(kind, DriverBuffer::Constants) {
            self.driver_constants_cache.invalidate_stage(stage);
        }
        if let Some(buffers) = self.driver_buffers.get_mut(stage) {
            buffers[kind as usize] = None;
        }
    }
    /// The range of a constant buffer of NVN stage `nvn`, `span` in process memory, for a
    /// program that reads `read_extent` bytes of it (none: at computed offsets), the covered byte
    /// extent (none when the whole bound buffer is covered), and how it stays current. Uniform
    /// binding `binding`'s range is resolved at the first draw after its bind, the compiler's
    /// constants (no binding) at the first draw of their address and size, and either again once
    /// it no longer stands (`ResolvedRange::stands`) or holds fewer bytes than the program reads.
    /// On a device with address segments the range is the read bytes' range in their segment
    /// (`segment_uniform`).
    fn uniform_range(
        &mut self,
        nvn: usize,
        binding: Option<usize>,
        (address, size): (u64, u64),
        read_extent: Option<u32>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(DriverRange, Option<u32>, Option<BankRetention>), HostDriverError> {
        let bound = size.min(UNIFORM_BYTES);
        let extent =
            read_extent.map_or(bound, |extent| u64::from(extent).max(WORD_BYTES).min(bound));
        // A range that holds less than the program reads is cut at its pool's end. A game's
        // uniform buffer has no more bytes than that. The compiler's constants are part of the
        // program, whose reads past the pool's end are not supported.
        let covered = |held: u64| match binding {
            None if held < extent => Err(buffer_outside_pool(BIND_UNIFORM)),
            _ => Ok((extent..bound).contains(&held).then_some(held as u32)),
        };
        let pools = &self.pools;
        let cached = match binding {
            Some(binding) => self.queue.uniform_ranges[nvn][binding].as_mut(),
            None => self.constant_ranges[nvn]
                .as_mut()
                .filter(|(at, _)| *at == (address, size))
                .map(|(_, resolved)| resolved),
        };
        if let Some(resolved) = cached
            && resolved.stands(pools)
            && extent <= resolved.held
        {
            let recorder = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            resolved.sync_resident(&mut self.pools, recorder)?;
            let retention = match resolved.version.is_some() {
                true => Some(BankRetention::Versioned),
                false => Some(BankRetention::Marked),
            };
            return Ok((resolved.range, covered(resolved.held)?, retention));
        }
        let alignment = self.uniform_alignment();
        if address % alignment != 0 {
            return Err(unsupported(
                BIND_UNIFORM,
                format!(
                    "a uniform buffer at {address:#x}, not aligned to the host's {alignment} bytes"
                ),
            ));
        }
        if self.has_address_segments()
            && let Some(source) = self.segment_uniform((address, extent), context)?
        {
            let resolved = match source {
                segments::SegmentUniform::Range { range, held } => {
                    self.keep_uniform(nvn, binding, (address, size), None);
                    return Ok((
                        range,
                        covered(held)?,
                        Some(BankRetention::Segment((address, held))),
                    ));
                }
                segments::SegmentUniform::Version(resolved) => resolved,
                segments::SegmentUniform::Unheld => {
                    return self.unheld_uniform(nvn, binding, (address, size), context);
                }
            };
            self.keep_uniform(nvn, binding, (address, size), Some(resolved));
            return Ok((
                resolved.range,
                covered(resolved.held)?,
                Some(BankRetention::Versioned),
            ));
        }
        let resolved = match self.resolve_uniform(address, bound, extent, context)? {
            UniformRange::Cacheable(resolved) => resolved,
            UniformRange::Gathered(range) => return Ok((range, None, None)),
            UniformRange::Unheld => {
                return self.unheld_uniform(nvn, binding, (address, size), context);
            }
        };
        let retention = match resolved.version.is_some() {
            true => Some(BankRetention::Versioned),
            false => Some(BankRetention::Marked),
        };
        self.keep_uniform(nvn, binding, (address, size), Some(resolved));
        Ok((resolved.range, covered(resolved.held)?, retention))
    }
    /// The alignment of a uniform buffer's address. A stage loads the words it reads at known
    /// offsets as whole bank lines, which states `BANK_ALIGNMENT` for the bank's address. The host
    /// range a uniform buffer is placed at keeps its guest address's alignment, and a version is
    /// an upload, aligned further.
    fn uniform_alignment(&self) -> u64 {
        self.storage_alignment.max(u64::from(BANK_ALIGNMENT))
    }
    /// The range of uniform binding `binding` of NVN stage `nvn` when no pool holds its address:
    /// zeros, until the pools change. A program can declare the binding, but a console shader
    /// that read it would fault. The compiler's constants (no binding) are part of the program
    /// that reads them and are not supported outside a pool.
    #[cold]
    fn unheld_uniform(
        &mut self,
        nvn: usize,
        binding: Option<usize>,
        span: (u64, u64),
        context: &mut HostDriverContext<'_>,
    ) -> Result<(DriverRange, Option<u32>, Option<BankRetention>), HostDriverError> {
        let Some(binding) = binding else {
            return Err(buffer_outside_pool(BIND_UNIFORM));
        };
        self.warn_unheld(nvn, BufferBinding::Uniform(binding), span);
        Ok((
            self.zero_buffer(context)?,
            None,
            Some(BankRetention::Marked),
        ))
    }
    /// Keeps `resolved` as the range of uniform binding `binding` of NVN stage `nvn`, or with no
    /// binding of the compiler's constants at `span`; none keeps no range.
    fn keep_uniform(
        &mut self,
        nvn: usize,
        binding: Option<usize>,
        span: (u64, u64),
        resolved: Option<ResolvedRange>,
    ) {
        match binding {
            Some(binding) => self.queue.uniform_ranges[nvn][binding] = resolved,
            None => self.constant_ranges[nvn] = resolved.map(|resolved| (span, resolved)),
        }
    }
    /// Resolves `bound` bytes of a uniform buffer at `address` for a program that reads the
    /// first `extent` of them, both cut at the end of the buffer's pool. With updates waiting for
    /// their commit over the bytes it reads, the program reads a version; when there is none, or
    /// the bytes are more than a version copies, the updates commit first and the program reads
    /// pool storage.
    fn resolve_uniform(
        &mut self,
        address: u64,
        bound: u64,
        extent: u64,
        context: &mut HostDriverContext<'_>,
    ) -> Result<UniformRange, HostDriverError> {
        let Some(span) = self.pools.resolve_bound((address, bound), 1, BIND_UNIFORM) else {
            return Ok(UniformRange::Unheld);
        };
        if span.is_composite() {
            let range = self.place_draw_buffer(span, BIND_UNIFORM, context)?;
            return Ok(match self.pools.gathers(span) {
                true => UniformRange::Gathered(range),
                false => {
                    UniformRange::Cacheable(ResolvedRange::composite(range, span, &self.pools))
                }
            });
        }
        if self
            .pools
            .update_waiting(&(span.start..span.start + span.size))
        {
            return self.uniform_with_updates(span, extent, context);
        }
        self.place_uniform(span, context)
    }

    fn uniform_with_updates(
        &mut self,
        mut span: PoolSpan,
        extent: u64,
        context: &mut HostDriverContext<'_>,
    ) -> Result<UniformRange, HostDriverError> {
        let (start, bound) = span.storage();
        let extent = extent.min(bound);
        let read = start..start + extent;
        let waiting = self.pools.update_waiting(&read);
        if waiting
            && extent <= VERSION_BYTES
            && let Some(version) = self.version(read)?
        {
            let generation = self.pools.version_generation();
            return Ok(UniformRange::Cacheable(ResolvedRange::new(
                version,
                (start, extent),
                None,
                Some(generation),
                &self.pools,
            )));
        }
        if !waiting {
            span.size = extent;
        }
        self.place_uniform(span, context)
    }

    fn place_uniform(
        &mut self,
        span: PoolSpan,
        context: &mut HostDriverContext<'_>,
    ) -> Result<UniformRange, HostDriverError> {
        let range = self.place_buffer(span, RangeAccess::Read, BIND_UNIFORM, context)?;
        Ok(UniformRange::Cacheable(ResolvedRange::new(
            range,
            span.storage(),
            span.id,
            None,
            &self.pools,
        )))
    }
    /// A version of `range`: its bytes in command order, written into the upload ring. None
    /// when the CPU cannot know them (`HostPools::version_base`).
    fn version(&mut self, range: Range<u64>) -> Result<Option<DriverRange>, HostDriverError> {
        let mut bytes = std::mem::take(&mut self.version_bytes);
        let version = self
            .pools
            .version_base(range, &mut bytes)
            .and_then(|known| match known {
                true => Ok(Some(self.recorder().upload(&bytes)?)),
                false => Ok(None),
            });
        self.version_bytes = bytes;
        version
    }
    /// The texture and sampler ids the handle at `key` names; none for an array element whose
    /// constant buffer is unbound.
    fn resolve_texture_ids(
        &self,
        stage: StageLookup<'_>,
        key: TextureKey,
    ) -> Result<Option<TextureHandleIds>, HostDriverError> {
        match self.texture_ids(stage.nvn, stage.slots, key) {
            Ok(ids) => Ok(Some(ids)),
            Err(AccessError::UnboundBuffer(_)) if stage.mode == DescriptorLookup::ArrayElement => {
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// What a sampled texture binding at `key` shows: its view and sampler, or a texel buffer
    /// view for a buffer texture.
    fn sampled_texture_element(
        &mut self,
        stage: StageLookup<'_>,
        descriptor: &jinnxd_shader::TextureDescriptor,
        key: TextureKey,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverBinding, HostDriverError> {
        if descriptor
            .shape
            .is_some_and(|shape| shape.dimension == Dim::DimBuffer)
        {
            return Ok(
                match self.texel_buffer_binding(stage, key, None, Access::Read, None, context)? {
                    Some(view) => DriverBinding::TexelBuffer(view),
                    None => DriverBinding::Missing,
                },
            );
        }
        Ok(
            match self.texture_binding(stage, descriptor, key, context)? {
                Some((view, sampler)) => DriverBinding::Image { view, sampler },
                None => DriverBinding::Missing,
            },
        )
    }

    /// What a storage image binding at `key` shows: its storage view, or a texel buffer view for
    /// a buffer image, with its writes kept in `writes`.
    fn storage_image_element(
        &mut self,
        stage: StageLookup<'_>,
        image: &jinnxd_shader::TextureDescriptor,
        key: TextureKey,
        writes: &mut StorageWriteTargets<'_>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverBinding, HostDriverError> {
        let written = image.usage.image_store || image.usage.image_atomic;
        if image
            .shape
            .is_some_and(|shape| shape.dimension == Dim::DimBuffer)
        {
            let access = if written {
                Access::Written
            } else {
                Access::Read
            };
            return Ok(
                match self.texel_buffer_binding(
                    stage,
                    key,
                    Some(image.format),
                    access,
                    written.then_some(&mut *writes),
                    context,
                )? {
                    Some(view) => DriverBinding::TexelBuffer(view),
                    None => DriverBinding::Missing,
                },
            );
        }
        let Some(ids) = self.resolve_texture_ids(stage, key)? else {
            return Ok(DriverBinding::Missing);
        };
        if stage.mode == DescriptorLookup::ArrayElement && ids.texture == 0 {
            return Ok(DriverBinding::Missing);
        }
        if stage.mode == DescriptorLookup::ArrayElement
            && let Some(pool) = self.queue.texture_pool
            && let Some(Registration { texture, view }) =
                self.descriptors.texture(pool, ids.texture)
            && view.target_of(&texture) == texture::TARGET_BUFFER
        {
            return Ok(DriverBinding::Missing);
        }
        let usage = ViewUsage::Storage(image.format);
        let resolved = match self.descriptor_view(
            ids.texture,
            image.shape,
            usage,
            image.usage.image_load || image.usage.image_atomic,
        ) {
            Ok(resolved) => resolved,
            Err(error)
                if stage.mode == DescriptorLookup::ArrayElement
                    && super::pool_arrays::unrepresentable(&error) =>
            {
                return Ok(DriverBinding::Missing);
            }
            Err(error) => return Err(error),
        };
        Ok(match resolved {
            Some(resolved) => {
                if let Some(access) = resolved.access {
                    let store = written.then_some(StoreReach::Named);
                    let shown = (resolved.image, resolved.range);
                    self.use_access_image(access, shown, store, writes.image_writes)?;
                } else if written {
                    self.prepare_storage_image_write(
                        resolved.image,
                        resolved.range,
                        writes.image_writes,
                    )?;
                }
                DriverBinding::Image {
                    view: resolved.view,
                    sampler: None,
                }
            }
            None => DriverBinding::Missing,
        })
    }

    /// Prepares a shader write to `subresources` of `surface` and keeps it in `image_writes` for
    /// the draw to mark.
    pub(super) fn prepare_storage_image_write(
        &mut self,
        surface: u32,
        subresources: vk::ImageSubresourceRange,
        image_writes: &mut ImageWrites,
    ) -> Result<(), HostDriverError> {
        let storage = self.images.surface_storage(surface, BIND_IMAGE)?;
        let recorder = self.recorder.as_mut().expect("an active executor");
        // The store can leave texels, so it lands over the texels storage holds.
        self.images.load_before_write(
            surface,
            &WrittenRegion::stored(subresources),
            BIND_IMAGE,
            &mut self.pools,
            recorder,
        )?;
        self.images
            .prepare_implicit_write(surface, Some((subresources, None)), recorder)?;
        image_writes.surfaces.push((surface, storage, subresources));
        Ok(())
    }

    /// Loads access image `image`, which shows `subresources` of `surface`, for the draw being
    /// resolved, once the surface is prepared, and keeps it in `image_writes` for the draw to
    /// copy back what its shaders `store`.
    pub(super) fn use_access_image(
        &mut self,
        image: AccessImageId,
        (surface, subresources): (u32, vk::ImageSubresourceRange),
        store: Option<StoreReach>,
        image_writes: &mut ImageWrites,
    ) -> Result<(), HostDriverError> {
        let made = image_writes
            .access_images
            .iter()
            .position(|used| used.image == image);
        let at = made.unwrap_or_else(|| {
            image_writes
                .access_images
                .push(AccessImageUse { image, store: None });
            image_writes.access_images.len() - 1
        });
        if let Some(reach) = store {
            if let Some(stored) = &mut image_writes.access_images[at].store {
                if reach == StoreReach::Named {
                    stored.reach = reach;
                }
            } else {
                let write = image_writes.surfaces.len();
                self.prepare_storage_image_write(surface, subresources, image_writes)?;
                image_writes.access_images[at].store = Some(AccessStore { write, reach });
            }
        }
        if made.is_none() {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.images.load_access_image(image, recorder);
        }
        Ok(())
    }

    /// Stops a command that stores to one surface through an access image and through another
    /// view: the copy of the access image into the surface would undo the other stores. Where
    /// a shader computes its handles the stores may not happen, which is logged once.
    #[cold]
    fn check_access_stores(&mut self, image_writes: &ImageWrites) -> Result<(), HostDriverError> {
        // A host image created again numbers its access images afresh, so the ids kept before may
        // name others. The command resolves its bindings again.
        if self.images.widened() {
            return Ok(());
        }
        let ImageWrites {
            surfaces,
            access_images,
        } = image_writes;
        for used in access_images {
            let Some(store) = &used.store else {
                continue;
            };
            let size = self.images.access_size(used.image);
            let (surface, _, subresources) = &surfaces[store.write];
            let surface = self.images.listed_surface(*surface);
            for (at, (image, _, others)) in surfaces.iter().enumerate() {
                if at == store.write
                    || self.images.listed_surface(*image) != surface
                    || !storage_views_overlap(subresources, others)
                {
                    continue;
                }
                let other = access_images.iter().find_map(|used| {
                    let store = used.store.as_ref().filter(|store| store.write == at)?;
                    Some((used.image, store.reach))
                });
                let other_size = other.map(|(image, _)| self.images.access_size(image));
                let conflict = || match other_size {
                    Some(other) => {
                        format!("stores to one image through {size} and through {other}")
                    }
                    None => format!(
                        "stores to one image through {size} and through accesses of its texels' \
                         size"
                    ),
                };
                let named = match other {
                    Some((_, reach)) => reach == StoreReach::Named,
                    None => !self.pool_arrays.lists_store(*image, *others),
                };
                if named && store.reach == StoreReach::Named {
                    return Err(unsupported(BIND_IMAGE, conflict()));
                }
                self.pool_arrays.log_undone_stores(conflict);
            }
        }
        Ok(())
    }

    /// The pool span and host format of the buffer texture `registration`, read by a binding
    /// whose shader format is `storage_format`. None for a registration that is not a buffer
    /// texture, or that holds no whole texel, whose every fetch is out of range and reads zero.
    /// Fails for a format with no host texel buffer format, a compressed format and a buffer
    /// longer than the device's texel buffer limit.
    pub(super) fn resolve_texel_buffer_span(
        &self,
        registration: &Registration,
        storage_format: Option<rspirv::spirv::ImageFormat>,
        entry: &'static str,
    ) -> Result<Option<(PoolSpan, vk::Format)>, HostDriverError> {
        let Registration { texture, view } = registration;
        if view.target_of(texture) != texture::TARGET_BUFFER {
            return Ok(None);
        }
        let registered = view.format_of(texture);
        let shader_format = match storage_format {
            Some(format) => jinnxd_vulkan::compute::native_image_format(format)?,
            None => None,
        };
        let Some(format) = shader_format.or_else(|| crate::formats::texel_buffer(registered))
        else {
            return Err(unsupported(
                entry,
                format!("texel buffer format {registered:#x}"),
            ));
        };
        let Some(bytes_per_texel) = texel_bytes(format).map(u64::from) else {
            return Err(unsupported(
                entry,
                format!("compressed texel buffer format {registered:#x}"),
            ));
        };
        let Some(raw_size) = texture::storage_size(&texture.description) else {
            return Err(unsupported(
                entry,
                format!("the storage layout of a texel buffer of format {registered:#x}"),
            ));
        };
        let texels = raw_size / bytes_per_texel;
        if texels == 0 {
            return Ok(None);
        }
        let max_texels = self
            .recorder
            .as_ref()
            .expect("the executor starts before drawing")
            .device()
            .limits()
            .max_texel_buffer_elements;
        if texels > u64::from(max_texels) {
            return Err(unsupported(
                entry,
                format!("a texel buffer of {texels} texels, above the device's {max_texels}"),
            ));
        }
        let span =
            self.pools
                .resolve_range((texture.address, texels * bytes_per_texel), 1, entry)?;
        Ok(Some((span, format)))
    }

    /// Places texel buffer `span` for `access`, keeping a write in `writes` for the draw to
    /// finish, and returns its host range.
    pub(super) fn access_texel_buffer(
        &mut self,
        span: PoolSpan,
        access: Access,
        entry: &'static str,
        writes: Option<&mut StorageWriteTargets<'_>>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        self.save_buffer_storage(span)?;
        if access == Access::Read {
            self.read_buffer_storage(span);
        }
        let range = self.place_buffer(span, access.into(), entry, context)?;
        if let Some(writes) = writes {
            if span.is_composite() || self.images.has_native_storage(span.start, span.size) {
                writes.buffer_writes.push(span);
            }
            *writes.parameters_written |=
                self.indirect_parameters_written(span, range, 0, writes.draw_parameters);
        }
        Ok(range)
    }

    /// The texel buffer view of a buffer texture binding, placed in pool storage with read/write
    /// hazards tracked; none for an unbound or non-buffer registration. An array element the host
    /// cannot show reads as missing; a scalar binding fails.
    fn texel_buffer_binding(
        &mut self,
        stage: StageLookup<'_>,
        key: TextureKey,
        storage_format: Option<rspirv::spirv::ImageFormat>,
        access: Access,
        writes: Option<&mut StorageWriteTargets<'_>>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<BufferViewIndex>, HostDriverError> {
        let Some(ids) = self.resolve_texture_ids(stage, key)? else {
            return Ok(None);
        };
        if ids.texture == 0
            && (storage_format.is_none() || stage.mode == DescriptorLookup::ArrayElement)
        {
            return Ok(None);
        }
        let Some(pool) = self.queue.texture_pool else {
            return Ok(None);
        };
        match self.texel_buffer_view((pool, ids.texture), storage_format, access, writes, context) {
            Err(error)
                if stage.mode == DescriptorLookup::ArrayElement
                    && super::pool_arrays::unrepresentable(&error) =>
            {
                Ok(None)
            }
            resolved => resolved,
        }
    }

    /// The texel buffer view of the texture registered at `slot` of texture pool `pool`, placed
    /// with `access`, kept in the registration for its texel usage while its range and format
    /// stay and its buffer index was not freed.
    fn texel_buffer_view(
        &mut self,
        (pool, slot): (u32, u32),
        storage_format: Option<rspirv::spirv::ImageFormat>,
        access: Access,
        writes: Option<&mut StorageWriteTargets<'_>>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<BufferViewIndex>, HostDriverError> {
        let (entry, usage) = texel_binding_kind(storage_format);
        let Some(registration) = self.descriptors.texture(pool, slot) else {
            return Ok(None);
        };
        let Some((span, format)) =
            self.resolve_texel_buffer_span(&registration, storage_format, entry)?
        else {
            return Ok(None);
        };
        let range = self.access_texel_buffer(span, access, entry, writes, context)?;
        let key = TexelViewKey {
            buffer_releases: self.recorder().buffer_releases(range.buffer),
            format,
            range,
        };
        if let Some(view) = self
            .descriptors
            .texture_mut(pool, slot)
            .and_then(|registered| registered.resolved.find_texel(usage, key))
        {
            return Ok(Some(view));
        }
        let view = self.recorder().create_buffer_view(range, format, usage)?;
        if let Some(replaced) = self
            .descriptors
            .texture_mut(pool, slot)
            .and_then(|registered| {
                registered
                    .resolved
                    .insert_texel(usage, ResolvedTexelBuffer { key, view })
            })
        {
            self.descriptors.dropped_buffer_views.push(replaced);
        }
        Ok(Some(view))
    }

    fn indirect_parameters_written(
        &self,
        written_span: PoolSpan,
        range: DriverRange,
        prefix: u64,
        draw_parameters: Option<StorageRange>,
    ) -> bool {
        let Some(source) = draw_parameters else {
            return false;
        };
        let start = range.offset + prefix;
        let end = range.offset + range.size;
        (range.buffer == source.range.buffer
            && start < source.range.offset + source.range.size
            && source.range.offset < end)
            || ((written_span.is_composite() || source.span.is_composite())
                && self.pools.buffer_spans_overlap(written_span, source.span))
    }

    /// The texture view and sampler a texture key names: a bound handle, or a handle the shader
    /// reads from a uniform buffer; none for a null handle or an unregistered texture.
    fn texture_binding(
        &mut self,
        stage: StageLookup<'_>,
        descriptor: &jinnxd_shader::TextureDescriptor,
        key: TextureKey,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<(ViewIndex, Option<SamplerIndex>)>, HostDriverError> {
        let Some(ids) = self.resolve_texture_ids(stage, key)? else {
            return Ok(None);
        };
        if ids.texture == 0 && ids.sampler == 0 {
            return Ok(None);
        }
        let resolved =
            match self.descriptor_view(ids.texture, descriptor.shape, ViewUsage::Sampled, true) {
                Ok(Some(resolved)) => resolved,
                Ok(None) => return Ok(None),
                Err(error)
                    if stage.mode == DescriptorLookup::ArrayElement
                        && super::pool_arrays::unrepresentable(&error) =>
                {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
        let sampler = match self.queue.sampler_pool {
            Some(pool) => {
                match self.registered_sampler(pool, ids.sampler, resolved.sampler, context) {
                    Ok(sampler) => sampler,
                    Err(error)
                        if stage.mode == DescriptorLookup::ArrayElement
                            && super::pool_arrays::unrepresentable(&error) =>
                    {
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                }
            }
            None => None,
        };
        Ok(Some((resolved.view, sampler)))
    }
    /// The view of the texture registered at `index` for shader dimensions `shape` and
    /// `usage`: the view resolved for the registration and usage, while it stands, or a new one.
    fn descriptor_view(
        &mut self,
        index: u32,
        shape: Option<TextureShape>,
        usage: ViewUsage,
        read: bool,
    ) -> Result<Option<DescriptorView>, HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let Some(registered) = self
            .queue
            .texture_pool
            .and_then(|pool| self.descriptors.texture_mut(pool, index))
        else {
            return Ok(None);
        };
        let entry = match usage {
            ViewUsage::Storage(_) => BIND_IMAGE,
            ViewUsage::Sampled => BIND_TEXTURE,
        };
        let needs_texels = read || matches!(usage, ViewUsage::Storage(_));
        if let Some(current) = registered.resolved.find_view(usage, shape) {
            let current_view = current.view;
            let current_access = current.access;
            let current_sampler = current.sampler;
            let image = registered.registration.texture.image;
            self.images.touch_image(image);
            if needs_texels && current_view.is_some() {
                self.images
                    .sample_texture_alias(image, entry, &mut self.pools, recorder)?;
            }
            return Ok(current_view.map(|(view, range)| DescriptorView {
                view,
                image,
                range,
                access: current_access,
                sampler: current_sampler,
            }));
        }
        let Registration { texture, view } = &registered.registration;
        if matches!(usage, ViewUsage::Storage(_)) {
            self.images.admit_storage(texture.image, recorder)?;
        }
        let projected = self.images.sampled_view(
            (texture, view),
            shape,
            Reach::Write,
            &mut self.pools,
            recorder,
        )?;
        if needs_texels && projected.is_some() {
            self.images
                .sample_texture_alias(texture.image, entry, &mut self.pools, recorder)?;
        }
        let shown = match (projected, usage) {
            (Some(base), ViewUsage::Storage(format)) => self
                .images
                .storage_view(&base, (texture, view), format, recorder)?
                .map(|shown| (shown.view, base.subresources(), shown.access)),
            (view, _) => view.map(|view| {
                let range = view.subresources();
                (view, range, None)
            }),
        };
        let access = shown.as_ref().and_then(|(_, _, access)| *access);
        let view = shown.map(|(view, range, _)| (recorder.add_view(&view), range));
        let sampler = match (usage, view) {
            (ViewUsage::Sampled, Some((_, range))) if self.forced_anisotropy.is_some() => {
                sampler_variant(texture, shape, range)
            }
            _ => SamplerVariant::Own,
        };
        registered.resolved.insert_view(ResolvedView {
            usage,
            shape,
            view,
            access,
            sampler,
        });
        Ok(view.map(|(view, range)| DescriptorView {
            view,
            image: texture.image,
            range,
            access,
            sampler,
        }))
    }
    /// The `variant` host sampler of the sampler registered at `slot` of sampler pool `pool`:
    /// the one resolved for the registration, or a new one; none for an unregistered slot.
    pub(super) fn registered_sampler(
        &mut self,
        pool: u32,
        slot: u32,
        variant: SamplerVariant,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<SamplerIndex>, HostDriverError> {
        let Some(registered) = self.descriptors.sampler_mut(pool, slot) else {
            return Ok(None);
        };
        if let Some(sampler) = registered.resolved[variant as usize] {
            return Ok(Some(sampler));
        }
        let state = registered.state;
        let sampler = self.sampler(&state, variant, context)?;
        if let Some(registered) = self.descriptors.sampler_mut(pool, slot) {
            registered.resolved[variant as usize] = Some(sampler);
        }
        Ok(Some(sampler))
    }
    /// The `variant` host sampler of `state`. The forced variant of a sampler that does not take
    /// the Texture filtering level, or already has it, is its own sampler.
    fn sampler(
        &mut self,
        state: &SamplerState,
        variant: SamplerVariant,
        context: &mut HostDriverContext<'_>,
    ) -> Result<SamplerIndex, HostDriverError> {
        if let Some(&sampler) = self.samplers.get(&(state.0, variant)) {
            return Ok(sampler);
        }
        let bias_limit = context.gal().device().limits().max_sampler_lod_bias;
        let sampler = match (variant, self.forced_anisotropy) {
            (SamplerVariant::Forced, Some(level)) => {
                let forced = sampler_info(state, bias_limit, Some(level))?;
                if forced.anisotropy == sampler_info(state, bias_limit, None)?.anisotropy {
                    self.sampler(state, SamplerVariant::Own, context)?
                } else {
                    self.recorder().create_sampler(&forced)?
                }
            }
            (SamplerVariant::Forced, None) => self.sampler(state, SamplerVariant::Own, context)?,
            (SamplerVariant::Own, _) => {
                let info = sampler_info(state, bias_limit, None)?;
                self.recorder().create_sampler(&info)?
            }
        };
        self.samplers.insert((state.0, variant), sampler);
        Ok(sampler)
    }
    pub(crate) fn sample_image_alias(
        &mut self,
        image: u32,
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        self.images.sample_texture_alias(
            image,
            entry,
            &mut self.pools,
            self.recorder.as_mut().unwrap(),
        )
    }
    /// Loads the texels `image` still lacks and a write of `region` leaves as they are.
    pub(crate) fn load_before_write(
        &mut self,
        image: u32,
        region: &WrittenRegion,
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.images
            .load_before_write(image, region, entry, &mut self.pools, recorder)
    }
    /// Resolves an attachment view without consuming pending image writes.
    pub(crate) fn attachment_view(
        &mut self,
        texture: &texture::Texture,
        view: &View,
        entry: &'static str,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        let (host, _) = self.images.view(
            (texture, view),
            Reach::Listed,
            entry,
            &mut self.pools,
            recorder,
        )?;
        Ok(host)
    }

    /// The view of `view` of `texture`, used as `access`; `entry` names the request in a fault.
    pub(crate) fn image_view(
        &mut self,
        texture: &texture::Texture,
        view: &View,
        access: Access,
        entry: &'static str,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        self.image_region_view(texture, view, access, (None, None), entry)
    }
    /// The view of `view` of `texture`. A write replaces every texel of its rectangle and depth
    /// slices, as `WrittenRegion::replaced` takes them.
    pub(crate) fn image_region_view(
        &mut self,
        texture: &texture::Texture,
        view: &View,
        access: Access,
        (rectangle, slices): (Option<[u32; 4]>, Option<Range<u32>>),
        entry: &'static str,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let reach = match access {
            Access::Read => Reach::Used,
            Access::Written => Reach::Write,
        };
        let (host, storage) =
            self.images
                .view((texture, view), reach, entry, &mut self.pools, recorder)?;
        if access == Access::Written {
            self.images.prepare_implicit_write(
                texture.image,
                Some((host.subresources(), rectangle)),
                recorder,
            )?;
            self.images.texels_written(texture, recorder)?;
            let region = WrittenRegion::replaced(&host, rectangle, slices);
            self.mark_texture_written(texture.image, storage, region)?;
        }
        Ok(host)
    }
    pub(crate) fn transfer_astc_buffer(
        &mut self,
        surface: (u32, Option<jinnxd_gpu::PoolAddress>),
        layers: vk::ImageSubresourceRange,
        region: [u32; 4],
        buffer: (TransferBytes, [u32; 2]),
        direction: BufferImageDirection,
    ) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active transfer");
        self.images
            .transfer_astc_buffer(surface, layers, region, buffer, direction, recorder)
    }
    /// Discards a texture copy into holes of a virtual image: the depth
    /// `slices` of a 3D texture the copy names, or every slice.
    pub(crate) fn discard_unmapped_copy(
        &mut self,
        image: u32,
        view: &ImageView,
        (rect, slices): ([u32; 4], Option<std::ops::Range<u32>>),
    ) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active recorder");
        let selection = (view.subresources(), rect, slices);
        self.images
            .discard_unmapped_copy(image, selection, recorder)
    }

    /// The target surface of `block` of `texture`, used as `access`; `entry` names the request
    /// in a fault. Rendering to it writes the texture.
    pub(crate) fn block_target_view(
        &mut self,
        (texture, block): (&texture::Texture, BlockView),
        access: Access,
        entry: &'static str,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let reach = match access {
            Access::Read => Reach::Listed,
            Access::Written => Reach::Blocks,
        };
        let (target, storage) = self.images.block_target_view(
            (texture, block),
            reach,
            entry,
            &mut self.pools,
            recorder,
        )?;
        if access == Access::Written {
            let region = self.images.block_target_region(texture, block);
            self.mark_texture_written(texture.image, storage, region)?;
            self.block_target_rendered(texture, block)?;
        }
        Ok(target)
    }
    /// Rendering writes the target surface of `block` of `texture`, whose write is registered.
    pub(crate) fn block_target_rendered(
        &mut self,
        texture: &texture::Texture,
        block: BlockView,
    ) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.images.block_target_rendered(texture, block, recorder)
    }
    pub(crate) fn copy_compressed_layers(
        &mut self,
        source: (&texture::Texture, &texture::View, [u32; 2]),
        destination: (&texture::Texture, &texture::View, [u32; 2]),
        extent: [u32; 2],
        entry: &'static str,
    ) -> Result<bool, HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        let Some((span, region)) = self.images.copy_compressed_layers(
            source,
            destination,
            extent,
            entry,
            &mut self.pools,
            recorder,
        )?
        else {
            return Ok(false);
        };
        // Registered after the copy: ordering the source's blocks can end the epoch, and the save
        // reads the block tiles the copy makes. A save that runs before the copy is registered
        // counts the copy's epoch as saved only when that epoch ends with no later command.
        // `copy_compressed_layers` loaded the CPU's writes before the copy. One since then loads
        // when its mark is handled, as a load here would write over the copy.
        let _later = self.register_texture_write(destination.0.image, span, region)?;
        Ok(true)
    }
    pub(super) fn mark_shader_image_writes(
        &mut self,
        scratch: &mut Scratch,
    ) -> Result<(), HostDriverError> {
        // Several bindings or elements may write one surface's subresources; each is marked once.
        let writes = &mut scratch.image_writes.surfaces;
        writes.sort_unstable_by_key(|(surface, _, range)| (*surface, subresource_key(range)));
        writes.dedup_by_key(|(surface, _, range)| (*surface, subresource_key(range)));
        for (surface, storage, range) in writes.drain(..) {
            self.mark_texture_written(surface, storage, WrittenRegion::stored(range))?;
        }
        Ok(())
    }

    /// Copies the access images the shaders of the draw recorded last stored to into their
    /// surfaces.
    pub(super) fn store_access_images(&mut self, scratch: &Scratch) {
        let recorder = self.recorder.as_mut().expect("an active executor");
        for used in &scratch.image_writes.access_images {
            if used.store.is_some() {
                self.images.store_access_image(used.image, recorder);
            }
        }
    }

    pub(super) fn finish_shader_buffer_writes(
        &mut self,
        scratch: &mut Scratch,
    ) -> Result<(), HostDriverError> {
        // Several bindings or elements may write one span; each is finished once.
        let writes = &mut scratch.buffer_writes;
        writes.sort_unstable_by_key(|span| (span.start, span.size, span.id));
        writes.dedup();
        for span in scratch.buffer_writes.drain(..) {
            self.buffer_storage_written(span, BIND_STORAGE)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_attachment_write(
        &mut self,
        texture: &texture::Texture,
        view: &ImageView,
        block: Option<BlockView>,
        reach: Reach,
        entry: &'static str,
    ) -> Result<Range<u64>, HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        if let Some(block) = block {
            let (_, storage) = self.images.block_target_view(
                (texture, block),
                reach,
                entry,
                &mut self.pools,
                recorder,
            )?;
            return Ok(storage);
        }
        let (_, storage) =
            self.images
                .prepared(texture, reach, entry, &mut self.pools, recorder)?;
        self.images.prepare_implicit_write(
            texture.image,
            Some((view.subresources(), None)),
            recorder,
        )?;
        self.images.texels_written(texture, recorder)?;
        Ok(storage)
    }

    /// Registers a write of `region` of `image`, whose texels lie in `storage`, before the
    /// command that makes it is recorded. The CPU's writes the image lacks load first.
    pub(crate) fn mark_texture_written(
        &mut self,
        image: u32,
        storage: std::ops::Range<u64>,
        region: WrittenRegion,
    ) -> Result<(), HostDriverError> {
        let lacking = self.register_texture_write(image, storage, region)?;
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.images.load_cpu_writes(&lacking, recorder)
    }
    fn register_texture_write(
        &mut self,
        image: u32,
        storage: std::ops::Range<u64>,
        region: WrittenRegion,
    ) -> Result<CpuWrites, HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        let lacking = self
            .images
            .written(image, region, &mut self.pools, recorder)?;
        // The texels are ahead of storage: a virtual range over it saves them first.
        self.pools.attend_virtual_views(storage.clone());
        self.gpu_writes(storage.start, storage.end - storage.start)?;
        Ok(lacking)
    }
    /// Where rendering to the bound targets ends: copies the block targets rendering wrote into
    /// their compressed textures.
    pub(crate) fn copy_out_block_targets(&mut self) -> Result<(), HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.images.copy_out_block_targets(recorder)
    }
    /// Records an event release, which writes `value` into the event's `word`.
    pub(crate) fn release_event(&mut self, word: &DriverRange, value: u32) {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.images.release_event(word, value, recorder);
    }
    /// Puts earlier rendered texels in pool storage before a buffer transfer reads or writes
    /// the same bytes. A write is followed by `storage_written`.
    pub(crate) fn save_rendered_storage(
        &mut self,
        (address, size): (u64, u64),
    ) -> Result<(), HostDriverError> {
        self.images.unsaved_under(
            (address, address + size),
            &mut self.pools,
            self.recorder.as_mut().expect("an active executor"),
        )
    }
    /// Stores all outgoing texels before any surface loads its incoming physical pages.
    pub(crate) fn reback(&mut self, changes: &[Rebacking]) -> Result<(), HostDriverError> {
        self.store_remapped_surfaces(changes)?;
        let mut descriptors_changed = false;
        for change in changes {
            if change.backing == Backing::Paged {
                let recorder = self
                    .recorder
                    .as_mut()
                    .expect("the executor starts before drawing");
                self.images.map_pages(change, &mut self.pools, recorder)?;
                continue;
            }
            let named = self.images.reback(change)?;
            descriptors_changed |= !named.is_empty();
            for &(pool, slot) in named {
                self.pool_arrays.texture_changed(pool, slot);
                self.descriptors.drop_resolution(pool, slot);
            }
        }
        if descriptors_changed {
            self.textures_changed();
            self.release_dropped();
        }
        Ok(())
    }
    fn store_remapped_surfaces(&mut self, changes: &[Rebacking]) -> Result<(), HostDriverError> {
        let mut flushed = false;
        let mut whole_surfaces = false;
        self.images.store_outgoing_pages(
            changes,
            &mut self.pools,
            self.recorder.as_mut().expect("an active executor"),
        )?;
        for change in changes {
            let paged = change.backing == Backing::Paged;
            if paged || !self.images.needs_store(change.id) {
                continue;
            }
            if !flushed {
                self.copy_out_block_targets()?;
                self.commit_updates()?;
                flushed = true;
            }
            let recorder = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            whole_surfaces = true;
            self.images.prepare_remap_store(change.id, recorder)?;
        }
        if whole_surfaces {
            let recorder = self.recorder();
            let epoch = recorder.hand_over_signalled()?;
            recorder.parts().wait(epoch)?;
            for change in changes {
                // Pitch-linear copies just finished. Other dirty surfaces still need readback.
                if change.backing != Backing::Paged && self.images.needs_store(change.id) {
                    self.images.store_before_remap(change.id)?;
                }
            }
        }
        Ok(())
    }
    /// Counts what address stores retired by completion `retired` wrote as GPU-written and
    /// refreshes the surfaces over it. Their loads begin first, so that no save writes texels
    /// older than the stores as newer ones.
    pub(crate) fn retire_address_writes(&mut self, retired: u64) -> Result<(), HostDriverError> {
        let mut pages = std::mem::take(&mut self.address_writes);
        let epoch = self.pools.take_address_writes(retired, &mut pages)?;
        pages.sort_unstable();
        pages.dedup();
        let result = match epoch {
            Some(epoch) if !pages.is_empty() => self.follow_address_writes(&pages, epoch),
            _ => Ok(()),
        };
        pages.clear();
        self.address_writes = pages;
        result
    }

    /// `retire_address_writes` for the ascending `pages`, written by `epoch`.
    fn follow_address_writes(&mut self, pages: &[u64], epoch: u64) -> Result<(), HostDriverError> {
        self.programs.note_memory_change();
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let runs = pages.chunk_by(|left, right| *left + PAGE_SIZE == *right);
        let loads = runs
            .map(|run| {
                let written = run[0]..run[run.len() - 1] + PAGE_SIZE;
                self.pools.address_storage_written(&written);
                self.images.begin_storage_loads(written, recorder)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.pools.publish_address_writes(pages, epoch)?;
        for loads in loads {
            self.images
                .load_storage(loads, (&mut self.pools, ADDRESS_STORES), recorder)?;
        }
        Ok(())
    }

    /// Refreshes the surfaces backed by pool bytes the GPU just wrote.
    pub(crate) fn storage_written(
        &mut self,
        (address, size): (u64, u64),
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        self.programs.note_memory_change();
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let written = address..address + size;
        let loads = self.images.begin_storage_loads(written, recorder)?;
        self.images
            .load_storage(loads, (&mut self.pools, entry), recorder)
    }

    /// The pool buffer range over `span`, an address and size, starting at the address aligned
    /// down to `alignment`; `entry` names the request in a fault.
    pub(crate) fn buffer_range(
        &mut self,
        span: (u64, u64),
        alignment: u64,
        access: Access,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        let start = span.0 & !(alignment - 1);
        let aligned = (start, span.1 + (span.0 - start));
        if let Some(range) =
            self.segment_buffer_range(aligned, Containment::Whole, access.into(), entry, context)?
        {
            return Ok(range);
        }
        let span = self.pools.resolve_range(span, alignment, entry)?;
        match access {
            Access::Read => self.place_draw_buffer(span, entry, context),
            Access::Written => self.place_buffer(span, access.into(), entry, context),
        }
    }

    pub(super) fn place_draw_buffer(
        &mut self,
        span: PoolSpan,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if span.is_composite() {
            self.save_buffer_storage(span)?;
            self.read_buffer_storage(span);
        }
        self.place_buffer(span, RangeAccess::Read, entry, context)
    }

    pub(crate) fn place_buffer(
        &mut self,
        span: PoolSpan,
        access: RangeAccess,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if access.is_written() {
            self.programs.note_memory_change();
            self.note_buffer_write(span)?;
        }
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.pools
            .place_range(span, access, entry, recorder, context)
    }

    /// Reports count as pool writes, while render conditions track them apart from other writes.
    pub(crate) fn report_range(
        &mut self,
        span: PoolSpan,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        self.programs.note_memory_change();
        if span.is_composite() {
            self.note_buffer_write(span)?;
        }
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.pools.place_range(
            span,
            RangeAccess::Written(Reported::Whole),
            entry,
            recorder,
            context,
        )
    }

    /// The pool buffer range of the storage buffer over `span` at `place` of NVN stage `nvn`'s
    /// storage buffers, kept at `cache` for the pool generation; none for an address no pool
    /// holds. A written range has the texels under it saved (`save_under_storage_write`).
    fn storage_range(
        &mut self,
        place: (usize, usize),
        (span, cache): ((u64, u64), Option<usize>),
        access: Access,
        buffer_writes: &mut Vec<PoolSpan>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<StorageRange>, HostDriverError> {
        let generation = self.pools.generation();
        let prefix = span.0 % self.storage_alignment;
        let written = |span: PoolSpan| {
            let span = span.suffix(prefix);
            (span, WrittenBytes::Bound(span.start, span.size))
        };
        if let Some((recorded, placed)) = cache.and_then(|i| self.queue.compute_storage[i])
            && recorded == generation
        {
            if placed.span.is_composite() {
                // Placing the kept view again orders the access against each mapped run.
                let range = self.place_storage(placed.span, prefix, access.into(), context)?;
                return Ok(Some(StorageRange { range, ..placed }));
            }
            if access == Access::Written {
                self.save_under_storage_write(place, written(placed.span), buffer_writes)?;
            }
            let recorder = self
                .recorder
                .as_mut()
                .expect("the executor starts before drawing");
            self.pools
                .access_storage(placed.span.storage(), access.into(), recorder)?;
            return Ok(Some(placed));
        }
        let Some(span) = self
            .pools
            .resolve_bound(span, self.storage_alignment, BIND_STORAGE)
        else {
            return Ok(None);
        };
        if access == Access::Written {
            self.save_under_storage_write(place, written(span), buffer_writes)?;
        }
        let range = self.place_storage(span, prefix, access.into(), context)?;
        let placed = StorageRange { span, range };
        if let Some(i) = cache {
            self.queue.compute_storage[i] = Some((self.pools.generation(), placed));
        }
        Ok(Some(placed))
    }

    fn place_storage(
        &mut self,
        span: PoolSpan,
        prefix: u64,
        access: RangeAccess,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if span.is_composite() {
            self.save_buffer_storage(span)?;
            self.read_buffer_storage(span);
        }
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.pools
            .place_storage_range(span, prefix, access, BIND_STORAGE, recorder, context)
    }
    /// Writes `bytes` at `address` in command order; completion `completion` is the first
    /// whose sync point follows the write. The bytes reach pool storage at the next commit
    /// (`HostPools::update_uniform`); draws before it read them from versions.
    pub(crate) fn update_uniform(
        &mut self,
        address: u64,
        bytes: &[u8],
        completion: u64,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let span = self
            .pools
            .uniform_update_span(address, bytes.len() as u64, entry)?;
        if span.is_composite() {
            self.note_buffer_write(span)?;
            self.save_buffer_storage(span)?;
            self.pools.update_uniform(
                span,
                bytes,
                completion,
                entry,
                self.recorder.as_mut().expect("an active executor"),
                context,
            )?;
            // A composite span's runs can lie under any binding.
            self.blocks.mark_every(Dirty::ALL);
            return self.buffer_storage_written(span, entry);
        }
        let (address, size) = span.storage();
        let updates = self.pools.updates();
        self.operand_writes.written(address, size);
        self.writes_condition(address, size);
        let native_image = self.images.has_native_storage(address, size);
        if native_image {
            self.save_rendered_storage((address, size))?;
        }
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.pools
            .update_uniform(span, bytes, completion, entry, recorder, context)?;
        self.uniform_updated(updates);
        if native_image {
            self.storage_written((address, size), entry)?;
        }
        Ok(())
    }
    /// Marks the bank and storage words that read bytes of an update after the first `updates`,
    /// and the textures whose handles a marked bank holds.
    fn uniform_updated(&mut self, updates: u64) {
        for nvn in 0..STAGES {
            for binding in 0..UNIFORM_BINDINGS {
                if let Some(slot) = self.constant_slots.uniform_slot(binding)
                    && self.queue.uniform_ranges[nvn][binding]
                        .is_some_and(|resolved| resolved.updated_since(&self.pools, updates))
                {
                    self.blocks.bank_changed(nvn, slot);
                }
            }
            if self.constant_ranges[nvn]
                .is_some_and(|(_, resolved)| resolved.updated_since(&self.pools, updates))
            {
                self.blocks
                    .bank_changed(nvn, jinnxd_shader::COMPILER_CONSTANT_BANK as usize);
            }
            let shadow = &mut self.blocks.stages[nvn];
            if shadow
                .storage_reads
                .iter()
                .any(|&(start, size)| self.pools.updated_since(&(start..start + size), updates))
            {
                shadow.mark(Dirty::part(Dirty::STORAGE));
            }
        }
    }
    /// Writes the waiting uniform updates to pool storage in command order, before the caller
    /// ends the epoch, parks a queue or adds a pool.
    pub(crate) fn commit_updates(&mut self) -> Result<(), HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.pools.commit_updates(recorder)
    }
    /// The range of a storage buffer that is unbound or in no pool: zeros for one the program
    /// only reads. One it writes has a buffer of its own, which keeps the stores out of the zeros
    /// that other bindings read.
    fn absent_storage(
        &mut self,
        access: Access,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if access == Access::Read {
            return self.zero_buffer(context);
        }
        if let Some((_, range)) = &self.discards {
            return Ok(*range);
        }
        let (buffer, range) = self.create_zeros(context)?;
        self.discards = Some((buffer, range));
        Ok(range)
    }
    /// Names a bound buffer outside every pool in a warning, once, for the first
    /// `UNHELD_WARNINGS` of them.
    #[cold]
    fn warn_unheld(&mut self, stage: usize, binding: BufferBinding, (address, size): (u64, u64)) {
        let bound = BoundBuffer {
            stage,
            binding,
            address,
            size,
        };
        if self.unheld_warnings.len() == UNHELD_WARNINGS || !self.unheld_warnings.insert(bound) {
            return;
        }
        let last = match self.unheld_warnings.len() {
            UNHELD_WARNINGS => "; later ones are not named",
            _ => "",
        };
        log::warn!(target: "Nvn", "{binding:?} of stage {stage} is bound to {size:#x} bytes at {address:#x}, outside every memory pool{last}");
    }
    /// A buffer of zeros for unbound resources and disabled vertex attributes. A bank word
    /// names its first byte, which the buffer's allocation aligns to `BANK_ALIGNMENT`.
    pub(super) fn zero_buffer(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if let Some((_, range)) = &self.zeros {
            return Ok(*range);
        }
        let (buffer, range) = self.create_zeros(context)?;
        self.zeros = Some((buffer, range));
        Ok(range)
    }
    /// A new buffer of `ZERO_BYTES` zeros.
    fn create_zeros(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(OwnedBuffer, DriverRange), HostDriverError> {
        let buffer = context
            .gal()
            .create_owned_buffer(ZERO_BYTES as i32, BufferAccess::DEFAULT)?;
        let range = DriverRange {
            buffer: self.recorder().add_buffer(*buffer)?,
            offset: 0,
            size: ZERO_BYTES as u64,
        };
        self.recorder().write_buffer(&range, &[0u8; ZERO_BYTES])?;
        Ok((buffer, range))
    }
}

/// Checks a newly translated stage's resource accesses against the recorder and device.
pub(super) fn supported_metadata(
    program: &LinkedProgram,
    stage: Stage,
    metadata: &jinnxd_shader::spirv::ShaderMetadata,
    device: &Device,
) -> Result<(), HostDriverError> {
    let features = device.enabled_features();
    if metadata.global_addresses == GlobalAddressUse::Write {
        let missing = match stage {
            Stage::Vertex
            | Stage::TessellationControl
            | Stage::TessellationEvaluation
            | Stage::Geometry
                if !features.vertex_pipeline_stores_and_atomics =>
            {
                Some("vertexPipelineStoresAndAtomics")
            }
            Stage::Fragment if !features.fragment_stores_and_atomics => {
                Some("fragmentStoresAndAtomics")
            }
            _ => None,
        };
        if let Some(feature) = missing {
            return Err(unsupported(
                "nvnCommandBufferBindProgram",
                format!("writes through global memory addresses without {feature}"),
            ));
        }
    }
    if !metadata.generated_resources.is_empty() {
        return Err(unsupported(
            "nvnCommandBufferBindProgram",
            "programs that use stages run as compute",
        ));
    }
    if !metadata.images.is_empty() {
        let prepared = program
            .metadata()
            .texture_bindings(stage)
            .ok_or_else(|| unsupported(BIND_IMAGE, "an undeclared storage image"))?;
        // Each storage image's format must convert; the conversion itself is used at bind.
        for image in &prepared[metadata.textures.len()..] {
            image.image_format()?;
        }
    }
    Ok(())
}
/// What translation reads of a texture: its dimension, whether it has layers or samples, whether
/// its sampler compares depth, and whether it takes normalized coordinates. An empty pool slot
/// reads as a two-dimensional texture.
pub(super) fn texture_state_of(
    texture: Option<(texture::Texture, View)>,
    shadow: bool,
) -> TextureState {
    let format =
        texture.and_then(|(texture, view)| crate::formats::vulkan(view.format_of(&texture)));
    let target = texture.map_or(1, |(texture, view)| view.target_of(&texture));
    let (dimension, array) = match target {
        0 => (Dim::Dim1D, false),
        2 => (Dim::Dim3D, false),
        3 => (Dim::Dim1D, true),
        4 | 6 => (Dim::Dim2D, true),
        5 => (Dim::Dim2D, false),
        8 => (Dim::DimCube, false),
        9 => (Dim::DimCube, true),
        texture::TARGET_BUFFER => (Dim::DimBuffer, false),
        _ => (Dim::Dim2D, false),
    };
    TextureState {
        dimension,
        array,
        multisample: matches!(target, 5 | 6),
        shadow,
        format: jinnxd_gpu::shader_capture::shader_image_format(format),
        // `NVN_TEXTURE_TARGET_RECTANGLE` takes texel coordinates.
        normalized_coordinates: target != 7,
    }
}
fn binding(binding: jinnxd_shader::Binding, value: DriverBinding) -> DriverDescriptor {
    DriverDescriptor {
        set: binding.set,
        binding: binding.binding,
        value,
    }
}
/// A word of a sampler's state, by its builder offset.
fn sampler_field(state: &SamplerState, offset: u32) -> u32 {
    word(&state.0, (offset - crate::sampler::STATE) as usize)
}
/// A bit field of a sampler's state.
fn sampler_bits(state: &SamplerState, bits: crate::fields::Bits) -> u32 {
    bits.of(sampler_field(state, bits.offset))
}
/// The host sampler of `state`; the level-of-detail bias is clamped to the host's
/// `bias_limit`, past which every bias selects the same levels of the textures games sample.
/// A sampler that minifies linearly with mipmapping takes `forced_anisotropy` in place of its own
/// level, as on the emulated GPU; which textures sample with that variant follows
/// `jinnxd_shader::anisotropy`.
fn sampler_info(
    state: &SamplerState,
    bias_limit: f32,
    forced_anisotropy: Option<f32>,
) -> Result<SamplerInfo, HostDriverError> {
    use crate::sampler::*;
    let field = |bits| sampler_bits(state, bits);
    let float = |offset: u32| f32::from_bits(sampler_field(state, offset));
    // A level-of-detail clamp or bias that is not a number is taken as zero: a host sampler
    // accepts none, and what the console does with one is unread.
    let lod_value = |offset| {
        let value = float(offset);
        if value.is_nan() { 0.0 } else { value }
    };
    let wraps = WRAP.map(field);
    if float(LOD_SNAP) != 0.0 {
        return Err(unsupported(
            "nvnSamplerBuilderSetLodSnap",
            "level of detail snapping",
        ));
    }
    const ENTRY: &str = "nvnSamplerPoolRegisterSampler";
    let minify = field(MIN_FILTER);
    // MIRROR_CLAMP uses edge clamping after mirroring once. It requires samplerMirrorClampToEdge.
    let wrap = |mode: u32| {
        known(
            match mode {
                0 | 7 => Some(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                1 => Some(vk::SamplerAddressMode::REPEAT),
                2 | 3 => Some(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE),
                MIRROR_CLAMP_TO_BORDER | 5 => Some(vk::SamplerAddressMode::CLAMP_TO_BORDER),
                6 => Some(vk::SamplerAddressMode::MIRRORED_REPEAT),
                _ => None,
            },
            ENTRY,
            "wrap mode",
            mode,
        )
    };
    let [wrap_s, wrap_t, wrap_r] = wraps;
    let address = [wrap(wrap_s)?, wrap(wrap_t)?, wrap(wrap_r)?];
    let compare_function = field(COMPARE_FUNCTION);
    let compare = match field(COMPARE_MODE) {
        0 => None,
        _ => Some(known(
            compare(compare_function),
            ENTRY,
            "compare function",
            compare_function,
        )?),
    };
    if field(MAG_FILTER) > 1 || minify > 5 || field(REDUCTION) > 2 {
        return Err(unsupported(
            ENTRY,
            format!(
                "filters {minify}, {} or reduction mode {}",
                field(MAG_FILTER),
                field(REDUCTION)
            ),
        ));
    }
    let mipmapped = minify > 1;
    // Without mipmapping the base level is sampled even with a nonzero LOD clamp.
    let lod = if mipmapped {
        // The hardware clamp has twelve bits, eight of them fractional. Native samplers
        // require the upper bound to be at least the lower bound.
        const MAX_LOD: f32 = 4095.0 / 256.0;
        let min = lod_value(LOD_MIN).clamp(0.0, MAX_LOD);
        let max = lod_value(LOD_MAX).clamp(min, MAX_LOD);
        [min, max]
    } else {
        [0.0, 0.25]
    };
    let border = if address.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER) {
        border_color(std::array::from_fn(|channel| {
            float(BORDER + channel as u32 * 4)
        }))
    } else {
        SamplerInfo::default().border
    };
    let min = match minify {
        1 | 3 | 5 => vk::Filter::LINEAR,
        _ => vk::Filter::NEAREST,
    };
    let forced = forced_anisotropy.filter(|_| min == vk::Filter::LINEAR && mipmapped);
    // A level that is not above one, or not a number, is no anisotropy.
    let requested = float(MAX_ANISOTROPY);
    let anisotropy = match forced {
        Some(level) => (level > 1.0).then_some(level),
        None => (requested > 1.0).then_some(requested.min(16.0)),
    };
    Ok(SamplerInfo {
        mag: match field(MAG_FILTER) {
            1 => vk::Filter::LINEAR,
            _ => vk::Filter::NEAREST,
        },
        min,
        mipmap: match minify {
            4 | 5 => vk::SamplerMipmapMode::LINEAR,
            _ => vk::SamplerMipmapMode::NEAREST,
        },
        address,
        lod_bias: lod_value(LOD_BIAS).clamp(-bias_limit, bias_limit),
        lod,
        anisotropy,
        compare,
        border,
        reduction: match field(REDUCTION) {
            1 => vk::SamplerReductionMode::MIN,
            2 => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        },
        ..SamplerInfo::default()
    })
}
/// The sampler variant that a combined binding of `texture`, seen through `range` with shader
/// dimensions `shape`, takes while a level is forced: the forced one where the texture takes it,
/// as translated programs decide for the textures they index.
fn sampler_variant(
    texture: &texture::Texture,
    shape: Option<TextureShape>,
    range: vk::ImageSubresourceRange,
) -> SamplerVariant {
    use jinnxd_shader::anisotropy::{shape_takes_forced_anisotropy, takes_forced_anisotropy};
    let base = |size: u32| size.checked_shr(range.base_mip_level).unwrap_or(0).max(1);
    let takes = shape.is_some_and(shape_takes_forced_anisotropy)
        && takes_forced_anisotropy(
            base(texture.description.width),
            base(texture.description.height),
            range.level_count,
        );
    if takes {
        SamplerVariant::Forced
    } else {
        SamplerVariant::Own
    }
}
/// A border color as one of the predefined colors where it is one, which every format takes.
fn border_color(color: [f32; 4]) -> SamplerBorderColor {
    match color {
        [0.0, 0.0, 0.0, 0.0] => {
            SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
        }
        [0.0, 0.0, 0.0, 1.0] => SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_BLACK),
        [1.0, 1.0, 1.0, 1.0] => SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_WHITE),
        color => SamplerBorderColor::CustomRgba(color),
    }
}
