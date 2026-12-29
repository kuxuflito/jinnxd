//! Guest 3D method execution on the live registers, completing each method
//! before the next runs.
use crate::threed_registers::{FIRST_INSTANCE, VERTEX_OFFSET};
use crate::{
    CommandWords, RegisterError, RegisterState, RegisterWrite, threed_callbacks::WriteCallback,
};
use ash::vk;
use std::{cell::Cell, fmt};

#[derive(Debug)]
pub enum ThreedError {
    Register(RegisterError),
    Backend(Box<dyn std::error::Error + Send + Sync>),
    Invalid(&'static str),
}
impl fmt::Display for ThreedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Register(e) => e.fmt(f),
            Self::Backend(e) => e.fmt(f),
            Self::Invalid(e) => f.write_str(e),
        }
    }
}
impl std::error::Error for ThreedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Register(error) => Some(error),
            Self::Backend(error) => Some(error.as_ref()),
            Self::Invalid(_) => None,
        }
    }
}
/// A register write callback with the written register and value, run
/// after the register is set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Callback {
    kind: WriteCallback,
    groups: u32,
    offset: u32,
    value: u32,
}
/// A GPU address access failure with the engine operation that issued it,
/// so a fatal channel error identifies the failing operation.
#[derive(Debug)]
pub struct GpuAccessError {
    pub operation: &'static str,
    pub error: crate::MapError,
}
impl fmt::Display for GpuAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.operation, self.error)
    }
}
impl std::error::Error for GpuAccessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}
impl ThreedError {
    /// Wraps a GPU address-space failure of `operation`.
    pub(crate) fn gpu_access(operation: &'static str) -> impl FnOnce(crate::MapError) -> Self {
        move |error| Self::backend(GpuAccessError { operation, error })
    }
}
impl From<RegisterError> for ThreedError {
    fn from(e: RegisterError) -> Self {
        Self::Register(e)
    }
}
impl From<crate::MacroError> for ThreedError {
    fn from(error: crate::MacroError) -> Self {
        Self::backend(error)
    }
}
impl From<jinnxd_vulkan::Error> for ThreedError {
    fn from(error: jinnxd_vulkan::Error) -> Self {
        Self::backend(error)
    }
}
pub type UniformBinding = crate::BufferAddress;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferDrawState {
    pub indexed: bool,
    pub indirect: bool,
    pub uses_engine_state: bool,
    pub has_inline_indices: bool,
    pub first_index: u32,
    pub index_count: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShaderStamp {
    pub(crate) code: u64,
    pub(crate) graphics: u64,
    pub(crate) pool: u64,
    /// Uniform buffer binding generation, independent of shader specialization
    /// generations. Each accepted bind advances it.
    pub(crate) uniform_bindings: u64,
}
impl ShaderStamp {
    fn mark(&mut self, groups: u32) {
        if groups & crate::threed_dirty::SHADER_CODE != 0 {
            self.code = self.code.wrapping_add(1);
        }
        if groups & crate::threed_dirty::SHADER_GRAPHICS != 0 {
            self.graphics = self.graphics.wrapping_add(1);
        }
        if groups & crate::threed_dirty::SHADER_POOL != 0 {
            self.pool = self.pool.wrapping_add(1);
        }
    }
}
/// Live registers and bindings borrowed for one 3D operation.
#[derive(Clone, Debug)]
pub struct ThreedSnapshot<'a> {
    /// The architecture whose 3D class wrote the registers.
    pub(crate) architecture: crate::GpuArchitecture,
    pub(crate) shader_stamp: ShaderStamp,
    /// Dirty render-state groups: writes set bits and updates clear them.
    pub(crate) render_state_dirty: &'a Cell<u16>,
    pub(crate) vertex_attribute_generation: u64,
    pub registers: &'a RegisterState,
    pub captured_uniforms: &'a [[Option<crate::CapturedUniform>; 18]; 5],
    pub indirect: Option<CapturedIndirect>,
    pub advanced_blend: Option<jinnxd_vulkan::graphics::AdvancedBlendState>,
    pub topology: vk::PrimitiveTopology,
    /// Guest primitive code retained for generated topology remapping.
    pub primitive: u32,
    pub constant_buffer_draw_parameters: bool,
    pub render_enabled: Option<bool>,
    /// Transform feedback writes remain observable after A-to-B-to-A changes.
    pub feedback_generation: u64,
    pub render_target_generation: u64,
    pub vertex_buffer_generation: u64,
    pub index_buffer_generation: u64,
    pub buffer_draw: BufferDrawState,
    /// The Switch 2 root tables, constant banks 24 to 31.
    pub root_tables: &'a crate::threed_root_tables::RootTables,
}
#[derive(Clone, Debug)]
pub struct CapturedIndirect {
    pub commands: crate::CapturedUniform,
    pub count: Option<crate::CapturedUniform>,
}
#[derive(Clone, Debug)]
pub enum GuestDraw {
    Direct {
        count: u32,
        instances: u32,
        first: u32,
        vertex_offset: i32,
        first_instance: u32,
        /// The guest instance ID of the first instance: nonzero when earlier
        /// host draws issued the start of a run of subsequent-instance
        /// `BEGIN`s. The guest's base instance stays `first_instance`.
        first_instance_id: u32,
        indexed: bool,
        inline_index_count: u32,
    },
    Indirect {
        address: u64,
        size: u64,
        count_address: Option<u64>,
        max_count: u32,
        stride: u32,
        indexed: bool,
        index_count: u32,
    },
}
/// A 3D operation borrowing the live registers.
#[derive(Clone, Debug)]
pub enum ThreedOperation<'a> {
    /// Update draw state and issue the draw.
    Draw {
        state: &'a ThreedSnapshot<'a>,
        draw: GuestDraw,
    },
    /// Update draw state before drawing immediately or deferring an instanced draw.
    UpdateState {
        state: &'a ThreedSnapshot<'a>,
        draw: GuestDraw,
    },
    /// Issue a draw whose state was prepared by `UpdateState`.
    DrawImpl {
        state: &'a ThreedSnapshot<'a>,
        draw: GuestDraw,
    },
    Clear {
        state: &'a ThreedSnapshot<'a>,
        argument: u32,
        layers: u32,
    },
    DrawTexture {
        state: &'a ThreedSnapshot<'a>,
    },
    UniformUpdate {
        address: u64,
        gpu_address: u64,
        words: &'a [u32],
    },
    Method {
        state: &'a ThreedSnapshot<'a>,
        offset: u32,
        value: u32,
    },
}
pub trait ThreedBackend {
    fn push_inline_indices(&mut self, _words: &[u32]) -> Result<(), ThreedError> {
        Ok(())
    }
    fn end_conditional(&mut self) {}
    /// Capture the CPU address when a uniform-update chunk begins.
    fn translate_uniform_update(&mut self, address: u64) -> Result<u64, ThreedError> {
        Ok(address)
    }
    fn execute(&mut self, operation: &ThreedOperation) -> Result<(), ThreedError>;
    /// Determine whether a draw is enabled and end conditional rendering when
    /// an instanced draw is pending or rendering is disabled.
    fn render_enable(
        &mut self,
        _state: &ThreedSnapshot,
        _pending: bool,
    ) -> Result<bool, ThreedError> {
        Ok(true)
    }
    fn capture_indirect(
        &mut self,
        _draw: &GuestDraw,
    ) -> Result<Option<CapturedIndirect>, ThreedError> {
        Ok(None)
    }
    fn last_draw_enabled(&self) -> bool {
        true
    }
    /// Captures the enabled uniform `binding` of a stage slot whose previous
    /// capture is `previous`, keeping that capture's buffer selection.
    fn capture_uniform(
        &mut self,
        _binding: UniformBinding,
        _previous: Option<&crate::CapturedUniform>,
    ) -> Result<Option<crate::CapturedUniform>, ThreedError> {
        Ok(None)
    }
    fn macro_buffer_modified(&mut self, _address: u64, _size: u64) -> Result<bool, ThreedError> {
        Err(ThreedError::Invalid(
            "macro native buffer query is unavailable",
        ))
    }
    fn macro_read_memory(&mut self, _address: u64) -> Result<u32, ThreedError> {
        Err(ThreedError::Invalid(
            "macro native memory access is unavailable",
        ))
    }
    /// Publish the topology of the guest primitive when it changes.
    fn update_topology(
        &mut self,
        _primitive: u32,
        _topology: vk::PrimitiveTopology,
    ) -> Result<(), ThreedError> {
        Ok(())
    }
    /// Whether the vertex stage selected by the last state update uses instance ID.
    fn uses_instance_id(&self) -> bool {
        false
    }
}

/// Maximum number of words buffered between uniform update submissions.
const UNIFORM_DATA_CACHE_SIZE: usize = 512;
/// Buffered consecutive uniform buffer updates.
#[derive(Clone)]
struct UniformUpdates {
    /// CPU address captured at the beginning of this batch.
    begin_cpu_address: u64,
    /// Next consecutive GPU address, or zero when nothing is buffered.
    follow_up_address: u64,
    /// Number of buffered words.
    index: usize,
    /// Uniform data awaiting submission.
    data: [u32; UNIFORM_DATA_CACHE_SIZE],
}
impl Default for UniformUpdates {
    fn default() -> Self {
        Self {
            begin_cpu_address: 0,
            follow_up_address: 0,
            index: 0,
            data: [0; UNIFORM_DATA_CACHE_SIZE],
        }
    }
}
#[derive(Clone)]
pub struct ThreedEngine {
    architecture: crate::GpuArchitecture,
    shader_stamp: ShaderStamp,
    /// Dirty render-state groups.
    render_state_dirty: Cell<u16>,
    vertex_attribute_generation: u64,
    registers: RegisterState,
    advanced_blend: crate::advanced_blend::AdvancedBlend,
    advanced_blend_state:
        std::cell::Cell<Option<Option<jinnxd_vulkan::graphics::AdvancedBlendState>>>,
    captured_uniforms: [[Option<crate::CapturedUniform>; 18]; 5],
    topology: vk::PrimitiveTopology,
    primitive: u32,
    feedback_generation: u64,
    render_target_generation: u64,
    vertex_buffer_generation: u64,
    index_buffer_generation: u64,
    buffer_draw: BufferDrawState,
    previous_end_buffers: Option<BufferDrawState>,
    indexed: bool,
    inline_index_count: u32,
    instance: u32,
    /// Instanced draw parameters retained after draw-state preparation.
    deferred: Option<GuestDraw>,
    uniform_updates: UniformUpdates,
    root_tables: crate::threed_root_tables::RootTables,
}
impl Default for ThreedEngine {
    fn default() -> Self {
        Self::new()
    }
}
impl ThreedEngine {
    pub fn new() -> Self {
        Self::with_registers(
            crate::threed_registers::reset(),
            crate::GpuArchitecture::Maxwell,
        )
    }
    /// A 3D engine of `architecture` with the registers its driver initializes.
    pub fn new_initialized(architecture: crate::GpuArchitecture) -> Self {
        Self::with_registers(crate::threed_registers::initialized(), architecture)
    }
    fn with_registers(registers: RegisterState, architecture: crate::GpuArchitecture) -> Self {
        Self {
            architecture,
            registers,
            shader_stamp: ShaderStamp::default(),
            render_state_dirty: Cell::new(0),
            vertex_attribute_generation: 0,
            advanced_blend: crate::advanced_blend::AdvancedBlend::default(),
            advanced_blend_state: Default::default(),
            captured_uniforms: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            primitive: 4,
            feedback_generation: 0,
            render_target_generation: 0,
            vertex_buffer_generation: 0,
            index_buffer_generation: 0,
            buffer_draw: BufferDrawState::default(),
            previous_end_buffers: None,
            indexed: false,
            inline_index_count: 0,
            instance: 0,
            deferred: None,
            uniform_updates: UniformUpdates::default(),
            root_tables: crate::threed_root_tables::RootTables::new(),
        }
    }
    pub fn registers(&self) -> &RegisterState {
        &self.registers
    }
    pub fn read(&self, offset: u32) -> Result<u32, ThreedError> {
        Ok(crate::threed_registers::read(&self.registers, offset)?)
    }
    pub fn set_shadow_control(&mut self, value: u32) {
        self.registers.set_shadow_control(value);
    }
    pub fn snapshot(&self) -> ThreedSnapshot<'_> {
        ThreedSnapshot {
            architecture: self.architecture,
            shader_stamp: self.shader_stamp,
            render_state_dirty: &self.render_state_dirty,
            vertex_attribute_generation: self.vertex_attribute_generation,
            registers: &self.registers,
            captured_uniforms: &self.captured_uniforms,
            indirect: None,
            advanced_blend: self.advanced_blend_state.get().unwrap_or_else(|| {
                let state = self
                    .advanced_blend
                    .state(&self.registers)
                    .expect("validated register offsets");
                self.advanced_blend_state.set(Some(state));
                state
            }),
            topology: self.topology,
            primitive: self.primitive,
            constant_buffer_draw_parameters: false,
            render_enabled: None,
            feedback_generation: self.feedback_generation,
            render_target_generation: self.render_target_generation,
            vertex_buffer_generation: self.vertex_buffer_generation,
            index_buffer_generation: self.index_buffer_generation,
            buffer_draw: self.buffer_draw,
            root_tables: &self.root_tables,
        }
    }
    /// Submit buffered uniform words to the backend.
    fn flush_uniform(&mut self, backend: &mut impl ThreedBackend) -> Result<(), ThreedError> {
        let updates = &mut self.uniform_updates;
        if updates.follow_up_address != 0 {
            let words = &updates.data[..updates.index];
            backend.execute(&ThreedOperation::UniformUpdate {
                address: updates.begin_cpu_address,
                gpu_address: updates
                    .follow_up_address
                    .wrapping_sub((words.len() * 4) as u64),
                words,
            })?;
            updates.follow_up_address = 0;
            updates.index = 0;
        }
        Ok(())
    }
    /// Issue the deferred instanced draw with the instances counted so far,
    /// the current one included.
    fn flush_deferred(&mut self, backend: &mut impl ThreedBackend) -> Result<(), ThreedError> {
        self.flush_deferred_to(self.instance.wrapping_add(1), backend)
    }
    /// Issue the deferred instanced draw's instances before guest instance
    /// `end`. The run's later instances start a new deferred draw at their
    /// own instance ID, so a flush inside a run draws every instance once.
    fn flush_deferred_to(
        &mut self,
        end: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let Some(mut draw) = self.deferred.take() else {
            return Ok(());
        };
        if let GuestDraw::Direct {
            instances,
            first_instance_id,
            count,
            inline_index_count,
            ..
        } = &mut draw
        {
            *instances = end.wrapping_sub(*first_instance_id);
            if *inline_index_count != 0 {
                *inline_index_count = inline_index_count
                    .checked_add(std::mem::take(&mut self.inline_index_count))
                    .ok_or_else(|| ThreedError::Invalid("inline index extent"))?;
                *count = *inline_index_count;
            }
        }
        let state = self.snapshot();
        backend.execute(&ThreedOperation::DrawImpl {
            state: &state,
            draw,
        })
    }
    fn restore_rejected_end_counts(&mut self) {
        if let Some(previous) = self.previous_end_buffers.take() {
            self.buffer_draw.first_index = previous.first_index;
            self.buffer_draw.index_count = previous.index_count;
            self.buffer_draw.first_vertex = previous.first_vertex;
            self.buffer_draw.vertex_count = previous.vertex_count;
        }
    }
    pub fn flush_uniform_updates(
        &mut self,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        self.flush_uniform(backend)
    }
    pub fn flush_deferred_draws(
        &mut self,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        self.flush_deferred(backend)
    }
    /// Issue deferred draws, then submit buffered uniform updates.
    pub fn flush(&mut self, backend: &mut impl ThreedBackend) -> Result<(), ThreedError> {
        self.flush_deferred(backend)?;
        self.flush_uniform(backend)
    }
    /// Check conditional rendering, prepare draw state once, then issue the
    /// draw or defer it when vertex inputs use instancing.
    fn draw_end(
        &mut self,
        draw: GuestDraw,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let mut state = self.snapshot();
        let enabled = backend.render_enable(&state, self.deferred.is_some())?;
        if !enabled || self.deferred.is_some() {
            drop(state);
            self.restore_rejected_end_counts();
            if let GuestDraw::Direct {
                inline_index_count, ..
            } = draw
            {
                debug_assert!(self.inline_index_count == 0);
                self.inline_index_count = inline_index_count;
            }
            if !enabled {
                // The disabled instance is not drawn.
                self.flush_deferred_to(self.instance, backend)?;
            }
            return Ok(());
        }
        state.render_enabled = Some(true);
        backend.execute(&ThreedOperation::UpdateState {
            state: &state,
            draw: draw.clone(),
        })?;
        let instanced = backend.uses_instance_id()
            || (0..16).any(|index| {
                state.registers.read(0x1c00 + index * 16).unwrap() & 0x1000 != 0
                    && state.registers.read(0x1880 + index * 4).unwrap() & 1 != 0
                    && state.registers.read(0x1c0c + index * 16).unwrap() != 0
            });
        if instanced {
            let mut draw = draw;
            if let GuestDraw::Direct {
                first_instance_id, ..
            } = &mut draw
            {
                *first_instance_id = self.instance;
            }
            self.deferred = Some(draw);
        } else {
            backend.execute(&ThreedOperation::DrawImpl {
                state: &state,
                draw,
            })?;
        }
        backend.end_conditional();
        self.previous_end_buffers = None;
        Ok(())
    }
    /// Write a register and run its callback, if present.
    pub fn write(
        &mut self,
        offset: u32,
        value: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        match self.write_register(offset, value)? {
            Some(callback) => self.run_callback(callback, backend),
            None => Ok(()),
        }
    }
    /// Whether a write to `offset` only stores the value and marks the groups
    /// of a changed value dirty: it has no callback and no group that a
    /// write marks whatever its value.
    #[inline]
    pub(crate) fn stores_only(offset: u32) -> bool {
        crate::threed_callbacks::register_callback(offset).is_none()
            && crate::threed_dirty::register_groups(offset) & crate::threed_dirty::ANY_WRITE == 0
    }
    /// Write the register and determine which groups it dirties. A callback
    /// marks those groups after its operation; other writes mark them here.
    #[inline]
    pub(crate) fn write_register(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<Option<Callback>, ThreedError> {
        let update = self.registers.write(offset, value)?;
        let kind = crate::threed_callbacks::register_callback(offset);
        Ok(self.written(offset, update, kind))
    }
    /// Writes a Switch 2 method's register, admits the value the write
    /// stored, which the shadow RAM's replay mode takes from its entry, and
    /// determines which groups it dirties, as [`Self::write_register`] does.
    /// A method with an Ampere action returns that action as its callback.
    /// A write that fails admission ends the channel, so its stored value
    /// is never used.
    #[inline]
    pub(crate) fn write_ampere_register(
        &mut self,
        offset: u32,
        value: u32,
    ) -> Result<Option<Callback>, ThreedError> {
        let update = self.registers.write(offset, value)?;
        let kind = match crate::threed_ampere::admit(offset, update.value)? {
            Some(kind) => Some(kind),
            None => crate::threed_callbacks::register_callback(offset),
        };
        Ok(self.written(offset, update, kind))
    }
    /// The callback of a stored write, which marks its groups after its
    /// operation; without one, the write marks them here.
    #[inline(always)]
    fn written(
        &mut self,
        offset: u32,
        update: RegisterWrite,
        kind: Option<WriteCallback>,
    ) -> Option<Callback> {
        let groups = written_groups(offset, update.changed);
        match kind {
            Some(kind) => Some(Callback {
                kind,
                groups,
                offset,
                value: update.value,
            }),
            None => {
                self.set_dirty(groups);
                None
            }
        }
    }
    /// Mark render groups dirty and advance the generations of affected groups.
    fn set_dirty(&mut self, groups: u32) {
        use crate::threed_dirty::*;
        if groups == 0 {
            return;
        }
        let render_state = (groups & RENDER_STATE) as u16;
        self.render_state_dirty
            .set(self.render_state_dirty.get() | render_state);
        self.shader_stamp.mark(groups);
        if groups & ADVANCED_BLEND != 0 {
            self.advanced_blend_state.set(None);
        }
        if groups & VERTEX_ATTRIBUTES != 0 {
            self.vertex_attribute_generation = self.vertex_attribute_generation.wrapping_add(1);
        }
        if groups & RENDER_TARGETS != 0 {
            self.render_target_generation = self.render_target_generation.wrapping_add(1);
        }
        if groups & (VERTEX_BUFFERS | VERTEX_BUFFER_DRAW) != 0 {
            self.vertex_buffer_generation = self.vertex_buffer_generation.wrapping_add(1);
        }
        if groups & (INDEX_BUFFER | INDEX_BUFFER_DRAW) != 0 {
            self.index_buffer_generation = self.index_buffer_generation.wrapping_add(1);
        }
        if groups & FEEDBACK != 0 {
            self.feedback_generation = self.feedback_generation.wrapping_add(1);
        }
    }
    /// Run the register callback, then mark its affected state groups dirty.
    pub(crate) fn run_callback(
        &mut self,
        callback: Callback,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let Callback {
            kind,
            groups,
            offset,
            value: resolved,
        } = callback;
        match kind {
            WriteCallback::DrawBegin => self.begin(resolved, backend)?,
            WriteCallback::DrawEnd => self.end(backend, None, Instances::SINGLE)?,
            WriteCallback::IteratedDrawEnd => self.iterated_end(backend)?,
            WriteCallback::DrawIndexBufferBeginEnd => {
                self.draw_begin_end(DrawSource::IndexBuffer, resolved, backend)?
            }
            WriteCallback::DrawVertexArrayBeginEnd => {
                self.draw_begin_end(DrawSource::VertexArray, resolved, backend)?
            }
            WriteCallback::IndexBufferCount => self.indexed = true,
            WriteCallback::InlineIndex => self.push_inline_word(offset, resolved, backend)?,
            WriteCallback::DrawVertexArrayInstance => {
                self.begin(
                    ((resolved >> 28) & 15)
                        | if offset == 0x1218 {
                            1 << 26 | 1 << 27
                        } else {
                            0
                        },
                    backend,
                )?;
                let indexed = self.indexed;
                self.end(
                    backend,
                    Some(((resolved & 0xffff), (resolved >> 16) & 0xfff, false)),
                    Instances::SINGLE,
                )?;
                self.indexed = indexed;
            }
            WriteCallback::DrawIndexBufferInstance => {
                let subsequent = offset >= 0x17f0;
                self.begin(
                    ((resolved >> 28) & 15) | if subsequent { 1 << 26 | 1 << 27 } else { 0 },
                    backend,
                )?;
                let indexed = self.indexed;
                self.end(
                    backend,
                    Some((resolved & 0xffff, (resolved >> 16) & 0xfff, true)),
                    Instances::SINGLE,
                )?;
                self.indexed = indexed;
            }
            WriteCallback::UniformBufferUpdate => {
                self.update_uniform(CommandWords::from(&[resolved][..]), backend)?
            }
            WriteCallback::UniformBufferBind => {
                self.flush_uniform(backend)?;
                self.uniform_bind(offset, resolved, backend)?;
            }
            WriteCallback::Clear => {
                self.flush_uniform(backend)?;
                self.execute_callback(backend, |state| ThreedOperation::Clear {
                    state,
                    argument: resolved,
                    layers: 1,
                })?;
            }
            WriteCallback::DrawTexture => {
                self.flush_uniform(backend)?;
                self.execute_callback(backend, |state| ThreedOperation::DrawTexture { state })?;
            }
            WriteCallback::LoadBlendUcodeStart => self.advanced_blend.start(resolved),
            WriteCallback::LoadBlendUcodeInstruction => {
                self.advanced_blend.push(resolved);
                self.advanced_blend_state.set(None);
            }
            WriteCallback::SetFalcon04 => crate::threed_registers::set_falcon(&mut self.registers)?,
            WriteCallback::SelectRootTable => self.root_tables.select(resolved),
            WriteCallback::LoadRootTable => {
                // A deferred draw reads the tables as they were before.
                self.flush_deferred(backend)?;
                self.root_tables.load(resolved)?;
            }
            WriteCallback::Backend => {
                self.flush_uniform(backend)?;
                self.execute_callback(backend, |state| ThreedOperation::Method {
                    state,
                    offset,
                    value: resolved,
                })?;
            }
            WriteCallback::Semaphore | WriteCallback::WritePointerLoad => {
                self.flush(backend)?;
                self.execute_callback(backend, |state| ThreedOperation::Method {
                    state,
                    offset,
                    value: resolved,
                })?;
            }
        }
        self.set_dirty(groups);
        Ok(())
    }
    /// Run a callback operation using the live registers.
    fn execute_callback(
        &mut self,
        backend: &mut impl ThreedBackend,
        operation: impl for<'s> FnOnce(&'s ThreedSnapshot<'s>) -> ThreedOperation<'s>,
    ) -> Result<(), ThreedError> {
        let state = self.snapshot();
        backend.execute(&operation(&state))
    }
    fn push_inline_word(
        &mut self,
        offset: u32,
        value: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let (words, count) = match offset {
            0x1304 => (value.to_le_bytes().map(u32::from), 4),
            0x15f0 => ([value & 0xffff, value >> 16, 0, 0], 2),
            _ => ([value, 0, 0, 0], 1),
        };
        let next = self
            .inline_index_count
            .checked_add(count as u32)
            .ok_or_else(|| ThreedError::Invalid("inline index extent"))?;
        backend.push_inline_indices(&words[..count])?;
        self.inline_index_count = next;
        Ok(())
    }

    fn begin(&mut self, value: u32, backend: &mut impl ThreedBackend) -> Result<(), ThreedError> {
        if value & (1 << 26) != 0 {
            self.instance = self.instance.wrapping_add(1);
        } else if value & (1 << 27) == 0 {
            self.flush_deferred(backend)?;
            self.instance = 0;
        }
        let primitive = if self.registers.read(0x1948)? & 1 != 0 {
            primitive_override(self.registers.read(0x1970)?)
        } else {
            normalize_primitive(value & 0xffff)
        };
        self.update_topology(primitive, backend)
    }
    /// Store the guest primitive and its host topology, then notify the backend.
    fn update_topology(
        &mut self,
        primitive: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        self.topology = topology(primitive)?;
        self.primitive = primitive;
        backend.update_topology(primitive, self.topology)
    }
    /// Ends a Switch 2 `BEGIN`/`END` draw: one instance, or
    /// `SET_INSTANCE_COUNT` instances when `BEGIN` enables iteration.
    fn iterated_end(&mut self, backend: &mut impl ThreedBackend) -> Result<(), ThreedError> {
        use crate::threed_ampere::{BEGIN, SET_INSTANCE_COUNT};
        let mut instances = Instances::SINGLE;
        if self.registers.read(BEGIN)? & BEGIN_INSTANCE_ITERATE != 0 {
            instances.count = self.registers.read(SET_INSTANCE_COUNT)?;
            if instances.count == 0 {
                return Err(crate::threed_ampere::unsupported_value(
                    SET_INSTANCE_COUNT,
                    0,
                ));
            }
        }
        self.end(backend, None, instances)
    }
    /// A Switch 2 combined draw of `count` indices or vertices from the
    /// first one its `_A` method set, with the topology, instance and base
    /// index fields of `SET_DRAW_CONTROL_A`. It begins and ends the draw as
    /// `BEGIN` and `END` would.
    fn draw_begin_end(
        &mut self,
        source: DrawSource,
        count: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        use crate::threed_ampere::{
            DRAW_INDEX_BUFFER_BEGIN_END_A, DRAW_VERTEX_ARRAY_BEGIN_END_A, SET_DRAW_CONTROL_A,
            SET_DRAW_CONTROL_B,
        };
        let control = self.registers.read(SET_DRAW_CONTROL_A)?;
        // A split draw opens or leaves open the primitive at its ends, which
        // jinnxd does not draw.
        if control & DRAW_CONTROL_SPLIT_MODE != 0 {
            return Err(crate::threed_ampere::unsupported_value(
                SET_DRAW_CONTROL_A,
                control,
            ));
        }
        let (first, indexed) = match source {
            DrawSource::IndexBuffer => (self.registers.read(DRAW_INDEX_BUFFER_BEGIN_END_A)?, true),
            DrawSource::VertexArray => (self.registers.read(DRAW_VERTEX_ARRAY_BEGIN_END_A)?, false),
        };
        let mut instances = Instances {
            count: 1,
            base_vertex: control & DRAW_CONTROL_IGNORE_BASE_VERTEX == 0,
            base_instance: control & DRAW_CONTROL_IGNORE_BASE_INSTANCE == 0,
        };
        if control & DRAW_CONTROL_INSTANCE_ITERATE != 0 {
            instances.count = self.registers.read(SET_DRAW_CONTROL_B)?;
            if instances.count == 0 {
                return Err(crate::threed_ampere::unsupported_value(
                    SET_DRAW_CONTROL_B,
                    0,
                ));
            }
        }
        // The topology, primitive ID and instance ID fields in BEGIN's
        // positions.
        let begin = (control & DRAW_CONTROL_TOPOLOGY)
            | ((control >> DRAW_CONTROL_PRIMITIVE_ID_SHIFT) & 1) << BEGIN_PRIMITIVE_ID_SHIFT
            | ((control >> DRAW_CONTROL_INSTANCE_ID_SHIFT) & 3) << BEGIN_INSTANCE_ID_SHIFT;
        self.begin(begin, backend)?;
        let pending_indexed = self.indexed;
        self.end(backend, Some((first, count, indexed)), instances)?;
        self.indexed = pending_indexed;
        Ok(())
    }
    fn end(
        &mut self,
        backend: &mut impl ThreedBackend,
        parameters: Option<(u32, u32, bool)>,
        instances: Instances,
    ) -> Result<(), ThreedError> {
        self.flush_uniform(backend)?;
        let (first_index, index_count, first_vertex, vertex_count, indexed) = match parameters {
            Some((first, count, true)) => (first, count, 0, 0, true),
            Some((first, count, false)) => (0, 0, first, count, false),
            None => (
                self.registers.read(0x17dc)?,
                self.registers.read(0x17e0)?,
                self.registers.read(0xd74)?,
                self.registers.read(0xd78)?,
                self.indexed,
            ),
        };
        let source_indexed = indexed;
        let inline_index_count = std::mem::take(&mut self.inline_index_count);
        let indexed = indexed || inline_index_count != 0;
        let first = if indexed { first_index } else { first_vertex };
        let count = if inline_index_count != 0 {
            inline_index_count
        } else if indexed {
            index_count
        } else {
            vertex_count
        };
        self.previous_end_buffers = Some(self.buffer_draw);
        self.buffer_draw = BufferDrawState {
            indexed: source_indexed,
            indirect: false,
            uses_engine_state: parameters.is_none(),
            has_inline_indices: inline_index_count != 0,
            first_index,
            index_count,
            first_vertex,
            vertex_count,
        };
        let draw = GuestDraw::Direct {
            count,
            instances: instances.count,
            first,
            vertex_offset: if indexed && instances.base_vertex {
                self.registers.read(0x1434)? as i32
            } else {
                0
            },
            first_instance: if instances.base_instance {
                self.registers.read(0x1438)?
            } else {
                0
            },
            first_instance_id: 0,
            indexed,
            inline_index_count,
        };
        self.indexed = false;
        self.draw_end(draw, backend)?;
        // A deferred instanced draw counts its instances in `instance`.
        self.instance = self.instance.wrapping_add(instances.count - 1);
        Ok(())
    }
    pub fn set_shader_offset(&mut self, stage: u32, offset: u32) -> Result<(), ThreedError> {
        let (register, value) = crate::threed_registers::shader_offset_write(stage, offset)?;
        if self.registers.write(register, value)?.changed {
            self.shader_stamp.code = self.shader_stamp.code.wrapping_add(1);
        }
        Ok(())
    }
    /// Set the index address and type, dirtying the index group for changed values.
    pub(crate) fn set_index_buffer(
        &mut self,
        address: u64,
        index_type: u32,
    ) -> Result<(), ThreedError> {
        for (offset, value) in crate::threed_registers::index_buffer_writes(address, index_type) {
            if self.registers.write(offset, value)?.changed {
                self.set_dirty(crate::threed_dirty::register_groups(offset));
            }
        }
        Ok(())
    }
    pub fn set_uniform_buffer(
        &mut self,
        size: u32,
        address: u64,
        offset: Option<u32>,
    ) -> Result<(), ThreedError> {
        for (offset, value) in crate::threed_registers::uniform_buffer_writes(size, address, offset)
        {
            self.registers.write(offset, value)?;
        }
        Ok(())
    }
    pub fn set_blend_enable(&mut self, values: [u32; 8]) -> Result<(), ThreedError> {
        for (offset, value) in crate::threed_registers::blend_enable_writes(values) {
            if self.registers.write(offset, value)?.changed {
                self.set_dirty(crate::threed_dirty::register_groups(offset));
            }
        }
        Ok(())
    }
    pub fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), ThreedError> {
        let Some(writes) = crate::threed_registers::color_mask_writes(&self.registers, values)
        else {
            return Ok(());
        };
        for (offset, value) in writes {
            if self.registers.write(offset, value)?.changed {
                self.set_dirty(crate::threed_dirty::register_groups(offset));
            }
        }
        Ok(())
    }
    /// Flush uniform updates and issue a macro clear.
    pub fn clear(
        &mut self,
        argument: u32,
        layers: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        self.flush_uniform(backend)?;
        self.execute_callback(backend, |state| ThreedOperation::Clear {
            state,
            argument,
            layers,
        })
    }
    /// Bind or disable a stage uniform slot and capture the enabled range.
    fn uniform_bind(
        &mut self,
        offset: u32,
        resolved: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let stage = ((offset - 0x2410) / 0x20) as usize;
        let slot = ((resolved >> 4) & 31) as usize;
        if slot < 18 {
            let binding = if resolved & 1 != 0 {
                Some(UniformBinding {
                    address: self.registers.address(0x2384)?,
                    size: u64::from(self.registers.read(0x2380)?),
                })
            } else {
                None
            };
            let capture = match binding {
                Some(binding) => backend
                    .capture_uniform(binding, self.captured_uniforms[stage][slot].as_ref())?,
                None => None,
            };
            self.shader_stamp.uniform_bindings = self.shader_stamp.uniform_bindings.wrapping_add(1);
            self.captured_uniforms[stage][slot] = capture;
        }
        Ok(())
    }
    /// Split updates larger than the cache into cache-sized chunks. Each
    /// full chunk is flushed when the next chunk arrives.
    pub fn update_uniform(
        &mut self,
        mut words: CommandWords<'_>,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        while words.len() > UNIFORM_DATA_CACHE_SIZE {
            self.update_uniform_chunk(words.range(0..UNIFORM_DATA_CACHE_SIZE), backend)?;
            words = words.range(UNIFORM_DATA_CACHE_SIZE..words.len());
        }
        self.update_uniform_chunk(words, backend)
    }
    /// Flush buffered words before a nonconsecutive chunk or one that would
    /// exceed the cache capacity.
    fn update_uniform_chunk(
        &mut self,
        words: CommandWords<'_>,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let offset = self.registers.read(0x238c)?;
        let address = self
            .registers
            .address(0x2384)?
            .wrapping_add(u64::from(offset));
        let size = (words.len() * 4) as u64;
        if self.uniform_updates.follow_up_address != address
            || self.uniform_updates.index + words.len() > UNIFORM_DATA_CACHE_SIZE
        {
            self.flush_uniform(backend)?;
            self.uniform_updates.begin_cpu_address = backend.translate_uniform_update(address)?;
        }
        let updates = &mut self.uniform_updates;
        words.read_into(bytemuck::cast_slice_mut(
            &mut updates.data[updates.index..updates.index + words.len()],
        ));
        updates.index += words.len();
        updates.follow_up_address = address.wrapping_add(size);
        crate::threed_registers::advance_uniform_offset(&mut self.registers, size as u32)?;
        Ok(())
    }
    /// Issue a direct or indirect macro draw.
    pub fn draw(
        &mut self,
        draw: GuestDraw,
        primitive: u32,
        backend: &mut impl ThreedBackend,
    ) -> Result<(), ThreedError> {
        let previous_draw_buffers = (
            self.buffer_draw,
            self.vertex_buffer_generation,
            self.index_buffer_generation,
        );
        self.indexed = false;
        // A pending instanced run is drawn before this draw.
        self.flush(backend)?;
        self.update_topology(normalize_primitive(primitive), backend)?;
        self.buffer_draw.indexed = match &draw {
            GuestDraw::Direct { indexed, .. } | GuestDraw::Indirect { indexed, .. } => *indexed,
        };
        self.buffer_draw.indirect = matches!(draw, GuestDraw::Indirect { .. });
        self.buffer_draw.uses_engine_state = true;
        self.buffer_draw.has_inline_indices = self.inline_index_count != 0;
        match &draw {
            GuestDraw::Direct {
                indexed,
                first,
                count,
                ..
            } => {
                if *indexed {
                    self.index_buffer_generation = self.index_buffer_generation.wrapping_add(1);
                    self.buffer_draw.first_index = *first;
                    self.buffer_draw.index_count = *count;
                } else {
                    self.vertex_buffer_generation = self.vertex_buffer_generation.wrapping_add(1);
                    self.buffer_draw.first_vertex = *first;
                    self.buffer_draw.vertex_count = *count;
                }
            }
            GuestDraw::Indirect {
                indexed,
                index_count,
                ..
            } => {
                if *indexed {
                    self.index_buffer_generation = self.index_buffer_generation.wrapping_add(1);
                    self.buffer_draw.first_index = 0;
                    self.buffer_draw.index_count =
                        (*index_count as i32).clamp(0x10000, 0x4000000) as u32;
                }
            }
        }
        let indirect = backend.capture_indirect(&draw)?;
        let old_parameters = [
            self.registers.read(VERTEX_OFFSET)?,
            self.registers.read(FIRST_INSTANCE)?,
        ];
        if let GuestDraw::Direct {
            indexed,
            vertex_offset,
            first_instance,
            ..
        } = &draw
        {
            if *indexed {
                self.registers
                    .set_internal(VERTEX_OFFSET, *vertex_offset as u32)?;
            }
            self.registers
                .set_internal(FIRST_INSTANCE, *first_instance)?;
        }
        let result = {
            let mut state = self.snapshot();
            state.constant_buffer_draw_parameters = true;
            state.indirect = indirect;
            backend.execute(&ThreedOperation::Draw {
                state: &state,
                draw,
            })
        };
        self.registers
            .set_internal(VERTEX_OFFSET, old_parameters[0])?;
        self.registers
            .set_internal(FIRST_INSTANCE, old_parameters[1])?;
        result?;
        if !backend.last_draw_enabled() {
            let (draw, vertex, index) = previous_draw_buffers;
            self.buffer_draw = draw;
            self.vertex_buffer_generation = vertex;
            self.index_buffer_generation = index;
        }
        Ok(())
    }
}
/// `BEGIN_PRIMITIVE_ID` (bit 24), `BEGIN_INSTANCE_ID` (bits 27:26) and
/// `BEGIN_INSTANCE_ITERATE_ENABLE` (bit 31) of the Ampere class.
const BEGIN_PRIMITIVE_ID_SHIFT: u32 = 24;
const BEGIN_INSTANCE_ID_SHIFT: u32 = 26;
const BEGIN_INSTANCE_ITERATE: u32 = 1 << 31;
/// `SET_DRAW_CONTROL_A` fields: the topology (3:0), the primitive ID (4),
/// the instance ID (6:5), the split mode (8:7), instance iteration (9) and
/// the global base vertex (10) and base instance (11) opt-outs.
const DRAW_CONTROL_TOPOLOGY: u32 = 0xf;
const DRAW_CONTROL_PRIMITIVE_ID_SHIFT: u32 = 4;
const DRAW_CONTROL_INSTANCE_ID_SHIFT: u32 = 5;
const DRAW_CONTROL_SPLIT_MODE: u32 = 3 << 7;
const DRAW_CONTROL_INSTANCE_ITERATE: u32 = 1 << 9;
const DRAW_CONTROL_IGNORE_BASE_VERTEX: u32 = 1 << 10;
const DRAW_CONTROL_IGNORE_BASE_INSTANCE: u32 = 1 << 11;
/// The buffer a combined draw reads.
#[derive(Clone, Copy)]
enum DrawSource {
    IndexBuffer,
    VertexArray,
}
/// The instance count of a draw and whether it adds the global base
/// vertex and base instance indexes.
#[derive(Clone, Copy)]
struct Instances {
    /// At least one.
    count: u32,
    base_vertex: bool,
    base_instance: bool,
}
impl Instances {
    const SINGLE: Self = Self {
        count: 1,
        base_vertex: true,
        base_instance: true,
    };
}
/// The groups a register write marks dirty: all of the register's groups
/// when the value changed, else those that any write marks.
fn written_groups(offset: u32, changed: bool) -> u32 {
    let groups = crate::threed_dirty::register_groups(offset);
    if changed {
        groups
    } else {
        groups & crate::threed_dirty::ANY_WRITE
    }
}
fn normalize_primitive(value: u32) -> u32 {
    if value <= 14 { value } else { 4 }
}
fn primitive_override(value: u32) -> u32 {
    match value {
        1 => 0,
        2 => 1,
        3 => 3,
        4 => 4,
        5 => 5,
        0x1015 => 6,
        10..=14 => value,
        _ => 4,
    }
}
pub fn topology(value: u32) -> Result<vk::PrimitiveTopology, ThreedError> {
    Ok(match value {
        0 => vk::PrimitiveTopology::POINT_LIST,
        1 => vk::PrimitiveTopology::LINE_LIST,
        2 | 3 => vk::PrimitiveTopology::LINE_STRIP,
        4 | 7 | 8 | 9 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        6 => vk::PrimitiveTopology::TRIANGLE_FAN,
        10 => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        11 => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        12 => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY,
        14 => vk::PrimitiveTopology::PATCH_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    })
}
