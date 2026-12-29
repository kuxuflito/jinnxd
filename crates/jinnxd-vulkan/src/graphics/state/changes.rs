use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct EffectiveState {
    pub samples: vk::SampleCountFlags,
    pub tessellation: bool,
    pub logic_op: bool,
    pub feedback_aspects: vk::ImageAspectFlags,
    pub fragment_rate: crate::device::FragmentRate,
}

pub(super) struct StateArrayChanges {
    pub(super) viewports: bool,
    pub(super) scissors: bool,
}

/// Entries in the pre-built Vulkan vertex input description cache.
const VERTEX_INPUT_CACHE_SIZE: usize = 8;
/// Sentinel generation marking an empty slot in [`VertexInputCache`].
const EMPTY_VERTEX_INPUT_GENERATION: u64 = 0;

/// One command buffer's last successfully emitted graphics state.
#[derive(Default)]
pub(crate) struct EmittedState {
    previous: Option<(super::RenderStateValues<(), (), ()>, EffectiveState)>,
    viewports: smallvec::SmallVec<[vk::Viewport; 16]>,
    scissors: smallvec::SmallVec<[vk::Rect2D; 16]>,
    blend: smallvec::SmallVec<[super::BlendAttachment; 8]>,
    previous_main: Option<super::DrawState>,
    vertex_input: VertexInput,
    vertex_input_cache: VertexInputCache,
    vertex_buffers: super::vertex_buffers::VertexBuffers,
    graphics_program: Option<std::sync::Arc<crate::graphics::ShaderProgram>>,
    index: Option<(
        std::sync::Arc<crate::graphics::NativeBuffer>,
        u64,
        vk::IndexType,
    )>,
}

/// A `VkVertexInputBindingDescription2EXT` whose `p_next` is always null, allowing the owning
/// recorder to move between threads while passing slices directly to `vkCmdSetVertexInputEXT`.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct VertexInputBindingDescription(vk::VertexInputBindingDescription2EXT<'static>);
// SAFETY: `p_next` is always null; every other field is a plain integer or enum value.
unsafe impl Send for VertexInputBindingDescription {}
impl PartialEq for VertexInputBindingDescription {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.binding == other.0.binding
            && self.0.stride == other.0.stride
            && self.0.input_rate == other.0.input_rate
            && self.0.divisor == other.0.divisor
    }
}
impl Eq for VertexInputBindingDescription {}
impl VertexInputBindingDescription {
    #[inline]
    fn new(binding: u32, stride: u32, rate: vk::VertexInputRate, divisor: u32) -> Self {
        Self(
            vk::VertexInputBindingDescription2EXT::default()
                .binding(binding)
                .stride(stride)
                .input_rate(rate)
                .divisor(divisor),
        )
    }
    #[inline]
    fn as_vulkan_slice(slice: &[Self]) -> &[vk::VertexInputBindingDescription2EXT<'static>] {
        // SAFETY: `Self` is `#[repr(transparent)]` over
        // `vk::VertexInputBindingDescription2EXT<'static>`.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) }
    }
}

/// A `VkVertexInputAttributeDescription2EXT` whose `p_next` is always null.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct VertexInputAttributeDescription(vk::VertexInputAttributeDescription2EXT<'static>);
// SAFETY: `p_next` is always null; every other field is a plain integer or enum value.
unsafe impl Send for VertexInputAttributeDescription {}
impl PartialEq for VertexInputAttributeDescription {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.location == other.0.location
            && self.0.binding == other.0.binding
            && self.0.format == other.0.format
            && self.0.offset == other.0.offset
    }
}
impl Eq for VertexInputAttributeDescription {}
impl VertexInputAttributeDescription {
    #[inline]
    fn new(location: u32, binding: u32, format: vk::Format, offset: u32) -> Self {
        Self(
            vk::VertexInputAttributeDescription2EXT::default()
                .location(location)
                .binding(binding)
                .format(format)
                .offset(offset),
        )
    }
    #[inline]
    fn as_vulkan_slice(slice: &[Self]) -> &[vk::VertexInputAttributeDescription2EXT<'static>] {
        // SAFETY: `Self` is `#[repr(transparent)]` over
        // `vk::VertexInputAttributeDescription2EXT<'static>`.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) }
    }
}

/// Small direct cache of pre-built Vulkan vertex input structs keyed by
/// `(input_generation, program.vertex_inputs)`.
#[derive(Default)]
struct VertexInputCache {
    keys: [(u64, u32); VERTEX_INPUT_CACHE_SIZE],
    entries: [CachedVertexInput; VERTEX_INPUT_CACHE_SIZE],
    next: usize,
}
#[derive(Default)]
struct CachedVertexInput {
    bindings: Vec<VertexInputBindingDescription>,
    attributes: Vec<VertexInputAttributeDescription>,
}
impl VertexInputCache {
    #[cold]
    fn populate(
        &mut self,
        key: (u64, u32),
        bindings: &[crate::graphics::VertexBinding<()>],
        attributes: &[crate::graphics::VertexAttribute],
    ) -> usize {
        let slot = self.next;
        self.next = (slot + 1) % VERTEX_INPUT_CACHE_SIZE;
        self.keys[slot] = key;
        let entry = &mut self.entries[slot];
        let (bindings, attributes) =
            vertex_input_descriptions(key.1, bindings.iter().copied(), attributes);
        entry.bindings.clear();
        entry.bindings.extend(bindings);
        entry.attributes.clear();
        entry.attributes.extend(attributes);
        slot
    }
}

/// The vertex input of a program that reads the vertex `inputs`: the attributes it reads, each at
/// the host location its program packed it to, and the bindings they use. The other attributes
/// are left out: a location at or above `maxVertexInputAttributes` is invalid even when no shader
/// reads it.
fn vertex_input_descriptions<'a>(
    inputs: u32,
    bindings: impl Iterator<Item = crate::graphics::VertexBinding<()>> + Clone + 'a,
    attributes: &'a [crate::graphics::VertexAttribute],
) -> (
    impl Iterator<Item = VertexInputBindingDescription> + Clone + 'a,
    impl Iterator<Item = VertexInputAttributeDescription> + Clone + 'a,
) {
    let read = attributes.iter().filter(move |attribute| {
        inputs
            .checked_shr(attribute.location)
            .is_some_and(|mask| mask & 1 != 0)
    });
    let described = read.clone().map(move |attribute| {
        let location = crate::graphics::vertex_inputs::host_location(inputs, attribute.location);
        VertexInputAttributeDescription::new(
            location,
            attribute.binding,
            attribute.format,
            attribute.offset,
        )
    });
    let referenced = read.clone().fold(0u64, |mask, attribute| {
        mask | 1u64.checked_shl(attribute.binding).unwrap_or(0)
    });
    let bindings = bindings
        .filter(move |binding| match 1u64.checked_shl(binding.binding) {
            Some(bit) => referenced & bit != 0,
            // General native layouts can exceed the guest binding limit.
            None => read
                .clone()
                .any(|attribute| attribute.binding == binding.binding),
        })
        .map(|binding| {
            VertexInputBindingDescription::new(
                binding.binding,
                binding.stride,
                binding.rate,
                binding.divisor,
            )
        });
    (bindings, described)
}

/// Effective scalar values and arrays borrowed until the next emission record.
pub(super) struct PreviousRenderState<'a> {
    values: &'a super::RenderStateValues<(), (), ()>,
    pub(super) viewports: &'a [vk::Viewport],
    pub(super) scissors: &'a [vk::Rect2D],
    pub(super) blend: &'a [super::BlendAttachment],
}
impl std::ops::Deref for PreviousRenderState<'_> {
    type Target = super::RenderStateValues<(), (), ()>;
    fn deref(&self) -> &Self::Target {
        self.values
    }
}

#[derive(Default)]
struct VertexInput {
    source: VertexInputSource,
    /// The vertex inputs of the program the attributes were chosen for.
    inputs: u32,
    /// The cached `(input_generation, inputs)` key last emitted, if any.
    emitted_key: Option<(u64, u32)>,
    bindings: Vec<VertexInputBindingDescription>,
    attributes: Vec<VertexInputAttributeDescription>,
}

#[derive(Default, PartialEq, Eq)]
enum VertexInputSource {
    #[default]
    Invalid,
    General,
    Guest,
}

impl EmittedState {
    pub(in crate::graphics) fn vertex_needs_access(
        &self,
        binding: &crate::graphics::VertexBinding<crate::graphics::BufferRange>,
    ) -> bool {
        self.vertex_buffers.needs_access(binding)
    }
    pub(crate) fn reset(&mut self) {
        self.previous = None;
        self.vertex_input.source = VertexInputSource::Invalid;
        self.vertex_input.emitted_key = None;
        self.vertex_buffers.reset();
        self.graphics_program = None;
        self.index = None;
    }

    pub(crate) unsafe fn bind_program(
        &mut self,
        command: vk::CommandBuffer,
        program: &std::sync::Arc<crate::graphics::ShaderProgram>,
    ) {
        if self
            .graphics_program
            .as_ref()
            .is_some_and(|old| std::sync::Arc::ptr_eq(old, program))
        {
            return;
        }
        // SAFETY: The recorder records this command buffer and retains the
        // program's native shader dependencies through completion or abort.
        unsafe { program.bind(command) };
        self.graphics_program = Some(program.clone());
    }

    pub(in crate::graphics) unsafe fn bind_index_buffer(
        &mut self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        range: &crate::graphics::BufferRange,
        kind: vk::IndexType,
    ) {
        if self
            .index
            .as_ref()
            .is_some_and(|(buffer, offset, previous_kind)| {
                std::sync::Arc::ptr_eq(buffer, &range.buffer)
                    && *offset == range.offset
                    && *previous_kind == kind
            })
        {
            return;
        }
        // SAFETY: The recorder validates the logical index use and retains
        // this selected native backing for this command buffer.
        unsafe {
            device.raw.cmd_bind_index_buffer(
                command,
                range.buffer.inner.handle,
                range.offset,
                kind,
            );
        }
        self.index = Some((range.buffer.clone(), range.offset, kind));
    }

    pub(in crate::graphics) fn rebind_buffer(
        &mut self,
        buffer: &crate::graphics::NativeBuffer,
        offset: u64,
        size: u64,
        vertices: Option<&mut crate::graphics::VertexBufferStates>,
    ) -> bool {
        self.vertex_buffers
            .rebind_buffer(buffer, offset, size, vertices)
    }

    pub(crate) unsafe fn emit_vertex_buffers(
        &mut self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        bindings: crate::graphics::VertexBindingsRef<'_>,
    ) -> crate::Result<()> {
        // SAFETY: The recorder validates and retains the draw's native ranges
        // before emission on this command buffer.
        unsafe { self.vertex_buffers.emit(device, command, bindings) }
    }

    fn vertex_input_matches(
        &self,
        bindings: impl Iterator<Item = VertexInputBindingDescription>,
        attributes: impl Iterator<Item = VertexInputAttributeDescription>,
    ) -> bool {
        let old = &self.vertex_input;
        old.source != VertexInputSource::Invalid
            && old.bindings.iter().copied().eq(bindings)
            && old.attributes.iter().copied().eq(attributes)
    }

    /// Whether the vertex input emitted last serves `program`: it is valid and was chosen for
    /// the same vertex inputs.
    pub(crate) fn vertex_input_serves(&self, program: &crate::graphics::ShaderProgram) -> bool {
        self.vertex_input.source != VertexInputSource::Invalid
            && self.vertex_input.inputs == program.vertex_inputs
    }

    pub(in crate::graphics) fn dirty_guest_vertex_input(&mut self) {
        if self.vertex_input.source == VertexInputSource::Guest {
            self.vertex_input.source = VertexInputSource::General;
        }
    }

    /// Emits the guest layout unless it is the current one for a program
    /// with the same vertex inputs. Equal inputs pack to equal host
    /// locations, so the layout emitted for one serves the other.
    pub(crate) unsafe fn emit_guest_vertex_input(
        &mut self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        program: &crate::graphics::ShaderProgram,
        bindings: crate::graphics::VertexBindingsRef<'_>,
        attributes: &[crate::graphics::VertexAttribute],
    ) {
        if self.vertex_input.source == VertexInputSource::Guest
            && self.vertex_input.inputs == program.vertex_inputs
        {
            return;
        }
        // SAFETY: The full guest draw borrows the renderer's retained layout;
        // its setters and stride selection invalidate this classification.
        unsafe { self.emit_vertex_input(device, command, program, bindings, attributes) };
        self.vertex_input.source = VertexInputSource::Guest;
    }

    /// Emits vertex input descriptions for `program` from the cached Vulkan structs keyed by
    /// `(input_generation, program.vertex_inputs)`, building the entry once on miss and skipping
    /// `vkCmdSetVertexInputEXT` when the emitted descriptions already match.
    ///
    /// # Safety
    /// The recording contract covers `command`; `bindings` and `attributes` describe the draw's
    /// retained vertex layout at generation `input_generation` (which must be non-zero).
    pub(crate) unsafe fn emit_cached_vertex_input(
        &mut self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        program: &crate::graphics::ShaderProgram,
        input_generation: u64,
        bindings: &[crate::graphics::VertexBinding<()>],
        attributes: &[crate::graphics::VertexAttribute],
    ) {
        debug_assert_ne!(input_generation, EMPTY_VERTEX_INPUT_GENERATION);
        self.dirty_guest_vertex_input();
        let inputs = program.vertex_inputs;
        let key = (input_generation, inputs);
        if self.vertex_input.source != VertexInputSource::Invalid
            && self.vertex_input.emitted_key == Some(key)
        {
            self.vertex_input.inputs = inputs;
            return;
        }
        let slot = if let Some(slot) = self
            .vertex_input_cache
            .keys
            .iter()
            .position(|&cached| cached == key)
        {
            slot
        } else {
            self.vertex_input_cache.populate(key, bindings, attributes)
        };
        let entry = &self.vertex_input_cache.entries[slot];
        let old = &mut self.vertex_input;
        old.inputs = inputs;
        old.emitted_key = Some(key);
        if old.source != VertexInputSource::Invalid
            && old.bindings == entry.bindings
            && old.attributes == entry.attributes
        {
            return;
        }
        old.bindings.clear();
        old.bindings.extend_from_slice(&entry.bindings);
        old.attributes.clear();
        old.attributes.extend_from_slice(&entry.attributes);
        // SAFETY: The recording contract covers this same-device command buffer;
        // these slices describe the draw's retained vertex layout.
        unsafe {
            device.shaders.cmd_set_vertex_input(
                command,
                VertexInputBindingDescription::as_vulkan_slice(&entry.bindings),
                VertexInputAttributeDescription::as_vulkan_slice(&entry.attributes),
            );
        }
        old.source = VertexInputSource::General;
    }

    /// Emits the vertex input `program` reads ([`vertex_input_descriptions`]) unless it is the
    /// one emitted last.
    pub(crate) unsafe fn emit_vertex_input(
        &mut self,
        device: &crate::Device,
        command: vk::CommandBuffer,
        program: &crate::graphics::ShaderProgram,
        bindings: crate::graphics::VertexBindingsRef<'_>,
        attributes: &[crate::graphics::VertexAttribute],
    ) {
        self.dirty_guest_vertex_input();
        self.vertex_input.emitted_key = None;
        let inputs = program.vertex_inputs;
        let (bindings, described) =
            vertex_input_descriptions(inputs, bindings.descriptions(), attributes);
        self.vertex_input.inputs = inputs;
        if self.vertex_input_matches(bindings.clone(), described.clone()) {
            return;
        }
        let old = &mut self.vertex_input;
        old.bindings.clear();
        old.bindings.extend(bindings);
        old.attributes.clear();
        old.attributes.extend(described);
        // SAFETY: The recording contract covers this same-device command buffer;
        // these slices describe the draw's retained vertex layout.
        unsafe {
            device.shaders.cmd_set_vertex_input(
                command,
                VertexInputBindingDescription::as_vulkan_slice(&old.bindings),
                VertexInputAttributeDescription::as_vulkan_slice(&old.attributes),
            );
        }
        self.vertex_input.source = VertexInputSource::General;
    }

    pub(super) fn matches(&self, adjustment: super::DrawState, effective: EffectiveState) -> bool {
        self.previous_main == Some(adjustment)
            && self
                .previous
                .as_ref()
                .is_some_and(|(_, previous)| *previous == effective)
    }
    pub(super) fn main_recorded(&mut self, adjustment: Option<super::DrawState>) {
        self.previous_main = adjustment;
    }
    pub(super) fn previous(&self) -> Option<(PreviousRenderState<'_>, &EffectiveState)> {
        self.previous.as_ref().map(|(values, effective)| {
            (
                PreviousRenderState {
                    values,
                    viewports: &self.viewports,
                    scissors: &self.scissors,
                    blend: &self.blend,
                },
                effective,
            )
        })
    }
    pub(super) fn record(
        &mut self,
        state: &super::RenderStateValues<
            &[vk::Viewport],
            &[vk::Rect2D],
            super::BlendAttachments<'_>,
        >,
        effective: EffectiveState,
        changes: StateArrayChanges,
    ) {
        if changes.viewports {
            self.viewports.clear();
            self.viewports.extend_from_slice(state.viewports);
        }
        if changes.scissors {
            self.scissors.clear();
            self.scissors.extend_from_slice(state.scissors);
        }
        self.blend.clear();
        self.blend.extend_from_slice(
            &state.blend.values[..state.blend.values.len().min(state.blend.len())],
        );
        self.blend
            .resize(state.blend.len(), super::BlendAttachment::NEUTRAL);
        self.previous = Some((state.with_arrays((), (), ()), effective));
    }
}

pub(super) fn viewports_equal(a: &[vk::Viewport], b: &[vk::Viewport]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            [a.x, a.y, a.width, a.height, a.min_depth, a.max_depth].map(f32::to_bits)
                == [b.x, b.y, b.width, b.height, b.min_depth, b.max_depth].map(f32::to_bits)
        })
}

pub(crate) fn equation_equal(a: &vk::ColorBlendEquationEXT, b: &vk::ColorBlendEquationEXT) -> bool {
    let fields = |equation: &vk::ColorBlendEquationEXT| {
        (
            equation.src_color_blend_factor,
            equation.dst_color_blend_factor,
            equation.color_blend_op,
            equation.src_alpha_blend_factor,
            equation.dst_alpha_blend_factor,
            equation.alpha_blend_op,
        )
    };
    fields(a) == fields(b)
}
