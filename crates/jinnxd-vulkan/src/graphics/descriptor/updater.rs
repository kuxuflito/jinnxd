use super::{
    super::{
        DescriptorBindings, DescriptorDeclaration, DescriptorDefaults, DescriptorElement,
        ImageView, NativeBuffer, NativeBufferView, NativeImage, NativeSampler, ShaderProgram,
        hazards::{BoundImage, shader_stages},
        resource::SamplerUse,
    },
    ElementRef, TemplateElement,
    templates::TemplateBinding,
};
use crate::{
    Error, Result,
    descriptor_pool::{
        CachedSet, CommandBufferSets, DescriptorSetCache, EXTRA_SET_BASE, ManualSetRef,
        STORAGE_SET, TEXTURE_SET, UNIFORM_SET, UniformPushMask,
    },
    graphics::buffer_uses::Access,
    resources::Commands,
};
use ash::vk;
use std::{ops::Range, sync::Arc};

const DESCRIPTOR_BIND_BATCH_SIZE: usize = 8;
/// Default descriptor writes recorded per `vkUpdateDescriptorSets` call.
const DESCRIPTOR_WRITE_BATCH_SIZE: usize = 16;

/// A bound resource, or a missing reference resolved to the declaration's default.
#[derive(Clone)]
pub(crate) enum DescriptorRef {
    Element(DescriptorElement),
    BufferTexture {
        texture: crate::gal::BufferTextureId,
        generation: u64,
    },
    /// A buffer element the shader writes.
    Written(DescriptorElement),
    Missing,
    /// A combined image slot with a sampler and no view.
    MissingImage {
        sampler: Option<Arc<NativeSampler>>,
    },
}
/// A validated incoming buffer binding, borrowed while checking the bound reference.
pub(crate) struct BufferBindingRef<'a> {
    buffer: &'a Arc<NativeBuffer>,
    offset: u64,
    size: u64,
    write: bool,
}
impl<'a> BufferBindingRef<'a> {
    pub(crate) fn new(
        buffer: &'a Arc<NativeBuffer>,
        offset: u64,
        size: u64,
        write: bool,
    ) -> Result<Self> {
        buffer.range(offset, size)?;
        Ok(Self {
            buffer,
            offset,
            size,
            write,
        })
    }
    fn matches(&self, reference: &DescriptorRef) -> bool {
        let element = match reference {
            DescriptorRef::Element(element) if !self.write => element,
            DescriptorRef::Written(element) if self.write => element,
            _ => return false,
        };
        matches!(element, DescriptorElement::Buffer(current)
            if same_buffer(current, self.buffer, self.offset, self.size))
    }
    fn into_owned(self) -> DescriptorRef {
        let element = DescriptorElement::Buffer(super::super::BufferRange {
            buffer: self.buffer.clone(),
            offset: self.offset,
            size: self.size,
        });
        if self.write {
            DescriptorRef::Written(element)
        } else {
            DescriptorRef::Element(element)
        }
    }
}

impl DescriptorRef {
    /// The resource referenced, if any.
    pub(crate) fn element(&self) -> Option<&DescriptorElement> {
        match self {
            Self::Element(element) | Self::Written(element) => Some(element),
            Self::BufferTexture { .. } | Self::Missing | Self::MissingImage { .. } => None,
        }
    }
    /// How the shader uses the referenced buffer.
    fn access(&self) -> Access {
        match self {
            Self::Written(_) => Access::Write,
            _ => Access::Read,
        }
    }
}

/// Resolves a bound element for the command buffer that uses it. Buffers
/// may read mirrors; resources are retained and prepared through command
/// completion, with write uses recorded when `access` is a write.
pub(in crate::graphics) trait DescriptorResolver {
    /// Apply upload invalidations before another binding can reuse its metadata.
    fn rebind_buffers(&mut self, _updater: &mut DescriptorSetUpdater) {}
    fn buffer_texture(
        &mut self,
        _declaration: &DescriptorDeclaration,
        _texture: crate::gal::BufferTextureId,
        _access: Access,
    ) -> Result<TemplateElement> {
        Err(Error::Unsupported(
            "logical buffer texture outside renderer",
        ))
    }
    /// Retains `program`, whose shaders and layout the command buffer uses.
    fn retain_program(&mut self, program: &Arc<ShaderProgram>) -> Result<()>;
    /// Retains the resources of an array resolved for an earlier command
    /// buffer, with the declaration's `access`.
    fn retain_array(
        &mut self,
        declaration: &DescriptorDeclaration,
        array: &Arc<RetainedArray>,
        access: Access,
    ) -> Result<()>;
    fn resolve(
        &mut self,
        declaration: &DescriptorDeclaration,
        element: ElementRef<'_>,
        access: Access,
    ) -> Result<TemplateElement>;
}

/// Bound references, sets to update before the next draw or dispatch, and
/// updates into sets from the program layout for the current command buffer.
pub(crate) struct DescriptorSetUpdater {
    program: Option<Arc<ShaderProgram>>,
    /// The command buffer that retains `program`; zero when none does.
    program_retained: u64,
    /// The program's cached sets for the current command buffer; `None`
    /// until a set is allocated after a program or command buffer change.
    cached_sets: Option<CommandBufferSets>,
    /// Advanced per command buffer; bindings resolved for an earlier one are
    /// resolved again. Zero marks an unresolved binding.
    command_buffer: u64,
    /// Bound references by set and binding.
    bound: Vec<Vec<BoundBinding>>,
    /// Sets to update, one bit per set.
    dirty: u64,
    /// Uniform bindings pushed since the layout entry or command buffer
    /// changed, one bit per binding.
    pushed: UniformPushMask,
    /// The cached set last written for each set of `program` in this
    /// command buffer; null for none. A cached set is not written again in
    /// the command buffer that bound it, so it can be bound again.
    written: Vec<vk::DescriptorSet>,
    /// Another updater bound sets at this updater's native bind point since
    /// its last update: the next update binds the written sets again and
    /// pushes every uniform again.
    rebind: bool,
    /// Template data of the set being written.
    data: Vec<TemplateElement>,
    views: Vec<vk::BufferView>,
    /// Default descriptors of the bindings `reset_undeclared` writes, in
    /// write order, with each write's binding, type and element range.
    undeclared_data: Vec<TemplateElement>,
    undeclared: Vec<(u32, vk::DescriptorType, Range<usize>)>,
    /// Resource arrays by array index.
    arrays: Vec<ArraySlot>,
    /// Resources for missing references. Helper pipelines have none and set
    /// every binding their programs declare.
    defaults: Option<Arc<DescriptorDefaults>>,
    /// Whether every bound image needs preparation at the next update.
    all_images: bool,
    /// Bindings set since the last update, whose images need preparation.
    set_images: Vec<(u32, u32)>,
    /// Views bound as attachments.
    attachments: Vec<Arc<ImageView>>,
    /// Single image bindings whose view is bound as an attachment.
    hazards: Vec<Hazard>,
    /// The references of the binding being set.
    incoming: Vec<DescriptorRef>,
}
/// One element of a host graphics driver binding, borrowed from the driver's tables.
#[derive(Clone, Copy)]
pub(crate) enum DriverElement<'a> {
    Missing,
    Buffer(vk::DescriptorBufferInfo),
    TexelBuffer(&'a Arc<NativeBufferView>),
    Image {
        view: &'a Arc<ImageView>,
        sampler: Option<&'a Arc<NativeSampler>>,
    },
    Sampler(&'a Arc<NativeSampler>),
}
/// Resolves one element of a host graphics driver binding, or a default for `Missing`.
pub(crate) fn resolve_driver_element(
    program: &ShaderProgram,
    template: &TemplateBinding,
    element: DriverElement<'_>,
    defaults: &DescriptorDefaults,
) -> Result<TemplateElement> {
    let declaration = &template.declaration;
    let class = ElementClass::of(declaration.kind)?;
    let buffer_limit = buffer_range_limit(program, declaration.kind);
    Ok(match (class, element) {
        (ElementClass::Texel, DriverElement::TexelBuffer(view)) => {
            TemplateElement::of(ElementRef::TexelBuffer(view))
        }
        (ElementClass::Texel, _) => TemplateElement::of(ElementRef::NullTexelBuffer),
        (ElementClass::Buffer, DriverElement::Buffer(info)) => {
            check_buffer_range(buffer_limit, info.range)?;
            TemplateElement { buffer: info }
        }
        (ElementClass::Buffer, _) => {
            TemplateElement::of(ElementRef::AbsentBuffer(defaults.buffer()))
        }
        (ElementClass::Sampler, DriverElement::Sampler(sampler)) => {
            TemplateElement::of(sampler_element(template, Some(sampler), defaults)?)
        }
        (ElementClass::Sampler, _) => {
            TemplateElement::of(sampler_element(template, None, defaults)?)
        }
        (ElementClass::Image, DriverElement::Image { view, sampler }) => {
            TemplateElement::of(image_element(template, Some(view), sampler, defaults)?)
        }
        (ElementClass::Image, _) => {
            TemplateElement::of(image_element(template, None, None, defaults)?)
        }
    })
}
#[derive(Default)]
struct BoundBinding {
    /// The references set; empty when nothing is bound or `array` is.
    refs: Vec<DescriptorRef>,
    /// The bound resource array, if any.
    array: Option<u32>,
    /// Element descriptors resolved for `command_buffer`.
    resolved: Vec<TemplateElement>,
    /// The command buffer `resolved` belongs to; zero when unresolved.
    command_buffer: u64,
    /// The binding metadata `resolved` was written for, and whether the
    /// descriptors depend on it: defaults for views the declared view does
    /// not admit, sampler variants.
    metadata: BindingMetadata,
    metadata_dependent: bool,
    /// The declaration `resolved` was written for; `None` after the
    /// references change.
    declaration: Option<DescriptorDeclaration>,
    /// Listed in `set_images`.
    image_pending: bool,
    /// The distinct resources of `resolved` when the binding holds an
    /// image or sampler array. A later command buffer retains these
    /// instead of resolving every element again; the descriptors stay as
    /// resolved, as the array's elements are unchanged.
    retained: Option<Arc<RetainedArray>>,
}
impl BoundBinding {
    /// Marks the binding unresolved after its references change, releasing
    /// the resources its resolution retained.
    fn unresolve(&mut self) {
        self.command_buffer = 0;
        self.declaration = None;
        self.retained = None;
    }
}
/// The binding metadata a binding's descriptors are resolved with: the
/// sampler use and view the program declares for it.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct BindingMetadata {
    sampler_use: Option<SamplerUse>,
    declared_view: Option<super::maxwell::DeclaredView>,
}
impl BindingMetadata {
    fn of(template: &TemplateBinding) -> Self {
        Self {
            sampler_use: template.sampler_use,
            declared_view: template.declared_view,
        }
    }
}
/// The distinct resources of a resolved image or sampler array, which a
/// later command buffer retains as one unit.
pub(in crate::graphics) struct RetainedArray {
    /// Keeps the elements' views and samplers alive while a command buffer
    /// retains the array.
    _elements: Vec<RetainedElement>,
    /// The distinct images of the elements' views, sorted by address.
    images: Vec<Arc<NativeImage>>,
    pub(in crate::graphics) retention: crate::graphics::submission::RetentionMark,
}
impl RetainedArray {
    /// The array of the distinct `elements`.
    fn new(elements: Vec<RetainedElement>) -> Result<Self> {
        let mut images = Vec::new();
        images
            .try_reserve_exact(elements.len())
            .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
        images.extend(elements.iter().filter_map(|element| match element {
            RetainedElement::Image { view, .. } => Some(view.image.clone()),
            RetainedElement::Sampler(_) => None,
        }));
        images.sort_unstable_by_key(Arc::as_ptr);
        images.dedup_by_key(|image| Arc::as_ptr(image));
        Ok(Self {
            _elements: elements,
            images,
            retention: Default::default(),
        })
    }
    /// The distinct images of the elements' views.
    pub(in crate::graphics) fn images(&self) -> &[Arc<NativeImage>] {
        &self.images
    }
    /// Whether an element's view is of `image`.
    pub(in crate::graphics) fn holds_image(&self, image: &NativeImage) -> bool {
        let image: *const NativeImage = image;
        self.images
            .binary_search_by_key(&image, Arc::as_ptr)
            .is_ok()
    }
}
/// A distinct resource of a resolved image or sampler array.
enum RetainedElement {
    Image {
        view: Arc<ImageView>,
        sampler: Option<Arc<NativeSampler>>,
    },
    Sampler(Arc<NativeSampler>),
}
impl RetainedElement {
    /// The identity of the retained objects.
    fn key(&self) -> (*const ImageView, *const NativeSampler) {
        match self {
            Self::Image { view, sampler } => (
                Arc::as_ptr(view),
                sampler.as_ref().map_or(std::ptr::null(), Arc::as_ptr),
            ),
            Self::Sampler(sampler) => (std::ptr::null(), Arc::as_ptr(sampler)),
        }
    }
}
/// A resource array: its elements, the bindings holding it, the distinct
/// images of its elements and the set it holds.
#[derive(Default)]
struct ArraySlot {
    elements: Vec<DescriptorRef>,
    /// The set and binding of each binding holding the array.
    bound: Vec<(u32, u32)>,
    /// Distinct element images, collected at first use after a change.
    images: Option<Arc<[Arc<NativeImage>]>>,
    /// The descriptor set retained by this array.
    set: Option<ManualSetRef>,
}
/// A single image binding whose view is bound as an attachment.
struct Hazard {
    set: u32,
    binding: u32,
    /// The view is depth/stencil: a hazard only while the pass writes
    /// depth/stencil.
    depth: bool,
}
/// Feedback loop aspects a draw's hazards can enable.
#[derive(Clone, Copy, Default)]
pub(in crate::graphics) struct FeedbackHazards {
    pub(in crate::graphics) color: bool,
    pub(in crate::graphics) depth: bool,
}
/// The descriptor sets and pushes of the draws and dispatches prepared for
/// one recording call, bound in preparation order.
#[derive(Default)]
pub(in crate::graphics) struct PreparedDescriptors {
    draws: Vec<PreparedDraw>,
    sets: Vec<(u32, vk::DescriptorSet)>,
    pushes: Vec<vk::DescriptorBufferInfo>,
    images: Vec<BoundImage>,
}
struct PreparedDraw {
    sets: Range<usize>,
    /// Uniform bindings pushed, one bit per binding, from `pushes`.
    push_mask: UniformPushMask,
    /// The template pushing `push_mask`; null without pushes.
    push_template: vk::DescriptorUpdateTemplate,
    pushes: Range<usize>,
    /// The images prepared for use, from `images`.
    images: Range<usize>,
    hazards: FeedbackHazards,
}
impl Default for DescriptorSetUpdater {
    fn default() -> Self {
        Self {
            program: None,
            program_retained: 0,
            cached_sets: None,
            // Bindings start unresolved (zero) for the first command buffer.
            command_buffer: 1,
            bound: Vec::new(),
            dirty: 0,
            pushed: UniformPushMask::default(),
            written: Vec::new(),
            rebind: false,
            data: Vec::new(),
            views: Vec::new(),
            undeclared_data: Vec::new(),
            undeclared: Vec::new(),
            arrays: Vec::new(),
            defaults: None,
            all_images: false,
            set_images: Vec::new(),
            attachments: Vec::new(),
            hazards: Vec::new(),
            incoming: Vec::new(),
        }
    }
}
impl DescriptorSetUpdater {
    /// Gives the graphics or compute updater the `defaults` it writes for
    /// missing references.
    pub(crate) fn set_defaults(&mut self, defaults: Arc<DescriptorDefaults>) {
        self.defaults = Some(defaults);
    }
    /// Forgets the program, the bound references and the sets written for them, as a new updater.
    /// The defaults stay, and so do the resource arrays with their elements, under their indexes;
    /// the caller drops the set cache that holds the arrays' sets.
    pub(in crate::graphics) fn release_bindings(&mut self) {
        let mut arrays = std::mem::take(&mut self.arrays);
        for array in &mut arrays {
            array.bound.clear();
            array.set = None;
        }
        *self = Self {
            arrays,
            defaults: self.defaults.take(),
            ..Self::default()
        };
    }
    /// Updates every set again, resolves bound buffers again and pushes
    /// uniforms again for a new command buffer.
    pub(in crate::graphics) fn signal_command_buffer_change(&mut self) {
        self.command_buffer += 1;
        self.cached_sets = None;
        self.dirty = u64::MAX;
        self.written.clear();
        self.signal_rebind();
    }
    /// Binds the written sets and pushes every uniform again at the next
    /// update, after another updater bound sets or pushed descriptors at this
    /// updater's native bind point. Sets are not written again.
    pub(in crate::graphics) fn signal_rebind(&mut self) {
        self.rebind = true;
        self.pushed = UniformPushMask::default();
    }
    /// Updates every set and prepares every bound image at the next update.
    pub(crate) fn signal_all(&mut self) {
        self.dirty = u64::MAX;
        self.prepare_all_images();
    }
    /// Prepares every bound image at the next update.
    pub(crate) fn prepare_all_images(&mut self) {
        self.all_images = true;
        for &(set, binding) in &self.set_images {
            self.bound[set as usize][binding as usize].image_pending = false;
        }
        self.set_images.clear();
    }
    /// Sets the attachment views used to detect feedback hazards.
    pub(crate) fn set_attachments<'a>(
        &mut self,
        views: impl Iterator<Item = &'a Arc<ImageView>>,
    ) -> Result<()> {
        self.attachments.clear();
        for view in views {
            self.attachments
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            self.attachments.push(view.clone());
        }
        self.prepare_all_images();
        Ok(())
    }
    /// Binds `refs` at `set`/`binding`. Changed references are resolved again
    /// and dirty the set. Equal references keep their native descriptors;
    /// both cases queue image preparation.
    pub(crate) fn set_binding(
        &mut self,
        set: u32,
        binding: u32,
        mut refs: impl Iterator<Item = Result<DescriptorRef>>,
    ) -> Result<()> {
        let mut incoming = std::mem::take(&mut self.incoming);
        incoming.clear();
        let collected = refs.try_for_each(|element| {
            incoming
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            incoming.push(element?);
            Ok(())
        });
        if let Err(error) = collected {
            incoming.clear();
            self.incoming = incoming;
            return Err(error);
        }
        let bound = self.slot(set, binding)?;
        let unchanged = bound.array.is_none() && same_refs(&bound.refs, &incoming);
        if !unchanged {
            if let Some(array) = bound.array.take() {
                unbind_array(&mut self.arrays, array, set, binding);
            }
            let bound = &mut self.bound[set as usize][binding as usize];
            std::mem::swap(&mut bound.refs, &mut incoming);
            bound.unresolve();
        }
        incoming.clear();
        self.incoming = incoming;
        if unchanged {
            self.queue_binding_images(set, binding)
        } else {
            self.binding_set(set, binding)
        }
    }
    pub(crate) fn set_buffer_binding(
        &mut self,
        set: u32,
        binding: u32,
        incoming: Result<BufferBindingRef<'_>>,
    ) -> Result<()> {
        if let Ok(incoming) = &incoming
            && let Some(bound) = self
                .bound
                .get(set as usize)
                .and_then(|bindings| bindings.get(binding as usize))
            && bound.array.is_none()
            && let [current] = bound.refs.as_slice()
            && incoming.matches(current)
        {
            return self.queue_binding_images(set, binding);
        }
        self.set_binding(
            set,
            binding,
            std::iter::once(incoming.map(BufferBindingRef::into_owned)),
        )
    }
    pub(crate) fn delete_buffer_texture(
        &mut self,
        texture: crate::gal::BufferTextureId,
    ) -> Result<()> {
        for (set, bindings) in self.bound.iter_mut().enumerate() {
            for bound in bindings {
                if bound.refs.iter().any(|reference| matches!(reference, DescriptorRef::BufferTexture { texture: current, .. } if *current == texture)) {
                    for reference in &mut bound.refs {
                        if matches!(reference, DescriptorRef::BufferTexture { texture: current, .. } if *current == texture) {
                            *reference = DescriptorRef::Element(DescriptorElement::NullTexelBuffer);
                        }
                    }
                    bound.command_buffer = 0;
                    self.dirty |= 1 << set;
                }
            }
        }
        Ok(())
    }
    /// Binds resource array `array` at `set`/`binding`.
    pub(crate) fn set_array(&mut self, set: u32, binding: u32, array: u32) -> Result<()> {
        let bound = self.slot(set, binding)?;
        if bound.array != Some(array) {
            let previous = bound.array.replace(array);
            bound.refs.clear();
            bound.unresolve();
            if let Some(previous) = previous {
                unbind_array(&mut self.arrays, previous, set, binding);
            }
            let held = &mut grow(&mut self.arrays, array as usize + 1, array as usize)?.bound;
            held.try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            held.push((set, binding));
            self.binding_set(set, binding)?;
        }
        Ok(())
    }
    /// Sets every binding of a helper operation, marking its buffer elements
    /// as written.
    pub(in crate::graphics) fn set_table(&mut self, table: &DescriptorBindings) -> Result<()> {
        for (set, binding, elements) in table.iter() {
            self.set_binding(
                set,
                binding,
                elements.iter().cloned().map(|element| {
                    Ok(match element {
                        DescriptorElement::Buffer(_) | DescriptorElement::AbsentBuffer(Some(_)) => {
                            DescriptorRef::Written(element)
                        }
                        _ => DescriptorRef::Element(element),
                    })
                }),
            )?;
        }
        Ok(())
    }
    /// The array at `array` is given to a new array of `count` missing
    /// elements.
    pub(crate) fn create_array(&mut self, array: u32, count: u32) -> Result<()> {
        let slot = grow(&mut self.arrays, array as usize + 1, array as usize)?;
        slot.elements.clear();
        slot.elements
            .try_reserve_exact(count as usize)
            .map_err(|_| Error::Unsupported("descriptor array metadata"))?;
        slot.elements.resize(count as usize, DescriptorRef::Missing);
        slot.images = None;
        Ok(())
    }
    /// Replaces array elements from `first`, releases the cached set, and
    /// marks bindings holding the array for another update.
    pub(crate) fn set_array_elements(
        &mut self,
        array: u32,
        first: u32,
        elements: impl ExactSizeIterator<Item = Result<DescriptorRef>>,
        cache: &mut DescriptorSetCache,
    ) -> Result<()> {
        let slot = self
            .arrays
            .get_mut(array as usize)
            .ok_or(Error::Unsupported("descriptor array index"))?;
        let first = first as usize;
        let targets = first
            .checked_add(elements.len())
            .and_then(|end| slot.elements.get_mut(first..end))
            .ok_or(Error::Unsupported("descriptor array element range"))?;
        slot.images = None;
        for (target, element) in targets.iter_mut().zip(elements) {
            *target = element?;
        }
        self.release_array(array, cache)?;
        for held in 0..self.arrays[array as usize].bound.len() {
            let (set, binding) = self.arrays[array as usize].bound[held];
            let bound = &mut self.bound[set as usize][binding as usize];
            bound.unresolve();
            self.binding_set(set, binding)?;
        }
        Ok(())
    }
    /// Releases array elements and the held set, detaching bindings that hold
    /// the array before its index can be reused.
    pub(crate) fn dispose_array(
        &mut self,
        array: u32,
        cache: &mut DescriptorSetCache,
    ) -> Result<()> {
        self.release_array(array, cache)?;
        let Some(slot) = self.arrays.get_mut(array as usize) else {
            return Ok(());
        };
        slot.elements = Vec::new();
        slot.images = None;
        let holders = std::mem::take(&mut slot.bound);
        for &(set, binding) in &holders {
            let bound = &mut self.bound[set as usize][binding as usize];
            bound.array = None;
            bound.unresolve();
            self.binding_set(set, binding)?;
        }
        Ok(())
    }
    /// The references bound at `set`/`binding`, or the elements of the
    /// array bound there.
    pub(crate) fn refs(&self, set: u32, binding: u32) -> &[DescriptorRef] {
        let Some(bound) = self
            .bound
            .get(set as usize)
            .and_then(|bindings| bindings.get(binding as usize))
        else {
            return &[];
        };
        match bound.array {
            Some(array) => &self.arrays[array as usize].elements,
            None => &bound.refs,
        }
    }
    /// Invalidates resolved uniform and storage bindings overlapping a buffer
    /// range whose data or mirror changed.
    pub(in crate::graphics) fn rebind_buffer(
        &mut self,
        buffer: &NativeBuffer,
        offset: u64,
        size: u64,
    ) {
        if self.program.is_none() {
            return;
        }
        for set in [UNIFORM_SET, STORAGE_SET] {
            let Some(bindings) = self.bound.get_mut(set as usize) else {
                continue;
            };
            for (binding, bound) in bindings.iter_mut().enumerate() {
                if bound.command_buffer != self.command_buffer
                    || !bound
                        .refs
                        .iter()
                        .filter_map(DescriptorRef::element)
                        .any(|element| overlaps(element, buffer, offset, size))
                {
                    continue;
                }
                bound.command_buffer = 0;
                self.dirty |= 1 << set;
                if set == UNIFORM_SET {
                    self.pushed.remove(binding as u32);
                }
            }
        }
    }
    /// Updates dirty sets from the bound references, using the recording
    /// owner's `cache`. Appends sets and uniform pushes to `prepared` for binding.
    pub(in crate::graphics) fn update(
        &mut self,
        program: &Arc<ShaderProgram>,
        commands: &Commands,
        cache: &mut DescriptorSetCache,
        resolver: &mut impl DescriptorResolver,
        prepared: &mut PreparedDescriptors,
    ) -> Result<()> {
        self.set_program(program);
        if self.program_retained != self.command_buffer {
            resolver.retain_program(program)?;
            self.program_retained = self.command_buffer;
        }
        let templates = &program.templates;
        let sets = (1u64 << templates.set_count()) - 1;
        let rebind = std::mem::take(&mut self.rebind);
        if rebind {
            // Pushed uniforms and the array sets are not retained as written
            // sets: push them and update the array sets again.
            for set in 0..templates.set_count() {
                if program.descriptors.pushes(set) || set >= EXTRA_SET_BASE {
                    self.dirty |= 1 << set;
                }
            }
        }
        let dirty = self.dirty & sets;
        let first_set = prepared.sets.len();
        if rebind {
            self.rebind_written(&mut prepared.sets)?;
        }
        let first_push = prepared.pushes.len();
        let mut push_mask = UniformPushMask::default();
        let mut push_template = vk::DescriptorUpdateTemplate::null();
        for set in 0..templates.set_count() {
            // Resolving an earlier set can flush a mirror and dirty a later set;
            // read each dirty bit as that set is reached.
            if self.dirty & (1 << set) == 0 {
                continue;
            }
            self.bind_elements(program, set, resolver)?;
            if templates.set_bindings(set).is_empty() || set >= EXTRA_SET_BASE {
                continue;
            }
            if program.descriptors.pushes(set) {
                push_mask = self.push_uniforms(program, &mut prepared.pushes)?;
                if !push_mask.is_empty() {
                    push_template =
                        cache.push_template(program.device(), &program.descriptors, push_mask)?;
                }
                continue;
            }
            let sets = match self.cached_sets {
                Some(sets) => sets,
                None => *self.cached_sets.insert(cache.command_buffer(
                    program.device(),
                    &program.descriptors,
                    commands,
                )?),
            };
            let (cached, new) = cache.next(sets, set)?;
            let handle = cached.handle;
            if new && !program.minimal_layout() && (set == UNIFORM_SET || set == STORAGE_SET) {
                // SAFETY: The new set is unused and belongs to this entry.
                unsafe {
                    program.descriptors.initialize_buffers(
                        set,
                        handle,
                        initialization_buffer(program, self.defaults.as_deref())?,
                    );
                }
            }
            self.write_set(program, set, handle)?;
            self.reset_undeclared(program, set, cached, resolver)?;
            *grow(&mut self.written, set as usize + 1, set as usize)? = handle;
            prepared
                .sets
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor set metadata"))?;
            prepared.sets.push((set, handle));
        }
        if dirty != 0 {
            self.bind_extra_sets(program, commands, cache, &mut prepared.sets)?;
        }
        let first_image = prepared.images.len();
        self.prepare_images(program, &mut prepared.images)?;
        let hazards = self
            .hazards
            .iter()
            .fold(FeedbackHazards::default(), |hazards, hazard| {
                FeedbackHazards {
                    color: hazards.color || !hazard.depth,
                    depth: hazards.depth || hazard.depth,
                }
            });
        prepared
            .draws
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor set metadata"))?;
        prepared.draws.push(PreparedDraw {
            sets: first_set..prepared.sets.len(),
            push_mask,
            push_template,
            pushes: first_push..prepared.pushes.len(),
            images: first_image..prepared.images.len(),
            hazards,
        });
        self.dirty = 0;
        Ok(())
    }
    /// Appends the written sets not dirty for this update, to be bound again.
    fn rebind_written(&self, sets: &mut Vec<(u32, vk::DescriptorSet)>) -> Result<()> {
        for (set, &handle) in self.written.iter().enumerate() {
            let set = set as u32;
            if handle == vk::DescriptorSet::null() || self.dirty & (1 << set) != 0 {
                continue;
            }
            sets.try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor set metadata"))?;
            sets.push((set, handle));
        }
        Ok(())
    }
    /// The binding at `set`/`binding`, added if new.
    fn slot(&mut self, set: u32, binding: u32) -> Result<&mut BoundBinding> {
        let bindings = grow(&mut self.bound, set as usize + 1, set as usize)?;
        grow(bindings, binding as usize + 1, binding as usize)
    }
    /// Marks the set dirty and queues the binding's images for preparation.
    fn binding_set(&mut self, set: u32, binding: u32) -> Result<()> {
        self.dirty |= 1u64.checked_shl(set).unwrap_or(0);
        self.queue_binding_images(set, binding)
    }
    /// Equal native descriptors can keep their set while image barriers and
    /// feedback hazards are prepared for the binding's next use.
    fn queue_binding_images(&mut self, set: u32, binding: u32) -> Result<()> {
        let bound = &mut self.bound[set as usize][binding as usize];
        if !self.all_images && !bound.image_pending {
            self.set_images
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            self.set_images.push((set, binding));
            bound.image_pending = true;
        }
        Ok(())
    }
    /// Binds extra sets from resource arrays, writing a set when the array
    /// has none for this layout entry. A set without an array is written for
    /// this update and returned to the cache immediately.
    fn bind_extra_sets(
        &mut self,
        program: &ShaderProgram,
        commands: &Commands,
        cache: &mut DescriptorSetCache,
        sets: &mut Vec<(u32, vk::DescriptorSet)>,
    ) -> Result<()> {
        let templates = &program.templates;
        for set in EXTRA_SET_BASE..templates.set_count() {
            let positions = templates.set_bindings(set);
            if positions.is_empty() {
                continue;
            }
            let first = templates.bindings()[positions.start].declaration.binding;
            let array = self.bound[set as usize][first as usize].array;
            let handle = match array {
                Some(array) => {
                    let held = self.arrays[array as usize].set;
                    match held {
                        Some(held) if held.belongs_to(&program.descriptors, set) => {
                            cache.use_manual_set(held, commands)?;
                            held.handle
                        }
                        previous => {
                            if let Some(previous) = previous {
                                cache.release_manual_set(previous)?;
                            }
                            self.arrays[array as usize].set = None;
                            let written = cache.manual_set(
                                program.device(),
                                &program.descriptors,
                                set,
                                commands,
                            )?;
                            self.arrays[array as usize].set = Some(written);
                            self.write_set(program, set, written.handle)?;
                            written.handle
                        }
                    }
                }
                None => {
                    let written =
                        cache.manual_set(program.device(), &program.descriptors, set, commands)?;
                    cache.release_manual_set(written)?;
                    self.write_set(program, set, written.handle)?;
                    written.handle
                }
            };
            sets.try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor set metadata"))?;
            sets.push((set, handle));
        }
        Ok(())
    }
    /// Returns the set held by a changed or disposed array.
    fn release_array(&mut self, array: u32, cache: &mut DescriptorSetCache) -> Result<()> {
        match self
            .arrays
            .get_mut(array as usize)
            .and_then(|slot| slot.set.take())
        {
            Some(held) => cache.release_manual_set(held),
            None => Ok(()),
        }
    }
    /// Updates every set again; a new layout entry also pushes every uniform again.
    fn set_program(&mut self, program: &Arc<ShaderProgram>) {
        if self
            .program
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, program))
        {
            return;
        }
        if self
            .program
            .as_ref()
            .is_none_or(|current| !Arc::ptr_eq(&current.descriptors, &program.descriptors))
        {
            self.pushed = UniformPushMask::default();
        }
        self.program = Some(program.clone());
        self.program_retained = 0;
        self.cached_sets = None;
        self.dirty = u64::MAX;
        self.written.clear();
        self.rebind = false;
    }
    /// Resolves the bindings of `set` not resolved for this command buffer,
    /// program and declaration.
    fn bind_elements(
        &mut self,
        program: &ShaderProgram,
        set: u32,
        resolver: &mut impl DescriptorResolver,
    ) -> Result<()> {
        let templates = &program.templates;
        let positions = templates.set_bindings(set);
        let Some(last) = positions.clone().last() else {
            return Ok(());
        };
        let bindings = grow(&mut self.bound, set as usize + 1, set as usize)?;
        grow(
            bindings,
            templates.bindings()[last].declaration.binding as usize + 1,
            0,
        )?;
        for position in positions {
            let template = &templates.bindings()[position];
            let declaration = &template.declaration;
            let binding = declaration.binding;
            let bound = &mut self.bound[set as usize][binding as usize];
            if bound.declaration == Some(*declaration)
                && (!bound.metadata_dependent || bound.metadata == BindingMetadata::of(template))
            {
                if bound.command_buffer == self.command_buffer {
                    continue;
                }
                if let Some(retained) = &bound.retained {
                    resolver.retain_array(
                        declaration,
                        retained,
                        declared_access(declaration.kind),
                    )?;
                    bound.command_buffer = self.command_buffer;
                    continue;
                }
            }
            let mut resolved =
                std::mem::take(&mut self.bound[set as usize][binding as usize].resolved);
            // Mark the binding resolved before resolving resources. Upload
            // invalidations applied by `rebind_buffers` can clear that mark;
            // marking it again afterward would hide the invalidation.
            let bound = &mut self.bound[set as usize][binding as usize];
            bound.declaration = Some(*declaration);
            bound.metadata = BindingMetadata::of(template);
            bound.command_buffer = self.command_buffer;
            let array = self.bound[set as usize][binding as usize].array;
            self.bound[set as usize][binding as usize].retained = None;
            let mut retained = Vec::new();
            let metadata_dependent = resolve_binding(
                program,
                template,
                match array {
                    Some(array) => &self.arrays[array as usize].elements,
                    None => &self.bound[set as usize][binding as usize].refs,
                },
                self.defaults.as_deref(),
                resolver,
                BindingOutput {
                    resolved: &mut resolved,
                    retained: array.map(|_| &mut retained),
                },
            );
            let bound = &mut self.bound[set as usize][binding as usize];
            bound.resolved = resolved;
            // An image or sampler array retains its distinct resources;
            // buffer and texel arrays are resolved for each command buffer.
            if metadata_dependent.is_ok() && !retained.is_empty() {
                distinct(&mut retained);
                bound.retained = Some(Arc::new(RetainedArray::new(retained)?));
            }
            resolver.rebind_buffers(self);
            let bound = &mut self.bound[set as usize][binding as usize];
            match metadata_dependent {
                Ok(dependent) => bound.metadata_dependent = dependent,
                Err(error) => {
                    bound.command_buffer = 0;
                    return Err(error);
                }
            }
            if set == UNIFORM_SET {
                self.pushed.remove(binding);
            }
        }
        Ok(())
    }
    /// Collects uniform bindings not pushed since their element, layout entry
    /// or command buffer changed, and returns their mask.
    fn push_uniforms(
        &mut self,
        program: &ShaderProgram,
        pushes: &mut Vec<vk::DescriptorBufferInfo>,
    ) -> Result<UniformPushMask> {
        let templates = &program.templates;
        let mut mask = UniformPushMask::default();
        for position in templates.set_bindings(UNIFORM_SET) {
            let binding = templates.bindings()[position].declaration.binding;
            if self.pushed.insert(binding)? {
                continue;
            }
            mask.insert(binding)?;
            pushes
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor push metadata"))?;
            // SAFETY: Pushed declarations are single uniform buffers, whose
            // resolved element is a buffer info.
            pushes.push(unsafe {
                self.bound[UNIFORM_SET as usize][binding as usize].resolved[0].buffer
            });
        }
        Ok(mask)
    }
    /// Writes resolved elements of `set` to `handle`, through the set's
    /// template or individual descriptor writes when it has no template.
    fn write_set(
        &mut self,
        program: &ShaderProgram,
        set: u32,
        handle: vk::DescriptorSet,
    ) -> Result<()> {
        let templates = &program.templates;
        self.data.clear();
        self.data
            .try_reserve(templates.set_elements(set))
            .map_err(|_| Error::Unsupported("descriptor template data"))?;
        let bindings = &self.bound[set as usize];
        for position in templates.set_bindings(set) {
            let binding = templates.bindings()[position].declaration.binding;
            self.data
                .extend_from_slice(&bindings[binding as usize].resolved);
        }
        if set == TEXTURE_SET
            && let Some(writes) = templates.texture_writes()
        {
            for write in writes {
                let data = &self.data[write.offset..write.offset + write.count as usize];
                // SAFETY: The set is unused by pending commands; each
                // element holds its validated binding's native type and the
                // descriptors stay retained by the command buffer.
                unsafe {
                    write_elements(
                        program,
                        handle,
                        write.binding,
                        write.kind,
                        data,
                        &mut self.views,
                    )?;
                };
            }
            return Ok(());
        }
        // SAFETY: The data holds every binding of the set in template order,
        // each element its validated native type. The set is unused by
        // pending commands and its resources are retained by the command
        // buffer through completion.
        unsafe {
            templates.update(set, handle, self.data.as_ptr().cast());
        }
        Ok(())
    }
    /// Writes defaults to the bindings of `cached` that the program last
    /// writing it declared and `program` does not, then records the bindings
    /// of `program` as written. Those descriptors may name resources that
    /// only an earlier, completed command buffer retained, and a bound set
    /// must not reference a destroyed resource while its command buffer
    /// records or runs.
    fn reset_undeclared(
        &mut self,
        program: &ShaderProgram,
        set: u32,
        cached: &mut CachedSet,
        resolver: &mut impl DescriptorResolver,
    ) -> Result<()> {
        let declared = program.templates.binding_mask(set);
        if cached.written == declared {
            return Ok(());
        }
        self.undeclared.clear();
        self.undeclared_data.clear();
        for (word, &written) in cached.written.iter().enumerate() {
            let mut undeclared = written & !declared.get(word).copied().unwrap_or(0);
            while undeclared != 0 {
                let binding = word as u32 * u64::BITS + undeclared.trailing_zeros();
                undeclared &= undeclared - 1;
                let layout = program
                    .descriptors
                    .key()
                    .set_bindings(set)
                    .find(|layout| layout.binding == binding)
                    .expect("written bindings belong to the set's layout");
                let template = TemplateBinding {
                    declaration: DescriptorDeclaration {
                        set,
                        binding,
                        kind: layout.kind,
                        count: layout.count,
                        stages: layout.stages,
                        min_size: 0,
                    },
                    offset: 0,
                    sampler_use: None,
                    declared_view: None,
                };
                resolve_binding(
                    program,
                    &template,
                    &[],
                    self.defaults.as_deref(),
                    resolver,
                    BindingOutput {
                        resolved: &mut self.data,
                        retained: None,
                    },
                )?;
                let start = self.undeclared_data.len();
                self.undeclared_data
                    .try_reserve(self.data.len())
                    .map_err(|_| Error::Unsupported("descriptor template data"))?;
                self.undeclared_data.extend_from_slice(&self.data);
                self.undeclared
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("descriptor template data"))?;
                self.undeclared
                    .push((binding, layout.kind, start..self.undeclared_data.len()));
            }
        }
        // Texel buffer views are gathered first: the writes borrow them.
        self.views.clear();
        self.views
            .try_reserve(self.undeclared_data.len())
            .map_err(|_| Error::Unsupported("descriptor texture payload allocation"))?;
        for (_, kind, elements) in &self.undeclared {
            if ElementClass::of(*kind)? == ElementClass::Texel {
                // SAFETY: Texel declarations resolve to the view member.
                self.views.extend(
                    self.undeclared_data[elements.clone()]
                        .iter()
                        .map(|element| unsafe { element.view }),
                );
            }
        }
        let mut writes = [vk::WriteDescriptorSet::default(); DESCRIPTOR_WRITE_BATCH_SIZE];
        let mut views = &self.views[..];
        for batch in self.undeclared.chunks(DESCRIPTOR_WRITE_BATCH_SIZE) {
            for (write, (binding, kind, elements)) in writes.iter_mut().zip(batch) {
                let data = &self.undeclared_data[elements.clone()];
                let texel;
                (texel, views) = if ElementClass::of(*kind)? == ElementClass::Texel {
                    views.split_at(data.len())
                } else {
                    (&[][..], views)
                };
                *write = element_write(cached.handle, *binding, *kind, data, texel)?;
            }
            // SAFETY: The set is unused by pending commands; the defaults
            // hold each binding's native type and are retained by the
            // command buffer.
            unsafe {
                program
                    .device
                    .raw
                    .update_descriptor_sets(&writes[..batch.len()], &[]);
            }
        }
        cached.written.clear();
        cached
            .written
            .try_reserve(declared.len())
            .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
        cached.written.extend_from_slice(declared);
        Ok(())
    }
    /// Appends images needing binding preparation to `images`, deduplicating
    /// images within each resource array. Records scalar image bindings that
    /// overlap attachments as feedback hazards.
    fn prepare_images(
        &mut self,
        program: &ShaderProgram,
        images: &mut Vec<BoundImage>,
    ) -> Result<()> {
        let templates = &program.templates;
        let find = |set: u32, binding: u32| {
            templates
                .bindings()
                .binary_search_by_key(&(set, binding), |declared| {
                    (declared.declaration.set, declared.declaration.binding)
                })
                .ok()
        };
        if self.all_images {
            self.all_images = false;
            self.hazards.clear();
            for position in 0..templates.bindings().len() {
                self.prepare_binding(program, position, images)?;
            }
            return Ok(());
        }
        let mut set_images = std::mem::take(&mut self.set_images);
        let mut prepared = Ok(());
        for &(set, binding) in &set_images {
            self.bound[set as usize][binding as usize].image_pending = false;
            if prepared.is_ok() {
                self.hazards
                    .retain(|hazard| (hazard.set, hazard.binding) != (set, binding));
                if let Some(position) = find(set, binding) {
                    prepared = self.prepare_binding(program, position, images);
                }
            }
        }
        set_images.clear();
        self.set_images = set_images;
        prepared
    }
    /// The images of the binding at template `position` for `images`, and
    /// its hazard.
    fn prepare_binding(
        &mut self,
        program: &ShaderProgram,
        position: usize,
        images: &mut Vec<BoundImage>,
    ) -> Result<()> {
        let template = &program.templates.bindings()[position];
        let declaration = &template.declaration;
        if !image_kind(declaration.kind) {
            return Ok(());
        }
        let (set, binding) = (declaration.set, declaration.binding);
        let stages = shader_stages(declaration.stages);
        let array = self
            .bound
            .get(set as usize)
            .and_then(|bindings| bindings.get(binding as usize))
            .and_then(|bound| bound.array);
        if let Some(array) = array {
            let array_images = array_images(&mut self.arrays[array as usize])?;
            images
                .try_reserve(array_images.len())
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            images.extend(array_images.iter().map(|image| BoundImage {
                image: image.clone(),
                stages,
            }));
            return Ok(());
        }
        let declared = template.declared_view;
        let mut hazard = None;
        for element in self.refs(set, binding) {
            let Some(DescriptorElement::Image { view, .. }) = element.element() else {
                continue;
            };
            if declared.is_some_and(|declared| !declared.admits(view)) {
                continue;
            }
            images
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            images.push(BoundImage {
                image: view.image.clone(),
                stages,
            });
            // Texture and image arrays queue barriers without recording
            // attachment feedback hazards.
            if declaration.count == 1
                && self
                    .attachments
                    .iter()
                    .any(|attachment| super::super::attachment_feedback::bound(view, attachment))
            {
                hazard = Some(
                    view.range
                        .aspect_mask
                        .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL),
                );
            }
        }
        if let Some(depth) = hazard {
            self.hazards
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
            self.hazards.push(Hazard {
                set,
                binding,
                depth,
            });
        }
        Ok(())
    }
}
/// The resource kind selecting each element's template data member.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ElementClass {
    Buffer,
    Sampler,
    Image,
    Texel,
}
impl ElementClass {
    fn of(kind: vk::DescriptorType) -> Result<Self> {
        Ok(match kind {
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => Self::Buffer,
            vk::DescriptorType::SAMPLER => Self::Sampler,
            vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::STORAGE_IMAGE => Self::Image,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                Self::Texel
            }
            _ => return Err(Error::Unsupported("descriptor kind")),
        })
    }
    fn holds(self, element: &DescriptorElement) -> bool {
        use DescriptorElement as E;
        match self {
            Self::Buffer => matches!(
                element,
                E::Buffer(_) | E::EmptyBuffer(_) | E::AbsentBuffer(_)
            ),
            Self::Sampler => matches!(element, E::Sampler(_)),
            Self::Image => matches!(element, E::Image { .. }),
            Self::Texel => matches!(element, E::TexelBuffer(_) | E::NullTexelBuffer),
        }
    }
}
/// The descriptor data and optional resource retention written by one binding resolution.
struct BindingOutput<'a> {
    resolved: &'a mut Vec<TemplateElement>,
    retained: Option<&'a mut Vec<RetainedElement>>,
}
/// Resolves as many elements as the declaration requires, using its
/// resource class. Missing references and references of another kind use
/// `defaults` when supplied. Incompatible image views use a dummy variant;
/// samplers select the variant the program requires. The descriptors go to `output.resolved`,
/// and `output.retained`, when given, receives the images and samplers resolved without repeats
/// of the previous element. Returns whether the elements depend on the binding metadata.
fn resolve_binding(
    program: &ShaderProgram,
    template: &TemplateBinding,
    refs: &[DescriptorRef],
    defaults: Option<&DescriptorDefaults>,
    resolver: &mut impl DescriptorResolver,
    output: BindingOutput<'_>,
) -> Result<bool> {
    let BindingOutput {
        resolved,
        mut retained,
    } = output;
    if let Some(retained) = retained.as_deref_mut() {
        retained.clear();
    }
    use DescriptorElement as E;
    let declaration = &template.declaration;
    resolved.clear();
    let class = ElementClass::of(declaration.kind)?;
    let count = declaration.count as usize;
    resolved
        .try_reserve(count)
        .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
    let refs = refs
        .iter()
        .chain(std::iter::repeat(&DescriptorRef::Missing))
        .take(count);
    if matches!(class, ElementClass::Texel) {
        for reference in refs {
            let element = match reference {
                DescriptorRef::BufferTexture { texture, .. } => resolver.buffer_texture(
                    declaration,
                    *texture,
                    access(declaration, reference),
                )?,
                _ => {
                    let element = match reference.element() {
                        Some(E::TexelBuffer(view)) => ElementRef::TexelBuffer(view),
                        Some(E::NullTexelBuffer) => ElementRef::NullTexelBuffer,
                        _ if defaults.is_some() => ElementRef::NullTexelBuffer,
                        _ => {
                            return Err(Error::Message(
                                "shader descriptor bindings are incomplete".into(),
                            ));
                        }
                    };
                    resolver.resolve(declaration, element, access(declaration, reference))?
                }
            };
            resolved.push(element);
        }
        return Ok(false);
    }
    let buffer_limit = buffer_range_limit(program, declaration.kind);
    let mut push = |element: ElementRef<'_>, access: Access| -> Result<()> {
        if let ElementRef::Buffer(range) = element {
            check_buffer_range(buffer_limit, range.size)?;
        }
        resolved.push(resolver.resolve(declaration, element, access)?);
        if let Some(retained) = retained.as_deref_mut() {
            retain(retained, element)?;
        }
        Ok(())
    };
    let Some(defaults) = defaults else {
        for reference in refs {
            let element = reference
                .element()
                .filter(|element| class.holds(element))
                .ok_or(Error::Message(
                    "shader descriptor bindings are incomplete".into(),
                ))?;
            push(ElementRef::of(element), access(declaration, reference))?;
        }
        return Ok(false);
    };
    match class {
        ElementClass::Buffer => {
            for reference in refs {
                let element = match reference.element() {
                    Some(E::Buffer(range)) => ElementRef::Buffer(range),
                    Some(E::AbsentBuffer(Some(buffer))) => ElementRef::AbsentBuffer(Some(buffer)),
                    _ => ElementRef::AbsentBuffer(defaults.buffer()),
                };
                push(element, access(declaration, reference))?;
            }
            Ok(false)
        }
        ElementClass::Texel => unreachable!("texel bindings are resolved before defaults"),
        ElementClass::Sampler => {
            for element in refs {
                let sampler = match element {
                    DescriptorRef::Element(E::Sampler(sampler)) => Some(sampler),
                    _ => None,
                };
                push(sampler_element(template, sampler, defaults)?, Access::Read)?;
            }
            Ok(true)
        }
        ElementClass::Image => {
            for element in refs {
                let (view, sampler) = match element {
                    DescriptorRef::Element(E::Image { view, sampler }) => {
                        (Some(view), sampler.as_ref())
                    }
                    DescriptorRef::MissingImage { sampler } => (None, sampler.as_ref()),
                    _ => (None, None),
                };
                push(
                    image_element(template, view, sampler, defaults)?,
                    access(declaration, element),
                )?;
            }
            Ok(true)
        }
    }
}
/// Adds the image or sampler `element` to `retained`, skipping a repeat
/// of the last element.
fn retain(retained: &mut Vec<RetainedElement>, element: ElementRef<'_>) -> Result<()> {
    let element = match element {
        ElementRef::Image { view, sampler } => RetainedElement::Image {
            view: view.clone(),
            sampler: sampler.cloned(),
        },
        ElementRef::Sampler(sampler) => RetainedElement::Sampler(sampler.clone()),
        _ => return Ok(()),
    };
    if retained
        .last()
        .is_some_and(|last| last.key() == element.key())
    {
        return Ok(());
    }
    retained
        .try_reserve(1)
        .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
    retained.push(element);
    Ok(())
}
/// Sorts `retained` by identity and removes repeated elements.
fn distinct(retained: &mut Vec<RetainedElement>) {
    retained.sort_unstable_by_key(RetainedElement::key);
    retained.dedup_by_key(|element| element.key());
}
/// Storage buffer access follows the reference's write flag; other
/// descriptors follow their type.
fn access(declaration: &DescriptorDeclaration, reference: &DescriptorRef) -> Access {
    match declaration.kind {
        vk::DescriptorType::STORAGE_BUFFER => reference.access(),
        kind => declared_access(kind),
    }
}
/// Storage texel buffers and storage images are written; other descriptors
/// are read.
fn declared_access(kind: vk::DescriptorType) -> Access {
    match kind {
        vk::DescriptorType::STORAGE_TEXEL_BUFFER | vk::DescriptorType::STORAGE_IMAGE => {
            Access::Write
        }
        _ => Access::Read,
    }
}
/// The largest range a buffer element of `kind` may have; none for other kinds. Helper layouts
/// may mix uniform and storage buffers in one set.
fn buffer_range_limit(program: &ShaderProgram, kind: vk::DescriptorType) -> Option<u32> {
    let limits = program.device().limits();
    match kind {
        vk::DescriptorType::UNIFORM_BUFFER => Some(limits.max_uniform_buffer_range),
        vk::DescriptorType::STORAGE_BUFFER => Some(limits.max_storage_buffer_range),
        _ => None,
    }
}
/// Refuses a buffer element of `size` bytes beyond `limit`.
pub(crate) fn check_buffer_range(limit: Option<u32>, size: u64) -> Result<()> {
    match limit {
        Some(limit) if size > u64::from(limit) => {
            Err(Error::DeviceLimit("a shader buffer descriptor's range"))
        }
        _ => Ok(()),
    }
}
/// The sampler element of `template`'s binding: `sampler`, or the default sampler when there
/// is none, in the variant the program's sampler use requires.
fn sampler_element<'a>(
    template: &TemplateBinding,
    sampler: Option<&'a Arc<NativeSampler>>,
    defaults: &'a DescriptorDefaults,
) -> Result<ElementRef<'a>> {
    let sampler = sampler.unwrap_or_else(|| defaults.sampler());
    Ok(ElementRef::Sampler(matching(
        sampler,
        template.sampler_use,
    )?))
}
/// The image element of `template`'s binding: `view` and `sampler`, with the defaults for what
/// is missing or what the declared view does not admit, and the sampler in the variant the
/// program's sampler use requires.
fn image_element<'a>(
    template: &TemplateBinding,
    view: Option<&'a Arc<ImageView>>,
    sampler: Option<&'a Arc<NativeSampler>>,
    defaults: &'a DescriptorDefaults,
) -> Result<ElementRef<'a>> {
    let (view, sampler) =
        defaults.image_element(&template.declaration, template.declared_view, view, sampler);
    let sampler = sampler
        .map(|sampler| matching(sampler, template.sampler_use))
        .transpose()?;
    Ok(ElementRef::Image { view, sampler })
}
/// `sampler`, or its variant for `usage`: the guest sampler itself without a required use.
fn matching(
    sampler: &Arc<NativeSampler>,
    usage: Option<SamplerUse>,
) -> Result<&Arc<NativeSampler>> {
    match usage {
        Some(usage) => sampler.matching_use(usage),
        None => Ok(sampler),
    }
}
/// The distinct images of an array's elements.
fn array_images(slot: &mut ArraySlot) -> Result<Arc<[Arc<NativeImage>]>> {
    if let Some(images) = &slot.images {
        return Ok(images.clone());
    }
    let mut seen = std::collections::HashSet::new();
    let mut images = Vec::new();
    for element in &slot.elements {
        if let Some(DescriptorElement::Image { view, .. }) = element.element()
            && seen.insert(Arc::as_ptr(&view.image))
        {
            images
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor array metadata"))?;
            images.push(view.image.clone());
        }
    }
    let images: Arc<[Arc<NativeImage>]> = images.into();
    slot.images = Some(images.clone());
    Ok(images)
}
/// Removes `set`/`binding` from the array's bound locations.
fn unbind_array(arrays: &mut [ArraySlot], array: u32, set: u32, binding: u32) {
    let bound = &mut arrays[array as usize].bound;
    if let Some(position) = bound.iter().position(|&held| held == (set, binding)) {
        bound.swap_remove(position);
    }
}
impl PreparedDescriptors {
    pub(in crate::graphics) fn clear(&mut self) {
        self.draws.clear();
        self.sets.clear();
        self.pushes.clear();
        self.images.clear();
    }
    /// Ends the recording call that used the prepared sets: they and their
    /// images are this call's only and are cleared, whatever `recorded` is.
    pub(in crate::graphics) fn recorded<T>(&mut self, recorded: Result<T>) -> Result<T> {
        self.clear();
        recorded
    }
    /// Holds the place of a draw that records nothing. Sets stay dirty and
    /// uniforms unpushed for the next draw.
    pub(in crate::graphics) fn skip(&mut self) -> Result<()> {
        self.draws
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor set metadata"))?;
        self.draws.push(PreparedDraw {
            sets: 0..0,
            push_mask: UniformPushMask::default(),
            push_template: vk::DescriptorUpdateTemplate::null(),
            pushes: 0..0,
            images: 0..0,
            hazards: FeedbackHazards::default(),
        });
        Ok(())
    }
    /// The feedback loop hazards of the prepared draw `index`.
    pub(in crate::graphics) fn hazards(&self, index: usize) -> FeedbackHazards {
        self.draws[index].hazards
    }
    /// The images the prepared draw or dispatch `index` prepares for use.
    pub(in crate::graphics) fn images(&self, index: usize) -> &[BoundImage] {
        &self.images[self.draws[index].images.clone()]
    }
    /// Binds sets and pushes uniforms for prepared draw or dispatch `index`.
    ///
    /// # Safety
    /// `command` is recording on the program's device, and is the command
    /// buffer the sets were prepared for.
    pub(in crate::graphics) unsafe fn bind(
        &self,
        index: usize,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        program: &ShaderProgram,
    ) {
        let draw = &self.draws[index];
        let mut sets = &self.sets[draw.sets.clone()];
        let mut handles = [vk::DescriptorSet::null(); DESCRIPTOR_BIND_BATCH_SIZE];
        while let Some(&(first, _)) = sets.first() {
            let mut count = 0;
            for &(set, handle) in sets.iter().take(handles.len()) {
                if set != first + count as u32 {
                    break;
                }
                handles[count] = handle;
                count += 1;
            }
            // SAFETY: Preparation retains and validates each set for this same
            // command buffer and layout; contiguous runs preserve set numbers.
            unsafe {
                program.device.raw.cmd_bind_descriptor_sets(
                    command,
                    point,
                    program.layout,
                    first,
                    &handles[..count],
                    &[],
                );
            }
            sets = &sets[count..];
        }
        if draw.push_mask.is_empty() {
            return;
        }
        let template = draw.push_template;
        let api = program
            .device
            .push_descriptor
            .as_ref()
            .expect("pushed layouts require VK_KHR_push_descriptor");
        // SAFETY: The template writes one DescriptorBufferInfo per masked
        // binding in ascending order, matching the prepared pushes, which
        // live through this call. The program layout is compatible for the
        // uniform set with the template's layout, and the command buffer
        // retains the referenced buffers through completion.
        unsafe {
            api.cmd_push_descriptor_set_with_template(
                command,
                template,
                program.layout,
                UNIFORM_SET,
                self.pushes[draw.pushes.clone()].as_ptr().cast(),
            );
        }
    }
}
/// Writes `data` to the descriptors from the first of `binding`, using
/// `views` as scratch for texel buffer views. Descriptors past the end of
/// `binding` continue into the next binding, which must have the same type
/// and stages.
///
/// # Safety
/// `handle` is unused by pending commands; each element of `data` holds the
/// native type of `kind` and is retained by the command buffer.
unsafe fn write_elements(
    program: &ShaderProgram,
    handle: vk::DescriptorSet,
    binding: u32,
    kind: vk::DescriptorType,
    data: &[TemplateElement],
    views: &mut Vec<vk::BufferView>,
) -> Result<()> {
    views.clear();
    if ElementClass::of(kind)? == ElementClass::Texel {
        views
            .try_reserve(data.len())
            .map_err(|_| Error::Unsupported("descriptor texture payload allocation"))?;
        // SAFETY: Texel declarations resolve to the view member.
        views.extend(data.iter().map(|element| unsafe { element.view }));
    }
    let descriptor = element_write(handle, binding, kind, data, views)?;
    // SAFETY: Forwarded from this function's contract.
    unsafe {
        program
            .device
            .raw
            .update_descriptor_sets(&[descriptor], &[]);
    }
    Ok(())
}
/// The write of `data` to the descriptors from the first of `binding`;
/// texel buffer bindings write `views`, the view members of `data`.
fn element_write<'a>(
    handle: vk::DescriptorSet,
    binding: u32,
    kind: vk::DescriptorType,
    data: &'a [TemplateElement],
    views: &'a [vk::BufferView],
) -> Result<vk::WriteDescriptorSet<'a>> {
    let descriptor = vk::WriteDescriptorSet::default()
        .dst_set(handle)
        .dst_binding(binding)
        .descriptor_type(kind);
    Ok(match ElementClass::of(kind)? {
        ElementClass::Texel => descriptor.texel_buffer_view(views),
        ElementClass::Buffer => {
            const _: () =
                assert!(size_of::<TemplateElement>() == size_of::<vk::DescriptorBufferInfo>());
            // SAFETY: Buffer declarations resolve to the buffer member, at
            // offset zero of the `repr(C)` union, whose size is that of a
            // buffer info.
            descriptor.buffer_info(unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast(), data.len())
            })
        }
        ElementClass::Image | ElementClass::Sampler => {
            // SAFETY: Image and sampler declarations resolve to the image
            // member, at offset zero of the `repr(C)` union, whose size is
            // that of an image info.
            descriptor
                .image_info(unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len()) })
        }
    })
}
fn image_kind(kind: vk::DescriptorType) -> bool {
    matches!(
        kind,
        vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::STORAGE_IMAGE
    )
}
/// The buffer written to unused declared buffer bindings: null where the
/// device has null descriptors, otherwise the renderer's fallback buffer.
fn initialization_buffer(
    program: &ShaderProgram,
    defaults: Option<&DescriptorDefaults>,
) -> Result<vk::Buffer> {
    match defaults.and_then(DescriptorDefaults::buffer) {
        Some(buffer) => Ok(buffer.inner.handle),
        None if program.device().enabled_features().null_descriptor => Ok(vk::Buffer::null()),
        None => Err(Error::Unsupported("descriptor set fallback buffer")),
    }
}
/// `items` with at least `len` entries, the entry at `index` returned.
fn grow<T: Default>(items: &mut Vec<T>, len: usize, index: usize) -> Result<&mut T> {
    if items.len() < len {
        items
            .try_reserve(len - items.len())
            .map_err(|_| Error::Unsupported("descriptor binding metadata"))?;
        items.resize_with(len, T::default);
    }
    Ok(&mut items[index])
}
/// Whether two reference lists bind the same resources.
fn same_refs(a: &[DescriptorRef], b: &[DescriptorRef]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| match (a, b) {
            (DescriptorRef::Element(a), DescriptorRef::Element(b))
            | (DescriptorRef::Written(a), DescriptorRef::Written(b)) => same_element(a, b),
            (DescriptorRef::Missing, DescriptorRef::Missing) => true,
            (
                DescriptorRef::BufferTexture {
                    texture: a,
                    generation: ag,
                    ..
                },
                DescriptorRef::BufferTexture {
                    texture: b,
                    generation: bg,
                    ..
                },
            ) => a == b && ag == bg,
            (
                DescriptorRef::MissingImage { sampler: a },
                DescriptorRef::MissingImage { sampler: b },
            ) => match (a, b) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            },
            _ => false,
        })
}
fn same_element(a: &DescriptorElement, b: &DescriptorElement) -> bool {
    use DescriptorElement as E;
    fn same<T>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
    match (a, b) {
        (E::Buffer(a), E::Buffer(b)) => same_buffer(a, &b.buffer, b.offset, b.size),
        (E::AbsentBuffer(a), E::AbsentBuffer(b)) => same(a, b),
        (E::EmptyBuffer(a), E::EmptyBuffer(b)) => Arc::ptr_eq(a, b),
        (E::TexelBuffer(a), E::TexelBuffer(b)) => Arc::ptr_eq(a, b),
        (E::NullTexelBuffer, E::NullTexelBuffer) => true,
        (E::Sampler(a), E::Sampler(b)) => Arc::ptr_eq(a, b),
        (
            E::Image {
                view: a,
                sampler: a_sampler,
            },
            E::Image {
                view: b,
                sampler: b_sampler,
            },
        ) => Arc::ptr_eq(a, b) && same(a_sampler, b_sampler),
        // Helper parameters are written to staging for each use.
        _ => false,
    }
}
fn same_buffer(
    current: &super::super::BufferRange,
    buffer: &Arc<NativeBuffer>,
    offset: u64,
    size: u64,
) -> bool {
    Arc::ptr_eq(&current.buffer, buffer) && current.offset == offset && current.size == size
}
/// Whether `element` reads a range overlapping `offset..offset + size` of
/// `buffer`.
fn overlaps(element: &DescriptorElement, buffer: &NativeBuffer, offset: u64, size: u64) -> bool {
    let (source, start, bytes) = match element {
        DescriptorElement::Buffer(range) => (&range.buffer, range.offset, range.size),
        DescriptorElement::AbsentBuffer(Some(source)) => (source, 0, source.size()),
        _ => return false,
    };
    source.overlaps_ranges(start, bytes, buffer, offset, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::{BufferRange, ShaderLayout, StageSource, descriptor::TemplateElement};

    /// Resolves elements in place and counts the resolutions; the test
    /// retains every owner.
    #[derive(Default)]
    struct Counting(usize);
    impl DescriptorResolver for Counting {
        fn retain_program(&mut self, _: &Arc<ShaderProgram>) -> Result<()> {
            Ok(())
        }
        fn retain_array(
            &mut self,
            _: &DescriptorDeclaration,
            _: &Arc<RetainedArray>,
            _: Access,
        ) -> Result<()> {
            Ok(())
        }
        fn resolve(
            &mut self,
            _: &DescriptorDeclaration,
            element: ElementRef<'_>,
            _: Access,
        ) -> Result<TemplateElement> {
            self.0 += 1;
            Ok(TemplateElement::of(element))
        }
    }
    /// A compute program with one storage buffer in each of the uniform,
    /// storage and texture sets, and `extra` buffers in the first extra set.
    fn program_with(device: &Arc<crate::Device>, extra: Option<u32>) -> Arc<ShaderProgram> {
        let words: Vec<u32> = include_bytes!("../../../shaders/compute-add.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        // SAFETY: The maintained shader reads set 0 binding 0.
        let source =
            unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into()) }.unwrap();
        let declarations = [UNIFORM_SET, STORAGE_SET, TEXTURE_SET]
            .map(|set| (set, 1))
            .into_iter()
            .chain(extra.map(|count| (EXTRA_SET_BASE, count)))
            .map(|(set, count)| DescriptorDeclaration {
                set,
                binding: 0,
                kind: vk::DescriptorType::STORAGE_BUFFER,
                count,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 16,
            })
            .collect();
        ShaderProgram::new(
            device.clone(),
            vec![source],
            ShaderLayout {
                descriptors: declarations,
                push_constants: vec![],
            },
        )
        .unwrap()
    }
    fn program(device: &Arc<crate::Device>) -> Arc<ShaderProgram> {
        program_with(device, None)
    }
    fn element(buffer: &Arc<NativeBuffer>) -> DescriptorRef {
        DescriptorRef::Element(DescriptorElement::Buffer(
            BufferRange::new(buffer.clone(), 0, 16).unwrap(),
        ))
    }
    /// Binds a writable buffer at binding 0 of `set`.
    fn bind(updater: &mut DescriptorSetUpdater, set: u32, buffer: &Arc<NativeBuffer>) {
        updater
            .set_binding(set, 0, std::iter::once(Ok(element(buffer))))
            .unwrap();
    }
    /// The sets the last prepared draw updates.
    fn updated(prepared: &PreparedDescriptors) -> Vec<(u32, vk::DescriptorSet)> {
        prepared.sets[prepared.draws.last().unwrap().sets.clone()].to_vec()
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn descriptors_update_dirty_sets_and_refresh_on_new_command() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let program = program(&device);
        let buffers: Vec<_> = (0..4)
            .map(|_| upload_domain.upload(&[0; 32]).unwrap())
            .collect();
        let mut updater = DescriptorSetUpdater::default();
        let mut resolver = Counting::default();
        let mut prepared = PreparedDescriptors::default();
        let commands = Commands::new(&queue, 1).unwrap();
        let mut cache = DescriptorSetCache::default();
        let mut update =
            |updater: &mut DescriptorSetUpdater, commands: &Commands, resolver: &mut Counting| {
                updater
                    .update(&program, commands, &mut cache, resolver, &mut prepared)
                    .unwrap();
                updated(&prepared)
            };
        for set in 0..3 {
            bind(&mut updater, set, &buffers[set as usize]);
        }
        let all = update(&mut updater, &commands, &mut resolver);
        assert_eq!(
            all.iter().map(|(set, _)| *set).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(resolver.0, 3);

        // Nothing set since: no set is updated and nothing resolved.
        assert!(update(&mut updater, &commands, &mut resolver).is_empty());
        assert_eq!(resolver.0, 3);

        // A changed storage binding updates only a new storage set.
        bind(&mut updater, STORAGE_SET, &buffers[3]);
        let storage = update(&mut updater, &commands, &mut resolver);
        assert_eq!(storage.len(), 1);
        assert_eq!(storage[0].0, STORAGE_SET);
        assert_ne!(storage[0].1, all[1].1);
        assert_eq!(resolver.0, 4);

        // Equal bindings keep the native set and its resolved descriptors.
        bind(&mut updater, TEXTURE_SET, &buffers[2]);
        assert!(update(&mut updater, &commands, &mut resolver).is_empty());
        updater
            .set_buffer_binding(
                STORAGE_SET,
                0,
                BufferBindingRef::new(&buffers[3], 0, 16, false),
            )
            .unwrap();
        assert!(update(&mut updater, &commands, &mut resolver).is_empty());
        assert_eq!(resolver.0, 4);

        // A new command buffer resolves and updates every set again.
        updater.signal_command_buffer_change();
        drop(commands);
        let commands = Commands::new(&queue, 1).unwrap();
        let renewed = update(&mut updater, &commands, &mut resolver);
        assert_eq!(
            renewed.iter().map(|(set, _)| *set).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(resolver.0, 7);

        // A rebound buffer resolves its binding again.
        updater.rebind_buffer(&buffers[3], 0, 16);
        // Equal bindings preserve an invalidation already waiting to run.
        bind(&mut updater, STORAGE_SET, &buffers[3]);
        let rebound = update(&mut updater, &commands, &mut resolver);
        assert_eq!(rebound.len(), 1);
        assert_eq!(rebound[0].0, STORAGE_SET);
        assert_eq!(resolver.0, 8);

        // Access changes invalidate resolution even with equal native ranges.
        updater
            .set_buffer_binding(
                STORAGE_SET,
                0,
                BufferBindingRef::new(&buffers[3], 0, 16, true),
            )
            .unwrap();
        assert_eq!(update(&mut updater, &commands, &mut resolver).len(), 1);
        assert_eq!(resolver.0, 9);

        // A program change writes every set, including equal resources.
        let compatible = program_with(&device, None);
        updater
            .update(
                &compatible,
                &commands,
                &mut cache,
                &mut resolver,
                &mut prepared,
            )
            .unwrap();
        assert_eq!(updated(&prepared).len(), 3);

        updater
            .set_buffer_binding(
                STORAGE_SET,
                0,
                BufferBindingRef::new(&buffers[3], 0, 32, true),
            )
            .unwrap();
        updater
            .update(
                &compatible,
                &commands,
                &mut cache,
                &mut resolver,
                &mut prepared,
            )
            .unwrap();
        assert_eq!(updated(&prepared).len(), 1);

        // Failed incoming bindings leave the current native descriptors valid.
        assert!(
            updater
                .set_buffer_binding(
                    STORAGE_SET,
                    0,
                    BufferBindingRef::new(&buffers[3], 0, 33, true),
                )
                .is_err()
        );
        updater
            .update(
                &compatible,
                &commands,
                &mut cache,
                &mut resolver,
                &mut prepared,
            )
            .unwrap();
        assert!(updated(&prepared).is_empty());

        drop((commands, program, upload_domain, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn equal_image_bindings_prepare_hazards_without_set_writes() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let words = include_bytes!("../../../shaders/fullscreen.vert.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        // SAFETY: The maintained vertex shader has no resource accesses.
        let source =
            unsafe { StageSource::new(vk::ShaderStageFlags::VERTEX, words.into()) }.unwrap();
        let program = ShaderProgram::new(
            device.clone(),
            vec![source],
            ShaderLayout {
                descriptors: vec![DescriptorDeclaration {
                    set: TEXTURE_SET,
                    binding: 0,
                    kind: vk::DescriptorType::SAMPLED_IMAGE,
                    count: 1,
                    stages: vk::ShaderStageFlags::VERTEX,
                    min_size: 0,
                }],
                push_constants: vec![],
            },
        )
        .unwrap();
        let view = crate::image_fixture::create(
            &queue,
            crate::graphics::ImageInfo::color([1, 1]),
            &[],
            false,
        )
        .unwrap()
        .full_view()
        .unwrap();
        let mut updater = DescriptorSetUpdater::default();
        let mut prepared = PreparedDescriptors::default();
        let mut cache = DescriptorSetCache::default();
        let mut resolver = Counting::default();
        let commands = Commands::new(&queue, 1).unwrap();
        for (index, attached) in [true, true, false].into_iter().enumerate() {
            if index != 1 {
                updater
                    .set_attachments(std::iter::once(&view).filter(|_| attached))
                    .unwrap();
            }
            updater
                .set_binding(
                    TEXTURE_SET,
                    0,
                    std::iter::once(Ok(DescriptorRef::Element(DescriptorElement::Image {
                        view: view.clone(),
                        sampler: None,
                    }))),
                )
                .unwrap();
            updater
                .update(
                    &program,
                    &commands,
                    &mut cache,
                    &mut resolver,
                    &mut prepared,
                )
                .unwrap();
            assert_eq!(updated(&prepared).len(), usize::from(index == 0));
            assert_eq!(prepared.images(index).len(), 1);
            assert!(Arc::ptr_eq(&prepared.images(index)[0].image, view.image()));
            assert_eq!(prepared.hazards(index).color, attached);
        }
        assert_eq!(resolver.0, 1);
        drop((commands, program, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn descriptor_sets_reuse_only_owner_slots_with_new_leases() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let program = program(&device);
        let allocator = &program.descriptors;
        // More sets than two pools hold (eight per pool).
        let count = 17;
        let take = |cache: &mut DescriptorSetCache, commands: &Commands| {
            let sets = cache.command_buffer(&device, allocator, commands).unwrap();
            (0..count)
                .map(|_| {
                    let (cached, new) = cache.next(sets, STORAGE_SET).unwrap();
                    (cached.handle, new)
                })
                .collect::<Vec<_>>()
        };
        let mut cache = DescriptorSetCache::default();
        let first = Commands::new(&queue, 1).unwrap();
        let in_flight = Commands::new(&queue, 1).unwrap();
        let first_sets = take(&mut cache, &first);
        let in_flight_sets = take(&mut cache, &in_flight);
        let mut handles: Vec<_> = first_sets
            .iter()
            .chain(&in_flight_sets)
            .map(|&(handle, new)| {
                assert!(new);
                handle
            })
            .collect();
        handles.sort_unstable();
        handles.dedup();
        assert_eq!(handles.len(), 2 * count);
        let (_, slot, _) = first.slot();
        drop(first);
        let again = Commands::new(&queue, 1).unwrap();
        assert_eq!(again.slot().1, slot);
        let reused = take(&mut cache, &again);
        assert_eq!(
            reused,
            first_sets
                .iter()
                .map(|&(handle, _)| (handle, false))
                .collect::<Vec<_>>()
        );
        // The cursor of a lease advances: a second take allocates anew.
        assert!(take(&mut cache, &again).iter().all(|&(_, new)| new));
        // Another recording owner has sets of its own.
        let mut other = DescriptorSetCache::default();
        let others = take(&mut other, &again);
        assert!(
            others
                .iter()
                .all(|&(handle, new)| new && !handles.contains(&handle))
        );
        drop((cache, other, again, in_flight, program, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// A set reused by a program that declares fewer bindings of the shared
    /// layout must not keep the earlier program's buffer: destroying that
    /// buffer would invalidate the command buffer that binds the set.
    #[test]
    #[ignore = "requires Vulkan"]
    fn reused_sets_release_bindings_the_program_does_not_declare() {
        use crate::graphics::{
            BufferMemoryClass, LayoutKind, MemoryAllocationDomain, MemoryPoolClass, ProgramMetadata,
        };
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::Device::headless(&instance).unwrap();
        let domain = |class| MemoryAllocationDomain::new(device.clone(), class, Default::default());
        let (defaults, initialize) = DescriptorDefaults::prepare_native(
            &mut queue,
            &domain(MemoryPoolClass::OptimalImage),
            &domain(MemoryPoolClass::Buffer),
        )
        .unwrap();
        initialize.wait().unwrap();
        let words: Vec<u32> = include_bytes!("../../../shaders/compute-add.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let declaration = |binding| DescriptorDeclaration {
            set: UNIFORM_SET,
            binding,
            kind: vk::DescriptorType::STORAGE_BUFFER,
            count: 1,
            stages: vk::ShaderStageFlags::COMPUTE,
            min_size: 16,
        };
        // Both programs share the layout entry of bindings 0 and 1; the
        // shader reads binding 0, so dispatches use the set.
        let program = |bindings: u32| {
            // SAFETY: The maintained shader reads set 0 binding 0.
            let source =
                unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.clone().into()) }
                    .unwrap();
            ShaderProgram::create(
                device.clone(),
                vec![source],
                Arc::new(ProgramMetadata::new(
                    ShaderLayout {
                        descriptors: (0..bindings).map(declaration).collect(),
                        push_constants: vec![],
                    },
                    vec![],
                    None,
                    None,
                    None,
                )),
                LayoutKind::Guest {
                    declared: (0..2)
                        .map(|binding| declaration(binding).layout_binding())
                        .collect(),
                    buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                },
                None,
            )
            .unwrap()
        };
        let (wide, narrow) = (program(2), program(1));
        assert!(Arc::ptr_eq(&wide.descriptors, &narrow.descriptors));
        let buffer = || NativeBuffer::allocate(device.clone(), 16, BufferMemoryClass::DeviceLocal);
        let (kept, doomed) = (buffer().unwrap(), buffer().unwrap());
        let mut updater = DescriptorSetUpdater::default();
        updater.set_defaults(defaults);
        bind(&mut updater, UNIFORM_SET, &kept);
        updater
            .set_binding(UNIFORM_SET, 1, std::iter::once(Ok(element(&doomed))))
            .unwrap();
        let mut prepared = PreparedDescriptors::default();
        let mut cache = DescriptorSetCache::default();
        let first = Commands::new(&queue, 1).unwrap();
        updater
            .update(
                &wide,
                &first,
                &mut cache,
                &mut Counting::default(),
                &mut prepared,
            )
            .unwrap();
        let written = updated(&prepared);
        prepared.clear();
        // The next lease of the completed command buffer's slot reuses its set.
        updater.signal_command_buffer_change();
        drop(first);
        let second = Commands::new(&queue, 1).unwrap();
        updater
            .set_binding(UNIFORM_SET, 1, std::iter::empty())
            .unwrap();
        updater
            .update(
                &narrow,
                &second,
                &mut cache,
                &mut Counting::default(),
                &mut prepared,
            )
            .unwrap();
        assert_eq!(updated(&prepared), written);
        let command = second.buffers[0];
        // SAFETY: The leased command buffer is initial; the set was prepared
        // for it and the dispatch reads only the kept buffer.
        unsafe {
            device
                .raw
                .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            prepared.bind(0, command, vk::PipelineBindPoint::COMPUTE, &narrow);
            narrow.bind(command);
            device.raw.cmd_dispatch(command, 1, 1, 1);
        }
        drop(doomed);
        // SAFETY: The layer reports ending a command buffer that the
        // destroyed buffer invalidated.
        unsafe { device.raw.end_command_buffer(command).unwrap() };
        drop((second, cache, updater, wide, narrow, kept, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn extra_descriptor_set_reuses_array_ownership_until_change() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let upload_domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let program = program_with(&device, Some(2));
        let buffers: Vec<_> = (0..3)
            .map(|_| upload_domain.upload(&[0; 16]).unwrap())
            .collect();
        let mut updater = DescriptorSetUpdater::default();
        let mut prepared = PreparedDescriptors::default();
        let mut cache = DescriptorSetCache::default();
        for set in 0..3 {
            bind(&mut updater, set, &buffers[set as usize]);
        }
        updater.create_array(0, 2).unwrap();
        let elements = |first: usize| [element(&buffers[first]), element(&buffers[first + 1])];
        updater
            .set_array_elements(0, 0, elements(0).into_iter().map(Ok), &mut cache)
            .unwrap();
        updater.set_array(EXTRA_SET_BASE, 0, 0).unwrap();
        let mut update = |updater: &mut DescriptorSetUpdater,
                          cache: &mut DescriptorSetCache,
                          commands: &Commands| {
            updater
                .update(
                    &program,
                    commands,
                    cache,
                    &mut Counting::default(),
                    &mut prepared,
                )
                .unwrap();
            updated(&prepared)
        };
        let commands = Commands::new(&queue, 1).unwrap();
        let all = update(&mut updater, &mut cache, &commands);
        assert_eq!(
            all.iter().map(|(set, _)| *set).collect::<Vec<_>>(),
            [0, 1, 2, EXTRA_SET_BASE]
        );
        let held = all[3].1;
        // Any dirty set binds the extra set again: the one its array holds.
        bind(&mut updater, STORAGE_SET, &buffers[2]);
        let storage = update(&mut updater, &mut cache, &commands);
        assert_eq!(storage.len(), 2);
        assert_eq!(storage[0].0, STORAGE_SET);
        assert_eq!(storage[1], (EXTRA_SET_BASE, held));
        assert!(update(&mut updater, &mut cache, &commands).is_empty());
        // Changed elements return the set; a new one is written while the
        // command buffer still uses the old one.
        updater
            .set_array_elements(0, 0, elements(1).into_iter().map(Ok), &mut cache)
            .unwrap();
        let changed = update(&mut updater, &mut cache, &commands);
        assert_eq!(changed.len(), 1);
        assert_ne!(changed[0].1, held);
        // Once that command buffer completed, returned sets are reused in
        // the order they were used.
        updater.signal_command_buffer_change();
        drop(commands);
        let commands = Commands::new(&queue, 1).unwrap();
        updater
            .set_array_elements(0, 0, elements(0).into_iter().map(Ok), &mut cache)
            .unwrap();
        let renewed = update(&mut updater, &mut cache, &commands);
        assert_eq!(renewed.last(), Some(&(EXTRA_SET_BASE, held)));
        // Bound to other references, the binding no longer holds the array:
        // its changes write nothing.
        updater
            .set_binding(EXTRA_SET_BASE, 0, elements(0).into_iter().map(Ok))
            .unwrap();
        update(&mut updater, &mut cache, &commands);
        updater
            .set_array_elements(0, 0, elements(1).into_iter().map(Ok), &mut cache)
            .unwrap();
        assert!(update(&mut updater, &mut cache, &commands).is_empty());
        drop((commands, cache, program, upload_domain, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
