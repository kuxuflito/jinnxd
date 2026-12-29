use super::{DeclaredView, TemplateElement, maxwell};
use crate::{
    Device, Result,
    descriptor_pool::{DescriptorAllocator, TEXTURE_SET},
    graphics::{DescriptorDeclaration, ProgramMetadata, ShaderLayout, resource::SamplerUse},
};
use ash::vk;
use std::{ops::Range, sync::Arc};

/// A program's descriptor bindings and update templates in set/binding order.
/// Allocated sets use templates writing consecutive `TemplateElement`s in
/// binding order, except texture sets using individual writes. Pushed uniform
/// sets have no template.
pub(crate) struct DescriptorTemplates {
    device: Arc<Device>,
    bindings: Vec<TemplateBinding>,
    sets: Vec<SetTemplate>,
    /// The texture set's writes when updated without a template.
    texture_writes: Option<Vec<TextureWrite>>,
}
/// One declared binding and the offset of its first element in its set's
/// template data.
#[derive(Clone, Copy)]
pub(crate) struct TemplateBinding {
    pub(crate) declaration: DescriptorDeclaration,
    pub(crate) offset: usize,
    /// The sampler use required by program metadata, if any.
    pub(super) sampler_use: Option<SamplerUse>,
    /// The view a texture or image bound here must match, derived from
    /// program metadata.
    pub(super) declared_view: Option<DeclaredView>,
}
#[derive(Default)]
struct SetTemplate {
    /// Null for the pushed uniform set and for a texture set written
    /// without a template.
    handle: vk::DescriptorUpdateTemplate,
    bindings: Range<usize>,
    elements: usize,
    /// The declared binding numbers, one bit each.
    binding_mask: Box<[u64]>,
}
/// Consecutive single-descriptor texture bindings of one type and stage
/// set, or one array binding, written by one descriptor write.
pub(crate) struct TextureWrite {
    pub(crate) binding: u32,
    pub(crate) count: u32,
    pub(crate) kind: vk::DescriptorType,
    pub(crate) offset: usize,
}
impl DescriptorTemplates {
    /// Templates for the bindings `layout` declares, against the set layouts
    /// of `allocator`; `metadata` holds the program's Maxwell resources, if
    /// it has any.
    pub(crate) fn new(
        device: &Arc<Device>,
        allocator: &DescriptorAllocator,
        layout: &ShaderLayout,
        metadata: Option<&ProgramMetadata>,
    ) -> Result<Self> {
        let mut declarations = layout.descriptors.clone();
        declarations.sort_unstable_by_key(|declaration| (declaration.set, declaration.binding));
        // Use individual texture writes on Qualcomm's proprietary driver when
        // the layout contains uniform texel buffers.
        let without_template = device.capabilities().quirks.qualcomm_proprietary
            && declarations
                .iter()
                .any(|declaration| declaration.kind == vk::DescriptorType::UNIFORM_TEXEL_BUFFER);
        let mut templates = Self {
            device: device.clone(),
            bindings: Vec::with_capacity(declarations.len()),
            sets: Vec::new(),
            texture_writes: None,
        };
        let set_count = declarations
            .last()
            .map_or(0, |declaration| declaration.set + 1);
        for set in 0..set_count {
            let start = templates.bindings.len();
            let mut offset = 0;
            for declaration in declarations
                .iter()
                .filter(|declaration| declaration.set == set)
            {
                templates.bindings.push(TemplateBinding {
                    declaration: *declaration,
                    offset,
                    sampler_use: metadata.and_then(|metadata| sampler_use(metadata, declaration)),
                    declared_view: metadata.and_then(|metadata| {
                        DeclaredView::of(metadata, declaration.set, declaration.binding)
                    }),
                });
                offset += declaration.count as usize;
            }
            let bindings = &templates.bindings[start..];
            let mut template = SetTemplate {
                bindings: start..templates.bindings.len(),
                elements: offset,
                binding_mask: binding_mask(bindings),
                ..Default::default()
            };
            if set == TEXTURE_SET && without_template {
                templates.texture_writes = Some(texture_writes(bindings));
            } else if !bindings.is_empty()
                && !allocator.pushes(set)
                && !allocator.uses_descriptor_buffer()
            {
                template.handle = create_template(device, allocator, set, bindings)?;
            }
            templates.sets.push(template);
        }
        Ok(templates)
    }
    /// The declared bindings in set and binding order.
    pub(crate) fn bindings(&self) -> &[TemplateBinding] {
        &self.bindings
    }
    /// The number of sets up to the last declared one.
    pub(crate) fn set_count(&self) -> u32 {
        self.sets.len() as u32
    }
    /// The positions in `bindings` of the bindings of `set`.
    pub(crate) fn set_bindings(&self, set: u32) -> Range<usize> {
        self.sets
            .get(set as usize)
            .map_or(0..0, |template| template.bindings.clone())
    }
    /// The number of template elements of `set`.
    pub(crate) fn set_elements(&self, set: u32) -> usize {
        self.sets
            .get(set as usize)
            .map_or(0, |template| template.elements)
    }
    /// The binding numbers `set` declares, one bit each.
    pub(crate) fn binding_mask(&self, set: u32) -> &[u64] {
        self.sets
            .get(set as usize)
            .map_or(&[], |template| &template.binding_mask)
    }
    /// The writes of the texture set when it is written without a template.
    pub(crate) fn texture_writes(&self) -> Option<&[TextureWrite]> {
        self.texture_writes.as_deref()
    }
    /// Writes the bindings of `set` into `handle`.
    ///
    /// # Safety
    /// `data` holds `set_elements(set)` aligned `TemplateElement`s, each
    /// holding its binding's validated native descriptor type. `handle` was
    /// allocated from the program's allocator for `set` and no pending
    /// command references it.
    pub(crate) unsafe fn update(
        &self,
        set: u32,
        handle: vk::DescriptorSet,
        data: *const std::ffi::c_void,
    ) {
        let template = self.sets[set as usize].handle;
        if template == vk::DescriptorUpdateTemplate::null() {
            return;
        }
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            self.device
                .raw
                .update_descriptor_set_with_template(handle, template, data);
        }
    }
}
impl Drop for DescriptorTemplates {
    fn drop(&mut self) {
        for template in &self.sets {
            if template.handle != vk::DescriptorUpdateTemplate::null() {
                // SAFETY: Updates with this template are synchronous and
                // finished; no other owner holds it.
                unsafe {
                    self.device
                        .raw
                        .destroy_descriptor_update_template(template.handle, None);
                }
            }
        }
    }
}

fn sampler_use(
    metadata: &ProgramMetadata,
    declaration: &DescriptorDeclaration,
) -> Option<SamplerUse> {
    let (set, binding) = (declaration.set, declaration.binding);
    match declaration.kind {
        vk::DescriptorType::SAMPLER => maxwell::separate_sampler_use(metadata, set, binding),
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
            maxwell::combined_sampler_use(metadata, set, binding)
        }
        _ => None,
    }
}
fn create_template(
    device: &Device,
    allocator: &DescriptorAllocator,
    set: u32,
    bindings: &[TemplateBinding],
) -> Result<vk::DescriptorUpdateTemplate> {
    let entries: Vec<_> = bindings
        .iter()
        .map(|binding| {
            vk::DescriptorUpdateTemplateEntry::default()
                .dst_binding(binding.declaration.binding)
                .descriptor_count(binding.declaration.count)
                .descriptor_type(binding.declaration.kind)
                .offset(binding.offset * size_of::<TemplateElement>())
                .stride(size_of::<TemplateElement>())
        })
        .collect();
    let set_layout = allocator.set_layout(set);
    // SAFETY: Entries name declared bindings of the allocator's set layout,
    // which outlives this program; `Drop` destroys the template.
    let template = unsafe {
        device.raw.create_descriptor_update_template(
            &vk::DescriptorUpdateTemplateCreateInfo::default()
                .descriptor_update_entries(&entries)
                .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
                .descriptor_set_layout(set_layout),
            None,
        )?
    };
    Ok(template)
}
/// The binding numbers of `bindings`, one bit each.
fn binding_mask(bindings: &[TemplateBinding]) -> Box<[u64]> {
    let words = bindings
        .last()
        .map_or(0, |last| last.declaration.binding / u64::BITS + 1);
    let mut mask = vec![0; words as usize];
    for binding in bindings {
        let binding = binding.declaration.binding;
        mask[(binding / u64::BITS) as usize] |= 1 << (binding % u64::BITS);
    }
    mask.into()
}
/// Texture write segments end at a gap, a change of type or stages, or an
/// array binding.
fn texture_writes(bindings: &[TemplateBinding]) -> Vec<TextureWrite> {
    let mut writes: Vec<TextureWrite> = Vec::new();
    let mut previous: Option<&DescriptorDeclaration> = None;
    for binding in bindings {
        let declaration = &binding.declaration;
        let extends = previous.is_some_and(|previous| {
            previous.binding + 1 == declaration.binding
                && previous.kind == declaration.kind
                && previous.stages == declaration.stages
                && previous.count == 1
                && declaration.count == 1
        });
        match writes.last_mut() {
            Some(write) if extends => write.count += 1,
            _ => writes.push(TextureWrite {
                binding: declaration.binding,
                count: declaration.count,
                kind: declaration.kind,
                offset: binding.offset,
            }),
        }
        previous = Some(declaration);
    }
    writes
}
