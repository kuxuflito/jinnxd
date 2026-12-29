use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    Read,
    Write,
    ReadWrite,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferKind {
    Uniform,
    Storage,
}
impl BufferKind {
    pub(crate) fn descriptor_type(self) -> ash::vk::DescriptorType {
        match self {
            Self::Uniform => ash::vk::DescriptorType::UNIFORM_BUFFER,
            Self::Storage => ash::vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDeclaration {
    pub set: u32,
    /// Minimum bound byte range required by fixed shader accesses.
    pub min_size: u64,
    pub kind: BufferKind,
    pub binding: u32,
    pub access: BufferAccess,
}

/// Explicit uniform/storage buffer sets and bindings, with no push constants.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComputeLayout {
    bindings: Box<[BufferDeclaration]>,
}
impl ComputeLayout {
    pub fn new(bindings: Vec<BufferDeclaration>) -> Result<Self> {
        if bindings.len() > 64
            || bindings.iter().any(|b| {
                b.set >= 4
                    || b.min_size == 0
                    || (b.kind == BufferKind::Uniform && b.access != BufferAccess::Read)
            })
            || bindings
                .windows(2)
                .any(|b| (b[0].set, b[0].binding) >= (b[1].set, b[1].binding))
        {
            return Err(Error::InvalidComputeInput(
                "buffer bindings must be unique, ordered by set/binding, in sets 0..4; uniform access is read-only",
            ));
        }
        Ok(Self {
            bindings: bindings.into_boxed_slice(),
        })
    }
    pub(super) fn within_limits(&self, limits: &ash::vk::PhysicalDeviceLimits) -> bool {
        let uniforms = self
            .bindings
            .iter()
            .filter(|d| d.kind == BufferKind::Uniform)
            .count();
        let storage = self.bindings.len() - uniforms;
        self.set_count() <= limits.max_bound_descriptor_sets as usize
            && uniforms
                <= limits
                    .max_per_stage_descriptor_uniform_buffers
                    .min(limits.max_descriptor_set_uniform_buffers) as usize
            && storage
                <= limits
                    .max_per_stage_descriptor_storage_buffers
                    .min(limits.max_descriptor_set_storage_buffers) as usize
            && self.bindings.len() <= limits.max_per_stage_resources as usize
            && self.bindings.iter().all(|d| {
                d.min_size
                    <= u64::from(match d.kind {
                        BufferKind::Uniform => limits.max_uniform_buffer_range,
                        BufferKind::Storage => limits.max_storage_buffer_range,
                    })
            })
    }
    pub(super) fn set_count(&self) -> usize {
        self.bindings.last().map_or(0, |b| b.set as usize + 1)
    }
    pub fn bindings(&self) -> &[BufferDeclaration] {
        &self.bindings
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostComputeSource {
    pub(super) words: Box<[u32]>,
    pub(super) local: [u32; 3],
    pub(super) layout: ComputeLayout,
}
impl HostComputeSource {
    /// Construct a trusted, owned Vulkan 1.1 compute module with entry `main`.
    ///
    /// # Safety
    /// The module must be valid for the Device's enabled features and match the
    /// declared local size and layout. For every dispatch admitted by this layout,
    /// all shader accesses must fit the declared minimum ranges or be bounds-checked
    /// against the bound ranges, and every physical address the module reads must lie in
    /// a buffer the caller keeps alive through the dispatch, with no undeclared resource
    /// accesses. This constructor
    /// does not validate SPIR-V or prove that resource-access contract.
    pub unsafe fn new(words: Box<[u32]>, local: [u32; 3], layout: ComputeLayout) -> Result<Self> {
        if words.len() < 5 || local.contains(&0) {
            return Err(Error::InvalidComputeInput(
                "empty module or zero local size",
            ));
        }
        Ok(Self {
            words,
            local,
            layout,
        })
    }
    /// Owned module words and declarations; excludes worker temporaries.
    pub(super) fn input_bytes(&self) -> Option<usize> {
        self.words
            .len()
            .checked_mul(size_of::<u32>())?
            .checked_add(
                self.layout
                    .bindings
                    .len()
                    .checked_mul(size_of::<BufferDeclaration>())?,
            )?
            .checked_add(size_of::<Self>())
    }
}
