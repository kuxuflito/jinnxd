//! What a pool heap's descriptors are kept in: update-after-bind descriptor sets, or host-mapped
//! `VK_EXT_descriptor_buffer` buffers. Each keeps a shadow of every descriptor the heap holds and
//! creates and writes the versions the heap's draws bind.
use super::super::descriptor_buffer::{write_address_descriptor, write_image_descriptor};
use crate::{
    Device, Result,
    capabilities::MAX_DESCRIPTOR_BYTES,
    descriptor_pool::{DescriptorAllocator, PersistentSet},
    graphics::MemoryAllocationDomain,
    resources::Buffer,
};
use ash::vk;
use std::{ops::Range, sync::Arc};

/// The descriptors of a heap's binding: their type and count.
#[derive(Clone, Copy)]
pub(super) struct HeapBinding {
    pub(super) kind: vk::DescriptorType,
    pub(super) count: u32,
}

/// One descriptor of a heap: an image or sampler, or a texel buffer.
#[derive(Clone, Copy)]
pub(in super::super) enum HeapDescriptor {
    Image(vk::DescriptorImageInfo),
    TexelBuffer(TexelBufferDescriptor),
}

/// A texel buffer descriptor: its view, which descriptor sets take, and the device address,
/// size and format of its bytes, which descriptor buffers take. A null view shows no buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct TexelBufferDescriptor {
    pub(in super::super) view: vk::BufferView,
    pub(in super::super) address: u64,
    pub(in super::super) size: u64,
    pub(in super::super) format: vk::Format,
}
impl TexelBufferDescriptor {
    pub(in super::super) const NULL: Self = Self {
        view: vk::BufferView::null(),
        address: 0,
        size: 0,
        format: vk::Format::UNDEFINED,
    };
}

/// Writes the descriptor bytes of `descriptor` as `kind` into `dst`.
fn write_heap_descriptor(
    device: &Device,
    kind: vk::DescriptorType,
    descriptor: &HeapDescriptor,
    dst: &mut [u8],
) {
    match descriptor {
        HeapDescriptor::Image(info) => write_image_descriptor(device, kind, info, dst),
        HeapDescriptor::TexelBuffer(texel) => {
            let range = (texel.view != vk::BufferView::null()).then_some((
                texel.address,
                texel.size,
                texel.format,
            ));
            write_address_descriptor(device, kind, range, dst);
        }
    }
}

/// One kind of heap storage.
pub(super) trait HeapStorage {
    type Version;
    /// Makes room in the shadow for the descriptors before `end`, `missing` where none is
    /// written.
    fn reserve(&mut self, end: usize, missing: HeapDescriptor);
    /// Stores `descriptor` at `index` of the shadow, unless the heap wrote `index` before
    /// (`written`) and the shadow holds `descriptor` there; returns whether it stored it.
    fn store(
        &mut self,
        device: &Device,
        binding: HeapBinding,
        element: (usize, &HeapDescriptor),
        written: bool,
    ) -> bool;
    /// A version for `binding`, holding nothing yet.
    fn create(
        &self,
        domain: &MemoryAllocationDomain,
        binding: HeapBinding,
    ) -> Result<Self::Version>;
    /// Writes the shadow's descriptors at `range` into `version`.
    fn write(
        &self,
        device: &Device,
        binding: HeapBinding,
        version: &Self::Version,
        range: Range<usize>,
    ) -> Result<()>;
    /// Writes the shadow's first `len` descriptors, the ones the heap wrote, and the rest the
    /// shadow holds, into a new `version`.
    fn write_all(
        &self,
        device: &Device,
        binding: HeapBinding,
        version: &Self::Version,
        len: usize,
    ) -> Result<()>;
}

/// The descriptors a set heap wrote, in the form its binding's writes take.
pub(super) enum SetDescriptors {
    Images(Vec<vk::DescriptorImageInfo>),
    TexelBuffers(Vec<vk::BufferView>),
}
impl SetDescriptors {
    /// The descriptors of a binding of `kind`, room for `count`.
    pub(super) fn of(kind: vk::DescriptorType, count: u32) -> Self {
        let count = count as usize;
        match kind {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                Self::TexelBuffers(Vec::with_capacity(count))
            }
            _ => Self::Images(Vec::with_capacity(count)),
        }
    }
}

/// Update-after-bind descriptor sets of the heap's set layout, and the descriptors the heap wrote.
pub(super) struct SetStorage {
    pub(super) descriptors: SetDescriptors,
    pub(super) layout: Arc<DescriptorAllocator>,
    pub(super) set_number: u32,
}
impl HeapStorage for SetStorage {
    type Version = PersistentSet;
    fn reserve(&mut self, end: usize, missing: HeapDescriptor) {
        match (&mut self.descriptors, missing) {
            (SetDescriptors::Images(images), HeapDescriptor::Image(info)) => {
                images.resize(end, info);
            }
            (SetDescriptors::TexelBuffers(views), HeapDescriptor::TexelBuffer(texel)) => {
                views.resize(end, texel.view);
            }
            _ => unreachable!("a heap descriptor of another binding kind"),
        }
    }
    fn store(
        &mut self,
        _: &Device,
        _: HeapBinding,
        (index, descriptor): (usize, &HeapDescriptor),
        written: bool,
    ) -> bool {
        match (&mut self.descriptors, descriptor) {
            (SetDescriptors::Images(images), HeapDescriptor::Image(info)) => {
                if written && same_descriptor(&images[index], info) {
                    return false;
                }
                images[index] = *info;
            }
            (SetDescriptors::TexelBuffers(views), HeapDescriptor::TexelBuffer(texel)) => {
                if written && views[index] == texel.view {
                    return false;
                }
                views[index] = texel.view;
            }
            _ => unreachable!("a heap descriptor of another binding kind"),
        }
        true
    }
    fn create(
        &self,
        domain: &MemoryAllocationDomain,
        binding: HeapBinding,
    ) -> Result<PersistentSet> {
        PersistentSet::new(
            domain.device(),
            (
                self.layout.set_layout(self.set_number),
                self.layout.pool_heaps(),
            ),
            binding.kind,
            binding.count,
        )
    }
    fn write(
        &self,
        device: &Device,
        binding: HeapBinding,
        version: &PersistentSet,
        range: Range<usize>,
    ) -> Result<()> {
        let update = vk::WriteDescriptorSet::default()
            .dst_set(version.handle)
            .dst_binding(0)
            .dst_array_element(range.start as u32)
            .descriptor_type(binding.kind);
        let update = match &self.descriptors {
            SetDescriptors::Images(images) => update.image_info(&images[range]),
            SetDescriptors::TexelBuffers(views) => update.texel_buffer_view(&views[range]),
        };
        // SAFETY: The set completed its last use, or no pending command reads the
        // written descriptors; the live descriptors fit its array.
        unsafe { device.raw.update_descriptor_sets(&[update], &[]) };
        Ok(())
    }
    fn write_all(
        &self,
        device: &Device,
        binding: HeapBinding,
        version: &PersistentSet,
        len: usize,
    ) -> Result<()> {
        self.write(device, binding, version, 0..len)
    }
}

/// A descriptor buffer version of a heap and its device address.
pub(super) struct HeapBuffer {
    buffer: Buffer,
    pub(super) address: u64,
}
impl HeapBuffer {
    pub(super) fn new(
        domain: &MemoryAllocationDomain,
        bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        let buffer = domain.descriptor_buffer(bytes, usage)?;
        let address = buffer.device_address()?;
        Ok(Self { buffer, address })
    }
}

/// Host-mapped descriptor buffers and the raw descriptor bytes of every slot of the heap.
pub(super) struct BufferStorage {
    /// Host shadow of raw descriptor bytes (`count * stride`) for fast diffing and rotation.
    /// Every slot holds a descriptor from the heap's addition on, the missing one where the
    /// heap wrote none, and every version is created from it whole.
    pub(super) raw: Vec<u8>,
    pub(super) stride: usize,
    pub(super) usage: vk::BufferUsageFlags,
}
impl BufferStorage {
    /// Fills every slot of the shadow and of `version` with `missing`.
    pub(super) fn fill_missing(
        &mut self,
        device: &Device,
        binding: HeapBinding,
        version: &HeapBuffer,
        missing: HeapDescriptor,
    ) -> Result<()> {
        let mut bytes = [0u8; MAX_DESCRIPTOR_BYTES];
        let bytes = &mut bytes[..self.stride];
        write_heap_descriptor(device, binding.kind, &missing, bytes);
        self.raw.clear();
        self.raw.reserve(binding.count as usize * self.stride);
        for _ in 0..binding.count {
            self.raw.extend_from_slice(bytes);
        }
        version.buffer.write_at(0, &self.raw)
    }
}
impl HeapStorage for BufferStorage {
    type Version = HeapBuffer;
    fn reserve(&mut self, _: usize, _: HeapDescriptor) {}
    fn store(
        &mut self,
        device: &Device,
        binding: HeapBinding,
        (index, descriptor): (usize, &HeapDescriptor),
        written: bool,
    ) -> bool {
        let stride = self.stride;
        let mut tmp = [0u8; MAX_DESCRIPTOR_BYTES];
        write_heap_descriptor(device, binding.kind, descriptor, &mut tmp[..stride]);
        let dst = &mut self.raw[index * stride..(index + 1) * stride];
        if written && dst == &tmp[..stride] {
            return false;
        }
        dst.copy_from_slice(&tmp[..stride]);
        true
    }
    fn create(&self, domain: &MemoryAllocationDomain, binding: HeapBinding) -> Result<HeapBuffer> {
        let total_bytes = u64::from(binding.count) * self.stride as u64;
        HeapBuffer::new(domain, total_bytes, self.usage)
    }
    fn write(
        &self,
        _: &Device,
        _: HeapBinding,
        version: &HeapBuffer,
        range: Range<usize>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let byte_start = range.start * self.stride;
        let byte_end = range.end * self.stride;
        version
            .buffer
            .write_at(byte_start as u64, &self.raw[byte_start..byte_end])
    }
    fn write_all(&self, _: &Device, _: HeapBinding, version: &HeapBuffer, _: usize) -> Result<()> {
        version.buffer.write_at(0, &self.raw)
    }
}

/// Whether two descriptors name the same view or sampler.
fn same_descriptor(a: &vk::DescriptorImageInfo, b: &vk::DescriptorImageInfo) -> bool {
    a.image_view == b.image_view && a.sampler == b.sampler && a.image_layout == b.image_layout
}
