//! Bank 0 of a compute program whose control section packs its bindings.
use super::{COMPUTE, Dispatch, DrawState, QueueDrawState};
use crate::program::compute_bank::{
    ComputeBank, GROUP_HEADER_BYTES, HANDLE_BYTES, PUSH_BLOCKS, PUSH_BYTES, PackedBank,
};
use crate::release::family::{
    BUFFER_DESCRIPTOR_BYTES, HandleBinding, HandleBuffer, SEPARATE_SAMPLER_BINDINGS,
    SEPARATE_TEXTURE_BINDINGS,
};
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::DriverRange;

const GROUP_OFFSET: usize =
    jinnxd_shader::PACKED_GROUP_COUNT_WORDS.start as usize * size_of::<u32>();
const MAX_BYTES: usize = GROUP_HEADER_BYTES
    + PUSH_BLOCKS * PUSH_BYTES
    + (super::UNIFORM_BINDINGS + super::STORAGE_BINDINGS) * BUFFER_DESCRIPTOR_BYTES
    + (super::TEXTURE_BINDINGS
        + SEPARATE_TEXTURE_BINDINGS
        + SEPARATE_SAMPLER_BINDINGS
        + super::IMAGE_BINDINGS)
        * HANDLE_BYTES;

/// Each queue owns the argument bindings. The executor keeps one packed copy for the
/// active queue and layout and uploads only the length declared by the program.
pub(super) struct PackedConstants {
    bytes: [u8; MAX_BYTES],
    size: usize,
    /// The last upload: its epoch, the group counts it holds (none after an indirect dispatch
    /// that did not copy them) and its range.
    upload: Option<(u64, Option<[u32; 3]>, DriverRange)>,
}
impl Default for PackedConstants {
    fn default() -> Self {
        Self {
            bytes: [0; MAX_BYTES],
            size: 0,
            upload: None,
        }
    }
}
impl PackedConstants {
    pub(super) fn invalidate(&mut self) {
        self.size = 0;
        self.upload = None;
    }

    pub(super) fn prepare(&mut self, queue: &QueueDrawState, handles: HandleBuffer) {
        if self.size == 0
            && let ComputeBank::Packed(layout) = queue.programs.compute_bank
        {
            self.size = layout.aligned_size();
            queue.pack_compute(layout, handles, &mut self.bytes[..self.size]);
        }
    }

    pub(super) fn bank(&self, stage: usize) -> Option<&[u8]> {
        (stage == COMPUTE && self.size != 0).then(|| &self.bytes[..self.size])
    }
}
impl QueueDrawState {
    fn pack_compute(&self, layout: PackedBank, handles: HandleBuffer, bytes: &mut [u8]) {
        // Each push block's padding and the fourth word of a range descriptor read as zero.
        bytes.fill(0);
        let aligned_size = bytes.len() as u32;
        bytes[..GROUP_OFFSET].copy_from_slice(&aligned_size.to_le_bytes());
        let mut at = GROUP_HEADER_BYTES;
        for (&words, data) in layout.push_words.iter().zip(&self.compute_push) {
            let len = usize::from(words) * 4;
            bytes[at..at + len].copy_from_slice(&data[..len]);
            at += len.next_multiple_of(16);
        }
        for (start, end, ranges) in [
            (
                layout.uniforms,
                layout.storage,
                self.uniforms[COMPUTE].as_slice(),
            ),
            (
                layout.storage,
                layout.textures,
                self.storage[COMPUTE].as_slice(),
            ),
        ] {
            let descriptors = bytes[usize::from(start)..usize::from(end)]
                .chunks_exact_mut(BUFFER_DESCRIPTOR_BYTES);
            for (descriptor, &range) in descriptors.zip(ranges) {
                if let Some((address, size)) = range {
                    descriptor[..8].copy_from_slice(&address.to_le_bytes());
                    descriptor[8..12].copy_from_slice(&(size as u32).to_le_bytes());
                }
            }
        }
        let words = &self.handles[COMPUTE].words;
        for (start, end, binding) in [
            (
                layout.textures,
                layout.separate_textures,
                HandleBinding::Combined,
            ),
            (
                layout.separate_textures,
                layout.samplers,
                HandleBinding::SeparateTexture,
            ),
            (
                layout.samplers,
                layout.images,
                HandleBinding::SeparateSampler,
            ),
        ] {
            let entries =
                bytes[usize::from(start)..usize::from(end)].chunks_exact_mut(HANDLE_BYTES);
            let handle_words = handles
                .handle_words(binding)
                .step_by(handles.stride_words());
            for (entry, word) in entries.zip(handle_words) {
                entry[..4].copy_from_slice(&words[word].to_le_bytes());
            }
        }
        let images = bytes[usize::from(layout.images)..usize::from(layout.end)]
            .chunks_exact_mut(size_of::<u32>());
        for (word, handle) in images.zip(&words[handles.handle_words(HandleBinding::Image)]) {
            word.copy_from_slice(&handle.to_le_bytes());
        }
    }
}
impl DrawState {
    /// The packed bank for `dispatch`. A program that does not read its group counts
    /// (`reads_group_counts`) takes the epoch's last upload whatever counts it holds.
    pub(super) fn packed_compute_constants(
        &mut self,
        dispatch: Dispatch,
        reads_group_counts: bool,
    ) -> Result<DriverRange, HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before dispatch");
        let epoch = recorder.epoch();
        let packed = &mut self.packed_compute;
        let groups = match dispatch {
            Dispatch::Direct { groups } => Some(groups),
            Dispatch::Indirect { .. } => None,
        };
        if let Some((last_epoch, last_groups, range)) = packed.upload
            && last_epoch == epoch
            && (!reads_group_counts || (groups.is_some() && groups == last_groups))
        {
            return Ok(range);
        }
        let bytes = &mut packed.bytes[..packed.size];
        if let Some(groups) = groups {
            for (word, group) in bytes[GROUP_OFFSET..GROUP_HEADER_BYTES]
                .chunks_exact_mut(4)
                .zip(groups)
            {
                word.copy_from_slice(&group.to_le_bytes());
            }
        }
        let range = recorder.upload(bytes)?;
        if let Dispatch::Indirect { commands } = dispatch
            && reads_group_counts
        {
            recorder.copy_buffer(
                commands,
                &DriverRange {
                    offset: range.offset + GROUP_OFFSET as u64,
                    size: commands.size,
                    ..range
                },
            );
        } else {
            packed.upload = Some((epoch, groups, range));
        }
        Ok(range)
    }
}
