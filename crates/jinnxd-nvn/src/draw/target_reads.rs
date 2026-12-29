//! The bound render targets that a draw reads as textures. Vulkan orders such a read behind
//! earlier writes of the attachment only through a barrier outside the rendering instance, and
//! lets a draw read an attachment it writes only where the instance declares a feedback loop,
//! so the recorder learns which bound targets the following draws read.
//!
//! A draw reads a target when a handle word its shaders read holds a handle that names a texture
//! pool slot registered with the target's surface. Each such slot has a bit. A handle change
//! tests it and keeps each stage's count of bound handles that name one; a draw looks at its
//! shaders' handle words only for a stage whose count is not zero. Handles a shader computes,
//! reads from guest memory or holds as constants are not seen: none of them is a bound handle
//! word, so seeing them takes a walk of every draw's shaders.
use super::{DrawState, cold_slots::SlotBits};
use crate::release::family::STAGES;
use jinnxd_shader::{Stage, spirv::ShaderMetadata};
use jinnxd_vulkan::{compute::LinkedProgram, driver::TargetSet};

/// The color targets and the depth target.
const ATTACHMENTS: usize = super::COLOR_TARGETS + 1;

#[derive(Default)]
pub(super) struct BoundTargetReads {
    /// The surfaces of the bound targets, by attachment.
    surfaces: smallvec::SmallVec<[(u32, TargetSet); ATTACHMENTS]>,
    /// The texture pool slots registered with one of `surfaces`, as bits and as a list.
    slots: SlotBits,
    listed: Vec<(u32, u32)>,
    /// Whether `slots` follows `surfaces` and the registrations.
    slots_current: bool,
    /// The bound handles of each stage that name a slot of `slots`, where `counted`. A counted
    /// stage implies current slots.
    named: [u32; STAGES],
    counted: [bool; STAGES],
    /// The reads the recorder holds.
    declared: TargetSet,
}

impl BoundTargetReads {
    /// A slot's registration changed: the slots and the counts follow at the next draw.
    pub(super) fn registrations_changed(&mut self) {
        self.slots_current = false;
        self.counted = [false; STAGES];
    }
    /// The bound handles or the bound texture pool were replaced.
    pub(super) fn handles_replaced(&mut self) {
        self.counted = [false; STAGES];
    }
    /// A bound handle of NVN stage `stage` changed from `previous` to `handle`, with texture pool
    /// `pool` bound.
    pub(super) fn handle_changed(
        &mut self,
        stage: usize,
        pool: Option<u32>,
        [previous, handle]: [u32; 2],
        mask: u32,
    ) {
        if !self.counted[stage] {
            return;
        }
        let Some(pool) = pool else {
            return;
        };
        let names = |handle: u32| u32::from(handle != 0 && self.slots.is_set(pool, handle & mask));
        self.named[stage] = self.named[stage] + names(handle) - names(previous);
    }
}

impl DrawState {
    /// The recorder's targets were set to the images of `attachments`, which empties the reads
    /// it holds.
    pub(crate) fn targets_bound(&mut self, attachments: impl Iterator<Item = (u32, TargetSet)>) {
        let reads = &mut self.target_reads;
        reads.surfaces.clear();
        for (image, attachment) in attachments {
            if let Some(surface) = self.images.listed_surface(image) {
                reads.surfaces.push((surface, attachment));
            }
        }
        reads.registrations_changed();
        reads.declared = TargetSet::default();
    }
    /// Tells the recorder which bound targets a draw of `program` with `stages` reads as
    /// textures, where that differs from what it holds.
    pub(super) fn declare_target_reads(
        &mut self,
        program: &LinkedProgram,
        stages: &[(usize, Stage)],
    ) {
        self.list_target_slots();
        let mut reads = TargetSet::default();
        if !self.target_reads.listed.is_empty() {
            for &(nvn, stage) in stages {
                if !self.target_reads.counted[nvn] {
                    self.count_target_handles(nvn);
                }
                if self.target_reads.named[nvn] != 0
                    && let Some(metadata) = program.guest_metadata(stage)
                {
                    reads.insert(self.stage_target_reads(nvn, metadata));
                }
            }
        }
        if reads != self.target_reads.declared {
            self.target_reads.declared = reads;
            self.recorder().set_target_reads(reads);
        }
    }
    /// Sets the bits of the slots registered with the bound targets' surfaces, where the targets
    /// or a registration changed.
    fn list_target_slots(&mut self) {
        let reads = &mut self.target_reads;
        if reads.slots_current {
            return;
        }
        for (pool, slot) in reads.listed.drain(..) {
            reads.slots.clear(pool, slot);
        }
        for &(surface, _) in &reads.surfaces {
            for &(pool, slot) in self.images.named_slots(surface) {
                reads.slots.set(pool, slot);
                reads.listed.push((pool, slot));
            }
        }
        reads.slots_current = true;
    }
    /// Counts NVN stage `nvn`'s bound handles that name a slot of a bound target.
    fn count_target_handles(&mut self, nvn: usize) {
        let mask = self.family.encoding.texture_id_mask;
        let reads = &mut self.target_reads;
        reads.named[nvn] = self.queue.texture_pool.map_or(0, |pool| {
            self.queue.handles[nvn]
                .texture_words(self.family.handles)
                .filter(|&(_, handle)| handle != 0 && reads.slots.is_set(pool, handle & mask))
                .count() as u32
        });
        reads.counted[nvn] = true;
    }
    /// The bound targets that the handle words NVN stage `nvn` reads with `metadata` name.
    fn stage_target_reads(&self, nvn: usize, metadata: &ShaderMetadata) -> TargetSet {
        let mut reads = TargetSet::default();
        let Some(pool) = self.queue.texture_pool else {
            return reads;
        };
        let mask = self.family.encoding.texture_id_mask;
        let handle_reads = metadata
            .pool_texture_reads
            .iter()
            .filter_map(|reads| reads.handles.as_deref())
            .flatten();
        for read in handle_reads {
            let words = read.words();
            if words.is_empty()
                || words
                    .iter()
                    .any(|word| u16::from(word.slot) != self.family.handles.slot)
            {
                continue;
            }
            let handle = words.iter().fold(0, |handle, word| {
                handle | self.queue.handles[nvn].word(word.word as usize)
            });
            let index = handle & mask;
            if handle == 0 || !self.target_reads.slots.is_set(pool, index) {
                continue;
            }
            let surface = self
                .descriptors
                .texture(pool, index)
                .and_then(|registration| self.images.listed_surface(registration.texture.image));
            for &(target, attachment) in &self.target_reads.surfaces {
                if Some(target) == surface {
                    reads.insert(attachment);
                }
            }
        }
        reads
    }
}
