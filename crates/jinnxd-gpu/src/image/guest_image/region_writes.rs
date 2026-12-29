//! The GPU writes to a surface that its storage lacks.
//!
//! The executor numbers the GPU writes in command order and logs each under the regions of the
//! surface it reaches, one per level and layer. A save stores the regions whose newest write it
//! can read and the storage lacks. It leaves every other region as it is, so a CPU store there
//! stays.
//!
//! One entry covers the later commands of its epoch that write through the same binding. A save
//! inside the epoch therefore stores the region as far as the timeline had got, and a later one
//! stores it again until the epoch is complete, with the snapshot of the earlier one, so a CPU
//! store the game made there after an event inside the epoch stays.
use super::{
    SurfaceSave,
    spans::{Spans, intersection, merged},
    write_batches::WriteBatch,
};
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::driver::Parts;
use smallvec::SmallVec;
use std::{
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, PoisonError, atomic::Ordering},
};

/// A GPU write to a region, or several of one batch.
struct RegionWrite {
    /// The count of the surface's entries, which tells a block target's copy from the write it
    /// carries.
    sequence: u64,
    number: u64,
    /// The number of the newest write so far that replaced every texel of the region.
    whole: u64,
    batch: WriteBatch,
}

/// The GPU writes to one region.
#[derive(Default)]
struct RegionWrites {
    /// The writes since the newest completed one, and that one.
    writes: SmallVec<[RegionWrite; 2]>,
    /// The sequence and number of the newest write the storage took.
    stored: (u64, u64),
    /// The timeline value the storage took it at.
    stored_through: u64,
}
impl RegionWrites {
    /// Whether the storage holds every command of `write`.
    fn is_stored(&self, write: &RegionWrite, parts: &Parts) -> bool {
        write.sequence < self.stored.0
            || write.sequence == self.stored.0
                && parts.holds_epoch(self.stored_through, write.batch.epoch)
    }
    /// The texels of `region`, whose storage is `bytes`, as `write` and the commands through
    /// timeline value `through` leave them.
    fn texels(
        &self,
        (region, bytes): (u32, Range<usize>),
        write: &RegionWrite,
        through: u64,
    ) -> RegionTexels {
        RegionTexels {
            region,
            bytes: bytes.start as u64..bytes.end as u64,
            sequence: write.sequence,
            number: write.number,
            whole: write.whole,
            whole_is_stored: write.whole <= self.stored.1,
            through,
        }
    }
}

#[derive(Default)]
struct Writes {
    regions: Vec<RegionWrites>,
    /// The number of the newest write.
    newest: u64,
    entries: u64,
}
impl Writes {
    fn region(&mut self, region: u32) -> &mut RegionWrites {
        let index = region as usize;
        if self.regions.len() <= index {
            self.regions.resize_with(index + 1, Default::default);
        }
        &mut self.regions[index]
    }
    /// Logs a write of `batch` to `region`. `numbers` makes its number and whole number from those
    /// of the write before.
    fn add(
        &mut self,
        region: u32,
        batch: &WriteBatch,
        parts: &Parts,
        numbers: impl FnOnce((u64, u64)) -> (u64, u64),
    ) {
        self.entries += 1;
        let sequence = self.entries;
        let writes = &mut self.region(region).writes;
        let newest = writes.last();
        let (number, whole) = numbers(newest.map_or((0, 0), |write| (write.number, write.whole)));
        if newest.is_some_and(|newest| newest.batch.is_same(batch)) {
            writes.pop();
        } else {
            let completed = writes
                .iter()
                .rposition(|write| write.batch.is_completed(parts));
            writes.drain(..completed.unwrap_or(0));
        }
        writes.push(RegionWrite {
            sequence,
            number,
            whole,
            batch: batch.clone(),
        });
    }
}

/// A region's texels in an image or a staged readback.
#[derive(Clone)]
pub(super) struct RegionTexels {
    region: u32,
    /// The region's bytes in the storage.
    pub(super) bytes: Range<u64>,
    /// The sequence and number of the newest write they hold.
    sequence: u64,
    pub(super) number: u64,
    /// The number of the newest write that replaced all of them.
    pub(super) whole: u64,
    /// Whether the storage took that write before.
    pub(super) whole_is_stored: bool,
    /// The timeline value whose commands they hold.
    through: u64,
}
impl RegionTexels {
    /// Whether the newest write replaced all of them.
    pub(super) fn is_whole(&self) -> bool {
        self.whole == self.number
    }
}

/// Which texels of its regions a GPU write replaces.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReplacedTexels {
    /// All of them, or those a draw picks: a draw counts as replacing its whole target.
    All,
    /// It can leave some as they were.
    Some,
}

/// The log of a surface's GPU writes. The executor adds them, and saves on other threads read
/// them and record what they stored. No other lock is taken while it is held.
#[derive(Default)]
pub(super) struct WriteLog(Mutex<Writes>);

impl WriteLog {
    fn lock(&self) -> MutexGuard<'_, Writes> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The number of the newest write.
    pub(super) fn newest(&self) -> u64 {
        self.lock().newest
    }
    /// The newest epoch with a write; zero without one.
    fn newest_epoch(&self) -> u64 {
        let writes = self.lock();
        let newest = writes
            .regions
            .iter()
            .filter_map(|region| region.writes.last());
        newest.map(|write| write.batch.epoch).max().unwrap_or(0)
    }
    /// The regions of the surface of `layout` whose newest write in the image the storage lacks.
    /// The image is read once the timeline reached `through`: later writes that completed before
    /// the read are in it too.
    pub(super) fn unstored(
        &self,
        (layout, parts): (&TextureLayout, &Parts),
        through: u64,
    ) -> SmallVec<[RegionTexels; 1]> {
        let writes = self.lock();
        (0..)
            .zip(&writes.regions)
            .filter_map(|(region, writes)| {
                let write = writes
                    .writes
                    .iter()
                    .rev()
                    .find(|write| write.batch.is_in_image(through, parts))
                    .filter(|write| !writes.is_stored(write, parts))?;
                let through = match write.batch.is_completed(parts) {
                    true => through.max(Parts::end_of(write.batch.epoch)),
                    false => through,
                };
                let bytes = layout.region(region as usize)?;
                Some(writes.texels((region, bytes), write, through))
            })
            .collect()
    }
    /// Whether the storage lacks a write as the parts through timeline value `through` leave it.
    pub(super) fn lacks_through(&self, through: u64, parts: &Parts) -> bool {
        self.lock().regions.iter().any(|region| {
            let mut writes = region.writes.iter().rev();
            let write = writes.find(|write| write.batch.is_in_image(through, parts));
            write.is_some_and(|write| {
                !region.is_stored(write, parts)
                    && (region.stored.0, region.stored_through) < (write.sequence, through)
            })
        })
    }
    /// The written regions of the surface of `layout` with their newest writes, for texels
    /// staged at the end of an epoch, at timeline value `through`.
    pub(super) fn staged(
        &self,
        layout: &TextureLayout,
        through: u64,
    ) -> SmallVec<[RegionTexels; 1]> {
        let writes = self.lock();
        (0..)
            .zip(&writes.regions)
            .filter_map(|(region, writes)| {
                let bytes = layout.region(region as usize)?;
                let write = writes.writes.last()?;
                Some(writes.texels((region, bytes), write, through))
            })
            .collect()
    }
    /// Those of the staged `texels` that the storage still lacks.
    pub(super) fn lacking(&self, texels: &[RegionTexels]) -> SmallVec<[RegionTexels; 1]> {
        let mut writes = self.lock();
        texels
            .iter()
            .filter_map(|texels| {
                let region = writes.region(texels.region);
                let is_newer =
                    (texels.sequence, texels.through) > (region.stored.0, region.stored_through);
                is_newer.then(|| RegionTexels {
                    whole_is_stored: texels.whole <= region.stored.1,
                    ..texels.clone()
                })
            })
            .collect()
    }
    /// The storage of the regions outside `texels` with a write that the storage lacks, which
    /// the image may hold by now.
    pub(super) fn unstored_beside(
        &self,
        (layout, parts): (&TextureLayout, &Parts),
        texels: &[RegionTexels],
    ) -> Spans {
        let writes = self.lock();
        let regions = (0..).zip(&writes.regions).filter_map(|(region, writes)| {
            let newest = writes.writes.last()?;
            if writes.is_stored(newest, parts)
                || texels.iter().any(|texels| texels.region == region)
            {
                return None;
            }
            let bytes = layout.region(region as usize)?;
            Some(bytes.start as u64..bytes.end as u64)
        });
        merged(regions)
    }
    /// The storage took `texels`, except the bytes in `pending`: a region with one of those is
    /// stored again.
    pub(super) fn stored(&self, texels: &[RegionTexels], pending: &[Range<u64>]) {
        let mut writes = self.lock();
        for texels in texels {
            let lacking = |pending| !intersection(&texels.bytes, pending).is_empty();
            if pending.iter().any(lacking) {
                continue;
            }
            let region = writes.region(texels.region);
            if (texels.sequence, texels.through) > (region.stored.0, region.stored_through) {
                region.stored = (texels.sequence, texels.number);
                region.stored_through = texels.through;
            }
        }
    }
    /// The storage holds every command of every write so far.
    pub(super) fn all_stored(&self) {
        for region in &mut self.lock().regions {
            if let Some(newest) = region.writes.last() {
                region.stored = (newest.sequence, newest.number);
                region.stored_through = Parts::end_of(newest.batch.epoch);
            }
        }
    }
    /// Whether the storage took the newest write to every region, as far as the timeline had got.
    pub(super) fn has_stored_newest(&self) -> bool {
        self.lock().regions.iter().all(|region| {
            let newest = region.writes.last();
            newest.is_none_or(|write| write.sequence <= region.stored.0)
        })
    }
}

impl SurfaceSave {
    /// Commands of `batch` write the image: GPU write `number` in command order, to the texels
    /// `replaced` of `regions`.
    pub fn written(
        &self,
        (batch, number): (&WriteBatch, u64),
        regions: impl Iterator<Item = u32>,
        replaced: ReplacedTexels,
    ) {
        {
            let mut writes = self.writes.lock();
            writes.newest = number;
            for region in regions {
                writes.add(region, batch, &self.parts, |before| {
                    let whole = match replaced {
                        ReplacedTexels::All => number,
                        ReplacedTexels::Some => before.1,
                    };
                    (number, whole)
                });
            }
        }
        self.rewritten(batch.epoch);
    }
    /// Commands of `batch` bring the texels of the newest writes to `regions` into the image,
    /// which a target of another layout held. A save that ran since the draws that wrote them
    /// left them out, and can have counted the epoch of the draws as stored.
    pub fn copied_from_target(
        self: &Arc<Self>,
        regions: impl Iterator<Item = u32>,
        batch: &WriteBatch,
    ) {
        {
            let mut writes = self.writes.lock();
            for region in regions {
                writes.add(region, batch, &self.parts, |before| before);
            }
        }
        self.rewritten(batch.epoch);
        if !self.is_armed() {
            // Follows the write's epoch: a save in progress sees that, or this outlasts its reset.
            self.incomplete.store(true, Ordering::SeqCst);
            self.open_saves.list(self);
        }
    }
    /// The newest epoch with a GPU write to the image. Unlike `follow`, it counts no loads.
    pub fn newest_write_epoch(&self) -> u64 {
        self.writes.newest_epoch()
    }
    /// The copy of the storage outlasts the write (`cpu_stores`), unless another surface stored
    /// texels since or still has older ones to store: a save cannot tell a texel that the write
    /// gave the value it had from one it left to that surface.
    fn rewritten(&self, epoch: u64) {
        if self.order.takes_others() {
            self.changed();
        }
        self.follow(epoch);
    }
}
