//! The launch records of mesh draws whose task workgroup count the GPU reads from a word in
//! the game's memory. Vulkan reads x, y and z from a record; the game supplies only x. Each
//! count word a recent draw read has a slot: a record whose y and z are one and into whose x
//! the word is copied.
//!
//! A copy cannot record inside a rendering instance, so one copy, which ends the instance,
//! stages the words of the draw that needs it and of the slots that follow it. A slot follows
//! a leading slot when a draw of it missed right after that slot's copy, at its stamp: a copy
//! of the leader at that point would have served it. A slot follows several leaders when its
//! word is drawn at several points of a frame, and stops following one whose copies no draw of
//! it read in this or the previous present. A later draw of a slot reads its record without a
//! copy while its word was copied at the current stamp.
//!
//! The stamp advances wherever the recorder may record work that writes buffer memory: each
//! `Recorder::end_rendering`, which precedes every transfer, dispatch, report pass and part end,
//! and a report value written inside rendering. A record staged at a stamp therefore holds the
//! word that a copy at any later draw of that stamp would read, except for shader stores of
//! draws, which the copy need not see unless the game orders them before indirect parameter
//! reads. Only the game's indirect-data barrier does, and it advances the stamp when a draw that
//! may write buffer memory was recorded since the last advance; the game's other barriers leave
//! it. The part's end advances it too, so a record serves only draws of the part that copied it.
use super::{BufferIndex, DriverRange, Recorder, images};
use crate::{Result, gal::BufferAccess, graphics::DrawCommand};
use ash::vk;
use smallvec::SmallVec;

/// The buffer index of the launch records, after the transfer scratch.
const LAUNCH_RECORDS: u32 = images::RESERVED_BUFFERS;
/// Buffer indices below this one name the recorder's own buffers.
pub(super) const RESERVED_BUFFERS: u32 = LAUNCH_RECORDS + 1;
/// The count words with a launch record: room for the few dozen a frame of a game reads.
pub(super) const SLOTS: usize = 64;
const RECORD_BYTES: u64 = size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u64;
const COUNT_BYTES: u64 = size_of::<u32>() as u64;
const RECORDS_BYTES: u64 = RECORD_BYTES * SLOTS as u64;

/// The earlier writes a barrier orders before later reads of mesh counts.
#[derive(Clone, Copy)]
pub(super) enum CountOrder {
    /// Every write: the recorder's own full barrier.
    AllWrites,
    /// The draws' shader stores: the game's indirect-data ordering.
    DrawStores,
    /// None: the game's other orderings, which leave indirect parameter reads unordered.
    Unordered,
}

/// The first `size` bytes of slot `slot`'s launch record.
fn record(slot: usize, size: u64) -> DriverRange {
    DriverRange {
        buffer: BufferIndex::new(LAUNCH_RECORDS),
        offset: slot as u64 * RECORD_BYTES,
        size,
    }
}

/// One bit per slot.
type SlotSet = u64;
const _: () = assert!(SLOTS <= SlotSet::BITS as usize);

fn bit(slot: usize) -> SlotSet {
    1 << slot
}

#[derive(Clone, Copy, Default)]
struct Slot {
    /// The count word the record's x is copied from; none until a draw names one.
    source: Option<DriverRange>,
    /// The stamp of the last copy of the word; zero before the first.
    copied: u64,
    /// The draw that last used the slot; the least recent slot is reassigned first.
    draw: u64,
}

/// The slots of the launch records, which slots each slot's staging copies too, and the stamp
/// the copies are current at.
pub(super) struct MeshCounts {
    slots: [Slot; SLOTS],
    /// Advances each time work that may write buffer memory may be recorded next; starts at one.
    stamp: u64,
    draws: u64,
    /// The stamp and leading slot of the last staging copy. Every copy advances the stamp, so
    /// a record current at the stamp was copied by this one.
    batch: Option<(u64, usize)>,
    /// By leading slot, the slots its staging copies too.
    followers: [SlotSet; SLOTS],
    /// By leading slot, the followers a draw read from its copy, or that joined, in this
    /// present and in the previous one. A follower in neither stops following.
    served: [SlotSet; SLOTS],
    served_before: [SlotSet; SLOTS],
    /// A draw that may write buffer memory was recorded since the stamp last advanced.
    draw_writes: bool,
}
impl Default for MeshCounts {
    fn default() -> Self {
        Self {
            slots: [Slot::default(); SLOTS],
            stamp: 1,
            draws: 0,
            batch: None,
            followers: [0; SLOTS],
            served: [0; SLOTS],
            served_before: [0; SLOTS],
            draw_writes: false,
        }
    }
}
impl MeshCounts {
    /// Work that may write buffer memory may follow: no staged word is current.
    pub(super) fn buffer_writes_follow(&mut self) {
        self.stamp += 1;
        self.draw_writes = false;
    }
    /// A draw that may write buffer memory was recorded.
    pub(super) fn draw_writes_buffers(&mut self) {
        self.draw_writes = true;
    }
    /// A barrier orders the earlier writes `order` names before later count reads. Transfers,
    /// dispatches and reports advance the stamp themselves, so of a game's indirect-data
    /// barrier only the draws' stores since the last advance matter.
    pub(super) fn barrier(&mut self, order: CountOrder) {
        match order {
            CountOrder::AllWrites => self.buffer_writes_follow(),
            CountOrder::DrawStores if self.draw_writes => self.buffer_writes_follow(),
            CountOrder::DrawStores | CountOrder::Unordered => {}
        }
    }
    /// The game presented a frame: followers no draw read through two presents stop
    /// following.
    pub(super) fn presented(&mut self) {
        for leader in 0..SLOTS {
            self.followers[leader] &= self.served[leader] | self.served_before[leader];
            self.served_before[leader] = self.served[leader];
            self.served[leader] = 0;
        }
    }
    /// Buffer `buffer` leaves the table: no slot copies from it until a draw names it again.
    pub(super) fn buffer_released(&mut self, buffer: BufferIndex) {
        for index in 0..SLOTS {
            if self.slots[index]
                .source
                .is_some_and(|source| source.buffer == buffer)
            {
                self.slots[index].source = None;
                self.unlink(index);
            }
        }
    }
    /// Slot `index` takes another word or none: it follows no slot, and no slot follows it.
    fn unlink(&mut self, index: usize) {
        for sets in [
            &mut self.followers,
            &mut self.served,
            &mut self.served_before,
        ] {
            sets[index] = 0;
            for set in sets.iter_mut() {
                *set &= !bit(index);
            }
        }
        if self.batch.is_some_and(|(_, leader)| leader == index) {
            self.batch = None;
        }
    }
    /// The slot of count word `count`, drawn now: the slot that holds it, else the least
    /// recently drawn one, given the word.
    fn draw(&mut self, count: DriverRange) -> usize {
        self.draws += 1;
        let index = match self
            .slots
            .iter()
            .position(|slot| slot.source == Some(count))
        {
            Some(index) => index,
            None => {
                let index = (0..SLOTS)
                    .min_by_key(|&index| {
                        let slot = &self.slots[index];
                        (slot.source.is_some(), slot.draw)
                    })
                    .expect("there are slots");
                self.unlink(index);
                self.slots[index] = Slot {
                    source: Some(count),
                    ..Slot::default()
                };
                index
            }
        };
        self.slots[index].draw = self.draws;
        index
    }
    /// Whether slot `index` holds its word at the current stamp; a draw reading it serves the
    /// batch that copied it.
    fn current(&mut self, index: usize) -> bool {
        if self.slots[index].copied != self.stamp {
            return false;
        }
        if let Some((_, leader)) = self.batch {
            self.served[leader] |= bit(index);
        }
        true
    }
    /// The words to stage for a draw of slot `index` that missed, each with the bytes of its
    /// record that receive it: its own and its followers'. A miss right after a batch, at its
    /// stamp, makes the slot a follower of that batch's leader.
    fn staged(&mut self, index: usize) -> SmallVec<[(DriverRange, DriverRange); SLOTS]> {
        if let Some((stamp, leader)) = self.batch
            && stamp == self.stamp
        {
            self.followers[leader] |= bit(index);
            self.served[leader] |= bit(index);
        }
        let followers = self.followers[index];
        (0..SLOTS)
            .filter(|&slot| slot == index || followers & bit(slot) != 0)
            .filter_map(|slot| Some((self.slots[slot].source?, record(slot, COUNT_BYTES))))
            .collect()
    }
    /// Slot `index` staged `copies` at the current stamp.
    fn copied(&mut self, index: usize, copies: &[(DriverRange, DriverRange)]) {
        for (_, record) in copies {
            self.slots[(record.offset / RECORD_BYTES) as usize].copied = self.stamp;
        }
        self.batch = Some((self.stamp, index));
    }
}

impl Recorder {
    /// The draw of mesh tasks whose x count is the 32-bit word `count` when the GPU reaches it
    /// in command order, from the word's launch record, staged first unless it is current.
    pub(super) fn counted_mesh_tasks(
        &mut self,
        count: DriverRange,
    ) -> Result<DrawCommand<DriverRange>> {
        let slot = self.mesh_counts.draw(count);
        if !self.mesh_counts.current(slot) {
            self.stage_counts(slot)?;
        }
        Ok(DrawCommand::MeshTasksIndirect {
            commands: record(slot, RECORD_BYTES),
        })
    }
    /// Copies the word of slot `slot` and of the slots it leads into their records, with one
    /// copy command per source buffer after one end of rendering.
    #[cold]
    fn stage_counts(&mut self, slot: usize) -> Result<()> {
        if self.buffers.find(LAUNCH_RECORDS).is_none() {
            self.create_launch_records()?;
        }
        let mut copies = self.mesh_counts.staged(slot);
        copies.sort_unstable_by_key(|(source, _)| source.buffer);
        let command = self.begin_copies(&copies)?;
        self.mesh_counts.copied(slot, &copies);
        let records = self
            .use_buffer(BufferIndex::new(LAUNCH_RECORDS))
            .inner
            .handle;
        for group in copies.chunk_by(|(a, _), (b, _)| a.buffer == b.buffer) {
            let source = self.use_buffer(group[0].0.buffer).inner.handle;
            let regions: SmallVec<[vk::BufferCopy; SLOTS]> = group
                .iter()
                .map(|(source, record)| vk::BufferCopy {
                    src_offset: source.offset,
                    dst_offset: record.offset,
                    size: COUNT_BYTES,
                })
                .collect();
            // SAFETY: Outside rendering, after the barrier `begin_copies` orders; the regions
            // write distinct records, and the table keeps both buffers until the part completes.
            unsafe {
                self.device
                    .raw
                    .cmd_copy_buffer(command, source, records, &regions);
            }
        }
        Ok(())
    }
    /// Creates the launch records with y and z of one, which the one-dimensional guest launch
    /// leaves to the driver.
    #[cold]
    fn create_launch_records(&mut self) -> Result<()> {
        let buffer = self
            .domain
            .allocate_gal_buffer(RECORDS_BYTES, BufferAccess::ADDRESSED_DEVICE_MEMORY)?;
        self.buffers.insert(LAUNCH_RECORDS, buffer);
        self.fill_buffer(
            &DriverRange {
                buffer: BufferIndex::new(LAUNCH_RECORDS),
                offset: 0,
                size: RECORDS_BYTES,
            },
            1,
        )
    }
}
