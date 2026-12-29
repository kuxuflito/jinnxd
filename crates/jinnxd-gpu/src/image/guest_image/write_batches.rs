//! Which submissions hold the GPU writes that saves read.
//!
//! The executor records a write before it sends the write's commands, so it cannot know their part
//! yet. The writes it records in one epoch between two sends share a batch, whose part becomes known
//! with the send. The executor sends before every release inside an epoch that can let the CPU see
//! a write.
use super::loads::SentPart;
use jinnxd_vulkan::driver::{DriverRecorder, PartState, Parts};

/// The GPU writes registered in one epoch between two sends. The part of the later send holds
/// their commands. A target registers its write once for several draws, so later commands of the
/// epoch can belong to the write as well; only the end of the epoch holds all of them.
#[derive(Clone)]
pub struct WriteBatch {
    pub(super) epoch: u64,
    part: SentPart,
}
impl WriteBatch {
    pub(super) fn is_same(&self, other: &Self) -> bool {
        self.part.is_same(&other.part)
    }
    /// Whether the writes completed. The timeline counts no part as completed before its whole
    /// epoch is, so this holds for every command of the epoch.
    pub(super) fn is_completed(&self, parts: &Parts) -> bool {
        parts.state(Parts::end_of(self.epoch)) == PartState::Completed
    }
    /// Whether the commands registered before the send were submitted.
    pub(super) fn is_submitted(&self, parts: &Parts) -> bool {
        self.part.state(parts).1 != PartState::Unsubmitted || self.is_completed(parts)
    }
    /// Whether an image holds the writes once the timeline reached `through`.
    pub(super) fn is_in_image(&self, through: u64, parts: &Parts) -> bool {
        parts.holds_epoch(through, self.epoch)
            || self.part.state(parts).0 <= through
            || self.is_completed(parts)
    }
}

/// The batch of the writes the executor recorded since its last send, if it recorded any.
#[derive(Default)]
pub struct UnsentWrites(Option<WriteBatch>);
impl UnsentWrites {
    /// The batch of a write recorded now, in epoch `epoch`. The batch of an epoch that ended
    /// without a send needs no part: the end of the epoch holds its writes.
    pub fn batch(&mut self, epoch: u64) -> &WriteBatch {
        self.0.take_if(|batch| batch.epoch != epoch);
        self.0.get_or_insert_with(|| WriteBatch {
            epoch,
            part: SentPart::unsent(),
        })
    }
    /// The commands of the writes recorded so far were sent to `recorder`. Call it before a
    /// release inside the epoch can let the CPU see the writes.
    pub fn send(&mut self, recorder: &mut DriverRecorder) {
        if let Some(batch) = self.0.take() {
            batch.part.publish(recorder);
        }
    }
}
