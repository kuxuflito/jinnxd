//! Parts ended inside an epoch. At a cut point the recorder thread ends the open part when its
//! active time, the wall time since it began less the time the thread waited on the ring, pays
//! for its submission, and the GPU needs work:
//! - the GPU is idle, every part handed over ran, and either the part's active time is past the
//!   submit thread's smoothed submission time (capped at `IDLE_KICKSTART_NANOS`) or the recorder
//!   thread is about to park on an empty ring;
//! - the GPU is about to run dry, the part handed over before the last one ran, and the
//!   part's active time is past `RECORDING_PER_SUBMIT` times the smoothed submission time, so a
//!   busy GPU gets large parts with at most one in flight.
//!
//! A pipelined part holds at least `RECORDING_PER_SUBMIT` submission times of recording, so the
//! submit thread stays well behind the recording it submits. The cut points are the thread
//! finding the ring empty, a dispatch, a barrier, and every `DRAWS_PER_CHECK`th draw. The active
//! time is read first. The GPU's progress is a word in host memory that the last command of
//! every part writes (`Parts::ran`), so a cut point asks no kernel. A cut ends the part as an
//! epoch's end does; the next part sends its state, rendering and reports again.
//!
//! The kernel runs each submission as one job, and amdgpu resets the device when a job runs
//! past its timeout, two seconds by default. A game's load converts and loads tens of thousands
//! of textures at once, so texture work is bounded per job (`TextureWork`). A part ends before
//! texture work once its texture work reached the bound, and the submit thread joins a part to
//! a batch only while the batch's texture work stays within it. A job's texture work therefore
//! exceeds the bound only by the one piece of work a part records past it: one ASTC plane, one
//! image load or one block-linear load. An epoch's last part, at `parts::PLACES`, takes the rest
//! of its epoch.
//!
//! A part also ends before texture work once it reads its share of the transfer staging, and
//! wherever the executor waits for a chunk that only the open part keeps (`staging`). It ends
//! before a pool heap takes another version once it bound its share of them (`heap`).
use super::{Recorder, parts};
use crate::{Error, Result};
use ash::vk;
use jinnxd_common::host_time::HostInstant;
use std::time::Duration;

/// How many times the smoothed submission time a part records before it may end inside an epoch
/// while the GPU still runs an earlier part. A larger ratio makes fewer and longer parts: fewer
/// submissions, while the GPU, once it finishes the earlier part, starts the recorded work later.
const RECORDING_PER_SUBMIT: u64 = 3;
/// Cap on how long an open part records while the GPU is idle before cutting to start the GPU
/// early and shrink the frame-start idle bubble.
const IDLE_KICKSTART_NANOS: u64 = 120_000;
/// Draws between two cut points inside a pass.
const DRAWS_PER_CHECK: u32 = 16;
/// Texels a job's ASTC conversions decode and encode at most, past the one piece of work that
/// reaches the bound; their cost is per texel. On an RX 6800M a texel costs up to about 1.05 ns
/// (a load of few large planes), so 2^27 texels take about 140 ms there, and a card fourteen
/// times slower stays under a two-second timeout.
const CONVERTED_TEXELS_PER_JOB: u64 = 1 << 27;
/// Bytes a job's image loads copy and its block-linear loads read at most, past the one piece of
/// work that reaches the bound. A copy from host memory moves about 10 GB/s over PCIe 4.0 x16,
/// so 2 GiB is about 200 ms; no measured load reached this bound, so the rate is an estimate.
const LOADED_BYTES_PER_JOB: u64 = 2 << 30;

/// The texture work of a part or a batch: texels its ASTC conversions write, and bytes its image
/// loads copy, its fills of all-zero ASTC planes write, its loads of CPU-converted ASTC planes
/// copy and its block-linear loads read.
#[derive(Clone, Copy, Default)]
pub(super) struct TextureWork {
    texels: u64,
    bytes: u64,
}
impl TextureWork {
    pub(super) fn new(texels: u64, bytes: u64) -> Self {
        Self { texels, bytes }
    }
    /// The work of both.
    pub(super) fn joined(self, other: Self) -> Self {
        Self {
            texels: self.texels + other.texels,
            bytes: self.bytes + other.bytes,
        }
    }
    /// Whether the work reached the bound of one job.
    pub(super) fn reached_bound(self) -> bool {
        self.texels >= CONVERTED_TEXELS_PER_JOB || self.bytes >= LOADED_BYTES_PER_JOB
    }
    /// Whether the work stays within the bound of one job.
    pub(super) fn within_bound(self) -> bool {
        self.texels <= CONVERTED_TEXELS_PER_JOB && self.bytes <= LOADED_BYTES_PER_JOB
    }
}

/// The recorder thread's state for cuts.
pub(super) struct Cuts {
    /// The place of the open part among its epoch's parts.
    place: u32,
    /// The timeline values of the last two parts handed over, older first.
    handed: [u64; 2],
    /// When the open part began.
    started: HostInstant,
    /// How long the thread waited on the ring since the open part began.
    waited: Duration,
    /// Draws left until the next draw that is a cut point.
    draws: u32,
    /// The texture work recorded since the last part was handed over.
    texture_work: TextureWork,
}
impl Default for Cuts {
    fn default() -> Self {
        Self {
            place: 0,
            handed: [0; 2],
            started: HostInstant::now(),
            waited: Duration::ZERO,
            draws: DRAWS_PER_CHECK,
            texture_work: TextureWork::default(),
        }
    }
}
impl Cuts {
    /// Starts measuring the new part's recording time.
    pub(super) fn part_started(&mut self) {
        self.started = HostInstant::now();
        self.waited = Duration::ZERO;
        self.draws = DRAWS_PER_CHECK;
    }
    /// The open part is its epoch's last: no part of the epoch follows it.
    pub(super) fn at_last_place(&self) -> bool {
        self.place == parts::PLACES
    }
    /// The open part recorded `work`.
    pub(super) fn texture_work(&mut self, work: TextureWork) {
        self.texture_work = self.texture_work.joined(work);
    }
    /// The texture work of the part handed over now, which the next part starts without.
    pub(super) fn take_texture_work(&mut self) -> TextureWork {
        std::mem::take(&mut self.texture_work)
    }
    /// The executor ended the epoch: the next part is its epoch's first.
    pub(super) fn epoch_ended(&mut self) {
        self.place = 0;
    }
    /// The timeline value of the open part, of epoch `epoch`. An epoch's last part signals a higher
    /// one, so the part completed once the timeline reaches this value.
    pub(super) fn open_part_value(&self, epoch: u64) -> u64 {
        parts::part_value(epoch, self.place)
    }
    /// A part with timeline value `value` went to the submit thread.
    pub(super) fn handed(&mut self, value: u64) {
        self.handed = [self.handed[1], value];
    }
    /// The timeline value of the last part handed over.
    pub(super) fn last_handed(&self) -> u64 {
        self.handed[1]
    }
    /// The thread waited `time` on an empty ring.
    pub(super) fn waited(&mut self, time: Duration) {
        self.waited += time;
    }
}

impl Recorder {
    /// Records the write of the open part's value `value` into the progress word, the part's
    /// last command, after the barrier that ends its work.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering, after the part's end barrier.
    pub(super) unsafe fn write_progress(&self, command: vk::CommandBuffer, value: u64) {
        let word = self.submitter.parts.progress_word();
        let low = value as u32;
        // SAFETY: The word is a 4-byte transfer-destination buffer that lives as long as the
        // timeline, past every part (`Parts`); markers and fills record outside rendering.
        unsafe {
            match &self.value_writes {
                super::reports::ValueWrites::Markers(markers) => {
                    (markers.fp().cmd_write_buffer_marker_amd)(
                        command,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        word,
                        0,
                        low,
                    )
                }
                super::reports::ValueWrites::Transfer => {
                    self.device.raw.cmd_fill_buffer(command, word, 0, 4, low);
                }
            }
        }
    }
    /// The cut point of an empty ring, where the thread also publishes the completion of the
    /// epochs the GPU ran.
    pub(super) fn ring_empty(&mut self) -> Result<()> {
        self.submitter.parts.refresh_completed()?;
        self.cut_point()
    }
    /// Ends the open part before the recorder thread parks when the GPU has already run every
    /// part handed over, so recorded work does not sit unsubmitted while the GPU is idle.
    pub(super) fn cut_if_gpu_idle(&mut self) -> Result<()> {
        if self.open.is_some()
            && !self.failed
            && !self.cuts.at_last_place()
            && self.submitter.parts.ran(self.cuts.handed[1])
        {
            self.cut()?;
        }
        Ok(())
    }
    /// A cut point: ends the open part inside its epoch when both measures hold.
    pub(super) fn cut_point(&mut self) -> Result<()> {
        if self.cut_due()? {
            self.cut()?;
        }
        Ok(())
    }
    /// Counts a draw; every `DRAWS_PER_CHECK`th is a cut point, before the draw records.
    #[inline]
    pub(super) fn draw_cut_point(&mut self) -> Result<()> {
        self.cuts.draws -= 1;
        if self.cuts.draws != 0 {
            return Ok(());
        }
        self.cuts.draws = DRAWS_PER_CHECK;
        self.cut_point()
    }
    /// Whether the open part ends here.
    pub(super) fn cut_due(&mut self) -> Result<bool> {
        if self.open.is_none() || self.failed || self.cuts.at_last_place() {
            return Ok(false);
        }
        let submit = self.submitter.parts.submit_nanos();
        if submit == 0 {
            return Ok(false);
        }
        let active_ns = self
            .cuts
            .started
            .elapsed()
            .saturating_sub(self.cuts.waited)
            .as_nanos();
        if active_ns <= u128::from(submit.min(IDLE_KICKSTART_NANOS)) {
            return Ok(false);
        }
        if active_ns <= u128::from(RECORDING_PER_SUBMIT.saturating_mul(submit)) {
            return Ok(self.submitter.parts.ran(self.cuts.handed[1]));
        }
        Ok(self.submitter.parts.ran(self.cuts.handed[0]))
    }
    /// The cut point before texture work: ends the open part when its texture work reached the
    /// bound of one job, or when it reads its share of the transfer staging, which returns once the
    /// part completes. An epoch's last part has no part after it and takes the rest.
    pub(super) fn texture_work_point(&mut self) -> Result<()> {
        if self.open.is_some()
            && !self.failed
            && !self.cuts.at_last_place()
            && (self.cuts.texture_work.reached_bound() || self.part_read_its_staging())
        {
            self.cut()?;
        }
        Ok(())
    }
    /// The timeline value of the part that holds the last command sent: the open part, the next
    /// one while clears wait for it, or the last one handed over. An epoch's last part signals a
    /// higher value than the one its place names.
    pub(super) fn newest_part(&self) -> u64 {
        if self.open.is_some() || self.targets.has_pending_clears() {
            self.cuts.open_part_value(self.handed + 1)
        } else {
            self.cuts.last_handed()
        }
    }
    /// Ends the open part because it used up `limit`, which the next part has anew. An
    /// epoch's last part has no part after it.
    pub(super) fn cut_full_part(&mut self, limit: &'static str) -> Result<()> {
        if self.cuts.at_last_place() {
            return Err(Error::DeviceLimit(limit));
        }
        self.cut()
    }
    /// Ends the open part inside its epoch; the next call that records begins the next part.
    pub(super) fn cut(&mut self) -> Result<()> {
        let value = self.cuts.open_part_value(self.epoch);
        self.cuts.place += 1;
        self.hand_part(value, false)
    }
}
