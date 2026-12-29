//! Performance metrics: the per-frame entry buffer, its history and the
//! guest's performance output.
//!
//! Frames use the guest's byte layout. A frame is a header, one entry per voice,
//! effect, sub mix and sink plus one, and 100 detail entries. Version 1
//! (before REV5) uses 24-byte headers and 16-byte entries; version 2 uses
//! 48-byte headers and 24-byte entries.
//!
//! The current frame and the history slots have separate owners. Generation
//! opens the current frame's entries and the performance commands of the
//! executing quantum write their times and the entry count into it
//! ([`PerformanceFrame`], DSP state). The next generation copies the frame into
//! the history, and each Update copies the unread history frames to the guest
//! ([`PerformanceManager`], server state), so an Update never reads the frame a
//! quantum is writing.
use super::storage::allocate;
use super::{RenderFault, RendererConfiguration, UpdateOutput};

const MAGIC: u32 = 0x4652_4550;
/// Detail entries per frame.
const DETAIL_MAX: usize = 100;
/// Offset of the header's entry count, which every end command increments.
const ENTRY_COUNT: usize = 4;
const DETAIL_COUNT: usize = 8;
const NEXT_OFFSET: usize = 12;
const TOTAL_TIME: usize = 16;
const VOICE_DROP_COUNT: usize = 20;
/// Version 2 header fields.
const RENDERING_TICKS: usize = 24;
const FRAME_INDEX: usize = 32;
const RUNNING_BEHIND: usize = 36;
/// Entry and detail fields.
const START_TIME: usize = 4;
const PROCESSING_TIME: usize = 8;
const ENTRY_TYPE: usize = 12;
const DETAIL_ENTRY_TYPE: usize = 13;

/// The node kind an entry measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EntryType {
    Voice = 1,
    SubMix = 2,
    FinalMix = 3,
    Sink = 4,
}

/// The part of a node a detail entry measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DetailType {
    PcmInt16 = 1,
    Adpcm = 2,
    VolumeRamp = 3,
    BiquadFilter = 4,
    Mix = 5,
    Delay = 6,
    Aux = 7,
    Reverb = 8,
    Reverb3d = 9,
    PcmFloat = 10,
    Limiter = 11,
    CaptureBuffer = 12,
    Compressor = 13,
}

/// Where a performance command writes in the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EntryAddress {
    start: u32,
    processing: u32,
}

/// The frame the current quantum records: entries generation opened and the
/// times its performance commands write.
#[derive(Debug)]
pub(super) struct PerformanceFrame {
    version2: bool,
    buffer: Vec<u8>,
    entries_per_frame: usize,
    /// The node whose voice and mix details this quantum records, taken from
    /// the manager when the frame starts.
    detail_target: i32,
    entry_index: usize,
    detail_index: usize,
}

/// The history of recorded frames and the node an Update selected for
/// details.
#[derive(Debug)]
pub(super) struct PerformanceManager {
    version2: bool,
    /// One slot per configured metric frame, then the 12 trailing bytes the
    /// guest's performance buffer size includes.
    history: Vec<u8>,
    frame_size: usize,
    entries_per_frame: usize,
    history_frames: usize,
    detail_target: i32,
    history_write: usize,
    history_read: usize,
    frame_index: u32,
}

fn header_size(version2: bool) -> usize {
    if version2 { 48 } else { 24 }
}

/// Entries and details have the same size in both versions.
fn entry_size(version2: bool) -> usize {
    if version2 { 24 } else { 16 }
}

fn read(buffer: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(buffer[offset..offset + 4].try_into().unwrap())
}

fn write(buffer: &mut [u8], offset: usize, value: i32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

impl PerformanceManager {
    /// The manager and current frame of a configuration with metric frames.
    /// The caller has validated that the work buffer holds the performance
    /// buffer.
    pub fn new(
        config: RendererConfiguration,
    ) -> Result<Option<(Self, PerformanceFrame)>, RenderFault> {
        if config.performance_frame_count == 0 {
            return Ok(None);
        }
        let version2 = config.supports_revision(5);
        // The entry count is a signed 32-bit sum; a sum that wraps negative
        // faults.
        let entries_per_frame = usize::try_from(
            config
                .voice_count
                .wrapping_add(config.effect_count)
                .wrapping_add(config.sub_mix_count)
                .wrapping_add(config.sink_count)
                .wrapping_add(1) as i32,
        )
        .map_err(|_| RenderFault::InputRange)?;
        let frame_size =
            header_size(version2) + entry_size(version2) * (entries_per_frame + DETAIL_MAX);
        let history_frames = config.performance_frame_count as usize;
        let length = frame_size
            .checked_mul(history_frames + 1)
            .and_then(|length| length.checked_add(12))
            .ok_or(RenderFault::InputRange)?;
        Ok(Some((
            Self {
                version2,
                history: allocate(length - frame_size, 0)?,
                frame_size,
                entries_per_frame,
                history_frames,
                detail_target: 0,
                history_write: 0,
                history_read: 0,
                frame_index: 0,
            },
            PerformanceFrame {
                version2,
                buffer: allocate(frame_size, 0)?,
                entries_per_frame,
                detail_target: 0,
                entry_index: 0,
                detail_index: 0,
            },
        )))
    }

    /// Selects the node whose voice and mix details later quanta record.
    pub fn set_target(&mut self, node: i32) {
        self.detail_target = node;
    }

    /// Moves the current frame into the history before a quantum generates
    /// commands, with the previous quantum's dropped voice count and rendering
    /// start tick, and starts a new frame.
    pub fn tap_frame(
        &mut self,
        frame: &mut PerformanceFrame,
        running_behind: bool,
        voice_drop_count: u32,
        ticks: u64,
    ) {
        let target = self.history_write;
        self.history_write = (self.history_write + 1) % self.history_frames;
        let slot = self.frame_size * target;
        let history = &mut self.history[slot..slot + self.frame_size];
        history.copy_from_slice(&frame.buffer);
        let index = self.frame_index;
        self.frame_index = self.frame_index.checked_add(1).unwrap_or(0);
        history[VOICE_DROP_COUNT..VOICE_DROP_COUNT + 4]
            .copy_from_slice(&voice_drop_count.to_le_bytes());
        if self.version2 {
            history[RUNNING_BEHIND] = u8::from(running_behind);
            history[RENDERING_TICKS..RENDERING_TICKS + 8].copy_from_slice(&ticks.to_le_bytes());
            history[FRAME_INDEX..FRAME_INDEX + 4].copy_from_slice(&index.to_le_bytes());
        }
        frame.entry_index = 0;
        frame.detail_index = 0;
        frame.detail_target = self.detail_target;
        write(&mut frame.buffer, ENTRY_COUNT, 0);
        write(&mut frame.buffer, DETAIL_COUNT, 0);
    }

    fn details_offset(&self) -> usize {
        header_size(self.version2) + entry_size(self.version2) * self.entries_per_frame
    }

    /// Copies unread history frames to the guest's performance output and
    /// returns the bytes used.
    ///
    /// Each copied frame keeps its entries and details with a nonzero start or
    /// processing time, followed by a zero header when room remains. A frame
    /// is copied only when it fits with a second header. Because details count
    /// as entries, a frame with more counted entries than entry slots faults
    /// after the entries before it were written; this matches the recorded
    /// runs.
    pub fn copy_histories(&mut self, output: &mut dyn UpdateOutput) -> Result<u32, RenderFault> {
        let length = output.size();
        if length == 0 {
            return Ok(0);
        }
        let header_size = header_size(self.version2);
        let entry_size = entry_size(self.version2);
        let mut next = 0usize;
        while self.history_read != self.history_write {
            if next >= length {
                break;
            }
            let slot = self.frame_size * self.history_read;
            let entry_count = read(&self.history, slot + ENTRY_COUNT);
            let detail_count = read(&self.history, slot + DETAIL_COUNT);
            let required = (header_size as i32)
                .wrapping_add((entry_size as i32).wrapping_mul(entry_count))
                .wrapping_add((entry_size as i32).wrapping_mul(detail_count))
                .wrapping_add(header_size as i32);
            if ((length - next) as i64) < i64::from(required) {
                break;
            }
            let header_at = next;
            next += header_size;
            let mut total = 0i32;
            let mut entries = 0i32;
            for index in 0..entry_count.max(0) as usize {
                if index >= self.entries_per_frame {
                    return Err(RenderFault::IndexRange("performance entry"));
                }
                let base = slot + header_size + entry_size * index;
                if let Some(processing) = self.copy_entry(base, next, output)? {
                    next += entry_size;
                    entries += 1;
                    total = total.wrapping_add(processing);
                }
            }
            let mut details = 0i32;
            for index in 0..detail_count.max(0) as usize {
                if index >= DETAIL_MAX {
                    return Err(RenderFault::IndexRange("performance detail"));
                }
                let base = slot + self.details_offset() + entry_size * index;
                if self.copy_entry(base, next, output)?.is_some() {
                    next += entry_size;
                    details += 1;
                }
            }
            let mut header = [0; 48];
            let header = &mut header[..header_size];
            header.copy_from_slice(&self.history[slot..slot + header_size]);
            header[..4].copy_from_slice(&MAGIC.to_le_bytes());
            header[TOTAL_TIME..TOTAL_TIME + 4].copy_from_slice(&total.to_le_bytes());
            header[NEXT_OFFSET..NEXT_OFFSET + 4].copy_from_slice(&(next as i32).to_le_bytes());
            header[ENTRY_COUNT..ENTRY_COUNT + 4].copy_from_slice(&entries.to_le_bytes());
            header[DETAIL_COUNT..DETAIL_COUNT + 4].copy_from_slice(&details.to_le_bytes());
            output.write(header_at, header)?;
            self.history_read = (self.history_read + 1) % self.history_frames;
        }
        if next < length && length - next >= header_size {
            output.write(next, &[0; 48][..header_size])?;
        }
        Ok(next as u32)
    }

    /// Copies an entry with a nonzero time and returns its processing time.
    fn copy_entry(
        &self,
        base: usize,
        target: usize,
        output: &mut dyn UpdateOutput,
    ) -> Result<Option<i32>, RenderFault> {
        let start = read(&self.history, base + START_TIME);
        let processing = read(&self.history, base + PROCESSING_TIME);
        if start == 0 && processing == 0 {
            return Ok(None);
        }
        output.write(
            target,
            &self.history[base..base + entry_size(self.version2)],
        )?;
        Ok(Some(processing))
    }
}

impl PerformanceFrame {
    pub fn is_target(&self, node: i32) -> bool {
        self.detail_target == node
    }

    /// Opens the next entry of the current frame. A final mix whose id field
    /// was changed before REV7 is also generated as a sub mix and can run past
    /// the entries, which faults.
    pub fn entry(&mut self, entry_type: EntryType, node: i32) -> Result<EntryAddress, RenderFault> {
        if self.entry_index >= self.entries_per_frame {
            return Err(RenderFault::IndexRange("performance entry"));
        }
        let size = entry_size(self.version2);
        let base = header_size(self.version2) + size * self.entry_index;
        self.buffer[base..base + size].fill(0);
        write(&mut self.buffer, base, node);
        self.buffer[base + ENTRY_TYPE] = entry_type as u8;
        self.entry_index += 1;
        Ok(address(base))
    }

    /// Opens the next detail entry, or `None` once the frame holds 100.
    pub fn detail(
        &mut self,
        detail: DetailType,
        entry_type: EntryType,
        node: i32,
    ) -> Option<EntryAddress> {
        if self.detail_index >= DETAIL_MAX {
            return None;
        }
        let size = entry_size(self.version2);
        let base =
            header_size(self.version2) + size * self.entries_per_frame + size * self.detail_index;
        self.buffer[base..base + size].fill(0);
        write(&mut self.buffer, base, node);
        self.buffer[base + ENTRY_TYPE] = detail as u8;
        self.buffer[base + DETAIL_ENTRY_TYPE] = entry_type as u8;
        self.detail_index += 1;
        Some(address(base))
    }

    /// A start command: the time since processing started, in microseconds.
    pub fn start(&mut self, entry: EntryAddress, elapsed_ns: u64) {
        write(
            &mut self.buffer,
            entry.start as usize,
            (elapsed_ns / 1000) as i32,
        );
    }

    /// An end command: the time since the entry's start and one more counted
    /// entry. Detail entries also count in the header's entry count; the
    /// detail count stays zero.
    pub fn end(&mut self, entry: EntryAddress, elapsed_ns: u64) {
        let start = read(&self.buffer, entry.start as usize);
        write(
            &mut self.buffer,
            entry.processing as usize,
            ((elapsed_ns / 1000) as i32).wrapping_sub(start),
        );
        let count = read(&self.buffer, ENTRY_COUNT);
        write(&mut self.buffer, ENTRY_COUNT, count.wrapping_add(1));
    }
}

fn address(base: usize) -> EntryAddress {
    EntryAddress {
        start: (base + START_TIME) as u32,
        processing: (base + PROCESSING_TIME) as u32,
    }
}
