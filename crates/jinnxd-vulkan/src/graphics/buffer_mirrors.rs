//! Pending CPU writes to ranges the GPU may read. A command consumes them
//! through a staging mirror of its bound range or an upload to the buffer.
use super::{
    BufferRange, NativeBuffer,
    render_access::{RenderAccess, RenderCell},
};
use crate::{Error, Result, resources::CommandBufferUse};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Weak},
};

/// A buffer's pending data, reached only through its device's
/// [`RenderAccess`].
#[derive(Default)]
pub(super) struct PendingData {
    /// Allocated on the first pending write and retained for reuse.
    state: RenderCell<Option<Box<PendingBuffer>>>,
}
pub(super) struct PendingBuffer {
    /// Pending bytes by buffer offset, sorted and neither overlapping nor
    /// adjacent, so memory follows the written bytes rather than the buffer.
    segments: Vec<Segment>,
    mirrors: HashMap<(u64, u64), BufferRange>,
    /// The command buffer whose staging holds the mirrors. Mirrors from any
    /// other command buffer are stale.
    owner: Weak<CommandBufferUse>,
}

impl PendingData {
    /// The pending data, if any ranges or mirrors remain.
    pub(super) fn get<'a>(&'a self, access: &'a mut RenderAccess) -> Option<&'a mut PendingBuffer> {
        self.state
            .rw(access)
            .as_deref_mut()
            .filter(|pending| !pending.segments.is_empty() || !pending.mirrors.is_empty())
    }
    /// Marks `bytes` at `offset` as pending and invalidates overlapping mirrors.
    pub(super) fn set(&self, access: &mut RenderAccess, offset: u64, bytes: &[u8]) -> Result<()> {
        let state = self.state.rw(access);
        let pending = state.get_or_insert_with(|| {
            Box::new(PendingBuffer {
                segments: Vec::new(),
                mirrors: HashMap::new(),
                owner: Weak::new(),
            })
        });
        let range = offset..offset + bytes.len() as u64;
        pending.write(offset, bytes)?;
        pending.invalidate(&range);
        Ok(())
    }
    /// Drops pending data and mirrors for a directly written range. Returns
    /// whether either changed.
    pub(super) fn remove(&self, access: &mut RenderAccess, offset: u64, size: u64) -> Result<bool> {
        let Some(pending) = self.get(access) else {
            return Ok(false);
        };
        let range = offset..offset + size;
        Ok(pending.remove(&range)? | pending.invalidate(&range))
    }
    /// A command writes the range: mirrors over it are stale.
    pub(super) fn invalidate(&self, access: &mut RenderAccess, offset: u64, size: u64) {
        if let Some(pending) = self.get(access) {
            pending.invalidate(&(offset..offset + size));
        }
    }
    /// Clears mirrors owned by the ending `command`, whose staging is released.
    pub(super) fn clear_mirrors(&self, access: &mut RenderAccess, command: &Arc<CommandBufferUse>) {
        if let Some(pending) = self.get(access)
            && pending.owned_by(command)
        {
            pending.mirrors.clear();
        }
    }
}
impl PendingBuffer {
    pub(super) fn overlaps(&self, range: &Range<u64>) -> bool {
        self.segments
            .iter()
            .any(|segment| overlaps(&segment.range(), range))
    }
    /// Stores `bytes` at `offset`, merging every segment it overlaps or
    /// touches into one. A write that starts inside a segment reuses that
    /// segment's bytes, so repeated writes to one range do not allocate.
    fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = offset + bytes.len() as u64;
        let first = self
            .segments
            .partition_point(|segment| segment.end() < offset);
        let last = first
            + self.segments[first..]
                .iter()
                .take_while(|segment| segment.start <= end)
                .count();
        if first < last && self.segments[first].start <= offset {
            // The write starts inside the first segment it touches: grow that
            // segment's bytes in place and fold in the segments it bridges.
            let base = self.segments[first].start;
            let length = (end.max(self.segments[last - 1].end()) - base) as usize;
            let (head, bridged) = self.segments.split_at_mut(first + 1);
            let target = &mut head[first].bytes;
            target
                .try_reserve(length.saturating_sub(target.len()))
                .map_err(|_| Error::Unsupported("pending buffer allocation"))?;
            if target.len() < length {
                target.resize(length, 0);
            }
            for segment in &bridged[..last - first - 1] {
                let at = (segment.start - base) as usize;
                target[at..at + segment.bytes.len()].copy_from_slice(&segment.bytes);
            }
            let at = (offset - base) as usize;
            target[at..at + bytes.len()].copy_from_slice(bytes);
            self.segments.drain(first + 1..last);
            return Ok(());
        }
        self.segments
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("pending buffer range metadata"))?;
        if first == last {
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(bytes.len())
                .map_err(|_| Error::Unsupported("pending buffer allocation"))?;
            owned.extend_from_slice(bytes);
            self.segments.insert(
                first,
                Segment {
                    start: offset,
                    bytes: owned,
                },
            );
            return Ok(());
        }
        let start = offset.min(self.segments[first].start);
        let merged_end = end.max(self.segments[last - 1].end());
        let mut merged = Vec::new();
        merged
            .try_reserve_exact((merged_end - start) as usize)
            .map_err(|_| Error::Unsupported("pending buffer allocation"))?;
        merged.resize((merged_end - start) as usize, 0);
        for segment in self.segments.drain(first..last) {
            let at = (segment.start - start) as usize;
            merged[at..at + segment.bytes.len()].copy_from_slice(&segment.bytes);
        }
        let at = (offset - start) as usize;
        merged[at..at + bytes.len()].copy_from_slice(bytes);
        self.segments.insert(
            first,
            Segment {
                start,
                bytes: merged,
            },
        );
        Ok(())
    }
    /// Whether this buffer has no mirrors for `command`, after discarding
    /// mirrors owned by another command buffer.
    pub(super) fn mirrorless(&mut self, command: &Arc<CommandBufferUse>) -> bool {
        self.adopt(command);
        self.mirrors.is_empty()
    }
    pub(super) fn cached(
        &mut self,
        command: &Arc<CommandBufferUse>,
        range: &Range<u64>,
    ) -> Option<BufferRange> {
        self.adopt(command);
        self.mirrors.get(&(range.start, range.end)).cloned()
    }
    pub(super) fn cache(
        &mut self,
        command: &Arc<CommandBufferUse>,
        range: Range<u64>,
        mirror: BufferRange,
    ) -> Result<()> {
        self.adopt(command);
        self.mirrors
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("buffer mirror metadata"))?;
        self.mirrors.insert((range.start, range.end), mirror);
        Ok(())
    }
    /// Fills `output` with the mapped bytes of `range`, overlaid by pending data.
    pub(super) fn fill(
        &self,
        buffer: &NativeBuffer,
        range: &Range<u64>,
        output: &mut [u8],
    ) -> Result<()> {
        buffer.read_host_mapped(range.start, output)?;
        for (start, bytes) in self.uploads(range) {
            let start = (start - range.start) as usize;
            output[start..start + bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }
    /// The pending bytes within `range`, by offset.
    pub(super) fn uploads(&self, range: &Range<u64>) -> impl Iterator<Item = (u64, &[u8])> {
        self.segments
            .iter()
            .filter(|segment| overlaps(&segment.range(), range))
            .map(|segment| {
                let start = segment.start.max(range.start);
                let end = segment.end().min(range.end);
                let at = (start - segment.start) as usize;
                (start, &segment.bytes[at..at + (end - start) as usize])
            })
    }
    pub(super) fn remove(&mut self, range: &Range<u64>) -> Result<bool> {
        self.segments
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("pending buffer range metadata"))?;
        let mut changed = false;
        let mut index = 0;
        while index < self.segments.len() {
            let pending = self.segments[index].range();
            if !overlaps(&pending, range) {
                index += 1;
                continue;
            }
            changed = true;
            let segment = &mut self.segments[index];
            match (pending.start < range.start, pending.end > range.end) {
                (true, true) => {
                    let mut tail = Vec::new();
                    tail.try_reserve_exact((pending.end - range.end) as usize)
                        .map_err(|_| Error::Unsupported("pending buffer allocation"))?;
                    tail.extend_from_slice(&segment.bytes[(range.end - pending.start) as usize..]);
                    segment
                        .bytes
                        .truncate((range.start - pending.start) as usize);
                    self.segments.insert(
                        index + 1,
                        Segment {
                            start: range.end,
                            bytes: tail,
                        },
                    );
                    break;
                }
                (true, false) => {
                    segment
                        .bytes
                        .truncate((range.start - pending.start) as usize);
                    index += 1;
                }
                (false, true) => {
                    segment.bytes.drain(..(range.end - pending.start) as usize);
                    segment.start = range.end;
                    break;
                }
                (false, false) => {
                    self.segments.remove(index);
                }
            }
        }
        Ok(changed)
    }
    /// Invalidates overlapping mirrors and returns whether any were removed.
    pub(super) fn invalidate(&mut self, range: &Range<u64>) -> bool {
        let count = self.mirrors.len();
        self.mirrors
            .retain(|&(start, end), _| !overlaps(&(start..end), range));
        count != self.mirrors.len()
    }
    fn owned_by(&self, command: &Arc<CommandBufferUse>) -> bool {
        // The weak reference keeps the owner's allocation, so no later
        // command buffer use can share its address.
        std::ptr::eq(self.owner.as_ptr(), Arc::as_ptr(command))
    }
    /// Makes `command` the owner, dropping another command buffer's mirrors.
    fn adopt(&mut self, command: &Arc<CommandBufferUse>) {
        if !self.owned_by(command) {
            self.mirrors.clear();
            self.owner = Arc::downgrade(command);
        }
    }
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Pending bytes starting at a buffer offset.
struct Segment {
    start: u64,
    bytes: Vec<u8>,
}
impl Segment {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
    fn range(&self) -> Range<u64> {
        self.start..self.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending() -> PendingBuffer {
        PendingBuffer {
            segments: Vec::new(),
            mirrors: HashMap::new(),
            owner: Weak::new(),
        }
    }
    fn uploads(pending: &PendingBuffer, range: Range<u64>) -> Vec<(u64, Vec<u8>)> {
        pending
            .uploads(&range)
            .map(|(start, bytes)| (start, bytes.to_vec()))
            .collect()
    }

    /// Overlapping and adjacent writes merge with the newest bytes on top,
    /// and removal splits a segment while keeping each byte at its offset.
    #[test]
    fn segments_merge_and_split_at_their_offsets() {
        let mut pending = pending();
        pending.write(8, &[1; 4]).unwrap();
        pending.write(20, &[2; 4]).unwrap();
        pending.write(10, &[3; 4]).unwrap();
        pending.write(14, &[4; 6]).unwrap();
        pending.write(0, &[]).unwrap();
        assert_eq!(
            uploads(&pending, 0..64),
            [(8, [1, 1, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2].to_vec())]
        );
        assert!(pending.remove(&(12..16)).unwrap());
        assert_eq!(
            uploads(&pending, 0..64),
            [
                (8, [1, 1, 3, 3].to_vec()),
                (16, [4, 4, 4, 4, 2, 2, 2, 2].to_vec())
            ]
        );
        assert_eq!(
            uploads(&pending, 10..18),
            [(10, [3, 3].to_vec()), (16, [4, 4].to_vec())]
        );
        assert!(!pending.overlaps(&(12..16)));
        assert!(pending.remove(&(0..64)).unwrap());
        assert!(pending.segments.is_empty());
    }
}
