//! Page-sized reads for sequential proof scans.
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use std::ops::Range;

/// Eight-byte pointer reads advance four bytes, so a buffer includes the first
/// word of the following page. Failed bulk reads retain the word-read path.
pub(super) struct Reader<'memory> {
    memory: &'memory dyn GuestMemory,
    end: u64,
    range: Range<u64>,
    valid: bool,
    bytes: [u8; PAGE_SIZE as usize + 4],
}
impl<'memory> Reader<'memory> {
    pub(super) fn new(memory: &'memory dyn GuestMemory, start: u64, size: u64) -> Self {
        Self {
            memory,
            end: start.saturating_add(size),
            range: 0..0,
            valid: false,
            bytes: [0; PAGE_SIZE as usize + 4],
        }
    }
    pub(super) fn mapped(&self, address: u64) -> bool {
        self.valid && self.range.contains(&address) || super::probe::mapped(self.memory, address)
    }
    pub(super) fn read<const N: usize>(&mut self, address: u64) -> Option<[u8; N]> {
        let end = address.checked_add(N as u64)?;
        if !self.range.contains(&address) {
            let next_page = (address | (PAGE_SIZE - 1)).saturating_add(1);
            let scan_end = next_page.saturating_add(4).min(self.end);
            let size = usize::try_from(scan_end.checked_sub(address)?).ok()?;
            self.range = address..scan_end;
            self.valid = self.memory.mapped_size(address, size as u64) == Some(size as u64)
                && self.memory.read(address, &mut self.bytes[..size]).is_ok();
        }
        if self.valid && end <= self.range.end {
            let offset = (address - self.range.start) as usize;
            return self.bytes[offset..offset + N].try_into().ok();
        }
        let mut bytes = [0; N];
        self.memory.read(address, &mut bytes).ok()?;
        Some(bytes)
    }
}
