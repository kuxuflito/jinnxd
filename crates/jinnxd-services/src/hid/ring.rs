use jinnxd_kernel::{MemoryPages, PreparationError};
use std::sync::atomic::{Ordering, fence};

pub(crate) struct Ring {
    pub offset: u64,
    pub size: usize,
    pub sampling_offset: usize,
}
impl Ring {
    pub(super) fn initialize(&self, pages: &MemoryPages) -> Result<(), PreparationError> {
        pages.write(self.offset + 8, &17u64.to_le_bytes())
    }
    fn header(&self, pages: &MemoryPages) -> Result<(u64, u64), PreparationError> {
        let mut header = [0; 16];
        pages.read(self.offset + 16, &mut header)?;
        Ok((
            u64::from_le_bytes(header[..8].try_into().unwrap()),
            u64::from_le_bytes(header[8..].try_into().unwrap()),
        ))
    }
    pub(super) fn current(
        &self,
        pages: &MemoryPages,
        output: &mut [u8],
    ) -> Result<(), PreparationError> {
        debug_assert_eq!(output.len(), self.size);
        let (index, count) = self.header(pages)?;
        if count == 0 {
            output.fill(0);
            Ok(())
        } else {
            pages.read(self.offset + 40 + index * (self.size as u64 + 8), output)
        }
    }
    pub(super) fn write(&self, pages: &MemoryPages, input: &[u8]) -> Result<(), PreparationError> {
        debug_assert_eq!(input.len(), self.size);
        let (index, count) = self.header(pages)?;
        let next = (index + 1) % 17;
        let entry = self.offset + 32 + next * (self.size as u64 + 8);
        let sampling = u64::from_le_bytes(
            input[self.sampling_offset..self.sampling_offset + 8]
                .try_into()
                .unwrap(),
        );
        // Readers reserve the guard's low bit for an in-progress entry.
        pages.write(entry, &sampling.wrapping_shl(1).to_le_bytes())?;
        fence(Ordering::SeqCst);
        pages.write(entry + 8, input)?;
        fence(Ordering::SeqCst);
        pages.write(self.offset + 16, &next.to_le_bytes())?;
        if count < 16 {
            pages.write(self.offset + 24, &(count + 1).to_le_bytes())?;
        }
        Ok(())
    }
    pub(super) fn clear(&self, pages: &MemoryPages) -> Result<(), PreparationError> {
        pages.write(self.offset + 24, &0u64.to_le_bytes())?;
        pages.write(self.offset + 16, &0u64.to_le_bytes())
    }
    /// The sampling number that follows the newest entry's.
    pub(super) fn next_sampling(&self, pages: &MemoryPages) -> Result<u64, PreparationError> {
        let (index, count) = self.header(pages)?;
        let mut newest = [0; 8];
        if count != 0 {
            let entry = self.offset + 40 + index * (self.size as u64 + 8);
            pages.read(entry + self.sampling_offset as u64, &mut newest)?;
        }
        Ok(u64::from_le_bytes(newest).wrapping_add(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_kernel::{Permission, SharedMemory};

    fn read_u64(memory: &SharedMemory, address: u64) -> u64 {
        let mut bytes = [0; 8];
        memory.pages().read(address, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    // The SDK retries the entire read for an odd or changed guard, or a gap
    // between adjacent inner sampling numbers. Bound retries in the test.
    fn sdk_read_pair(
        ring: &Ring,
        memory: &SharedMemory,
        mut after_copy: impl FnMut(u64),
    ) -> Option<[[u8; 16]; 2]> {
        'retry: for _ in 0..3 {
            let newest = read_u64(memory, ring.offset + 16);
            if read_u64(memory, ring.offset + 24) < 2 {
                return None;
            }
            let mut samples = [[0; 16]; 2];
            for (sample, index) in samples.iter_mut().zip([(newest + 16) % 17, newest]) {
                let entry = ring.offset + 32 + index * 24;
                let guard = read_u64(memory, entry);
                if guard & 1 != 0 {
                    continue 'retry;
                }
                memory.pages().read(entry + 8, sample).unwrap();
                after_copy(entry);
                fence(Ordering::Acquire);
                if read_u64(memory, entry) != guard {
                    continue 'retry;
                }
            }
            let sampling = |sample: &[u8; 16]| {
                u64::from_le_bytes(
                    sample[ring.sampling_offset..ring.sampling_offset + 8]
                        .try_into()
                        .unwrap(),
                )
            };
            if sampling(&samples[1]).wrapping_sub(sampling(&samples[0])) == 1 {
                return Some(samples);
            }
        }
        None
    }

    #[test]
    fn sdk_reads_even_stable_guards_after_ring_and_counter_wrap() {
        for sampling_offset in [0, 8] {
            for start in [0, (1u64 << 63) - 10, u64::MAX - 10] {
                let memory = SharedMemory::new(
                    MemoryPages::new(0x1000).unwrap(),
                    0,
                    Permission::None,
                    Permission::Read,
                );
                let ring = Ring {
                    offset: 0,
                    size: 16,
                    sampling_offset,
                };
                ring.initialize(memory.pages()).unwrap();
                let mut newest = [0; 16];
                for update in 1u64..=20 {
                    let sampling = start.wrapping_add(update);
                    newest[sampling_offset..sampling_offset + 8]
                        .copy_from_slice(&sampling.to_le_bytes());
                    newest[8 - sampling_offset..16 - sampling_offset]
                        .copy_from_slice(&(update * 3).to_le_bytes());
                    ring.write(memory.pages(), &newest).unwrap();
                }
                let pair = sdk_read_pair(&ring, &memory, |_| {}).unwrap();
                assert_eq!(pair[1], newest, "offset={sampling_offset}, start={start}");
                assert_eq!(
                    ring.next_sampling(memory.pages()).unwrap(),
                    start.wrapping_add(21)
                );

                let entry = 32 + read_u64(&memory, 16) * 24;
                let guard = read_u64(&memory, entry);
                memory
                    .pages()
                    .write(entry, &(guard | 1).to_le_bytes())
                    .unwrap();
                assert!(sdk_read_pair(&ring, &memory, |_| {}).is_none());
                memory.pages().write(entry, &guard.to_le_bytes()).unwrap();
                assert!(
                    sdk_read_pair(&ring, &memory, |entry| {
                        let changed = read_u64(&memory, entry).wrapping_add(2);
                        memory.pages().write(entry, &changed.to_le_bytes()).unwrap();
                    })
                    .is_none()
                );

                let sampling_address = entry + 8 + sampling_offset as u64;
                memory
                    .pages()
                    .write(sampling_address, &start.wrapping_add(22).to_le_bytes())
                    .unwrap();
                assert!(sdk_read_pair(&ring, &memory, |_| {}).is_none());
                memory.pages().write(entry + 8, &newest).unwrap();
                assert_eq!(sdk_read_pair(&ring, &memory, |_| {}).unwrap()[1], newest);
            }
        }
    }

    #[test]
    fn published_ring_wraps_and_clear_restarts_the_visible_sample() {
        let memory = SharedMemory::new(
            MemoryPages::new(0x1000).unwrap(),
            0,
            Permission::None,
            Permission::Read,
        );
        let ring = Ring {
            offset: 0,
            size: 16,
            sampling_offset: 0,
        };
        ring.initialize(memory.pages()).unwrap();
        for sample in 1u64..=20 {
            let mut value = [0; 16];
            value[..8].copy_from_slice(&ring.next_sampling(memory.pages()).unwrap().to_le_bytes());
            value[8..].copy_from_slice(&(sample * 3).to_le_bytes());
            ring.write(memory.pages(), &value).unwrap();
        }
        let mut value = [0; 16];
        ring.current(memory.pages(), &mut value).unwrap();
        assert_eq!(u64::from_le_bytes(value[..8].try_into().unwrap()), 20);
        assert_eq!(u64::from_le_bytes(value[8..].try_into().unwrap()), 60);
        assert_eq!(ring.header(memory.pages()).unwrap(), (3, 16));
        ring.clear(memory.pages()).unwrap();
        assert_eq!(ring.next_sampling(memory.pages()).unwrap(), 1);
        ring.current(memory.pages(), &mut value).unwrap();
        assert_eq!(value, [0; 16]);
    }
}
