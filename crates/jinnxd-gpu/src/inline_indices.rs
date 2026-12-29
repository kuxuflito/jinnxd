use jinnxd_vulkan::{
    Error, Result,
    gal::{BufferAccess, BufferRange, GalProducer, OwnedBuffer},
};

const BUFFER_CAPACITY: usize = 256;
const WORD_SIZE: usize = size_of::<u32>();

#[derive(Default)]
pub(super) struct InlineIndexStreamer {
    buffer: Option<OwnedBuffer>,
    scratch: Option<Box<[u8; BUFFER_CAPACITY * WORD_SIZE]>>,
    count: u32,
}
impl InlineIndexStreamer {
    pub(super) fn push(&mut self, renderer: &GalProducer, words: &[u32]) -> Result<()> {
        let count = self
            .count
            .checked_add(words.len() as u32)
            .ok_or(Error::Unsupported("inline index extent"))?;
        for word in words {
            let offset = self.count as usize;
            let sub_offset = offset & (BUFFER_CAPACITY - 1);
            if sub_offset == 0 && offset != 0 {
                // Publish the full chunk before reusing its scratch storage.
                self.upload(renderer, offset - BUFFER_CAPACITY, BUFFER_CAPACITY)?;
            }
            let scratch = self
                .scratch
                .get_or_insert_with(|| Box::new([0; BUFFER_CAPACITY * WORD_SIZE]));
            let start = sub_offset * WORD_SIZE;
            scratch[start..start + WORD_SIZE].copy_from_slice(&word.to_le_bytes());
            self.count += 1;
        }
        debug_assert_eq!(self.count, count);
        Ok(())
    }

    pub(super) fn finish(&mut self, renderer: &GalProducer, count: u32) -> Result<BufferRange> {
        if count == 0 || count != self.count {
            return Err(Error::Unsupported("inline index stream count"));
        }
        let offset = self.count as usize;
        let mut remaining = offset & (BUFFER_CAPACITY - 1);
        if remaining == 0 {
            remaining = BUFFER_CAPACITY;
        }
        self.upload(renderer, offset - remaining, remaining)?;
        self.count = 0;
        Ok(BufferRange::new(
            **self.buffer.as_ref().unwrap(),
            0,
            (count as i32).wrapping_mul(WORD_SIZE as i32),
        ))
    }

    fn upload(&mut self, renderer: &GalProducer, offset: usize, count: usize) -> Result<()> {
        let offset = (offset as i32).wrapping_mul(WORD_SIZE as i32);
        let length = (count as i32).wrapping_mul(WORD_SIZE as i32);
        let size = offset
            .wrapping_add(length)
            .wrapping_add(0x10)
            .wrapping_add(0x1ff)
            & !0x1ff;
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size)
        {
            let buffer = renderer.create_owned_buffer(size, BufferAccess::STREAM)?;
            if let Some(previous) = &self.buffer {
                renderer.pipeline().copy_buffer(
                    BufferRange::new(**previous, 0, previous.size()),
                    BufferRange::new(*buffer, 0, previous.size()),
                )?;
            }
            if let Some(previous) = self.buffer.take() {
                previous.dispose()?;
            }
            self.buffer = Some(buffer);
        }
        renderer.set_buffer_data(
            **self.buffer.as_ref().unwrap(),
            offset as u64,
            &self.scratch.as_ref().unwrap()[..length as usize],
        )
    }
}
