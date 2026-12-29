//! Pages requested by CPU flushes of device-local buffers are copied to
//! host memory before a sync. Later flushes can read that copy.
use super::{BufferCacheError, BufferContext};
use super::{SharedBuffer, SharedBufferWeak};
use jinnxd_memory::PAGE_SIZE;
use jinnxd_vulkan::gal::{BufferAccess, BufferHandle, BufferRange};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

/// Copies of a page since its last flush after which it leaves the copies
/// until a flush requests it again. A page read again within these copies
/// is flushed from host memory; a later read takes a flush from the buffer
/// itself. Every copy is GPU work in the sync that follows a write, ahead
/// of whatever waits for that sync. With 200, Mario Kart World, whose
/// flushes move across a 17 MiB buffer written every frame, has 8 MiB a
/// frame copied for 0.3 MiB read, and its command fetch waits 2 ms a frame
/// longer for the host GPU. Measured there, the wait is the same within
/// its spread from 4 to 16 and longer at 32, and guest flushes of that
/// buffer that take more than 50 µs become more frequent below 8; 16 is the
/// largest of those values, for readers that return to a page less often.
pub(super) const DEACTIVATE_COPY_THRESHOLD: i32 = 16;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum PreFlushState {
    #[default]
    None,
    HasFlushed,
    HasCopied,
}

#[derive(Clone, Copy, Default)]
struct PreFlushPage {
    state: PreFlushState,
    first_activated_sync: u64,
    /// Copies since the page's last flush, not counting the first after a
    /// flush that found the page outside the copies.
    copy_count: i32,
}

/// Flushes `size` bytes at guest `address` from a backing handle.
pub(crate) type PreFlushAction =
    Arc<dyn Fn(&BufferHandle, u64, u64) -> Result<(), BufferCacheError> + Send + Sync>;

pub(crate) struct BufferPreFlush {
    context: Arc<BufferContext>,
    buffer: SharedBufferWeak,
    pages: Mutex<Vec<PreFlushPage>>,
    should_copy: AtomicBool,
    address: u64,
    size: u64,
    misalignment: u64,
    flush_action: PreFlushAction,
    flush_buffer: Mutex<Option<BufferHandle>>,
}

impl BufferPreFlush {
    pub(crate) fn new(
        context: Arc<BufferContext>,
        parent: &SharedBuffer,
        flush_action: PreFlushAction,
    ) -> Self {
        let (address, size) = (parent.address(), parent.size());
        Self {
            context,
            buffer: SharedBuffer::downgrade(parent),
            pages: Mutex::new(vec![
                PreFlushPage::default();
                size.div_ceil(PAGE_SIZE) as usize
            ]),
            should_copy: AtomicBool::new(false),
            address,
            size,
            misalignment: address & (PAGE_SIZE - 1),
            flush_action,
            flush_buffer: Mutex::new(None),
        }
    }

    /// Whether a flush has requested a page without a pre-flush copy.
    pub(crate) fn should_copy(&self) -> bool {
        self.should_copy.load(Ordering::Acquire)
    }

    fn flush_buffer(&self) -> Result<BufferHandle, BufferCacheError> {
        if let Some(buffer) = *self.flush_buffer.lock().unwrap() {
            return Ok(buffer);
        }
        let created = self
            .context
            .renderer
            .create_buffer(self.size as i32, BufferAccess::HOST_MEMORY)?;
        let buffer = {
            let mut buffer = self.flush_buffer.lock().unwrap();
            *buffer.get_or_insert_with(|| created)
        };
        if buffer != created {
            self.context.renderer.delete_buffer(created)?;
        }
        Ok(buffer)
    }

    fn page_range(&self, address: u64, size: u64) -> (usize, usize) {
        let offset = address - self.address;
        let base = offset / PAGE_SIZE;
        let end = (offset + size - 1) / PAGE_SIZE;
        (base as usize, (1 + end - base) as usize)
    }

    fn offset(&self, start_page: usize, count: usize) -> (u64, u64) {
        let offset = (start_page as u64 * PAGE_SIZE).saturating_sub(self.misalignment);
        let end = ((start_page + count) as u64 * PAGE_SIZE - self.misalignment).min(self.size);
        (offset, end - offset)
    }

    fn copy_page_range(
        &self,
        handle: BufferHandle,
        start_page: usize,
        count: usize,
    ) -> Result<(), BufferCacheError> {
        let (offset, size) = self.offset(start_page, count);
        let flush_buffer = self.flush_buffer()?;
        self.context.renderer.pipeline().copy_buffer(
            BufferRange::new(handle, offset as i32, size as i32),
            BufferRange::new(flush_buffer, offset as i32, size as i32),
        )?;
        Ok(())
    }

    /// Before a sync, pages requested by flushes are copied to the flush
    /// buffer; a page copied `DEACTIVATE_COPY_THRESHOLD` times since its
    /// last flush leaves the copies. `runs` is the caller's list for the
    /// page runs of this call, emptied first; its allocation is reused.
    pub(crate) fn copy_modified(
        &self,
        handle: BufferHandle,
        address: u64,
        size: u64,
        runs: &mut Vec<(usize, usize)>,
    ) -> Result<(), BufferCacheError> {
        let (base, count) = self.page_range(address, size);
        let sync_number = self.context.sync.sync_number();
        runs.clear();
        {
            let mut pages = self.pages.lock().unwrap();
            let mut start = None;
            for index in base..base + count {
                let page = &mut pages[index];
                let copied = match page.state {
                    PreFlushState::None => false,
                    PreFlushState::HasFlushed => {
                        page.first_activated_sync = sync_number;
                        page.state = PreFlushState::HasCopied;
                        true
                    }
                    PreFlushState::HasCopied if page.copy_count < DEACTIVATE_COPY_THRESHOLD => {
                        page.copy_count += 1;
                        true
                    }
                    PreFlushState::HasCopied => {
                        page.copy_count = 0;
                        page.state = PreFlushState::None;
                        false
                    }
                };
                if copied {
                    start.get_or_insert(index);
                } else if let Some(first) = start.take() {
                    runs.push((first, index - first));
                }
            }
            if let Some(first) = start {
                runs.push((first, base + count - first));
            }
        }
        runs.iter()
            .try_for_each(|&(start, count)| self.copy_page_range(handle, start, count))
    }

    fn flush_page_range(
        &self,
        (address, size): (u64, u64),
        (start_page, count): (usize, usize),
        pre_flush: bool,
    ) -> Result<(), BufferCacheError> {
        let (page_offset, page_size) = self.offset(start_page, count);
        let offset = (address - self.address).max(page_offset);
        let end = (address - self.address + size).min(page_offset + page_size);
        if end < offset {
            return Ok(());
        }
        let handle = if pre_flush {
            *self.flush_buffer.lock().unwrap()
        } else {
            self.buffer.upgrade().map(|buffer| buffer.handle())
        };
        match handle {
            Some(handle) => (self.flush_action)(&handle, self.address + offset, end - offset),
            None => Ok(()),
        }
    }

    /// Reads pages whose copies were activated by `sync_number` from the
    /// flush buffer. Uncopied pages are read from the backing and become
    /// candidates for copies.
    pub(crate) fn flush_with_action(
        &self,
        address: u64,
        size: u64,
        sync_number: u64,
    ) -> Result<(), BufferCacheError> {
        let (base, count) = self.page_range(address, size);
        let mut flushes = Vec::new();
        {
            let mut pages = self.pages.lock().unwrap();
            let mut range_pre_flushed = false;
            let mut start: Option<usize> = None;
            for index in base..base + count {
                let page = &mut pages[index];
                page.copy_count = 0;
                let mut flush_page = false;
                if page.state == PreFlushState::HasCopied {
                    // Once activated, the page is copied at each sync.
                    flush_page = sync_number >= page.first_activated_sync;
                } else if page.state == PreFlushState::None {
                    page.state = PreFlushState::HasFlushed;
                    self.should_copy.store(true, Ordering::Release);
                }
                if flush_page {
                    if !range_pre_flushed || start.is_none() {
                        if let Some(first) = start {
                            flushes.push(((first, index - first), false));
                        }
                        range_pre_flushed = true;
                        start = Some(index);
                    }
                } else if range_pre_flushed || start.is_none() {
                    if let Some(first) = start {
                        flushes.push(((first, index - first), true));
                    }
                    range_pre_flushed = false;
                    start = Some(index);
                }
            }
            if let Some(first) = start {
                flushes.push(((first, base + count - first), range_pre_flushed));
            }
        }
        for (pages, pre_flush) in flushes {
            self.flush_page_range((address, size), pages, pre_flush)?;
        }
        Ok(())
    }

    pub(crate) fn dispose(&self) -> Result<(), BufferCacheError> {
        let buffer = self.flush_buffer.lock().unwrap().take();
        if let Some(buffer) = buffer {
            self.context.renderer.delete_buffer(buffer)?;
        }
        Ok(())
    }
}
