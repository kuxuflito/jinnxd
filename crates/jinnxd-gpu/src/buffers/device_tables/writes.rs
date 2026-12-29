//! What address accesses record for the back, in host memory: the pages
//! that commands wrote, which the back reads and clears before it tells the
//! guest the commands completed, the pool pages that hold writes to pages
//! guest DRAM held no data for, which the back copies to DRAM, and each
//! channel's first fault.
use super::{
    DeviceTables, PAGE_BITS, PAGE_SIZE, POOL_CLAIMED_OFFSET, POOL_KEYS_OFFSET, POOL_PAGES_OFFSET,
    POOL_WRITTEN_BYTES, POOL_WRITTEN_OFFSET,
};
use crate::{BufferCacheError, ChannelError, buffers::BufferStage};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_shader::device_address::{
    GPU_LEAF_SUMMARY_BYTES, GPU_PAGE_SPARSE, STATUS_BYTES, STATUS_FAULT, STATUS_FAULT_ADDRESS,
    STATUS_POOL_FULL, STATUS_UNMAPPED, WRITTEN_PAGES_BUFFER_BYTES, WRITTEN_PAGES_BYTES, set_bits,
};
use jinnxd_vulkan::gal::{GalProducer, MappedBuffer, ThreadedRenderer};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

/// The error slot of a channel, which a fault of its address accesses fails.
pub(crate) type ChannelErrors = Arc<Mutex<Option<ChannelError>>>;

/// Zeros that clear a status block, a leaf summary or a leaf's written pages.
static ZEROS: [u8; WRITTEN_PAGES_BUFFER_BYTES as usize] = [0; WRITTEN_PAGES_BUFFER_BYTES as usize];

/// Where the copy of a written page is.
enum PageCopy {
    Cache,
    Dram,
}

/// The stores through device addresses of one process that the back has not
/// applied, for the reads of guest memory that must wait for them. Texture
/// loads, which also run on texture and flush threads, always wait. A buffer
/// upload waits only when the buffer took its storage after the table
/// update of the first command whose stores are pending: the copy table
/// pointed that command's stores to the pages of earlier buffers at their
/// storage, not at guest DRAM or the pool. After the wait, the reader copies
/// the pool's pages to guest DRAM, so it reads the stores they hold.
#[derive(Default)]
pub(crate) struct AddressStores {
    /// The host sync after the last command that stores, plus one; zero
    /// when no stores are pending.
    sync: AtomicU64,
    /// The device table updates so far.
    updates: AtomicU64,
    /// The table updates before the first command whose stores are pending
    /// completed its update.
    first_update: AtomicU64,
    /// The process's pool, once its device tables exist. The back copies
    /// its pages to guest DRAM at a publication, and texture loads and
    /// buffer uploads on other threads before they read guest memory; the
    /// lock orders the copies with each other and with the back's record
    /// that the stores were applied.
    pool: Mutex<Option<MappedBuffer>>,
}

impl AddressStores {
    pub(crate) fn updates(&self) -> u64 {
        self.updates.load(Ordering::Relaxed)
    }

    pub(in crate::buffers) fn table_updated(&self) {
        self.updates.fetch_add(1, Ordering::Relaxed);
    }

    /// Records that the work before host sync `sync` stores.
    pub(in crate::buffers) fn record(&self, sync: u64) {
        if self.sync.load(Ordering::Relaxed) == 0 {
            self.first_update.store(self.updates(), Ordering::Relaxed);
        }
        self.sync.store(sync + 1, Ordering::Release);
    }

    pub(in crate::buffers) fn set_pool(&self, pool: MappedBuffer) {
        *self.pool.lock().unwrap() = Some(pool);
    }

    /// The pool slots that hold a page now. Work still running may claim
    /// more.
    pub(in crate::buffers) fn claimed_slots(&self) -> Result<usize, BufferCacheError> {
        let pool = self.pool.lock().unwrap();
        let Some(pool) = &*pool else {
            return Ok(0);
        };
        claimed_count(pool)
    }

    /// Copies the pool's pages to guest DRAM once the work of the pending
    /// stores completed, adds the slots that held a page to `claimed`, and
    /// records that the back applied the stores. The caller waited for the
    /// work.
    pub(in crate::buffers) fn applied(
        &self,
        memory: &RetainedProcessMemory,
        claimed: &mut Vec<u32>,
    ) -> Result<(), BufferCacheError> {
        let pool = self.pool.lock().unwrap();
        if let Some(pool) = &*pool {
            copy_pool(pool, memory, |slot| claimed.push(slot))?;
        }
        self.sync.store(0, Ordering::Release);
        Ok(())
    }

    /// Waits for the pending stores before a texture load reads guest
    /// memory.
    pub(crate) fn wait(
        &self,
        renderer: &ThreadedRenderer,
        memory: &RetainedProcessMemory,
    ) -> Result<(), BufferCacheError> {
        match self.sync.load(Ordering::Relaxed) {
            0 => Ok(()),
            _ => self.wait_and_copy(renderer, memory),
        }
    }

    /// Waits for the pending stores before an upload to a buffer that took
    /// its storage after `placed` table updates reads guest memory.
    pub(in crate::buffers) fn wait_for_buffer(
        &self,
        renderer: &ThreadedRenderer,
        memory: &RetainedProcessMemory,
        placed: u64,
    ) -> Result<(), BufferCacheError> {
        match self.sync.load(Ordering::Relaxed) {
            0 => Ok(()),
            _ if placed < self.first_update.load(Ordering::Relaxed) => Ok(()),
            _ => self.wait_and_copy(renderer, memory),
        }
    }

    /// Waits for the pending stores and copies the pool's pages to guest
    /// DRAM. The stores are read again under the lock: once the back has
    /// applied them, the pool may be cleared for later commands.
    #[cold]
    fn wait_and_copy(
        &self,
        renderer: &ThreadedRenderer,
        memory: &RetainedProcessMemory,
    ) -> Result<(), BufferCacheError> {
        let pool = self.pool.lock().unwrap();
        let sync = self.sync.load(Ordering::Acquire);
        if sync == 0 {
            return Ok(());
        }
        renderer.wait_sync(sync - 1)?;
        if let Some(pool) = &*pool {
            copy_pool(pool, memory, |_| ())?;
        }
        Ok(())
    }
}

/// The slots of `pool` that writes claimed, from its claimed-slot count.
fn claimed_count(pool: &MappedBuffer) -> Result<usize, BufferCacheError> {
    let mut count = [0; 4];
    pool.read(POOL_CLAIMED_OFFSET, &mut count)?;
    Ok(u32::from_le_bytes(count) as usize)
}

/// Copies the words written in each claimed slot of `pool` to the guest
/// page the slot holds, and calls `claimed` with the slot. Only the written
/// words are copied: the CPU may have written the page's other words since
/// the command was recorded.
fn copy_pool(
    pool: &MappedBuffer,
    memory: &RetainedProcessMemory,
    mut claimed: impl FnMut(u32),
) -> Result<(), BufferCacheError> {
    let count = claimed_count(pool)?;
    let mut slots = vec![0; count * 4];
    pool.read(POOL_CLAIMED_OFFSET + 4, &mut slots)?;
    let view = memory.device_view();
    let mut written = [0; POOL_WRITTEN_BYTES as usize];
    let mut page = [0; 1 << PAGE_BITS];
    for slot in slots.chunks_exact(4) {
        let slot = u32::from_le_bytes(slot.try_into().unwrap());
        claimed(slot);
        let slot = u64::from(slot);
        let mut key = [0; 4];
        pool.read(POOL_KEYS_OFFSET + slot * 4, &mut key)?;
        let key = u32::from_le_bytes(key);
        pool.read(
            POOL_WRITTEN_OFFSET + slot * POOL_WRITTEN_BYTES,
            &mut written,
        )?;
        pool.read(POOL_PAGES_OFFSET + (slot << PAGE_BITS), &mut page)?;
        let address = u64::from(key - 1) << PAGE_BITS;
        let words = |word: usize| written[word / 8] & (1 << (word % 8)) != 0;
        let mut word = 0;
        while word < page.len() / 4 {
            if !words(word) {
                word += 1;
                continue;
            }
            let start = word;
            while word < page.len() / 4 && words(word) {
                word += 1;
            }
            crate::code_watch::write_flush(
                &view,
                address + start as u64 * 4,
                &page[start * 4..word * 4],
            )?;
        }
    }
    Ok(())
}

/// A channel's status block, which its first unmapped access records.
pub(super) struct ChannelStatus {
    errors: ChannelErrors,
    block: MappedBuffer,
    /// The host sync whose completion ends the channel's address accesses
    /// whose faults the back has not read.
    unchecked: Option<u64>,
}

impl DeviceTables {
    /// The device address of the status block of the channel with error
    /// slot `errors`, created at its first command with address accesses.
    pub(in crate::buffers) fn status_address(
        &mut self,
        gal: &GalProducer,
        errors: &ChannelErrors,
    ) -> Result<u64, BufferCacheError> {
        if let Some(status) = self.channel_status(errors) {
            return Ok(status.block.device_address);
        }
        let block = gal.create_mapped_buffer(STATUS_BYTES as i32)?;
        let address = block.device_address;
        self.statuses.push(ChannelStatus {
            errors: errors.clone(),
            block,
            unchecked: None,
        });
        Ok(address)
    }

    fn channel_status(&mut self, errors: &ChannelErrors) -> Option<&mut ChannelStatus> {
        self.statuses
            .iter_mut()
            .find(|status| Arc::ptr_eq(&status.errors, errors))
    }

    /// Records that the channel's work before host sync `sync` has address
    /// accesses, which store when `stores`.
    pub(in crate::buffers) fn record_accesses(
        &mut self,
        errors: &ChannelErrors,
        sync: u64,
        stores: bool,
    ) {
        if stores {
            self.pending_writes = Some(sync);
        }
        if let Some(status) = self.channel_status(errors) {
            status.unchecked = Some(sync);
        }
    }

    /// Applies the pending stores, if any, before a publication. See
    /// [`Self::apply_stores`].
    pub(in crate::buffers) fn apply_pending_stores(
        &mut self,
        gal: &GalProducer,
        stores: &AddressStores,
        buffers: &super::Buffers,
        memory: &RetainedProcessMemory,
    ) -> Result<(), BufferCacheError> {
        match self.pending_writes.take() {
            Some(sync) => self.apply_stores(gal, stores, buffers, memory, sync),
            None => Ok(()),
        }
    }

    /// Waits for the work before host sync `sync`, which holds every
    /// pending store, and applies the stores: the pool's pages are copied
    /// to guest DRAM, a page written in a cache buffer is marked
    /// GPU-modified in the buffer that holds it, as a storage-buffer store
    /// is, and a page written in DRAM or the pool is reported to write
    /// tracking as a CPU write, so buffers and textures that loaded it load
    /// it again.
    pub(super) fn apply_stores(
        &mut self,
        gal: &GalProducer,
        stores: &AddressStores,
        buffers: &super::Buffers,
        memory: &RetainedProcessMemory,
        sync: u64,
    ) -> Result<(), BufferCacheError> {
        gal.wait_sync(sync)?;
        stores.applied(memory, &mut self.claimed)?;
        self.peak_claimed = self.peak_claimed.max(self.claimed.len());
        let view = memory.device_view();
        self.read_writes(|copy, address| match copy {
            PageCopy::Cache => match buffers.find_overlap(address, PAGE_SIZE) {
                Some(index) => buffers.items()[index].signal_modified(
                    address,
                    PAGE_SIZE,
                    BufferStage::default(),
                ),
                None => Ok(()),
            },
            PageCopy::Dram => Ok(view.notify_write(address, PAGE_SIZE)?),
        })
    }

    /// Whether a channel's address accesses have faults the back has not
    /// read.
    pub(in crate::buffers) fn has_unchecked_faults(&self) -> bool {
        self.statuses
            .iter()
            .any(|status| status.unchecked.is_some())
    }

    /// Fails each channel whose address accesses completed by host sync
    /// `completed` and faulted, with the first fault's address, and clears
    /// its status block. Drops the blocks of channels that are gone.
    pub(in crate::buffers) fn check_faults(
        &mut self,
        completed: u64,
    ) -> Result<(), BufferCacheError> {
        for status in &mut self.statuses {
            if status.unchecked.is_none_or(|sync| sync > completed) {
                continue;
            }
            status.unchecked = None;
            let mut block = [0; STATUS_BYTES as usize];
            status.block.read(0, &mut block)?;
            let word =
                |offset: u64| u32::from_le_bytes(block[offset as usize..][..4].try_into().unwrap());
            let [low, high] = STATUS_FAULT_ADDRESS;
            let address = u64::from(word(low)) | u64::from(word(high)) << 32;
            let error = match word(STATUS_FAULT) {
                0 => continue,
                STATUS_UNMAPPED => ChannelError::Memory(crate::MapError::Unmapped { address }),
                STATUS_POOL_FULL => ChannelError::AddressPoolFull { address },
                flag => unreachable!("translations set no status flag {flag}"),
            };
            *status.errors.lock().unwrap() = Some(error);
            status.block.write(0, &ZEROS[..STATUS_BYTES as usize])?;
        }
        self.statuses
            .retain(|status| status.unchecked.is_some() || Arc::strong_count(&status.errors) > 1);
        Ok(())
    }

    /// Reads the pages the work before them wrote, calls `apply` with each
    /// written page's copy and CPU address, and clears them. The caller
    /// waits for every command that stores first. Drops the GPU tables of
    /// address spaces that are gone once their pages are read.
    fn read_writes(
        &mut self,
        mut apply: impl FnMut(PageCopy, u64) -> Result<(), BufferCacheError>,
    ) -> Result<(), BufferCacheError> {
        for table in &self.gpu {
            table.read_writes(&mut apply)?;
        }
        self.gpu.retain(|table| table.source.strong_count() != 0);
        Ok(())
    }
}

impl super::GpuTable {
    fn read_writes(
        &self,
        apply: &mut impl FnMut(PageCopy, u64) -> Result<(), BufferCacheError>,
    ) -> Result<(), BufferCacheError> {
        let mut summary = [0; GPU_LEAF_SUMMARY_BYTES as usize];
        self.summary.read(0, &mut summary)?;
        if summary.iter().all(|&byte| byte == 0) {
            return Ok(());
        }
        let mut written = [0; WRITTEN_PAGES_BUFFER_BYTES as usize];
        for leaf in set_bits(&summary) {
            // A shader marks only leaves it translated through, which the table holds.
            let leaf = &self.leaves[self.slots[leaf] as usize];
            leaf.written.read(0, &mut written)?;
            for bit in set_bits(&written) {
                let (copy, page) = match bit.checked_sub(WRITTEN_PAGES_BYTES as usize * 8) {
                    None => (PageCopy::Cache, bit),
                    Some(page) => (PageCopy::Dram, page),
                };
                let entry = leaf.entries[page];
                if entry < GPU_PAGE_SPARSE {
                    apply(copy, u64::from(entry) << PAGE_BITS)?;
                }
            }
            leaf.written.write(0, &ZEROS)?;
        }
        self.summary
            .write(0, &ZEROS[..GPU_LEAF_SUMMARY_BYTES as usize])?;
        Ok(())
    }
}
