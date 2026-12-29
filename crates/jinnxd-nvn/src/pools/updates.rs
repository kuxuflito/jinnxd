//! The bytes of `UpdateUniformBuffer` commands, kept for the executor's reads of texture handles
//! in uniform buffers and for the bases of uniform versions; recording reserves their pages.
use crate::memory::ADDRESS_SPACE_SIZE;
use jinnxd_memory::PAGE_SIZE;
use std::{
    ptr,
    sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering},
};

const BYTES: usize = PAGE_SIZE as usize;
const MASK_WORDS: usize = BYTES / u64::BITS as usize;
const PAGE_BITS: u32 = PAGE_SIZE.trailing_zeros();
const DIRECTORY_BITS: u32 = 12;
const DIRECTORY_ENTRIES: usize = 1 << DIRECTORY_BITS;
const DIRECTORIES: usize = (ADDRESS_SPACE_SIZE >> (PAGE_BITS + DIRECTORY_BITS)) as usize;

/// A published allocation stays at its address until this owner drops. Acquire/release
/// publication permits concurrent first reservations without a lock; shared access requires
/// `T: Send + Sync`. Losing reservations free their unpublished allocation.
struct Published<T: Send + Sync>(AtomicPtr<T>);

impl<T: Send + Sync> Published<T> {
    fn new() -> Self {
        Self(AtomicPtr::new(ptr::null_mut()))
    }

    fn get(&self) -> Option<&T> {
        // SAFETY: publication initializes the allocation, which lives until this owner drops.
        unsafe { self.0.load(Ordering::Acquire).as_ref() }
    }

    #[cold]
    fn insert(&self, value: T) -> &T {
        let candidate = Box::into_raw(Box::new(value));
        let pointer = match self.0.compare_exchange(
            ptr::null_mut(),
            candidate,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => candidate,
            Err(published) => {
                // SAFETY: the failed exchange leaves this unpublished allocation owned here.
                drop(unsafe { Box::from_raw(candidate) });
                published
            }
        };
        // SAFETY: the winning allocation is initialized and retained until this owner drops.
        unsafe { &*pointer }
    }
}

impl<T: Send + Sync> Drop for Published<T> {
    fn drop(&mut self) {
        let pointer = *self.0.get_mut();
        if !pointer.is_null() {
            // SAFETY: exclusive ownership at drop excludes users; publication transfers one Box.
            drop(unsafe { Box::from_raw(pointer) });
        }
    }
}

struct Directory(Box<[Published<UniformPage>]>);

/// The sole index and owner of uniform storage. Game threads reserve pages for direct updates.
/// The executor reserves them for virtual updates and alone mutates known bytes. Relaxed byte
/// and mask atomics permit concurrent reservation through shared references without exposing
/// mutable memory across threads.
pub(crate) struct UniformPages {
    directories: Box<[Published<Directory>]>,
}

/// The executor's list of the uniform pages that hold kept bytes, by address: a discard visits
/// only those, so a written range without kept bytes costs one search.
#[derive(Default)]
pub(super) struct ShadowedPages(Vec<u64>);

impl ShadowedPages {
    /// A retained update may be in the recorder or already submitted to the GPU.
    pub(super) fn touches(&self, range: &std::ops::Range<u64>) -> bool {
        let first = self
            .0
            .partition_point(|&page| page + PAGE_SIZE <= range.start);
        self.0.get(first).is_some_and(|&page| page < range.end)
    }

    /// Keeps `bytes` at `address`, which completion `completion` writes to memory.
    pub(super) fn write(
        &mut self,
        uniforms: &UniformPages,
        address: u64,
        bytes: &[u8],
        completion: u64,
    ) {
        uniforms.write(address, bytes, completion);
        let end = address + bytes.len() as u64;
        let mut page = address & !(PAGE_SIZE - 1);
        while page < end {
            if let Err(at) = self.0.binary_search(&page) {
                self.0.insert(at, page);
            }
            page += PAGE_SIZE;
        }
    }
    /// A GPU write covers `size` bytes at `address`: their kept bytes are stale.
    pub(super) fn discard(&self, uniforms: &UniformPages, address: u64, size: u64) {
        let end = address + size;
        let first = self.0.partition_point(|&page| page + PAGE_SIZE <= address);
        for &page in self.0[first..].iter().take_while(|&&page| page < end) {
            let start = address.max(page);
            uniforms.discard(start, end.min(page + PAGE_SIZE) - start);
        }
    }
    /// Forgets the kept bytes of the pages of `size` bytes at `address` whose last update
    /// completion `retired` covers.
    pub(super) fn retire(
        &mut self,
        uniforms: &UniformPages,
        address: u64,
        size: u64,
        retired: u64,
    ) {
        let end = address + size;
        let first = self.0.partition_point(|&page| page + PAGE_SIZE <= address);
        let mut index = first;
        while let Some(&page) = self.0.get(index)
            && page < end
        {
            if uniforms.retire_page(page, retired) {
                self.0.remove(index);
            } else {
                index += 1;
            }
        }
    }
}

impl UniformPages {
    pub(crate) fn new() -> Self {
        Self {
            directories: (0..DIRECTORIES).map(|_| Published::new()).collect(),
        }
    }

    pub(crate) fn reserve(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = address + size;
        let mut at = address & !(PAGE_SIZE - 1);
        while at < end {
            if self.get(at).is_none() {
                self.reserve_page(at);
            }
            at += PAGE_SIZE;
        }
    }

    #[cold]
    fn reserve_page(&self, address: u64) {
        let page = (address >> PAGE_BITS) as usize;
        let slot = &self.directories[page >> DIRECTORY_BITS];
        let directory = slot.get().unwrap_or_else(|| {
            slot.insert(Directory(
                (0..DIRECTORY_ENTRIES).map(|_| Published::new()).collect(),
            ))
        });
        let slot = &directory.0[page % DIRECTORY_ENTRIES];
        if slot.get().is_none() {
            slot.insert(UniformPage::new());
        }
    }

    fn get(&self, address: u64) -> Option<&UniformPage> {
        let page = usize::try_from(address >> PAGE_BITS).ok()?;
        self.directories.get(page >> DIRECTORY_BITS)?.get()?.0[page % DIRECTORY_ENTRIES].get()
    }

    /// Replaces the bytes of `bytes`, which start at `address`, that are kept.
    pub(super) fn overlay(&self, address: u64, bytes: &mut [u8]) {
        let mut done = 0;
        while done < bytes.len() {
            let at = address + done as u64;
            let offset = (at % PAGE_SIZE) as usize;
            let count = (bytes.len() - done).min(BYTES - offset);
            if let Some(page) = self.get(at) {
                page.overlay(offset, &mut bytes[done..done + count]);
            }
            done += count;
        }
    }

    /// Forgets the kept bytes of `size` bytes at `address`, inside one page.
    fn discard(&self, address: u64, size: u64) {
        if let Some(page) = self.get(address) {
            set_bits(
                &page.valid,
                (address % PAGE_SIZE) as usize,
                size as usize,
                false,
            );
        }
    }

    /// Forgets every kept byte of the page at `address` when completion `retired` covers its
    /// last update, so memory holds all of its updates; true when it did.
    fn retire_page(&self, address: u64, retired: u64) -> bool {
        let Some(page) = self.get(address) else {
            return true;
        };
        let retires = page.updated.load(Ordering::Relaxed) <= retired;
        if retires {
            set_bits(&page.valid, 0, BYTES, false);
        }
        retires
    }
    /// Keeps `bytes` at `address`, which completion `completion` writes to memory.
    fn write(&self, address: u64, mut bytes: &[u8], completion: u64) {
        let mut at = address;
        while !bytes.is_empty() {
            let offset = (at % PAGE_SIZE) as usize;
            let count = bytes.len().min(BYTES - offset);
            let page = self
                .get(at)
                .expect("the writer reserves its metadata pages");
            for (byte, &value) in page.bytes[offset..offset + count]
                .iter()
                .zip(&bytes[..count])
            {
                byte.store(value, Ordering::Relaxed);
            }
            set_bits(&page.valid, offset, count, true);
            page.updated.store(completion, Ordering::Relaxed);
            at += count as u64;
            bytes = &bytes[count..];
        }
    }
}

struct UniformPage {
    bytes: [AtomicU8; BYTES],
    valid: [AtomicU64; MASK_WORDS],
    /// The completion of the page's last update.
    updated: AtomicU64,
}

impl UniformPage {
    fn new() -> Self {
        Self {
            bytes: [const { AtomicU8::new(0) }; BYTES],
            valid: [const { AtomicU64::new(0) }; MASK_WORDS],
            updated: AtomicU64::new(0),
        }
    }

    /// Replaces the bytes of `bytes`, from `offset` of the page, that are kept; a mask word
    /// without kept bytes skips its 64 bytes.
    fn overlay(&self, offset: usize, bytes: &mut [u8]) {
        let bits = u64::BITS as usize;
        let mut at = 0;
        while at < bytes.len() {
            let byte = offset + at;
            let count = (bytes.len() - at).min(bits - byte % bits);
            let mut valid = self.valid[byte / bits].load(Ordering::Relaxed) >> (byte % bits);
            if count < bits {
                valid &= (1 << count) - 1;
            }
            while valid != 0 {
                let index = valid.trailing_zeros() as usize;
                bytes[at + index] = self.bytes[byte + index].load(Ordering::Relaxed);
                valid &= valid - 1;
            }
            at += count;
        }
    }
}

fn set_bits(mask: &[AtomicU64], offset: usize, size: usize, set: bool) {
    let end = offset + size;
    let mut at = offset;
    while at < end {
        let bits = (end - at).min(u64::BITS as usize - at % u64::BITS as usize);
        let value = (u64::MAX >> (u64::BITS as usize - bits)) << (at % u64::BITS as usize);
        let word = &mask[at / u64::BITS as usize];
        let previous = word.load(Ordering::Relaxed);
        word.store(
            if set {
                previous | value
            } else {
                previous & !value
            },
            Ordering::Relaxed,
        );
        at += bits;
    }
}
