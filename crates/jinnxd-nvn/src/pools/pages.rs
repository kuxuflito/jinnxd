//! Direct page indices for pool ownership and sparse uniform metadata.
use super::UniformPages;
use crate::memory::ADDRESS_SPACE_SIZE;
use jinnxd_memory::PAGE_SIZE;
use std::sync::Arc;

const PAGE_BITS: u32 = PAGE_SIZE.trailing_zeros();
const DIRECTORY_BITS: u32 = 12;
const DIRECTORY_ENTRIES: usize = 1 << DIRECTORY_BITS;
const DIRECTORIES: usize = (ADDRESS_SPACE_SIZE >> (PAGE_BITS + DIRECTORY_BITS)) as usize;

#[derive(Clone, Default)]
pub(super) struct Page {
    pub(super) pool: Option<u32>,
}

#[derive(Clone)]
pub(crate) struct Pages {
    directories: Box<[Option<Arc<[Page]>>]>,
    pub(super) uniforms: Arc<UniformPages>,
}

impl Pages {
    pub(super) fn new(uniforms: Arc<UniformPages>) -> Self {
        Self {
            directories: Box::default(),
            uniforms,
        }
    }

    pub(super) fn get(&self, address: u64) -> Option<&Page> {
        let page = usize::try_from(address >> PAGE_BITS).ok()?;
        self.directories
            .get(page >> DIRECTORY_BITS)?
            .as_ref()?
            .get(page % DIRECTORY_ENTRIES)
    }

    /// Resource creation alone grows the page index.
    pub(super) fn ensure(&mut self, address: u64) -> &mut Page {
        if self.directories.is_empty() {
            self.directories = (0..DIRECTORIES).map(|_| None).collect();
        }
        let page = (address >> PAGE_BITS) as usize;
        let directory = self.directories[page >> DIRECTORY_BITS]
            .get_or_insert_with(|| (0..DIRECTORY_ENTRIES).map(|_| Page::default()).collect());
        &mut Arc::make_mut(directory)[page % DIRECTORY_ENTRIES]
    }
}
