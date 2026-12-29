//! Reusable backing ranges with allocation ownership retained by mapped aliases.

use crate::{HostMemoryLayout, SharedMemory};
use std::{
    io,
    ops::Range,
    sync::{Arc, Mutex},
};

#[derive(Debug)]
struct Block {
    id: u64,
    backing: SharedMemory,
    free: Vec<Range<usize>>,
    outstanding: usize,
}
#[derive(Debug, Default)]
struct PoolState {
    blocks: Vec<Block>,
    next_id: u64,
}

/// Aligned first-fit allocations in page-sized shared backing blocks.
///
/// All allocations and mapped aliases retain the pool. A block is released when
/// its last allocation retires. Freed ranges preserve bytes until the block is
/// released; callers initialize them as required. Allocation metadata is locked
/// and this pool is unsuitable for fault handlers. Allocation clones share one
/// lease; a range is not reusable until its last clone and mapped alias drop.
#[derive(Clone, Debug)]
pub struct BackingPool {
    state: Arc<Mutex<PoolState>>,
    block_alignment: usize,
}
impl BackingPool {
    pub fn new(block_alignment: usize) -> io::Result<Self> {
        let p = HostMemoryLayout::query().page_size;
        if !block_alignment.is_power_of_two()
            || block_alignment < p
            || block_alignment > isize::MAX as usize
        {
            return Err(invalid(
                "block alignment must be a host-page-sized power of two",
            ));
        }
        Ok(Self {
            state: Arc::new(Mutex::new(PoolState::default())),
            block_alignment,
        })
    }
    pub fn allocate(&self, size: usize, alignment: usize) -> io::Result<SharedAllocation> {
        if size == 0
            || size > isize::MAX as usize
            || !alignment.is_power_of_two()
            || alignment > isize::MAX as usize
        {
            return Err(invalid("allocation size and alignment are invalid"));
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for block in &mut state.blocks {
            if let Some((index, offset)) = find_range(&block.free, size, alignment) {
                reserve_free_metadata(block, 1)?;
                take_range(block, index, offset, size);
                return Ok(self.lease(block, offset, size));
            }
        }
        let block_size = align_up(size, self.block_alignment)
            .filter(|size| *size <= isize::MAX as usize)
            .ok_or_else(|| invalid("backing size overflows"))?;
        let id = state
            .next_id
            .checked_add(1)
            .ok_or_else(|| invalid("allocation identity exhausted"))?;
        state.blocks.try_reserve(1).map_err(io::Error::other)?;
        let backing = SharedMemory::new(block_size)?;
        let mut free = Vec::new();
        free.try_reserve_exact(3).map_err(io::Error::other)?;
        free.push(0..block_size);
        let mut block = Block {
            id,
            backing,
            free,
            outstanding: 0,
        };
        // Offset zero satisfies every valid alignment, including alignments
        // larger than the backing block (these align offsets, not host pointers).
        take_range(&mut block, 0, 0, size);
        let allocation = self.lease(&block, 0, size);
        let index = state
            .blocks
            .partition_point(|old| old.backing.size() < block_size);
        state.blocks.insert(index, block);
        state.next_id = id;
        Ok(allocation)
    }
    pub fn retained_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .blocks
            .iter()
            .map(|block| block.backing.size())
            .sum()
    }
    fn lease(&self, block: &Block, offset: usize, size: usize) -> SharedAllocation {
        SharedAllocation(Arc::new(Lease {
            state: self.state.clone(),
            block: block.id,
            backing: block.backing.clone(),
            offset,
            size,
            active: true,
        }))
    }
}

#[derive(Debug)]
struct Lease {
    state: Arc<Mutex<PoolState>>,
    block: u64,
    backing: SharedMemory,
    offset: usize,
    size: usize,
    active: bool,
}
/// An owned backing slice. `FixedMemory::map_allocation` retains its lease.
///
/// The backing handle is private so mappings cannot accidentally outlive the
/// lease that prevents reuse. Cloning retains the same range; splitting requires
/// sole ownership, including the absence of mapped aliases.
#[derive(Clone, Debug)]
pub struct SharedAllocation(Arc<Lease>);
impl SharedAllocation {
    pub fn offset(&self) -> usize {
        self.0.offset
    }
    pub fn size(&self) -> usize {
        self.0.size
    }
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        self.0.backing.shares_storage_with(&other.0.backing)
    }
    pub(crate) fn backing(&self) -> &SharedMemory {
        &self.0.backing
    }

    /// Splits into independently reclaimable nonempty ranges. Errors return the
    /// original owner. A split with retained aliases is rejected without change.
    pub fn split(self, left_size: usize) -> Result<(Self, Self), (Self, io::Error)> {
        if left_size == 0 || left_size >= self.size() {
            return Err((self, invalid("split must leave two nonempty allocations")));
        }
        let mut lease = match Arc::try_unwrap(self.0) {
            Ok(lease) => lease,
            Err(lease) => {
                return Err((
                    Self(lease),
                    invalid("cannot split an allocation with retained aliases"),
                ));
            }
        };
        {
            let mut state = lease
                .state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let block = state
                .blocks
                .iter_mut()
                .find(|block| block.id == lease.block)
                .expect("retained allocation block");
            if let Err(error) = reserve_free_metadata(block, 1) {
                drop(state);
                return Err((Self(Arc::new(lease)), error));
            }
            block.outstanding += 1;
        }
        let make = |offset, size| {
            Self(Arc::new(Lease {
                state: lease.state.clone(),
                block: lease.block,
                backing: lease.backing.clone(),
                offset,
                size,
                active: true,
            }))
        };
        let left = make(lease.offset, left_size);
        let right = make(lease.offset + left_size, lease.size - left_size);
        lease.active = false;
        Ok((left, right))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let index = state
            .blocks
            .iter()
            .position(|block| block.id == self.block)
            .expect("retained allocation block");
        let block = &mut state.blocks[index];
        let position = block
            .free
            .partition_point(|range| range.start < self.offset);
        // Allocation/split reserves capacity for all outstanding leases, so Drop
        // never needs to allocate while returning a fragmented range.
        block
            .free
            .insert(position, self.offset..self.offset + self.size);
        let mut position = position.saturating_sub(1);
        while position + 1 < block.free.len() {
            if block.free[position].end == block.free[position + 1].start {
                block.free[position].end = block.free.remove(position + 1).end;
            } else {
                position += 1;
            }
        }
        block.outstanding -= 1;
        if block.outstanding == 0 {
            state.blocks.remove(index);
        }
    }
}

fn reserve_free_metadata(block: &mut Block, extra_leases: usize) -> io::Result<()> {
    // Every outstanding lease can add a free interval at retirement. Allocation
    // can also split one free interval into two before that retirement.
    let extra = block
        .outstanding
        .checked_add(extra_leases)
        .and_then(|value| value.checked_add(2))
        .ok_or_else(|| invalid("allocation metadata size overflows"))?;
    block.free.try_reserve(extra).map_err(io::Error::other)
}
fn take_range(block: &mut Block, index: usize, offset: usize, size: usize) {
    let old = block.free.remove(index);
    let mut index = index;
    if old.start < offset {
        block.free.insert(index, old.start..offset);
        index += 1;
    }
    if offset + size < old.end {
        block.free.insert(index, offset + size..old.end);
    }
    block.outstanding += 1;
}
fn find_range(free: &[Range<usize>], size: usize, alignment: usize) -> Option<(usize, usize)> {
    free.iter().enumerate().find_map(|(index, range)| {
        let offset = align_up(range.start, alignment)?;
        if offset.checked_add(size)? <= range.end {
            Some((index, offset))
        } else {
            None
        }
    })
}
fn align_up(value: usize, alignment: usize) -> Option<usize> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
}
fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
