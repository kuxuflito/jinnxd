//! The device memory the address segments' units show on a device whose units bind device
//! memory only. Every unit that a live pool holds bytes of has one home, whichever pools share
//! it, so each byte has one GPU home that every path reaches through the segment. A unit gets
//! its home when the first pool over it is added and loses it when the last one is released.
use jinnxd_gpu::HostDriverError;
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;
use jinnxd_vulkan::{
    driver::{BufferIndex, DriverPoolBuffer, DriverRecorder, PoolBufferPlacement, UnitMemory},
    gal::BufferAccess,
};
use std::{collections::BTreeMap, ops::Range};

/// The most bytes one allocation of homes spans.
const BLOCK_BYTES: u64 = 64 << 20;

/// A unit's home: a unit of block `block`'s memory, from `offset`, and the live pools over the
/// unit.
struct Home {
    block: usize,
    offset: u64,
    users: u32,
}

/// One allocation of device memory that holds the homes of neighbouring units, and how many of
/// them are live.
struct Block {
    buffer: DriverPoolBuffer,
    live: u32,
}

/// The units' homes by GPU address, in blocks of device memory.
#[derive(Default)]
pub(super) struct UnitHomes {
    homes: BTreeMap<u64, Home>,
    blocks: Vec<Option<Block>>,
    free: Vec<usize>,
}

impl UnitHomes {
    /// Counts one more live pool over each unit of `units`, a unit-aligned range, and gives the
    /// units without a home one, in blocks of consecutive new units. The first and last unit of
    /// `units` take blocks of their own: they are the units a neighbouring pool can share, so
    /// that the rest of the memory leaves with this pool.
    pub(super) fn add_users(
        &mut self,
        units: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut new: Vec<Range<u64>> = Vec::new();
        for unit in units.clone().step_by(SEGMENT_UNIT_BYTES as usize) {
            if let Some(home) = self.homes.get_mut(&unit) {
                home.users += 1;
                continue;
            }
            let edge = unit == units.start || unit + SEGMENT_UNIT_BYTES == units.end;
            match new.last_mut() {
                Some(run)
                    if run.end == unit
                        && !edge
                        && run.start != units.start
                        && run.end - run.start < BLOCK_BYTES =>
                {
                    run.end += SEGMENT_UNIT_BYTES;
                }
                _ => new.push(unit..unit + SEGMENT_UNIT_BYTES),
            }
        }
        for run in new {
            let size = run.end - run.start;
            let buffer = recorder.create_pool_buffer(
                size,
                BufferAccess::DEVICE_MEMORY,
                PoolBufferPlacement::Units { phase: 0 },
            )?;
            let block = Block {
                buffer,
                live: (size / SEGMENT_UNIT_BYTES) as u32,
            };
            let index = match self.free.pop() {
                Some(index) => {
                    self.blocks[index] = Some(block);
                    index
                }
                None => {
                    self.blocks.push(Some(block));
                    self.blocks.len() - 1
                }
            };
            for unit in run.clone().step_by(SEGMENT_UNIT_BYTES as usize) {
                self.homes.insert(
                    unit,
                    Home {
                        block: index,
                        offset: unit - run.start,
                        users: 1,
                    },
                );
            }
        }
        Ok(())
    }

    /// Counts one live pool less over each unit of `units`, a unit-aligned range, and takes the
    /// homes of the units no pool is over any more. Returns the buffers of the blocks no home
    /// lies in any more, which the caller releases once the units that showed them are unbound.
    pub(super) fn remove_users(&mut self, units: Range<u64>) -> Vec<BufferIndex> {
        let mut released = Vec::new();
        for unit in units.step_by(SEGMENT_UNIT_BYTES as usize) {
            let Some(home) = self.homes.get_mut(&unit) else {
                continue;
            };
            home.users -= 1;
            if home.users > 0 {
                continue;
            }
            let block = home.block;
            self.homes.remove(&unit);
            let slot = &mut self.blocks[block];
            let entry = slot.as_mut().expect("a home's block is live");
            entry.live -= 1;
            if entry.live == 0 {
                let emptied = slot.take().expect("checked above");
                released.push(emptied.buffer.index());
                self.free.push(block);
            }
        }
        released
    }

    /// The memory of the home of the unit at `unit`.
    pub(super) fn memory(&self, unit: u64) -> Option<UnitMemory> {
        let home = self.homes.get(&unit)?;
        let block = self.blocks[home.block]
            .as_ref()
            .expect("a home's block is live");
        Some(UnitMemory {
            buffer: block.buffer.index(),
            offset: home.offset,
        })
    }
}
