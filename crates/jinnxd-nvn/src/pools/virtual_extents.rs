//! The GPU reservations of the live virtual pools, in executor order, and which of them are
//! addressed: the driver gave the game an address in them. A program can compute addresses in
//! those pools only, so only their mappings are bound for programs that access addresses; the
//! units of the others bind at the first command that uses them.
use super::HostPools;
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::DriverRecorder;
use std::{collections::BTreeMap, ops::Range};

/// The virtual pools' reservations by start address.
#[derive(Default)]
pub(super) struct VirtualExtents(BTreeMap<u64, Extent>);

struct Extent {
    end: u64,
    /// The game holds an address in the pool.
    addressed: bool,
}

impl VirtualExtents {
    /// The reservation that holds `address`.
    fn at(&self, address: u64) -> Option<&Extent> {
        self.0
            .range(..=address)
            .next_back()
            .map(|(_, extent)| extent)
            .filter(|extent| address < extent.end)
    }

    /// Whether the game holds an address in the pool at `address`.
    pub(super) fn is_addressed(&self, address: u64) -> bool {
        self.at(address).is_some_and(|extent| extent.addressed)
    }
}

impl HostPools {
    pub(crate) fn add_virtual_pool(&mut self, range: Range<u64>) {
        self.virtual_pools.0.insert(
            range.start,
            Extent {
                end: range.end,
                addressed: false,
            },
        );
    }

    pub(crate) fn remove_virtual_pool(&mut self, start: u64) {
        self.virtual_pools.0.remove(&start);
    }

    /// Records that the game holds an address in the virtual pool at `start`, and binds the
    /// pool's mappings where programs already access addresses.
    pub(crate) fn address_virtual_pool(
        &mut self,
        start: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(extent) = self.virtual_pools.0.get_mut(&start) else {
            return Ok(());
        };
        extent.addressed = true;
        let end = extent.end;
        self.bind_addressed(start..end, recorder)
    }

    /// `maximum` bytes from virtual `address`, or fewer where its pool ends before them.
    pub(super) fn virtual_extent(&self, address: u64, maximum: u64) -> u64 {
        self.virtual_pools
            .at(address)
            .map_or(maximum, |extent| maximum.min(extent.end - address))
    }
}
