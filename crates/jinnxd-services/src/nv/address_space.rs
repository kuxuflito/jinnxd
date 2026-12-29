mod free_order;
use super::{Kind, NvDriver, control_gpu::GpuModel, wire::*};
use crate::nv::IoctlBuffer;
use free_order::FreeOrder;
use jinnxd_gpu::{GpuAddressSpace, MAX_SYNCPOINTS, MappingKind};
use jinnxd_ipc::ServiceFault;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    sync::{Arc, Mutex},
};
struct Mapping {
    end: u64,
    cpu: u64,
    placement: Placement,
}

/// Where a `MapBufferEx` mapping lies.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// At an address the allocator chose; unmapping releases the range.
    Allocated,
    /// At the guest's address inside a reservation.
    Fixed,
    /// At a guest address that failed validation: metadata only, with no
    /// pages mapped.
    Rejected,
}

/// A range `AllocSpace` reserved for fixed-address mappings.
struct Reservation {
    end: u64,
    /// Its unmapped pages are sparse: GPU reads of them return zero and
    /// writes to them are dropped.
    sparse: bool,
}

/// `AllocSpace` flag: the range starts at the requested offset.
const ALLOC_SPACE_FIXED: u32 = 1;
/// `AllocSpace` flag: the range's unmapped pages are sparse.
const ALLOC_SPACE_SPARSE: u32 = 2;

pub(super) struct AddressSpace {
    pub memory: Arc<Mutex<GpuAddressSpace>>,
    free: BTreeMap<u64, u64>,
    order: FreeOrder,
    reservations: BTreeMap<u64, Reservation>,
    maps: BTreeMap<u64, Mapping>,
    model: GpuModel,
    /// Whether `InitializeEx` attached the device to a Switch 2 server
    /// address space. The graphics server then allocates every GPU address
    /// in it, so the device's own allocator stays unused.
    attached: bool,
}
impl AddressSpace {
    /// Creates an address space over the opening process memory manager.
    pub(super) fn new(memory: Arc<Mutex<GpuAddressSpace>>, model: GpuModel) -> Self {
        Self {
            memory,
            free: BTreeMap::from([(0x1000, 1 << 40)]),
            order: FreeOrder::new(0x1000),
            reservations: BTreeMap::new(),
            maps: BTreeMap::new(),
            model,
            attached: false,
        }
    }
}
/// `InitializeEx` on the Switch 2 GPU: `{u32 flags, u32 server address space
/// id, u32 big page size, u32 reserved, u64 start, u64 end, u64 split}`.
struct InitializeEx {
    space: u32,
}
impl InitializeEx {
    const SIZE: usize = 40;
    fn decode(a: &IoctlBuffer<'_>) -> Result<Self, ServiceFault> {
        require_size(a, Self::SIZE)?;
        Ok(Self {
            space: u32_at(a, 4)?,
        })
    }
}
impl AddressSpace {
    /// Attaches the device to `owner`'s server address space named by
    /// `InitializeEx`, before anything is mapped.
    fn attach(
        &mut self,
        driver: &NvDriver,
        owner: u64,
        request: &InitializeEx,
    ) -> Result<(), ServiceFault> {
        if !self.maps.is_empty() || !self.reservations.is_empty() || self.attached {
            return Err(fault("NV address space is attached after use"));
        }
        self.memory = driver.server_space(owner, request.space)?;
        self.attached = true;
        Ok(())
    }
}
/// Default search start and address space end.
const SEARCH_START: u64 = 1 << 32;
const ADDRESS_SPACE_END: u64 = 1 << 40;
impl AddressSpace {
    fn find_free(
        &self,
        size: u64,
        alignment: u64,
    ) -> Result<Option<(u64, u64, u64)>, ServiceFault> {
        allocator_trace!(
            "GetFreeAddress",
            "Searching for a free address @ 0x{SEARCH_START:X} of size 0x{size:X}."
        );
        let invalid_order = || fault("invalid NV free-range order");
        let mut target = self.order.last().ok_or_else(invalid_order)?;
        allocator_trace!(
            "GetFreeAddress",
            "Target address set to start of the last available range: 0x{target:X}."
        );
        let mut address = SEARCH_START;
        let mut reached_end = false;
        while address < ADDRESS_SPACE_END && target != 0 {
            if address >= target {
                let end = self.free.get(&target).copied().unwrap_or(0);
                if address.checked_add(size).is_some_and(|limit| limit <= end) {
                    allocator_trace!(
                        "GetFreeAddress",
                        "Found a suitable free address range from 0x{target:X} to 0x{end:X} for 0x{address:X}."
                    );
                    return Ok(Some((target, end, address)));
                }
                allocator_trace!(
                    "GetFreeAddress",
                    "Address requirements exceeded the available space in the target range."
                );
                let index = self.order.index(target).ok_or_else(invalid_order)?;
                if let Some(next) = self.order.next(index) {
                    target = self.order.address(next).ok_or_else(invalid_order)?;
                    allocator_trace!(
                        "GetFreeAddress",
                        "Moved search to successor range starting at 0x{target:X}."
                    );
                } else if reached_end {
                    allocator_trace!(
                        "GetFreeAddress",
                        "Exiting loop, a full pass has already been completed w/ no suitable free address range."
                    );
                    break;
                } else {
                    reached_end = true;
                    address = SEARCH_START;
                    target = self
                        .free
                        .range(..=address)
                        .next_back()
                        .map_or(0, |(&start, _)| start);
                    allocator_trace!(
                        "GetFreeAddress",
                        "Reached the end of the available free ranges, restarting loop @ 0x{target:X} for 0x{address:X}."
                    );
                }
            } else {
                address = address.wrapping_add(0x1000 * (target / 0x1000 - address / 0x1000));
                let remainder = address % alignment;
                if remainder != 0 {
                    let Some(aligned) = address
                        .checked_sub(remainder)
                        .and_then(|address| address.checked_add(alignment))
                    else {
                        return Ok(None);
                    };
                    address = aligned;
                }
                allocator_trace!(
                    "GetFreeAddress",
                    "Reset and aligned address to {address:X}."
                );
                if address
                    .checked_add(size)
                    .is_none_or(|end| end > ADDRESS_SPACE_END)
                    && !reached_end
                {
                    reached_end = true;
                    address = SEARCH_START;
                    target = self
                        .free
                        .range(..=address)
                        .next_back()
                        .map_or(0, |(&start, _)| start);
                    allocator_trace!(
                        "GetFreeAddress",
                        "Address requirements exceeded the capacity of available address space, restarting loop @ 0x{target:X} for 0x{address:X}."
                    );
                }
            }
        }
        allocator_trace!(
            "GetFreeAddress",
            "No suitable address range found; returning: 0x0."
        );
        Ok(None)
    }
    fn allocate(
        &mut self,
        size: u64,
        alignment: u64,
        fixed: Option<u64>,
    ) -> Result<Option<u64>, ServiceFault> {
        let Some(alignment) = alignment
            .max(1)
            .checked_add(0xfff)
            .map(|value| value & !0xfff)
        else {
            return Ok(None);
        };
        let (start, end, address) = if let Some(address) = fixed {
            let Some((&start, &end)) = self.free.range(..=address).next_back() else {
                return Ok(None);
            };
            if address.checked_add(size).is_none_or(|limit| limit > end) {
                return Ok(None);
            }
            (start, end, address)
        } else {
            let Some(range) = self.find_free(size, alignment)? else {
                return Ok(None);
            };
            range
        };
        let Some(limit) = address.checked_add(size) else {
            return Ok(None);
        };
        let invalid_order = || fault("invalid NV free-range order");
        allocator_trace!(
            "AllocateRange",
            "Allocating range from 0x{address:X} to 0x{limit:X}."
        );
        if start < address {
            allocator_trace!(
                "AllocateRange",
                "Created smaller address range from 0x{start:X} to 0x{address:X}."
            );
            self.free.insert(start, address);
        } else {
            self.free.remove(&start);
        }
        if limit < end {
            allocator_trace!(
                "AllocateRange",
                "Created smaller address range from 0x{limit:X} to 0x{end:X}."
            );
            self.free.insert(limit, end);
            let index = self.order.index(start).ok_or_else(invalid_order)?;
            self.order
                .insert_after(index, limit)
                .ok_or_else(invalid_order)?;
        }
        if address == start {
            self.order.remove(start).ok_or_else(invalid_order)?;
        }
        Ok(Some(address))
    }
    fn release(&mut self, address: u64, size: u64) -> Result<(), ServiceFault> {
        let mut start = address;
        let mut end = address.wrapping_add(size);
        allocator_trace!(
            "DeallocateRange",
            "Deallocating address range from 0x{start:X} to 0x{end:X}."
        );
        let Some((&floor, _)) = self.free.range(..=address).next_back() else {
            return Ok(());
        };
        let invalid_order = || fault("invalid NV free-range order");
        let mut node = self.order.index(floor).ok_or_else(invalid_order)?;
        let neighbor_address = |index| {
            let address = self.order.address(index).ok_or_else(invalid_order)?;
            let index = self.order.index(address).ok_or_else(invalid_order)?;
            self.order.address(index).ok_or_else(invalid_order)
        };
        // Resolve predecessor then successor through the dictionary
        // before merge tests, even when a neighbor lies outside this range.
        let mut previous = self
            .order
            .previous(node)
            .map(&neighbor_address)
            .transpose()?;
        let mut next = self.order.next(node).map(&neighbor_address).transpose()?;
        // The floor is an insertion anchor, not one of the merged ranges.
        while let Some(address) = previous {
            if self.free.get(&address).copied().unwrap_or(0) < start {
                break;
            }
            start = address;
            let index = self.order.index(address).ok_or_else(invalid_order)?;
            previous = self
                .order
                .previous(index)
                .and_then(|index| self.order.address(index));
            node = self.order.previous(node).ok_or_else(invalid_order)?;
            self.free.remove(&address);
            self.order.remove(address).ok_or_else(invalid_order)?;
        }
        while let Some(address) = next {
            if address > end {
                break;
            }
            end = end.max(self.free.get(&address).copied().unwrap_or(0));
            let index = self.order.index(address).ok_or_else(invalid_order)?;
            next = self
                .order
                .next(index)
                .and_then(|index| self.order.address(index));
            self.free.remove(&address);
            self.order.remove(address).ok_or_else(invalid_order)?;
        }
        allocator_trace!(
            "DeallocateRange",
            "Deallocation resulted in new free range from 0x{start:X} to 0x{end:X}."
        );
        self.free.insert(start, end);
        self.order
            .insert_after(node, start)
            .ok_or_else(invalid_order)?;
        Ok(())
    }
    /// Fails an ioctl the device does not serve: another magic or variant,
    /// GetSyncRoMap on the Switch GPU, and on an attached device the ioctls
    /// that use the device's own allocator (AllocSpace, FreeSpace,
    /// UnmapBuffer, MapBufferEx and Remap), which it does not own there.
    fn admit(&self, command: Ioctl, variant: u32) -> Result<(), ServiceFault> {
        let number = command.number();
        if command.magic() != 0x41
            || (variant != 1 && !(variant == 12 && number == 8))
            || (number == 11 && matches!(self.model, GpuModel::Gm20b))
        {
            return Err(fault("NV ioctl is not implemented"));
        }
        if self.attached && matches!(number, 2 | 3 | 5 | 6 | 20) {
            return Err(fault(
                "NV address space allocation in a server address space",
            ));
        }
        Ok(())
    }
    pub fn ioctl(
        &mut self,
        driver: &NvDriver,
        command: Ioctl,
        a: &mut IoctlBuffer<'_>,
        variant: u32,
        current_fd: i32,
        owner: u64,
    ) -> Result<u32, ServiceFault> {
        self.admit(command, variant)?;
        let ga10f = matches!(self.model, GpuModel::Ga10f);
        let size = match command.number() {
            1 => 4,
            2 => 24,
            3 => 16,
            5 => 8,
            6 | 9 => 40,
            8 => 64,
            11 => 16,
            _ => 0,
        };
        require_size(a, size)?;
        match command.number() {
            1 => {
                let fd = u32_at(a, 0)? as i32;
                if fd == current_fd {
                    return Err(fault("invalid channel for NV address-space binding"));
                }
                let device = { driver.registry.lock().unwrap().devices.get(&fd).cloned() }
                    .ok_or_else(|| fault("invalid channel for NV address-space binding"))?;
                let kind = device.kind.lock().unwrap();
                let Kind::Channel(channel) = &*kind else {
                    return Err(fault("invalid channel for NV address-space binding"));
                };
                driver
                    .runtime
                    .bind_address_space(channel.id, self.memory.clone())
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                driver.bind_server_channel(&self.memory, channel.id);
                Ok(0)
            }
            2 => {
                let size = u32_at(a, 0)? as u64 * u32_at(a, 4)? as u64;
                if size == 0 {
                    // No pages, or pages of no size.
                    return Ok(11);
                }
                let flags = u32_at(a, 8)?;
                let offset = u64_at(a, 16)?;
                let address = self.allocate(
                    size,
                    offset,
                    (flags & ALLOC_SPACE_FIXED != 0).then_some(offset),
                )?;
                put64(a, 16, address.unwrap_or(0))?;
                if let Some(address) = address {
                    let sparse = flags & ALLOC_SPACE_SPARSE != 0;
                    // The allocator consumed the range, so no reservation
                    // starts at its address.
                    self.reservations.insert(
                        address,
                        Reservation {
                            end: address.wrapping_add(size),
                            sparse,
                        },
                    );
                    if sparse {
                        self.memory
                            .lock()
                            .unwrap()
                            .reserve_sparse(address, size)
                            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    }
                    Ok(0)
                } else {
                    log::warn!(target: "ServiceNv", "AllocSpace: Failed to allocate size {size:016x}!");
                    Ok(6)
                }
            }
            3 => {
                let address = u64_at(a, 0)?;
                let size = u32_at(a, 8)? as u64 * u32_at(a, 12)? as u64;
                let end = address.wrapping_add(size);
                // Only a whole reservation is freed.
                let reservation = match self.reservations.entry(address) {
                    Entry::Occupied(entry) if entry.get().end == end => entry.remove(),
                    _ => {
                        log::warn!(
                            target: "ServiceNv",
                            "FreeSpace: Failed to free offset 0x{address:016x} size 0x{size:016x}!"
                        );
                        return Ok(11);
                    }
                };
                self.release(address, size)?;
                // The fixed mappings inside go with the range.
                let mut inside = self.maps.split_off(&address);
                self.maps.append(&mut inside.split_off(&end));
                let unmapped = if reservation.sparse {
                    driver
                        .runtime
                        .release_sparse_address_space(&self.memory, address, size)
                } else {
                    driver
                        .runtime
                        .unmap_address_space(&self.memory, address, size)
                };
                unmapped.map_err(|e| ServiceFault::Native(Box::new(e)))?;
                Ok(0)
            }
            5 => {
                let address = u64_at(a, 0)?;
                match self.maps.remove(&address) {
                    Some(mapping) if mapping.placement != Placement::Rejected => {
                        let size = mapping.end - address;
                        if mapping.placement == Placement::Allocated {
                            self.release(address, size)?;
                        }
                        // Pages inside a sparse reservation become sparse.
                        driver
                            .runtime
                            .unmap_address_space(&self.memory, address, size)
                            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    }
                    Some(_) => {}
                    None => log::warn!(
                        target: "ServiceNv",
                        "UnmapBuffer: Invalid buffer offset {address:016x}!"
                    ),
                }
                Ok(0)
            }
            6 => {
                let flags = u32_at(a, 0)?;
                let kind = MappingKind(u32_at(a, 4)? as u8);
                let handle = u32_at(a, 8)?;
                let page_size = u32_at(a, 12)? as u64;
                let buffer_offset = u64_at(a, 16)?;
                let mapping_size = u64_at(a, 24)?;
                let offset = u64_at(a, 32)?;
                if flags & 0x100 != 0 {
                    let not_mapped = || {
                        log::warn!(target: "ServiceNv", "MapBufferEx: Address 0x{offset:016x} not mapped!");
                        Ok(11)
                    };
                    let Some((&start, map)) = self.maps.range(..=offset).next_back() else {
                        return not_mapped();
                    };
                    if offset >= map.end {
                        return not_mapped();
                    }
                    let _ = start;
                    driver
                        .runtime
                        .map_address_space(
                            &self.memory,
                            offset.wrapping_add(buffer_offset),
                            map.cpu.wrapping_add(buffer_offset),
                            mapping_size,
                            kind,
                        )
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    return Ok(0);
                }
                let maps = driver.maps.lock().unwrap();
                let Some(map) = maps.handles.get(&handle) else {
                    log::warn!(target: "ServiceNv", "MapBufferEx: Invalid NvMap handle 0x{handle:08x}!");
                    return Ok(11);
                };
                let cpu = map.address.wrapping_add(buffer_offset);
                let size = if mapping_size == 0 {
                    map.size as u64
                } else {
                    mapping_size
                };
                let alignment = if page_size == 0 {
                    map.align as u64
                } else {
                    page_size
                };
                drop(maps);
                let placement = if flags & 1 == 0 {
                    Placement::Allocated
                } else {
                    Placement::Fixed
                };
                let address = if placement == Placement::Allocated {
                    let Some(address) = self.allocate(size, alignment, None)? else {
                        put64(a, 32, 0)?;
                        log::warn!(target: "ServiceNv", "MapBufferEx: Failed to map size 0x{size:016x}!");
                        return Ok(11);
                    };
                    address
                } else {
                    let valid = size > 0
                        && offset.checked_add(size).is_some()
                        && offset & alignment.wrapping_sub(1) == 0
                        && self
                            .reservations
                            .range(..=offset)
                            .next_back()
                            .is_some_and(|(_, reservation)| offset + size <= reservation.end)
                        && !self
                            .maps
                            .iter()
                            .any(|(&s, m)| s < offset.wrapping_add(size) && m.end > offset);
                    // Record map metadata even after fixed-address validation fails.
                    if !valid {
                        log::warn!(
                            target: "ServiceNv",
                            "MapBufferEx: Failed to map fixed buffer with offset 0x{offset:016x}, size 0x{size:016x} and alignment 0x{alignment:016x}!"
                        );
                        self.maps.insert(
                            offset,
                            Mapping {
                                end: offset.wrapping_add(size),
                                cpu,
                                placement: Placement::Rejected,
                            },
                        );
                        return Ok(11);
                    }
                    offset
                };
                driver
                    .runtime
                    .map_address_space(&self.memory, address, cpu, size, kind)
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                put64(a, 32, address)?;
                self.maps.insert(
                    address,
                    Mapping {
                        end: address.wrapping_add(size),
                        cpu,
                        placement,
                    },
                );
                Ok(0)
            }
            8 => {
                let count = (u32_at(a, 8)? as usize / 24).min(2);
                for i in 0..count {
                    let (start, end, page) = if i == 0 {
                        (1u64 << 32, 0x400000000u64, 0x1000u32)
                    } else {
                        (0x400000000, 1 << 37, 0x10000)
                    };
                    let at = 16 + i * 24;
                    put64(a, at, start)?;
                    put32(a, at + 8, page)?;
                    put32(a, at + 12, 0)?;
                    put64(a, at + 16, (end - start) / page as u64)?;
                }
                put32(a, 8, 48)?;
                Ok(0)
            }
            9 => {
                let request = InitializeEx::decode(a)?;
                if ga10f {
                    self.attach(driver, owner, &request)?;
                } else {
                    crate::stub!(class "ServiceNv", "InitializeEx");
                }
                Ok(0)
            }
            // `GetSyncRoMap {u64 address, u32 stride, u32 count}`: where the
            // GPU reads syncpoint values. Host acquires of the range read
            // the syncpoints; nothing maps it. It lies above the user
            // partition, the only range the graphics server maps into an
            // attached device's space.
            11 => {
                if !self.attached {
                    return Err(fault("NV syncpoint map before InitializeEx"));
                }
                put64(a, 0, jinnxd_gpu::SYNCPOINT_SHIM)?;
                put32(a, 8, jinnxd_gpu::SYNCPOINT_SHIM_STRIDE as u32)?;
                put32(a, 12, MAX_SYNCPOINTS as u32)?;
                Ok(0)
            }
            20 => {
                for offset in (0..a.len() / 20).map(|index| index * 20) {
                    let kind = MappingKind((u32_at(a, offset)? >> 16) as u8);
                    let handle = u32_at(a, offset + 4)?;
                    let gpu = (u32_at(a, offset + 12)? as u64) << 16;
                    let size = (u32_at(a, offset + 16)? as u64) << 16;
                    if handle == 0 {
                        driver
                            .runtime
                            .unmap_address_space(&self.memory, gpu, size)
                            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    } else {
                        let maps = driver.maps.lock().unwrap();
                        let Some(map) = maps.handles.get(&handle) else {
                            log::warn!(target: "ServiceNv", "Remap: Invalid NvMap handle 0x{handle:08x}!");
                            return Ok(11);
                        };
                        let cpu = map
                            .address
                            .wrapping_add((u32_at(a, offset + 8)? as u64) << 16);
                        driver
                            .runtime
                            .map_address_space(&self.memory, gpu, cpu, size, kind)
                            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    }
                }
                Ok(0)
            }
            _ => Err(fault("NV ioctl is not implemented")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_release_keeps_floor_and_allocates_merged_successor() {
        let mut space = AddressSpace::new(
            Arc::new(Mutex::new(GpuAddressSpace::default())),
            GpuModel::Gm20b,
        );
        for address in [0x100000000, 0x100001000, 0x100002000] {
            assert_eq!(space.allocate(0x1000, 0x1000, None).unwrap(), Some(address));
        }
        space.release(0x100001000, 0x1000).unwrap();
        space.release(0x100000000, 0x1000).unwrap();
        space.release(0x100002000, 0x1000).unwrap();
        assert_eq!(
            space.allocate(0x3000, 0x1000, None).unwrap(),
            Some(0x100002000)
        );
        assert_eq!(space.allocate(0x20000000000, 0x1000, None).unwrap(), None);
        assert_eq!(
            space.allocate(0x1000, 0x1000, None).unwrap(),
            Some(0x100005000)
        );
    }
}
