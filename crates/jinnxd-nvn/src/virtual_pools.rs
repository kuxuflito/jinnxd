//! Virtual memory pools and their mappings onto the storage of other pools. A virtual pool has no
//! storage: it is a GPU address range in a window that no process address reaches, whose pages
//! `nvnMemoryPoolMapVirtual` maps to the storage of physical or ordinary pools, its sources. The
//! call changes the mapping at once, on the calling thread, as the console's driver changes the
//! address space before it returns. The images of the virtual pool's textures then resolve their
//! storage again (`ImageTable::remap`). The executor updates the shader address mappings and
//! moves each changed image to its new storage before submissions made after the call. Earlier
//! outstanding work may use either mapping.
use super::{
    entries::{Driver, Entry},
    executor::Work,
    guest::{self, Result},
    image_table::{Backing, ImageTable, Rebacking, Storage},
    memory::{Pool, PoolKind},
    objects::{self, Arena, Objects},
    release::storage_class::{StorageClassRequest, StorageKinds},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_gpu::ImagePageMapping;
use std::{collections::BTreeMap, ops::Range};

/// The GPU addresses of virtual pools: above every address of a 39-bit process address space,
/// within the GPU's 40-bit one.
pub(crate) const WINDOW: Range<u64> = 1 << 39..1 << 40;
/// The unit mapping requests are checked against. The driver shifts offsets and sizes by the
/// virtual pool's page shift. It is 16 on API 231. On earlier releases the shift is unknown;
/// 64 KiB is a multiple of all candidate page sizes.
pub(crate) const MAPPING_UNIT: u64 = 0x10000;
/// The bytes of an `NVNmappingRequest`: physical pool, physical offset, virtual offset, size,
/// storage class.
const REQUEST_SIZE: u64 = 0x28;
const REQUEST_PHYSICAL_OFFSET: usize = 0x08;
const REQUEST_VIRTUAL_OFFSET: usize = 0x10;
const REQUEST_SIZE_FIELD: usize = 0x18;
const REQUEST_STORAGE_CLASS: usize = 0x20;

/// A checked update of a virtual GPU range, with no storage for an unmap.
#[derive(Debug)]
pub(crate) struct AddressMapping {
    pub(crate) gpu: Range<u64>,
    pub(crate) storage: Option<BackingAddress>,
}

/// The source pool and storage address at the start of a mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BackingAddress {
    pub(crate) pool: u32,
    pub(crate) address: u64,
}

/// What the host keeps for a virtual pool.
pub(crate) struct VirtualPool {
    /// The first explicit map ends backing on GPU write for the entire reservation.
    tiled: bool,
    /// The GPU address of the pool's first byte.
    address: u64,
    /// The mapped ranges by start offset; they never overlap.
    mappings: BTreeMap<u64, Mapping>,
}
#[derive(Clone, Copy)]
struct Mapping {
    end: u64,
    source: u32,
    source_offset: u64,
}

/// The window's reservations and next free GPU address. Addresses are not reused, so a stale
/// address never names another pool's pages.
pub(crate) struct AddressWindow {
    next: u64,
    /// The live pools' reservations, by increasing start. An address finds its pool here, as the
    /// game's buffers and textures can outlive the pool object they name.
    reservations: Vec<Reservation>,
}
struct Reservation {
    start: u64,
    end: u64,
    /// The game holds an address in it (`Work::AddressVirtualPool`).
    addressed: bool,
}
impl Default for AddressWindow {
    fn default() -> Self {
        Self {
            next: WINDOW.start,
            reservations: Vec::new(),
        }
    }
}
impl AddressWindow {
    /// A GPU address range of `size` bytes; none once the window is exhausted.
    pub(crate) fn allocate(&mut self, size: u64) -> Option<u64> {
        let address = self.next;
        let end = address.checked_add(size.checked_next_multiple_of(MAPPING_UNIT)?)?;
        if end > WINDOW.end {
            return None;
        }
        self.next = end;
        self.reservations.push(Reservation {
            start: address,
            end,
            addressed: false,
        });
        Some(address)
    }

    /// Drops the reservation at `start` of a finalized pool.
    pub(crate) fn release(&mut self, start: u64) {
        if let Ok(index) = self
            .reservations
            .binary_search_by_key(&start, |reservation| reservation.start)
        {
            self.reservations.remove(index);
        }
    }

    /// The reservation that holds `address` while the game holds no address in it.
    fn unaddressed(&mut self, address: u64) -> Option<&mut Reservation> {
        let after = self
            .reservations
            .partition_point(|reservation| reservation.start <= address);
        let reservation = self.reservations.get_mut(after.checked_sub(1)?)?;
        (address < reservation.end && !reservation.addressed).then_some(reservation)
    }
}

/// Returns `address`, a pool's, buffer's or texture's, from the driver's call. A program can
/// reach a virtual pool from the first such address on, so the executor learns of it before the
/// work the game submits with it.
pub(crate) fn return_address(call: &mut HostCall<'_>, driver: &Driver, address: u64) -> Result {
    if WINDOW.contains(&address)
        && driver
            .objects()
            .virtual_addresses
            .unaddressed(address)
            .is_some()
    {
        let Some(mut claim) = driver.claim_work(call, 1)? else {
            return Ok(());
        };
        let mut objects = driver.objects();
        // Another thread can have asked while this one waited for its claim.
        if let Some(reservation) = objects.virtual_addresses.unaddressed(address) {
            reservation.addressed = true;
            driver
                .submit(&mut claim, Work::AddressVirtualPool(reservation.start))
                .map_err(|error| call.fail(error))?;
        }
    }
    guest::set_result(call, address);
    Ok(())
}

impl VirtualPool {
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn new(address: u64) -> Self {
        Self {
            address,
            tiled: false,
            mappings: BTreeMap::new(),
        }
    }
    /// Where the `size` bytes at `offset` are: one contiguous run of one source pool's
    /// storage, or none.
    fn resolve(&self, pools: &Arena<Pool>, offset: u64, size: u64) -> Backing {
        let end = offset + size;
        let first = self
            .mappings
            .range(..=offset)
            .next_back()
            .map_or(offset, |(&start, _)| start);
        let mut covered = offset;
        let mut storage: Option<Storage> = None;
        for (&start, mapping) in self.mappings.range(first..end) {
            if mapping.end <= covered {
                continue;
            }
            if start > covered {
                return Backing::Unmapped;
            }
            let Some(source) = pools.get(mapping.source) else {
                return Backing::Unmapped;
            };
            let address = source.storage + mapping.source_offset + (covered - start);
            match &storage {
                None => {
                    storage = Some(Storage {
                        pool: mapping.source,
                        registration: source.registration,
                        address,
                        cpu_mappable: source.cpu_mappable,
                    });
                }
                Some(first)
                    if first.pool == mapping.source
                        && first.address + (covered - offset) == address => {}
                Some(_) => return Backing::Discontiguous,
            }
            covered = mapping.end.min(end);
            if covered == end {
                break;
            }
        }
        match storage {
            Some(storage) if covered == end => Backing::Storage(storage),
            _ => Backing::Unmapped,
        }
    }
    /// Appends mapped runs and holes of the changed GPU range, relative to the image start.
    fn page_mappings(
        &self,
        pools: &Arena<Pool>,
        image: u64,
        gpu: Range<u64>,
        pages: &mut Vec<ImagePageMapping>,
    ) {
        let mut at = gpu.start - self.address;
        let end = gpu.end - self.address;
        let relative = |at| self.address + at - image;
        let first = self
            .mappings
            .range(..=at)
            .next_back()
            .map_or(at, |(&start, _)| start);
        for (&start, mapping) in self.mappings.range(first..end) {
            if mapping.end <= at {
                continue;
            }
            if at < start {
                pages.push(ImagePageMapping {
                    cpu_mappable: false,
                    offset: relative(at),
                    size: start - at,
                    address: None,
                });
                at = start;
            }
            let next = mapping.end.min(end);
            let pool = pools
                .get(mapping.source)
                .expect("retiring a pool removes its mappings");
            pages.push(ImagePageMapping {
                cpu_mappable: pool.cpu_mappable,
                offset: relative(at),
                size: next - at,
                address: Some(jinnxd_gpu::PoolAddress {
                    pool: jinnxd_gpu::PoolRegistration {
                        id: mapping.source,
                        number: pool.registration,
                    },
                    address: pool.storage + mapping.source_offset + (at - start),
                }),
            });
            at = next;
        }
        if at < end {
            pages.push(ImagePageMapping {
                cpu_mappable: false,
                offset: relative(at),
                size: end - at,
                address: None,
            });
        }
    }
    /// Maps offsets `start..end` to `mapping`, or unmaps them for none, splitting the mappings
    /// the range covers in part.
    fn set(&mut self, start: u64, end: u64, mapping: Option<Mapping>) {
        let tail = |key: u64, mapping: Mapping| Mapping {
            source_offset: mapping.source_offset + (end - key),
            ..mapping
        };
        if let Some((&key, &before)) = self.mappings.range(..start).next_back()
            && before.end > start
        {
            self.mappings.insert(
                key,
                Mapping {
                    end: start,
                    ..before
                },
            );
            if before.end > end {
                self.mappings.insert(end, tail(key, before));
            }
        }
        while let Some((&key, &inside)) = self.mappings.range(start..end).next() {
            self.mappings.remove(&key);
            if inside.end > end {
                self.mappings.insert(end, tail(key, inside));
            }
        }
        if let Some(mapping) = mapping {
            self.mappings.insert(start, mapping);
        }
    }
}

/// The storage of `size` bytes at `offset` in memory pool `pool`; a range past the end of
/// the address space fails the call.
pub(crate) fn backing(
    pools: &Arena<Pool>,
    pool: u32,
    offset: u64,
    size: u64,
    paged: bool,
) -> Result<(Backing, Vec<ImagePageMapping>)> {
    let found = objects::found(pools.get(pool), "memory pool")?;
    let address = found.storage.checked_add(offset);
    if address
        .and_then(|address| address.checked_add(size))
        .is_none()
    {
        log::error!(target: "Nvn", "a texture of {size:#x} bytes at pool offset {offset:#x}");
        return Err(HostCallFailed);
    }
    let mut pages = Vec::new();
    let backing = match &found.kind {
        PoolKind::Virtual(virtual_pool) if paged => {
            let start = virtual_pool.address + offset;
            virtual_pool.page_mappings(pools, start, start..start + size, &mut pages);
            pages.retain(|page| page.address.is_some());
            if virtual_pool.tiled || !pages.is_empty() {
                Backing::Paged
            } else {
                Backing::BeforeTiles
            }
        }
        PoolKind::Virtual(virtual_pool) => virtual_pool.resolve(pools, offset, size),
        PoolKind::Ordinary { .. } | PoolKind::Physical => Backing::Storage(Storage {
            pool,
            registration: found.registration,
            address: found.storage + offset,
            cpu_mappable: found.cpu_mappable,
        }),
    };
    Ok((backing, pages))
}

/// Removes every mapping onto source pool `source`, which the game finalizes, and returns the
/// images whose storage it held.
pub(crate) fn retire(
    objects: &mut Objects,
    source: u32,
    mappings: &mut Vec<AddressMapping>,
) -> Vec<Rebacking> {
    let Objects { pools, images, .. } = objects;
    let mut changed = Vec::new();
    for (id, pool) in pools.iter_mut_with_ids() {
        let PoolKind::Virtual(virtual_pool) = &mut pool.kind else {
            continue;
        };
        let address = virtual_pool.address;
        let mut ranges = Vec::new();
        virtual_pool.mappings.retain(|&start, mapping| {
            let onto = mapping.source == source;
            if onto {
                ranges.push((address + start, address + mapping.end));
            }
            !onto
        });
        if !ranges.is_empty() {
            changed.push((id, ranges));
        }
    }
    let mut rebackings = Vec::new();
    for (id, ranges) in changed {
        rebackings.extend(remap(pools, images, id, &ranges));
        mappings.extend(ranges.into_iter().map(|(start, end)| AddressMapping {
            gpu: start..end,
            storage: None,
        }));
    }
    rebackings
}

/// Moves the images of virtual pool `id`, which the game finalizes, off the physical pages they
/// are mapped onto.
pub(crate) fn release(
    images: &mut ImageTable,
    id: u32,
    pool: &VirtualPool,
    size: u64,
    mappings: &mut Vec<AddressMapping>,
) -> Vec<Rebacking> {
    mappings.push(AddressMapping {
        gpu: pool.address..pool.address + size.next_multiple_of(MAPPING_UNIT),
        storage: None,
    });
    let range = [(pool.address, pool.address + size)];
    images.remap(
        id,
        &range,
        |_, _| Backing::Unmapped,
        |image, gpu, pages| {
            pages.push(ImagePageMapping {
                cpu_mappable: false,
                offset: gpu.start - image,
                size: gpu.end - gpu.start,
                address: None,
            });
        },
    )
}

/// Resolves the storage of virtual pool `id`'s images over GPU address `ranges` again.
fn remap(
    pools: &Arena<Pool>,
    images: &mut ImageTable,
    id: u32,
    ranges: &[(u64, u64)],
) -> Vec<Rebacking> {
    let Some(PoolKind::Virtual(virtual_pool)) = pools.get(id).map(|pool| &pool.kind) else {
        return Vec::new();
    };
    let resolve =
        |address: u64, size: u64| virtual_pool.resolve(pools, address - virtual_pool.address, size);
    images.remap(id, ranges, resolve, |image, gpu, pages| {
        virtual_pool.page_mappings(pools, image, gpu, pages)
    })
}

pub(crate) const ENTRIES: &[(&str, Entry)] =
    &[("nvnMemoryPoolMapVirtual", Entry::Call(map_virtual))];

/// One `NVNmappingRequest` as the game wrote it.
struct Request {
    /// The source pool's arena id (`physicalPool`); none unmaps.
    source: Option<u32>,
    source_offset: i64,
    virtual_offset: u64,
    size: u64,
    storage_class: u32,
}
/// A checked request: the offsets it maps or unmaps, and its mapping, none for an unmap.
struct Change {
    start: u64,
    end: u64,
    mapping: Option<Mapping>,
}
/// Why a request cannot be applied.
enum Refusal {
    /// The console's address space refuses it, and the call answers false.
    Failed,
    /// What the console does with it is not known.
    Unknown,
    /// The console applies it; the host driver cannot.
    Unsupported(&'static str),
}

/// `nvnMemoryPoolMapVirtual(pool, count, requests)`: the requests in array order; false, with
/// nothing changed, when the first one fails.
fn map_virtual(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [pool, count, requests] = guest::arguments(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let id = objects::load_id(call, pool, "memory pool")?;
    let Ok(count) = u32::try_from(count as i32) else {
        log::error!(target: "Nvn", "nvnMemoryPoolMapVirtual of {} requests", count as i32);
        return Err(HostCallFailed);
    };
    let mut read = Vec::new();
    for index in 0..u64::from(count) {
        read.push(read_request(call, requests + index * REQUEST_SIZE)?);
    }
    let mut objects = driver.objects();
    let Objects { pools, images, .. } = &mut *objects;
    let size = match pools.get(id) {
        Some(Pool {
            kind: PoolKind::Virtual(_),
            size,
            ..
        }) => *size,
        _ => {
            log::error!(target: "Nvn", "nvnMemoryPoolMapVirtual on a pool that is not virtual");
            return Err(HostCallFailed);
        }
    };
    let storage_request = driver.release().build.texture_storage.request;
    let Some(mapped) = check_all(call, pools, storage_request, size, &read)? else {
        guest::set_result(call, 0);
        return Ok(());
    };
    let PoolKind::Virtual(virtual_pool) = &mut pools.get_mut(id).expect("checked above").kind
    else {
        unreachable!("checked above");
    };
    let address = virtual_pool.address;
    let mut ranges = Vec::with_capacity(mapped.len());
    for change in &mapped {
        virtual_pool.set(change.start, change.end, change.mapping);
        ranges.push((address + change.start, address + change.end));
    }
    if storage_request.kind == StorageKinds::Ampere
        && !mapped.is_empty()
        && !std::mem::replace(&mut virtual_pool.tiled, true)
    {
        ranges.clear();
        ranges.push((address, address + size));
    }
    // Each affected byte is resolved once against the batch's final mapping.
    ranges.sort_unstable();
    ranges.dedup_by(|later, earlier| {
        if later.0 <= earlier.1 {
            earlier.1 = earlier.1.max(later.1);
            true
        } else {
            false
        }
    });
    let images = remap(pools, images, id, &ranges);
    let mappings: Vec<_> = mapped
        .into_iter()
        .map(|change| AddressMapping {
            gpu: address + change.start..address + change.end,
            storage: change.mapping.map(|mapping| {
                let source = pools.get(mapping.source).expect("a checked source pool");
                BackingAddress {
                    pool: mapping.source,
                    address: source.storage + mapping.source_offset,
                }
            }),
        })
        .collect();
    if !images.is_empty() || !mappings.is_empty() {
        driver
            .submit(
                &mut claim,
                Work::Reback {
                    images,
                    mappings,
                    finalized_virtual: None,
                },
            )
            .map_err(|error| call.fail(error))?;
    }
    guest::set_result(call, 1);
    Ok(())
}

/// Each request's offsets and mapping in a virtual pool of `size` bytes; none when the first
/// request fails, which the call answers with false.
fn check_all(
    call: &mut HostCall<'_>,
    pools: &Arena<Pool>,
    storage_request: &StorageClassRequest,
    size: u64,
    requests: &[Request],
) -> Result<Option<Vec<Change>>> {
    let mut mapped = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        match check(pools, storage_request, size, request) {
            Ok(mapping) => mapped.push(Change {
                start: request.virtual_offset,
                end: request.virtual_offset + request.size,
                mapping,
            }),
            Err(Refusal::Failed) if index == 0 => return Ok(None),
            Err(Refusal::Failed) => {
                log::error!(
                    target: "Nvn",
                    "nvnMemoryPoolMapVirtual: request {index} fails after accepted ones"
                );
                return Err(HostCallFailed);
            }
            Err(Refusal::Unknown) => return Err(HostCallFailed),
            Err(Refusal::Unsupported(what)) => {
                return Err(call.fail(unsupported("nvnMemoryPoolMapVirtual", what)));
            }
        }
    }
    Ok(Some(mapped))
}

fn read_request(call: &HostCall<'_>, address: u64) -> Result<Request> {
    let bytes = guest::read_array::<{ REQUEST_SIZE as usize }>(call, address)?;
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let source = match word(0) {
        0 => None,
        pool => Some(objects::load_id(call, pool, "source memory pool")?),
    };
    Ok(Request {
        source,
        source_offset: word(REQUEST_PHYSICAL_OFFSET) as i64,
        virtual_offset: word(REQUEST_VIRTUAL_OFFSET),
        size: word(REQUEST_SIZE_FIELD),
        storage_class: u32::from_le_bytes(
            bytes[REQUEST_STORAGE_CLASS..REQUEST_STORAGE_CLASS + 4]
                .try_into()
                .unwrap(),
        ),
    })
}

/// The mapping `request` makes in a virtual pool of `size` bytes; none for an unmap. A storage
/// class is accepted when a driver with `storage_request`, the bound build's storage-class
/// request, can hand it out. Both plain and compressible mappings resolve to physical bytes.
fn check(
    pools: &Arena<Pool>,
    storage_request: &StorageClassRequest,
    size: u64,
    request: &Request,
) -> std::result::Result<Option<Mapping>, Refusal> {
    let unknown = |what: std::fmt::Arguments<'_>| {
        log::error!(target: "Nvn", "nvnMemoryPoolMapVirtual: {what}");
        Refusal::Unknown
    };
    if request.size == 0 {
        return Err(unknown(format_args!("an empty request")));
    }
    let units = request.virtual_offset | request.source_offset as u64 | request.size;
    if !units.is_multiple_of(MAPPING_UNIT) {
        if storage_request.kind == StorageKinds::Ampere {
            return Err(Refusal::Failed);
        }
        return Err(unknown(format_args!(
            "a request not in 64 KiB units (virtual {:#x}, source {:#x}, size {:#x})",
            request.virtual_offset, request.source_offset, request.size
        )));
    }
    let virtual_end = request
        .virtual_offset
        .checked_add(request.size)
        .ok_or(Refusal::Failed)?;
    if virtual_end > size {
        return Err(Refusal::Failed);
    }
    let Some(source) = request.source else {
        return Ok(None);
    };
    let Some(pool) = pools.get(source) else {
        return Err(unknown(format_args!("a source pool that does not exist")));
    };
    let kinds = storage_request.kind;
    // The Switch 1 drivers (read in 7.3.2, 8.2.0 and 19.3.15) map the memory handle of any pool
    // that is not virtual: the physical flag only adds a size check to pool initialization.
    // Switch 2 drivers keep the refusal; what they do with such a source is not known.
    match pool.kind {
        PoolKind::Physical => {}
        PoolKind::Ordinary { gpu_visible: true } if kinds != StorageKinds::Ampere => {}
        PoolKind::Ordinary { gpu_visible: false } if kinds != StorageKinds::Ampere => {
            return Err(Refusal::Unsupported(
                "a source pool the GPU cannot access, whose storage the host driver does not hold",
            ));
        }
        PoolKind::Ordinary { .. } => {
            return Err(unknown(format_args!("a source pool that is not physical")));
        }
        PoolKind::Virtual(_) => {
            return Err(unknown(format_args!("a source pool that is virtual")));
        }
    }
    kinds
        .mapping_kind(request.storage_class)
        .filter(|&class| kinds.plain(class) || storage_request.answers(class))
        .ok_or_else(|| unknown(format_args!("storage class {:#x}", request.storage_class)))?;
    let source_offset = u64::try_from(request.source_offset).map_err(|_| Refusal::Failed)?;
    let source_end = source_offset
        .checked_add(request.size)
        .ok_or(Refusal::Failed)?;
    if source_end > pool.size {
        return Err(Refusal::Failed);
    }
    Ok(Some(Mapping {
        end: virtual_end,
        source,
        source_offset,
    }))
}
