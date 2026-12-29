//! Host objects behind the game's NVN objects. Arenas allocate ids; immutable textures,
//! programs and recordings live in snapshots, and command buffers in ownership slots.
//! The game's object holds its arena id plus one at offset 0; zero means uninitialized or
//! finalized. A texture's object holds the number of its initialization after the id
//! (`texture::ids`).
use super::{
    commands::FinishedRecordings,
    device::Device,
    dlss,
    guest::{self, Result},
    image_table::ImageTable,
    memory::Pool,
    program::Contents,
    queue::Queue,
    sampler::DescriptorPool,
    texture::ids::TextureIds,
    virtual_pools::AddressWindow,
    window::Window,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};

pub(crate) mod recording;

/// Every host object of a process's driver.
#[derive(Default)]
pub(crate) struct Objects {
    pub(crate) devices: Arena<Device>,
    pub(crate) queues: Arena<Queue>,
    pub(crate) pools: Arena<Pool>,
    /// Live GPU address ranges; submitted batches retain their immutable view.
    pub(crate) pool_ranges: crate::pools::PoolRanges,
    pub(crate) command_buffers: Arena<()>,
    pub(crate) recordings: FinishedRecordings,
    pub(crate) textures: TextureIds,
    pub(crate) texture_pools: Arena<DescriptorPool>,
    pub(crate) sampler_pools: Arena<DescriptorPool>,
    pub(crate) programs: Arena<()>,
    pub(crate) program_contents: Contents,
    pub(crate) images: ImageTable,
    pub(crate) windows: Arena<Window>,
    pub(crate) dlss_networks: Arena<dlss::Network>,
    /// The instance of the last DLSS network initialized: each network's FSR history is
    /// kept under its instance.
    pub(crate) last_dlss_network_instance: u32,
    /// The GPU addresses of virtual pools.
    pub(crate) virtual_addresses: AddressWindow,
}

enum Slot<T> {
    Occupied(T),
    Free(Option<u32>),
    Retained,
}

pub(crate) struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Option<u32>,
}
impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: None,
        }
    }
}
impl<T> Arena<T> {
    pub(crate) fn insert(&mut self, value: T) -> u32 {
        match self.free {
            Some(id) => {
                let Slot::Free(next) = &self.slots[id as usize] else {
                    unreachable!("the free list contains vacant slots");
                };
                self.free = *next;
                self.slots[id as usize] = Slot::Occupied(value);
                id
            }
            None => {
                self.slots.push(Slot::Occupied(value));
                (self.slots.len() - 1) as u32
            }
        }
    }
    pub(crate) fn get(&self, id: u32) -> Option<&T> {
        match self.slots.get(id as usize)? {
            Slot::Occupied(value) => Some(value),
            Slot::Free(_) | Slot::Retained => None,
        }
    }
    pub(crate) fn get_mut(&mut self, id: u32) -> Option<&mut T> {
        match self.slots.get_mut(id as usize)? {
            Slot::Occupied(value) => Some(value),
            Slot::Free(_) | Slot::Retained => None,
        }
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().filter_map(|slot| match slot {
            Slot::Occupied(value) => Some(value),
            Slot::Free(_) | Slot::Retained => None,
        })
    }
    /// Removes a resource whose index remains reserved until executor retirement.
    pub(crate) fn remove_retained(&mut self, id: u32) -> Option<T> {
        let slot = self.slots.get_mut(id as usize)?;
        if !matches!(slot, Slot::Occupied(_)) {
            return None;
        }
        let Slot::Occupied(value) = std::mem::replace(slot, Slot::Retained) else {
            unreachable!("the slot was checked as occupied");
        };
        Some(value)
    }
    pub(crate) fn recycle(&mut self, id: u32) {
        debug_assert!(matches!(self.slots[id as usize], Slot::Retained));
        self.slots[id as usize] = Slot::Free(self.free);
        self.free = Some(id);
    }
    /// Each entry with its id.
    pub(crate) fn iter_mut_with_ids(&mut self) -> impl Iterator<Item = (u32, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, slot)| match slot {
                Slot::Occupied(value) => Some((id as u32, value)),
                Slot::Free(_) | Slot::Retained => None,
            })
    }
    /// Vacancies carry their free-list link, so removing an entry allocates nothing.
    pub(crate) fn remove(&mut self, id: u32) -> Option<T> {
        let slot = self.slots.get_mut(id as usize)?;
        if !matches!(slot, Slot::Occupied(_)) {
            return None;
        }
        let Slot::Occupied(value) = std::mem::replace(slot, Slot::Free(self.free)) else {
            unreachable!("the slot was checked as occupied");
        };
        self.free = Some(id);
        Some(value)
    }
}

/// Stores `id` in the game's object at `object`.
/// The bytes of the id at offset 0 of the game's object.
pub(crate) const ID_END: u32 = size_of::<u32>() as u32;

pub(crate) fn store_id(call: &HostCall<'_>, object: u64, id: u32) -> Result {
    guest::write_u32(call, object, id + 1)
}
/// Clears the id in the game's object, as finalizing it does.
pub(crate) fn clear_id(call: &HostCall<'_>, object: u64) -> Result {
    guest::write_u32(call, object, 0)
}
/// The object an id names, logging `kind` when the id names none.
pub(crate) fn found<T>(object: Option<T>, kind: &str) -> Result<T> {
    object.ok_or_else(|| {
        log::error!(target: "Nvn", "a {kind} id names no {kind}");
        HostCallFailed
    })
}
/// The arena id the game's object at `object` holds; `kind` names the object in the log when it
/// holds none.
pub(crate) fn load_id(call: &HostCall<'_>, object: u64, kind: &str) -> Result<u32> {
    match decode_id(guest::read_u32(call, object)?) {
        None => {
            log::error!(target: "Nvn", "{kind} at {object:#x} is not initialized");
            Err(HostCallFailed)
        }
        Some(id) => Ok(id),
    }
}
/// Reads an arena id without signalling the process memory tracker.
pub(crate) fn load_id_untracked(
    call: &mut HostCall<'_>,
    memory: &jinnxd_kernel::RetainedProcessMemory,
    object: u64,
) -> Result<u32> {
    let mut bytes = [0; 4];
    memory
        .device_view()
        .read_untracked(object, &mut bytes)
        .map_err(|error| call.fail(Box::new(error)))?;
    Ok(u32::from_le_bytes(bytes).wrapping_sub(1))
}
/// The arena entry for `id`, or a failed call naming `kind`.
pub(crate) fn entry<'a, T>(arena: &'a mut Arena<T>, id: u32, kind: &str) -> Result<&'a mut T> {
    arena.get_mut(id).ok_or_else(|| {
        log::error!(target: "Nvn", "{kind} {id} does not exist");
        HostCallFailed
    })
}

pub(crate) fn decode_id(stored: u32) -> Option<u32> {
    stored.checked_sub(1)
}
