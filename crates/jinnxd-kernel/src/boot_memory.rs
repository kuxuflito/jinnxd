use crate::{
    MemoryPools, MemoryRegion, MemoryRetirementOwner, Permission, PreparationError, SharedMemory,
    TransferMemory,
};
use std::sync::Arc;

const HID_SIZE: u64 = 0x40000;
const FONT_SIZE: u64 = 0x1100000;
const INFRARED_SIZE: u64 = 0x8000;
const TIME_SIZE: u64 = 0x1000;
const CAPTURE_SIZE: u64 = 0x384000;

/// Fixed kernel boot storage shared by the guest handles and HLE consumers.
pub struct BootSharedMemory {
    pub hid: Arc<SharedMemory>,
    pub font: Arc<SharedMemory>,
    pub infrared: Arc<SharedMemory>,
    pub time: Arc<SharedMemory>,
    pub capture: Arc<TransferMemory>,
}

impl BootSharedMemory {
    pub fn new(
        pools: &Arc<MemoryPools>,
        retirement_owner: &Arc<MemoryRetirementOwner>,
    ) -> Result<Self, PreparationError> {
        let mut address = pools
            .region_info(MemoryRegion::SystemNonSecure as usize)?
            .address;
        let mut shared = |size| {
            let pages = pools.describe_physical(address, size)?;
            address = address
                .checked_add(size)
                .ok_or(PreparationError::SizeOverflow)?;
            Ok::<_, PreparationError>(Arc::new(SharedMemory::new(
                pages,
                0,
                Permission::None,
                Permission::Read,
            )))
        };
        let hid = shared(HID_SIZE)?;
        let font = shared(FONT_SIZE)?;
        let infrared = shared(INFRARED_SIZE)?;
        let time = shared(TIME_SIZE)?;
        // Horizon builds raw page lists here, without allocating regional pages.
        // Capture uses the storage constructor, which leaves creator and size unset.
        let capture = Arc::new(TransferMemory::from_storage(
            pools.describe_physical(address, CAPTURE_SIZE)?,
            retirement_owner.clone(),
        ));
        Ok(Self {
            hid,
            font,
            infrared,
            time,
            capture,
        })
    }
}
