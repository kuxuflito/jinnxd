use super::{SvcReply, outcome::OperationError};
use crate::{AddressSpaceLayout, KernelError, PageInfo, Permission, PreparedProcessMemory};
use jinnxd_memory::{GuestMemory, PAGE_MASK};
use std::ops::Range;

pub(super) fn aligned_range(address: u64, size: u64) -> Result<(), KernelError> {
    if address & PAGE_MASK != 0 {
        return Err(KernelError::InvalidAddress);
    }
    if size == 0 || size & PAGE_MASK != 0 {
        return Err(KernelError::InvalidSize);
    }
    Ok(())
}

pub(super) fn increasing_range(
    address: u64,
    size: u64,
    error: KernelError,
) -> Result<(), KernelError> {
    if address.wrapping_add(size) <= address {
        return Err(error);
    }
    Ok(())
}

pub(super) fn inside(region: &Range<u64>, address: u64, size: u64) -> bool {
    region.start <= address
        && address.wrapping_add(size).wrapping_sub(1) <= region.end.wrapping_sub(1)
}

pub(super) fn overlaps(region: &Range<u64>, address: u64, size: u64) -> bool {
    address.wrapping_add(size) > region.start && region.end > address
}

pub(super) fn permission(value: u32, executable: bool) -> Result<Permission, KernelError> {
    match value {
        0 => Ok(Permission::None),
        1 => Ok(Permission::Read),
        3 => Ok(Permission::ReadWrite),
        5 if executable => Ok(Permission::ReadExecute),
        _ => Err(KernelError::InvalidPermission),
    }
}

pub(super) fn object_region(
    layout: &AddressSpaceLayout,
    address: u64,
    size: u64,
) -> Result<(), KernelError> {
    if address.wrapping_add(size).wrapping_sub(1) > layout.address_space.end - 1
        || overlaps(&layout.heap, address, size)
        || overlaps(&layout.alias, address, size)
        || overlaps(&layout.remote, address, size)
    {
        return Err(KernelError::InvalidMemoryRange);
    }
    Ok(())
}

pub(super) fn set_permission(
    memory: &PreparedProcessMemory,
    address: u64,
    size: u64,
    value: u32,
) -> Result<SvcReply, OperationError> {
    aligned_range(address, size)?;
    increasing_range(address, size, KernelError::InvalidMemoryState)?;
    let permission = permission(value, false)?;
    if !inside(&memory.layout().address_space, address, size) {
        return Err(KernelError::InvalidMemoryState.into());
    }
    memory.set_memory_permission(address, size, permission)?;
    Ok(SvcReply::default())
}

pub(super) fn set_attribute(
    memory: &PreparedProcessMemory,
    address: u64,
    size: u64,
    mask: u8,
    value: u8,
) -> Result<SvcReply, OperationError> {
    aligned_range(address, size)?;
    let attributes = mask | value;
    if attributes != mask || attributes & !0x18 != 0 || mask & 0x10 != value & 0x10 {
        return Err(KernelError::InvalidCombination.into());
    }
    if !inside(&memory.layout().address_space, address, size) {
        return Err(KernelError::InvalidMemoryState.into());
    }
    memory.set_memory_attribute(address, size, mask, value)?;
    Ok(SvcReply::default())
}

/// SetGpuMemoryAttribute: sets or clears GpuSharable, the only attribute
/// the Switch 2 SDK changes through it.
pub(super) fn set_gpu_attribute(
    memory: &PreparedProcessMemory,
    address: u64,
    size: u64,
    mask: u32,
    value: u32,
) -> Result<SvcReply, OperationError> {
    aligned_range(address, size)?;
    let sharable = u32::from(crate::attribute::GPU_SHARABLE);
    if mask != sharable || value & !mask != 0 {
        return Err(KernelError::InvalidCombination.into());
    }
    if !inside(&memory.layout().address_space, address, size) {
        return Err(KernelError::InvalidMemoryState.into());
    }
    memory.set_gpu_memory_attribute(address, size, value != 0)?;
    Ok(SvcReply::default())
}

pub(super) fn map(
    memory: &PreparedProcessMemory,
    dst: u64,
    src: u64,
    size: u64,
    unmap: bool,
) -> Result<SvcReply, OperationError> {
    aligned_range(src | dst, size)?;
    increasing_range(src, size, KernelError::InvalidMemoryState)?;
    increasing_range(dst, size, KernelError::InvalidMemoryState)?;
    let layout = memory.layout();
    if !inside(&layout.address_space, src, size) {
        return Err(KernelError::InvalidMemoryState.into());
    }
    if !inside(&layout.stack, dst, size)
        || overlaps(&layout.heap, dst, size)
        || overlaps(&layout.alias, dst, size)
        || overlaps(&layout.remote, dst, size)
    {
        return Err(KernelError::InvalidMemoryRange.into());
    }
    if unmap {
        memory.unmap_memory(dst, src, size)?;
    } else {
        memory.map_memory(dst, src, size)?;
    }
    Ok(SvcReply::default())
}

pub(super) fn query(
    memory: &PreparedProcessMemory,
    info_ptr: u64,
    address: u64,
) -> Result<SvcReply, OperationError> {
    let info = memory.query_memory(address)?;
    let bytes = encode_info(&info);
    memory
        .write(info_ptr, &bytes)
        .map_err(|_| KernelError::InvalidMemoryState)?;
    Ok(SvcReply::success(&[0]))
}

fn encode_info(info: &PageInfo) -> [u8; 40] {
    let mut bytes = [0; 40];
    bytes[..8].copy_from_slice(&info.range.start.to_le_bytes());
    bytes[8..16].copy_from_slice(&info.size().to_le_bytes());
    bytes[16..20].copy_from_slice(&(info.state as u32).to_le_bytes());
    bytes[20..24].copy_from_slice(&u32::from(info.attribute).to_le_bytes());
    bytes[24..28].copy_from_slice(&(info.permission as u32).to_le_bytes());
    bytes[28..32].copy_from_slice(&info.ipc_ref_count.to_le_bytes());
    bytes[32..36].copy_from_slice(&info.device_ref_count.to_le_bytes());
    bytes
}
