use super::{Error, invalid, native};
use jinnxd_kernel::{KernelReference, PageState, Permission, RetainedProcessMemory};

pub(super) fn release(reference: KernelReference) -> Result<(), Error> {
    jinnxd_kernel::current_retirement_caller()
        .ok_or_else(invalid)?
        .release(reference.into_owned())
        .map_err(native)?
        .map_err(|error| native(jinnxd_kernel::ProcessError::from(error)))
}
pub(super) fn space(
    memory: &RetainedProcessMemory,
    size: u64,
    state: PageState,
) -> Result<u64, Error> {
    if size == 0 || size & 0xfff != 0 {
        return Err(invalid());
    }
    let layout = memory.layout();
    let mut address: u64 = 0x8000000;
    while let Some(end) = address
        .checked_add(size)
        .filter(|end| *end <= layout.address_space.end)
    {
        if let Some(reserved) = [&layout.heap, &layout.alias]
            .into_iter()
            .find(|region| address < region.end && region.start < end)
        {
            address = reserved.end;
            continue;
        }
        let info = memory.query_memory(address).map_err(native)?;
        if info.state == PageState::Unmapped
            && info.range.end >= end
            && layout.can_contain(address..end, state)
        {
            return Ok(address);
        }
        if info.range.end <= address {
            break;
        }
        address = info.range.end;
    }
    Err(Error::Result(
        jinnxd_kernel::KernelError::OutOfMemory.result_code(),
    ))
}
pub(super) struct Allocation {
    pub(super) address: u64,
    size: u64,
}
impl Allocation {
    pub(super) fn new(memory: &RetainedProcessMemory, size: u64) -> Result<Self, Error> {
        let size = size.checked_add(0xfff).ok_or_else(invalid)? & !0xfff;
        // The kernel allocator requires a 16 KiB unmapped guard on either side.
        const GUARD_SIZE: u64 = 0x4000;
        let span = size.checked_add(2 * GUARD_SIZE).ok_or_else(invalid)?;
        let region = space(memory, span, PageState::ModCodeStatic)?;
        let address = memory
            .allocate_pages(
                region..region + span,
                size,
                PageState::ModCodeStatic,
                Permission::ReadWrite,
            )
            .map_err(native)?;
        Ok(Self { address, size })
    }
    pub(super) fn clear(&self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        memory
            .resolve_pages(self.address, self.size)
            .and_then(|pages| pages.fill(0))
            .map_err(native)
    }
    pub(super) fn free(&self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        let mut address = self.address;
        let end = address + self.size;
        while address < end {
            let info = memory.query_memory(address).map_err(native)?;
            let next = info.range.end.min(end);
            if info.state != PageState::Unmapped {
                memory
                    .free_pages(address, next - address, info.state)
                    .map_err(native)?;
            }
            address = next;
        }
        Ok(())
    }
}
