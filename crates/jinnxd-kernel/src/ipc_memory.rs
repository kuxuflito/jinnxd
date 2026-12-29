//! Retained IPC mappings share complete pages and isolate partial pages.

use crate::ipc::IpcFault;
use crate::ipc::{CommandBuffer, IpcError};
use crate::permissions::attribute;
use crate::process::MemoryInner;
use crate::{
    AddressSpaceLayout, KernelError, MemoryPages, PageInfo, PageState, Permission,
    PreparationError, RetainedProcessMemory,
};
use jinnxd_ipc::{BufferDescriptor, BufferKind};
use jinnxd_memory::{GuestMemoryError, PAGE_MASK, PAGE_SIZE};
use std::ops::Range;

fn range(address: u64, size: u64, space_size: u64) -> Result<Range<u64>, KernelError> {
    let end = address
        .checked_add(size)
        .filter(|end| *end > address && *end <= space_size)
        .ok_or(KernelError::InvalidMemoryState)?;
    Ok(address..end)
}
fn rounded_end(end: u64) -> Result<u64, KernelError> {
    end.checked_add(PAGE_MASK)
        .map(|end| end & !PAGE_MASK)
        .ok_or(KernelError::InvalidMemoryState)
}
fn state(mode: u8) -> Result<PageState, KernelError> {
    match mode {
        0 => Ok(PageState::IpcBuffer0),
        1 => Ok(PageState::IpcBuffer1),
        3 => Ok(PageState::IpcBuffer3),
        _ => Err(KernelError::InvalidCombination),
    }
}
fn allowed(state: PageState) -> u32 {
    match state {
        PageState::IpcBuffer0 => 1 << 10,
        PageState::IpcBuffer1 => 1 << 12,
        PageState::IpcBuffer3 => 1 << 11,
        _ => unreachable!("IPC state"),
    }
}
fn attributes(state: PageState) -> u8 {
    attribute::BORROWED
        | attribute::UNCACHED
        | if state == PageState::IpcBuffer0 {
            attribute::DEVICE_MAPPED
        } else {
            0
        }
}
fn copy_fault(error: GuestMemoryError, address: u64, write: bool) -> IpcError {
    match error {
        GuestMemoryError::Allocation(_) => KernelError::OutOfMemory.into(),
        _ => IpcError::Fault(IpcFault::MemoryCopy { address, write }),
    }
}
impl RetainedProcessMemory {
    pub(crate) fn ipc_validate_range(&self, address: u64, size: u64) -> Result<(), KernelError> {
        // Hosted receivers use base span acquisition, whose empty span does
        // not translate or validate its address.
        if size == 0
            || self
                .device_view()
                .validate_mapped_range(address, size)
                .is_ok()
        {
            Ok(())
        } else {
            Err(KernelError::InvalidMemoryState)
        }
    }
    pub(crate) fn ipc_read(&self, address: u64, output: &mut [u8]) -> Result<(), KernelError> {
        self.device_view()
            .read_untracked(address, output)
            .map_err(|_| KernelError::InvalidMemoryState)
    }
    pub(crate) fn ipc_write(&self, address: u64, input: &[u8]) -> Result<(), KernelError> {
        self.device_view()
            .write(address, input)
            .map_err(|_| KernelError::InvalidMemoryState)
    }
    pub(crate) fn ipc_write_command(&self, address: u64, input: &[u8]) -> Result<(), IpcError> {
        self.device_view()
            .write(address, input)
            .map_err(|error| match error {
                GuestMemoryError::Allocation(_) => KernelError::OutOfMemory.into(),
                _ => IpcError::Fault(IpcFault::CommandBufferWrite { address }),
            })
    }
    fn check_copy(
        owner: &MemoryInner,
        address: u64,
        size: u64,
        state_mask: u32,
        permission: u8,
        attrs: u8,
    ) -> Result<(), IpcError> {
        let range = range(address, size, owner.memory.size())?;
        // A copied buffer may span blocks of different states; each only has
        // to match the masks.
        owner.permissions.check_each(
            range,
            owner.memory.size(),
            state_mask,
            state_mask,
            permission,
            permission,
            attrs | attribute::UNCACHED,
            0,
        )?;
        Ok(())
    }
    fn raw_copy(
        source: &Self,
        destination: &Self,
        source_address: u64,
        destination_address: u64,
        size: u64,
    ) -> Result<(), IpcError> {
        let mut copied = 0;
        while copied < size {
            let count = (size - copied).min(i32::MAX as u64);
            let segments = source
                .lock()
                .memory
                .resolve(source_address + copied, count)
                .map_err(|error| copy_fault(error, source_address + copied, false))?;
            let mut index = 0;
            let mut target = destination_address + copied;
            while index < segments.len() {
                let first = &segments[index];
                let mut run_size = first.size();
                index += 1;
                while index < segments.len()
                    && segments[index]
                        .backing()
                        .shares_storage_with(first.backing())
                    && segments[index].offset() == first.offset() + run_size
                {
                    run_size += segments[index].size();
                    index += 1;
                }
                let contiguous = destination
                    .lock()
                    .memory
                    .resolve_contiguous(target, run_size)
                    .is_some();
                if contiguous {
                    destination
                        .device_view()
                        .notify_write(target, run_size)
                        .map_err(|error| copy_fault(error, target, true))?;
                    Self::copy_untracked_run(
                        destination,
                        target,
                        first.backing(),
                        first.offset(),
                        run_size,
                    )?;
                } else {
                    let mut offset = 0;
                    while offset < run_size {
                        let address = target + offset;
                        let count = (run_size - offset).min(PAGE_SIZE - (address & PAGE_MASK));
                        destination
                            .device_view()
                            .notify_write(address, count)
                            .map_err(|error| copy_fault(error, address, true))?;
                        Self::copy_untracked_run(
                            destination,
                            address,
                            first.backing(),
                            first.offset() + offset,
                            count,
                        )?;
                        offset += count;
                    }
                }
                destination
                    .device_view()
                    .landed(target, run_size)
                    .map_err(|error| copy_fault(error, target, true))?;
                target += run_size;
            }
            copied += count;
        }
        Ok(())
    }

    fn copy_untracked_run(
        destination: &Self,
        address: u64,
        source: &jinnxd_memory::GuestBacking,
        source_offset: u64,
        size: u64,
    ) -> Result<(), IpcError> {
        let contiguous = destination.lock().memory.resolve_contiguous(address, size);
        if let Some(part) = contiguous {
            return part
                .backing()
                .copy_from(source, source_offset, part.offset(), size)
                .map_err(|error| copy_fault(error, address, true));
        }
        let mut offset = 0;
        while offset < size {
            let current = address + offset;
            let count = (size - offset).min(PAGE_SIZE - (current & PAGE_MASK));
            let part = destination
                .lock()
                .memory
                .resolve_contiguous(current, count)
                .ok_or_else(|| {
                    copy_fault(
                        GuestMemoryError::Unmapped { address: current },
                        current,
                        true,
                    )
                })?;
            part.backing()
                .copy_from(source, source_offset + offset, part.offset(), count)
                .map_err(|error| copy_fault(error, current, true))?;
            offset += count;
        }
        Ok(())
    }
    pub(crate) fn ipc_copy_command(
        &self,
        destination: &Self,
        source_address: u64,
        destination_address: u64,
        size: u64,
        client: Option<(bool, bool)>,
    ) -> Result<(), IpcError> {
        let client_owner = client.map(|(reply, _)| if reply { destination } else { self });
        let _policy = client_owner.map(|owner| owner.0.page_table.enter());
        if let Some((reply, custom)) = client {
            let owner = if reply { destination } else { self };
            Self::check_copy(
                &owner.lock(),
                if reply {
                    destination_address
                } else {
                    source_address
                },
                size,
                1 << 22,
                if custom { 0 } else { 1 },
                attribute::UNCACHED,
            )?;
        }
        Self::raw_copy(self, destination, source_address, destination_address, size)
    }
    pub(crate) fn ipc_copy_to(
        &self,
        server: &Self,
        source: u64,
        destination: u64,
        size: u64,
    ) -> Result<(), IpcError> {
        let _policy = self.0.page_table.enter();
        Self::check_copy(&self.lock(), source, size, 1 << 22, 1, attribute::UNCACHED)?;
        Self::raw_copy(self, server, source, destination, size)
    }
    pub(crate) fn ipc_copy_from(
        &self,
        server: &Self,
        source: u64,
        destination: u64,
        size: u64,
    ) -> Result<(), IpcError> {
        let _policy = self.0.page_table.enter();
        // The client's destination range needs only Read permission, as a source
        // range does.
        Self::check_copy(
            &self.lock(),
            destination,
            size,
            1 << 22,
            1,
            attribute::UNCACHED,
        )?;
        Self::raw_copy(server, self, source, destination, size)
    }
}

/// A user command buffer borrowed for the length of a request.
///
/// The buffer is page-aligned and a whole number of pages, as
/// `CommandBuffer::user` checks before every borrow, so the borrowed blocks
/// cover exactly the buffer.
pub struct BorrowedCommandBuffer {
    memory: RetainedProcessMemory,
    buffer: CommandBuffer,
    active: bool,
}
impl BorrowedCommandBuffer {
    pub fn new(memory: RetainedProcessMemory, buffer: CommandBuffer) -> Result<Self, IpcError> {
        if !buffer.custom {
            return Err(KernelError::InvalidCombination.into());
        }
        CommandBuffer::user(buffer.address, buffer.size)?;
        Self::new_raw(memory, buffer).map_err(IpcError::from)
    }
    pub fn new_raw(
        memory: RetainedProcessMemory,
        buffer: CommandBuffer,
    ) -> Result<Self, PreparationError> {
        if !buffer.custom {
            return Err(KernelError::InvalidCombination.into());
        }
        let mut owner = memory.lock_mut();
        let range = range(buffer.address, buffer.size, owner.memory.size())?;
        let mask = (1 << 21) | (1 << 22);
        let mut info = owner.permissions.check_range(
            range.clone(),
            owner.memory.size(),
            mask,
            mask,
            255,
            3,
            255,
            0,
            6,
        )?;
        owner.check_block_capacity(2)?;
        // Changing attributes and permission together treats None as keeping the
        // permission.
        info.attribute |= attribute::BORROWED;
        owner.replace_permissions(range, info)?;
        drop(owner);
        Ok(Self {
            memory,
            buffer,
            active: true,
        })
    }
}
impl BorrowedCommandBuffer {
    pub(crate) fn matches(&self, memory: &RetainedProcessMemory, buffer: CommandBuffer) -> bool {
        std::sync::Arc::ptr_eq(&self.memory.0, &memory.0) && self.buffer == buffer
    }
    pub fn abandon(mut self) {
        self.active = false;
    }
    pub fn mark_abandoned(&mut self) {
        self.active = false;
    }
    pub fn finish(self) -> Result<(), IpcError> {
        self.finish_raw().map_err(IpcError::from)
    }
    pub fn finish_raw(mut self) -> Result<(), PreparationError> {
        // A faulting unborrow must not be repeated by native payload disposal.
        self.active = false;
        self.release()
    }
    fn release(&self) -> Result<(), PreparationError> {
        let mut owner = self.memory.lock_mut();
        let range = range(self.buffer.address, self.buffer.size, owner.memory.size())?;
        let mask = (1 << 21) | (1 << 22);
        let mut info = owner.permissions.check_range(
            range.clone(),
            owner.memory.size(),
            mask,
            mask,
            0,
            0,
            255,
            attribute::BORROWED,
            6,
        )?;
        owner.check_block_capacity(2)?;
        info.permission = Permission::ReadWrite;
        info.attribute &= !attribute::BORROWED;
        owner.replace_permissions(range, info)?;
        Ok(())
    }
}
impl Drop for BorrowedCommandBuffer {
    fn drop(&mut self) {
        if self.active {
            let _ = self.release();
        }
    }
}

struct MappingPlan {
    source: Range<u64>,
    base: u64,
    end: u64,
    full: Range<u64>,
    state: PageState,
    permission: Permission,
    first_bytes: Option<Vec<u8>>,
    last_bytes: Option<Vec<u8>>,
    full_pages: Option<MemoryPages>,
}
impl MappingPlan {
    fn prepare(
        memory_owner: &RetainedProcessMemory,
        descriptor: BufferDescriptor,
        kind: BufferKind,
    ) -> Result<Self, IpcError> {
        let owner = memory_owner.lock();
        let source = range(descriptor.address, descriptor.size, owner.memory.size())?;
        let state = state(descriptor.mode)?;
        let permission = if kind == BufferKind::Send {
            Permission::Read
        } else {
            Permission::ReadWrite
        };
        let base = source.start & !PAGE_MASK;
        let end = rounded_end(source.end)?;
        let full_start = rounded_end(source.start)?;
        let full_end = source.end & !PAGE_MASK;
        let full = full_start..full_end.max(full_start);
        owner.check_block_capacity(2)?;
        drop(owner);
        memory_owner
            .0
            .tracker
            .signal_memory_tracking(base, end - base, false)
            .map_err(|_| KernelError::InvalidMemoryState)?;
        let owner = memory_owner.lock();
        let mut blocks_needed = 0;
        for info in owner
            .permissions
            .regions(full.clone(), owner.memory.size())?
        {
            if info.state.flags() & allowed(state) != allowed(state)
                || info.permission as u8 & permission as u8 != permission as u8
                || info.attribute & attributes(state) != 0
            {
                return Err(KernelError::InvalidMemoryState.into());
            }
            let original = owner
                .permissions
                .query(info.range.start, owner.memory.size())?;
            blocks_needed += i32::from(original.range.start < full.start);
            blocks_needed += i32::from(original.range.end > full.end);
        }
        owner.check_block_capacity(blocks_needed)?;
        drop(owner);
        let mut first_bytes = None;
        if source.start != base {
            let mut bytes = vec![0; PAGE_SIZE as usize];
            if kind != BufferKind::Receive {
                let count = (full_start - source.start).min(descriptor.size) as usize;
                let offset = (source.start - base) as usize;
                memory_owner
                    .ipc_read(source.start, &mut bytes[offset..offset + count])
                    .map_err(|_| KernelError::InvalidMemoryState)?;
            }
            first_bytes = Some(bytes);
        }
        let full_pages = if full.is_empty() {
            None
        } else {
            Some(
                memory_owner
                    .lock()
                    .resolve_pages_storage(full.start, full.end - full.start)
                    .map_err(IpcError::from)?,
            )
        };
        let mut last_bytes = None;
        if source.end != end && (source.start == base || base < full_end) {
            let mut bytes = vec![0; PAGE_SIZE as usize];
            if kind != BufferKind::Receive {
                memory_owner
                    .ipc_read(full_end, &mut bytes[..(source.end - full_end) as usize])
                    .map_err(|_| KernelError::InvalidMemoryState)?;
            }
            last_bytes = Some(bytes);
        }
        Ok(Self {
            source,
            base,
            end,
            full,
            state,
            permission,
            first_bytes,
            last_bytes,
            full_pages,
        })
    }
    fn map(
        &self,
        memory_owner: &RetainedProcessMemory,
        layout: &AddressSpaceLayout,
    ) -> Result<(u64, MemoryPages), IpcError> {
        let mut owner = memory_owner.lock_mut();
        owner.check_block_capacity(2)?;
        let mut mapping_range = None;
        for alignment in [0x40000000, 0x2000000, 0x400000, 0x200000, 0x10000, 0x1000] {
            mapping_range =
                owner.allocate_va(layout.alias.clone(), self.end - self.base, alignment)?;
            if mapping_range.is_some() {
                break;
            }
        }
        let mapping_range = mapping_range.ok_or(KernelError::OutOfAddressSpace)?;
        let address = mapping_range.start;
        // Allocate both private edges, first then last, after the VA search, then
        // fill them before the destination permission edit.
        let first = self
            .first_bytes
            .as_ref()
            .map(|_| owner.allocate_ipc_page())
            .transpose()
            .map_err(IpcError::from)?;
        let last = self
            .last_bytes
            .as_ref()
            .map(|_| owner.allocate_ipc_page())
            .transpose()
            .map_err(IpcError::from)?;
        drop(owner);
        let mut pieces = Vec::new();
        if let Some(page) = first {
            page.write(0, self.first_bytes.as_ref().expect("first edge contents"))
                .map_err(IpcError::from)?;
            pieces.push((0, page));
        }
        if let Some(pages) = &self.full_pages {
            pieces.push((self.full.start - self.base, pages.clone()));
        }
        if let Some(page) = last {
            page.write(0, self.last_bytes.as_ref().expect("last edge contents"))
                .map_err(IpcError::from)?;
            pieces.push(((self.source.end & !PAGE_MASK) - self.base, page));
        }
        let mut owner = memory_owner.lock_mut();
        // Reserve the policy payload/index split slots before storage publication;
        // the following permission replacement must not allocate or fail.
        owner.permissions.reserve(1).map_err(IpcError::from)?;
        let pages = owner
            .map_pieces_storage(address, self.end - self.base, &pieces)
            .map_err(IpcError::from)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                mapping_range.clone(),
                PageInfo::new(mapping_range, self.state, self.permission),
            )
        });
        Ok((address, pages))
    }
    fn mark_client(&self, owner: &mut crate::process::MemoryInner) -> Result<(), IpcError> {
        // Mapping a client buffer inserts only a nonempty full-page span.
        if self.full.is_empty() {
            return Ok(());
        }
        let permission = if self.permission == Permission::ReadWrite {
            Permission::None
        } else {
            Permission::Read
        };
        owner.try_edit_permissions(|permissions| {
            permissions.set_ipc_mapping_permission(self.full.clone(), permission)
        })?;
        Ok(())
    }
}

pub(crate) struct MappedBuffer {
    client: RetainedProcessMemory,
    server: RetainedProcessMemory,
    client_address: u64,
    server_address: u64,
    size: u64,
    state: PageState,
    kind: BufferKind,
    pages: MemoryPages,
    full: Range<u64>,
    client_cleanup_pending: bool,
    release_on_drop: bool,
}
impl MappedBuffer {
    pub(crate) fn address(&self) -> u64 {
        self.server_address
    }
    pub(crate) fn new(
        client: &RetainedProcessMemory,
        server: &RetainedProcessMemory,
        layout: &AddressSpaceLayout,
        descriptor: BufferDescriptor,
        kind: BufferKind,
    ) -> Result<Self, IpcError> {
        let _client_policy = client.0.page_table.enter();
        let _server_policy = if std::sync::Arc::ptr_eq(&client.0, &server.0) {
            None
        } else {
            Some(server.0.page_table.enter())
        };
        let plan = MappingPlan::prepare(client, descriptor, kind)?;
        let (address, pages) = plan.map(server, layout)?;
        plan.mark_client(&mut client.lock_mut())?;
        Ok(Self {
            client: client.clone(),
            server: server.clone(),
            client_address: plan.source.start,
            server_address: address + plan.source.start - plan.base,
            size: descriptor.size,
            state: plan.state,
            kind,
            pages,
            client_cleanup_pending: !plan.full.is_empty(),
            full: plan.full,
            release_on_drop: true,
        })
    }
    pub(crate) fn abandon(mut self) {
        self.release_on_drop = false;
    }
    pub(crate) fn copy_back(&self) -> Result<(), IpcError> {
        if self.kind == BufferKind::Send {
            return Ok(());
        }
        let start = self.client_address;
        let end = start + self.size;
        let first_end = rounded_end(start)?.min(end);
        if start & PAGE_MASK != 0 {
            self.copy_edge(start, self.server_address, first_end - start)?;
        }
        let last_start = end & !PAGE_MASK;
        if end & PAGE_MASK != 0 && (start & PAGE_MASK == 0 || (start & !PAGE_MASK) < last_start) {
            self.copy_edge(
                last_start,
                self.server_address + last_start - start,
                end - last_start,
            )?;
        }
        Ok(())
    }
    fn copy_edge(
        &self,
        client_address: u64,
        server_address: u64,
        size: u64,
    ) -> Result<(), IpcError> {
        let _policy = self.client.0.page_table.enter();
        RetainedProcessMemory::check_copy(
            &self.client.lock(),
            client_address,
            size,
            allowed(self.state),
            3,
            attributes(self.state),
        )?;
        RetainedProcessMemory::raw_copy(
            &self.server,
            &self.client,
            server_address,
            client_address,
            size,
        )
    }
    fn unmap_server(&self) -> Result<(), IpcError> {
        self.server
            .unmap_pages(self.server_address & !PAGE_MASK, &self.pages, self.state)
            .map_err(IpcError::from)
    }
    /// Restores the client permission saved when the buffer was mapped.
    ///
    /// # Panics
    /// The block list covers the whole address space, so every address in
    /// `full` has a block. A missing block is a kernel defect.
    fn restore_client(&mut self) -> Result<(), IpcError> {
        if !self.client_cleanup_pending {
            return Ok(());
        }
        self.client.lock().check_block_capacity(2)?;
        let base = self.client_address & !PAGE_MASK;
        let end = rounded_end(self.client_address + self.size)?;
        self.client
            .device_view()
            .notify_write(base, end - base)
            .map_err(|_| KernelError::InvalidMemoryState)?;
        let _policy = self.client.0.page_table.enter();
        let mut owner = self.client.lock_mut();
        for info in owner
            .permissions
            .regions(self.full.clone(), owner.memory.size())
            .map_err(expect_client_blocks)?
        {
            if info.state.flags() & allowed(self.state) != allowed(self.state)
                || info.attribute & (attributes(self.state) | attribute::IPC_MAPPED)
                    != attribute::IPC_MAPPED
            {
                return Err(KernelError::InvalidMemoryState.into());
            }
        }
        owner
            .try_edit_permissions(|permissions| {
                permissions.restore_ipc_mapping_permission(self.full.clone())
            })
            .map_err(expect_client_blocks)?;
        self.client_cleanup_pending = false;
        Ok(())
    }
    fn release(&mut self) -> Result<(), IpcError> {
        self.unmap_server()?;
        self.restore_client()
    }
    pub(crate) fn cleanup_all(mappings: &mut Vec<Self>) -> Result<(), IpcError> {
        for mapping in mappings.iter_mut() {
            mapping.release_on_drop = false;
        }
        for mapping in mappings.iter() {
            match mapping.unmap_server() {
                Ok(()) => {}
                Err(IpcError::Kernel(_)) => {
                    mappings.clear();
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        }
        for mapping in mappings.iter_mut() {
            match mapping.restore_client() {
                Ok(()) => {}
                Err(IpcError::Kernel(_)) => break,
                Err(error) => return Err(error),
            }
        }
        mappings.clear();
        Ok(())
    }
}
/// Converts a client restore failure, panicking on a missing block as
/// `MappedBuffer::restore_client` documents.
fn expect_client_blocks(error: PreparationError) -> IpcError {
    if let PreparationError::MissingMemoryBlock { address } = error {
        panic!("IPC client mapping at {address:#x} has no memory block");
    }
    error.into()
}
impl Drop for MappedBuffer {
    fn drop(&mut self) {
        if self.release_on_drop {
            let _ = self.release();
        }
    }
}

#[cfg(test)]
mod tests {
    mod region_queries {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../jinnxd-memory/tests/support/region_queries.rs"
        ));
    }
    use region_queries::RegionQueries;

    use super::*;
    use std::sync::Arc;
    fn release_owner(owner: crate::OwnedObject, context: &crate::references::RetirementContext) {
        owner.release(context).unwrap();
    }
    fn loaded() -> crate::PreparedProcessMemory {
        crate::test_support::load(input(jinnxd_content::npdm::homebrew_default().flags())).unwrap()
    }
    fn input(flags: u8) -> crate::ProcessMemoryInput {
        let mut bytes = vec![0; 0x10c];
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, address) in [
            (0x10, 0x100u32, 0u32),
            (0x20, 0x104, 0x1000),
            (0x30, 0x108, 0x2000),
        ] {
            for (at, word) in [(header, file), (header + 4, address), (header + 8, 4)] {
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let mut metadata = include_bytes!("../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
        metadata[0xc] = flags;
        crate::ProcessMemoryInput::application(
            &[jinnxd_content::parse_nso(&bytes, 0x10000).unwrap()],
            &jinnxd_content::npdm::parse_npdm(&metadata).unwrap(),
            b"ipc",
            1,
            crate::PreparationLimits {
                max_modules: 1,
                max_code_bytes: 0x10000,
                max_metadata_bytes: 0x10000,
            },
            crate::PreparationOptions::default(),
        )
        .unwrap()
    }
    #[test]
    fn ipc_private_edges_use_aslr_direction_and_release_pages() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use jinnxd_memory::GuestMemory;
        for (aslr, expected) in [
            (true, [0x90003000, 0x90004000]),
            (false, [0x9000f000, 0x9000e000]),
        ] {
            let client = loaded().retained_owner();
            client.set_heap_capacity(0x2000);
            let source = client.set_heap_size(0x2000).unwrap() + 1;
            client.write(source, &vec![0x5a; 0x1001]).unwrap();
            let pools =
                crate::MemoryPools::new(std::array::from_fn(|index| crate::MemoryRegionConfig {
                    address: 0x90000000 + index as u64 * 0x10000000,
                    size: 32 * PAGE_SIZE,
                }))
                .unwrap();
            let flags = (jinnxd_content::npdm::homebrew_default().flags() & !0x20)
                | if aslr { 0x20 } else { 0 };
            let mut initialization = input(flags)
                .create_address_space(Some(pools.clone()))
                .and_then(|space| {
                    space.initialize_memory_with_context_ids(
                        Some(crate::MemoryBlockSlab::new(64)),
                        &crate::KernelContextIds::new(),
                    )
                })
                .unwrap();
            initialization
                .initialize_capabilities(crate::GuestPlatform::for_target(
                    jinnxd_content::GuestTarget::Nx1,
                ))
                .unwrap();
            let server = initialization.load_modules().unwrap().retained_owner();
            let free = pools.region_info(0).unwrap().free_pages;
            let mut mapping = MappedBuffer::new(
                &client,
                &server,
                server.layout(),
                BufferDescriptor {
                    words: [0x1001, source as u32, 0],
                    address: source,
                    size: 0x1001,
                    mode: 0,
                },
                BufferKind::Send,
            )
            .unwrap();
            let base = mapping.address() & !PAGE_MASK;
            let pages = server.resolve_pages(base, 2 * PAGE_SIZE).unwrap();
            assert_eq!(
                [
                    pages.physical_address(0).unwrap(),
                    pages.physical_address(PAGE_SIZE).unwrap()
                ],
                expected,
                "aslr={aslr}"
            );
            let mut output = vec![0; 0x1001];
            server.read(mapping.address(), &mut output).unwrap();
            assert_eq!(output, vec![0x5a; 0x1001]);
            assert_eq!(pools.region_info(0).unwrap().free_pages, free - 2);
            drop(pages);
            mapping.release().unwrap();
            mapping.release_on_drop = false;
            drop(mapping);
            assert_eq!(pools.region_info(0).unwrap().free_pages, free);
        }
    }

    #[test]
    fn raw_copy_keeps_prefix_and_tracking_before_destination_hole() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use jinnxd_memory::GuestMemory;
        let source = loaded().retained_owner();
        let destination = loaded().retained_owner();
        source.set_heap_capacity(0x2000);
        destination.set_heap_capacity(0x2000);
        let from = source.set_heap_size(0x2000).unwrap();
        let to = destination.set_heap_size(0x2000).unwrap();
        source.write(from, &vec![3; 0x2000]).unwrap();
        let handle = destination
            .begin_tracking(to, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        destination
            .lock_mut()
            .unmap_storage(to + PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        let error =
            RetainedProcessMemory::raw_copy(&source, &destination, from, to, 0x2000).unwrap_err();
        assert!(
            matches!(error, IpcError::Fault(IpcFault::MemoryCopy { address, write: true }) if address == to + PAGE_SIZE)
        );
        let mut output = vec![0; 0x1000];
        destination.read(to, &mut output).unwrap();
        assert_eq!(output, vec![3; 0x1000]);
        let dirty = handle.modified_ranges().unwrap();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].address, to);
        assert_eq!(dirty[0].size, PAGE_SIZE);
    }

    #[test]
    fn partial_ipc_mapping_flushes_edges_without_cleanup_signal() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use jinnxd_memory::GuestMemory;
        let client = loaded().retained_owner();
        let server = loaded().retained_owner();
        client.set_heap_capacity(0x1000);
        let address = client.set_heap_size(0x1000).unwrap() + 1;
        client.write(address, &[1]).unwrap();
        let handle = client
            .begin_tracking(address, 1, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        let physical = client.lock().memory.resolve(address, 1).unwrap();
        handle
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                (physical[0].backing().write(physical[0].offset(), &[77]))
                    .expect("fixture readback failed");
            })))
            .unwrap();
        let descriptor = BufferDescriptor {
            words: [1, address as u32, 0],
            address,
            size: 1,
            mode: 0,
        };
        let mut mapping = MappedBuffer::new(
            &client,
            &server,
            server.layout(),
            descriptor,
            BufferKind::Send,
        )
        .unwrap();
        let mut output = [0];
        server.read(mapping.address(), &mut output).unwrap();
        assert_eq!(output, [77]);
        assert!(handle.modified_ranges().unwrap().is_empty());
        mapping.release().unwrap();
        assert!(handle.modified_ranges().unwrap().is_empty());
        assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 0);
        mapping.release_on_drop = false;
    }

    #[test]
    fn full_page_ipc_mapping_signals_client_cleanup() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let source = loaded();
        let client = source.retained_owner();
        client.set_heap_capacity(PAGE_SIZE);
        let address = client.set_heap_size(PAGE_SIZE).unwrap();
        let target = loaded();
        let server = target.retained_owner();
        let handle = client
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        let mut mapping = MappedBuffer::new(
            &client,
            &server,
            server.layout(),
            BufferDescriptor {
                words: [PAGE_SIZE as u32, address as u32, 0],
                address,
                size: PAGE_SIZE,
                mode: 0,
            },
            BufferKind::Send,
        )
        .unwrap();
        assert!(handle.modified_ranges().unwrap().is_empty());
        assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 1);
        mapping.release().unwrap();
        assert_eq!(
            handle.modified_ranges().unwrap(),
            vec![jinnxd_memory::MemoryRange::new(address, PAGE_SIZE)]
        );
        assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 0);
        mapping.release_on_drop = false;
    }

    #[test]
    fn retained_request_reads_freed_extra_thread_tls_as_a_fault() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use crate::ipc::{IpcFault, session_pair};
        use crate::{CountedObject, OwnedObject, ProcessConfig, ThreadSlot};
        use jinnxd_memory::GuestMemory;
        let process = crate::test_support::process(
            input(jinnxd_content::npdm::homebrew_default().flags()),
            ProcessConfig {
                process_id: 0x51,
                main_thread_id: 1,
                memory_limit: 0x20000000,
                thread_limit: 16,
                tls_page_limit: 16,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        let main = process.running.lock().unwrap().slots[&crate::ThreadId(1)].clone();
        let (main_context, stack) = {
            let thread = &main.thread;
            (
                process.ipc_thread_context(thread).unwrap(),
                crate::runtime::tests::thread_context(&process, thread)
                    .unwrap()
                    .state
                    .registers
                    .sp,
            )
        };
        let entrypoint = process.memory().unwrap().entrypoint();
        let priority = (0..64)
            .find(|p| process.identity().capabilities.permits_priority(*p))
            .unwrap();
        let core = (0..4)
            .find(|c| process.identity().capabilities.permits_core(*c))
            .unwrap();
        // Eight TLS slots share a page. Keep the first page occupied so this
        // request's thread is the sole occupant of the next actual TLS page.
        let (handle, slot, context) = loop {
            let handle = process
                .create_thread(entrypoint, 0, stack, priority as i32, core as i32)
                .unwrap();
            let slot = process
                .handles
                .lock()
                .unwrap()
                .get_typed::<ThreadSlot>(handle)
                .unwrap();
            let context = process.ipc_thread_context(&slot.thread).unwrap();
            if context.tls_address & !PAGE_MASK != main_context.tls_address & !PAGE_MASK {
                break (handle, slot, context);
            }
        };
        process.start_thread(slot.clone()).unwrap();
        let command = CommandBuffer::tls(context.tls_address);
        context
            .process
            .memory
            .write(command.address, &[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            .unwrap();
        let (server, client) = session_pair(process.scheduler.wake(), None);
        let server_owner = OwnedObject::initial(server.clone());
        let client_owner = OwnedObject::initial(client.clone());
        let mut scheduler = process.scheduler.lock().unwrap();
        let ticket = crate::ipc::test_support::submit_sync(
            &mut scheduler,
            &client,
            &context,
            command,
            |_| 0,
        );
        drop(scheduler);
        let resources = process.identity().resources.clone();
        let before = resources.resource_limit.values(crate::Resource::Thread);
        let thread_count = resources.thread_count();
        process.exit_thread(slot.identity.id);
        assert_eq!(
            resources
                .resource_limit
                .values(crate::Resource::Thread)
                .available_current,
            before.available_current - 1
        );
        assert_eq!(
            resources
                .resource_limit
                .values(crate::Resource::Thread)
                .current,
            before.current
        );
        let handle_owner = process.handles.lock().unwrap().remove(handle).unwrap();
        let retirement_context =
            crate::references::RetirementContext::guest(crate::references::RetirementCaller {
                thread: main.clone(),
                process: process.identity(),
                core: i32::from(process.identity().metadata.default_cpu_id),
            });
        release_owner(handle_owner, &retirement_context);
        assert_eq!(slot.references().count(), 0);
        assert_eq!(
            resources
                .resource_limit
                .values(crate::Resource::Thread)
                .current,
            before.current - 1
        );
        assert_eq!(resources.thread_count(), thread_count - 1);
        assert_eq!(
            context
                .process
                .memory
                .query_memory(command.address)
                .unwrap()
                .state,
            PageState::Unmapped
        );
        let failure = server
            .receive(&main_context, CommandBuffer::tls(main_context.tls_address))
            .unwrap_err();
        assert!(matches!(failure.error,
            IpcError::Fault(IpcFault::CommandBufferRead { address }) if address == command.address));
        let _failed_backing = failure.backing;
        assert_eq!(ticket.result(), None);
        release_owner(
            server_owner,
            &crate::references::RetirementContext::native(),
        );
        release_owner(
            client_owner,
            &crate::references::RetirementContext::native(),
        );
    }
    #[test]
    fn abandoned_mapping_keeps_guest_effects_without_process_owners() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let source = loaded();
        source.set_heap_capacity(0x1000);
        let address = source.set_heap_size(0x1000).unwrap();
        let target = loaded();
        let client = source.retained_owner();
        let server = target.retained_owner();
        let client_weak = Arc::downgrade(&client.0);
        let server_weak = Arc::downgrade(&server.0);
        let descriptor = BufferDescriptor {
            words: [0x1000, address as u32, 0],
            address,
            size: 0x1000,
            mode: 0,
        };
        let mapping = MappedBuffer::new(
            &client,
            &server,
            server.layout(),
            descriptor,
            BufferKind::Send,
        )
        .unwrap();
        let mapped = mapping.address();
        mapping.abandon();
        assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 1);
        assert_eq!(
            server.query_memory(mapped).unwrap().state,
            PageState::IpcBuffer0
        );
        drop(source);
        drop(target);
        drop(client);
        drop(server);
        assert!(client_weak.upgrade().is_none());
        assert!(server_weak.upgrade().is_none());
    }
    #[test]
    fn later_unmap_failure_prevents_client_permission_restore() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let source = loaded();
        source.set_heap_capacity(0x2000);
        let address = source.set_heap_size(0x2000).unwrap();
        let target = loaded();
        let client = source.retained_owner();
        let server = target.retained_owner();
        let mut mappings = Vec::new();
        for offset in [0, 0x1000] {
            mappings.push(
                MappedBuffer::new(
                    &client,
                    &server,
                    server.layout(),
                    BufferDescriptor {
                        words: [0x1000, (address + offset) as u32, 0],
                        address: address + offset,
                        size: 0x1000,
                        mode: 0,
                    },
                    BufferKind::Send,
                )
                .unwrap(),
            );
        }
        let first = mappings[0].address();
        let second = mappings[1].address();
        server
            .unmap_pages(second, &mappings[1].pages, PageState::IpcBuffer0)
            .unwrap();
        MappedBuffer::cleanup_all(&mut mappings).unwrap();
        assert!(mappings.is_empty());
        assert_eq!(
            server.query_memory(first).unwrap().state,
            PageState::Unmapped
        );
        for offset in [0, 0x1000] {
            let info = client.query_memory(address + offset).unwrap();
            assert_eq!(info.ipc_ref_count, 1);
            assert_eq!(info.permission, Permission::Read);
        }
    }
    #[test]
    fn receive_refcount_overflow_keeps_partial_mapping_and_request() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use crate::HandleTable;
        use crate::ipc::{IpcProcessContext, IpcThreadContext, session_pair};
        use jinnxd_memory::GuestMemory;
        use std::sync::atomic::AtomicBool;
        let source = loaded();
        source.set_heap_capacity(0x2000);
        let address = source.set_heap_size(0x2000).unwrap();
        let target = loaded();
        let client_memory = source.retained_owner();
        let server_memory = target.retained_owner();
        {
            let mut owner = client_memory.lock_mut();
            owner
                .try_edit_permissions(|permissions| {
                    for (offset, count) in [(0, 5), (0x1000, 0xffff)] {
                        for _ in 0..count {
                            permissions.set_ipc_mapping_permission(
                                address + offset..address + offset + 0x1000,
                                Permission::Read,
                            )?;
                        }
                    }
                    Ok(())
                })
                .unwrap();
        }
        let client_handles = Arc::new(crate::HandleTableLock::new(HandleTable::new(8).unwrap()));
        let server_handles = Arc::new(crate::HandleTableLock::new(HandleTable::new(8).unwrap()));
        let make_context = |pid, memory: &RetainedProcessMemory, handles| {
            let tls_address = memory
                .allocate_pages(
                    memory.layout().tls_io.clone(),
                    0x1000,
                    PageState::ThreadLocal,
                    Permission::ReadWrite,
                )
                .unwrap();
            IpcThreadContext {
                process: IpcProcessContext::new(pid, memory.clone(), Arc::new(pid), handles),
                thread_id: pid,
                thread_object: Arc::new(pid),
                tls_address,
                termination_requested: Arc::new(AtomicBool::new(false)),
            }
        };
        let client_context = make_context(1, &client_memory, &client_handles);
        let server_context = make_context(2, &server_memory, &server_handles);
        let command = CommandBuffer::tls(client_context.tls_address);
        let descriptor_high =
            ((address >> 34) as u32 & 0x3ffffffc) | ((address >> 4) as u32 & 0xf0000000);
        let message: Vec<u8> = [4u32 | (1 << 20), 0, 0x2000, address as u32, descriptor_high]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        client_memory.write(command.address, &message).unwrap();
        let kernel = crate::SchedulerLock::new(crate::Scheduler::new(
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        ));
        let (server, client) = session_pair(&kernel.wake_handle(), None);
        let server_owner = crate::OwnedObject::initial(server.clone());
        let client_owner = crate::OwnedObject::initial(client.clone());
        let ticket = {
            let mut scheduler = kernel.lock().unwrap();
            let id = crate::ThreadId(client_context.thread_id);
            scheduler.register(id, 1, 44, 0, Arc::default()).unwrap();
            scheduler.make_hosted(id).unwrap();
            scheduler.start(id).unwrap();
            crate::ipc::test_support::submit_sync(
                &mut scheduler,
                &client,
                &client_context,
                command,
                |_| 0,
            )
        };
        let failure = server
            .receive(
                &server_context,
                CommandBuffer::tls(server_context.tls_address),
            )
            .unwrap_err();
        assert!(
            matches!(
                failure.error,
                IpcError::Fault(IpcFault::ReferenceIncrementOverflow)
            ),
            "{:?}; client {:?}",
            failure.error,
            ticket.result()
        );
        let _failed_backing = failure.backing;
        assert!(!server.readiness().is_signaled());
        assert_eq!(ticket.result(), None);
        assert_eq!(
            client_memory.query_memory(address).unwrap().ipc_ref_count,
            6
        );
        assert_eq!(
            client_memory
                .query_memory(address + 0x1000)
                .unwrap()
                .ipc_ref_count,
            0x10000
        );
        let mapped = {
            let owner = server_memory.lock();
            owner
                .permissions
                .regions(server_memory.layout().alias.clone(), owner.memory.size())
                .unwrap()
                .into_iter()
                .find(|info| info.state == PageState::IpcBuffer0)
                .unwrap()
                .range
                .start
        };
        assert_eq!(
            server_memory.query_memory(mapped).unwrap().range.end - mapped,
            0x2000
        );
        let mut bytes = [0; 1];
        server_memory.read(mapped, &mut bytes).unwrap();
        let client_weak = Arc::downgrade(&client_memory.0);
        let server_weak = Arc::downgrade(&server_memory.0);
        release_owner(
            server_owner,
            &crate::references::RetirementContext::native(),
        );
        drop(server);
        assert_eq!(ticket.result(), Some(Err(KernelError::PortRemoteClosed)));
        assert_eq!(
            server_memory.query_memory(mapped).unwrap().state,
            PageState::IpcBuffer0
        );
        drop(ticket);
        release_owner(
            client_owner,
            &crate::references::RetirementContext::native(),
        );
        drop(client);
        drop(_failed_backing);
        drop(client_context);
        drop(server_context);
        drop(source);
        drop(target);
        drop(client_memory);
        drop(server_memory);
        assert!(client_weak.upgrade().is_none());
        assert!(server_weak.upgrade().is_none());
    }
    fn with_slab(
        input: crate::ProcessMemoryInput,
        slab: Arc<crate::MemoryBlockSlab>,
    ) -> crate::PreparedProcessMemory {
        let mut initialization = input
            .create_address_space(None)
            .unwrap()
            .initialize_memory_with_context_ids(Some(slab), &crate::KernelContextIds::new())
            .unwrap();
        initialization
            .initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap();
        initialization.load_modules().unwrap()
    }
    #[test]
    fn source_slab_exhaustion_precedes_mapping_and_zero_page_borrow() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let initial = loaded().policy_block_count() as u64 - 1;
        let slab = crate::MemoryBlockSlab::new(initial + 2);
        let source = with_slab(
            input(jinnxd_content::npdm::homebrew_default().flags()),
            slab.clone(),
        );
        source.set_heap_capacity(0x1000);
        let address = source.set_heap_size(0x1000).unwrap();
        assert_eq!(slab.count(), initial as i32 + 2);
        let target = loaded();
        let client = source.retained_owner();
        let server = target.retained_owner();
        assert!(matches!(
            MappedBuffer::new(
                &client,
                &server,
                server.layout(),
                BufferDescriptor {
                    words: [0x1000, address as u32, 0],
                    address,
                    size: 0x1000,
                    mode: 0,
                },
                BufferKind::Send
            ),
            Err(IpcError::Kernel(KernelError::OutOfResource))
        ));
        assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 0);
        assert_eq!(
            client.query_memory(address).unwrap().permission,
            Permission::ReadWrite
        );
        assert!(matches!(
            BorrowedCommandBuffer::new_raw(
                client,
                CommandBuffer {
                    address,
                    size: 0x1000,
                    custom: true,
                }
            ),
            Err(PreparationError::Kernel(KernelError::OutOfResource))
        ));
        let owner = server.lock();
        assert!(
            !owner
                .permissions
                .regions(server.layout().alias.clone(), owner.memory.size())
                .unwrap()
                .iter()
                .any(|info| info.state == PageState::IpcBuffer0)
        );
    }
    #[test]
    fn destination_slab_failure_keeps_source_and_failed_cleanup_map() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        for exhaust_before_mapping in [true, false] {
            let source = loaded();
            source.set_heap_capacity(0x1000);
            let address = source.set_heap_size(0x1000).unwrap();
            let initial = loaded().policy_block_count() as u64 - 1;
            let slab = crate::MemoryBlockSlab::new(initial + 2);
            let target = with_slab(
                input(jinnxd_content::npdm::homebrew_default().flags()),
                slab.clone(),
            );
            if exhaust_before_mapping {
                target.set_heap_capacity(0x1000);
                target.set_heap_size(0x1000).unwrap();
            }
            let client = source.retained_owner();
            let server = target.retained_owner();
            let result = MappedBuffer::new(
                &client,
                &server,
                server.layout(),
                BufferDescriptor {
                    words: [0x1000, address as u32, 0],
                    address,
                    size: 0x1000,
                    mode: 0,
                },
                BufferKind::Send,
            );
            if exhaust_before_mapping {
                assert!(matches!(
                    result,
                    Err(IpcError::Kernel(KernelError::OutOfResource))
                ));
                assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 0);
                assert_eq!(
                    client.query_memory(address).unwrap().permission,
                    Permission::ReadWrite
                );
            } else {
                let mut mapping = result.unwrap();
                let mapped = mapping.address();
                assert_eq!(slab.count(), initial as i32 + 2);
                assert!(matches!(
                    mapping.release(),
                    Err(IpcError::Kernel(KernelError::OutOfResource))
                ));
                assert_eq!(
                    server.query_memory(mapped).unwrap().state,
                    PageState::IpcBuffer0
                );
                assert_eq!(client.query_memory(address).unwrap().ipc_ref_count, 1);
                assert_eq!(
                    client.query_memory(address).unwrap().permission,
                    Permission::Read
                );
            }
        }
    }
}
