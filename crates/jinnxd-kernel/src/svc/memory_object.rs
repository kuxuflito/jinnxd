use super::{SvcCall, SvcFault, SvcOutcome, SvcReply, memory, outcome::OperationError};
use crate::{
    CodeMemory, KernelError, KernelReference, PageState, Permission, Process, SharedMemory,
    TransferMemory, thread::Thread,
};
use std::sync::Arc;

impl Process {
    pub(super) fn dispatch_memory_object_svc(
        &self,
        _current: &Thread,
        call: SvcCall,
    ) -> SvcOutcome {
        match self.memory_object_operation(call) {
            Ok(outcome) => outcome,
            Err(error) => SvcOutcome::from(Err(error)),
        }
    }

    fn memory_object_operation(&self, call: SvcCall) -> Result<SvcOutcome, OperationError> {
        use SvcCall::*;
        let target = &self.resources.memory;
        match call {
            MapSharedMemory {
                handle,
                address,
                size,
                permission,
            } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                if !matches!(permission, 1 | 3) {
                    return Err(KernelError::InvalidPermission.into());
                }
                let object = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<SharedMemory>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                memory::object_region(&self.identity.layout, address, size)?;
                object.map(
                    target,
                    address,
                    size,
                    self.identity.id,
                    memory::permission(permission, false)?,
                )?;
            }
            UnmapSharedMemory {
                handle,
                address,
                size,
            } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                let object = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<SharedMemory>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                memory::object_region(&self.identity.layout, address, size)?;
                object.unmap(target, address, size)?;
            }
            CreateTransferMemory {
                address,
                size,
                permission,
            } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                let permission = memory::permission(permission, false)?;
                // The object reserves its charge before the address-space check.
                let object = Arc::new(TransferMemory::new(
                    target.clone(),
                    address,
                    size,
                    permission,
                )?);
                let initial = KernelReference::initial(object.clone());
                let handle = self.handles.lock().unwrap().insert(object);
                return Ok(self.release_svc_owners(
                    [initial.into_owned()],
                    match handle {
                        Ok(handle) => SvcReply::success(&[u64::from(handle)]),
                        Err(error) => SvcReply::error(error),
                    },
                ));
            }
            MapTransferMemory {
                handle,
                address,
                size,
                permission,
            } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                let permission = memory::permission(permission, false)?;
                let object = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<TransferMemory>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                memory::object_region(&self.identity.layout, address, size)?;
                object.map(target, address, size, permission)?;
            }
            UnmapTransferMemory {
                handle,
                address,
                size,
            } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                let object = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<TransferMemory>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                memory::object_region(&self.identity.layout, address, size)?;
                object.unmap(target, address, size)?;
            }
            CreateCodeMemory { address, size } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryState)?;
                if !memory::inside(&self.identity.layout.address_space, address, size) {
                    return Err(OperationError::Fault(
                        SvcFault::CodeMemoryUninitializedOwner,
                    ));
                }
                let object = match CodeMemory::new(target.clone(), address, size) {
                    Ok(object) => Arc::new(object),
                    Err(crate::MemoryObjectInitializationError { original, owner }) => {
                        return Ok(self.svc_cleanup(owner, original.into()));
                    }
                };
                let initial = KernelReference::initial(object.clone());
                let handle = self.handles.lock().unwrap().insert(object);
                return Ok(self.release_svc_owners(
                    [initial.into_owned()],
                    match handle {
                        Ok(handle) => SvcReply::success(&[u64::from(handle)]),
                        Err(error) => SvcReply::error(error),
                    },
                ));
            }
            ControlCodeMemory {
                handle,
                op,
                address,
                size,
                permission,
            } => {
                let object = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<CodeMemory>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                if !self.identity.allow_code_memory_for_jit
                    && Arc::ptr_eq(&object.owner().0, &target.0)
                {
                    return Err(KernelError::InvalidHandle.into());
                }
                let state = match op {
                    0 | 2 => PageState::CodeWritable,
                    1 | 3 => PageState::CodeReadOnly,
                    _ => return Err(KernelError::InvalidEnumValue.into()),
                };
                if !self
                    .identity
                    .layout
                    .can_contain(address..address.wrapping_add(size), state)
                {
                    return Err(KernelError::InvalidMemoryRange.into());
                }
                match op {
                    0 => {
                        if permission != 3 {
                            return Err(KernelError::InvalidPermission.into());
                        }
                        object.map(target, address, size, Permission::ReadWrite)?;
                    }
                    1 => {
                        if !matches!(permission, 1 | 5) {
                            return Err(KernelError::InvalidPermission.into());
                        }
                        object.map_to_owner(
                            address,
                            size,
                            memory::permission(permission, true)?,
                        )?;
                    }
                    2 => {
                        if permission != 0 {
                            return Err(KernelError::InvalidPermission.into());
                        }
                        object.unmap(target, address, size)?;
                    }
                    3 => {
                        if permission != 0 {
                            return Err(KernelError::InvalidPermission.into());
                        }
                        object.unmap_from_owner(address, size)?;
                    }
                    _ => unreachable!(),
                }
            }
            MapPhysicalMemory { address, size } | UnmapPhysicalMemory { address, size } => {
                memory::aligned_range(address, size)?;
                memory::increasing_range(address, size, KernelError::InvalidMemoryRange)?;
                if self.identity.metadata.system_resource_size == 0 {
                    return Err(KernelError::InvalidState.into());
                }
                if !memory::inside(&self.identity.layout.address_space, address, size)
                    || !memory::inside(&self.identity.layout.alias, address, size)
                {
                    return Err(KernelError::InvalidMemoryRange.into());
                }
                if matches!(call, MapPhysicalMemory { .. }) {
                    target.map_physical_memory(address, size)?;
                } else {
                    target.unmap_physical_memory(address, size)?;
                }
            }
            SetProcessMemoryPermission {
                handle,
                src,
                size,
                permission,
            } => {
                memory::aligned_range(src, size)?;
                let permission = memory::permission(permission, true)?;
                let process = self.process_identity(handle as u32, false)?;
                if !memory::inside(&process.layout.address_space, src, size) {
                    return Err(KernelError::InvalidMemoryState.into());
                }
                process
                    .resources
                    .memory
                    .set_process_memory_permission(src, size, permission)?;
            }
            MapProcessMemory {
                dst,
                handle,
                src,
                size,
            }
            | UnmapProcessMemory {
                dst,
                handle,
                src,
                size,
            } => {
                if src & 0xfff != 0 || dst & 0xfff != 0 {
                    return Err(KernelError::InvalidAddress.into());
                }
                memory::aligned_range(src, size)?;
                memory::increasing_range(dst, size, KernelError::InvalidMemoryRange)?;
                memory::increasing_range(src, size, KernelError::InvalidMemoryRange)?;
                let process = self.process_identity(handle as u32, false)?;
                if !memory::inside(&process.layout.address_space, src, size)
                    || !self
                        .identity
                        .layout
                        .can_contain(dst..dst.wrapping_add(size), PageState::ProcessMemory)
                {
                    return Err(KernelError::InvalidMemoryRange.into());
                }
                if matches!(call, MapProcessMemory { .. }) {
                    target.map_process_memory(dst, &process.resources.memory, src, size)?;
                } else {
                    target.unmap_process_memory(dst, &process.resources.memory, src, size)?;
                }
            }
            MapProcessCodeMemory {
                handle,
                dst,
                src,
                size,
            }
            | UnmapProcessCodeMemory {
                handle,
                dst,
                src,
                size,
            } => {
                if src & 0xfff != 0 || dst & 0xfff != 0 {
                    return Err(KernelError::InvalidAddress.into());
                }
                memory::aligned_range(src, size)?;
                let process = self.process_identity(handle as u32, false)?;
                if !memory::inside(&process.layout.address_space, dst, size)
                    || !memory::inside(&process.layout.address_space, src, size)
                    || memory::overlaps(&process.layout.alias, dst, size)
                    || memory::overlaps(&process.layout.heap, dst, size)
                {
                    return Err(KernelError::InvalidMemoryRange.into());
                }
                memory::increasing_range(dst, size, KernelError::InvalidMemoryState)?;
                memory::increasing_range(src, size, KernelError::InvalidMemoryState)?;
                if matches!(call, MapProcessCodeMemory { .. }) {
                    process
                        .resources
                        .memory
                        .map_process_code_memory(dst, src, size)?;
                } else {
                    process
                        .resources
                        .memory
                        .unmap_process_code_memory(dst, src, size)?;
                }
            }
            _ => unreachable!("memory object dispatch received another service"),
        }
        Ok(SvcOutcome::Returned(SvcReply::default()))
    }
}
