use super::{
    SvcCall, SvcFault, SvcOutcome, SvcReply, debug, memory, outcome::OperationError, resources,
};
use crate::{KernelError, Process, thread::Thread};

impl Process {
    pub(crate) fn dispatch_svc(&self, current: &Thread, call: SvcCall) -> SvcOutcome {
        use SvcCall::*;
        match call {
            ExitThread {} => SvcOutcome::ExitThread,
            ExitProcess {} => self.begin_current_process_exit(current, None),
            CreateEvent {} => self.svc_create_event().into(),
            Break { reason } => {
                if reason & (1 << 31) != 0
                    || self.identity.status() == crate::ProcessStatus::Exiting
                {
                    SvcOutcome::Returned(SvcReply::default())
                } else {
                    self.begin_current_process_exit(current, Some(SvcFault::GuestBreak { reason }))
                }
            }
            OutputDebugString { str_ptr, size } => match debug::read_debug_string(
                &*self.memory().expect("running process retains memory"),
                str_ptr,
                size,
            ) {
                Ok(text) => {
                    self.publish_debug_output(text);
                    SvcOutcome::Returned(SvcReply::default())
                }
                Err(error) => SvcOutcome::Halt(SvcFault::Memory(error)),
            },
            GetSystemTick {} => SvcOutcome::Returned(SvcReply {
                result: self
                    .kernel
                    .sample_guest_counter()
                    .unwrap_or_else(|| self.system_tick()),
                outputs: [0; 2],
            }),
            // This cache-maintenance stub does not validate its arguments.
            FlushProcessDataCache { .. } => SvcOutcome::Returned(SvcReply::default()),
            SetHeapSize { size } => self.svc_heap_size(size).into(),
            SetMemoryPermission {
                address,
                size,
                permission,
            } => memory::set_permission(&self.memory().unwrap(), address, size, permission).into(),
            SetGpuMemoryAttribute {
                address,
                size,
                attribute_mask,
                attribute_value,
            } => memory::set_gpu_attribute(
                &self.memory().unwrap(),
                address,
                size,
                attribute_mask,
                attribute_value,
            )
            .into(),
            SetMemoryAttribute {
                address,
                size,
                attribute_mask,
                attribute_value,
            } => memory::set_attribute(
                &self.memory().unwrap(),
                address,
                size,
                attribute_mask,
                attribute_value,
            )
            .into(),
            MapMemory { dst, src, size } => {
                memory::map(&self.memory().unwrap(), dst, src, size, false).into()
            }
            UnmapMemory { dst, src, size } => {
                memory::map(&self.memory().unwrap(), dst, src, size, true).into()
            }
            QueryMemory { info_ptr, address } => {
                memory::query(&self.memory().unwrap(), info_ptr, address).into()
            }
            CloseHandle { handle } => {
                let object = self.handles.lock().unwrap().remove(handle as u32);
                match object {
                    Some(object) => self.release_svc_owners([object], SvcReply::default()),
                    None => SvcOutcome::Returned(SvcReply::error(KernelError::InvalidHandle)),
                }
            }
            GetResourceLimitLimitValue { handle, resource } => {
                self.svc_resource_value(handle, resource, resources::ResourceValue::Limit)
            }
            GetResourceLimitCurrentValue { handle, resource } => {
                self.svc_resource_value(handle, resource, resources::ResourceValue::Current)
            }
            GetResourceLimitPeakValue { handle, resource } => {
                self.svc_resource_value(handle, resource, resources::ResourceValue::Peak)
            }
            CreateResourceLimit {} => SvcOutcome::from(
                resources::create(&mut self.handles.lock().unwrap(), self.scheduler.wake())
                    .map_err(OperationError::from),
            ),
            SetResourceLimitLimitValue {
                handle,
                resource,
                limit_value,
            } => SvcOutcome::from(
                resources::set(&self.handles.lock().unwrap(), handle, resource, limit_value)
                    .map_err(OperationError::from),
            ),
            CreateThread { .. }
            | StartThread { .. }
            | SleepThread { .. }
            | GetThreadPriority { .. }
            | SetThreadPriority { .. }
            | GetThreadCoreMask { .. }
            | SetThreadCoreMask { .. }
            | GetCurrentProcessorNumber {}
            | GetThreadId { .. }
            | SetThreadActivity { .. }
            | GetThreadContext3 { .. }
            | SynchronizePreemptionState {} => self.dispatch_thread_svc(current, call),
            SignalEvent { .. }
            | ClearEvent { .. }
            | ResetSignal { .. }
            | WaitSynchronization { .. }
            | CancelSynchronization { .. }
            | ArbitrateLock { .. }
            | ArbitrateUnlock { .. }
            | WaitProcessWideKeyAtomic { .. }
            | SignalProcessWideKey { .. }
            | WaitForAddress { .. }
            | SignalToAddress { .. } => self.dispatch_sync_svc(current, call),
            GetProcessId { .. }
            | GetInfo { .. }
            | GetProcessList { .. }
            | GetSystemInfo { .. }
            | TerminateProcess { .. } => self.dispatch_process_svc(current, call),
            MapSharedMemory { .. }
            | UnmapSharedMemory { .. }
            | CreateTransferMemory { .. }
            | MapTransferMemory { .. }
            | UnmapTransferMemory { .. }
            | CreateCodeMemory { .. }
            | ControlCodeMemory { .. }
            | MapPhysicalMemory { .. }
            | UnmapPhysicalMemory { .. }
            | SetProcessMemoryPermission { .. }
            | MapProcessMemory { .. }
            | UnmapProcessMemory { .. }
            | MapProcessCodeMemory { .. }
            | UnmapProcessCodeMemory { .. } => self.dispatch_memory_object_svc(current, call),
            ConnectToNamedPort { .. }
            | SendSyncRequest { .. }
            | SendSyncRequestWithUserBuffer { .. }
            | SendAsyncRequestWithUserBuffer { .. }
            | CreateSession { .. }
            | AcceptSession { .. }
            | ReplyAndReceive { .. }
            | ReplyAndReceiveWithUserBuffer { .. }
            | CreatePort { .. }
            | ManageNamedPort { .. }
            | ConnectToPort { .. } => self.dispatch_ipc_svc(current, call),
        }
    }

    fn svc_heap_size(&self, size: u64) -> Result<SvcReply, OperationError> {
        if size & 0xffff_fffc_001f_ffff != 0 {
            return Err(KernelError::InvalidSize.into());
        }
        let memory = &self.memory().unwrap();
        let address = memory.set_heap_size(size)?;
        Ok(SvcReply::success(&[address]))
    }

    fn svc_resource_value(
        &self,
        handle: i32,
        resource: u8,
        field: resources::ResourceValue,
    ) -> SvcOutcome {
        SvcOutcome::from(
            resources::get(&self.handles.lock().unwrap(), handle, resource, field)
                .map_err(OperationError::from),
        )
    }
}
