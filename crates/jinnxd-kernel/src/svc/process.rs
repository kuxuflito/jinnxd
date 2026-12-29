use super::{SvcCall, SvcOutcome, SvcReply, memory};
use crate::{KernelError, Process, ProcessIdentity, Resource, SELF_PROCESS_HANDLE, thread::Thread};
use jinnxd_memory::GuestMemory;
use std::sync::{Arc, atomic::Ordering};

impl Process {
    pub(super) fn process_identity(
        &self,
        handle: u32,
        pseudo: bool,
    ) -> Result<Arc<ProcessIdentity>, KernelError> {
        if pseudo && handle == SELF_PROCESS_HANDLE {
            return Ok(self.identity.clone());
        }
        self.handles
            .lock()
            .unwrap()
            .get_typed::<ProcessIdentity>(handle)
            .ok_or(KernelError::InvalidHandle)
    }

    pub(super) fn dispatch_process_svc(&self, current: &Thread, call: SvcCall) -> SvcOutcome {
        if let SvcCall::TerminateProcess { handle } = call {
            return match self.process_identity(handle as u32, false) {
                Ok(process) if process.id == self.identity.id => {
                    match process.resources.decrement_self_termination_count() {
                        0 => SvcOutcome::Returned(SvcReply::default()),
                        _ => self.begin_self_termination(current),
                    }
                }
                Ok(process) => self.svc_terminate_foreign(process),
                Err(error) => SvcOutcome::Returned(SvcReply::error(error)),
            };
        }
        let result = match call {
            SvcCall::GetProcessId { handle } => self
                .process_identity(handle as u32, true)
                .map(|process| process.id)
                .or_else(|_| {
                    self.thread_identity(handle as u32, current)
                        .map(|thread| thread.process_id)
                }),
            SvcCall::GetInfo { id, handle, sub_id } => self.svc_info(current, id, handle, sub_id),
            SvcCall::GetSystemInfo { id, handle, sub_id } => {
                self.svc_system_info(id, handle, sub_id)
            }
            SvcCall::GetProcessList { address, max_count } => {
                self.svc_process_list(address, max_count)
            }
            _ => unreachable!("process dispatch received another service"),
        };
        SvcOutcome::Returned(match result {
            Ok(value) => SvcReply::success(&[value]),
            Err(error) => SvcReply::error(error),
        })
    }

    fn svc_terminate_foreign(&self, target: Arc<ProcessIdentity>) -> SvcOutcome {
        let context = self.owner_retirement_context();
        let result = self.kernel.begin_termination_with_context(
            target.clone(),
            crate::runtime::TerminationRequest::Caller,
            &context,
        );
        self.finish_termination(target, result)
    }

    fn finish_termination(
        &self,
        target: Arc<ProcessIdentity>,
        result: Result<(), crate::ProcessError>,
    ) -> SvcOutcome {
        let reply = match result {
            Ok(()) => SvcReply::default(),
            Err(crate::ProcessError::Kernel(error)) => SvcReply::error(error),
            Err(error) => return SvcOutcome::from(Err(error.into())),
        };
        self.release_svc_owners([crate::OwnedObject::raw_release(target)], reply)
    }

    fn svc_process_list(&self, address: u64, max: i32) -> Result<u64, KernelError> {
        if max >> 28 != 0 {
            return Err(KernelError::MaximumExceeded);
        }
        if max != 0 {
            let size = max as u64 * 8;
            if !memory::inside(&self.identity.layout.address_space, address, size)
                || address.wrapping_add(size) <= address
            {
                return Err(KernelError::InvalidMemoryState);
            }
        }
        let processes = self.kernel.process_ids();
        for (index, id) in processes.iter().take(max as usize).enumerate() {
            self.resources
                .memory
                .write(address + index as u64 * 8, &id.to_le_bytes())
                .map_err(|_| KernelError::UserCopyFailed)?;
        }
        Ok(processes.len() as u64)
    }

    fn svc_system_info(&self, id: u32, handle: i32, sub: i64) -> Result<u64, KernelError> {
        if id > 2 {
            return Err(KernelError::InvalidEnumValue);
        }
        if handle != 0 {
            return Err(KernelError::InvalidHandle);
        }
        if id < 2 {
            if sub as u64 > 3 {
                return Err(KernelError::InvalidCombination);
            }
            self.kernel.region_info(id, sub as usize)
        } else {
            match sub {
                0 => Ok(*self.kernel.privileged_process_ids.start()),
                1 => Ok(*self.kernel.privileged_process_ids.end()),
                _ => Err(KernelError::InvalidCombination),
            }
        }
    }

    fn svc_info(
        &self,
        current: &Thread,
        id: u32,
        handle: i32,
        sub: i64,
    ) -> Result<u64, KernelError> {
        let nx2 = self.scheduler.platform().target() == jinnxd_content::GuestTarget::Nx2;
        if matches!(id, 0..=7 | 12..=18 | 20..=24 | 28) || (nx2 && matches!(id, 29..=33)) {
            if sub != 0 {
                return Err(KernelError::InvalidCombination);
            }
            let process = self.process_identity(handle as u32, true)?;
            let layout = &process.layout;
            let resource = process.resources.resource_limit.values(Resource::Memory);
            let usage = process
                .memory_usage
                .load(Ordering::Acquire)
                .wrapping_add(process.resources.memory.total_heap_size());
            let capacity = (resource.limit.wrapping_sub(resource.current) as u64)
                .wrapping_add(usage)
                .min(process.memory_capacity);
            return Ok(match id {
                0 => process.capabilities.allowed_cpu_cores,
                1 => process.capabilities.allowed_priorities,
                2 => layout.alias.start,
                3 => layout.alias.end - layout.alias.start,
                4 => layout.heap.start,
                5 => layout.heap.end - layout.heap.start,
                6 => capacity,
                7 => usage,
                12 => {
                    if layout.mode.address_bits() == 32 {
                        0x200000
                    } else {
                        0x8000000
                    }
                }
                13 => {
                    layout.address_space.end
                        - if layout.mode.address_bits() == 32 {
                            0x200000
                        } else {
                            0x8000000
                        }
                }
                14 => layout.stack.start,
                15 => layout.stack.end - layout.stack.start,
                16 => process.metadata.system_resource_size,
                17 => {
                    if process.metadata.system_resource_size != 0 {
                        process.resources.memory.mm_used_pages() * 0x1000
                    } else {
                        0
                    }
                }
                18 => process.metadata.program_id,
                20 => process.exception_tls,
                21 => capacity.wrapping_sub(process.personal_mm_heap_size),
                22 => usage.wrapping_sub(process.personal_mm_heap_size),
                23 => u64::from(process.metadata.creation_flags & 0x40 != 0),
                24 => {
                    let value = process.resources.resource_limit.values(Resource::Thread);
                    value.limit.wrapping_sub(value.current) as u64
                }
                28 => {
                    if layout.mode.address_bits() == 39
                        && process.metadata.creation_flags & (1 << 13) != 0
                    {
                        layout.address_space.end / 8
                    } else {
                        0
                    }
                }
                // Switch 2 remote region, remote memory usage and peak usage,
                // and process page size.
                29 => layout.remote.start,
                30 => layout.remote.end - layout.remote.start,
                31 => process.resources.memory.remote_usage().current,
                32 => process.resources.memory.remote_usage().peak,
                33 => jinnxd_memory::PAGE_SIZE,
                _ => unreachable!(),
            });
        }
        if id == 25 {
            if !(-1..self.scheduler.platform().core_count() as i64).contains(&sub) {
                return Err(KernelError::InvalidCombination);
            }
            let target = self.thread_identity(handle as u32, current)?;
            let now = self.now_ns();
            let scheduler = self.scheduler.lock().unwrap();
            let core = usize::try_from(scheduler.calling_core(current.id)?)
                .map_err(|_| KernelError::InvalidCpuCore)?;
            if sub != -1 && sub != core as i64 {
                return Ok(0);
            }
            let delta = now.wrapping_sub(scheduler.last_context_switch_ns(core)?);
            return Ok(self.ticks(if sub != -1 {
                delta
            } else {
                scheduler
                    .thread(target.id)?
                    .cpu_time_ns
                    .load(Ordering::Relaxed)
                    .wrapping_add(if target.id == current.id { delta } else { 0 })
            }));
        }
        if !matches!(id, 8..=11 | 26 | 65001) {
            return Err(KernelError::InvalidEnumValue);
        }
        if handle != 0 {
            return Err(KernelError::InvalidHandle);
        }
        match id {
            8 | 9 | 65001 if sub != 0 => Err(KernelError::InvalidCombination),
            8 => Ok(0),
            9 => self
                .handles
                .lock()
                .unwrap()
                .insert(self.resources.resource_limit.clone())
                .map(u64::from),
            65001 => self
                .handles
                .lock()
                .unwrap()
                .insert(self.identity.clone())
                .map(u64::from),
            10 => {
                let scheduler = self.scheduler.lock().unwrap();
                let core = usize::try_from(scheduler.calling_core(current.id)?)
                    .map_err(|_| KernelError::InvalidCpuCore)?;
                if sub != -1 && sub != core as i64 {
                    return Err(KernelError::InvalidCombination);
                }
                Ok(self.ticks(scheduler.idle_time_ns(core)?))
            }
            11 => self
                .identity
                .random_entropy
                .get(sub as usize)
                .copied()
                .ok_or(KernelError::InvalidCombination),
            26 if sub != 0x36 => Err(KernelError::InvalidCombination),
            26 => Ok(u64::from(self.identity.capabilities.permits_svc(0x36))),
            _ => unreachable!(),
        }
    }
}
