use super::{HostedRetirementCaller, HostedThreadError, Process, ProcessHalt};
use crate::KernelError;
use jinnxd_cpu::{
    dispatch::lifecycle::ExecutionExit,
    guest::{GuestEvent, NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks},
};
use jinnxd_ipc::ServiceFault;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

// NativeEventHandler is Send + Sync; this marker belongs to one synchronous call.
struct CallEvents<'a> {
    process: &'a Process,
    traps: &'a [u64],
    reached: AtomicUsize,
}
impl NativeEventHandler for CallEvents<'_> {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        if let GuestEvent::Breakpoint {
            address,
            immediate: 0x7fff,
        } = event
            && let Some(index) = self.traps.iter().position(|trap| *trap == address)
        {
            self.reached.store(index, Ordering::Relaxed);
            return NativeCallbackResult::Stop;
        }
        self.process.handle_guest_event(event)
    }
    fn synchronize(&self) -> NativeCallbackResult {
        self.process.synchronize()
    }
}
fn fault(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
impl HostedRetirementCaller {
    /// Trap zero is the return address; remaining traps invoke the native callback.
    #[expect(
        unsafe_code,
        reason = "the bound hosted caller exclusively owns its architectural cell"
    )]
    pub(crate) fn call_guest(
        &self,
        receiver: &crate::ipc::IpcThreadContext,
        entry: u64,
        arguments: &[u64],
        traps: &[u64],
        callback: &mut dyn FnMut(usize, u64) -> Result<u64, ServiceFault>,
    ) -> Result<u64, ServiceFault> {
        let current = self.current_thread(receiver).map_err(fault)?;
        let process = &current.process;
        let thread = &current.slot.thread;
        if traps.is_empty() || arguments.len() > 32 || entry & 3 != 0 {
            return Err(fault(HostedThreadError::Kernel(
                KernelError::InvalidCombination,
            )));
        }
        let cpu = process.activate_cpu().map_err(fault)?;
        let environment = process.environment.lock().unwrap().clone();
        // SAFETY: current_thread validates this native owner and its active callback.
        let saved_stack = unsafe { thread.context.with(|context| context.state.registers.sp) };
        let stack_size = arguments.len().saturating_sub(8).next_multiple_of(2) as u64 * 8;
        let stack = saved_stack
            .checked_sub(stack_size)
            .ok_or_else(|| fault(HostedThreadError::Kernel(KernelError::InvalidAddress)))?;
        for (index, word) in arguments.iter().skip(8).enumerate() {
            process
                .resources
                .memory
                .write_mapped(stack + index as u64 * 8, &word.to_le_bytes())
                .map_err(fault)?;
        }
        // SAFETY: No architectural borrow spans generated code or native callbacks.
        unsafe {
            thread.context.with(|context| {
                context.state.pc = entry;
                context.state.registers.sp = stack;
                context.state.registers.x[..arguments.len().min(8)]
                    .copy_from_slice(&arguments[..arguments.len().min(8)]);
                context.state.registers.x[30] = traps[0];
            })
        };
        let events = CallEvents {
            process,
            traps,
            reached: AtomicUsize::new(usize::MAX),
        };
        loop {
            if process.halt().is_some() {
                return Err(fault(HostedThreadError::Halted(process.clone())));
            }
            if !current.running() || process.execution_stopping() {
                return Err(fault(HostedThreadError::Terminated));
            }
            if matches!(events.synchronize(), NativeCallbackResult::Stop) {
                continue;
            }
            let memory = process
                .resources
                .memory
                .lease_view(&thread.identity.control);
            let callbacks = NativeKernelCallbacks::new(&events);
            // SAFETY: This synchronous owner retains state, memory and callbacks; no
            // reference to the architectural cell exists during generated execution.
            let exit = unsafe {
                cpu.run_until_interrupt_raw_with_memory_and_system_source(
                    thread.context.as_ptr(),
                    &memory,
                    &*environment.system,
                    &callbacks,
                )
            };
            if callbacks.panicked() {
                process
                    .halt
                    .select(Arc::new(ProcessHalt::NativeThreadPanicked));
                *process.teardown_stopped.lock().unwrap() = true;
                process.execution_stop.store(true, Ordering::Release);
                return Err(fault(HostedThreadError::Halted(process.clone())));
            }
            let stepped = matches!(exit, ExecutionExit::StepComplete { .. });
            match exit {
                ExecutionExit::Event(GuestEvent::Breakpoint {
                    address,
                    immediate: 0x7fff,
                })
                | ExecutionExit::StepComplete {
                    event:
                        Some(GuestEvent::Breakpoint {
                            address,
                            immediate: 0x7fff,
                        }),
                } if traps.contains(&address) => {
                    events.handle_guest_event(GuestEvent::Breakpoint {
                        address,
                        immediate: 0x7fff,
                    });
                    if stepped {
                        process
                            .handle_guest_exit(thread, ExecutionExit::StepComplete { event: None });
                    }
                }
                other if events.reached.load(Ordering::Relaxed) == usize::MAX => {
                    process.handle_guest_exit(thread, other);
                }
                _ => {}
            }
            let index = events.reached.swap(usize::MAX, Ordering::Relaxed);
            if index == usize::MAX {
                continue;
            }
            if process.execution_stopping() || !current.running() || process.halt().is_some() {
                continue;
            }
            // SAFETY: Generated execution has relinquished the bound state.
            let result = unsafe { thread.context.with(|context| context.state.registers.x[0]) };
            if index == 0 {
                // SAFETY: The callback has returned and this native owner restores SP.
                unsafe {
                    thread
                        .context
                        .with(|context| context.state.registers.sp = saved_stack)
                };
                return Ok(result);
            }
            let result = callback(index - 1, result)?;
            // SAFETY: The owner resumes after its trap into the stub's RET instruction.
            unsafe {
                thread.context.with(|context| {
                    context.state.registers.x[0] = result;
                    context.state.pc = traps[index] + 4;
                })
            };
        }
    }
}
