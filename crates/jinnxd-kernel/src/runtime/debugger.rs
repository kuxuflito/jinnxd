//! Guest debugger registers require paused scheduling and a halted native context.
use super::*;
use jinnxd_cpu::{dispatch::lifecycle::ProcessArchitecture, guest::GuestState};
use std::collections::VecDeque;
#[derive(Clone, Debug)]
pub struct DebugThreadInfo {
    pub id: ThreadId,
    pub paused: bool,
    pub executing: bool,
    pub name: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugStop {
    pub thread: ThreadId,
    pub signal: u8,
    pub stepped: bool,
}
pub(super) struct DebugState {
    pub(super) stopped: bool,
    stepping: Option<ThreadId>,
    completed_step: Option<ThreadId>,
    notifications: VecDeque<DebugStop>,
}
impl Process {
    /// Fails with `InvalidState` unless the CPU engine translates in debugging
    /// mode (`CpuOptions::debugging`): only that code keeps a parked thread's
    /// context precise.
    pub fn enable_debugger(&self) -> Result<(), ProcessError> {
        if self.cpu_engine().is_some_and(|engine| !engine.debugging()) {
            return Err(KernelError::InvalidState.into());
        }
        self.debugger.lock().unwrap().get_or_insert(DebugState {
            stopped: false,
            stepping: None,
            completed_step: None,
            notifications: VecDeque::new(),
        });
        Ok(())
    }
    pub fn debugger_enabled(&self) -> bool {
        self.debugger.lock().unwrap().is_some()
    }
    pub fn debug_threads(&self) -> Vec<DebugThreadInfo> {
        let slots: Vec<_> = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        slots
            .into_iter()
            .filter(|slot| !slot.identity.termination_requested.load(Ordering::Acquire))
            .map(|slot| {
                let paused = self
                    .scheduler
                    .lock()
                    .unwrap()
                    .thread(slot.identity.id)
                    .is_ok_and(|record| record.pause & crate::PauseReason::Thread as u16 != 0);
                let executing = !slot.identity.scheduling.is_halted();
                DebugThreadInfo {
                    id: slot.identity.id,
                    paused,
                    executing,
                    name: self.debug_thread_name(slot.identity.id),
                }
            })
            .collect()
    }
    fn debug_thread_name(&self, id: ThreadId) -> String {
        let Some(tls) = self.resources.tls.lock().unwrap().threads.get(&id).copied() else {
            return String::new();
        };
        let is32 = self.identity.metadata.architecture() == ProcessArchitecture::Aarch32;
        let pointer = |address: u64| -> Option<u64> {
            let mut bytes = [0; 8];
            self.resources
                .memory
                .read_mapped(address, &mut bytes[..if is32 { 4 } else { 8 }])
                .ok()?;
            Some(u64::from_le_bytes(bytes))
        };
        let read_name = || -> Option<String> {
            let thread_type = pointer(tls.checked_add(if is32 { 0x1fc } else { 0x1f8 })?)?;
            if thread_type == 0 {
                return None;
            }
            let mut version = [0; 2];
            self.resources
                .memory
                .read_mapped(
                    thread_type.checked_add(if is32 { 0x26 } else { 0x46 })?,
                    &mut version,
                )
                .ok()?;
            let offset = match (is32, u16::from_le_bytes(version)) {
                (true, 0 | 0xffff) => 0xe8,
                (true, 1) => 0xe4,
                (false, 0 | 0xffff) => 0x1a8,
                (false, 1) => 0x1a0,
                _ => return None,
            };
            let address = pointer(thread_type.checked_add(offset)?)?;
            if address == 0 {
                return None;
            }
            let mut bytes = Vec::new();
            for offset in 0..0x20 {
                let mut byte = [0];
                self.resources
                    .memory
                    .read_mapped(address.checked_add(offset)?, &mut byte)
                    .ok()?;
                if byte[0] == 0 {
                    break;
                }
                bytes.push(byte[0]);
            }
            Some(String::from_utf8_lossy(&bytes).into_owned())
        };
        read_name().unwrap_or_default()
    }
    /// Suspension prevents admission. The runtime waits for native halt
    /// acknowledgement before reading registers or reporting a stop.
    pub fn debug_stop(&self) -> Result<(), ProcessError> {
        let slots;
        let mut scheduler = self.scheduler.lock().unwrap();
        let mut debug = self.debugger.lock().unwrap();
        debug.as_mut().ok_or(KernelError::InvalidState)?.stopped = true;
        slots = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>();
        for slot in &slots {
            if !slot.identity.termination_requested.load(Ordering::Acquire) {
                scheduler.suspend(slot.identity.id, crate::PauseReason::Thread)?;
                slot.identity.control.request_interrupt();
            }
        }
        Ok(())
    }
    pub fn debug_resume(&self, selected: Option<ThreadId>) -> Result<(), ProcessError> {
        let slots;
        let mut scheduler = self.scheduler.lock().unwrap();
        let mut debug_state = self.debugger.lock().unwrap();
        let debug = debug_state.as_mut().ok_or(KernelError::InvalidState)?;
        if selected.is_none() && !debug.stopped {
            return Ok(());
        }
        debug.stopped = false;
        slots = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>();
        for slot in &slots {
            if (selected.is_none() || selected == Some(slot.identity.id))
                && !slot.identity.termination_requested.load(Ordering::Acquire)
            {
                scheduler.resume(slot.identity.id, crate::PauseReason::Thread)?;
            }
        }
        Ok(())
    }
    pub fn debug_begin_step(&self, id: ThreadId) -> Result<(), ProcessError> {
        let slot = self
            .threads
            .lock()
            .unwrap()
            .get(&id)
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidHandle)?;
        let slots;
        let mut scheduler = self.scheduler.lock().unwrap();
        let record = scheduler.thread(id)?;
        if record.pause & crate::PauseReason::Thread as u16 == 0
            || !slot.identity.scheduling.is_halted()
        {
            return Err(KernelError::InvalidState.into());
        }
        let waiting = record.status == crate::ThreadStatus::Waiting || record.mutex_owner.is_some();
        let mut debug_state = self.debugger.lock().unwrap();
        let debug = debug_state.as_mut().ok_or(KernelError::InvalidState)?;
        if debug.stepping.is_some() {
            return Err(KernelError::InvalidState.into());
        }
        debug.stepping = Some(id);
        debug.completed_step = None;
        debug.stopped = false;
        slot.identity.control.request_step();
        if waiting {
            slots = self
                .threads
                .lock()
                .unwrap()
                .values()
                .filter_map(std::sync::Weak::upgrade)
                .collect::<Vec<_>>();
            for slot in &slots {
                if !slot.identity.termination_requested.load(Ordering::Acquire) {
                    scheduler.resume(slot.identity.id, crate::PauseReason::Thread)?;
                }
            }
        } else {
            scheduler.resume(id, crate::PauseReason::Thread)?;
        }
        Ok(())
    }
    pub fn debug_cancel_step(&self, id: ThreadId) -> Result<(), ProcessError> {
        let slot = self
            .threads
            .lock()
            .unwrap()
            .get(&id)
            .and_then(std::sync::Weak::upgrade);
        if let Some(slot) = slot {
            slot.identity.control.cancel_step();
        }
        if let Some(debug) = self.debugger.lock().unwrap().as_mut() {
            debug.stepping = None;
            debug.completed_step = None;
        }
        self.debug_stop()
    }
    pub fn debug_step_finished(&self, id: ThreadId) -> bool {
        self.debugger
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|debug| debug.completed_step == Some(id))
    }
    pub fn take_debug_stops(&self) -> Vec<DebugStop> {
        self.debugger
            .lock()
            .unwrap()
            .as_mut()
            .map_or(Vec::new(), |debug| debug.notifications.drain(..).collect())
    }
    pub fn debug_thread_state(&self, id: ThreadId) -> Result<GuestState, KernelError> {
        self.debug_update_thread(id, |state| state.clone())
    }
    #[expect(
        unsafe_code,
        reason = "effective pause and halt acknowledgement exclude native context access"
    )]
    pub fn debug_update_thread<T>(
        &self,
        id: ThreadId,
        update: impl FnOnce(&mut GuestState) -> T,
    ) -> Result<T, KernelError> {
        let slot = self
            .threads
            .lock()
            .unwrap()
            .get(&id)
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidHandle)?;
        // Retain the transaction through register access so a concurrent resume
        // cannot revoke the paused native owner's quiescence.
        let scheduler = self.scheduler.lock().unwrap();
        if slot.identity.termination_requested.load(Ordering::Acquire)
            || !scheduler.is_context_available(id)?
        {
            return Err(KernelError::InvalidState);
        }
        if !slot.identity.scheduling.is_halted() {
            return Err(KernelError::InvalidState);
        }
        // SAFETY: Pause and actual native halt were checked above. The
        // retained scheduler transaction excludes every resume/selection.
        let mut state = unsafe {
            slot.thread
                .context
                .with(|context| context.architectural_state())
        };
        // The debugger edits an owned diagnostic view. No reference to the
        // target's live cell crosses this caller-supplied callback.
        let result = update(&mut state);
        // SAFETY: The retained scheduler guard and effective-pause/halt checks exclude native
        // access until this final cell store ends.
        unsafe {
            slot.thread
                .context
                .with(|context| context.set_architectural_state(state))
        };
        // A parked native poll retains allocator homes. Re-entry loads the
        // edited architectural state instead of continuing with those homes.
        slot.identity.control.request_host_return();
        Ok(result)
    }
    pub fn debug_read_memory(
        &self,
        address: u64,
        bytes: &mut [u8],
    ) -> Result<(), GuestMemoryError> {
        // The debugger uses mapped CPU memory regardless of guest page
        // permissions, including instruction pages that need breakpoint writes.
        self.resources.memory.read_mapped(address, bytes)
    }
    pub fn debug_write_memory(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.resources.memory.write_mapped(address, bytes)?;
        let cpu = self.cpu_owner.lock().unwrap().engine.clone();
        if let Some(cpu) = cpu {
            cpu.invalidate(address, bytes.len() as u64);
        }
        Ok(())
    }
    pub(super) fn debug_execution_stopped(
        &self,
        thread: ThreadId,
        stepped: bool,
    ) -> Result<(), ProcessError> {
        let slots;
        let mut scheduler = self.scheduler.lock().unwrap();
        let mut debug_state = self.debugger.lock().unwrap();
        let debug = debug_state.as_mut().ok_or(KernelError::InvalidState)?;
        debug.stopped = true;
        debug.stepping = None;
        if stepped {
            debug.completed_step = Some(thread);
        }
        // Publish before the scheduler release can park this native thread.
        // The same transaction serializes suspension with debugger resume.
        if debug.notifications.is_empty() {
            debug.notifications.push_back(DebugStop {
                thread,
                signal: 5,
                stepped,
            });
        }
        slots = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>();
        for slot in &slots {
            if !slot.identity.termination_requested.load(Ordering::Acquire) {
                scheduler.suspend(slot.identity.id, crate::PauseReason::Thread)?;
                slot.identity.control.request_interrupt();
            }
        }
        drop(debug_state);
        drop(scheduler);
        Ok(())
    }
    pub(super) fn debugger_step_matches(&self, id: ThreadId) -> bool {
        self.debugger
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|debug| debug.stepping == Some(id))
    }
}
