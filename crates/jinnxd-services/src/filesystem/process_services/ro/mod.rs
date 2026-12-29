mod mapping;
mod parse;
use super::{NroPatches, finish, native, u64_at};
use crate::receiving_host;
use jinnxd_content::{ExecutableImage, GuestTarget};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{RetainedProcessMemory, WeakProcessMemory};
use mapping::{map_module, permissions, unmap_module};
use parse::{module, registration};
use std::sync::Mutex;

const INVALID_ADDRESS: u32 = 524822;
const INVALID_SIZE: u32 = 525334;
const NOT_LOADED: u32 = 526358;
const INVALID_NRO: u32 = 2070;
const INVALID_NRR: u32 = 3094;
const NOT_REGISTERED: u32 = 526870;
const ALREADY_LOADED: u32 = 1558;
const TOO_MANY_NRO: u32 = 3606;
const INSUFFICIENT_ADDRESS_SPACE: u32 = 1046;
const INVALID_SESSION: u32 = 527382;
const MAX_RECORDS: usize = 64;
const MAX_MAP_RETRIES: usize = 512;
const GUARD_SIZE: u64 = 0x4000;

struct Registration {
    address: u64,
    hashes: Vec<[u8; 32]>,
}
struct Module {
    image: ExecutableImage,
    hash: [u8; 32],
    source: u64,
    size: u64,
    bss_address: u64,
    bss_size: u64,
    mapped: u64,
}
#[derive(Default)]
struct State {
    memory: Option<RetainedProcessMemory>,
    memory_view: Option<WeakProcessMemory>,
    initialized: bool,
    disposed: bool,
    registrations: Vec<Registration>,
    modules: Vec<Module>,
}
impl State {
    fn memory(&self) -> Result<RetainedProcessMemory, ServiceFault> {
        self.memory_view
            .as_ref()
            .and_then(WeakProcessMemory::upgrade)
            .ok_or_else(|| native("runtime loader memory owner was released"))
    }
}
pub(super) struct RuntimeLoader {
    state: Mutex<State>,
    patches: NroPatches,
    target: GuestTarget,
}
impl RuntimeLoader {
    pub(super) fn new(patches: NroPatches, target: GuestTarget) -> Self {
        Self {
            state: Mutex::new(State::default()),
            patches,
            target,
        }
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut state = self.state.lock().unwrap();
        if context.command_id == 4 {
            if state.initialized {
                return Ok(ServiceReply::error(INVALID_SESSION));
            }
            let handle = context
                .message
                .copy_handles()
                .next()
                .ok_or_else(|| native("missing process copy handle"))?;
            let host = receiving_host(context.host)?;
            let memory = host
                .process_from_handle(handle)
                .map(|process| process.resources.memory.clone());
            state.memory_view = memory.as_ref().map(RetainedProcessMemory::downgrade);
            state.initialized = memory.is_some();
            // Invalid handles already succeed here; native destruction faults propagate.
            host.close_handle(handle)?;
            state.memory = memory;
            return Ok(ServiceReply::default());
        }
        if context.command_id == 10 {
            let handle = context
                .message
                .copy_handles()
                .next()
                .ok_or_else(|| native("missing NRR copy handle"))?;
            receiving_host(context.host)?.close_handle(handle)?;
        }
        // Require the owner before reading the request placeholder.
        if !state.initialized {
            return Err(native("runtime loader has no process owner"));
        }
        let _placeholder = u64_at(context, 0)?;
        let address = u64_at(context, 8)?;
        let result = match context.command_id {
            2 | 10 => {
                let size = u64_at(context, 16)?;
                match registration(&state, self.target, address, size)? {
                    Ok(record) => {
                        if state.registrations.len() >= MAX_RECORDS {
                            NOT_LOADED
                        } else {
                            state.registrations.push(record);
                            0
                        }
                    }
                    Err(result) => result,
                }
            }
            3 => {
                if address & 0xfff != 0 {
                    INVALID_ADDRESS
                } else if let Some(index) = state
                    .registrations
                    .iter()
                    .position(|record| record.address == address)
                {
                    state.registrations.remove(index);
                    0
                } else {
                    NOT_LOADED
                }
            }
            0 => {
                let size = u64_at(context, 16)?;
                let bss_address = u64_at(context, 24)?;
                let bss_size = u64_at(context, 32)?;
                let mut mapped = 0;
                let result =
                    match module(&state, address, size, bss_address, bss_size, &self.patches)? {
                        Ok((mut module, memory)) => {
                            let result = map_module(&memory, &module, &mut mapped)?;
                            if result == 0 {
                                let result = permissions(&memory, &module.image, mapped)?;
                                if result == 0 {
                                    module.mapped = mapped;
                                    state.modules.push(module);
                                }
                                result
                            } else {
                                result
                            }
                        }
                        Err(result) => result,
                    };
                return Ok(ServiceReply {
                    result,
                    data: mapped.to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                });
            }
            1 => {
                if address & 0xfff != 0 {
                    INVALID_ADDRESS
                } else if let Some(index) = state
                    .modules
                    .iter()
                    .position(|module| module.mapped == address)
                {
                    let module = state.modules.remove(index);
                    let memory = state.memory()?;
                    unmap_module(&memory, &module)?
                } else {
                    NOT_LOADED
                }
            }
            _ => unreachable!(),
        };
        Ok(ServiceReply::error(result))
    }
    fn dispose(&self) -> Result<(), ServiceFault> {
        let mut state = self.state.lock().unwrap();
        if state.disposed {
            return Ok(());
        }
        state.disposed = true;
        if let Some(memory) = state.memory.clone() {
            for module in &state.modules {
                let _ = unmap_module(&memory, module)?;
            }
        }
        state.modules.clear();
        state.memory = None;
        Ok(())
    }
}
impl Service for RuntimeLoader {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0..=4 | 10)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        let _ = self.dispose();
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.dispose()
    }
}
impl Drop for RuntimeLoader {
    fn drop(&mut self) {
        let _ = self.dispose();
    }
}
