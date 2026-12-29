use crate::{HostedThread, HostedThreadError, KernelError, SvcCall};
use jinnxd_ipc::{CmifAlignment, Message, WireError, sm::ServiceName};

/// SDK SM result failures stay separate from faults in the native caller.
#[derive(Debug)]
pub enum SmClientError {
    Result(u32),
    Host(HostedThreadError),
    Memory(KernelError),
    Wire(WireError),
    MissingMoveHandle,
}

#[derive(Default)]
pub struct SmClient {
    handle: u32,
}
impl SmClient {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn handle(&self) -> u32 {
        self.handle
    }
    pub fn initialize(&mut self, thread: &mut HostedThread) -> Result<(), SmClientError> {
        let context = thread.ipc_context().clone();
        let name_address = context.tls_address + 0xc0;
        loop {
            let mut saved_name = [0; 4];
            context
                .process
                .memory
                .ipc_read(name_address, &mut saved_name)
                .map_err(SmClientError::Memory)?;
            context
                .process
                .memory
                .ipc_write(name_address, b"sm:\0")
                .map_err(SmClientError::Memory)?;
            let reply = thread
                .call(SvcCall::ConnectToNamedPort {
                    name_ptr: name_address,
                })
                .map_err(SmClientError::Host)?;
            // The SDK passes a host string. The typed native SVC uses
            // temporary TLS storage and restores it before another SDK call.
            context
                .process
                .memory
                .ipc_write(name_address, &saved_name)
                .map_err(SmClientError::Memory)?;
            if reply.result as u32 == KernelError::NotFound.result_code() {
                thread
                    .call(SvcCall::SleepThread {
                        timeout: 50_000_000,
                    })
                    .map_err(SmClientError::Host)?;
                continue;
            }
            check_result(reply.result as u32)?;
            self.handle = reply.outputs[0] as u32;
            break;
        }
        self.request(thread, 0, true, &0u64.to_le_bytes())
            .map(|_| ())
    }
    pub fn get_service(
        &mut self,
        thread: &mut HostedThread,
        name: ServiceName,
    ) -> Result<u32, SmClientError> {
        self.request(thread, 1, false, &name.0)?
            .ok_or(SmClientError::MissingMoveHandle)
    }
    pub fn register_service(
        &mut self,
        thread: &mut HostedThread,
        name: ServiceName,
        max_sessions: i32,
        is_light: bool,
    ) -> Result<u32, SmClientError> {
        let mut data = [0; 16];
        data[..8].copy_from_slice(&name.0);
        data[8..12].copy_from_slice(&u32::from(is_light).to_le_bytes());
        data[12..].copy_from_slice(&max_sessions.to_le_bytes());
        self.request(thread, 2, false, &data)?
            .ok_or(SmClientError::MissingMoveHandle)
    }
    pub fn unregister_service(
        &mut self,
        thread: &mut HostedThread,
        name: ServiceName,
    ) -> Result<(), SmClientError> {
        self.request(thread, 3, false, &name.0).map(|_| ())
    }
    pub fn close(&mut self, thread: &mut HostedThread) -> Result<(), SmClientError> {
        if self.handle != 0 {
            // Closing ignores the syscall result; a fault skips
            // clearing the saved handle.
            thread
                .call(SvcCall::CloseHandle {
                    handle: self.handle as i32,
                })
                .map_err(SmClientError::Host)?;
            self.handle = 0;
        }
        Ok(())
    }
    fn request(
        &self,
        thread: &mut HostedThread,
        command: u32,
        send_pid: bool,
        data: &[u8],
    ) -> Result<Option<u32>, SmClientError> {
        let context = thread.ipc_context().clone();
        let mut bytes = [0; 0x100];
        context
            .process
            .memory
            .ipc_read(context.tls_address, &mut bytes)
            .map_err(SmClientError::Memory)?;
        let raw_offset: usize = if send_pid { 20 } else { 8 };
        let cmif_offset = raw_offset.next_multiple_of(16);
        let raw_words = (32 + data.len()).div_ceil(4);
        bytes[..4].copy_from_slice(&4u32.to_le_bytes());
        bytes[4..8]
            .copy_from_slice(&((raw_words as u32) | (u32::from(send_pid) << 31)).to_le_bytes());
        if send_pid {
            bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        }
        // CreateRequest writes these fields and leaves PID and spare raw bytes
        // untouched. Kernel transfer supplies the actual caller PID.
        bytes[cmif_offset..cmif_offset + 4].copy_from_slice(b"SFCI");
        bytes[cmif_offset + 4..cmif_offset + 8].fill(0);
        bytes[cmif_offset + 8..cmif_offset + 12].copy_from_slice(&command.to_le_bytes());
        bytes[cmif_offset + 12..cmif_offset + 16].fill(0);
        bytes[cmif_offset + 16..cmif_offset + 16 + data.len()].copy_from_slice(data);
        context
            .process
            .memory
            .ipc_write(context.tls_address, &bytes[..raw_offset + raw_words * 4])
            .map_err(SmClientError::Memory)?;
        let reply = thread
            .call(SvcCall::SendSyncRequest {
                handle: self.handle as i32,
            })
            .map_err(SmClientError::Host)?;
        check_result(reply.result as u32)?;
        context
            .process
            .memory
            .ipc_read(context.tls_address, &mut bytes)
            .map_err(SmClientError::Memory)?;
        let message = Message::decode(&bytes).map_err(SmClientError::Wire)?;
        let raw = message
            .cmif_data(CmifAlignment::MessageStart)
            .map_err(SmClientError::Wire)?;
        if raw.len() < 16 {
            return Err(SmClientError::Wire(WireError::Truncated {
                offset: 0,
                required: 16,
                available: raw.len(),
            }));
        }
        if &raw[..4] != b"SFCO" {
            return Err(SmClientError::Result(10 | (212 << 9)));
        }
        check_result(u32::from_le_bytes(raw[8..12].try_into().unwrap()))?;
        Ok(message.move_handles().next())
    }
}
fn check_result(result: u32) -> Result<(), SmClientError> {
    if result == 0 {
        Ok(())
    } else {
        Err(SmClientError::Result(result))
    }
}
