use super::*;
use crate::references::RetirementContext;
use jinnxd_ipc::BufferKind;

/// A fault retains the request's backing, never a resumable transport operation.
pub struct IpcFaultBacking {
    _session: Arc<SessionShared>,
    _request: Arc<Mutex<Request>>,
    _server: IpcThreadContext,
    _client: IpcThreadContext,
}
pub struct IpcFailure {
    pub error: IpcError,
    pub backing: Option<Arc<IpcFaultBacking>>,
}
impl IpcFailure {
    pub fn kernel(error: KernelError) -> Self {
        Self {
            error: error.into(),
            backing: None,
        }
    }
}
impl std::fmt::Debug for IpcFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpcFailure")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}
#[derive(Clone, Copy)]
struct Finish {
    server_error: Option<KernelError>,
    client_result: Result<(), KernelError>,
}
struct Transport {
    shared: Arc<SessionShared>,
    request: Arc<Mutex<Request>>,
    server: IpcThreadContext,
    buffer: CommandBuffer,
    client: IpcThreadContext,
    client_buffer: CommandBuffer,
    reply: bool,
    layout: Vec<u8>,
    output: Vec<u8>,
    receive: Option<ReceiveList>,
}
impl Transport {
    fn new(
        shared: Arc<SessionShared>,
        request: Arc<Mutex<Request>>,
        server: IpcThreadContext,
        buffer: CommandBuffer,
        reply: bool,
    ) -> Self {
        let (client, client_buffer) = {
            let request = request.lock().expect("IPC request lock");
            (request.client.clone(), request.buffer)
        };
        Self {
            shared,
            request,
            server,
            buffer,
            client,
            client_buffer,
            reply,
            layout: Vec::new(),
            output: Vec::new(),
            receive: None,
        }
    }
    fn run(mut self) -> Result<(), IpcFailure> {
        let result = if self.reply {
            self.reply()
        } else {
            self.receive()
        };
        result.map_err(|error| {
            let backing = if matches!(&error, IpcError::Kernel(_)) {
                None
            } else {
                Some(Arc::new(IpcFaultBacking {
                    _session: self.shared,
                    _request: self.request,
                    _server: self.server,
                    _client: self.client,
                }))
            };
            IpcFailure { error, backing }
        })
    }

    fn finish(&self, finish: Finish) -> Result<(), IpcError> {
        if !self.reply {
            remove_active(&self.shared, &self.request);
        }
        finish_request(&self.request, finish.client_result)?;
        finish
            .server_error
            .map_or(Ok(()), |error| Err(error.into()))
    }
    fn cleanup(&self, word1: u32, special: u32, finish: Finish) -> Result<(), IpcError> {
        let (process, buffer) = if self.reply {
            (&self.client.process, self.client_buffer)
        } else {
            (&self.server.process, self.buffer)
        };
        cleanup_handles(process, buffer, word1, special)?;
        self.finish(finish)
    }
    fn cleanup_source_header(
        &self,
        source: &IpcProcessContext,
        buffer: CommandBuffer,
        finish: Finish,
    ) -> Result<(), IpcError> {
        let mut header = [0; 12];
        if source.memory.ipc_read(buffer.address, &mut header).is_ok() {
            self.cleanup(word(&header, 4), word(&header, 8), finish)
        } else {
            self.finish(finish)
        }
    }
    fn receive(&mut self) -> Result<(), IpcError> {
        self.layout = match capture_layout(&self.client.process, self.client_buffer, true) {
            Ok(bytes) => bytes,
            Err(IpcError::Kernel(error)) => {
                let source = self.client.process.clone();
                return self.cleanup_source_header(
                    &source,
                    self.client_buffer,
                    Finish {
                        server_error: Some(error),
                        client_result: Ok(()),
                    },
                );
            }
            Err(error) => return Err(error),
        };
        let message = match Message::decode(&self.layout) {
            Ok(message) => message,
            Err(_) => {
                return self.finish(Finish {
                    server_error: Some(KernelError::InvalidCombination),
                    client_result: Ok(()),
                });
            }
        };
        let header = live_slot::<12>(&self.server.process, self.buffer, 0)?;
        self.receive = match ReceiveList::read(
            &self.server.process,
            [word(&header, 0), word(&header, 4)],
            message_extent(&header).0,
            self.buffer,
        ) {
            Ok(receive) => Some(receive),
            Err(IpcError::Kernel(error)) => {
                return self.finish(Finish {
                    server_error: Some(KernelError::NotFound),
                    client_result: Err(error),
                });
            }
            Err(error) => return Err(error),
        };
        if let Err(error) = self
            .server
            .process
            .memory
            .ipc_write(self.buffer.address, &self.layout[..8])
        {
            return self.finish(Finish {
                server_error: Some(KernelError::NotFound),
                client_result: Err(error),
            });
        }
        if message.move_handles().len() != 0 {
            let (word1, special) = (
                message.header_words()[1],
                message.special_header_word().unwrap_or(0),
            );
            return self.cleanup(
                word1,
                special,
                Finish {
                    server_error: Some(KernelError::InvalidCombination),
                    client_result: Ok(()),
                },
            );
        }
        self.output = self.layout[..message.message_len()].to_vec();
        let handles = transfer_handles(
            &self.client,
            &self.server.process,
            self.client_buffer,
            self.buffer,
            &message,
            &mut self.output,
        )?;
        self.receive_payload(handles)
    }
    #[expect(
        clippy::too_many_lines,
        reason = "one ordered reply protocol preserves partial-transfer cleanup and fault tails"
    )]
    fn reply(&mut self) -> Result<(), IpcError> {
        let client_bytes = match capture_layout(&self.client.process, self.client_buffer, true) {
            Ok(bytes) => bytes,
            Err(IpcError::Kernel(error)) => {
                let source = self.server.process.clone();
                return self.cleanup_source_header(
                    &source,
                    self.buffer,
                    Finish {
                        server_error: Some(error),
                        client_result: Ok(()),
                    },
                );
            }
            Err(error) => return Err(error),
        };
        let client_message = match Message::decode(&client_bytes) {
            Ok(message) => message,
            Err(_) => {
                return self.finish(Finish {
                    server_error: Some(KernelError::InvalidCombination),
                    client_result: Ok(()),
                });
            }
        };
        self.layout = match capture_layout(&self.server.process, self.buffer, false) {
            Ok(bytes) => bytes,
            Err(IpcError::Kernel(error)) => {
                return self.finish(Finish {
                    server_error: None,
                    client_result: Err(error),
                });
            }
            Err(error) => return Err(error),
        };
        let message = match Message::decode(&self.layout) {
            Ok(message) => message,
            Err(_) => {
                return self.finish(Finish {
                    server_error: Some(KernelError::InvalidCombination),
                    client_result: Ok(()),
                });
            }
        };
        let rejected = if message.message_len() as u64 > self.client_buffer.size {
            Some(KernelError::CommandBufferTooSmall)
        } else if [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange]
            .iter()
            .any(|kind| message.buffers(*kind).len() != 0)
        {
            Some(KernelError::InvalidCombination)
        } else {
            None
        };
        if let Some(error) = rejected {
            let (word1, special) = (
                message.header_words()[1],
                message.special_header_word().unwrap_or(0),
            );
            return self.cleanup(
                word1,
                special,
                Finish {
                    server_error: Some(error),
                    client_result: Ok(()),
                },
            );
        }
        self.receive = match ReceiveList::read(
            &self.client.process,
            client_message.header_words(),
            client_message.message_len(),
            self.client_buffer,
        ) {
            Ok(receive) => Some(receive),
            Err(IpcError::Kernel(error)) => {
                return self.finish(Finish {
                    server_error: None,
                    client_result: Err(error),
                });
            }
            Err(error) => return Err(error),
        };
        let copied = self
            .request
            .lock()
            .expect("IPC request lock")
            .mappings
            .iter()
            .try_for_each(MappedBuffer::copy_back);
        if let Err(error) = copied {
            match error {
                IpcError::Kernel(error) => {
                    let (word1, special) = (
                        message.header_words()[1],
                        message.special_header_word().unwrap_or(0),
                    );
                    return self.cleanup(
                        word1,
                        special,
                        Finish {
                            server_error: None,
                            client_result: Err(error),
                        },
                    );
                }
                error => return Err(error),
            }
        }
        self.output = self.layout[..message.message_len()].to_vec();
        if let Err(error) = self
            .client
            .process
            .memory
            .ipc_write(self.client_buffer.address, &self.layout[..8])
        {
            return self.finish(Finish {
                server_error: None,
                client_result: Err(error),
            });
        }
        let handles = transfer_handles(
            &self.server,
            &self.client.process,
            self.buffer,
            self.client_buffer,
            &message,
            &mut self.output,
        )?;
        self.reply_payload(handles)
    }
    fn receive_payload(&mut self, handles: Result<(), KernelError>) -> Result<(), IpcError> {
        let message = Message::decode(&self.layout).expect("captured IPC layout");
        let result = (|| {
            handles?;
            transfer_pointers(
                &self.client.process,
                &self.server.process,
                &message,
                self.receive.as_mut().expect("receive list"),
                &mut self.output,
                (self.client_buffer, self.buffer),
                false,
            )?;
            let mut offset = descriptor_offset(&message) + message.pointers().len() * 8;
            for kind in [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange] {
                let mut count = 0;
                for _ in 0..message.buffers(kind).len() {
                    let bytes = live_slot::<12>(&self.client.process, self.client_buffer, offset)?;
                    let descriptor = jinnxd_ipc::BufferDescriptor::from_words([
                        word(&bytes, 0),
                        word(&bytes, 4),
                        word(&bytes, 8),
                    ]);
                    self.output[offset..offset + 12].copy_from_slice(&bytes);
                    let address = if descriptor.size == 0 {
                        0
                    } else {
                        let mapping = MappedBuffer::new(
                            &self.client.process.memory,
                            &self.server.process.memory,
                            self.server.process.memory.layout(),
                            descriptor,
                            kind,
                        )?;
                        let address = mapping.address();
                        count += 1;
                        if count > 8 {
                            mapping.abandon();
                            return Err(KernelError::OutOfMemory.into());
                        }
                        self.request
                            .lock()
                            .expect("IPC request lock")
                            .mappings
                            .push(mapping);
                        address
                    };
                    put_word(&mut self.output, offset + 4, address as u32);
                    let high = (descriptor.words[2] & 3)
                        | (((descriptor.size >> 32) as u32 & 15) << 24)
                        | ((address >> 34) as u32 & 0x3ffffffc)
                        | ((address >> 4) as u32 & 0xf0000000);
                    put_word(&mut self.output, offset + 8, high);
                    self.server.process.memory.ipc_write(
                        self.buffer.address + offset as u64,
                        &self.output[offset..offset + 12],
                    )?;
                    offset += 12;
                }
            }
            transfer_raw(
                &self.client.process,
                &self.server.process,
                self.client_buffer,
                self.buffer,
                &message,
                false,
            )?;
            Ok(())
        })();
        match result {
            Ok(()) => {}
            Err(IpcError::Kernel(error)) => {
                MappedBuffer::cleanup_all(
                    &mut self.request.lock().expect("IPC request lock").mappings,
                )?;
                let (word1, special) = (
                    message.header_words()[1],
                    message.special_header_word().unwrap_or(0),
                );
                return self.cleanup(
                    word1,
                    special,
                    Finish {
                        server_error: Some(KernelError::NotFound),
                        client_result: Err(error),
                    },
                );
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }
    fn reply_payload(&mut self, handles: Result<(), KernelError>) -> Result<(), IpcError> {
        let message = Message::decode(&self.layout).expect("captured IPC layout");
        let (word1, special) = (
            message.header_words()[1],
            message.special_header_word().unwrap_or(0),
        );
        // A failed handle transfer ends the reply: the client gets the error
        // and keeps none of the handles, and the server's reply succeeds.
        if let Err(error) = handles {
            return self.cleanup(
                word1,
                special,
                Finish {
                    server_error: None,
                    client_result: Err(error),
                },
            );
        }
        match transfer_pointers(
            &self.server.process,
            &self.client.process,
            &message,
            self.receive.as_mut().expect("receive list"),
            &mut self.output,
            (self.buffer, self.client_buffer),
            true,
        ) {
            Ok(_) => {}
            Err(IpcError::Kernel(error)) => {
                return self.cleanup(
                    word1,
                    special,
                    Finish {
                        server_error: None,
                        client_result: Err(error),
                    },
                );
            }
            Err(error) => return Err(error),
        }
        let client_result = match transfer_raw(
            &self.server.process,
            &self.client.process,
            self.buffer,
            self.client_buffer,
            &message,
            true,
        ) {
            Ok(_) => Ok(()),
            Err(IpcError::Kernel(error)) => Err(error),
            Err(error) => return Err(error),
        };
        self.finish(Finish {
            server_error: None,
            client_result,
        })
    }
}

fn release_owner(owner: OwnedObject) -> Result<(), IpcError> {
    let context = match crate::runtime::current::current() {
        Some(caller) => caller.process.owner_retirement_context(),
        None => RetirementContext::native(),
    };
    owner
        .release(&context)
        .map_err(|fault| IpcError::Retirement(Box::new(fault)))
}
fn write_handle(
    destination: &IpcProcessContext,
    buffer: CommandBuffer,
    output: &mut [u8],
    offset: usize,
    handle: u32,
) -> Result<(), IpcError> {
    put_word(output, offset, handle);
    destination
        .memory
        .ipc_write(buffer.address + offset as u64, &output[offset..offset + 4])?;
    Ok(())
}
fn transfer_handles(
    source: &IpcThreadContext,
    destination: &Arc<IpcProcessContext>,
    source_buffer: CommandBuffer,
    buffer: CommandBuffer,
    message: &Message<'_>,
    output: &mut [u8],
) -> Result<Result<(), KernelError>, IpcError> {
    let Some(special) = message.special_header_word() else {
        return Ok(Ok(()));
    };
    destination
        .memory
        .ipc_write(buffer.address + 8, &special.to_le_bytes())?;
    let mut offset = 12;
    if message.pid().is_some() {
        output[offset..offset + 8].copy_from_slice(&source.process.process_id.to_le_bytes());
        destination
            .memory
            .ipc_write(buffer.address + offset as u64, &output[offset..offset + 8])?;
        offset += 8;
    }
    let mut result = Ok(());
    for _ in 0..message.copy_handles().len() {
        let handle = live_handle(source, source_buffer, offset)?;
        // The first failure fails the transfer; later copies are skipped.
        let handle = if result.is_ok() {
            match copy_handle(source, destination, handle) {
                Ok(handle) => handle,
                Err(error) => {
                    result = Err(error);
                    0
                }
            }
        } else {
            0
        };
        write_handle(destination, buffer, output, offset, handle)?;
        offset += 4;
    }
    for _ in 0..message.move_handles().len() {
        let handle = live_handle(source, source_buffer, offset)?;
        let mut new_handle = 0;
        let mut owner = None;
        if handle != 0 {
            if result.is_ok() {
                match source.process.table().and_then(|table| {
                    let object = table
                        .lock()
                        .expect("IPC handle lock")
                        .get(handle)
                        .ok_or(KernelError::InvalidHandle)?;
                    let result = destination
                        .table()
                        .and_then(|target| target.lock().expect("IPC handle lock").insert(object));
                    owner = table.lock().expect("IPC handle lock").remove(handle);
                    result
                }) {
                    Ok(value) => new_handle = value,
                    Err(error) => result = Err(error),
                }
            } else if let Ok(table) = source.process.table() {
                owner = table.lock().expect("IPC handle lock").remove(handle);
            }
        }
        if let Some(owner) = owner {
            release_owner(owner)?;
        }
        write_handle(destination, buffer, output, offset, new_handle)?;
        offset += 4;
    }
    Ok(result)
}
fn cleanup_handles(
    process: &Arc<IpcProcessContext>,
    buffer: CommandBuffer,
    word1: u32,
    special: u32,
) -> Result<(), IpcError> {
    if word1 >> 31 == 0 {
        return Ok(());
    }
    let mut offset = 12;
    if special & 1 != 0 {
        process
            .memory
            .ipc_write_command(buffer.address + offset, &[0; 8])?;
        offset += 8;
    }
    let count = ((special >> 1) & 15) + ((special >> 5) & 15);
    for _ in 0..count {
        let handle = u32::from_le_bytes(live_slot::<4>(process, buffer, offset as usize)?);
        if handle != 0 {
            let owner = process
                .table()
                .ok()
                .and_then(|table| table.lock().expect("IPC handle lock").remove(handle));
            if let Some(owner) = owner {
                release_owner(owner)?;
            }
            process
                .memory
                .ipc_write_command(buffer.address + offset, &[0; 4])?;
        }
        offset += 4;
    }
    Ok(())
}
fn remove_active(shared: &SessionShared, request: &Arc<Mutex<Request>>) {
    shared.wake().with_scheduler(|scheduler| {
        let mut state = shared.state.lock().expect("IPC session lock");
        if state
            .active
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, request))
        {
            state.active.take();
        }
        let pending = !state.requests.is_empty();
        drop(state);
        if pending {
            scheduler.signal_object(shared);
        }
    });
}
pub(super) fn receive(
    shared: Arc<SessionShared>,
    request: Arc<Mutex<Request>>,
    server: IpcThreadContext,
    buffer: CommandBuffer,
) -> Result<(), IpcFailure> {
    Transport::new(shared, request, server, buffer, false).run()
}
pub(super) fn reply(
    shared: Arc<SessionShared>,
    request: Arc<Mutex<Request>>,
    server: IpcThreadContext,
    buffer: CommandBuffer,
) -> Result<(), IpcFailure> {
    Transport::new(shared, request, server, buffer, true).run()
}
