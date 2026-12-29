use super::{
    Error, MAX_PLUGIN_SIZE, finish, invalid,
    memory::{release, space},
    native,
    plugin::{Plugin, authorize},
};
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::{
    CodeMemory, KernelReference, PageState, Permission, ProcessIdentity, RetainedProcessMemory,
};
use std::sync::{Arc, Mutex};

pub(super) struct Root {
    memory: RetainedProcessMemory,
}
impl Root {
    pub(super) fn new(memory: RetainedProcessMemory) -> Self {
        Self { memory }
    }
    fn create(&self, c: &RequestContext<'_>) -> Result<ServiceReply, Error> {
        let handles: Vec<_> = c.message.copy_handles().collect();
        if handles.len() != 3 {
            return Err(invalid());
        }
        let server = crate::receiving_host(c.host)?;
        let Some(process) = server.process_from_handle(handles[0]) else {
            for handle in handles {
                server.close_handle(handle)?;
            }
            return Err(invalid());
        };
        let mut state = EnvironmentState {
            process: process.clone(),
            reference: Some(KernelReference::retain(process)),
            code: [None, None],
            plugin: None,
        };
        let creation = (|| {
            for (index, permission) in [Permission::ReadExecute, Permission::Read]
                .into_iter()
                .enumerate()
            {
                let size = number(c, index * 8)?;
                if size == 0 {
                    continue;
                }
                let object = server
                    .code_memory_from_handle(handles[index + 1])
                    .ok_or_else(invalid)?;
                if object.size() != size
                    || !object
                        .owner()
                        .same_memory_owner(&state.process.resources.memory)
                {
                    return Err(invalid());
                }
                let address = space(object.owner(), size, PageState::CodeReadOnly)?;
                object
                    .map_to_owner(address, size, permission)
                    .map_err(native)?;
                let reference = Some(KernelReference::retain(object.clone()));
                state.code[index] = Some(Code {
                    object,
                    reference,
                    address,
                    writable: None,
                });
            }
            Ok(())
        })();
        for handle in handles {
            server.close_handle(handle)?;
        }
        if let Err(error) = creation {
            state.dispose(&self.memory)?;
            return Err(error);
        }
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(Environment {
                memory: self.memory.clone(),
                state: Mutex::new(Some(state)),
            }))],
            ..Default::default()
        })
    }
}
impl Service for Root {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then_some(CommandSpec {
            input_size: Some(16),
            copy_handles: 3,
            output_objects: 1,
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.create(c))
    }
}
struct Code {
    object: Arc<CodeMemory>,
    reference: Option<KernelReference>,
    address: u64,
    writable: Option<u64>,
}
impl Code {
    fn map(&mut self, memory: &RetainedProcessMemory) -> Result<u64, Error> {
        let address = space(memory, self.object.size(), PageState::CodeWritable)?;
        self.object
            .map(memory, address, self.object.size(), Permission::ReadWrite)
            .map_err(native)?;
        self.writable = Some(address);
        Ok(address)
    }
    fn unmap(&mut self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        if let Some(address) = self.writable {
            self.object
                .unmap(memory, address, self.object.size())
                .map_err(native)?;
            self.writable = None;
        }
        Ok(())
    }
    fn dispose(&mut self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        self.unmap(memory)?;
        if self.reference.is_some() {
            self.object
                .unmap_from_owner(self.address, self.object.size())
                .map_err(native)?;
            release(self.reference.take().unwrap())?;
        }
        Ok(())
    }
}
struct EnvironmentState {
    process: Arc<ProcessIdentity>,
    reference: Option<KernelReference>,
    code: [Option<Code>; 2],
    plugin: Option<Plugin>,
}
impl EnvironmentState {
    fn configuration(&self) -> [u64; 4] {
        let mut result = [0; 4];
        for (index, code) in self.code.iter().enumerate() {
            if let Some(code) = code {
                result[index * 2] = code.address;
                result[index * 2 + 1] = code.object.size();
            }
        }
        result
    }
    fn dispose(&mut self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        if let Some(plugin) = &mut self.plugin {
            plugin.dispose(memory)?;
        }
        self.plugin = None;
        for code in self.code.iter_mut().flatten() {
            code.dispose(memory)?;
        }
        if let Some(reference) = self.reference.take() {
            release(reference)?;
        }
        Ok(())
    }
}
struct Environment {
    memory: RetainedProcessMemory,
    state: Mutex<Option<EnvironmentState>>,
}
fn number(c: &RequestContext<'_>, at: usize) -> Result<u64, Error> {
    Ok(u64::from_le_bytes(
        c.data
            .get(at..at + 8)
            .ok_or_else(invalid)?
            .try_into()
            .unwrap(),
    ))
}
fn input(c: &mut RequestContext<'_>, index: usize) -> Result<Vec<u8>, Error> {
    let buffer = c.input_buffer(index);
    let size = usize::try_from(buffer.size).map_err(native)?;
    if size > MAX_PLUGIN_SIZE {
        return Err(invalid());
    }
    let mut bytes = vec![0; size];
    c.host
        .read(buffer.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    Ok(bytes)
}
impl Environment {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        let mut guard = self.state.lock().unwrap();
        let state = guard.as_mut().ok_or_else(invalid)?;
        match c.command_id {
            1000 => self.load(state, c),
            1001 => {
                let configuration = state.configuration();
                let mut data = configuration[0].to_le_bytes().to_vec();
                data.extend(configuration[2].to_le_bytes());
                Ok(ServiceReply {
                    data,
                    ..Default::default()
                })
            }
            1 => self.control(state, c),
            0 => self.generate(state, c),
            _ => unreachable!(),
        }
    }
    fn load(
        &self,
        state: &mut EnvironmentState,
        c: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, Error> {
        let handle = c.message.copy_handles().next().ok_or_else(invalid)?;
        let loaded = state.plugin.is_some();
        let result = self.prepare_plugin(state, c, handle);
        crate::receiving_host(c.host)?.close_handle(handle)?;
        if !loaded
            && matches!(result, Err(Error::Result(_)))
            && let Some(plugin) = &mut state.plugin
        {
            plugin.clear_work(&self.memory)?;
            plugin.dispose(&self.memory)?;
            state.plugin = None;
        }
        result
    }
    fn prepare_plugin(
        &self,
        state: &mut EnvironmentState,
        c: &mut RequestContext<'_>,
        handle: u32,
    ) -> Result<ServiceReply, Error> {
        if state.plugin.is_some() {
            return Err(Error::Result(super::INVALID_STATE));
        }
        let size = number(c, 0)?;
        let work = if size == 0 {
            None
        } else {
            let work = crate::receiving_host(c.host)?
                .transfer_memory_from_handle(handle)
                .ok_or_else(invalid)?;
            if size != work.size() || work.permission() != Permission::None {
                return Err(invalid());
            }
            let address = space(&self.memory, size, PageState::TransferMemoryIsolated)?;
            work.map(&self.memory, address, size, Permission::None)
                .map_err(native)?;
            let clear = work.pages().fill(0).map_err(native);
            work.unmap(&self.memory, address, size).map_err(native)?;
            clear?;
            Some(work)
        };
        let nrr = input(c, 0)?;
        let nro = input(c, 1)?;
        authorize(&nrr, &nro, state.process.metadata.program_id)?;
        state.plugin = Some(Plugin::load(&self.memory, &nro, work)?);
        let configuration = state.configuration();
        let plugin = state.plugin.as_mut().unwrap();
        let server = crate::receiving_host(c.host)?;
        plugin.configure(server, &self.memory)?;
        plugin.map_work(&self.memory)?;
        let prepared = (|| {
            plugin.configuration(&self.memory, configuration, [0; 2])?;
            plugin.call(
                server,
                &self.memory,
                "nnjitpluginOnPrepared",
                &[plugin.data()],
            )?;
            Ok(ServiceReply::default())
        })();
        plugin.unmap_work(&self.memory)?;
        if prepared.is_ok() {
            plugin.ready = true;
        }
        prepared
    }
    fn control(
        &self,
        state: &EnvironmentState,
        c: &RequestContext<'_>,
    ) -> Result<ServiceReply, Error> {
        let plugin = state
            .plugin
            .as_ref()
            .filter(|plugin| plugin.ready)
            .ok_or_else(invalid)?;
        let server = crate::receiving_host(c.host)?;
        plugin.map_work(&self.memory)?;
        let result = (|| {
            plugin.configuration(&self.memory, state.configuration(), [0; 2])?;
            let input = c.input_buffer(0);
            let output = c.output_buffer(0);
            let value = plugin.call(
                server,
                &self.memory,
                "nnjitpluginControl",
                &[
                    plugin.data() + 0x40,
                    plugin.data(),
                    number(c, 0)?,
                    input.address,
                    input.size,
                    output.address,
                    output.size,
                ],
            )?;
            if value as u32 != 0 {
                return Err(Error::Result(super::CONTROL_FAILED));
            }
            let mut data = vec![0; 4];
            self.memory
                .read_mapped(plugin.data() + 0x40, &mut data)
                .map_err(native)?;
            Ok(ServiceReply {
                data,
                ..Default::default()
            })
        })();
        plugin.unmap_work(&self.memory)?;
        result
    }
    fn generate(
        &self,
        state: &mut EnvironmentState,
        c: &RequestContext<'_>,
    ) -> Result<ServiceReply, Error> {
        let configuration = state.configuration();
        let plugin = state
            .plugin
            .as_ref()
            .filter(|plugin| plugin.ready)
            .ok_or_else(invalid)?;
        let server = crate::receiving_host(c.host)?;
        let length = c.u32(0).map_err(ServiceFault::Host)?;
        let ranges = [
            [number(c, 16)?, number(c, 24)?],
            [number(c, 32)?, number(c, 40)?],
        ];
        for (index, range) in ranges.iter().enumerate() {
            validate(*range, configuration[index * 2 + 1])?;
        }
        plugin.map_work(&self.memory)?;
        let result = (|| {
            let mut writable = [0; 2];
            for (index, code) in state.code.iter_mut().enumerate() {
                if let Some(code) = code {
                    writable[index] = code.map(&self.memory)?;
                }
            }
            plugin.configuration(&self.memory, configuration, writable)?;
            let base = plugin.data();
            for (index, range) in ranges.iter().enumerate() {
                write_words(
                    &self.memory,
                    base + 0x50 + index as u64 * 16,
                    &[range[0], 0],
                )?;
                write_words(&self.memory, base + 0x70 + index as u64 * 16, range)?;
            }
            self.memory
                .write_mapped(base + 0x90, c.data.get(48..80).ok_or_else(invalid)?)
                .map_err(native)?;
            let input = c.input_buffer(0);
            let output = c.output_buffer(0);
            let value = plugin.call(
                server,
                &self.memory,
                "nnjitpluginGenerateCode",
                &[
                    base + 0x40,
                    base + 0x50,
                    base + 0x60,
                    base,
                    number(c, 8)?,
                    input.address,
                    input.size,
                    base + 0x70,
                    base + 0x80,
                    base + 0x90,
                    u64::from(length),
                    output.address,
                    output.size,
                ],
            )?;
            let mut data = vec![0; 40];
            self.memory
                .read_mapped(base + 0x40, &mut data[..4])
                .map_err(native)?;
            self.memory
                .read_mapped(base + 0x50, &mut data[8..])
                .map_err(native)?;
            let generated: [[u64; 2]; 2] = std::array::from_fn(|index| {
                let offset = 8 + index * 16;
                [
                    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
                    u64::from_le_bytes(data[offset + 8..offset + 16].try_into().unwrap()),
                ]
            });
            let range_errors = [super::INVALID_RX_RANGE, super::INVALID_RO_RANGE];
            for (index, (range, error)) in generated.into_iter().zip(range_errors).enumerate() {
                validate(range, configuration[index * 2 + 1]).map_err(|_| Error::Result(error))?;
            }
            for ((range, original), error) in generated.into_iter().zip(ranges).zip(range_errors) {
                if range[0] < original[0]
                    || range[0] - original[0] > original[1]
                    || range[1] > original[1] - (range[0] - original[0])
                {
                    return Err(Error::Result(error));
                }
            }
            if value as u32 != 0 {
                return Err(Error::Result(super::GENERATE_FAILED));
            }
            Ok((
                ServiceReply {
                    data,
                    ..Default::default()
                },
                generated,
            ))
        })();
        for code in state.code.iter_mut().flatten() {
            code.unmap(&self.memory)?;
        }
        plugin.unmap_work(&self.memory)?;
        let (reply, generated) = result?;
        for (code, range) in state.code.iter().zip(generated) {
            if let Some(code) = code {
                code.object
                    .publish_owner_code(range[0], range[1])
                    .map_err(|error| ServiceFault::Host(error.result_code()))?;
            }
        }
        Ok(reply)
    }
    fn dispose(&self) -> Result<(), Error> {
        let mut state = self.state.lock().unwrap();
        if let Some(state) = state.as_mut() {
            state.dispose(&self.memory)?;
        }
        *state = None;
        Ok(())
    }
}
fn validate(range: [u64; 2], size: u64) -> Result<(), Error> {
    if (range[0] | range[1]) & 3 != 0 || range[0].checked_add(range[1]).is_none_or(|end| end > size)
    {
        Err(invalid())
    } else {
        Ok(())
    }
}
fn write_words(memory: &RetainedProcessMemory, address: u64, words: &[u64]) -> Result<(), Error> {
    for (index, value) in words.iter().enumerate() {
        memory
            .write_mapped(address + index as u64 * 8, &value.to_le_bytes())
            .map_err(native)?;
    }
    Ok(())
}
impl Service for Environment {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        let (size, handles, buffers) = match id {
            0 => (80, 0, &[true, false][..]),
            1 => (8, 0, &[true, false][..]),
            1000 => (8, 1, &[true, true][..]),
            1001 => (0, 0, &[][..]),
            _ => return None,
        };
        Some(CommandSpec {
            input_size: Some(size),
            copy_handles: handles,
            buffers: buffers
                .iter()
                .map(|input| BufferArgument {
                    input: *input,
                    transport: BufferTransport::MapAlias { mode: 0 },
                })
                .collect(),
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.dispose().map_err(retirement_fault)
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.dispose().map_err(retirement_fault)
    }
}

fn retirement_fault(error: Error) -> ServiceFault {
    match error {
        Error::Fault(fault) => fault,
        Error::Result(code) => ServiceFault::Host(code),
    }
}
