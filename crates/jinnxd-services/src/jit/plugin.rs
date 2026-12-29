use super::{
    Error, MAX_PLUGIN_SIZE, invalid,
    memory::{Allocation, release, space},
    native,
};
use jinnxd_content::{SegmentKind, nro_module::NroModule};
use jinnxd_kernel::{
    KernelReference, PageState, Permission, RetainedProcessMemory, TransferMemory,
    service_host::HostedServer,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(super) struct Plugin {
    module: NroModule,
    allocation: Allocation,
    scratch: Allocation,
    work: Option<Arc<TransferMemory>>,
    reference: Option<KernelReference>,
    work_address: u64,
    pub(super) ready: bool,
}
fn word(data: &[u8], at: usize) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(
        data.get(at..at + 4)
            .ok_or_else(invalid)?
            .try_into()
            .unwrap(),
    ))
}
pub(super) fn authorize(nrr: &[u8], nro: &[u8], program_id: u64) -> Result<(), Error> {
    if nrr.len() < 0x350
        || nrr.len() & 0xfff != 0
        || &nrr[..4] != b"NRR0"
        || word(nrr, 0x338)? as usize != nrr.len()
        || nrr[0x33c] != 1
        || u64::from_le_bytes(nrr[0x330..0x338].try_into().unwrap()) != program_id
    {
        return Err(Error::Result(super::INVALID_NRR));
    }
    let offset = word(nrr, 0x340)? as usize;
    let size = (word(nrr, 0x344)? as usize)
        .checked_mul(32)
        .ok_or(Error::Result(super::INVALID_NRR))?;
    if offset < 0x350 {
        return Err(Error::Result(super::INVALID_NRR));
    }
    let hashes = nrr
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or(Error::Result(super::INVALID_NRR))?,
        )
        .ok_or(Error::Result(super::INVALID_NRR))?;
    let digest = Sha256::digest(nro);
    if !hashes
        .chunks_exact(32)
        .any(|hash| hash == digest.as_slice())
    {
        return Err(Error::Result(super::INVALID_NRR));
    }
    Ok(())
}
impl Plugin {
    pub(super) fn load(
        memory: &RetainedProcessMemory,
        bytes: &[u8],
        work: Option<Arc<TransferMemory>>,
    ) -> Result<Self, Error> {
        let module = NroModule::parse(bytes, MAX_PLUGIN_SIZE as u32)
            .map_err(|_| Error::Result(super::INVALID_NRO))?;
        let allocation = Allocation::new(memory, u64::from(module.image().bss_range().end))?;
        let preparation = (|| {
            allocation.clear(memory)?;
            memory
                .write_mapped(allocation.address, module.image().program())
                .map_err(native)?;
            for (address, value) in module.relocations(allocation.address) {
                memory
                    .write_mapped(address, &value.to_le_bytes())
                    .map_err(native)?;
            }
            for (kind, permission) in [
                (SegmentKind::Text, Permission::ReadExecute),
                (SegmentKind::Ro, Permission::Read),
            ] {
                let segment = module.image().segment(kind);
                if !segment.data.is_empty() {
                    memory
                        .set_process_memory_permission(
                            allocation.address + u64::from(segment.memory_offset),
                            segment.data.len() as u64,
                            permission,
                        )
                        .map_err(native)?;
                }
            }
            let scratch = Allocation::new(memory, 0x2000)?;
            let setup = (|| {
                scratch.clear(memory)?;
                let instructions = [0xd42fffe0u32, 0xd65f03c0, 0xd42fffe0, 0xd65f03c0];
                for (index, instruction) in instructions.into_iter().enumerate() {
                    memory
                        .write_mapped(
                            scratch.address + index as u64 * 4,
                            &instruction.to_le_bytes(),
                        )
                        .map_err(native)?;
                }
                memory
                    .set_process_memory_permission(scratch.address, 0x1000, Permission::ReadExecute)
                    .map_err(native)?;
                work.as_ref().map_or(Ok(0), |work| {
                    space(memory, work.size(), PageState::TransferMemoryIsolated)
                })
            })();
            match setup {
                Ok(address) => Ok((scratch, address)),
                Err(error) => {
                    scratch.free(memory)?;
                    Err(error)
                }
            }
        })();
        let (scratch, work_address) = match preparation {
            Ok(value) => value,
            Err(error) => {
                allocation.free(memory)?;
                return Err(error);
            }
        };
        let reference = work
            .as_ref()
            .map(|work| KernelReference::retain(work.clone()));
        Ok(Self {
            module,
            allocation,
            scratch,
            work,
            reference,
            work_address,
            ready: false,
        })
    }
    pub(super) fn data(&self) -> u64 {
        self.scratch.address + 0x1000
    }
    pub(super) fn map_work(&self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        if let Some(work) = &self.work {
            work.map(memory, self.work_address, work.size(), Permission::None)
                .map_err(native)?;
        }
        Ok(())
    }
    pub(super) fn unmap_work(&self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        if let Some(work) = &self.work {
            work.unmap(memory, self.work_address, work.size())
                .map_err(native)?;
        }
        Ok(())
    }
    pub(super) fn call(
        &self,
        server: &HostedServer,
        memory: &RetainedProcessMemory,
        name: &str,
        arguments: &[u64],
    ) -> Result<u64, Error> {
        let entry = self
            .module
            .symbol(name)
            .ok_or(Error::Result(super::SYMBOL_NOT_FOUND))?
            + self.allocation.address;
        server
            .call_guest(
                entry,
                arguments,
                &[self.scratch.address, self.scratch.address + 8],
                &mut |_, address| {
                    let mut name = Vec::new();
                    for offset in 0..256 {
                        let mut byte = [0];
                        memory
                            .read_mapped(
                                address
                                    .checked_add(offset)
                                    .ok_or_else(super::startup_fault)?,
                                &mut byte,
                            )
                            .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))?;
                        if byte[0] == 0 {
                            let name = std::str::from_utf8(&name).map_err(|error| {
                                jinnxd_ipc::ServiceFault::Native(Box::new(error))
                            })?;
                            return Ok(self
                                .module
                                .symbol(name)
                                .map_or(0, |offset| self.allocation.address + offset));
                        }
                        name.push(byte[0]);
                    }
                    Err(super::startup_fault())
                },
            )
            .map_err(Error::Fault)
    }
    pub(super) fn configure(
        &self,
        server: &HostedServer,
        memory: &RetainedProcessMemory,
    ) -> Result<(), Error> {
        if self.call(server, memory, "nnjitpluginGetVersion", &[])? as u32 > 1 {
            return Err(Error::Result(super::UNSUPPORTED_VERSION));
        }
        if self
            .module
            .symbol("nnjitpluginResolveBasicSymbols")
            .is_some()
        {
            self.call(
                server,
                memory,
                "nnjitpluginResolveBasicSymbols",
                &[self.scratch.address + 8],
            )?;
        }
        if self.module.symbol("nnjitpluginSetupDiagnostics").is_some() {
            memory
                .write_mapped(self.data(), &(self.scratch.address + 8).to_le_bytes())
                .map_err(native)?;
            self.call(
                server,
                memory,
                "nnjitpluginSetupDiagnostics",
                &[1, self.data()],
            )?;
        }
        self.call(server, memory, "nnjitpluginConfigure", &[0])?;
        for name in ["nnjitpluginControl", "nnjitpluginGenerateCode"] {
            self.module
                .symbol(name)
                .ok_or(Error::Result(super::SYMBOL_NOT_FOUND))?;
        }
        Ok(())
    }
    pub(super) fn clear_work(&self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        self.map_work(memory)?;
        let result = self
            .work
            .as_ref()
            .map_or(Ok(()), |work| work.pages().fill(0).map_err(native));
        self.unmap_work(memory)?;
        result
    }
    pub(super) fn configuration(
        &self,
        memory: &RetainedProcessMemory,
        code: [u64; 4],
        writable: [u64; 2],
    ) -> Result<(), Error> {
        let values = [
            code[0],
            code[1],
            code[2],
            code[3],
            self.work_address,
            self.work.as_ref().map_or(0, |work| work.size()),
            writable[0],
            writable[1],
        ];
        for (index, value) in values.into_iter().enumerate() {
            memory
                .write_mapped(self.data() + index as u64 * 8, &value.to_le_bytes())
                .map_err(native)?;
        }
        memory
            .write_mapped(self.data() + 0x40, &[0; 0x70])
            .map_err(native)
    }
    pub(super) fn dispose(&mut self, memory: &RetainedProcessMemory) -> Result<(), Error> {
        self.scratch.free(memory)?;
        self.allocation.free(memory)?;
        if let Some(reference) = self.reference.take() {
            release(reference)?;
        }
        Ok(())
    }
}
