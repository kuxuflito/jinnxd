use super::wire::fault;
use jinnxd_ipc::{ServiceFault, ServiceHost};
use jinnxd_kernel::service_host::ReceivingWritableRegion;

/// NV payload access without references to concurrently writable guest bytes.
/// Owned bytes are used for retained fallback storage and local command headers.
pub struct IoctlBuffer<'a> {
    storage: Storage<'a>,
}
enum Storage<'a> {
    Direct(ReceivingWritableRegion),
    Owned(&'a mut [u8]),
}
impl<'a> IoctlBuffer<'a> {
    pub fn from_bytes(bytes: &'a mut [u8]) -> Self {
        Self {
            storage: Storage::Owned(bytes),
        }
    }
    pub(super) fn acquire(
        host: &mut dyn ServiceHost,
        address: u64,
        size: usize,
        scratch: &'a mut Vec<u8>,
    ) -> Result<Self, ServiceFault> {
        if let Some(region) =
            crate::receiving_host(host)?.try_acquire_writable_region(address, size)
        {
            return Ok(Self {
                storage: Storage::Direct(region),
            });
        }
        let mut buffer = Self::retained(scratch, size)?;
        if let Storage::Owned(bytes) = &mut buffer.storage {
            host.read(address, bytes).map_err(ServiceFault::Host)?;
        }
        Ok(buffer)
    }
    pub(super) fn retained(scratch: &'a mut Vec<u8>, size: usize) -> Result<Self, ServiceFault> {
        if scratch.len() < size {
            scratch
                .try_reserve_exact(size - scratch.len())
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            scratch.resize(size, 0);
        }
        Ok(Self::from_bytes(&mut scratch[..size]))
    }
    pub fn len(&self) -> usize {
        match &self.storage {
            Storage::Direct(region) => region.size(),
            Storage::Owned(bytes) => bytes.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        match &self.storage {
            Storage::Direct(region) => region.read(offset, output),
            Storage::Owned(bytes) => read_bytes(bytes, offset, output),
        }
    }
    pub fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
        match &mut self.storage {
            Storage::Direct(region) => region.write(offset, input),
            Storage::Owned(bytes) => write_bytes(bytes, offset, input),
        }
    }
    pub(super) fn copy_from(
        &mut self,
        offset: usize,
        source: &IoctlBuffer<'_>,
        source_offset: usize,
        size: usize,
    ) -> Result<(), ServiceFault> {
        let end = offset
            .checked_add(size)
            .filter(|end| *end <= self.len())
            .ok_or_else(|| fault("truncated NV argument"))?;
        let source_end = source_offset
            .checked_add(size)
            .filter(|end| *end <= source.len())
            .ok_or_else(|| fault("truncated NV argument"))?;
        match (&mut self.storage, &source.storage) {
            (Storage::Direct(destination), Storage::Direct(source)) => {
                destination.copy_from(offset, source, source_offset, size)
            }
            (Storage::Direct(destination), Storage::Owned(source)) => {
                destination.write(offset, &source[source_offset..source_end])
            }
            (Storage::Owned(destination), Storage::Direct(source)) => {
                source.read(source_offset, &mut destination[offset..end])
            }
            (Storage::Owned(destination), Storage::Owned(source)) => {
                destination[offset..end].copy_from_slice(&source[source_offset..source_end]);
                Ok(())
            }
        }
    }
    pub(super) fn copy_to(
        &self,
        address: u64,
        output: &mut dyn ServiceHost,
    ) -> Result<(), ServiceFault> {
        match &self.storage {
            Storage::Direct(region) => crate::receiving_host(output)?.write_region(address, region),
            Storage::Owned(bytes) => output.write(address, bytes).map_err(ServiceFault::Host),
        }
    }
}
pub(super) trait Bytes {
    fn len(&self) -> usize;
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault>;
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault>;
}
fn read_bytes(bytes: &[u8], offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
    let end = offset
        .checked_add(output.len())
        .ok_or_else(|| fault("truncated NV argument"))?;
    output.copy_from_slice(
        bytes
            .get(offset..end)
            .ok_or_else(|| fault("truncated NV argument"))?,
    );
    Ok(())
}
fn write_bytes(bytes: &mut [u8], offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
    let end = offset
        .checked_add(input.len())
        .ok_or_else(|| fault("truncated NV argument"))?;
    bytes
        .get_mut(offset..end)
        .ok_or_else(|| fault("truncated NV argument"))?
        .copy_from_slice(input);
    Ok(())
}
impl Bytes for [u8] {
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        read_bytes(self, offset, output)
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
        write_bytes(self, offset, input)
    }
}
impl<const N: usize> Bytes for [u8; N] {
    fn len(&self) -> usize {
        N
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        read_bytes(self, offset, output)
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
        write_bytes(self, offset, input)
    }
}
impl Bytes for IoctlBuffer<'_> {
    fn len(&self) -> usize {
        self.len()
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        self.read(offset, output)
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
        self.write(offset, input)
    }
}
