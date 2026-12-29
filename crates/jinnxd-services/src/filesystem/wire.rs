use jinnxd_filesystem::FsError;
use jinnxd_ipc::{BufferRange, RequestContext, ServiceFault, ServiceReply};

pub(super) fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
pub(super) fn fs_error(error: FsError) -> ServiceReply {
    match error {
        FsError::Horizon(result) => ServiceReply::error(result),
        FsError::HostFailure(_) => ServiceReply {
            fault: Some(ServiceFault::Native(Box::new(error))),
            ..ServiceReply::default()
        },
    }
}
pub(super) fn finish(result: Result<ServiceReply, ServiceFault>) -> ServiceReply {
    result.unwrap_or_else(|fault| ServiceReply {
        fault: Some(fault),
        ..ServiceReply::default()
    })
}
pub(super) fn u64_at(context: &RequestContext<'_>, offset: usize) -> Result<u64, ServiceFault> {
    let bytes = context
        .data
        .get(offset..offset + 8)
        .ok_or_else(|| native("truncated filesystem request"))?;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}
pub(super) fn u32_at(context: &RequestContext<'_>, offset: usize) -> Result<u32, ServiceFault> {
    let bytes = context
        .data
        .get(offset..offset + 4)
        .ok_or_else(|| native("truncated filesystem request"))?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}
pub(super) fn memory(
    context: &mut RequestContext<'_>,
    range: BufferRange,
) -> Result<Vec<u8>, ServiceFault> {
    let size = usize::try_from(range.size)
        .ok()
        .filter(|&size| size <= i32::MAX as usize)
        .ok_or_else(|| native("filesystem buffer exceeds host span"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| native("filesystem buffer allocation failed"))?;
    bytes.resize(size, 0);
    context
        .host
        .read(range.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    Ok(bytes)
}
pub(super) fn path(
    context: &mut RequestContext<'_>,
    index: usize,
) -> Result<Vec<u8>, ServiceFault> {
    let range = context
        .message
        .pointers()
        .nth(index)
        .ok_or_else(|| native("missing filesystem path pointer"))?;
    let bytes = memory(
        context,
        BufferRange {
            address: range.address,
            size: u64::from(range.size),
        },
    )?;
    let bytes = bytes
        .get(..0x301)
        .ok_or_else(|| native("truncated filesystem path"))?;
    let length = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    Ok(bytes[..length].to_vec())
}
pub(super) fn output(context: &RequestContext<'_>) -> Result<BufferRange, ServiceFault> {
    context
        .message
        .buffers(jinnxd_ipc::BufferKind::Receive)
        .next()
        .map(|buffer| BufferRange {
            address: buffer.address,
            size: buffer.size,
        })
        .ok_or_else(|| native("missing filesystem receive buffer"))
}
pub(super) fn input(context: &RequestContext<'_>) -> Result<BufferRange, ServiceFault> {
    context
        .message
        .buffers(jinnxd_ipc::BufferKind::Send)
        .next()
        .map(|buffer| BufferRange {
            address: buffer.address,
            size: buffer.size,
        })
        .ok_or_else(|| native("missing filesystem send buffer"))
}

pub(super) fn retry_integrity<T>(
    mut operation: impl FnMut() -> jinnxd_filesystem::Result<T>,
) -> jinnxd_filesystem::Result<T> {
    let result = operation();
    if matches!(&result, Err(FsError::Horizon(code)) if code & 511 == 2 && (4000..5000).contains(&(code >> 9)))
    {
        operation()
    } else {
        result
    }
}

/// The destination keeps service-memory failures distinct from filesystem results.
pub(super) struct ReadOutput {
    region: jinnxd_kernel::service_host::ReceivingWritableRegion,
    fault: std::cell::RefCell<Option<ServiceFault>>,
}
impl ReadOutput {
    pub fn acquire(context: &RequestContext<'_>, range: BufferRange) -> Result<Self, ServiceFault> {
        let size = range.size as i32;
        if size < 0 {
            return Err(native("negative filesystem receive span"));
        }
        Ok(Self {
            region: crate::receiving_host(context.host)?
                .acquire_writable_region(range.address, size as usize)?,
            fault: std::cell::RefCell::new(None),
        })
    }
    pub fn size(&self) -> usize {
        self.region.size()
    }
    fn result(&self, result: Result<(), ServiceFault>) -> std::io::Result<()> {
        result.map_err(|fault| {
            *self.fault.borrow_mut() = Some(fault);
            std::io::Error::other("filesystem receive memory access failed")
        })
    }
    pub fn commit(self) -> Result<(), ServiceFault> {
        self.region.commit()?;
        self.fault.into_inner().map_or(Ok(()), Err)
    }
}
impl jinnxd_filesystem::ReadTarget for ReadOutput {
    fn len(&self) -> usize {
        self.size()
    }
    fn read(&self, offset: usize, bytes: &mut [u8]) -> std::io::Result<()> {
        self.result(self.region.read(offset, bytes))
    }
    fn write(&mut self, offset: usize, bytes: &[u8]) -> std::io::Result<()> {
        let result = self.region.write(offset, bytes);
        self.result(result)
    }
    fn fill(&mut self, offset: usize, length: usize, value: u8) -> std::io::Result<()> {
        let result = self.region.fill(offset, length, value);
        self.result(result)
    }
    fn read_file(
        &mut self,
        offset: usize,
        length: usize,
        file: &mut std::fs::File,
    ) -> std::io::Result<usize> {
        self.region.read_file(offset, length, file)
    }
    fn owned_bytes(&mut self) -> Option<&mut [u8]> {
        self.region.owned_bytes()
    }
}
