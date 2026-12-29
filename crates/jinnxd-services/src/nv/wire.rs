use super::buffer::Bytes;
use jinnxd_ipc::{ServiceFault, ServiceReply};
pub(super) fn fault(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
pub(super) fn u32_at(bytes: &(impl Bytes + ?Sized), offset: usize) -> Result<u32, ServiceFault> {
    let mut value = [0; 4];
    bytes.read(offset, &mut value)?;
    Ok(u32::from_le_bytes(value))
}
pub(super) fn u64_at(bytes: &(impl Bytes + ?Sized), offset: usize) -> Result<u64, ServiceFault> {
    let mut value = [0; 8];
    bytes.read(offset, &mut value)?;
    Ok(u64::from_le_bytes(value))
}
pub(super) fn put32(
    bytes: &mut (impl Bytes + ?Sized),
    offset: usize,
    value: u32,
) -> Result<(), ServiceFault> {
    bytes.write(offset, &value.to_le_bytes())
}
pub(super) fn put64(
    bytes: &mut (impl Bytes + ?Sized),
    offset: usize,
    value: u64,
) -> Result<(), ServiceFault> {
    bytes.write(offset, &value.to_le_bytes())
}
pub(super) fn reply(result: u32) -> ServiceReply {
    ServiceReply {
        data: result.to_le_bytes().to_vec(),
        ..ServiceReply::default()
    }
}
#[derive(Clone, Copy)]
pub(super) struct Ioctl(pub u32);
impl Ioctl {
    pub fn number(self) -> u8 {
        self.0 as u8
    }
    pub fn magic(self) -> u8 {
        (self.0 >> 8) as u8
    }
    pub fn size(self) -> usize {
        ((self.0 >> 16) & 0x3fff) as usize
    }
    pub fn read(self) -> bool {
        self.0 & (1 << 30) != 0
    }
    pub fn write(self) -> bool {
        self.0 & (1 << 31) != 0
    }
}

pub(super) fn require_size(bytes: &(impl Bytes + ?Sized), size: usize) -> Result<(), ServiceFault> {
    if bytes.len() < size {
        Err(fault("truncated NV argument"))
    } else {
        Ok(())
    }
}
/// Address allocator Debug traces, `"<caller>: <message>"`. The
/// message is only formatted when the Debug level is enabled.
macro_rules! allocator_trace {
    ($caller:literal, $($arg:tt)+) => {
        log::debug!(target: "ServiceNv", "{}: {}", $caller, format_args!($($arg)+))
    };
}
pub(super) use allocator_trace;
