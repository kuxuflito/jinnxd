use super::wire::native;
use jinnxd_catalog::LaunchContent;
use jinnxd_content::GuestTarget;
use jinnxd_ipc::ServiceFault;
use std::sync::{Arc, Mutex};

/// FS authorization captured by the native application client; wire PID is not authority.
pub struct FsProgramInfo {
    pub program_id: u64,
    pub(super) access: FsAccessControl,
    pub(super) target: GuestTarget,
}
impl FsProgramInfo {
    pub fn has(&self, mask: u64) -> bool {
        self.access.has(mask)
    }
    pub fn save_access(&self, owner: u64) -> u8 {
        self.access.save_access(owner)
    }
    pub fn owns_content(&self, owner: u64) -> bool {
        self.access.owns_content(owner)
    }
    pub fn save_owners(&self) -> &[(u64, u8)] {
        self.access.save_owners()
    }
    pub fn from_loaded(loaded: &LaunchContent) -> Result<Self, ServiceFault> {
        let npdm = loaded.metadata.view();
        Ok(Self {
            program_id: loaded.program_id,
            access: FsAccessControl::parse(
                npdm.access_control().filesystem,
                npdm.descriptors().filesystem,
            )?,
            target: loaded.target(),
        })
    }
}
/// Ordered native FS registration, independent of loader metadata and ARP records.
#[derive(Default)]
pub struct FsProgramRegistry(Mutex<Vec<(u64, Arc<FsProgramInfo>)>>);
impl FsProgramRegistry {
    pub fn register(
        &self,
        client_id: u64,
        program: Arc<FsProgramInfo>,
    ) -> jinnxd_filesystem::Result<()> {
        let mut records = self.0.lock().unwrap();
        if records.iter().any(|entry| entry.0 == client_id) {
            return Err(jinnxd_filesystem::FsError::INVALID_ARGUMENT);
        }
        records.push((client_id, program));
        Ok(())
    }
    pub fn unregister(&self, client_id: u64) -> jinnxd_filesystem::Result<()> {
        let mut records = self.0.lock().unwrap();
        let index = records
            .iter()
            .position(|entry| entry.0 == client_id)
            .ok_or(jinnxd_filesystem::FsError::INVALID_ARGUMENT)?;
        records.remove(index);
        Ok(())
    }
    pub fn get_by_program_id(&self, program_id: u64) -> Option<Arc<FsProgramInfo>> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.1.program_id == program_id)
            .map(|entry| entry.1.clone())
    }
}
#[derive(Default)]
pub(super) struct FsAccessControl {
    bits: u64,
    content_owners: Vec<u64>,
    save_owners: Vec<(u64, u8)>,
}
fn span(bytes: &[u8], offset: usize, size: usize) -> Result<&[u8], ServiceFault> {
    let end = offset
        .checked_add(size)
        .ok_or_else(|| native("FS access control range overflow"))?;
    bytes
        .get(offset..end)
        .ok_or_else(|| native("truncated FS access control"))
}
fn signed(bytes: &[u8], offset: usize) -> Result<usize, ServiceFault> {
    let value = i32::from_le_bytes(span(bytes, offset, 4)?.try_into().unwrap());
    usize::try_from(value).map_err(|_| native("negative FS access control range"))
}
fn word(bytes: &[u8], offset: usize) -> Result<u64, ServiceFault> {
    Ok(u64::from_le_bytes(
        span(bytes, offset, 8)?.try_into().unwrap(),
    ))
}
fn allowed(
    id: u64,
    descriptor: &[u8],
    offset: usize,
    count: usize,
    min: u64,
    max: u64,
) -> Result<bool, ServiceFault> {
    let list = span(descriptor, offset, count * 8)?;
    Ok(if count == 0 {
        min == 0 && max == 0 || id >= min && id <= max
    } else {
        list.chunks_exact(8)
            .any(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()) == id)
    })
}
impl FsAccessControl {
    /// A built-in system client's fixed permission set, without owner lists.
    pub(super) fn from_bits(bits: u64) -> Self {
        Self {
            bits,
            ..Self::default()
        }
    }
    pub(super) fn parse(data: &[u8], descriptor: &[u8]) -> Result<Self, ServiceFault> {
        let mut access = Self::default();
        if data.is_empty() || descriptor.is_empty() {
            return Ok(access);
        }
        span(data, 0, 28)?;
        span(descriptor, 0, 44)?;
        if data[0] == 0 || data[0] != descriptor[0] {
            return Ok(access);
        }
        access.bits = word(data, 4)? & word(descriptor, 4)? & 0x3fff_ffff_ffff_ffff;
        let content_count = usize::from(descriptor[1]);
        let save_count = usize::from(descriptor[2]);
        for (header_offset, descriptor_offset, descriptor_count, range_offset, save) in [
            (12, 44, content_count, 12, false),
            (20, 44 + content_count * 8, save_count, 28, true),
        ] {
            let offset = i32::from_le_bytes(span(data, header_offset, 4)?.try_into().unwrap());
            let size = i32::from_le_bytes(span(data, header_offset + 4, 4)?.try_into().unwrap());
            // Check the signed sum before conditionally reading positive-size blocks.
            if i64::from(offset.wrapping_add(size)) > data.len() as i64 {
                return Err(native("truncated FS access control"));
            }
            span(descriptor, descriptor_offset, descriptor_count * 8)?;
            if size <= 0 {
                continue;
            }
            let offset =
                usize::try_from(offset).map_err(|_| native("negative FS access control range"))?;
            let size = size as usize;
            let count = signed(data, offset)?;
            let bytes_size = count
                .checked_mul(8)
                .ok_or_else(|| native("FS owner count overflow"))?;
            let ids_offset = if save {
                let access_offset = offset
                    .checked_add(4)
                    .ok_or_else(|| native("FS owner offset overflow"))?;
                span(data, access_offset, count)?;
                access_offset
                    .checked_add(count)
                    .and_then(|end| end.checked_add(3))
                    .map(|end| end & !3)
                    .ok_or_else(|| native("FS owner offset overflow"))?
            } else {
                offset
                    .checked_add(4)
                    .ok_or_else(|| native("FS owner offset overflow"))?
            };
            let ids = span(data, ids_offset, bytes_size)?;
            if size != ids_offset - offset + bytes_size {
                return Err(native("FS owner info size mismatch"));
            }
            for (index, bytes) in ids.chunks_exact(8).enumerate() {
                let id = u64::from_le_bytes(bytes.try_into().unwrap());
                if allowed(
                    id,
                    descriptor,
                    descriptor_offset,
                    descriptor_count,
                    word(descriptor, range_offset)?,
                    word(descriptor, range_offset + 8)?,
                )? {
                    if save {
                        access.save_owners.insert(0, (id, data[offset + 4 + index]));
                    } else {
                        access.content_owners.insert(0, id);
                    }
                }
            }
        }
        Ok(access)
    }
    pub(super) fn has(&self, mask: u64) -> bool {
        self.bits & ((1 << 63) | mask) != 0
    }
    pub(super) fn save_access(&self, owner: u64) -> u8 {
        self.save_owners
            .iter()
            .find(|entry| entry.0 == owner)
            .map_or(0, |entry| entry.1)
    }
    pub(super) fn owns_content(&self, owner: u64) -> bool {
        self.content_owners.contains(&owner)
    }
    pub(super) fn save_owners(&self) -> &[(u64, u8)] {
        &self.save_owners
    }
}
