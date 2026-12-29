//! SSL root sessions share an immutable certificate store and BSD process owner.
use super::{bsd_service::BsdRuntime, ssl_context::SslContext};
use crate::filesystem::ContentAccess;
use jinnxd_catalog::StorageId;
use jinnxd_content::nca::NcaContentType;
use jinnxd_filesystem::{FsError, OpenMode};
use jinnxd_ipc::{
    BufferKind, CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply,
};
use jinnxd_kernel::service_host::ReceivingWritableRegion;
use std::{io, path::Path, sync::Arc};

#[path = "ssl_certificates.rs"]
mod certificates;
/// Build fresh SSL root sessions sharing the BSD runtime and certificate store.
pub fn hle_factories(
    runtime: Arc<BsdRuntime>,
    certificates: Arc<SslCertificateStore>,
) -> Vec<(
    jinnxd_ipc::sm::ServiceName,
    jinnxd_kernel::service_host::SmServiceFactory,
)> {
    use jinnxd_ipc::sm::ServiceName;
    use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
    [ServiceName(*b"ssl\0\0\0\0\0"), ServiceName(*b"ssl:s\0\0\0")]
        .into_iter()
        .map(|name| {
            let runtime = runtime.clone();
            let certificates = certificates.clone();
            let factory: SmServiceFactory = Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(SslService::new(runtime.clone(), certificates.clone())),
                    server: None,
                })
            });
            (name, factory)
        })
        .collect()
}
const CERT_STORE_TITLE: u64 = 0x0100_0000_0000_0800;
struct Certificate {
    id: u32,
    status: u32,
    data: Vec<u8>,
}
pub struct SslCertificateStore {
    entries: Vec<Certificate>,
}
struct SelectedCertificate<'a> {
    id: u32,
    certificate: Option<&'a Certificate>,
}
struct Selection<'a> {
    entries: Vec<SelectedCertificate<'a>>,
    all: bool,
    required_size: i32,
}
impl SslCertificateStore {
    pub fn from_content(
        content: &ContentAccess,
        app_data_root: &Path,
    ) -> Result<Self, ServiceFault> {
        let mut entries = match content.open_filesystem(
            CERT_STORE_TITLE,
            StorageId::System,
            NcaContentType::Data,
        )? {
            Some(filesystem) => read_installed_certificates(&*filesystem)?,
            None => certificates::BUNDLED_CERTIFICATES
                .iter()
                .map(|entry| {
                    Ok(Certificate {
                        id: entry.id,
                        status: entry.status,
                        data: copy_bytes(entry.data)?,
                    })
                })
                .collect::<Result<Vec<_>, ServiceFault>>()?,
        };
        for entry in &mut entries {
            let path = app_data_root
                .join("system/ssl")
                .join(format!("{}.der", certificate_name(entry.id)));
            match std::fs::read(path) {
                Ok(bytes) => entry.data = bytes,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(ServiceFault::Native(Box::new(error))),
            }
        }
        entries.sort_unstable_by_key(|entry| entry.id);
        Ok(Self { entries })
    }
    fn select(&self, ids: &ReceivingWritableRegion) -> Result<Selection<'_>, ServiceFault> {
        let count = ids.size() / 4;
        let mut all = false;
        for index in 0..count {
            if read_id(ids, index)? == u32::MAX {
                all = true;
                break;
            }
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(if all { self.entries.len() } else { count })
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        if all {
            entries.extend(self.entries.iter().map(|entry| SelectedCertificate {
                id: entry.id,
                certificate: Some(entry),
            }));
        } else {
            for index in 0..count {
                let id = read_id(ids, index)?;
                entries.push(SelectedCertificate {
                    id,
                    certificate: self.entries.iter().find(|entry| entry.id == id),
                });
            }
        }
        let mut required_size = (entries.len() as i32)
            .wrapping_add(i32::from(all))
            .wrapping_mul(24);
        for entry in entries.iter().filter_map(|entry| entry.certificate) {
            required_size =
                required_size.wrapping_add((entry.data.len() as i32).wrapping_add(3) & !3);
        }
        Ok(Selection {
            entries,
            all,
            required_size,
        })
    }
}
fn read_installed_certificates(
    filesystem: &dyn jinnxd_filesystem::FileSystem,
) -> Result<Vec<Certificate>, ServiceFault> {
    let file = match filesystem.open_file("/ssl_TrustedCerts.bdf", OpenMode::READ) {
        Ok(file) => file,
        Err(FsError::PATH_NOT_FOUND) => filesystem
            .open_file("/ssl_TrustedCerts.tcf", OpenMode::READ)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?,
        Err(error) => return Err(ServiceFault::Native(Box::new(error))),
    };
    let length = usize::try_from(
        file.size()
            .map_err(|error| ServiceFault::Native(Box::new(error)))?,
    )
    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    let mut bytes = allocate(length)?;
    let mut offset = 0;
    while offset < bytes.len() {
        let count = file
            .read(offset as i64, &mut bytes[offset..])
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        if count == 0 {
            return Err(ServiceFault::Native(Box::new(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "SSL certificate store is truncated",
            ))));
        }
        offset += count;
    }
    if word(&bytes, 0)? != 0x546c7373 {
        return Err(invalid_store("SSL certificate store magic is invalid"));
    }
    let count = usize::try_from(word(&bytes, 4)? as i32)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    let data = &bytes[8..];
    if count > data.len() / 16 {
        return Err(invalid_store("SSL certificate table is truncated"));
    }
    let mut entries: Vec<Certificate> = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    for index in 0..count {
        let at = index * 16;
        let id = word(data, at)?;
        let status = word(data, at + 4)?;
        let size = usize::try_from(word(data, at + 8)? as i32)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let offset = usize::try_from(word(data, at + 12)? as i32)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| invalid_store("SSL certificate data range overflow"))?;
        let data = data
            .get(offset..end)
            .ok_or_else(|| invalid_store("SSL certificate data range is invalid"))?;
        if entries.iter().any(|entry| entry.id == id) {
            return Err(invalid_store("duplicate SSL certificate ID"));
        }
        entries.push(Certificate {
            id,
            status,
            data: copy_bytes(data)?,
        });
    }
    Ok(entries)
}
fn invalid_store(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message,
    )))
}
struct SslService {
    runtime: Arc<BsdRuntime>,
    certificates: Arc<SslCertificateStore>,
}
impl SslService {
    fn new(runtime: Arc<BsdRuntime>, certificates: Arc<SslCertificateStore>) -> Self {
        Self {
            runtime,
            certificates,
        }
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match request.command_id {
            0 | 100 => {
                let version = word(request.data, 0)?;
                let _placeholder = request
                    .data
                    .get(4..12)
                    .ok_or_else(|| native("SSL PID placeholder stream is truncated"))?;
                if request.message.special_header_word().is_none() {
                    return Err(native("SSL handle descriptor is absent"));
                }
                let pid = request.message.pid().unwrap_or(0);
                reply.objects.push(Some(Arc::new(SslContext::new(
                    self.runtime.clone(),
                    pid,
                    version,
                ))));
                crate::stub!(
                    class "ServiceSsl",
                    if request.command_id == 0 {
                        "CreateContext"
                    } else {
                        "CreateContextForSystem"
                    },
                    "sslVersion" = crate::log_flags(
                        u64::from(version),
                        &[
                            (1, "Auto"),
                            (8, "TlsV10"),
                            (16, "TlsV11"),
                            (32, "TlsV12"),
                            (64, "TlsV13"),
                            (0xffffff, "VersionMask"),
                        ],
                    )
                    .unwrap_or_else(|| version.to_string())
                );
            }
            2 | 3 => {
                let range = request
                    .message
                    .buffers(BufferKind::Send)
                    .next()
                    .ok_or_else(|| native("SSL certificate ID descriptor is absent"))?;
                let length = usize::try_from(range.size as i32)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                // Input spans retain direct backing and snapshot only noncontiguous input.
                // This read-only acquisition is never committed.
                let ids = crate::receiving_host(request.host)?
                    .acquire_writable_region(range.address, length)?;
                let selection = self.certificates.select(&ids)?;
                if request.command_id == 3 {
                    reply.data = selection.required_size.to_le_bytes().to_vec();
                } else {
                    let range = request
                        .message
                        .buffers(BufferKind::Receive)
                        .next()
                        .ok_or_else(|| native("SSL certificate output descriptor is absent"))?;
                    if selection.required_size as u32 > range.size as u32 {
                        reply.result = (112 << 9) | 123;
                        return Ok(reply);
                    }
                    let length = usize::try_from(range.size as i32)
                        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                    let mut output = crate::receiving_host(request.host)?
                        .acquire_writable_region(range.address, length)?;
                    let result = write_certificates(&mut output, &selection);
                    // Commit partial writes even after a certificate copy fault.
                    output.commit()?;
                    result?;
                    reply.data = (selection.entries.len() as i32).to_le_bytes().to_vec();
                }
            }
            5 => {
                let version = word(request.data, 0)?;
                crate::stub!(class "ServiceSsl", "SetInterfaceVersion", "interfaceVersion" = version);
            }
            101 => {
                let mask = request
                    .data
                    .get(..8)
                    .ok_or_else(|| native("SSL core mask stream is truncated"))?;
                let mask = u64::from_le_bytes(crate::data_at(mask, 0));
                crate::stub!(class "ServiceSsl", "SetThreadCoreMask", "mask" = mask);
            }
            102 => crate::stub!(class "ServiceSsl", "GetThreadCoreMask"),
            103 => crate::stub!(class "ServiceSsl", "VerifySignature"),
            _ => unreachable!(),
        }
        Ok(reply)
    }
}
impl Service for SslService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 2 | 3 | 5 | 100..=103))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, request: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(request).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
fn word(bytes: &[u8], at: usize) -> Result<u32, ServiceFault> {
    Ok(u32::from_le_bytes(
        bytes
            .get(at..at + 4)
            .ok_or_else(|| native("SSL scalar stream is truncated"))?
            .try_into()
            .unwrap(),
    ))
}
fn allocate(length: usize) -> Result<Vec<u8>, ServiceFault> {
    if length > i32::MAX as usize {
        return Err(native("SSL byte array length overflow"));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    bytes.resize(length, 0);
    Ok(bytes)
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn certificate_name(id: u32) -> String {
    if id == u32::MAX {
        return "All".into();
    }
    certificates::BUNDLED_CERTIFICATES
        .iter()
        .find(|entry| entry.id == id)
        .and_then(|entry| entry.override_name)
        .map_or_else(|| id.to_string(), str::to_owned)
}
fn copy_bytes(data: &[u8]) -> Result<Vec<u8>, ServiceFault> {
    let mut bytes = allocate(data.len())?;
    bytes.copy_from_slice(data);
    Ok(bytes)
}

fn read_id(ids: &ReceivingWritableRegion, index: usize) -> Result<u32, ServiceFault> {
    let mut bytes = [0; 4];
    ids.read(index * 4, &mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn write_certificates(
    output: &mut ReceivingWritableRegion,
    selection: &Selection<'_>,
) -> Result<(), ServiceFault> {
    let infos_count = selection.entries.len() + usize::from(selection.all);
    if infos_count > output.size() / 24 {
        return Err(native("SSL certificate info span is too short"));
    }
    let mut offset = infos_count * 24;
    for (index, entry) in selection.entries.iter().enumerate() {
        let mut info = [0; 24];
        info[..4].copy_from_slice(&entry.id.to_le_bytes());
        info[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        if let Some(certificate) = entry.certificate {
            // Publish the info only after the DER copy; padding stays untouched.
            output.write(offset, &certificate.data)?;
            info[4..8].copy_from_slice(&certificate.status.to_le_bytes());
            info[8..16].copy_from_slice(&(certificate.data.len() as u64).to_le_bytes());
            info[16..24].copy_from_slice(&(offset as u64).to_le_bytes());
            offset += certificate.data.len().next_multiple_of(4);
        }
        output.write(index * 24, &info)?;
    }
    if selection.all {
        let mut info = [0; 24];
        info[..8].fill(0xff);
        output.write(selection.entries.len() * 24, &info)?;
    }
    Ok(())
}
