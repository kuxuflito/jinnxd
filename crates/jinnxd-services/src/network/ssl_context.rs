//! SSL contexts capture their client PID, version and independent import IDs.
use super::{bsd_service::BsdRuntime, ssl_connection::SslConnection};
use jinnxd_ipc::{
    BufferKind, CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};

#[derive(Default)]
struct CertificateIds {
    server: u64,
    client: u64,
}
pub struct SslContext {
    runtime: Arc<BsdRuntime>,
    pid: u64,
    version: u32,
    connection_count: Arc<AtomicU32>,
    certificate_ids: Mutex<CertificateIds>,
}
impl SslContext {
    pub fn new(runtime: Arc<BsdRuntime>, pid: u64, version: u32) -> Self {
        Self {
            runtime,
            pid,
            version,
            connection_count: Arc::new(AtomicU32::new(0)),
            certificate_ids: Mutex::new(CertificateIds::default()),
        }
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match request.command_id {
            2 => reply.objects.push(Some(Arc::new(SslConnection::new(
                self.runtime.clone(),
                self.pid,
                self.version,
                self.connection_count.clone(),
            )))),
            3 => {
                let count = self.connection_count.load(Ordering::Relaxed);
                reply.data = count.to_le_bytes().to_vec();
                crate::stub!(class "ServiceSsl", "GetConnectionCount", "_connectionCount" = count);
            }
            4 => {
                let format = u32::from_le_bytes(
                    request
                        .data
                        .get(..4)
                        .ok_or_else(|| native("SSL certificate format stream is truncated"))?
                        .try_into()
                        .unwrap(),
                );
                let _certificate = request
                    .message
                    .buffers(BufferKind::Send)
                    .next()
                    .ok_or_else(|| native("SSL certificate descriptor is absent"))?;
                let mut ids = self.certificate_ids.lock().unwrap();
                reply.data = ids.server.to_le_bytes().to_vec();
                ids.server = ids.server.wrapping_add(1);
                crate::stub!(
                    class "ServiceSsl",
                    "ImportServerPki",
                    "certificateFormat" = match format {
                        1 => "Pem".to_owned(),
                        2 => "Der".to_owned(),
                        other => other.to_string(),
                    }
                );
            }
            5 => {
                let mut descriptors = request.message.buffers(BufferKind::Send);
                let _certificate = descriptors
                    .next()
                    .ok_or_else(|| native("SSL certificate descriptor is absent"))?;
                let password = descriptors
                    .next()
                    .ok_or_else(|| native("SSL password descriptor is absent"))?;
                let size = usize::try_from(password.size)
                    .ok()
                    .filter(|size| *size <= i32::MAX as usize)
                    .ok_or_else(|| native("SSL byte array length overflow"))?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(size)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                bytes.resize(size, 0);
                if !bytes.is_empty() {
                    request
                        .host
                        .read(password.address, &mut bytes)
                        .map_err(ServiceFault::Host)?;
                }
                let mut ids = self.certificate_ids.lock().unwrap();
                reply.data = ids.client.to_le_bytes().to_vec();
                ids.client = ids.client.wrapping_add(1);
                // Encoding.ASCII replaces bytes above 0x7f with '?'.
                let password: String = bytes
                    .iter()
                    .map(|&byte| if byte < 0x80 { char::from(byte) } else { '?' })
                    .collect();
                crate::stub!(
                    class "ServiceSsl",
                    "ImportClientPki",
                    "asciiPassword" = password.trim_matches('\0')
                );
            }
            _ => unreachable!(),
        }
        Ok(reply)
    }
}
impl Service for SslContext {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && (2..=5).contains(&id)).then(CommandSpec::default)
    }
    fn dispatch(&self, request: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(request).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
