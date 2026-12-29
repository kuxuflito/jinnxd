use jinnxd_ipc::{RequestContext, ServiceFault, ServiceReply};
pub fn input<const N: usize>(
    context: &RequestContext<'_>,
    offset: usize,
) -> Result<[u8; N], ServiceFault> {
    context
        .data
        .get(offset..offset.saturating_add(N))
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| {
            ServiceFault::Native(Box::new(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated service input",
            )))
        })
}
pub fn data(bytes: impl AsRef<[u8]>) -> ServiceReply {
    ServiceReply {
        data: bytes.as_ref().to_vec(),
        ..ServiceReply::default()
    }
}
pub fn native(message: &'static str) -> ServiceFault {
    native_owned(message.to_owned())
}
pub fn native_owned(message: String) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}

pub fn buffer(c: &RequestContext<'_>, index: usize) -> jinnxd_ipc::BufferRange {
    c.buffers[index]
}
