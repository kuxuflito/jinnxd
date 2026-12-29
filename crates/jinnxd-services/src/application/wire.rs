use jinnxd_ipc::{RequestContext, ServiceFault, ServiceObject, ServiceReply};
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
pub fn object(object: ServiceObject) -> ServiceReply {
    ServiceReply {
        objects: vec![Some(object)],
        ..ServiceReply::default()
    }
}
/// A failure reported by the host rather than a Horizon result code.
pub fn native(message: impl Into<String>) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    )))
}
pub fn input_u64(c: &RequestContext<'_>, offset: usize) -> Result<u64, ServiceFault> {
    input(c, offset).map(u64::from_le_bytes)
}
pub fn input_i32(c: &RequestContext<'_>, offset: usize) -> Result<i32, ServiceFault> {
    input(c, offset).map(i32::from_le_bytes)
}
pub fn copy_handle(handle: u32) -> ServiceReply {
    ServiceReply {
        copy_handles: vec![handle],
        ..ServiceReply::default()
    }
}
/// Typed input object, or `None` when the request supplies none.
pub fn input_object<'a, T: 'static>(c: &'a RequestContext<'_>, index: usize) -> Option<&'a T> {
    let object = c.objects.get(index)?.as_ref()?;
    (object.as_ref() as &dyn std::any::Any).downcast_ref::<T>()
}
pub fn pointer(
    c: &RequestContext<'_>,
    index: usize,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    c.message
        .pointers()
        .nth(index)
        .map(|p| jinnxd_ipc::BufferRange {
            address: p.address,
            size: u64::from(p.size),
        })
        .ok_or_else(|| native("input pointer descriptor missing"))
}
pub fn send_alias(
    c: &RequestContext<'_>,
    index: usize,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    alias(c, jinnxd_ipc::BufferKind::Send, index)
}
pub fn receive_alias(
    c: &RequestContext<'_>,
    index: usize,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    alias(c, jinnxd_ipc::BufferKind::Receive, index)
}
fn alias(
    c: &RequestContext<'_>,
    kind: jinnxd_ipc::BufferKind,
    index: usize,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    c.message
        .buffers(kind)
        .nth(index)
        .map(|p| jinnxd_ipc::BufferRange {
            address: p.address,
            size: p.size,
        })
        .ok_or_else(|| native("map alias descriptor missing"))
}
pub fn read(
    c: &mut RequestContext<'_>,
    range: jinnxd_ipc::BufferRange,
) -> Result<Vec<u8>, ServiceFault> {
    let len = usize::try_from(range.size).map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    bytes.resize(len, 0);
    c.host
        .read(range.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    Ok(bytes)
}
pub fn client_pid(c: &RequestContext<'_>) -> Result<u64, ServiceFault> {
    Ok(match c.message.pid() {
        Some(pid) => pid,
        None => crate::receiving_host(c.host)?.process_id(),
    })
}
pub fn descriptor_pid(c: &RequestContext<'_>) -> Result<u64, ServiceFault> {
    c.message
        .pid()
        .ok_or_else(|| native("PID descriptor missing"))
}
