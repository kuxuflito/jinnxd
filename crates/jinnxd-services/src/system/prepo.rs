use super::prepo_context::AsyncContext;
use crate::application::arp::ArpRegistry;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::TransferMemory;
use std::sync::{Arc, Mutex};
/// The result a session without the command's permission receives.
const DENIED: u32 = (90 << 9) | 129;
/// A null user, an oversized room or a malformed event name.
const INVALID_ARGUMENT: u32 = (1 << 9) | 129;
/// A room name that is empty once trailing whitespace is removed.
const INVALID_ROOM: u32 = (5 << 9) | 129;
/// An empty or oversized report.
const INVALID_REPORT: u32 = (9 << 9) | 129;
/// The room name's bytes, its terminating NUL included.
const ROOM_CAPACITY: usize = 32;
/// The largest report `SendReportWithUser` accepts.
const MAX_SEND_REPORT_SIZE: u32 = 0x10000;
/// `SendReportWithUser`'s raw data: the opt-in check flag (a byte at 0x00,
/// unused because reports are not transmitted), then these fields.
const SEND_MEMORY_SIZE: usize = 0x04;
const SEND_REPORT_SIZE: usize = 0x08;
const SEND_USER_ID: usize = 0x10;
/// The raw data's size, with the client's PID placeholder at 0x20.
const SEND_INPUT_SIZE: usize = 0x28;
#[derive(Clone, Debug, PartialEq)]
pub struct PlayReport {
    pub system: bool,
    pub(super) room: String,
    pub value: rmpv::Value,
    pub pid: Option<u64>,
    pub application_id: Option<u64>,
    pub version: u32,
    pub(super) user_id: Option<[u8; 16]>,
}
pub type PlayReportSink = Arc<dyn Fn(PlayReport) + Send + Sync>;
struct PrepoState {
    immediate: bool,
    agreement: bool,
    session_id: u64,
}
pub struct PrepoService {
    arp: Arc<ArpRegistry>,
    permission: i32,
    sink: PlayReportSink,
    state: Mutex<PrepoState>,
}
impl PrepoService {
    pub fn new(arp: Arc<ArpRegistry>, permission: i32, sink: PlayReportSink) -> Self {
        Self {
            arp,
            permission,
            sink,
            state: Mutex::new(PrepoState {
                immediate: false,
                agreement: true,
                session_id: 0,
            }),
        }
    }
    fn process_report(
        &self,
        system: bool,
        room: &[u8],
        report: &[u8],
        pid: u64,
        user: Option<[u8; 16]>,
        application: u64,
    ) -> Result<u32, ServiceFault> {
        if user == Some([0; 16]) || room.len() >= ROOM_CAPACITY {
            return Ok(INVALID_ARGUMENT);
        }
        let room = String::from_utf8_lossy(room).trim_end().to_owned();
        if room.is_empty() {
            return Ok(INVALID_ROOM);
        }
        if report.is_empty() {
            return Ok(INVALID_REPORT);
        }
        let mut decoder = rmp_serde::Deserializer::new(std::io::Cursor::new(report));
        let value = <rmpv::Value as serde::Deserialize>::deserialize(&mut decoder)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        validate_report_value(&value)?;
        let instance = match self.arp.instance_id(pid) {
            Ok(instance) => instance,
            Err(_) => return Ok((101 << 9) | 129),
        };
        let property = self
            .arp
            .launch_property(instance)
            .map_err(|e| fault(&format!("ARP launch property AbortOnFailure: {e:#x}")))?;
        (self.sink)(PlayReport {
            system,
            room,
            value,
            pid: (pid != 0).then_some(pid),
            application_id: (pid == 0).then_some(application),
            version: u32::from_le_bytes(property[8..12].try_into().unwrap()),
            user_id: user.filter(|u| *u != [0; 16]),
        });
        Ok(0)
    }
    /// `SendReportWithUser` (15.0.0+) sends a user's report at once instead
    /// of queueing it. The pointer buffer holds the event name ending with its
    /// NUL, and a copied transfer memory holds the report.
    ///
    /// An invalid name, user or report is the command's result and no
    /// context is returned. A valid report is handed to the
    /// sink; it is not transmitted, so the returned context has already
    /// finished and its `GetResult` succeeds.
    fn send_report(
        &self,
        c: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        let handle = c
            .message
            .copy_handles()
            .next()
            .ok_or_else(|| fault("missing PREPO report memory"))?;
        // The service owns the received handle and closes it on every path.
        let sent = self.send_report_from(c, handle, reply);
        let closed = crate::receiving_host(c.host)?.close_handle(handle);
        sent.and(closed)
    }
    fn send_report_from(
        &self,
        c: &mut RequestContext<'_>,
        handle: u32,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        let room = span(c, 0)?;
        if self.permission & 1 == 0 {
            reply.result = DENIED;
            return Ok(());
        }
        let room = match room.split_last() {
            Some((0, name)) if room.len() <= ROOM_CAPACITY => name,
            _ => {
                reply.result = INVALID_ARGUMENT;
                return Ok(());
            }
        };
        let name_end = room
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(room.len());
        let room = &room[..name_end];
        let memory_size = input_u32(c, SEND_MEMORY_SIZE)?;
        let report_size = input_u32(c, SEND_REPORT_SIZE)?;
        let user: [u8; 16] = c
            .data
            .get(SEND_USER_ID..SEND_USER_ID + 16)
            .ok_or_else(|| fault("short PREPO UID"))?
            .try_into()
            .unwrap();
        if user == [0; 16] {
            reply.result = INVALID_ARGUMENT;
            return Ok(());
        }
        let host = crate::receiving_host(c.host)?;
        let memory = host
            .transfer_memory_from_handle(handle)
            .ok_or_else(|| fault("PREPO report handle is not a transfer memory"))?;
        // Mapping the memory needs its exact size. A mismatch faults, as in
        // jinnxd's other commands that take a transfer memory.
        if memory.size() != u64::from(memory_size) {
            return Err(fault(
                "PREPO report memory size differs from its transfer memory",
            ));
        }
        if report_size == 0 || report_size > MAX_SEND_REPORT_SIZE || report_size > memory_size {
            reply.result = INVALID_REPORT;
            return Ok(());
        }
        let report = read_report(&memory, report_size)?;
        let pid = c
            .message
            .pid()
            .ok_or_else(|| fault("missing PREPO client PID"))?;
        let result = self.process_report(false, room, &report, pid, Some(user), 0)?;
        if result != 0 {
            reply.result = result;
            return Ok(());
        }
        reply.objects.push(Some(Arc::new(AsyncContext::completed(
            &host.scheduler_wake(),
        ))));
        Ok(())
    }
    fn execute(
        &self,
        c: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        match c.command_id {
            10100..=10107 | 20100 | 20101 => {
                // Read both input spans before handling the service request.
                let room = span(c, 0)?;
                let report = span(c, 1)?;
                let system = c.command_id >= 20100;
                if (!system && self.permission & 1 == 0) || (system && self.permission & 2 != 0) {
                    reply.result = DENIED;
                    return Ok(());
                }
                let with_user = c.command_id % 2 == 1;
                let user = if with_user {
                    Some(
                        c.data
                            .get(..16)
                            .ok_or_else(|| fault("short PREPO UID"))?
                            .try_into()
                            .unwrap(),
                    )
                } else {
                    None
                };
                let application = if system {
                    let offset = usize::from(with_user) * 16;
                    u64::from_le_bytes(
                        c.data
                            .get(offset..offset + 8)
                            .ok_or_else(|| fault("short PREPO application ID"))?
                            .try_into()
                            .unwrap(),
                    )
                } else {
                    0
                };
                let pid = if system {
                    0
                } else {
                    c.message
                        .pid()
                        .ok_or_else(|| fault("missing PREPO client PID"))?
                };
                let result = self.process_report(system, &room, &report, pid, user, application)?;
                if system {
                    reply.result = result;
                }
            }
            10200 => self.state.lock().unwrap().immediate = true,
            10300 => {
                let state = self.state.lock().unwrap();
                reply
                    .data
                    .extend(i32::from(state.immediate && state.agreement).to_le_bytes());
            }
            10400 => {
                reply.data.extend(0u64.to_le_bytes());
                if self.permission & 1 == 0 {
                    reply.result = DENIED;
                    return Ok(());
                }
                let mut state = self.state.lock().unwrap();
                if state.session_id == 0 {
                    loop {
                        let mut bytes = [0; 8];
                        getrandom::getrandom(&mut bytes).map_err(|e| fault(&e.to_string()))?;
                        let value = u64::from_le_bytes(bytes) & i64::MAX as u64;
                        if value != i64::MAX as u64 {
                            state.session_id = value;
                            break;
                        }
                    }
                }
                reply.data = state.session_id.to_le_bytes().to_vec();
            }
            10500 => self.send_report(c, reply)?,
            40100 => {
                reply.data.push(0);
                if matches!(self.permission, 1 | 2) {
                    reply.data[0] = self.state.lock().unwrap().agreement as u8;
                } else {
                    reply.result = DENIED;
                }
            }
            40101 => {
                if matches!(self.permission, 1 | 2) {
                    self.state.lock().unwrap().agreement =
                        *c.data.first().ok_or_else(|| fault("short PREPO boolean"))? != 0;
                } else {
                    reply.result = DENIED;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}
// Reject nil and duplicate dictionary keys before the ARP call; rmpv keeps
// arbitrary key/value pairs without enforcing dictionary constraints.
fn validate_report_value(value: &rmpv::Value) -> Result<(), ServiceFault> {
    match value {
        rmpv::Value::Array(items) => {
            for item in items {
                validate_report_value(item)?;
            }
        }
        rmpv::Value::Map(items) => {
            for (index, (key, value)) in items.iter().enumerate() {
                validate_report_value(key)?;
                validate_report_value(value)?;
                if key.is_nil() {
                    return Err(fault("MessagePack dictionary key cannot be nil"));
                }
                if items[..index]
                    .iter()
                    .any(|(previous, _)| report_key_equals(previous, key, items.len()))
                {
                    return Err(fault("duplicate MessagePack dictionary key"));
                }
            }
        }
        _ => {}
    }
    Ok(())
}
fn report_key_equals(left: &rmpv::Value, right: &rmpv::Value, capacity: usize) -> bool {
    report_value_equals(left, right)
        // Maps with more than ten entries also require a zero raw-bit hash
        // difference, even when numeric equality converts representations.
        && (capacity <= 10 || equal_value_hash_difference(left, right) == 0)
}
fn report_value_equals(left: &rmpv::Value, right: &rmpv::Value) -> bool {
    use rmpv::Value::*;
    match (left, right) {
        (Integer(a), Integer(b)) => a == b,
        (Integer(a), F32(b)) | (F32(b), Integer(a)) => {
            a.as_i64()
                .map_or_else(|| a.as_u64().unwrap() as f32, |v| v as f32)
                == *b
        }
        (Integer(a), F64(b)) | (F64(b), Integer(a)) => {
            a.as_i64()
                .map_or_else(|| a.as_u64().unwrap() as f64, |v| v as f64)
                == *b
        }
        (F32(a), F32(b)) => a == b,
        (F64(a), F64(b)) => a == b,
        (F32(a), F64(b)) | (F64(b), F32(a)) => f64::from(*a) == *b,
        (String(a), Binary(b)) | (Binary(b), String(a)) => a.as_bytes() == b,
        (Array(a), Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| report_value_equals(a, b))
        }
        (Map(a), Map(b)) => {
            a.len() == b.len()
                && a.iter().all(|(key, value)| {
                    b.iter()
                        .find(|(other, _)| report_key_equals(key, other, b.len()))
                        .is_some_and(|(_, other)| report_value_equals(value, other))
                })
        }
        _ => left == right,
    }
}
// Called only for equal values: matching strings, extensions and ordinary map
// keys have matching hashes, so their hashes cancel. Arrays XOR the
// member hashes; only differing numeric representations need their raw bits.
fn equal_value_hash_difference(left: &rmpv::Value, right: &rmpv::Value) -> u32 {
    fn numeric_bits(value: &rmpv::Value) -> Option<u64> {
        match value {
            rmpv::Value::Integer(value) => Some(
                value
                    .as_i64()
                    .map_or_else(|| value.as_u64().unwrap(), |v| v as u64),
            ),
            rmpv::Value::F32(value) => Some(u64::from(value.to_bits())),
            rmpv::Value::F64(value) => Some(value.to_bits()),
            _ => None,
        }
    }
    if let (Some(a), Some(b)) = (numeric_bits(left), numeric_bits(right)) {
        let bits = a ^ b;
        return bits as u32 ^ (bits >> 32) as u32;
    }
    if let (rmpv::Value::Array(a), rmpv::Value::Array(b)) = (left, right) {
        return a.iter().zip(b).fold(0, |difference, (a, b)| {
            difference ^ equal_value_hash_difference(a, b)
        });
    }
    0
}
fn fault(message: &str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message.to_owned())))
}
fn span(c: &mut RequestContext<'_>, index: usize) -> Result<Vec<u8>, ServiceFault> {
    let range = *c
        .buffers
        .get(index)
        .ok_or_else(|| fault("missing PREPO span"))?;
    let size = i32::try_from(range.size)
        .map_err(|_| fault("PREPO span exceeds checked Int32 length"))? as usize;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    bytes.resize(size, 0);
    c.host
        .read(range.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    Ok(bytes)
}
fn input_u32(c: &RequestContext<'_>, offset: usize) -> Result<u32, ServiceFault> {
    let bytes = c
        .data
        .get(offset..offset + 4)
        .ok_or_else(|| fault("short PREPO request"))?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}
/// Copies the first `report_size` bytes of the report memory.
fn read_report(memory: &TransferMemory, report_size: u32) -> Result<Vec<u8>, ServiceFault> {
    let mut report = Vec::new();
    report
        .try_reserve_exact(report_size as usize)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    report.resize(report_size as usize, 0);
    memory
        .pages()
        .read(0, &mut report)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    Ok(report)
}
impl Service for PrepoService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p == Protocol::Cmif && id == 10500 {
            return Some(CommandSpec {
                input_size: Some(SEND_INPUT_SIZE),
                send_pid: true,
                copy_handles: 1,
                output_objects: 1,
                buffers: vec![jinnxd_ipc::BufferArgument {
                    input: true,
                    transport: jinnxd_ipc::BufferTransport::Pointer { fixed_size: None },
                }],
                ..Default::default()
            });
        }
        if p != Protocol::Cmif
            || !matches!(
                id,
                10100..=10107 | 10200 | 10300 | 10400 | 20100 | 20101 | 40100 | 40101
            )
        {
            return None;
        }
        let report = matches!(id, 10100..=10107 | 20100 | 20101);
        let user = report && id % 2 == 1;
        Some(CommandSpec {
            input_size: Some(if report {
                usize::from(user) * 16
                    + if id >= 20100 {
                        8
                    } else if id >= 10106 {
                        1
                    } else {
                        0
                    }
            } else {
                usize::from(id == 40101)
            }),
            send_pid: report && id < 20100,
            buffers: if report {
                vec![
                    jinnxd_ipc::BufferArgument {
                        input: true,
                        transport: jinnxd_ipc::BufferTransport::Pointer { fixed_size: None },
                    },
                    jinnxd_ipc::BufferArgument {
                        input: true,
                        transport: jinnxd_ipc::BufferTransport::MapAlias { mode: 0 },
                    },
                ]
            } else {
                vec![]
            },
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        if let Err(fault) = self.execute(c, &mut reply) {
            reply.fault = Some(fault);
        }
        reply
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::call;
    fn service(permission: i32) -> Arc<PrepoService> {
        Arc::new(PrepoService::new(
            Arc::new(ArpRegistry::new()),
            permission,
            Arc::new(|_| {}),
        ))
    }
    fn sdk_report(
        service: Arc<PrepoService>,
        system: bool,
        room: &[u8],
        report: &[u8],
    ) -> jinnxd_ipc::DispatchOutcome {
        use jinnxd_ipc::*;
        let prefix: usize = if system { 8 } else { 20 };
        let raw = prefix + 20;
        let cmif = raw.next_multiple_of(16);
        let input = usize::from(system) * 8;
        let mut bytes = vec![0; raw + (cmif - raw + 32 + input).next_multiple_of(4)];
        bytes[..4].copy_from_slice(&(4u32 | 1 << 16 | 1 << 20).to_le_bytes());
        let flags = ((bytes.len() - raw) / 4) as u32 | if system { 0 } else { 1 << 31 };
        bytes[4..8].copy_from_slice(&flags.to_le_bytes());
        if !system {
            bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
            bytes[12..20].copy_from_slice(&77u64.to_le_bytes());
        }
        bytes[prefix..prefix + 4].copy_from_slice(&((room.len() as u32) << 16).to_le_bytes());
        bytes[prefix + 4..prefix + 8].copy_from_slice(&0x100u32.to_le_bytes());
        bytes[prefix + 8..prefix + 12].copy_from_slice(&(report.len() as u32).to_le_bytes());
        bytes[prefix + 12..prefix + 16].copy_from_slice(&0x200u32.to_le_bytes());
        bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
        bytes[cmif + 8..cmif + 12]
            .copy_from_slice(&(if system { 20100u32 } else { 10100 }).to_le_bytes());
        let message = Message::decode(&bytes).unwrap();
        let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
        let mut memory = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
        memory.map(0, 0, 0x1000).unwrap();
        memory.write(0x100, room).unwrap();
        memory.write(0x200, report).unwrap();
        let mut host = crate::system::settings::tests::Memory(memory);
        let mut session = ServiceSession::new(
            service,
            ServiceProfile::Horizon,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(8, 2),
        );
        session.dispatch(&message, CmifAlignment::MessageStart, &mut host)
    }
    #[test]
    fn nil_and_duplicate_map_keys_fault_before_the_missing_arp_pid() {
        let service = service(1);
        for report in [
            &[0x81, 0xc0, 1][..],
            &[0x82, 0xa1, b'a', 1, 0xa1, b'a', 2],
            &[0x91, 0x82, 0xa1, b'a', 1, 0xa1, b'a', 2],
        ] {
            assert!(matches!(
                service.process_report(false, b"room", report, 77, None, 0),
                Err(ServiceFault::Native(_))
            ));
            assert!(matches!(
                sdk_report(service.clone(), false, b"room", report),
                jinnxd_ipc::DispatchOutcome::Fault(ServiceFault::Native(_))
            ));
        }
    }
    #[test]
    fn equivalent_messagepack_map_keys_are_duplicates() {
        let service = service(1);
        for report in [
            &[0x82, 1, 1, 0xcc, 1, 2][..],
            &[0x82, 0xd0, 1, 1, 0xcc, 1, 2],
            &[0x82, 0xff, 1, 0xd0, 0xff, 2],
            &[0x82, 1, 1, 0xcb, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 2],
            &[
                0x82, 0xca, 0x3f, 0x80, 0, 0, 1, 0xcb, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 2,
            ],
            &[0x82, 0xa1, b'a', 1, 0xc4, 1, b'a', 2],
            &[0x82, 0x91, 1, 1, 0x91, 1, 2],
            &[0x82, 0x81, 1, 2, 3, 0x81, 1, 2, 4],
            &[0x82, 0x82, 1, 2, 3, 4, 1, 0x82, 3, 4, 1, 2, 2],
        ] {
            assert!(matches!(
                service.process_report(false, b"room", report, 77, None, 0),
                Err(ServiceFault::Native(_))
            ));
        }
    }
    #[test]
    fn prepo_capacity_changes_numeric_duplicate_acceptance() {
        let service = service(1);
        let small = [
            0x8a, 1, 1, 0xcb, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0,
            8, 0, 9, 0,
        ];
        assert!(matches!(
            service.process_report(false, b"room", &small, 77, None, 0),
            Err(ServiceFault::Native(_))
        ));
        let mut large = small.to_vec();
        large[0] = 0x8b;
        large.extend([10, 0]);
        assert_eq!(
            service
                .process_report(false, b"room", &large, 77, None, 0)
                .unwrap(),
            (101 << 9) | 129
        );
        for report in [
            &[
                0x8b, 0xa1, b'a', 1, 0xa1, b'a', 2, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0,
                10, 0,
            ][..],
            &[
                0x8b, 0x81, 1, 2, 1, 0x81, 0xcc, 1, 2, 2, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0,
                10, 0, 11, 0,
            ],
        ] {
            assert!(matches!(
                sdk_report(service.clone(), false, b"room", report),
                jinnxd_ipc::DispatchOutcome::Fault(ServiceFault::Native(_))
            ));
        }
    }
    #[test]
    fn valid_binary_extension_and_compound_keys_reach_report_sink() {
        let arp = Arc::new(ArpRegistry::new());
        let id = arp.acquire().unwrap();
        arp.set_process(id, 77, [0; 16]).unwrap();
        arp.set_launch(id, [0; 16]).unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let output = reports.clone();
        let service = PrepoService::new(
            arp,
            1,
            Arc::new(move |report| output.lock().unwrap().push(report)),
        );
        for report in [
            &[0xa1, 0xff][..],
            &[0xd4, 1, b'a'],
            &[0x81, 0x91, 1, 1],
            &[0x81, 0x81, 1, 2, 3],
            &[1, 0xc1],
        ] {
            assert_eq!(
                service
                    .process_report(false, b"room", report, 77, None, 0)
                    .unwrap(),
                0
            );
        }
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 5);
        assert_eq!(reports[0].value, rmpv::Value::Binary(vec![0xff]));
        assert_eq!(reports[1].value, rmpv::Value::Ext(1, vec![b'a']));
        assert!(reports[2].value.is_map());
        assert!(reports[3].value.is_map());
        assert_eq!(reports[4].value, rmpv::Value::from(1));
    }
    #[test]
    fn prepo_nested_marker_fails_but_raw_payload_is_retained() {
        let arp = Arc::new(ArpRegistry::new());
        let id = arp.acquire().unwrap();
        arp.set_process(id, 77, [0; 16]).unwrap();
        arp.set_launch(id, [0; 16]).unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let output = reports.clone();
        let service = PrepoService::new(
            arp,
            1,
            Arc::new(move |report| output.lock().unwrap().push(report)),
        );
        for report in [&[0x91, 0xc1][..], &[0x81, 0xa1, b'x', 0xc1][..]] {
            assert!(matches!(
                service.process_report(false, b"room", report, 77, None, 0),
                Err(ServiceFault::Native(_))
            ));
        }
        for report in [&[0xc4, 1, 0xc1, 0xc1][..], &[0xa1, 0xc1, 0xc1][..]] {
            assert_eq!(
                service
                    .process_report(false, b"room", report, 77, None, 0)
                    .unwrap(),
                0
            );
        }
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].value.as_slice(), Some(&[0xc1][..]));
        assert_eq!(reports[1].value.as_slice(), Some(&[0xc1][..]));
    }
    #[test]
    fn sdk_reports_keep_parse_faults_and_inverted_permission() {
        use jinnxd_ipc::DispatchOutcome;
        let DispatchOutcome::Reply(reply) = sdk_report(service(1), false, &[b'x'; 32], &[0xc1])
        else {
            panic!("expected ignored validation result")
        };
        assert_eq!(reply.reply.result, 0);
        assert!(matches!(
            sdk_report(service(1), false, b"room", &[0xc1]),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        let DispatchOutcome::Reply(reply) = sdk_report(service(2), true, b"room", &[0xc1]) else {
            panic!("expected system denial")
        };
        assert_eq!(reply.reply.result, (90 << 9) | 129);
        let DispatchOutcome::Reply(reply) = sdk_report(service(1), true, b"room", &[0xc0]) else {
            panic!("expected missing system PID")
        };
        assert_eq!(reply.reply.result, (101 << 9) | 129);
    }
    #[test]
    fn prepo_transmission_and_permission_queries_are_per_session() {
        let first = service(1);
        let second = service(1);
        assert_eq!(call(first.clone(), 10300, &[]).data, 0i32.to_le_bytes());
        assert_eq!(call(first.clone(), 10200, &[]).result, 0);
        assert_eq!(call(first.clone(), 10300, &[]).data, 1i32.to_le_bytes());
        assert_eq!(call(second, 10300, &[]).data, 0i32.to_le_bytes());
        assert_eq!(call(first.clone(), 40101, &[0]).result, 0);
        assert_eq!(call(first, 10300, &[]).data, 0i32.to_le_bytes());
        let denied = call(service(-1), 40100, &[]);
        assert_eq!(denied.result, (90 << 9) | 129);
        assert_eq!(denied.data, [0]);
        let denied = call(service(2), 10400, &[]);
        assert_eq!(denied.result, (90 << 9) | 129);
        assert_eq!(denied.data, 0u64.to_le_bytes());
    }
    #[test]
    fn report_validation_precedes_messagepack_and_arp_lookup() {
        let service = service(1);
        assert_eq!(
            service
                .process_report(false, b"room", &[0xc1], 77, Some([0; 16]), 0)
                .unwrap(),
            (1 << 9) | 129
        );
        assert_eq!(
            service
                .process_report(false, &[b'x'; 32], &[0xc1], 77, None, 0)
                .unwrap(),
            (1 << 9) | 129
        );
        assert_eq!(
            service
                .process_report(false, b" \n", &[0xc1], 77, None, 0)
                .unwrap(),
            (5 << 9) | 129
        );
        assert_eq!(
            service
                .process_report(false, b"room", &[], 77, None, 0)
                .unwrap(),
            (9 << 9) | 129
        );
        assert!(matches!(
            service.process_report(false, b"room", &[0xc1], 77, None, 0),
            Err(ServiceFault::Native(_))
        ));
        assert_eq!(
            service
                .process_report(false, b"room", &[0xc0], 77, None, 0)
                .unwrap(),
            (101 << 9) | 129
        );
    }
    #[test]
    fn report_callback_uses_arp_version_and_first_messagepack_value() {
        let arp = Arc::new(ArpRegistry::new());
        let id = arp.acquire().unwrap();
        arp.set_process(id, 77, [0; 16]).unwrap();
        let mut property = [0; 16];
        property[8..12].copy_from_slice(&42u32.to_le_bytes());
        arp.set_launch(id, property).unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let output = reports.clone();
        let service = PrepoService::new(
            arp,
            1,
            Arc::new(move |report| output.lock().unwrap().push(report)),
        );
        assert_eq!(
            service
                .process_report(
                    false,
                    b"room \n",
                    &[0x81, 0xa1, b'x', 7, 0xc1],
                    77,
                    Some([3; 16]),
                    0
                )
                .unwrap(),
            0
        );
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].version, 42);
        assert_eq!(reports[0].pid, Some(77));
        assert_eq!(reports[0].application_id, None);
        assert_eq!(reports[0].user_id, Some([3; 16]));
        assert_eq!(reports[0].room, "room");
        assert_eq!(
            reports[0].value,
            rmpv::Value::Map(vec![(rmpv::Value::from("x"), rmpv::Value::from(7))])
        );
    }
}
