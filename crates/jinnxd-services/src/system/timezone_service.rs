use super::{
    time::{SteadyClockTimePoint, TimeState},
    timezone::{TimeZoneError, TimeZoneRule},
};
use crate::filesystem::ContentAccess;
use jinnxd_content::partition::{PartitionArchive, PartitionLimits};
use jinnxd_filesystem::{FileSystem, PartitionFileSystem};
use jinnxd_ipc::ServiceFault;
use std::{
    io::Cursor,
    sync::{Arc, Mutex},
};
pub const TIME_ZONE_NOT_FOUND: u32 = (989 << 9) | 116;
pub const LOCATION_NAME_TOO_LONG: u32 = (801 << 9) | 116;
const TITLE: u64 = 0x010000000000080e;
#[derive(Debug)]
pub enum TimeZoneFailure {
    Result(u32),
    Fault(ServiceFault),
}
impl From<ServiceFault> for TimeZoneFailure {
    fn from(fault: ServiceFault) -> Self {
        Self::Fault(fault)
    }
}
impl From<TimeZoneError> for TimeZoneFailure {
    fn from(error: TimeZoneError) -> Self {
        match error {
            TimeZoneError::Result(code) => Self::Result(code),
            TimeZoneError::Native(message) => Self::Fault(native(message)),
        }
    }
}
struct TimeZoneData {
    initialized: bool,
    location: String,
    rule: TimeZoneRule,
    version: [u8; 16],
    count: u32,
    updated: SteadyClockTimePoint,
    names: Vec<String>,
}
pub struct TimeZoneState {
    content: Arc<ContentAccess>,
    data: Mutex<TimeZoneData>,
}
fn native(message: &str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message.to_owned())))
}
fn file_bytes(fs: &dyn jinnxd_filesystem::FileSystem, path: &str) -> Result<Vec<u8>, ServiceFault> {
    let file = fs
        .open_file(path, jinnxd_filesystem::OpenMode::READ)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let size = usize::try_from(file.size().map_err(|e| ServiceFault::Native(Box::new(e)))?)
        .map_err(|_| native("resource length exceeds host memory"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    bytes.resize(size, 0);
    let mut offset = 0;
    while offset < size {
        let count = file
            .read(offset as i64, &mut bytes[offset..])
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        if count == 0 {
            return Err(native("time-zone resource ended before its declared size"));
        }
        offset += count;
    }
    Ok(bytes)
}
fn text_lines(bytes: &[u8]) -> Vec<String> {
    let text = crate::text::decode_text(bytes);
    let mut lines = Vec::new();
    let mut start = 0;
    let data = text.as_bytes();
    let mut cursor = 0;
    while cursor < data.len() {
        if matches!(data[cursor], b'\n' | b'\r') {
            lines.push(text[start..cursor].to_owned());
            if data[cursor] == b'\r' && data.get(cursor + 1) == Some(&b'\n') {
                cursor += 1;
            }
            start = cursor + 1;
        }
        cursor += 1;
    }
    if start < data.len() {
        lines.push(text[start..].to_owned());
    }
    lines
}
/// Lists the installed archive's locations, or bundled IANA locations on absence.
pub fn location_names(content: &ContentAccess) -> Result<Vec<String>, ServiceFault> {
    let (fs, _) = archive(content)?;
    Ok(text_lines(&file_bytes(fs.as_ref(), "/binaryList.txt")?))
}
fn archive(content: &ContentAccess) -> Result<(Arc<dyn FileSystem>, [u8; 16]), ServiceFault> {
    if let Some(fs) = content.open_filesystem(
        TITLE,
        jinnxd_catalog::StorageId::System,
        jinnxd_content::nca::NcaContentType::Data,
    )? {
        return Ok((fs, [0; 16]));
    }
    let archive = PartitionArchive::open(
        Cursor::new(include_bytes!("../../../../assets/timezone/timezones.pfs").as_slice()),
        PartitionLimits {
            max_entries: 1024,
            max_metadata_bytes: 128 * 1024,
        },
    )
    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    let fs = Arc::new(PartitionFileSystem::new(archive));
    let version = file_bytes(fs.as_ref(), "/version.dat")?
        .try_into()
        .map_err(|_| native("invalid bundled time-zone version length"))?;
    Ok((fs, version))
}
impl TimeZoneState {
    pub fn new(content: Arc<ContentAccess>) -> Result<Self, ServiceFault> {
        let mut id = [0; 16];
        getrandom::getrandom(&mut id).map_err(|e| native(&e.to_string()))?;
        Ok(Self {
            content,
            data: Mutex::new(TimeZoneData {
                initialized: false,
                location: "UTC".into(),
                rule: TimeZoneRule::default(),
                version: [0; 16],
                count: 0,
                updated: SteadyClockTimePoint {
                    seconds: 0,
                    source_id: id,
                },
                names: vec![],
            }),
        })
    }
    pub fn initialize(&self, location: &str, steady: &TimeState) -> Result<(), ServiceFault> {
        let (fs, version) = archive(&self.content)?;
        let names = text_lines(&file_bytes(fs.as_ref(), "/binaryList.txt")?);
        let location = if names.iter().any(|name| name == location) {
            location
        } else {
            log::warn!(target: "ServiceTime", "Invalid time zone {location}; using UTC");
            "UTC"
        };
        let binary = file_bytes(fs.as_ref(), &format!("/zoneinfo/{location}"))?;
        let count = names.len() as u32;
        self.setup(location, steady.steady_point(), count, version, &binary)
            .map_err(|error| match error {
                TimeZoneFailure::Fault(fault) => fault,
                TimeZoneFailure::Result(_) => native("invalid device time-zone rule"),
            })?;
        self.data.lock().unwrap().names = names;
        Ok(())
    }
    pub fn setup(
        &self,
        location: &str,
        point: SteadyClockTimePoint,
        count: u32,
        version: [u8; 16],
        binary: &[u8],
    ) -> Result<(), TimeZoneFailure> {
        let rule = TimeZoneRule::parse(binary)?;
        let mut data = self.data.lock().unwrap();
        data.location = location.into();
        data.rule = rule;
        data.updated = point;
        data.count = count;
        data.version = version;
        data.initialized = true;
        Ok(())
    }
    pub fn device_location(&self) -> Result<String, u32> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            Ok(data.location.clone())
        } else {
            Err(super::time::UNINITIALIZED_CLOCK)
        }
    }
    pub fn location_count(&self) -> Result<u32, u32> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            Ok(data.count)
        } else {
            Err(super::time::UNINITIALIZED_CLOCK)
        }
    }
    pub fn version(&self) -> Result<[u8; 16], u32> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            Ok(data.version)
        } else {
            Err(super::time::UNINITIALIZED_CLOCK)
        }
    }
    pub fn load_names(&self, index: u32, max: u32) -> Result<Vec<String>, u32> {
        let data = self.data.lock().unwrap();
        let mut names = Vec::new();
        for name in data.names.iter().skip(index as usize).take(max as usize) {
            if name.encode_utf16().count() > 36 {
                return Err(LOCATION_NAME_TOO_LONG);
            }
            names.push(name.clone());
        }
        Ok(names)
    }
    fn binary(&self, name: &str) -> Result<Vec<u8>, TimeZoneFailure> {
        {
            let data = self.data.lock().unwrap();
            if !data.names.iter().any(|item| item == name) {
                return Err(TimeZoneFailure::Result(TIME_ZONE_NOT_FOUND));
            }
        }
        let (fs, _) = archive(&self.content)?;
        file_bytes(fs.as_ref(), &format!("/zoneinfo/{name}")).map_err(Into::into)
    }
    fn load_rule_into(&self, rule: &mut TimeZoneRule, name: &str) -> Result<(), TimeZoneFailure> {
        *rule = TimeZoneRule::default();
        let binary = self.binary(name)?;
        rule.parse_into(&binary).map_err(Into::into)
    }
    pub fn set_device(&self, name: &str) -> Result<(), TimeZoneFailure> {
        let binary = self.binary(name)?;
        self.set_rule(name, &binary)
    }
    pub fn set_rule(&self, name: &str, binary: &[u8]) -> Result<(), TimeZoneFailure> {
        let rule = TimeZoneRule::parse(binary)?;
        let mut data = self.data.lock().unwrap();
        data.location = name.into();
        data.rule = rule;
        Ok(())
    }
    pub fn calendar(&self, time: i64) -> Result<[u8; 32], TimeZoneError> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            data.rule.to_calendar(time)
        } else {
            Err(super::time::UNINITIALIZED_CLOCK.into())
        }
    }
    pub fn posix(&self, calendar: &[u8]) -> Result<i64, TimeZoneError> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            data.rule.to_posix(calendar)
        } else {
            Err(super::time::UNINITIALIZED_CLOCK.into())
        }
    }
    pub fn updated_time(&self) -> Result<SteadyClockTimePoint, u32> {
        let data = self.data.lock().unwrap();
        if data.initialized {
            Ok(data.updated)
        } else {
            Err(super::time::UNINITIALIZED_CLOCK)
        }
    }
}

pub struct TimeZoneService {
    pub state: Arc<TimeZoneState>,
    pub writable: bool,
    pub glue: bool,
}
fn descriptor(
    c: &jinnxd_ipc::RequestContext<'_>,
    kind: jinnxd_ipc::BufferKind,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    c.message
        .buffers(kind)
        .next()
        .map(|b| jinnxd_ipc::BufferRange {
            address: b.address,
            size: b.size,
        })
        .ok_or_else(|| native("missing time-zone map-alias descriptor"))
}
fn read_memory(
    c: &mut jinnxd_ipc::RequestContext<'_>,
    range: jinnxd_ipc::BufferRange,
) -> Result<Vec<u8>, ServiceFault> {
    let len = usize::try_from(range.size).map_err(|_| native("time-zone array length"))?;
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
fn write_memory(
    c: &mut jinnxd_ipc::RequestContext<'_>,
    address: u64,
    bytes: &[u8],
) -> Result<(), ServiceFault> {
    c.host.write(address, bytes).map_err(ServiceFault::Host)
}
fn name(c: &jinnxd_ipc::RequestContext<'_>) -> Result<String, ServiceFault> {
    let bytes = &c.data[..c.data.len().min(36)];
    let length = bytes.iter().position(|b| *b == 0).unwrap_or(36);
    let bytes = bytes
        .get(..length)
        .ok_or_else(|| native("short inlined time-zone location"))?;
    Ok(bytes
        .iter()
        .map(|b| if *b < 128 { char::from(*b) } else { '?' })
        .collect())
}
fn location_bytes(name: &str) -> Vec<u8> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.resize(
        bytes.len() + 36usize.saturating_sub(name.encode_utf16().count()),
        0,
    );
    bytes
}
fn rule_output(
    c: &jinnxd_ipc::RequestContext<'_>,
    caller: &str,
) -> Result<jinnxd_ipc::BufferRange, ServiceFault> {
    let range = descriptor(c, jinnxd_ipc::BufferKind::Receive)?;
    check_rule_size(range.size, caller)?;
    Ok(range)
}
/// Rejects an unexpected rule buffer size after logging its value.
fn check_rule_size(size: u64, caller: &str) -> Result<(), ServiceFault> {
    if size != 0x4000 {
        log::error!(
            target: "ServiceTime",
            "{caller}: TimeZoneRule buffer size is 0x{size:x} (expected 0x4000)"
        );
        return Err(native("time-zone rule size must be 0x4000"));
    }
    Ok(())
}
fn edit_rule(
    c: &mut jinnxd_ipc::RequestContext<'_>,
    range: jinnxd_ipc::BufferRange,
    edit: impl FnOnce(&mut TimeZoneRule) -> Result<(), TimeZoneFailure>,
) -> Result<(), TimeZoneFailure> {
    let mut region =
        crate::receiving_host(c.host)?.acquire_writable_region(range.address, 0x4000)?;
    let result = (|| {
        let mut original = vec![0; 0x4000];
        region.read(0, &mut original)?;
        let mut rule = TimeZoneRule::decode(&original);
        let result = edit(&mut rule);
        region.write(0, rule.encode())?;
        result
    })();
    // Commit writes even when editing fails. A writeback failure replaces an
    // earlier parse/load failure.
    region.commit()?;
    result
}
impl TimeZoneService {
    fn execute(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> Result<Vec<u8>, TimeZoneFailure> {
        let mut data = Vec::new();
        match c.command_id {
            0 => {
                data = location_bytes(
                    &self
                        .state
                        .device_location()
                        .map_err(TimeZoneFailure::Result)?,
                )
            }
            1 => {
                if !self.writable {
                    return Err(TimeZoneFailure::Result(super::time::PERMISSION_DENIED));
                }
                if !self.glue {
                    return Err(TimeZoneFailure::Result(super::time::NOT_IMPLEMENTED));
                }
                self.state.set_device(&name(c)?)?;
            }
            2 => {
                if let Ok(count) = self.state.location_count() {
                    data.extend(count.to_le_bytes());
                }
            }
            3 if self.glue => {
                let index = c.u32(0).map_err(|_| native("short time-zone list index"))?;
                let range = descriptor(c, jinnxd_ipc::BufferKind::Receive)?;
                let names = self
                    .state
                    .load_names(index, (range.size as u32) / 36)
                    .map_err(TimeZoneFailure::Result)?;
                for (i, item) in names.iter().enumerate() {
                    let length = item.encode_utf16().count();
                    if length > 36 {
                        return Err(TimeZoneFailure::Result(LOCATION_NAME_TOO_LONG));
                    }
                    let bytes: Vec<_> = item
                        .encode_utf16()
                        .map(|u| if u < 128 { u as u8 } else { b'?' })
                        .collect();
                    write_memory(c, range.address + i as u64 * 36, &bytes)?;
                    crate::fill_with_zeros(
                        c.host,
                        range.address + i as u64 * 36 + length as u64,
                        (36 - length) as i32,
                    )?;
                }
                data.extend((names.len() as u32).to_le_bytes());
            }
            4 if self.glue => {
                let range = rule_output(c, "LoadTimeZoneRule")?;
                let name = name(c)?;
                edit_rule(c, range, |rule| self.state.load_rule_into(rule, &name))?;
            }
            3 | 4 | 20 => return Err(TimeZoneFailure::Result(super::time::NOT_IMPLEMENTED)),
            5 => data.extend(self.state.version().map_err(TimeZoneFailure::Result)?),
            6 => {
                let name = self
                    .state
                    .device_location()
                    .map_err(TimeZoneFailure::Result)?;
                let point = self.state.updated_time().map_err(TimeZoneFailure::Result)?;
                data = location_bytes(&name);
                data.extend([0; 4]);
                data.extend(point.seconds.to_le_bytes());
                data.extend(point.source_id);
            }
            7 => {
                if !self.writable {
                    return Err(TimeZoneFailure::Result(super::time::PERMISSION_DENIED));
                }
                let range = c.input_buffer(0);
                let name = name(c)?;
                let binary = read_memory(c, range)?;
                self.state.set_rule(&name, &binary)?;
            }
            8 => {
                let input = c.input_buffer(0);
                let output = rule_output(c, "ParseTimeZoneBinary")?;
                let binary = read_memory(c, input)?;
                edit_rule(c, output, |rule| {
                    rule.parse_into(&binary).map_err(Into::into)
                })?;
            }
            100 => {
                let time = i64::from_le_bytes(
                    c.data
                        .get(..8)
                        .ok_or_else(|| native("short POSIX time"))?
                        .try_into()
                        .unwrap(),
                );
                let range = descriptor(c, jinnxd_ipc::BufferKind::Send)?;
                check_rule_size(range.size, "ToCalendarTime")?;
                let rule = TimeZoneRule::decode(&read_memory(c, range)?);
                data.extend(rule.to_calendar(time).map_err(TimeZoneFailure::from)?);
            }
            101 => {
                let time = i64::from_le_bytes(
                    c.data
                        .get(..8)
                        .ok_or_else(|| native("short POSIX time"))?
                        .try_into()
                        .unwrap(),
                );
                data.extend(self.state.calendar(time).map_err(TimeZoneFailure::from)?);
            }
            201 | 202 => {
                let range = if c.command_id == 201 {
                    Some(descriptor(c, jinnxd_ipc::BufferKind::Send)?)
                } else {
                    None
                };
                let calendar: [u8; 8] = c
                    .data
                    .get(..8)
                    .ok_or_else(|| native("short calendar time"))?
                    .try_into()
                    .unwrap();
                let posix = if let Some(range) = range {
                    check_rule_size(range.size, "ToPosixTime")?;
                    TimeZoneRule::decode(&read_memory(c, range)?).to_posix(&calendar)
                } else {
                    self.state.posix(&calendar)
                }
                .map_err(TimeZoneFailure::from)?;
                let output = c
                    .receive_buffers
                    .first()
                    .ok_or_else(|| native("missing time-zone receive-list descriptor"))?;
                write_memory(c, output.address, &posix.to_le_bytes())?;
                data.extend(1u32.to_le_bytes());
            }
            _ => unreachable!(),
        }
        Ok(data)
    }
}
impl jinnxd_ipc::Service for TimeZoneService {
    fn command(&self, protocol: jinnxd_ipc::Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        (protocol == jinnxd_ipc::Protocol::Cmif
            && (matches!(id, 0..=4 | 100 | 101 | 201 | 202)
                || (!self.glue && matches!(id, 5..=8 | 20))))
        .then(jinnxd_ipc::CommandSpec::default)
    }
    fn dispatch(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        match self.execute(c) {
            Ok(data) => jinnxd_ipc::ServiceReply {
                data,
                ..Default::default()
            },
            Err(TimeZoneFailure::Result(result)) => jinnxd_ipc::ServiceReply {
                result,
                ..Default::default()
            },
            Err(TimeZoneFailure::Fault(fault)) => jinnxd_ipc::ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
#[cfg(test)]
mod retained_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::{call, content, descriptor_call};
    use jinnxd_ipc::{DispatchOutcome, Service};
    fn service(initialized: bool, writable: bool, glue: bool) -> Arc<TimeZoneService> {
        let state = Arc::new(TimeZoneState::new(content()).unwrap());
        if initialized {
            state
                .initialize(
                    "UTC",
                    &TimeState::new(
                        &crate::tests::fixture_wake(),
                        Arc::new(jinnxd_kernel::SharedMemory::new(
                            jinnxd_kernel::MemoryPages::new(0x1000).unwrap(),
                            0,
                            jinnxd_kernel::Permission::None,
                            jinnxd_kernel::Permission::Read,
                        )),
                        Arc::new(|| (99, 1)),
                        100,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        Arc::new(TimeZoneService {
            state,
            writable,
            glue,
        })
    }
    #[test]
    fn glue_location_list_keeps_zero_fill_tail_sentinel() {
        let (outcome, memory) = descriptor_call(
            service(true, false, true),
            3,
            &0u32.to_le_bytes(),
            &[],
            &[],
            &[(0x100, 36)],
            &[],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected location list")
        };
        assert_eq!(response.reply.data, 1u32.to_le_bytes());
        let mut bytes = [0; 36];
        memory.0.read(0x100, &mut bytes).unwrap();
        assert_eq!(&bytes[..3], b"UTC");
        assert_eq!(&bytes[3..35], &[0; 32]);
        assert_eq!(bytes[35], 0xa5);
    }
    #[test]
    fn glue_location_list_keeps_zero_prefix_before_mapping_fault() {
        let (outcome, memory) = descriptor_call(
            service(true, false, true),
            3,
            &0u32.to_le_bytes(),
            &[],
            &[],
            &[(0xffed, 36)],
            &[],
        );
        assert!(matches!(
            outcome,
            DispatchOutcome::Fault(ServiceFault::Host(1))
        ));
        let mut bytes = [0; 19];
        memory.0.read(0xffed, &mut bytes).unwrap();
        assert_eq!(&bytes[..3], b"UTC");
        assert_eq!(&bytes[3..], &[0; 16]);
    }
    #[test]
    fn psc_location_set_permission_precedes_input() {
        let uninitialized = service(false, false, false);
        let reply = call(uninitialized.clone(), 2, &[]);
        assert_eq!(reply.result, 0);
        assert!(reply.data.is_empty());
        assert_eq!(
            call(uninitialized, 1, &[]).result,
            super::super::time::PERMISSION_DENIED
        );
        assert_eq!(
            call(service(false, true, false), 1, &[]).result,
            super::super::time::NOT_IMPLEMENTED
        );
        let reply = call(service(true, false, false), 0, &[]);
        assert_eq!(reply.data.len(), 36);
        assert_eq!(&reply.data[..4], b"UTC\0");
    }
    #[test]
    fn bundled_utc_converts_negative_timestamp() {
        let service = service(true, false, false);
        let reply = call(service, 101, &(-1i64).to_le_bytes());
        assert_eq!(reply.result, 0);
        assert_eq!(&reply.data[..7], &[0xb1, 7, 12, 31, 23, 59, 59]);
    }
    #[test]
    fn bundled_rule_is_exported_to_guest_memory() {
        let (outcome, memory) = super::retained_tests::native_descriptor_call(
            service(true, false, true),
            4,
            b"Asia/Kathmandu\0",
            &[],
            &[],
            &[(0x4000, 0x4000)],
            &[],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected exported time-zone rule")
        };
        assert_eq!(response.reply.result, 0);
        let mut bytes = vec![0; 0x4000];
        memory.view.read(0x4000, &mut bytes).unwrap();
        let calendar = TimeZoneRule::decode(&bytes)
            .to_calendar(3_155_760_000)
            .unwrap();
        assert_eq!(&calendar[28..32], &20_700i32.to_le_bytes());
    }
    #[test]
    fn short_nul_location_is_accepted_before_binary_read() {
        let service = service(true, true, false);
        let state = service.state.clone();
        let mut binary = vec![0; 44];
        binary[36..40].copy_from_slice(&1i32.to_be_bytes());
        binary[40..44].copy_from_slice(&1i32.to_be_bytes());
        binary.extend([0; 7]);
        let (outcome, _) = descriptor_call(
            service,
            7,
            &[0],
            &[],
            &[(0x100, binary.len() as u32)],
            &[],
            &[(0x100, &binary)],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected short-name result")
        };
        assert_eq!(response.reply.result, 0);
        assert_eq!(state.device_location().unwrap(), "");
    }
    #[test]
    fn invalid_timezone_binary_clears_guest_rule_before_failure() {
        let parse_service = service(false, false, false);
        let mut binary = [0; 44];
        binary[36..40].copy_from_slice(&128i32.to_be_bytes());
        let (outcome, memory) = super::retained_tests::native_descriptor_call(
            parse_service as Arc<dyn Service>,
            8,
            &[],
            &[],
            &[(0x100, 44)],
            &[(0x4000, 0x4000)],
            &[(0x100, &binary)],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected parse result")
        };
        assert_eq!(response.reply.result, (903 << 9) | 116);
        let mut rule = vec![1; 0x4000];
        memory.view.read(0x4000, &mut rule).unwrap();
        assert!(rule.iter().all(|byte| *byte == 0));
        let mut partial = vec![0; 44];
        partial[32..36].copy_from_slice(&2i32.to_be_bytes());
        partial[36..40].copy_from_slice(&1i32.to_be_bytes());
        partial[40..44].copy_from_slice(&1i32.to_be_bytes());
        partial.extend(3600i64.to_be_bytes());
        partial.extend(7200i64.to_be_bytes());
        partial.extend([0, 2, 0, 0, 0, 0, 0, 0, 0]);
        let (outcome, memory) = super::retained_tests::native_descriptor_call(
            service(false, false, false),
            8,
            &[],
            &[],
            &[(0x100, partial.len() as u32)],
            &[(0x4000, 0x4000)],
            &[(0x100, &partial)],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected partial parse result")
        };
        assert_eq!(response.reply.result, (903 << 9) | 116);
        memory.view.read(0x4000, &mut rule).unwrap();
        assert_eq!(&rule[..12], &[2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&rule[16..24], &3600i64.to_le_bytes());
        assert_eq!(&rule[24..32], &7200i64.to_le_bytes());
        assert_eq!(&rule[8016..8018], &[0, 1]);
        let mut native_binary = vec![0; 44];
        native_binary[24..28].copy_from_slice(&1i32.to_be_bytes());
        native_binary[36..40].copy_from_slice(&1i32.to_be_bytes());
        native_binary[40..44].copy_from_slice(&1i32.to_be_bytes());
        native_binary.extend([0; 7]);
        native_binary.push(1);
        let (outcome, memory) = super::retained_tests::native_descriptor_call(
            service(false, false, false),
            8,
            &[],
            &[],
            &[(0x100, native_binary.len() as u32)],
            &[(0x4000, 0x4000)],
            &[(0x100, &native_binary)],
        );
        assert!(matches!(
            outcome,
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        memory.view.read(0x4000, &mut rule).unwrap();
        assert_eq!(&rule[4..12], &[1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(rule[9016 + 12], 1);
    }
}
