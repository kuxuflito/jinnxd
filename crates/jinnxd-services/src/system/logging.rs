use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
use std::sync::{Arc, Mutex};
#[derive(Default, Clone, Debug, Eq, PartialEq)]
pub struct GuestLog {
    pub message: String,
    pub line: i32,
    pub filename: String,
    pub function: String,
    pub module: String,
    pub thread: String,
    pub drop_count: i64,
    pub time: i64,
    pub program_name: String,
    pub severity: u8,
}
/// Formats a guest log packet for the `Guest::ServiceLm` event.
impl std::fmt::Display for GuestLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let nl = crate::text::NEW_LINE;
        let severity = match self.severity {
            0 => "Trace".to_owned(),
            1 => "Info".to_owned(),
            2 => "Warn".to_owned(),
            3 => "Error".to_owned(),
            4 => "Fatal".to_owned(),
            other => other.to_string(),
        };
        write!(f, "Guest Log:\n  Log level: {severity}{nl}")?;
        if self.time > 0 {
            write!(f, "    Time: {}s{nl}", self.time)?;
        }
        if self.drop_count > 0 {
            write!(f, "    DropCount: {}{nl}", self.drop_count)?;
        }
        for (name, value) in [
            ("ProgramName", &self.program_name),
            ("Module", &self.module),
            ("Thread", &self.thread),
            ("Filename", &self.filename),
        ] {
            if !value.is_empty() {
                write!(f, "    {name}: {value}{nl}")?;
            }
        }
        if self.line > 0 {
            write!(f, "    Line: {}{nl}", self.line)?;
        }
        if !self.function.is_empty() {
            write!(f, "    Function: {}{nl}", self.function)?;
        }
        if !self.message.is_empty() {
            write!(f, "    Message: {}{nl}", self.message)?;
        }
        Ok(())
    }
}
pub type LogSink = Arc<dyn Fn(GuestLog) + Send + Sync>;
pub struct LogState {
    destination: Mutex<u32>,
    sink: LogSink,
}
pub struct LogService {
    state: Arc<LogState>,
}
impl LogService {
    pub fn new(sink: LogSink) -> Self {
        Self {
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink,
            }),
        }
    }
}
impl Service for LogService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(|| CommandSpec {
            input_size: Some(0),
            send_pid: true,
            output_objects: 1,
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(Arc::new(LoggerService {
                state: self.state.clone(),
                pid: context.message.pid().unwrap_or(0),
                packet: Mutex::new(GuestLog::default()),
            }))],
            ..Default::default()
        }
    }
}
pub struct LoggerService {
    state: Arc<LogState>,
    pid: u64,
    packet: Mutex<GuestLog>,
}
impl LoggerService {
    pub fn log_packet(&self, message: &mut [u8]) -> Result<(), jinnxd_ipc::ServiceFault> {
        if self.set_process_id(message)? {
            self.log_impl(message)?;
        }
        Ok(())
    }
    fn set_process_id(&self, message: &mut [u8]) -> Result<bool, jinnxd_ipc::ServiceFault> {
        if message.len() < 24 {
            return Err(log_fault());
        }
        let size = u32::from_le_bytes(message[20..24].try_into().unwrap());
        if size.wrapping_add(24) != message.len() as u32 {
            log::warn!(
                target: "ServiceLm",
                "SetProcessId: Invalid message size (expected 0x{:X} but got 0x{:X}).",
                size.wrapping_add(24),
                message.len()
            );
            return Ok(false);
        }
        message[..8].copy_from_slice(&self.pid.to_le_bytes());
        Ok(true)
    }
    fn log_impl(&self, message: &[u8]) -> Result<(), jinnxd_ipc::ServiceFault> {
        let head = message[16] & 1 != 0;
        let mut tail = message[16] & 2 != 0;
        let mut packet = self.packet.lock().unwrap();
        packet.severity = message[18];
        let mut data = &message[24..];
        while !data.is_empty() {
            let Some(key) = uleb(&mut data) else {
                tail = true;
                break;
            };
            let Some(size) = uleb(&mut data) else {
                tail = true;
                break;
            };
            match key {
                0 => {
                    take(&mut data, size)?;
                }
                1 => {}
                3 => {
                    if data.len() < 4 {
                        packet.line = 0;
                        tail = true;
                        break;
                    }
                    packet.line = i32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap());
                }
                8 | 9 => {
                    if data.len() < 8 {
                        if key == 8 {
                            packet.drop_count = 0;
                        } else {
                            packet.time = 0;
                        }
                        tail = true;
                        break;
                    }
                    let value = i64::from_le_bytes(take(&mut data, 8)?.try_into().unwrap());
                    if key == 8 {
                        packet.drop_count = value;
                    } else {
                        packet.time = value;
                    }
                }
                2 | 4 | 5 | 6 | 7 | 10 => {
                    let clamped_size = (data.len() as u32).min(size as u32) as i32;
                    let text = String::from_utf8_lossy(take(&mut data, clamped_size)?)
                        .trim_end()
                        .to_owned();
                    match key {
                        2 => {
                            if head && tail {
                                packet.message = text;
                            } else {
                                packet.message.push_str(&text);
                                if packet.message.encode_utf16().count() >= 5000 {
                                    tail = true;
                                }
                            }
                        }
                        4 => packet.filename = text,
                        5 => packet.function = text,
                        6 => packet.module = text,
                        7 => packet.thread = text,
                        10 => packet.program_name = text,
                        _ => unreachable!(),
                    }
                }
                _ => {}
            }
        }
        if tail {
            let complete = packet.clone();
            drop(packet);
            (self.state.sink)(complete);
            *self.packet.lock().unwrap() = GuestLog::default();
        }
        Ok(())
    }
}
fn log_fault() -> jinnxd_ipc::ServiceFault {
    jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "guest log packet truncated",
    )))
}
fn take<'a>(data: &mut &'a [u8], size: i32) -> Result<&'a [u8], jinnxd_ipc::ServiceFault> {
    let size = usize::try_from(size).map_err(|_| log_fault())?;
    if size > data.len() {
        return Err(log_fault());
    }
    let (value, rest) = data.split_at(size);
    *data = rest;
    Ok(value)
}
fn uleb(data: &mut &[u8]) -> Option<i32> {
    let mut result = 0i32;
    let mut count = 0u32;
    loop {
        let (&byte, rest) = data.split_first()?;
        *data = rest;
        result = result.wrapping_add(i32::from(byte & 0x7f).wrapping_shl(7u32.wrapping_mul(count)));
        count = count.wrapping_add(1);
        if byte & 0x80 == 0 {
            return Some(result);
        }
    }
}
impl Service for LoggerService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif || id > 1 {
            return None;
        }
        Some(CommandSpec {
            input_size: Some(if id == 0 { 0 } else { 4 }),
            buffers: if id == 0 {
                vec![jinnxd_ipc::BufferArgument {
                    input: true,
                    transport: jinnxd_ipc::BufferTransport::Auto {
                        mode: 0,
                        fixed_size: None,
                    },
                }]
            } else {
                vec![]
            },
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            if c.command_id == 1 {
                *self.state.destination.lock().unwrap() = c.u32(0).map_err(|_| log_fault())?;
                return Ok(());
            }
            let range = c
                .buffers
                .first()
                .copied()
                .unwrap_or_else(|| c.input_buffer(0));
            // Generated SDK writable-span marshalling narrows the length before
            // obtaining the guest region. Reject oversized spans before allocation.
            let size = i32::try_from(range.size).map_err(|_| {
                jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::other(
                    "SDK span length exceeds Int32",
                )))
            })? as usize;
            let mut region =
                crate::receiving_host(c.host)?.acquire_writable_region(range.address, size)?;
            // The writable span is disposed on both handler success and exception.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut bytes = vec![0; size];
                region.read(0, &mut bytes)?;
                if self.set_process_id(&mut bytes)? {
                    region.write(0, &bytes[..8])?;
                    self.log_impl(&bytes)?;
                }
                Ok::<(), jinnxd_ipc::ServiceFault>(())
            }));
            region.commit()?;
            match result {
                Ok(result) => result,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        })();
        if let Err(error) = result {
            r.fault = Some(error);
        }
        r
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn packet(flags: u8, message: &str) -> Vec<u8> {
        let mut bytes = vec![0; 24];
        bytes[16] = flags;
        bytes[18] = 2;
        let payload = [vec![2, message.len() as u8], message.as_bytes().to_vec()].concat();
        bytes[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend(payload);
        bytes
    }
    #[test]
    fn guest_logs_trim_and_accumulate_until_tail() {
        let output = Arc::new(Mutex::new(Vec::new()));
        let sink = output.clone();
        let service = LoggerService {
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink: Arc::new(move |packet| sink.lock().unwrap().push(packet)),
            }),
            pid: 0x52,
            packet: Mutex::new(GuestLog::default()),
        };
        let mut head = packet(1, "hello ");
        service.log_packet(&mut head).unwrap();
        assert!(output.lock().unwrap().is_empty());
        assert_eq!(&head[..8], &0x52u64.to_le_bytes());
        service.log_packet(&mut packet(2, "world\n")).unwrap();
        assert_eq!(output.lock().unwrap()[0].message, "helloworld");
        service.log_packet(&mut packet(3, "next")).unwrap();
        assert_eq!(output.lock().unwrap()[1].message, "next");
    }
    #[test]
    fn invalid_log_size_keeps_packet_and_pid() {
        let output = Arc::new(Mutex::new(Vec::new()));
        let sink = output.clone();
        let service = LoggerService {
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink: Arc::new(move |packet| sink.lock().unwrap().push(packet)),
            }),
            pid: 0x52,
            packet: Mutex::new(GuestLog::default()),
        };
        let mut head = packet(1, "prefix");
        service.log_packet(&mut head).unwrap();
        let mut bad = packet(2, "bad");
        bad[20..24].copy_from_slice(&999u32.to_le_bytes());
        service.log_packet(&mut bad).unwrap();
        assert_eq!(&bad[..8], &0u64.to_le_bytes());
        service.log_packet(&mut packet(2, "suffix")).unwrap();
        assert_eq!(output.lock().unwrap()[0].message, "prefixsuffix");
    }
    #[test]
    fn log_strings_clamp_but_start_chunks_can_fault() {
        let output = Arc::new(Mutex::new(Vec::new()));
        let sink = output.clone();
        let service = LoggerService {
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink: Arc::new(move |packet| sink.lock().unwrap().push(packet)),
            }),
            pid: 0x52,
            packet: Mutex::new(GuestLog::default()),
        };
        let mut message = packet(3, "abc");
        message[25] = 100;
        service.log_packet(&mut message).unwrap();
        assert_eq!(output.lock().unwrap()[0].message, "abc");
        let mut start = packet(3, "abc");
        start[24] = 0;
        start[25] = 100;
        assert!(matches!(
            service.log_packet(&mut start),
            Err(jinnxd_ipc::ServiceFault::Native(_))
        ));
    }
    #[test]
    fn truncated_log_scalar_clears_field_before_emission() {
        for (key, size) in [(3, 4), (8, 8), (9, 8)] {
            let output = Arc::new(Mutex::new(Vec::new()));
            let sink = output.clone();
            let service = LoggerService {
                state: Arc::new(LogState {
                    destination: Mutex::new(1),
                    sink: Arc::new(move |packet| sink.lock().unwrap().push(packet)),
                }),
                pid: 0x52,
                packet: Mutex::new(GuestLog::default()),
            };
            let mut head = packet(1, "prefix");
            head.extend([key, size]);
            head.extend_from_slice(&9i64.to_le_bytes()[..size as usize]);
            let len = head.len() as u32 - 24;
            head[20..24].copy_from_slice(&len.to_le_bytes());
            service.log_packet(&mut head).unwrap();
            let mut tail = packet(2, "");
            tail.extend([key, size, 0]);
            let len = tail.len() as u32 - 24;
            tail[20..24].copy_from_slice(&len.to_le_bytes());
            service.log_packet(&mut tail).unwrap();
            let emitted = &output.lock().unwrap()[0];
            assert_eq!(emitted.message, "prefix");
            assert_eq!(emitted.line, 0);
            assert_eq!(emitted.drop_count, 0);
            assert_eq!(emitted.time, 0);
        }
    }
}

#[cfg(test)]
mod ipc_tests {
    use super::*;
    use jinnxd_ipc::*;
    #[derive(Default)]
    struct Host {
        bytes: Vec<u8>,
        calls: Vec<&'static str>,
    }
    impl ServiceHost for Host {
        fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
            assert_eq!(address, 0x100);
            self.calls.push("read");
            output.copy_from_slice(&self.bytes);
            Ok(())
        }
        fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
            assert_eq!(address, 0x100);
            self.calls.push("write");
            self.bytes.copy_from_slice(input);
            Ok(())
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("logger returns no sessions")
        }
    }
    fn call(size: u64, host: &mut Host) -> DispatchOutcome {
        let mut bytes = vec![0; 64];
        bytes[..4].copy_from_slice(&(4u32 | 1 << 16 | 1 << 20).to_le_bytes());
        bytes[4..8].copy_from_slice(&9u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&(size as u32).to_le_bytes());
        bytes[20..24].copy_from_slice(&0x100u32.to_le_bytes());
        bytes[24..28].copy_from_slice(&(((size >> 32) as u32) << 24).to_le_bytes());
        bytes[32..36].copy_from_slice(b"SFCI");
        let message = Message::decode(&bytes).unwrap();
        let service = Arc::new(LoggerService {
            pid: 0x52,
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink: Arc::new(|_| {}),
            }),
            packet: Mutex::new(GuestLog::default()),
        });
        let mut session = ServiceSession::new(
            service,
            ServiceProfile::Horizon,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(8, 2),
        );
        session.dispatch(&message, CmifAlignment::MessageStart, host)
    }
    #[test]
    fn oversized_log_span_faults_before_memory_access() {
        let mut host = Host::default();
        assert!(matches!(
            call(0x80000000, &mut host),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert!(host.calls.is_empty());
    }
}

#[cfg(test)]
mod retained_tests;
