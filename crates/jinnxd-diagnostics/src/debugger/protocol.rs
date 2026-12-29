use super::{BreakpointManager, DebugTarget, register_size};
use std::{io, sync::Arc};

pub(super) const MAX_PACKET: usize = 0x10000;
#[derive(Clone, Copy, Debug)]
pub struct StopNotification {
    pub thread: u64,
    pub signal: u8,
}
pub(super) struct Reply {
    pub packets: Vec<String>,
    pub detach: bool,
}
impl Reply {
    fn one(value: impl Into<String>) -> Self {
        Self {
            packets: vec![value.into()],
            detach: false,
        }
    }
}
/// What the connected client has done with guest execution.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ClientExecution {
    /// The client has neither stopped nor continued the guest.
    Untouched,
    /// The client stopped the guest and has not continued it; a client that
    /// goes away resumes it as a detach would.
    Stopped,
    /// The client continued the guest and waits for its next stop.
    Continued,
}
pub(super) struct GdbSession {
    target: Arc<dyn DebugTarget>,
    breakpoints: BreakpointManager,
    general_thread: Option<u64>,
    continue_thread: Option<u64>,
    thread_xml: String,
    execution: ClientExecution,
    /// A guest stop no client was waiting for. The guest stays stopped and
    /// the next `?` request reports it.
    held_stop: Option<StopNotification>,
}
impl GdbSession {
    pub(super) fn new(target: Arc<dyn DebugTarget>) -> Self {
        Self {
            breakpoints: BreakpointManager::new(target.clone()),
            target,
            general_thread: None,
            continue_thread: None,
            thread_xml: String::new(),
            execution: ClientExecution::Untouched,
            held_stop: None,
        }
    }
    pub(super) fn process(&mut self, command: &str) -> Reply {
        if command.len() > MAX_PACKET || !command.is_ascii() {
            return Reply::one("E01");
        }
        self.process_checked(command)
            .unwrap_or_else(|_| Reply::one("E01"))
    }
    pub(super) fn interrupt(&mut self) -> io::Result<String> {
        self.target.stop()?;
        self.execution = ClientExecution::Stopped;
        if !self
            .target
            .threads()?
            .iter()
            .any(|t| Some(t.id) == self.general_thread)
        {
            self.select_first()?;
        }
        Ok(self.stopped(2))
    }
    /// Returns the stop reply for a client that continued the guest. Any
    /// other stop is held for the next `?` request, because an all-stop
    /// client expects a stop reply only after it continues.
    pub(super) fn notify_stop(&mut self, stop: StopNotification) -> Option<String> {
        if self.execution != ClientExecution::Continued {
            self.hold_stop(stop);
            return None;
        }
        Some(self.report_stop(stop))
    }
    /// Keeps a stop for the next `?` request; the guest stays stopped.
    pub(super) fn hold_stop(&mut self, stop: StopNotification) {
        self.held_stop = Some(stop);
    }
    /// Ends a client that went away without a detach request: restores the
    /// instructions its breakpoints replaced and resumes the guest if the
    /// client left it stopped.
    pub(super) fn release(&mut self) -> io::Result<()> {
        let stopped = self.execution == ClientExecution::Stopped;
        self.execution = ClientExecution::Untouched;
        self.breakpoints.clear_all()?;
        if stopped {
            self.target.resume(None)?;
            self.held_stop = None;
        }
        Ok(())
    }
    /// Restores breakpoint instructions when the server shuts down with the
    /// session; the guest is not resumed because it is ending.
    pub(super) fn disconnect(&mut self) -> io::Result<()> {
        self.breakpoints.clear_all()
    }
    fn report_stop(&mut self, stop: StopNotification) -> String {
        self.general_thread = Some(stop.thread);
        self.continue_thread = Some(stop.thread);
        self.execution = ClientExecution::Stopped;
        self.stopped(stop.signal)
    }
    fn resume_all(&mut self) -> io::Result<()> {
        self.target.resume(None)?;
        self.continued();
        Ok(())
    }
    /// A held stop ends once the guest it describes runs again.
    fn continued(&mut self) {
        self.execution = ClientExecution::Continued;
        self.held_stop = None;
    }
    /// A completed step ran the guest and left it stopped at the stepped thread.
    fn step_stopped(&mut self, thread: u64) {
        self.general_thread = Some(thread);
        self.execution = ClientExecution::Stopped;
        self.held_stop = None;
    }
    fn stopped(&self, signal: u8) -> String {
        format!(
            "T{signal:02x}thread:{:x};",
            self.general_thread.unwrap_or(0)
        )
    }
    fn select_first(&mut self) -> io::Result<()> {
        let first = self
            .target
            .threads()?
            .first()
            .ok_or(io::ErrorKind::NotFound)?
            .id;
        self.general_thread = Some(first);
        self.continue_thread = Some(first);
        Ok(())
    }
    fn general(&self) -> io::Result<u64> {
        self.general_thread.ok_or(io::ErrorKind::NotFound.into())
    }
    fn continuing(&self) -> io::Result<u64> {
        self.continue_thread.ok_or(io::ErrorKind::NotFound.into())
    }
    fn process_checked(&mut self, command: &str) -> io::Result<Reply> {
        let Some(op) = command.chars().next() else {
            return Ok(Reply::one(""));
        };
        let rest = &command[op.len_utf8()..];
        let mut reply = match op {
            '!' if rest.is_empty() => Reply::one("OK"),
            '?' if rest.is_empty() => match self.held_stop.take() {
                Some(stop) => Reply::one(self.report_stop(stop)),
                None => {
                    self.target.stop()?;
                    self.execution = ClientExecution::Stopped;
                    self.select_first()?;
                    Reply::one(self.stopped(5))
                }
            },
            'c' | 's' => {
                if !rest.is_empty() {
                    let thread = self.continuing()?;
                    let pc = number(rest)?;
                    let register = if self.target.is_32_bit() { 15 } else { 32 };
                    let bytes = pc.to_le_bytes();
                    self.target.write_register(
                        thread,
                        register,
                        &bytes[..register_size(self.target.is_32_bit(), register).unwrap()],
                    )?;
                }
                if op == 's' {
                    let thread = self.continuing()?;
                    self.target.step(thread)?;
                    self.step_stopped(thread);
                    Reply::one(self.stopped(5))
                } else {
                    self.resume_all()?;
                    Reply::one("OK")
                }
            }
            'D' if rest.is_empty() => {
                self.breakpoints.clear_all()?;
                self.resume_all()?;
                Reply {
                    packets: vec!["OK".into()],
                    detach: true,
                }
            }
            'k' if rest.is_empty() => {
                self.breakpoints.clear_all()?;
                self.resume_all()?;
                Reply {
                    packets: vec!["".into(), "OK".into()],
                    detach: true,
                }
            }
            'g' if rest.is_empty() => {
                let thread = self.general()?;
                let mut data = Vec::new();
                for register in 0..if self.target.is_32_bit() { 66 } else { 68 } {
                    data.extend(self.target.read_register(thread, register)?);
                }
                Reply::one(hex(&data))
            }
            'G' => {
                let thread = self.general()?;
                let data = unhex(rest)?;
                let mut cursor = 0;
                for register in 0..if self.target.is_32_bit() { 66 } else { 68 } {
                    let size = register_size(self.target.is_32_bit(), register).unwrap();
                    let bytes = data
                        .get(cursor..cursor + size)
                        .ok_or(io::ErrorKind::InvalidInput)?;
                    self.target.write_register(thread, register, bytes)?;
                    cursor += size;
                }
                if cursor != data.len() {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                Reply::one("OK")
            }
            'H' => {
                let (kind, id) = rest
                    .split_at_checked(1)
                    .ok_or(io::ErrorKind::InvalidInput)?;
                let id = if id == "0" || id == "-1" {
                    self.target
                        .threads()?
                        .first()
                        .ok_or(io::ErrorKind::NotFound)?
                        .id
                } else {
                    number(id)?
                };
                if !self.target.threads()?.iter().any(|t| t.id == id) {
                    return Err(io::ErrorKind::NotFound.into());
                }
                match kind {
                    "g" => self.general_thread = Some(id),
                    "c" => self.continue_thread = Some(id),
                    _ => return Err(io::ErrorKind::InvalidInput.into()),
                }
                Reply::one("OK")
            }
            'm' => {
                let (address, length) = pair(rest, ',')?;
                let length = bounded_size(length, MAX_PACKET / 2)?;
                let mut bytes = vec![0; length];
                self.target.read_memory(number(address)?, &mut bytes)?;
                Reply::one(hex(&bytes))
            }
            'M' => {
                let (range, data) = pair(rest, ':')?;
                let (address, length) = pair(range, ',')?;
                let length = bounded_size(length, MAX_PACKET / 2)?;
                let bytes = unhex(data)?;
                if bytes.len() != length {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                self.target.write_memory(number(address)?, &bytes)?;
                Reply::one("OK")
            }
            'p' => Reply::one(hex(&self.target.read_register(
                self.general()?,
                u32::try_from(number(rest)?).map_err(invalid)?,
            )?)),
            'P' => {
                let (register, bytes) = pair(rest, '=')?;
                self.target.write_register(
                    self.general()?,
                    u32::try_from(number(register)?).map_err(invalid)?,
                    &unhex(bytes)?,
                )?;
                Reply::one("OK")
            }
            'T' => Reply::one(
                if self
                    .target
                    .threads()?
                    .iter()
                    .any(|t| number(rest).ok() == Some(t.id))
                {
                    "OK"
                } else {
                    "E00"
                },
            ),
            'Z' | 'z' => {
                let mut parts = rest.split(',');
                if parts.next() != Some("0") {
                    return Ok(Reply::one("E01"));
                }
                let address = number(parts.next().ok_or(io::ErrorKind::InvalidInput)?)?;
                let length = bounded_size(parts.next().ok_or(io::ErrorKind::InvalidInput)?, 4)?;
                if parts.next().is_some() {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                if op == 'Z' {
                    self.breakpoints.set(address, length)?;
                } else {
                    self.breakpoints.clear(address)?;
                }
                Reply::one("OK")
            }
            'q' => return self.query(rest),
            'v' if rest == "Cont?" => Reply::one("vCont;c;C;s;S"),
            'v' if rest.starts_with("Cont;") => return self.vcont(&rest[5..]),
            _ => Reply::one(""),
        };
        if reply.packets.is_empty() {
            reply.packets.push(String::new());
        }
        Ok(reply)
    }
    fn query(&mut self, rest: &str) -> io::Result<Reply> {
        let is32 = self.target.is_32_bit();
        let triple = if is32 {
            "arm-unknown-linux-android"
        } else {
            "aarch64-unknown-linux-android"
        };
        let ptrsize = if is32 { 4 } else { 8 };
        let response = match rest {
            "GDBServerVersion" => "name:jinnxd;version:0.0.0-dev;".into(),
            "HostInfo" => format!(
                "triple:{};endian:little;ptrsize:{ptrsize};hostname:{};",
                hex(triple.as_bytes()),
                hex(b"jinnxd")
            ),
            "Attached" => "1".into(),
            "ProcessInfo" => format!(
                "pid:1;cputype:{};cpusubtype:0;triple:{};ostype:unknown;vendor:none;endian:little;ptrsize:{ptrsize};",
                if is32 { "12" } else { "100000c" },
                hex(triple.as_bytes())
            ),
            "Supported" => {
                "PacketSize=10000;qXfer:features:read+;qXfer:threads:read+;vContSupported+".into()
            }
            "fThreadInfo" => format!(
                "m{}",
                self.target
                    .threads()?
                    .iter()
                    .map(|t| format!("{:x}", t.id))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            "sThreadInfo" => "l".into(),
            _ if rest.starts_with("Supported:") => {
                "PacketSize=10000;qXfer:features:read+;qXfer:threads:read+;vContSupported+".into()
            }
            _ if rest.starts_with("Rcmd,") => {
                let command = String::from_utf8(unhex(&rest[5..])?).map_err(invalid)?;
                hex(self
                    .target
                    .monitor(&command, self.general_thread)?
                    .as_bytes())
            }
            _ if rest.starts_with("ThreadExtraInfo,") => {
                let id = number(&rest[16..])?;
                let threads = self.target.threads()?;
                let t = threads
                    .iter()
                    .find(|t| t.id == id)
                    .ok_or(io::ErrorKind::NotFound)?;
                hex(if t.paused { b"Paused" } else { b"Running" })
            }
            _ if rest.starts_with("Xfer:threads:read:") => {
                let (_, range) = pair(&rest[18..], ':')?;
                let (offset, length) = pair(range, ',')?;
                let offset = usize::try_from(number(offset)?).map_err(invalid)?;
                if offset == 0 {
                    self.thread_xml = "<?xml version=\"1.0\"?><threads>\n".into();
                    for t in self.target.threads()? {
                        self.thread_xml.push_str(&format!(
                            "<thread id=\"{:x}\" name=\"{}\">{}</thread>\n",
                            t.id,
                            xml_escape(&t.name),
                            if t.paused { "Paused" } else { "Running" }
                        ));
                    }
                    self.thread_xml.push_str("</threads>");
                }
                transfer(
                    &self.thread_xml,
                    offset,
                    bounded_size(length, MAX_PACKET / 2)?,
                )
            }
            _ if rest.starts_with("Xfer:features:read:") => {
                let (feature, range) = pair(&rest[19..], ':')?;
                let (offset, length) = pair(range, ',')?;
                let Some(data) = feature_xml(feature, is32) else {
                    return Ok(Reply::one("E00"));
                };
                transfer(
                    data,
                    usize::try_from(number(offset)?).map_err(invalid)?,
                    bounded_size(length, MAX_PACKET / 2)?,
                )
            }
            _ => String::new(),
        };
        Ok(Reply::one(response))
    }
    fn vcont(&mut self, actions: &str) -> io::Result<Reply> {
        #[derive(Clone, Copy, PartialEq)]
        enum Action {
            None,
            Continue,
            Step,
            Stop,
        }
        let threads = self.target.threads()?;
        let mut assigned = threads
            .iter()
            .map(|t| (t.id, Action::None))
            .collect::<Vec<_>>();
        let mut default_continue = false;
        for raw in actions.split(';').filter(|s| !s.is_empty()).rev() {
            let op = raw.as_bytes()[0];
            let skip = if matches!(op, b'C' | b'S') {
                if raw.len() < 3 {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                number(&raw[1..3])?;
                3
            } else {
                1
            };
            let action = match op {
                b'c' | b'C' => Action::Continue,
                b's' | b'S' => Action::Step,
                b't' => Action::Stop,
                _ => Action::None,
            };
            let id = if raw.len() == skip {
                None
            } else {
                Some(number(
                    raw[skip..]
                        .strip_prefix(':')
                        .ok_or(io::ErrorKind::InvalidInput)?,
                )?)
            };
            for (thread, value) in &mut assigned {
                if id.is_none() || id == Some(*thread) {
                    *value = action;
                }
            }
            if id.is_none() && action == Action::Continue {
                default_continue = true;
            }
        }
        let mut failed = false;
        let mut stepped = Vec::new();
        for &(thread, action) in &assigned {
            if action == Action::Step {
                if self.target.step(thread).is_err() {
                    failed = true;
                } else {
                    self.step_stopped(thread);
                    stepped.push(thread);
                }
            }
        }
        if assigned.iter().all(|(_, a)| *a == Action::Continue) {
            self.resume_all()?;
        } else if !default_continue {
            for &(thread, action) in &assigned {
                if action == Action::Continue {
                    self.target.resume(Some(thread))?;
                    self.continued();
                }
            }
        }
        let mut reply = Reply::one(if failed { "E01" } else { "OK" });
        for thread in stepped {
            self.general_thread = Some(thread);
            self.continue_thread = Some(thread);
            reply.packets.push(self.stopped(5));
        }
        Ok(reply)
    }
}
fn feature_xml(name: &str, is32: bool) -> Option<&'static str> {
    Some(match name {
        "target.xml" if is32 => include_str!("xml/target32.xml"),
        "target.xml" => include_str!("xml/target64.xml"),
        "target32.xml" => include_str!("xml/target32.xml"),
        "target64.xml" => include_str!("xml/target64.xml"),
        "arm-core.xml" => include_str!("xml/arm-core.xml"),
        "arm-neon.xml" => include_str!("xml/arm-neon.xml"),
        "aarch64-core.xml" => include_str!("xml/aarch64-core.xml"),
        "aarch64-fpu.xml" => include_str!("xml/aarch64-fpu.xml"),
        _ => return None,
    })
}
fn transfer(data: &str, offset: usize, length: usize) -> String {
    if offset >= data.len() {
        return "l".into();
    }
    let end = offset.saturating_add(length).min(data.len());
    // XML chunks are binary protocol payloads: preserve UTF-8 even across byte boundaries.
    let mut out = String::from(if end == data.len() { "l" } else { "m" });
    for &byte in &data.as_bytes()[offset..end] {
        out.push(char::from(byte));
    }
    out
}
pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| {
            [
                DIGITS[(b >> 4) as usize] as char,
                DIGITS[(b & 15) as usize] as char,
            ]
        })
        .collect()
}
fn unhex(text: &str) -> io::Result<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| Ok((digit(pair[0])? << 4) | digit(pair[1])?))
        .collect()
}
fn digit(c: u8) -> io::Result<u8> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(io::ErrorKind::InvalidInput.into()),
    }
}
fn number(text: &str) -> io::Result<u64> {
    if text.is_empty() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    u64::from_str_radix(text, 16).map_err(invalid)
}
fn bounded_size(text: &str, limit: usize) -> io::Result<usize> {
    usize::try_from(number(text)?)
        .ok()
        .filter(|&n| n <= limit)
        .ok_or(io::ErrorKind::InvalidInput.into())
}
fn pair(text: &str, delimiter: char) -> io::Result<(&str, &str)> {
    text.split_once(delimiter)
        .ok_or(io::ErrorKind::InvalidInput.into())
}
fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
}
fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}
