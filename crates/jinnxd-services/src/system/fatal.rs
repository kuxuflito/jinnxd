//! Fatal reporting uses loaded process metadata and the receiving thread's Break.
use crate::filesystem::LoadedPrograms;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{fmt::Write, sync::Arc};
pub type FatalSink = Arc<dyn Fn(&str) + Send + Sync>;
pub struct FatalService {
    programs: Arc<LoadedPrograms>,
    sink: FatalSink,
}
impl FatalService {
    pub fn new(programs: Arc<LoadedPrograms>, sink: FatalSink) -> Self {
        Self { programs, sink }
    }
}
impl Service for FatalService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 2).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            let result = u64::from_le_bytes(
                c.data
                    .get(..8)
                    .ok_or_else(|| native("short Fatal result"))?
                    .try_into()
                    .unwrap(),
            ) as u32;
            let policy = if c.command_id == 0 {
                0
            } else {
                c.u32(8).map_err(|_| native("short Fatal policy"))? as i32
            };
            if c.message.special_header_word().is_none() {
                return Err(native("missing Fatal handle descriptor"));
            }
            let pid = c.message.pid().unwrap_or(0);
            let view = if c.command_id == 2 {
                let buffer = c
                    .message
                    .buffers(jinnxd_ipc::BufferKind::Send)
                    .next()
                    .ok_or_else(|| native("missing Fatal send descriptor"))?;
                // The HLE span length is cast to a signed integer before validation.
                let size = usize::try_from(buffer.size as i32)
                    .map_err(|_| native("negative Fatal span length"))?;
                Some(crate::receiving_host(c.host)?.acquire_writable_region(buffer.address, size)?)
            } else {
                None
            };
            let program = self
                .programs
                .get(pid)
                .ok_or_else(|| native("missing Fatal process metadata"))?;
            let policy_text = match policy {
                0 => "ErrorReportAndErrorScreen".into(),
                1 => "ErrorReport".into(),
                2 => "ErrorScreen".into(),
                value => value.to_string(),
            };
            let mut report = format!(
                "\nErrorReport log:\n\tTitleId: {:016x}\n\tPid: {pid}\n\tResultCode: {}-{:04}\n\tFatalPolicy: {policy_text}\n",
                program.program_id,
                (result & 0x1ff) + 2000,
                (result >> 9) & 0x3fff
            );
            if let Some(view) = view.as_ref().filter(|view| view.size() != 0) {
                let is64 = program.metadata.view().is_64_bit();
                let mut context = [0; 584];
                let context = &mut context[..if is64 { 584 } else { 224 }];
                view.read(0, context)?;
                append_context(&mut report, context, is64)?;
            }
            if cfg!(windows) {
                report = report.replace('\n', "\r\n");
            }
            (self.sink)(&report);
            // The acquired read-only view remains alive across reporting and Break.
            crate::receiving_host(c.host)?.break_current_process(u64::from(result))?;
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn append_context(report: &mut String, bytes: &[u8], is64: bool) -> Result<(), ServiceFault> {
    let width = if is64 { 8 } else { 4 };
    let register_count = if is64 { 29 } else { 11 };
    let stack_offset = if is64 { 304 } else { 84 };
    let start_offset = if is64 { 560 } else { 216 };
    let count_offset = if is64 { 576 } else { 212 };
    let word = |offset: usize| {
        let mut value = [0; 8];
        value[..width].copy_from_slice(&bytes[offset..offset + width]);
        u64::from_le_bytes(value)
    };
    let count = u32::from_le_bytes(bytes[count_offset..count_offset + 4].try_into().unwrap());
    report.push_str("CPU Context:\n");
    if is64 {
        writeln!(report, "\tStartAddress: 0x{:016x}", word(start_offset)).unwrap();
    } else {
        // The 32-bit process report prints the literal address 0x16.
        report.push_str("\tStartAddress: 0x16\n");
    }
    writeln!(report, "\tRegisterSetFlags: {}", word(start_offset + width)).unwrap();
    if count > 0 {
        report.push_str("\tStackTrace:\n");
        for index in 0..count {
            if index >= 32 {
                return Err(native("Fatal stack trace out of range"));
            }
            writeln!(
                report,
                "\t\t0x{:016x}",
                word(stack_offset + index as usize * width)
            )
            .unwrap();
        }
    }
    report.push_str("\tRegisters:\n");
    for index in 0..register_count {
        writeln!(report, "\t\tX[{index:02}]:\t0x{:016x}", word(index * width)).unwrap();
    }
    report.push('\n');
    let names: &[&str] = if is64 {
        &[
            "FP", "LR", "SP", "PC", "PState", "Afsr0", "Afsr1", "Esr", "Far",
        ]
    } else {
        // Both FP and IP are labeled FP in the report.
        &[
            "FP", "FP", "SP", "LR", "PC", "PState", "Afsr0", "Afsr1", "Esr", "Far",
        ]
    };
    for (index, name) in names.iter().enumerate() {
        writeln!(
            report,
            "\t\t{name}:\t0x{:016x}",
            word((register_count + index) * width)
        )
        .unwrap();
    }
    Ok(())
}
#[cfg(test)]
mod tests;
