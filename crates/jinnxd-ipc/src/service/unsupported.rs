use super::ServiceProfile;
use crate::{
    BufferDescriptor, BufferKind, BufferRange, Message, PointerDescriptor, ReceiveEntry,
    ReceivePlacement, WireError,
};
use std::fmt::{self, Write};

const RAW_LIMIT: usize = 256;
const NAME_LIMIT: usize = 256;
const FORMAT_LIMIT: usize = 16_384;

/// Numeric wire metadata only; addresses do not retain or access guest memory.
#[derive(Clone, Copy, Debug)]
pub enum CapturedDescriptor {
    Pointer(PointerDescriptor),
    Buffer {
        kind: BufferKind,
        descriptor: BufferDescriptor,
    },
    ReceiveList {
        entry: ReceiveEntry,
        effective: Option<BufferRange>,
    },
}

/// Failure-only snapshot, independent of the service and borrowed TLS input.
pub struct UnsupportedRequest {
    interface: &'static str,
    header: [u32; 2],
    special: Option<u32>,
    pid: Option<u64>,
    domain_object: Option<u32>,
    handles: Vec<u32>,
    copy_count: usize,
    descriptors: Vec<CapturedDescriptor>,
    receive_error: Option<WireError>,
    raw: Vec<u8>,
    raw_len: usize,
}
impl UnsupportedRequest {
    pub(super) fn capture(
        interface: &'static str,
        message: &Message<'_>,
        profile: ServiceProfile,
        domain_object: Option<u32>,
        receive_ranges: &[BufferRange],
    ) -> Box<Self> {
        let placement = match profile {
            ServiceProfile::Hle => ReceivePlacement::AfterRawData,
            ServiceProfile::Horizon => ReceivePlacement::HeaderOffset,
        };
        let receive = message.receive_list(placement);
        let receive_error = receive.as_ref().err().copied();
        let count = message.pointers().len()
            + [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange]
                .into_iter()
                .map(|kind| message.buffers(kind).len())
                .sum::<usize>()
            + receive.as_ref().map_or(0, |entries| entries.len());
        // HIPC's four-bit counts allow 15 pointers, 45 map buffers and 13
        // receive-list entries. No descriptor payload is read here.
        let mut descriptors = Vec::with_capacity(count);
        descriptors.extend(message.pointers().map(CapturedDescriptor::Pointer));
        for kind in [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange] {
            descriptors.extend(
                message
                    .buffers(kind)
                    .map(|descriptor| CapturedDescriptor::Buffer { kind, descriptor }),
            );
        }
        if let Ok(receive) = receive {
            descriptors.extend(receive.enumerate().map(|(index, entry)| {
                CapturedDescriptor::ReceiveList {
                    entry,
                    effective: receive_ranges.get(index).copied(),
                }
            }));
        }
        let copy_count = message.copy_handles().len();
        let mut handles = Vec::with_capacity(copy_count + message.move_handles().len());
        handles.extend(message.copy_handles());
        handles.extend(message.move_handles());
        let raw = message.raw_data();
        Box::new(Self {
            interface,
            header: message.header_words(),
            special: message.special_header_word(),
            pid: message.pid(),
            domain_object,
            handles,
            copy_count,
            descriptors,
            receive_error,
            raw: raw[..raw.len().min(RAW_LIMIT)].to_vec(),
            raw_len: raw.len(),
        })
    }
    pub fn interface_name(&self) -> &'static str {
        self.interface
    }
    pub fn header_words(&self) -> [u32; 2] {
        self.header
    }
    pub fn special_header_word(&self) -> Option<u32> {
        self.special
    }
    pub fn pid(&self) -> Option<u64> {
        self.pid
    }
    pub fn copy_handles(&self) -> &[u32] {
        &self.handles[..self.copy_count]
    }
    pub fn move_handles(&self) -> &[u32] {
        &self.handles[self.copy_count..]
    }
    pub fn descriptors(&self) -> &[CapturedDescriptor] {
        &self.descriptors
    }
    pub fn raw_data(&self) -> &[u8] {
        &self.raw
    }
    pub fn raw_data_truncated(&self) -> bool {
        self.raw.len() != self.raw_len
    }
}

fn prefix(text: &str, limit: usize) -> &str {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Bounds this context's output even when it is nested in an outer Debug error.
struct Limited<'a, W> {
    output: &'a mut W,
    remaining: usize,
    truncated: bool,
}
impl<W: Write> Write for Limited<'_, W> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        const MARKER: &str = "\n[context truncated]\n";
        if self.truncated {
            return Ok(());
        }
        let available = self.remaining.saturating_sub(MARKER.len());
        if text.len() <= available {
            self.output.write_str(text)?;
            self.remaining -= text.len();
        } else {
            self.output.write_str(prefix(text, available))?;
            self.output.write_str(MARKER)?;
            self.remaining = 0;
            self.truncated = true;
        }
        Ok(())
    }
}
impl fmt::Display for UnsupportedRequest {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut output = Limited {
            output,
            remaining: FORMAT_LIMIT,
            truncated: false,
        };
        const NAME_MARKER: &str = "[truncated]";
        let name = if self.interface.len() <= NAME_LIMIT {
            self.interface
        } else {
            prefix(self.interface, NAME_LIMIT - NAME_MARKER.len())
        };
        write!(output, "interface: {name}")?;
        if name.len() != self.interface.len() {
            output.write_str(NAME_MARKER)?;
        }
        writeln!(
            output,
            "\nHIPC header: [{:08x}, {:08x}]",
            self.header[0], self.header[1]
        )?;
        if let Some(special) = self.special {
            writeln!(output, "Special header: {special:08x}; PID: {:?}", self.pid)?;
        }
        if let Some(id) = self.domain_object {
            writeln!(output, "Domain object: {id}")?;
        }
        writeln!(output, "Copy handles: {:x?}", self.copy_handles())?;
        writeln!(output, "Move handles: {:x?}", self.move_handles())?;
        writeln!(
            output,
            "Raw Request Data (HIPC region, {} of {} bytes{}):",
            self.raw.len(),
            self.raw_len,
            if self.raw_data_truncated() {
                "; truncated"
            } else {
                ""
            }
        )?;
        for (index, bytes) in self.raw.chunks(16).enumerate() {
            write!(output, "{:04x}:", index * 16)?;
            for byte in bytes {
                write!(output, " {byte:02x}")?;
            }
            writeln!(output)?;
        }
        writeln!(output, "Buffer Information:")?;
        for descriptor in &self.descriptors {
            match descriptor {
                CapturedDescriptor::Pointer(pointer) => writeln!(
                    output,
                    "Pointer[{}] address: 0x{:016x} size: 0x{:016x} words: {:08x?}",
                    pointer.receive_index(),
                    pointer.address,
                    pointer.size,
                    pointer.words
                )?,
                CapturedDescriptor::Buffer { kind, descriptor } => writeln!(
                    output,
                    "{kind:?} address: 0x{:016x} size: 0x{:016x} mode: {} words: {:08x?}",
                    descriptor.address, descriptor.size, descriptor.mode, descriptor.words
                )?,
                CapturedDescriptor::ReceiveList { entry, effective } => {
                    write!(
                        output,
                        "ReceiveList address: 0x{:016x} size: 0x{:016x}",
                        entry.address, entry.size
                    )?;
                    if let Some(effective) = effective {
                        write!(
                            output,
                            " effective: 0x{:016x}/0x{:016x}",
                            effective.address, effective.size
                        )?;
                    }
                    writeln!(output)?;
                }
            }
        }
        if let Some(error) = self.receive_error {
            writeln!(output, "Receive list unavailable: {error}")?;
        }
        Ok(())
    }
}
impl fmt::Debug for UnsupportedRequest {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatted_context_bound_preserves_utf8_and_marks_truncation() {
        let mut text = String::new();
        let mut limited = Limited {
            output: &mut text,
            remaining: FORMAT_LIMIT,
            truncated: false,
        };
        limited.write_str(&"é".repeat(FORMAT_LIMIT)).unwrap();
        limited.write_str("must not extend the report").unwrap();
        assert!(text.len() <= FORMAT_LIMIT);
        assert!(text.ends_with("\n[context truncated]\n"));
        assert!(text.starts_with('é'));
    }
}
