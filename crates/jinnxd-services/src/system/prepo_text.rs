//! Play report log formatting, including empty maps, arrays and binaries.
//! Numbers use round-trip precision and a decimal point.
use super::prepo::PlayReport;

use crate::text::NEW_LINE;

impl std::fmt::Display for PlayReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let nl = NEW_LINE;
        let kind = if self.system { "System" } else { "Normal" };
        write!(f, "{nl}PlayReport log:{nl} Kind: {kind}{nl}")?;
        match self.pid {
            Some(pid) => write!(f, " Pid: {pid}{nl}")?,
            None => write!(
                f,
                " ApplicationId: 0x{:x}{nl}",
                self.application_id.unwrap_or(0)
            )?,
        }
        write!(f, " ApplicationVersion: {}{nl}", self.version)?;
        if let Some(user) = self.user_id {
            // Print the high and low user ID words as sixteen hexadecimal digits each.
            let high = u64::from_le_bytes(user[..8].try_into().unwrap());
            let low = u64::from_le_bytes(user[8..].try_into().unwrap());
            write!(f, " UserId: {high:016x}{low:016x}{nl}")?;
        }
        write!(f, " Room: {}{nl}", self.room)?;
        write!(f, " Report: {}{nl}", format_message_pack(&self.value))
    }
}

/// Formats a MessagePack value for a play report log.
pub fn format_message_pack(value: &rmpv::Value) -> String {
    let mut builder = IndentedBuilder::default();
    format_value(value, &mut builder);
    builder.text
}

/// Accumulates report text with indentation and host line endings.
#[derive(Default)]
struct IndentedBuilder {
    text: String,
    indent: usize,
    new_line_index: usize,
}
impl IndentedBuilder {
    fn append(&mut self, text: &str) -> &mut Self {
        self.text.push_str(text);
        self
    }
    fn append_line(&mut self) -> &mut Self {
        self.new_line_index = self.text.len();
        self.text.push_str(NEW_LINE);
        for _ in 0..self.indent {
            self.text.push_str("    ");
        }
        self
    }
    fn trim_last_line(&mut self) -> &mut Self {
        self.text.truncate(self.new_line_index);
        self
    }
    /// `Remove(Length - count, count)`; it only ever removes ASCII separators.
    fn remove_last(&mut self, count: usize) -> &mut Self {
        for _ in 0..count {
            self.text.pop();
        }
        self
    }
}

fn format_value(value: &rmpv::Value, builder: &mut IndentedBuilder) {
    use rmpv::Value;
    match value {
        Value::Map(entries) => {
            builder.append("{").indent += 1;
            builder.append_line();
            for (key, value) in entries {
                format_value(key, builder);
                builder.append(": ");
                format_value(value, builder);
                builder.append(",").append_line();
            }
            builder.trim_last_line().remove_last(1);
            builder.indent -= 1;
            builder.append_line().append("}");
        }
        Value::Array(items) => {
            builder.append("[ ");
            for item in items {
                format_value(item, builder);
                builder.append(", ");
            }
            builder.remove_last(2).append(" ]");
        }
        Value::Nil => {
            builder.append("null");
        }
        Value::String(text) => match text.as_str() {
            Some(text) => {
                builder.append("\"").append(text).append("\"");
            }
            None => format_bytes(text.as_bytes(), builder),
        },
        Value::Binary(bytes) => format_bytes(bytes, builder),
        Value::Ext(kind, body) => {
            builder.append("{").indent += 1;
            builder.append_line();
            // Print extension types as unsigned bytes.
            builder
                .append("\"TypeCode\": ")
                .append(&(*kind as u8).to_string())
                .append(",")
                .append_line();
            builder.append("\"Value\": \"0x");
            for byte in body {
                builder.append(&format!("{byte:02X}"));
            }
            builder.append("\"").indent -= 1;
            builder.append_line().append("}");
        }
        Value::Boolean(value) => {
            builder.append(crate::log_bool(*value));
        }
        Value::Integer(value) => {
            builder.append(&value.to_string());
        }
        Value::F32(value) => {
            builder.append(&crate::log_f32(*value));
        }
        Value::F64(value) => {
            builder.append(&crate::log_f64(*value));
        }
    }
}

fn format_bytes(bytes: &[u8], builder: &mut IndentedBuilder) {
    builder.append("[ ");
    for byte in bytes {
        builder.append(&format!("0x{byte:02X}, "));
    }
    builder.remove_last(2).append(" ]");
}
