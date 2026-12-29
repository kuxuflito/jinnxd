//! Horizon services composed over the native kernel and content owners.

pub mod applet;
pub mod application;
pub mod audio;
pub mod display;
pub mod filesystem;
pub mod gsv;
mod guest_event;
pub mod hid;
mod id_slots;
pub mod jit;
pub mod network;
pub mod nfc;
pub mod nv;
// Native receiving-process fixture shared by unit tests.
#[cfg(test)]
#[path = "../tests/support/audio_receiver.rs"]
mod audio_receiver_fixture;
mod result_names;

/// Horizon result names and codes used by loader and service logs.
pub fn horizon_result_text(code: u32) -> String {
    result_names::result_text(code)
}
pub mod sdk;
pub mod system;
mod text;

/// Logs an unimplemented command with the target `Stub::<class>` and a caller
/// prefix, followed by free text or `{name: value ; ...}` arguments.
/// Arguments are only evaluated when the event is enabled, so they must be
/// infallible: read request values with [`data_at`], never with `?`, indexing
/// or `unwrap`.
///
/// Other events use `log` directly. `NetLog::<class>` and `Guest::<class>`
/// distinguish network and guest events; `Msg::` marks an event without a
/// caller prefix (see [`msg!`]).
macro_rules! stub {
    (class $class:literal, $caller:expr, message $($message:tt)+) => {
        if log::log_enabled!(target: concat!("Stub::", $class), log::Level::Warn) {
            log::warn!(
                target: concat!("Stub::", $class),
                "{}: Stubbed. {}",
                $caller,
                format_args!($($message)+)
            )
        }
    };
    (class $class:literal, $caller:expr, $($name:literal = $value:expr),+ $(,)?) => {
        if log::log_enabled!(target: concat!("Stub::", $class), log::Level::Warn) {
            log::warn!(
                target: concat!("Stub::", $class),
                "{}: Stubbed. {{{}}}",
                $caller,
                [$(format!("{}: {}", $name, $value)),+].join(" ; ")
            )
        }
    };
    (class $class:literal, $caller:expr) => {
        log::warn!(target: concat!("Stub::", $class), "{}: Stubbed. ", $caller)
    };
}
pub(crate) use stub;

/// Logs an event without a caller prefix: `msg!(log::Level::Info, "Class", ...)`,
/// or `msg!(netlog, "Class", ...)` for a network event. Format arguments are
/// only evaluated when the event is enabled.
macro_rules! msg {
    (netlog, $class:literal, $($arg:tt)+) => {
        if log::log_enabled!(target: concat!("NetLog::Msg::", $class), log::Level::Info) {
            log::info!(target: concat!("NetLog::Msg::", $class), $($arg)+)
        }
    };
    ($level:expr, $class:literal, $($arg:tt)+) => {
        log::log!(target: concat!("Msg::", $class), $level, $($arg)+)
    };
}
pub(crate) use msg;

/// The `N` bytes at `offset` of a request's raw data, zero where the data is
/// shorter. Log arguments read request values with it, so logging can never
/// change a command's result.
pub(crate) fn data_at<const N: usize>(data: &[u8], offset: usize) -> [u8; N] {
    let mut bytes = [0; N];
    if let Some(available) = data.get(offset..) {
        let length = available.len().min(N);
        bytes[..length].copy_from_slice(&available[..length]);
    }
    bytes
}

/// Formats named flags by selecting the largest members first and printing
/// them in ascending order. Zero uses its member name or "0". Returns `None`
/// for unnamed bits so the caller can print a number. `names` is in ascending
/// value order.
pub(crate) fn log_flags(value: u64, names: &[(u64, &str)]) -> Option<String> {
    if value == 0 {
        return Some(
            names
                .iter()
                .find(|(member, _)| *member == 0)
                .map_or_else(|| "0".to_owned(), |(_, name)| (*name).to_owned()),
        );
    }
    let mut remaining = value;
    let mut selected = Vec::new();
    for (member, name) in names.iter().rev() {
        if *member != 0 && remaining & member == *member {
            remaining -= member;
            selected.push(*name);
        }
    }
    if remaining != 0 {
        return None;
    }
    selected.reverse();
    Some(selected.join(", "))
}

/// Formats a boolean log argument with an initial capital.
pub(crate) fn log_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Formats an f32 log argument with round-trip precision and dot-separated fractions.
pub(crate) fn log_f32(value: f32) -> String {
    format_log_float(&format!("{value:e}"), value.is_nan(), 9)
}

/// Formats an f64 log argument with round-trip precision and dot-separated fractions.
pub(crate) fn log_f64(value: f64) -> String {
    format_log_float(&format!("{value:e}"), value.is_nan(), 17)
}

/// Uses scientific notation when the decimal point lies past `max(digits, round_trip)` or before the
/// fourth fractional place. `scientific` is Rust's shortest round-trip
/// `{:e}` text of the same value.
fn format_log_float(scientific: &str, nan: bool, round_trip: i32) -> String {
    if nan {
        return "NaN".to_owned();
    }
    let (sign, scientific) = match scientific.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", scientific),
    };
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        // Log text uses the infinity symbol.
        return format!("{sign}∞");
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let scale = exponent + 1;
    let count = digits.len() as i32;
    if scale > count.max(round_trip) || scale < -3 {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{first}{fraction}E{exponent_sign}{:02}",
            exponent.abs()
        );
    }
    if scale <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-scale) as usize))
    } else if scale >= count {
        format!("{sign}{digits}{}", "0".repeat((scale - count) as usize))
    } else {
        let (whole, fraction) = digits.split_at(scale as usize);
        format!("{sign}{whole}.{fraction}")
    }
}

/// Finds the real receiving process for kernel objects used by service handlers.
pub fn receiving_host(
    host: &dyn jinnxd_ipc::ServiceHost,
) -> Result<&jinnxd_kernel::service_host::HostedServer, jinnxd_ipc::ServiceFault> {
    host.native_host()
        .and_then(|host| host.downcast_ref::<jinnxd_kernel::service_host::HostedServer>())
        .ok_or(jinnxd_ipc::ServiceFault::Sm(
            jinnxd_ipc::sm::SmHostFault::MissingHost,
        ))
}

/// Writes zeros in 8-byte chunks, with each write able to fault independently.
pub(crate) fn fill_with_zeros(
    host: &mut dyn jinnxd_ipc::ServiceHost,
    address: u64,
    size: i32,
) -> Result<(), jinnxd_ipc::ServiceFault> {
    // The byte-tail loop compares the aligned offset against the remainder.
    let aligned = size & !7;
    let mut offset = 0i32;
    while offset < aligned {
        host.write(address.wrapping_add(offset as u64), &[0; 8])
            .map_err(jinnxd_ipc::ServiceFault::Host)?;
        offset += 8;
    }
    let mut offset = aligned;
    while offset < size - aligned {
        host.write(address.wrapping_add(offset as u64), &[0])
            .map_err(jinnxd_ipc::ServiceFault::Host)?;
        offset += 1;
    }
    Ok(())
}

/// Service-created events belong to the receiving process's kernel.
pub(crate) fn receiving_event_pair(
    host: &dyn jinnxd_ipc::ServiceHost,
) -> Result<(jinnxd_kernel::ReadableEvent, jinnxd_kernel::WritableEvent), jinnxd_ipc::ServiceFault>
{
    Ok(jinnxd_kernel::event_pair(
        &receiving_host(host)?.scheduler_wake(),
    ))
}

pub(crate) fn fault_reply(fault: jinnxd_ipc::ServiceFault) -> jinnxd_ipc::ServiceReply {
    jinnxd_ipc::ServiceReply {
        fault: Some(fault),
        ..Default::default()
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
