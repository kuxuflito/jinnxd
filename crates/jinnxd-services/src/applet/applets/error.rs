//! The error applet: shows a common or application error, optionally its
//! details, and completes without output.
use super::super::{
    library::engine::{AppletIo, LibraryApplet},
    provider::{ErrorKind, ErrorPage, ErrorReport, ProviderAnswer},
    seams::{SystemContent, Unavailable},
};
use super::common::{CommonArguments, enum_name, read_struct, u32_at};
use crate::application::wire;
use crate::system::settings::language_code;
use jinnxd_ipc::ServiceFault;
use std::sync::Arc;

/// System data archive holding the error message texts.
pub(crate) const MESSAGE_ARCHIVE: u64 = 0x0100000000000801;
/// `ErrorCommonHeader`, packed.
pub(crate) const HEADER_SIZE: usize = 8;
/// `ErrorCommonArg`, packed.
pub(crate) const COMMON_ARG_SIZE: usize = 12;
/// `ApplicationErrorArg`, packed: number, language code, two 0x800 texts.
pub(crate) const APPLICATION_ARG_SIZE: usize = 4 + 8 + 0x800 + 0x800;
const FALLBACK_MESSAGE: &str = "An error has occured.\n\nPlease try again later.";
const SYSTEM_CONTENT: &str = "system content";

pub(crate) const ERROR_TYPES: &[(i64, &str)] = &[
    (0, "ErrorCommonArg"),
    (1, "SystemErrorArg"),
    (2, "ApplicationErrorArg"),
    (3, "ErrorEulaArg"),
    (4, "ErrorPctlArg"),
    (5, "ErrorRecordArg"),
    (8, "SystemUpdateEulaArg"),
];

#[derive(Default)]
pub(crate) struct ErrorApplet {
    /// The report is with the frontend and not acknowledged yet.
    shown: bool,
}
impl LibraryApplet for ErrorApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let common = CommonArguments::parse(&io.require_normal()?)?;
        log::info!(
            target: "Msg::ServiceAm",
            "ErrorApplet version: 0x{:08x}",
            common.applet_version
        );
        let storage = io.require_normal()?;
        let header = read_struct(&storage, HEADER_SIZE)?;
        let arg = &storage[HEADER_SIZE..];
        let report = match header[0] {
            0 => common_report(io, arg, header[6])?,
            2 => application_report(arg, language_key(io))?,
            kind => {
                return Err(wire::native(format!(
                    "ErrorApplet type {} is not implemented.",
                    enum_name(ERROR_TYPES, i64::from(kind))
                )));
            }
        };
        self.shown = true;
        io.context().provider.show_error(report, io.reply());
        Ok(0)
    }
    /// The frontend closed the error screen, from either page: the applet
    /// completes without output.
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        if matches!(answer, ProviderAnswer::Error(_)) && std::mem::take(&mut self.shown) {
            io.complete();
        }
        Ok(())
    }
}

/// The message page and the details page.
fn common_report(
    io: &AppletIo<'_>,
    arg: &[u8],
    message_flag: u8,
) -> Result<ErrorReport, ServiceFault> {
    let arg = read_struct(arg, COMMON_ARG_SIZE)?;
    let (mut module, mut description) = (u32_at(arg, 0), u32_at(arg, 4));
    if message_flag == 0 {
        (module, description) = hex_to_result_code(u32_at(arg, 8));
    }
    let content = system_content(io)?;
    let language = language_key(io);
    let mut message = message_text(&*content, module, description, language, "DlgMsg")?;
    if message.is_empty() {
        message = FALLBACK_MESSAGE.into();
    }
    let details = message_text(&*content, module, description, language, "FlvMsg")?;
    Ok(ErrorReport {
        kind: ErrorKind::Common {
            module,
            description,
        },
        message: ErrorPage {
            title: format!("Error Code: {module}-{description:04}"),
            message: format!("\n{message}"),
            buttons: buttons_text(&*content, module, description, language, "DlgBtn")?,
        },
        details: ErrorPage {
            title: format!("Details: {module}-{description:04}"),
            message: format!("\n{details}"),
            buttons: buttons_text(&*content, module, description, language, "FlvBtn")?,
        },
        language: language.into(),
    })
}

/// The message page, with a Details button when the game gives details text,
/// and the details page.
fn application_report(arg: &[u8], language: &str) -> Result<ErrorReport, ServiceFault> {
    let arg = read_struct(arg, APPLICATION_ARG_SIZE)?;
    let number = u32_at(arg, 0);
    let message = ascii_until_nul(&arg[12..12 + 0x800]);
    let details = ascii_until_nul(&arg[12 + 0x800..]);
    // The guest's language code is not read: "OK" and "Details" stay untranslated.
    let mut buttons = Vec::new();
    if !details.trim().is_empty() {
        buttons.push("Details".to_owned());
    }
    buttons.push("OK".to_owned());
    Ok(ErrorReport {
        kind: ErrorKind::Application { number },
        details: ErrorPage {
            title: format!("Error Number: {number} (Details)"),
            message: format!("\n{details}"),
            // Every button after the first: "OK" when the message page offers
            // Details, else none.
            buttons: buttons[1..].to_vec(),
        },
        message: ErrorPage {
            title: format!("Error Number: {number}"),
            message: format!("\n{message}"),
            buttons,
        },
        language: language.into(),
    })
}

/// The displayed error code of a result value: the module plus 2000, and the
/// description.
pub(crate) fn hex_to_result_code(result: u32) -> (u32, u32) {
    ((result & 0x1ff) + 2000, (result >> 9) & 0x3fff)
}

/// The bytes before the first NUL as ASCII text: non-ASCII bytes become `?`.
pub(crate) fn ascii_until_nul(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| if b < 0x80 { b as char } else { '?' })
        .collect()
}

fn system_content(io: &AppletIo<'_>) -> Result<Arc<dyn SystemContent>, ServiceFault> {
    io.context()
        .seams
        .system_content
        .clone()
        .ok_or_else(|| ServiceFault::Native(Box::new(Unavailable(SYSTEM_CONTENT))))
}

/// The message archive's language key for the configured language code. A
/// code that is not a system language selects Japanese; Polish and Thai, which
/// have no key, select American English.
fn language_key(io: &AppletIo<'_>) -> &'static str {
    const KEYS: [&str; 18] = [
        "ja", "en-US", "fr", "de", "it", "es", "zh-Hans", "ko", "nl", "pt", "ru", "zh-HansT",
        "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR",
    ];
    let code = io.context().settings.read().unwrap().language_code;
    let language = (0..20).find(|&i| language_code(i) == Ok(code)).unwrap_or(0);
    KEYS.get(language as usize).copied().unwrap_or("en-US")
}

/// The cleaned text of `/{module}/{description:0000}/{language}_{key}` in the
/// message archive, empty when the archive or file is absent.
fn message_text(
    content: &dyn SystemContent,
    module: u32,
    description: u32,
    language: &str,
    key: &str,
) -> Result<String, ServiceFault> {
    let path = format!("/{module}/{description:04}/{language}_{key}");
    Ok(content
        .read_system_data(MESSAGE_ARCHIVE, &path)?
        .map(|bytes| clean_text(&decode_unicode(&bytes)))
        .unwrap_or_default())
}

/// The lines of a button text; none when it is empty.
fn buttons_text(
    content: &dyn SystemContent,
    module: u32,
    description: u32,
    language: &str,
    key: &str,
) -> Result<Vec<String>, ServiceFault> {
    let text = message_text(content, module, description, language, key)?;
    Ok(if text.is_empty() {
        Vec::new()
    } else {
        split_lines(&text)
    })
}

/// The lines of `text`, split at CRLF, CR or LF, keeping empty lines.
pub(crate) fn split_lines(text: &str) -> Vec<String> {
    text.replace("\r\n", "\n")
        .split(['\r', '\n'])
        .map(str::to_owned)
        .collect()
}

/// Decodes a message file: UTF-16LE unless a byte order mark selects UTF-8 or
/// UTF-16BE; invalid data becomes U+FFFD.
pub(crate) fn decode_unicode(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]) {
        return String::from_utf8_lossy(rest).into_owned();
    }
    let (rest, big_endian) = if let Some(rest) = bytes.strip_prefix(&[0xfe, 0xff]) {
        (rest, true)
    } else {
        (bytes.strip_prefix(&[0xff, 0xfe]).unwrap_or(bytes), false)
    };
    let units: Vec<u16> = rest
        .chunks_exact(2)
        .map(|pair| {
            let pair = [pair[0], pair[1]];
            if big_endian {
                u16::from_be_bytes(pair)
            } else {
                u16::from_le_bytes(pair)
            }
        })
        .collect();
    let mut text = String::from_utf16_lossy(&units);
    if rest.len() % 2 != 0 {
        text.push('\u{fffd}');
    }
    text
}

/// Removes each control character other than NUL, tab, LF and CR together
/// with the two UTF-16 units after it, unless either of them is LF, then
/// removes every NUL.
pub(crate) fn clean_text(text: &str) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    let mut kept = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let unit = units[i];
        let control = unit < 0x20 && !matches!(unit, 0x00 | 0x09 | 0x0a | 0x0d);
        let followed = units
            .get(i + 1..i + 3)
            .is_some_and(|next| next.iter().all(|&u| u != 0x0a));
        if control && followed {
            i += 3;
        } else {
            kept.push(unit);
            i += 1;
        }
    }
    kept.retain(|&u| u != 0);
    String::from_utf16_lossy(&kept)
}
