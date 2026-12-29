//! The browser applets: web, shop and offline. Parses the TLV
//! arguments, asks the provider for the exit and reports it in the old
//! (`WebCommonReturnValue`) or new (TLV) output format.
use super::super::{
    library::engine::{AppletIo, LibraryApplet},
    provider::{ProviderAnswer, WebExit, WebRequest, WebShim},
    stub,
};
use super::common::{CommonArguments, enum_name, log_bool, u16_at, u32_at, u64_at};
use crate::application::wire;
use jinnxd_ipc::ServiceFault;

/// `WebArgHeader` and `WebArgTLV`: 8 bytes each.
const HEADER_SIZE: usize = 8;
const TLV_SIZE: usize = 8;
/// The new output format fills one 0x2000-byte storage.
pub(crate) const NEW_OUTPUT_SIZE: usize = 0x2000;
/// `WebCommonReturnValue`: reason, padding, 4096-byte URL, URL size.
pub(crate) const OLD_OUTPUT_SIZE: usize = 4 + 4 + 0x1000 + 8;
const INITIAL_URL: u16 = 0x1;
const DOCUMENT_PATH: u16 = 0x6;
/// Output TLV types.
const EXIT_REASON: u16 = 0x1;
const LAST_URL: u16 = 0x2;
const LAST_URL_SIZE: u16 = 0x3;
const SHIM_SHARE: u32 = 4;
const SHIM_WEB: u32 = 5;

/// One argument TLV: its type and value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WebArgument {
    pub kind: u16,
    pub value: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct WebApplet {
    shim: u32,
    applet_version: u32,
}
impl LibraryApplet for WebApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let common = CommonArguments::parse(&io.require_normal()?)?;
        stub!(
            class "ServiceAm",
            "Start",
            message "WebApplet version: 0x{:08x}",
            common.applet_version
        );
        let (shim, arguments) = parse_arguments(&io.require_normal()?)?;
        stub!(class "ServiceAm", "Start", message "Web Arguments: {}", arguments.len());
        // Values are formatted only for the stub log, so a malformed value
        // faults only when stub logging is enabled.
        if log::log_enabled!(target: "Stub::ServiceAm", log::Level::Warn) {
            for argument in &arguments {
                let value = value_text(argument)?;
                stub!(
                    class "ServiceAm",
                    "Start",
                    message "{}: {value}",
                    enum_name(TLV_TYPES, i64::from(argument.kind))
                );
            }
        }
        (self.shim, self.applet_version) = (shim, common.applet_version);
        let last = |kind: u16| {
            arguments
                .iter()
                .rev()
                .find(|argument| argument.kind == kind)
                .map(|argument| String::from_utf8_lossy(&argument.value).into_owned())
        };
        let request = WebRequest {
            shim: shim_kind(shim),
            applet_version: common.applet_version,
            url: last(INITIAL_URL),
            document_path: last(DOCUMENT_PATH),
        };
        io.context().provider.web_session(request, io.reply());
        Ok(0)
    }
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        let ProviderAnswer::Web(exit) = answer else {
            return Ok(());
        };
        io.push_normal(output(self.shim, self.applet_version, &exit));
        io.complete();
        Ok(())
    }
}

/// The `WebArgHeader`, then `Count` TLVs. Data that ends inside the header or
/// an argument is a host fault.
pub(crate) fn parse_arguments(data: &[u8]) -> Result<(u32, Vec<WebArgument>), ServiceFault> {
    let truncated = || wire::native("web applet arguments end inside the header or an argument");
    let header = data.get(..HEADER_SIZE).ok_or_else(truncated)?;
    let mut raw = &data[HEADER_SIZE..];
    let mut arguments = Vec::new();
    for _ in 0..u16_at(header, 0) {
        let tlv = raw.get(..TLV_SIZE).ok_or_else(truncated)?;
        let size = usize::from(u16_at(tlv, 2));
        let value = raw.get(TLV_SIZE..TLV_SIZE + size).ok_or_else(truncated)?;
        arguments.push(WebArgument {
            kind: u16_at(tlv, 0),
            value: value.to_vec(),
        });
        raw = &raw[TLV_SIZE + size..];
    }
    Ok((u32_at(header, 4), arguments))
}

/// The output for the provider's exit reason and optional last URL, in the
/// format the applet version and shim select.
pub(crate) fn output(shim: u32, applet_version: u32, exit: &WebExit) -> Vec<u8> {
    let reason = exit.reason as u32;
    let url = exit.last_url.as_ref().map(|url| {
        let mut bytes = url.as_bytes().to_vec();
        bytes.push(0);
        bytes
    });
    if (applet_version >= 0x80000 && shim == SHIM_WEB)
        || (applet_version >= 0x30000 && shim == SHIM_SHARE)
    {
        let mut outputs = vec![(EXIT_REASON, reason.to_le_bytes().to_vec())];
        if let Some(mut url) = url {
            // Leave room for the size output within the storage.
            url.truncate(NEW_OUTPUT_SIZE - HEADER_SIZE - 3 * TLV_SIZE - 4 - 8);
            let size = url.len() as u64;
            outputs.push((LAST_URL, url));
            outputs.push((LAST_URL_SIZE, size.to_le_bytes().to_vec()));
        }
        let mut data = Vec::with_capacity(NEW_OUTPUT_SIZE);
        data.extend((outputs.len() as u16).to_le_bytes());
        data.extend(0u16.to_le_bytes());
        data.extend(shim.to_le_bytes());
        for (kind, value) in outputs {
            data.extend(kind.to_le_bytes());
            data.extend((value.len() as u16).to_le_bytes());
            data.extend(0u32.to_le_bytes());
            data.extend(value);
        }
        data.resize(NEW_OUTPUT_SIZE, 0);
        data
    } else {
        let mut data = vec![0; OLD_OUTPUT_SIZE];
        data[..4].copy_from_slice(&reason.to_le_bytes());
        if let Some(mut url) = url {
            url.truncate(0x1000);
            data[8..8 + url.len()].copy_from_slice(&url);
            data[8 + 0x1000..].copy_from_slice(&(url.len() as u64).to_le_bytes());
        }
        data
    }
}

fn shim_kind(value: u32) -> WebShim {
    match value {
        1 => WebShim::Shop,
        2 => WebShim::Login,
        3 => WebShim::Offline,
        4 => WebShim::Share,
        5 => WebShim::Web,
        6 => WebShim::Wifi,
        7 => WebShim::Lobby,
        other => WebShim::Unknown(other),
    }
}

/// How the log formats each argument kind.
enum ValueKind {
    Text,
    Flag,
    U64,
    I32,
    F32,
    User,
    Enum(&'static [(i64, &'static str)]),
}
const DOCUMENT_KINDS: &[(i64, &str)] = &[
    (1, "OfflineHtmlPage"),
    (2, "ApplicationLegalInformation"),
    (3, "SystemDataPage"),
];
const BOOT_DISPLAY_KINDS: &[(i64, &str)] = &[
    (0, "White"),
    (1, "Offline"),
    (2, "Black"),
    (3, "Share"),
    (4, "Lobby"),
];
const LEFT_STICK_MODES: &[(i64, &str)] = &[(0, "Pointer"), (1, "Cursor")];

fn value_kind(kind: u16) -> Option<ValueKind> {
    use ValueKind::*;
    Some(match kind {
        0x1 | 0x3 | 0x4 | 0x6 | 0xA | 0x24 | 0x28 | 0x2A => Text,
        0x5 | 0x8 => U64,
        0x7 => Enum(DOCUMENT_KINDS),
        0xE => User,
        0x17 => Enum(BOOT_DISPLAY_KINDS),
        0x1B => Enum(LEFT_STICK_MODES),
        0x1C | 0x1D => I32,
        0x3F | 0x40 => F32,
        0xB | 0x10 | 0x11 | 0x14 | 0x15 | 0x13 | 0x19 | 0x1A | 0x1E | 0x1F | 0x21 | 0x22 | 0x23
        | 0x27 | 0x29 | 0x2C | 0x2D | 0x2E | 0x33 | 0x35 | 0x36 | 0x37 | 0x43 => Flag,
        _ => return None,
    })
}

/// An argument value as the stub log prints it. A value shorter than its type
/// is a host fault.
pub(crate) fn value_text(argument: &WebArgument) -> Result<String, ServiceFault> {
    let value = &argument.value;
    let need = |size: usize| {
        if value.len() >= size {
            Ok(())
        } else {
            Err(wire::native(format!(
                "web applet argument of {} bytes is shorter than its {size}-byte type",
                value.len()
            )))
        }
    };
    Ok(match value_kind(argument.kind) {
        None => format!("Unknown value format (raw length: {})", value.len()),
        Some(ValueKind::Text) => String::from_utf8_lossy(value).into_owned(),
        Some(ValueKind::Flag) => {
            need(1)?;
            log_bool(value[0] == 1).to_owned()
        }
        Some(ValueKind::U64) => {
            need(8)?;
            u64_at(value, 0).to_string()
        }
        Some(ValueKind::I32) => {
            need(4)?;
            (u32_at(value, 0) as i32).to_string()
        }
        Some(ValueKind::F32) => {
            need(4)?;
            float_text(f32::from_bits(u32_at(value, 0)))
        }
        Some(ValueKind::User) => {
            need(16)?;
            format!("{:016x}{:016x}", u64_at(value, 0), u64_at(value, 8))
        }
        Some(ValueKind::Enum(names)) => {
            need(4)?;
            enum_name(names, i64::from(u32_at(value, 0) as i32))
        }
    })
}

/// A float as the log prints it: shortest round-trip digits; scientific
/// notation when the decimal exponent is below -4 or above 8.
fn float_text(value: f32) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "∞" } else { "-∞" }.into();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    if value != 0.0 && !(-4..9).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}E{sign}{:02}", exponent.abs());
    }
    if value == 0.0 && value.is_sign_negative() {
        return "-0".into();
    }
    format!("{value}")
}

/// Argument TLV type names, as the log prints them.
pub(crate) const TLV_TYPES: &[(i64, &str)] = &[
    (0x1, "InitialURL"),
    (0x3, "CallbackUrl"),
    (0x4, "CallbackableUrl"),
    (0x5, "ApplicationId"),
    (0x6, "DocumentPath"),
    (0x7, "DocumentKind"),
    (0x8, "SystemDataId"),
    (0x9, "ShareStartPage"),
    (0xA, "Whitelist"),
    (0xB, "NewsFlag"),
    (0xE, "UserID"),
    (0xF, "AlbumEntry0"),
    (0x10, "ScreenShotEnabled"),
    (0x11, "EcClientCertEnabled"),
    (0x13, "PlayReportEnabled"),
    (0x14, "UnknownFlag0x14"),
    (0x15, "UnknownFlag0x15"),
    (0x17, "BootDisplayKind"),
    (0x18, "BackgroundKind"),
    (0x19, "FooterEnabled"),
    (0x1A, "PointerEnabled"),
    (0x1B, "LeftStickMode"),
    (0x1C, "KeyRepeatFrame1"),
    (0x1D, "KeyRepeatFrame2"),
    (0x1E, "BootAsMediaPlayerInverted"),
    (0x1F, "DisplayUrlKind"),
    (0x21, "BootAsMediaPlayer"),
    (0x22, "ShopJumpEnabled"),
    (0x23, "MediaAutoPlayEnabled"),
    (0x24, "LobbyParameter"),
    (0x26, "ApplicationAlbumEntry"),
    (0x27, "JsExtensionEnabled"),
    (0x28, "AdditionalCommentText"),
    (0x29, "TouchEnabledOnContents"),
    (0x2A, "UserAgentAdditionalString"),
    (0x2B, "AdditionalMediaData0"),
    (0x2C, "MediaPlayerAutoCloseEnabled"),
    (0x2D, "PageCacheEnabled"),
    (0x2E, "WebAudioEnabled"),
    (0x32, "FooterFixedKind"),
    (0x33, "PageFadeEnabled"),
    (0x34, "MediaCreatorApplicationRatingAge"),
    (0x35, "BootLoadingIconEnabled"),
    (0x36, "PageScrollIndicatorEnabled"),
    (0x37, "MediaPlayerSpeedControlEnabled"),
    (0x38, "AlbumEntry1"),
    (0x39, "AlbumEntry2"),
    (0x3A, "AlbumEntry3"),
    (0x3B, "AdditionalMediaData1"),
    (0x3C, "AdditionalMediaData2"),
    (0x3D, "AdditionalMediaData3"),
    (0x3E, "BootFooterButton"),
    (0x3F, "OverrideWebAudioVolume"),
    (0x40, "OverrideMediaAudioVolume"),
    (0x41, "BootMode"),
    (0x43, "MediaPlayerUiEnabled"),
];
