use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug)]
pub struct SettingsState {
    pub language_code: i64,
    pub region: u32,
    pub keyboard_layout: u32,
    pub nickname: String,
    pub theme_color: i32,
    pub docked: bool,
}
impl Default for SettingsState {
    fn default() -> Self {
        Self {
            language_code: 0,
            region: 0,
            keyboard_layout: 0,
            nickname: "jinnxd's Switch".into(),
            theme_color: 0,
            docked: false,
        }
    }
}
pub struct SettingsService {
    pub state: Arc<RwLock<SettingsState>>,
    pub system: bool,
}
impl Service for SettingsService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && !self.system && matches!(id, 0..=9 | 11))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let result = match context.command_id {
            0 => Ok(self
                .state
                .read()
                .unwrap()
                .language_code
                .to_le_bytes()
                .to_vec()),
            2 => {
                let index = match context.u32(0) {
                    Ok(index) => index,
                    Err(_) => {
                        return ServiceReply {
                            fault: Some(settings_fault("truncated language index")),
                            ..Default::default()
                        };
                    }
                };
                language_code(index).map(|value| value.to_le_bytes().to_vec())
            }
            3 => Ok(15u32.to_le_bytes().to_vec()),
            4 => {
                let region = self.state.read().unwrap().region;
                Ok(if region <= 6 { region } else { 1 }.to_le_bytes().to_vec())
            }
            6 => Ok(20u32.to_le_bytes().to_vec()),
            8 => {
                crate::stub!(class "ServiceSet", "GetQuestFlag");
                Ok(vec![0])
            }
            7 | 9 | 11 => {
                let mut reply = ServiceReply::default();
                let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
                    let range = settings_buffer(context, jinnxd_ipc::BufferKind::Receive)?;
                    let state = self.state.read().unwrap();
                    if context.command_id == 11 {
                        if range.address == 0 {
                            reply.result = (808 << 9) | 105;
                            return Ok(());
                        }
                        if range.size != 0x80 {
                            log::warn!(target: "ServiceSet", "GetDeviceNickName: Wrong buffer size");
                        }
                        context
                            .host
                            .write(
                                range.address,
                                &ascii_bytes(&(state.nickname.clone() + "\0")),
                            )
                            .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    } else {
                        if range.size != 0x1000 {
                            log::warn!(target: "ServiceSet", "GetKeyCodeMapImpl: Wrong buffer size");
                        }
                        context
                            .host
                            .write(
                                range.address,
                                key_code_map(state.keyboard_layout, state.language_code),
                            )
                            .map_err(jinnxd_ipc::ServiceFault::Host)?;
                        if context.command_id == 7 && state.keyboard_layout == 0 {
                            context
                                .host
                                .write(range.address, &[1])
                                .map_err(jinnxd_ipc::ServiceFault::Host)?;
                        }
                    }
                    Ok(())
                })();
                return match result {
                    Ok(()) => reply,
                    Err(fault) => ServiceReply {
                        fault: Some(fault),
                        ..ServiceReply::default()
                    },
                };
            }
            1 | 5 => {
                let range = if context.command_id == 1 {
                    context.receive_buffers.first().copied()
                } else {
                    context
                        .message
                        .buffers(jinnxd_ipc::BufferKind::Receive)
                        .next()
                        .map(|buffer| jinnxd_ipc::BufferRange {
                            address: buffer.address,
                            size: buffer.size,
                        })
                };
                let Some(range) = range else {
                    return ServiceReply {
                        fault: Some(jinnxd_ipc::ServiceFault::Native(Box::new(
                            std::io::Error::other("missing language output descriptor"),
                        ))),
                        ..ServiceReply::default()
                    };
                };
                // Convert to a signed integer before applying the table limit.
                let count =
                    ((range.size / 8) as i32).min(if context.command_id == 1 { 15 } else { 20 });
                for index in 0..count {
                    if let Err(error) = context.host.write(
                        range.address.wrapping_add(index as u64 * 8),
                        &language_code(index as u32).unwrap().to_le_bytes(),
                    ) {
                        return ServiceReply {
                            fault: Some(jinnxd_ipc::ServiceFault::Host(error)),
                            ..ServiceReply::default()
                        };
                    }
                }
                Ok(count.to_le_bytes().to_vec())
            }
            _ => unreachable!(),
        };
        match result {
            Ok(data) => ServiceReply {
                data,
                ..ServiceReply::default()
            },
            Err(result) => ServiceReply::error(result),
        }
    }
}
#[cfg(test)]
pub(crate) mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SettingValue {
    Int(i32),
    Bool(bool),
    String(&'static str),
}
#[path = "settings/nx_values.rs"]
mod nx_values;
pub fn setting(name: &str, key: &str) -> Option<SettingValue> {
    nx_values::lookup(&format!("{name}!{key}"))
}
pub const LANGUAGE_CODES: [&str; 20] = [
    "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt", "ru", "zh-TW", "en-GB",
    "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR", "pl", "th",
];
pub fn language_code(index: u32) -> Result<i64, u32> {
    let text = LANGUAGE_CODES
        .get(index as usize)
        .ok_or((625u32 << 9) | 105)?;
    let mut bytes = [0; 8];
    bytes[..text.len()].copy_from_slice(text.as_bytes());
    Ok(i64::from_le_bytes(bytes))
}

pub(super) struct SystemSettingsService {
    pub(super) state: Arc<RwLock<SettingsState>>,
    pub(super) firmware_data: [u8; 0x100],
}
impl Service for SystemSettingsService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && matches!(id, 3 | 4 | 23 | 24 | 37 | 38 | 60 | 62 | 68 | 77 | 78 | 90))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            match c.command_id {
                3 | 4 => {
                    let output = c.receive_buffers.first().copied().ok_or_else(|| {
                        settings_fault("missing firmware receive-list descriptor")
                    })?;
                    c.require_hle_reply_pointer(0)?;
                    r.pointer_sizes.push((0, 0x100));
                    c.host
                        .write(output.address, &self.firmware_data)
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                }
                23 => r
                    .data
                    .extend(self.state.read().unwrap().theme_color.to_le_bytes()),
                24 => {
                    self.state.write().unwrap().theme_color = c
                        .u32(0)
                        .map_err(|_| settings_fault("truncated theme value"))?
                        as i32
                }
                60 => {
                    r.data.push(1);
                    crate::stub!(class "ServiceSet", "IsUserSystemClockAutomaticCorrectionEnabled");
                }
                62 => {
                    r.data.push(0);
                    crate::stub!(class "ServiceSet", "GetDebugModeFlag");
                }
                68 => r.data.extend(b"RYU00000000000"),
                90 => r.data.extend(crate::application::mii::MII_AUTHOR_ID),
                77 => {
                    let buffer = settings_buffer(c, jinnxd_ipc::BufferKind::Receive)?;
                    if buffer.address == 0 {
                        r.result = (808 << 9) | 105;
                        return Ok(());
                    }
                    if buffer.size != 0x80 {
                        log::warn!(target: "ServiceSet", "GetDeviceNickName: Wrong buffer size");
                    }
                    let nickname = self.state.read().unwrap().nickname.clone();
                    c.host
                        .write(buffer.address, &ascii_bytes(&(nickname + "\0")))
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                }
                78 => {
                    let buffer = settings_buffer(c, jinnxd_ipc::BufferKind::Send)?;
                    let mut bytes = allocate_setting_buffer(buffer.size)?;
                    c.host
                        .read(buffer.address, &mut bytes)
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    self.state.write().unwrap().nickname = ascii_string(&bytes);
                }
                37 | 38 => {
                    let class = c
                        .message
                        .pointers()
                        .next()
                        .ok_or_else(|| settings_fault("missing setting class pointer"))?;
                    let name = c
                        .message
                        .pointers()
                        .nth(1)
                        .ok_or_else(|| settings_fault("missing setting name pointer"))?;
                    // Read the output descriptor before touching the input memory.
                    let output = if c.command_id == 38 {
                        Some(settings_buffer(c, jinnxd_ipc::BufferKind::Receive)?)
                    } else {
                        None
                    };
                    let mut class_bytes = vec![0; class.size as usize];
                    c.host
                        .read(class.address, &mut class_bytes)
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    let mut name_bytes = vec![0; name.size as usize];
                    c.host
                        .read(name.address, &mut name_bytes)
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    let class = ascii_string(&class_bytes);
                    let name = ascii_string(&name_bytes);
                    let value = setting(class.trim_matches('\0'), name.trim_matches('\0'));
                    let asked = format!("{}!{}", class.trim_matches('\0'), name.trim_matches('\0'));
                    if value.is_none() && output.is_some() {
                        log::error!(target: "ServiceSet", "GetSettingsItemValue: {asked} not found!");
                    }
                    if let Some(value) = value {
                        if let Some(output) = output {
                            let mut bytes = allocate_setting_buffer(output.size)?;
                            match value {
                                SettingValue::String(text) => {
                                    if text.encode_utf16().count() as u64 + 1 > output.size {
                                        log::error!(
                                            target: "ServiceSet",
                                            "GetSettingsItemValue: {asked} String value size is too big!"
                                        );
                                    }
                                    return Err(settings_fault(
                                        "string setting output is not implemented",
                                    ));
                                }
                                SettingValue::Int(value) => bytes = value.to_le_bytes().to_vec(),
                                SettingValue::Bool(value) => {
                                    *bytes.first_mut().ok_or_else(|| {
                                        settings_fault("zero-length setting boolean output")
                                    })? = u8::from(value)
                                }
                            }
                            c.host
                                .write(output.address, &bytes)
                                .map_err(jinnxd_ipc::ServiceFault::Host)?;
                            let (text, kind) = match value {
                                SettingValue::Int(value) => (value.to_string(), "integer"),
                                SettingValue::Bool(value) => {
                                    (crate::log_bool(value).to_owned(), "boolean")
                                }
                                SettingValue::String(_) => unreachable!(),
                            };
                            log::debug!(
                                target: "ServiceSet",
                                "GetSettingsItemValue: {asked} set value: {text} as {kind}"
                            );
                        } else {
                            let size = match value {
                                SettingValue::String(text) => {
                                    text.encode_utf16().count() as u64 + 1
                                }
                                SettingValue::Int(_) => 4,
                                SettingValue::Bool(_) => 1,
                            };
                            r.data.extend(size.to_le_bytes());
                        }
                    }
                }
                _ => unreachable!(),
            }
            Ok(())
        })();
        if let Err(error) = result {
            r.fault = Some(error);
        }
        r
    }
}
pub(crate) fn settings_fault(message: &'static str) -> jinnxd_ipc::ServiceFault {
    jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn allocate_setting_buffer(size: u64) -> Result<Vec<u8>, jinnxd_ipc::ServiceFault> {
    let size = usize::try_from(size)
        .map_err(|_| settings_fault("setting buffer cannot fit host memory"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|error| jinnxd_ipc::ServiceFault::Native(Box::new(error)))?;
    bytes.resize(size, 0);
    Ok(bytes)
}
fn settings_buffer(
    c: &RequestContext<'_>,
    kind: jinnxd_ipc::BufferKind,
) -> Result<jinnxd_ipc::BufferRange, jinnxd_ipc::ServiceFault> {
    c.message
        .buffers(kind)
        .next()
        .map(|buffer| jinnxd_ipc::BufferRange {
            address: buffer.address,
            size: buffer.size,
        })
        .ok_or_else(|| settings_fault("missing settings map-alias descriptor"))
}
fn ascii_string(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| if *byte < 128 { char::from(*byte) } else { '?' })
        .collect()
}
fn ascii_bytes(text: &str) -> Vec<u8> {
    text.encode_utf16()
        .map(|unit| if unit < 128 { unit as u8 } else { b'?' })
        .collect()
}

// US English selects the UK keyboard table unless
// the selected language is one of the two Chinese variants.
fn key_code_map(layout: u32, language: i64) -> &'static [u8; 4096] {
    match layout {
        1 if language == 0x736e61482d687a => {
            include_bytes!("settings/keymaps/ChineseSimplified.bin")
        }
        1 if language == 0x746e61482d687a => {
            include_bytes!("settings/keymaps/ChineseTraditional.bin")
        }
        1 | 3 => include_bytes!("settings/keymaps/EnglishUk.bin"),
        2 => include_bytes!("settings/keymaps/EnglishUsInternational.bin"),
        4 => include_bytes!("settings/keymaps/French.bin"),
        5 => include_bytes!("settings/keymaps/FrenchCa.bin"),
        6 => include_bytes!("settings/keymaps/Spanish.bin"),
        7 => include_bytes!("settings/keymaps/SpanishLatin.bin"),
        8 => include_bytes!("settings/keymaps/German.bin"),
        9 => include_bytes!("settings/keymaps/Italian.bin"),
        10 => include_bytes!("settings/keymaps/Portuguese.bin"),
        11 => include_bytes!("settings/keymaps/Russian.bin"),
        12 => include_bytes!("settings/keymaps/Korean.bin"),
        13 => include_bytes!("settings/keymaps/ChineseSimplified.bin"),
        14 => include_bytes!("settings/keymaps/ChineseTraditional.bin"),
        _ => include_bytes!("settings/keymaps/Default.bin"),
    }
}
