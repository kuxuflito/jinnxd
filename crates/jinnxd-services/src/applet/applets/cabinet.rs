//! Amiibo settings. The frontend scans the request's own target before
//! returning its answer; the applet applies changes and builds the guest reply.
use super::super::{
    context::AppletContext,
    library::engine::{AppletIo, LibraryApplet},
    provider::{AmiiboOperation, AmiiboSettingsAnswer, AmiiboSettingsRequest, ProviderAnswer},
    seams::{AmiiboScan, AmiiboTags, Unavailable},
    stub,
};
use super::common::read_struct;
use crate::application::wire;
use jinnxd_ipc::ServiceFault;
use std::sync::Arc;

/// `StartParamForAmiiboSettings`, packed.
pub(crate) const START_PARAM_SIZE: usize = 4 + 8 + TAG_INFO_SIZE + REGISTER_INFO_SIZE + 0x20 + 0x24;
/// `ReturnValueForAmiiboSettings`, packed.
pub(crate) const RETURN_VALUE_SIZE: usize = 4 + 8 + TAG_INFO_SIZE + REGISTER_INFO_SIZE + 0x24;
const TAG_INFO_SIZE: usize = 0x58;
const REGISTER_INFO_SIZE: usize = 0x100;
/// `StartParamForAmiiboSettings.RegisterInfo` offset.
const START_REGISTER_INFO: usize = 4 + 8 + TAG_INFO_SIZE;
/// `RegisterInfo.Nickname` (41 bytes) after the 0x58-byte `CharInfo` and the
/// first-write date.
const NICKNAME_OFFSET: usize = 0x58 + 4;
const NICKNAME_SIZE: usize = 41;
/// Return flag: the output carries register info.
const HAS_REGISTER_INFO: u8 = 4;
const AMIIBO: &str = "amiibo tags (NFP)";

enum Stage {
    Idle,
    Picking,
    /// Waiting for the provider's nickname.
    Naming([u8; REGISTER_INFO_SIZE]),
    /// Waiting for a scanned tag to rename.
    Scanning {
        register_info: [u8; REGISTER_INFO_SIZE],
        nickname: String,
        amiibo: Arc<dyn AmiiboTags>,
    },
}

pub(crate) struct CabinetApplet {
    stage: Stage,
    searching: bool,
    settings: Option<(u64, AmiiboOperation)>,
}
impl Default for CabinetApplet {
    fn default() -> Self {
        Self {
            stage: Stage::Idle,
            searching: false,
            settings: None,
        }
    }
}
impl LibraryApplet for CabinetApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let _launch_params = io.require_normal()?;
        let start = io.require_normal()?;
        let start = read_struct(&start, START_PARAM_SIZE)?;
        let kind = start[1];
        stub!(class "ServiceAm", "Start", message "CabinetApplet Start Type: {kind}");
        if kind > 3 {
            cancel(io);
            return Ok(0);
        }
        let register_info = start_register_info(start);
        let operation = match kind {
            0 => AmiiboOperation::NicknameAndOwner,
            1 => AmiiboOperation::EraseGameData,
            2 => AmiiboOperation::Restore,
            3 => AmiiboOperation::Format,
            _ => unreachable!("validated cabinet operation"),
        };
        let target = amiibo(io.context())?.open_settings()?;
        self.settings = Some((target, operation));
        let nickname = if start[2] & HAS_REGISTER_INFO != 0 {
            let bytes = &register_info[NICKNAME_OFFSET..NICKNAME_OFFSET + NICKNAME_SIZE];
            String::from_utf8_lossy(
                &bytes[..bytes
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(bytes.len())],
            )
            .into_owned()
        } else {
            String::new()
        };
        let owner = io
            .context()
            .accounts
            .last_opened_name()
            .flatten()
            .unwrap_or_default();
        let request = AmiiboSettingsRequest {
            operation,
            target,
            nickname,
            owner,
        };
        match kind {
            0 => {
                self.stage = Stage::Naming(register_info);
                io.context().provider.amiibo_settings(request, io.reply());
            }
            _ => {
                self.stage = Stage::Picking;
                io.context().provider.amiibo_settings(request, io.reply());
            }
        }
        Ok(0)
    }
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        if let ProviderAnswer::AmiiboSettings(AmiiboSettingsAnswer::Done { figure, nickname }) =
            &answer
        {
            if let Some((target, operation)) = self.settings.take() {
                let owner = amiibo(io.context())?;
                let result =
                    owner.complete_settings(target, operation, figure, nickname.as_deref());
                owner.close_settings(target);
                match result {
                    Ok(bytes) => {
                        io.push_normal(bytes);
                        io.complete();
                        io.return_focus();
                    }
                    Err(error) => {
                        log::warn!(target: "ServiceAm", "Couldn't apply Amiibo settings: {error:?}");
                        cancel(io);
                    }
                }
                self.stage = Stage::Idle;
            }
            return Ok(());
        }
        match (answer, std::mem::replace(&mut self.stage, Stage::Idle)) {
            (ProviderAnswer::AmiiboSettings(answer), Stage::Naming(mut register_info)) => {
                let nickname = match answer {
                    AmiiboSettingsAnswer::Renamed { nickname } => nickname,
                    AmiiboSettingsAnswer::Cancelled | AmiiboSettingsAnswer::Failed => {
                        if let Some((target, _)) = self.settings.take() {
                            amiibo(io.context())?.close_settings(target);
                        }
                        cancel(io);
                        return Ok(());
                    }
                    AmiiboSettingsAnswer::Done { .. } => unreachable!("handled settings answer"),
                };
                set_nickname(&mut register_info, &nickname)?;
                let amiibo = amiibo(io.context())?;
                amiibo.begin_search(io.reply())?;
                self.searching = true;
                io.context().provider.amiibo_scan_prompt();
                self.stage = Stage::Scanning {
                    register_info,
                    nickname,
                    amiibo,
                };
            }
            (
                ProviderAnswer::AmiiboScan(AmiiboScan::Found(amiibo_id)),
                Stage::Scanning {
                    register_info,
                    nickname,
                    amiibo,
                },
            ) => {
                amiibo.update_nickname(&amiibo_id, &nickname)?;
                finish(io, &register_info);
            }
            (ProviderAnswer::AmiiboScan(AmiiboScan::Abandoned), Stage::Scanning { .. }) => {
                log::error!(target: "ServiceAm", "Cabinet: amiibo search ended without a tag");
                self.searching = false;
                cancel(io);
            }
            (ProviderAnswer::AmiiboSettings(_), Stage::Picking) => {
                if let Some((target, _)) = self.settings.take() {
                    amiibo(io.context())?.close_settings(target);
                }
                cancel(io)
            }
            (_, stage) => self.stage = stage,
        }
        Ok(())
    }
    fn result(&mut self, context: &AppletContext) -> Result<u32, ServiceFault> {
        if let Some((target, _)) = self.settings.take() {
            amiibo(context)?.close_settings(target);
        }
        if self.searching {
            amiibo(context)?.end_search()?;
            self.searching = false;
        }
        Ok(0)
    }
}

fn cancel(io: &mut AppletIo<'_>) {
    // Cabinet flag 0 is an error/cancel result, with no claimed tag or registration.
    io.push_normal(vec![0; RETURN_VALUE_SIZE]);
    io.complete();
    io.return_focus();
}

fn amiibo(context: &AppletContext) -> Result<Arc<dyn AmiiboTags>, ServiceFault> {
    context
        .seams
        .amiibo
        .clone()
        .ok_or_else(|| ServiceFault::Native(Box::new(Unavailable(AMIIBO))))
}

/// Writes the UTF-8 name into the zero-filled 41-byte field; a longer name is a
/// host fault.
fn set_nickname(
    register_info: &mut [u8; REGISTER_INFO_SIZE],
    nickname: &str,
) -> Result<(), ServiceFault> {
    let bytes = nickname.as_bytes();
    if bytes.len() > NICKNAME_SIZE {
        return Err(wire::native(format!(
            "amiibo nickname of {} bytes does not fit the {NICKNAME_SIZE}-byte field",
            bytes.len()
        )));
    }
    let field = &mut register_info[NICKNAME_OFFSET..NICKNAME_OFFSET + NICKNAME_SIZE];
    field.fill(0);
    field[..bytes.len()].copy_from_slice(bytes);
    Ok(())
}

fn finish(io: &mut AppletIo<'_>, register_info: &[u8; REGISTER_INFO_SIZE]) {
    io.push_normal(return_value(register_info));
    io.complete();
    io.return_focus();
}

/// `ReturnValueForAmiiboSettings` with `HAS_REGISTER_INFO`, device handle 0 and
/// zeroed tag info.
pub(crate) fn return_value(register_info: &[u8; REGISTER_INFO_SIZE]) -> Vec<u8> {
    let mut data = vec![0; RETURN_VALUE_SIZE];
    data[0] = HAS_REGISTER_INFO;
    let offset = 4 + 8 + TAG_INFO_SIZE;
    data[offset..offset + REGISTER_INFO_SIZE].copy_from_slice(register_info);
    data
}

/// The register info of a start parameter of at least `START_PARAM_SIZE` bytes.
pub(crate) fn start_register_info(start: &[u8]) -> [u8; REGISTER_INFO_SIZE] {
    start[START_REGISTER_INFO..START_REGISTER_INFO + REGISTER_INFO_SIZE]
        .try_into()
        .unwrap()
}

/// The nickname flow's register info, for the reference comparison.
#[cfg(test)]
pub(crate) fn nickname_register_info(
    start: &[u8],
    nickname: &str,
) -> Result<[u8; REGISTER_INFO_SIZE], ServiceFault> {
    let mut register_info = start_register_info(start);
    set_nickname(&mut register_info, nickname)?;
    Ok(register_info)
}
