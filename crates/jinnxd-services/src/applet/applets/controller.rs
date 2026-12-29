//! The controller support applet.
use super::super::{
    library::engine::{AppletIo, LibraryApplet},
    provider::{ControllerSupportAnswer, ControllerSupportRequest, ProviderAnswer},
    seams::{self, NpadAssignment, NpadValidation},
    stub,
};
use super::common::{enum_name, log_bool, read_struct, u32_at};
use crate::application::wire;
use jinnxd_ipc::ServiceFault;
use std::sync::Arc;

const NPADS: &str = "controller assignment (HID)";

/// `ControllerSupportArgPrivate`: default sequential layout, 20 bytes.
pub(crate) const PRIVATE_ARG_SIZE: usize = 20;
/// `ControllerSupportArgHeader`, packed.
pub(crate) const HEADER_SIZE: usize = 7;
/// One explanation text field: UTF-8, NUL-terminated.
const EXPLAIN_TEXT_SIZE: usize = 0x81;
/// Version 7 `ControllerSupportArg`: header, 8 colours, flag, 8 texts.
pub(crate) const ARG_V7_SIZE: usize = HEADER_SIZE + 8 * 4 + 1 + 8 * EXPLAIN_TEXT_SIZE;
/// `ControllerSupportArg` before version 7: header, 4 colours, flag, 4 texts.
pub(crate) const ARG_PRE7_SIZE: usize = HEADER_SIZE + 4 * 4 + 1 + 4 * EXPLAIN_TEXT_SIZE;
/// The players a version 7 or pre-7 argument has a slot for (8 or 4), with
/// the version's name; `None` for another size.
fn slots(arg_size: u32) -> Option<(usize, &'static str)> {
    match arg_size as usize {
        ARG_V7_SIZE => Some((8, "7")),
        ARG_PRE7_SIZE => Some((4, "Pre-7")),
        _ => None,
    }
}

pub(crate) const MODES: &[(i64, &str)] = &[
    (0, "ShowControllerSupport"),
    (1, "ShowControllerStrapGuide"),
    (2, "ShowControllerFirmwareUpdate"),
];
pub(crate) const HOLD_TYPES: &[(i64, &str)] = &[(0, "Vertical"), (1, "Horizontal")];
/// Npad style flags with the names the log prints.
const CONTROLLER_TYPES: &[(u32, &str)] = &[
    (1 << 0, "ProController"),
    (1 << 1, "Handheld"),
    (1 << 2, "JoyconPair"),
    (1 << 3, "JoyconLeft"),
    (1 << 4, "JoyconRight"),
    (1 << 5, "Invalid"),
    (1 << 6, "Pokeball"),
    (1 << 29, "SystemExternal"),
    (1 << 30, "System"),
];

/// The `ControllerSupportArgHeader` fields the applet uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SupportArg {
    pub min_players: i8,
    pub max_players: i8,
    pub take_over_connection: u8,
    pub single_mode: u8,
    /// `EnableIdentificationColor`.
    pub identification_colors_enabled: u8,
}
impl SupportArg {
    /// The private argument's `ArgSize` selects the argument version; another
    /// size or a shorter argument is rejected with the reason.
    pub(crate) fn read(arg_size: u32, arg: &[u8]) -> Result<Self, String> {
        let (slots, version) = slots(arg_size)
            .ok_or_else(|| format!("Unknown ControllerSupportArg size {arg_size}"))?;
        let arg = read_struct(arg, arg_size as usize).map_err(|_| {
            format!(
                "ControllerSupportArg storage has {} bytes, expected {arg_size}",
                arg.len()
            )
        })?;
        stub!(
            class "ServiceHid",
            "Start",
            message "ControllerSupportArg Version {version} EnableExplainText={}",
            log_bool(arg[HEADER_SIZE + slots * 4] != 0)
        );
        let header = &arg[..HEADER_SIZE];
        Ok(Self {
            min_players: header[0] as i8,
            max_players: header[1] as i8,
            take_over_connection: header[2],
            single_mode: header[5],
            identification_colors_enabled: header[6],
        })
    }
    /// The slots' identification colours and explanation texts of a version 7
    /// or pre-7 argument, each empty when the game did not enable it.
    fn slot_hints(&self, slots: usize, arg: &[u8]) -> (Vec<u32>, Vec<String>) {
        let colours = &arg[HEADER_SIZE..HEADER_SIZE + slots * 4];
        let explain = HEADER_SIZE + slots * 4;
        let colours = if self.identification_colors_enabled != 0 {
            colours.chunks_exact(4).map(|c| u32_at(c, 0)).collect()
        } else {
            Vec::new()
        };
        let texts = if arg[explain] != 0 {
            arg[explain + 1..explain + 1 + slots * EXPLAIN_TEXT_SIZE]
                .chunks_exact(EXPLAIN_TEXT_SIZE)
                .map(|field| {
                    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
                    String::from_utf8_lossy(&field[..end]).into_owned()
                })
                .collect()
        } else {
            Vec::new()
        };
        (colours, texts)
    }
    /// `EnableExplainText` of a version 7 or pre-7 argument.
    #[cfg(test)]
    pub(crate) fn explain_text(arg_size: usize, arg: &[u8]) -> bool {
        let (slots, _) = slots(arg_size as u32).expect("a known argument version");
        arg[HEADER_SIZE + slots * 4] != 0
    }
}

struct Validation {
    min_players: i32,
    max_players: i32,
    styles: u32,
    single_mode: bool,
    identification_colors: Vec<u32>,
    explain_texts: Vec<String>,
    npads: Arc<dyn NpadAssignment>,
}

/// Shows the provider's controller screen for every mode 0 request. After
/// Continue (or a non-interactive dismissal) it validates the assignment once
/// and reports that result with result 0, the count capped at the request.
#[derive(Default)]
pub(crate) struct ControllerApplet {
    validation: Option<Validation>,
}
impl LibraryApplet for ControllerApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let _launch_params = io.require_normal()?;
        let private = io.require_normal()?;
        let private = read_struct(&private, PRIVATE_ARG_SIZE)?;
        let (private_size, arg_size) = (u32_at(private, 0), u32_at(private, 4));
        let mode = private[10];
        let styles = u32_at(private, 12);
        stub!(
            class "ServiceHid",
            "Start",
            message "ControllerApplet ArgPriv {private_size} {arg_size} {} HoldType:{} StyleSets:{}",
            enum_name(MODES, i64::from(mode)),
            enum_name(HOLD_TYPES, i64::from(u32_at(private, 16) as i32)),
            controller_types(styles)
        );
        if mode != 0 {
            // The other modes get a dummy response and no focus return.
            io.push_normal(0u64.to_le_bytes().to_vec());
            io.complete();
            return Ok(0);
        }
        let arg = io.require_normal()?;
        let header = match SupportArg::read(arg_size, &arg) {
            Ok(header) => header,
            Err(error) => {
                log::warn!(target: "ServiceHid", "Controller applet request rejected: {error}");
                cancelled(io);
                return Ok(0);
            }
        };
        let (slots, _) = slots(arg_size).expect("a read argument has a known version");
        let (identification_colors, explain_texts) = header.slot_hints(slots, &arg);
        let (mut min_players, mut max_players) =
            (i32::from(header.min_players), i32::from(header.max_players));
        let single_mode = header.single_mode != 0;
        stub!(
            class "ServiceHid",
            "Start",
            message "ControllerApplet Arg {min_players} {max_players} {} {}",
            header.take_over_connection,
            header.single_mode
        );
        if single_mode {
            // Applications can set an arbitrary range even in single mode.
            (min_players, max_players) = (1, 1);
        } else {
            // At most one player per slot of the argument version: four
            // before version 7.
            max_players = max_players.clamp(1, slots as i32);
            min_players = min_players.clamp(0, max_players);
        }
        let npads = io
            .context()
            .seams
            .npads
            .clone()
            .ok_or_else(|| ServiceFault::Native(Box::new(seams::Unavailable(NPADS))))?;
        self.validation = Some(Validation {
            min_players,
            max_players,
            styles,
            single_mode,
            identification_colors,
            explain_texts,
            npads,
        });
        self.ask(io);
        Ok(0)
    }
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        let ProviderAnswer::ControllerSupport(answer) = answer else {
            return Ok(());
        };
        let Some(validation) = self.validation.take() else {
            return Ok(());
        };
        match answer {
            ControllerSupportAnswer::Continued | ControllerSupportAnswer::Dismissed => {
                let last = validation.npads.validate(
                    validation.min_players,
                    validation.max_players,
                    validation.styles,
                );
                finish(io, &last, validation.max_players)
            }
            ControllerSupportAnswer::Cancelled => {
                cancelled(io);
                Ok(())
            }
        }
    }
}
impl ControllerApplet {
    fn ask(&self, io: &mut AppletIo<'_>) {
        let validation = self.validation.as_ref().unwrap();
        let request = ControllerSupportRequest {
            min_players: validation.min_players,
            max_players: validation.max_players,
            single_mode: validation.single_mode,
            supported_styles: validation.styles,
            supported_players: validation.npads.supported_players(),
            docked: io.context().settings.read().unwrap().docked,
            identification_colors: validation.identification_colors.clone(),
            explain_texts: validation.explain_texts.clone(),
        };
        io.context()
            .provider
            .controller_support(request, io.reply());
    }
}

/// Reports the assignment `last` validated, the count capped at `max_players`.
fn finish(
    io: &mut AppletIo<'_>,
    last: &NpadValidation,
    max_players: i32,
) -> Result<(), ServiceFault> {
    let count = last.configured_count.clamp(0, max_players) as i8;
    let selected = npad_id_from_index(last.primary_index)?;
    stub!(
        class "ServiceHid",
        "Start",
        message "ControllerApplet ReturnResult {count} {selected}"
    );
    io.push_normal(result_info(count, selected));
    io.complete();
    io.return_focus();
    Ok(())
}
/// Result 2 ("controller support canceled"), no players, selected Unknown.
fn cancelled(io: &mut AppletIo<'_>) {
    let mut output = result_info(0, 16);
    output[8..12].copy_from_slice(&2u32.to_le_bytes());
    io.push_normal(output);
    io.complete();
    io.return_focus();
}

/// `ControllerSupportResultInfo` (packed, 12 bytes): count, 3 padding bytes,
/// selected `NpadIdType`, result 0.
const RESULT_INFO_SIZE: usize = 12;
/// The output storage spans twelve results, 144 bytes, with the bytes after
/// the first result zero. That size matches the recorded runs.
pub(crate) const RESULT_OUTPUT_SIZE: usize = RESULT_INFO_SIZE * RESULT_INFO_SIZE;
pub(crate) fn result_info(count: i8, selected: u32) -> Vec<u8> {
    let mut data = vec![0; RESULT_OUTPUT_SIZE];
    data[0] = count as u8;
    data[4..8].copy_from_slice(&selected.to_le_bytes());
    data
}

/// The `NpadIdType` of a controller index: players 1-8, then handheld (0x20)
/// and other (0x10); another index is a host fault.
pub(crate) fn npad_id_from_index(index: u32) -> Result<u32, ServiceFault> {
    match index {
        0..=7 => Ok(index),
        8 => Ok(32),
        9 => Ok(16),
        _ => Err(wire::native(format!(
            "controller index {index} has no npad ID"
        ))),
    }
}

/// Npad style flags as the log prints them: the names joined with ", ",
/// "None" for zero, or the number when a bit has no name.
pub(crate) fn controller_types(value: u32) -> String {
    if value == 0 {
        return "None".into();
    }
    let mut remaining = value;
    let mut names = Vec::new();
    for &(flag, name) in CONTROLLER_TYPES.iter().rev() {
        if remaining & flag == flag {
            remaining &= !flag;
            names.push(name);
        }
    }
    if remaining != 0 {
        return (value as i32).to_string();
    }
    names.reverse();
    names.join(", ")
}
