//! `IApplicationFunctions`: launch parameters, application saves, language,
//! play statistics, program switches through the user channel and the
//! application's notification events.
mod seams;
#[cfg(test)]
mod tests;

pub use seams::{InMemoryUserChannel, ProgramSpecifyKind, UnsupportedProgramKind, UserChannel};

use super::{
    am::{ApplicationFunctionsFactory, log_bool},
    result::{INVALID_PARAMETERS, NOT_AVAILABLE, OBJECT_INVALID},
    seams::ProgramTransition,
    storage::{StorageService, launch_params},
    stub,
};

use crate::application::{AccountStore, UserId, pdm, wire};
use crate::filesystem::{ApplicationSaveData, LoadedPrograms};
use crate::system::settings::{SettingsState, language_code};
use jinnxd_catalog::LaunchContent;
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
};
use jinnxd_kernel::{ReadableEvent, event_pair};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const LOG: &str = "ServiceAm";

const SYSTEM_LANGUAGES: [&str; 20] = [
    "Japanese",
    "AmericanEnglish",
    "French",
    "German",
    "Italian",
    "Spanish",
    "Chinese",
    "Korean",
    "Dutch",
    "Portuguese",
    "Russian",
    "Taiwanese",
    "BritishEnglish",
    "CanadianFrench",
    "LatinAmericanSpanish",
    "SimplifiedChinese",
    "TraditionalChinese",
    "BrazilianPortuguese",
    "Polish",
    "Thai",
];
const TITLE_LANGUAGES: [&str; 18] = [
    "AmericanEnglish",
    "BritishEnglish",
    "Japanese",
    "French",
    "German",
    "LatinAmericanSpanish",
    "Spanish",
    "Italian",
    "Dutch",
    "CanadianFrench",
    "Portuguese",
    "Russian",
    "Korean",
    "TraditionalChinese",
    "SimplifiedChinese",
    "BrazilianPortuguese",
    "Polish",
    "Thai",
];
const SAVE_DATA_TYPES: [&str; 7] = [
    "System",
    "Account",
    "Bcat",
    "Device",
    "Temporary",
    "Cache",
    "SystemBcat",
];

/// Owners and host seams shared by every `IApplicationFunctions` object.
pub struct ApplicationFunctionsContext {
    pub wake: jinnxd_kernel::SchedulerWake,
    pub programs: Arc<LoadedPrograms>,
    pub accounts: Arc<AccountStore>,
    pub settings: Arc<RwLock<SettingsState>>,
    /// AM's FS client: `FsServices::application_save_data`.
    pub saves: Arc<ApplicationSaveData>,
    /// Session default: `InMemoryUserChannel`.
    pub user_channel: Arc<dyn UserChannel>,
    /// `None` when the host provides no program switching.
    pub program_transition: Option<Arc<dyn ProgramTransition>>,
    /// Session owner for native application plugin preparation.
    pub jit: Option<Arc<crate::jit::JitRuntime>>,
    /// The applet state, whose operation mode refresh event 210 exports to
    /// Switch 2 applications.
    pub applet: Arc<crate::applet::state::AppletState>,
    /// The console the application targets, which decides whether 210's
    /// event signals.
    pub target: jinnxd_content::GuestTarget,
}

/// The factory `AmEnvironment::application_functions` uses.
pub fn application_functions_factory(
    ctx: ApplicationFunctionsContext,
) -> ApplicationFunctionsFactory {
    let ctx = Arc::new(ctx);
    Arc::new(move |pid| Arc::new(ApplicationFunctions::new(ctx.clone(), pid)) as ServiceObject)
}

/// One application event exported to the guest once and then reused.
struct ExportedEvent {
    event: ReadableEvent,
    handle: Mutex<u32>,
}
impl ExportedEvent {
    /// An event nothing signals.
    fn new(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        Self::of(event_pair(wake).0)
    }
    /// Exports `event`, which its owner signals.
    fn of(event: ReadableEvent) -> Self {
        Self {
            event,
            handle: Mutex::new(0),
        }
    }
    fn reply(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut handle = self.handle.lock().unwrap();
        if *handle == 0 {
            *handle = crate::receiving_host(c.host)?
                .export_readable_event(&self.event)
                .map_err(|_| wire::native("service process handle table is full"))?;
        }
        Ok(ServiceReply {
            copy_handles: vec![*handle],
            ..ServiceReply::default()
        })
    }
}

pub struct ApplicationFunctions {
    ctx: Arc<ApplicationFunctionsContext>,
    /// Process that opened the application proxy.
    pid: u64,
    /// Sizes set by `ExtendSaveData`; until then `GetSaveDataSize` reports the
    /// control data's default sizes.
    save_sizes: Mutex<Option<(i64, i64)>>,
    gameplay_recording: AtomicBool,
    gpu_error_detected: ExportedEvent,
    friend_invitation: ExportedEvent,
    notification: ExportedEvent,
    health_warning_disappeared: ExportedEvent,
    operation_mode_refresh: ExportedEvent,
}

impl ApplicationFunctions {
    pub fn new(ctx: Arc<ApplicationFunctionsContext>, pid: u64) -> Self {
        Self {
            ctx: ctx.clone(),
            pid,
            save_sizes: Mutex::new(None),
            gameplay_recording: AtomicBool::new(false),
            gpu_error_detected: ExportedEvent::new(&ctx.wake),
            friend_invitation: ExportedEvent::new(&ctx.wake),
            notification: ExportedEvent::new(&ctx.wake),
            health_warning_disappeared: ExportedEvent::new(&ctx.wake),
            // Switch 1 has no operation mode refresh event; its 210 event
            // never signals, as in the reference.
            operation_mode_refresh: match ctx.target {
                jinnxd_content::GuestTarget::Nx2 => {
                    ExportedEvent::of(ctx.applet.operation_mode_refresh_event().clone())
                }
                jinnxd_content::GuestTarget::Nx1 => ExportedEvent::new(&ctx.wake),
            },
        }
    }

    fn process(&self) -> Result<Arc<LaunchContent>, ServiceFault> {
        self.ctx
            .programs
            .get(self.pid)
            .ok_or_else(|| wire::native("application process metadata missing"))
    }

    fn save_sizes(&self) -> Result<(i64, i64), ServiceFault> {
        match *self.save_sizes.lock().unwrap() {
            Some(sizes) => Ok(sizes),
            None => Ok(self.process()?.control.default_save_sizes()),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            1 => self.pop_launch_parameter(c),
            12 => {
                let title_id = u64::from_le_bytes(wire::input(c, 0)?);
                stub!("CreateApplicationAndRequestToStart", "titleId" = title_id);
                if title_id != 0 {
                    return Err(wire::native(
                        "CreateApplicationAndRequestToStart with a title ID is not implemented",
                    ));
                }
                self.execute_program(ProgramSpecifyKind::RestartProgram as u32, title_id)?;
                Ok(ServiceReply::default())
            }
            20 => {
                let user = wire::input::<16>(c, 0)?;
                let process = self.process()?;
                let (result, required) = self.ctx.saves.ensure(
                    process.metadata.view().program_id() & !0xf,
                    &process.control,
                    user,
                )?;
                Ok(ServiceReply {
                    result,
                    data: required.to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                })
            }
            21 => self.desired_language(),
            22 => {
                let result = u32::from_le_bytes(wire::input(c, 0)?);
                log::info!(
                    target: LOG,
                    "SetTerminateResult: Result = 0x{result:08x} ({}).",
                    crate::result_names::filesystem_result_text(result)
                );
                Ok(ServiceReply::default())
            }
            23 => Ok(wire::data(self.process()?.control.display_version_bytes())),
            25 => {
                let kind = u64::from_le_bytes(wire::input(c, 0)?);
                let user = wire::input::<16>(c, 8)?;
                let size = i64::from_le_bytes(wire::input(c, 24)?);
                let journal = i64::from_le_bytes(wire::input(c, 32)?);
                // The sizes are kept for `GetSaveDataSize`; the save is not extended.
                *self.save_sizes.lock().unwrap() = Some((size, journal));
                stub!(
                    "ExtendSaveData",
                    "saveDataType" = save_data_type(kind),
                    "userId" = uid_text(user),
                    "saveDataSize" = size,
                    "journalSize" = journal
                );
                Ok(wire::data(0u32.to_le_bytes()))
            }
            26 => {
                let kind = u64::from_le_bytes(wire::input(c, 0)?);
                let user = wire::input::<16>(c, 8)?;
                let (size, journal) = self.save_sizes()?;
                stub!(
                    "GetSaveDataSize",
                    "saveDataType" = save_data_type(kind),
                    "userId" = uid_text(user)
                );
                Ok(wire::data(pair(size, journal)))
            }
            27 => {
                let index = u64::from_le_bytes(wire::input(c, 0)?) as u16;
                let size = i64::from_le_bytes(wire::input(c, 8)?);
                let journal = i64::from_le_bytes(wire::input(c, 16)?);
                let process = self.process()?;
                Ok(
                    match self.ctx.saves.create_cache_storage(
                        process.metadata.view().program_id() & !0xf,
                        &process.control,
                        index,
                        size,
                        journal,
                    )? {
                        Ok((target, required)) => wire::data(pair(target as i64, required)),
                        Err(result) => ServiceReply::error(result),
                    },
                )
            }
            28 => {
                let (size, journal) = self.save_sizes()?;
                stub!("GetSaveDataSizeMax");
                Ok(wire::data(pair(size, journal)))
            }
            30 => stub("BeginBlockingHomeButtonShortAndLongPressed"),
            31 => stub("EndBlockingHomeButtonShortAndLongPressed"),
            32 => {
                let nano_seconds = u64::from_le_bytes(wire::input(c, 0)?);
                stub!("BeginBlockingHomeButton", "nanoSeconds" = nano_seconds);
                Ok(ServiceReply::default())
            }
            33 => stub("EndBlockingHomeButton"),
            40 => Ok(wire::data([1])),
            50 => {
                stub!("GetPseudoDeviceId");
                Ok(wire::data([0; 16]))
            }
            60 => {
                let enabled = boolean(c)?;
                stub!(
                    "SetMediaPlaybackStateForApplication",
                    "enabled" = log_bool(enabled)
                );
                Ok(ServiceReply::default())
            }
            65 => Ok(wire::data([u8::from(
                self.gameplay_recording.load(Ordering::Acquire),
            )])),
            // The transfer-memory copy handle stays open.
            66 => stub("InitializeGamePlayRecording"),
            67 => {
                let state = i32::from_le_bytes(wire::input(c, 0)?) != 0;
                self.gameplay_recording.store(state, Ordering::Release);
                stub!(
                    "SetGamePlayRecordingState",
                    "_gamePlayRecordingState" = log_bool(state)
                );
                Ok(ServiceReply::default())
            }
            90 => {
                let enabled = boolean(c)?;
                stub!(
                    "EnableApplicationCrashReport",
                    "applicationCrashReportEnabled" = log_bool(enabled)
                );
                Ok(ServiceReply::default())
            }
            100 => self.initialize_copyright_frame_buffer(c),
            101 => self.set_copyright_image(c),
            102 => {
                let visible = boolean(c)?;
                stub!(
                    "SetApplicationCopyrightVisibility",
                    "visible" = log_bool(visible)
                );
                Ok(ServiceReply::default())
            }
            110 | 111 => pdm::query_play_statistics(
                &self.ctx.accounts,
                &self.ctx.programs,
                c,
                c.command_id == 111,
            ),
            120 => {
                let kind = u32::from_le_bytes(wire::input(c, 0)?);
                let value = u64::from_le_bytes(wire::input(c, 8)?);
                stub!(
                    "ExecuteProgram",
                    "kind" = program_kind_text(kind),
                    "value" = value
                );
                self.execute_program(kind, value)?;
                Ok(ServiceReply::default())
            }
            121 => {
                self.ctx.user_channel.clear();
                Ok(ServiceReply::default())
            }
            122 => {
                let object = c
                    .objects
                    .first()
                    .cloned()
                    .flatten()
                    .ok_or_else(|| wire::native("input storage object missing"))?;
                let storage = (object.as_ref() as &dyn std::any::Any)
                    .downcast_ref::<StorageService>()
                    .ok_or_else(|| wire::native("input object is not a storage"))?;
                self.ctx.user_channel.push(storage.data().clone());
                Ok(ServiceReply::default())
            }
            123 => {
                let previous = self.ctx.user_channel.previous_index();
                stub!("GetPreviousProgramIndex", "previousProgramIndex" = previous);
                Ok(wire::data(previous.to_le_bytes()))
            }
            130 => self.gpu_error_detected.reply(c),
            140 => self.friend_invitation.reply(c),
            141 => {
                stub!("TryPopFromFriendInvitationStorageChannel");
                Ok(ServiceReply::error(NOT_AVAILABLE))
            }
            150 => self.notification.reply(c),
            160 => self.health_warning_disappeared.reply(c),
            210 => self.operation_mode_refresh.reply(c),
            // Switch 2 applications call 320 and then 321 while initialising
            // the application environment; their meaning is undocumented.
            // Some SDK versions send a 64-bit value with each and read no
            // output, others read two bytes from 320 and one from 321, so the
            // reply carries that zeroed output for either. 330 reads one byte,
            // also zero, as the reference implementations answer.
            320 => {
                stub!("Unknown320");
                Ok(wire::data(0u16.to_le_bytes()))
            }
            321 => {
                stub!("Unknown321");
                Ok(wire::data([0]))
            }
            330 => {
                stub!("Unknown330");
                Ok(wire::data([0]))
            }
            1001 => {
                self.ctx
                    .jit
                    .as_ref()
                    .ok_or_else(|| wire::native("JIT preparation is unavailable"))?
                    .prepare()?;
                Ok(ServiceReply::default())
            }
            _ => unreachable!(),
        }
    }

    fn pop_launch_parameter(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let data = match u32::from_le_bytes(wire::input(c, 0)?) {
            1 => self.ctx.user_channel.pop(),
            2 => {
                let user = self
                    .ctx
                    .accounts
                    .last_opened_user()
                    .ok_or_else(|| wire::native("no last opened user"))?;
                Some(Arc::new(Mutex::new(launch_params(user))))
            }
            3 => return Err(wire::native("launch parameter kind 3 is not supported")),
            _ => return Ok(ServiceReply::error(OBJECT_INVALID)),
        };
        Ok(match data {
            Some(data) => wire::object(Arc::new(StorageService::shared(data, false))),
            None => ServiceReply::error(NOT_AVAILABLE),
        })
    }

    /// Updates the user channel, then asks the host to switch programs.
    fn execute_program(&self, kind: u32, value: u64) -> Result<(), ServiceFault> {
        let transition = self
            .ctx
            .program_transition
            .as_ref()
            .ok_or_else(|| wire::native("program transition is not available"))?;
        self.ctx
            .user_channel
            .execute_program(kind, value)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        transition.execute_program(kind, value)
    }

    fn desired_language(&self) -> Result<ServiceReply, ServiceFault> {
        let mut code = self.ctx.settings.read().unwrap().language_code;
        let supported = self.process()?.control.supported_language_flags() as i32;
        let first = supported.trailing_zeros();
        if first > 15 {
            log::warn!(
                target: LOG,
                "GetDesiredLanguage: Application has zero supported languages"
            );
            return Ok(wire::data(code.to_le_bytes()));
        }
        if (1 << title_language(code)) & supported == 0 {
            let name = TITLE_LANGUAGES[first as usize];
            let language = SYSTEM_LANGUAGES.iter().position(|n| *n == name).unwrap();
            code = language_code(language as u32).unwrap();
            log::info!(
                target: LOG,
                "GetDesiredLanguage: Application doesn't support configured language. Using {name}"
            );
        }
        Ok(wire::data(code.to_le_bytes()))
    }

    fn initialize_copyright_frame_buffer(
        &self,
        c: &RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let width = i32::from_le_bytes(wire::input(c, 0)?);
        let height = i32::from_le_bytes(wire::input(c, 4)?);
        let size = u64::from_le_bytes(wire::input(c, 8)?);
        let handle = c
            .message
            .copy_handles()
            .next()
            .ok_or_else(|| wire::native("transfer memory handle missing"))?;
        // The address is read before the arguments are validated; a handle that
        // is not a transfer memory faults.
        let address = crate::receiving_host(c.host)?
            .transfer_memory_from_handle(handle)
            .ok_or_else(|| wire::native("copy handle is not a transfer memory"))?
            .address();
        let mut result = INVALID_PARAMETERS;
        if size & 0x3ffff == 0 && width <= 1280 && height <= 720 {
            stub!(
                "InitializeApplicationCopyrightFrameBufferImpl",
                "transferMemoryAddress" = address,
                "transferMemorySize" = size,
                "width" = width,
                "height" = height
            );
            result = 0;
        }
        if handle != 0 {
            crate::receiving_host(c.host)?.close_handle(handle)?;
        }
        Ok(ServiceReply::error(result))
    }

    fn set_copyright_image(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let buffer = wire::send_alias(c, 0)?;
        let x = i32::from_le_bytes(wire::input(c, 0)?);
        let y = i32::from_le_bytes(wire::input(c, 4)?);
        let width = i32::from_le_bytes(wire::input(c, 8)?);
        let height = i32::from_le_bytes(wire::input(c, 12)?);
        let mode = u32::from_le_bytes(wire::input(c, 16)?);
        let (position, size) = (buffer.address, buffer.size);
        let mut result = INVALID_PARAMETERS;
        if (y | x) >= 0 && width >= 1 && height >= 1 {
            stub!(
                "SetApplicationCopyrightImageImpl",
                "x" = x,
                "y" = y,
                "width" = width,
                "height" = height,
                "frameBufferPos" = position,
                "frameBufferSize" = size,
                "windowOriginMode" = mode
            );
            result = 0;
        }
        stub!(
            "SetApplicationCopyrightImage",
            "frameBufferPos" = position,
            "frameBufferSize" = size,
            "x" = x,
            "y" = y,
            "width" = width,
            "height" = height,
            "windowOriginMode" = mode
        );
        Ok(ServiceReply::error(result))
    }
}

impl Service for ApplicationFunctions {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && matches!(
                id,
                1 | 12
                    | 20..=23
                    | 25..=28
                    | 30..=33
                    | 40
                    | 50
                    | 60
                    | 65..=67
                    | 90
                    | 100..=102
                    | 110
                    | 111
                    | 120..=123
                    | 130
                    | 140
                    | 141
                    | 150
                    | 160
                    | 210
                    | 320
                    | 321
                    | 330
                    | 1001
            ))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}

fn stub(command: &str) -> Result<ServiceReply, ServiceFault> {
    stub!(command);
    Ok(ServiceReply::default())
}
fn boolean(c: &RequestContext<'_>) -> Result<bool, ServiceFault> {
    Ok(wire::input::<1>(c, 0)?[0] != 0)
}
fn pair(first: i64, second: i64) -> Vec<u8> {
    let mut data = first.to_le_bytes().to_vec();
    data.extend(second.to_le_bytes());
    data
}
/// The title language index for the configured language code. A code that is
/// not a system language selects American English, index 0.
fn title_language(code: i64) -> u32 {
    let Some(language) = (0..SYSTEM_LANGUAGES.len() as u32).find(|&i| language_code(i) == Ok(code))
    else {
        return 0;
    };
    let name = match SYSTEM_LANGUAGES[language as usize] {
        "Taiwanese" | "TraditionalChinese" => "TraditionalChinese",
        "Chinese" | "SimplifiedChinese" => "SimplifiedChinese",
        name => name,
    };
    TITLE_LANGUAGES.iter().position(|n| *n == name).unwrap() as u32
}
/// A user ID as the log prints it: the high then the low half in upper-case hex.
fn uid_text(user: [u8; 16]) -> String {
    let id = UserId::from_bytes(user);
    format!("{:016X}{:016X}", id.0[0], id.0[1])
}
fn save_data_type(kind: u64) -> String {
    SAVE_DATA_TYPES
        .get(kind as u8 as usize)
        .map_or_else(|| (kind as u8).to_string(), |name| (*name).to_owned())
}
fn program_kind_text(kind: u32) -> String {
    ProgramSpecifyKind::from_raw(kind).map_or_else(|| kind.to_string(), |kind| format!("{kind:?}"))
}
