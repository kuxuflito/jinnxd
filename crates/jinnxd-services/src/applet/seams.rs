//! Interfaces AM needs from services outside the applet manager. The runtime
//! composition supplies implementations; tests use small fakes. A command whose
//! seam is absent fails with an explicit host fault naming the owner instead of
//! reporting success.
//!
//! The indirect-layer registry is not here: the library applet session owns it
//! and VI calls into it.
use super::provider::{Cancellable, Reply};
use jinnxd_ipc::ServiceFault;
use std::sync::Arc;

/// SurfaceFlinger layers for `ISelfController` 40/44 (owner: VI).
pub trait DisplayLayers: Send + Sync {
    /// Creates a managed layer for the process and returns its layer ID.
    fn create_layer(&self, pid: u64) -> Result<i64, ServiceFault>;
    /// Selects the layer the display presents.
    fn set_render_layer(&self, layer: i64) -> Result<(), ServiceFault>;
}

/// Host screenshot for `ISelfController` 120 (owner: display capture).
pub trait Capture: Send + Sync {
    /// Requests a host screenshot.
    fn take_screenshot(&self) -> Result<(), ServiceFault>;
}

/// The `lbl` VR-mode switch used by `ICommonStateGetter` 51/53/54
/// (owner: the `lbl` service).
pub trait Backlight: Send + Sync {
    /// `lbl` command 26 (`EnableVrMode`) or 27 (`DisableVrMode`).
    fn set_vr_mode(&self, enabled: bool) -> Result<(), ServiceFault>;
}

/// Result of `NpadAssignment::validate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpadValidation {
    pub valid: bool,
    pub configured_count: i32,
    /// Player index of the primary controller (9, unknown, when none).
    pub primary_index: u32,
}

/// Controller assignment for the controller applet (owner: HID).
pub trait NpadAssignment: Send + Sync {
    /// Checks the connected controllers against the player range and accepted
    /// styles, skipping a handheld controller in docked mode.
    fn validate(&self, min_players: i32, max_players: i32, accepted_styles: u32) -> NpadValidation;
    /// The supported players, as player indices.
    fn supported_players(&self) -> Vec<u32>;
}

/// Outcome of a cabinet tag search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AmiiboScan {
    /// A device reached the tag-found state with this amiibo ID.
    Found(String),
    /// The search ended without a tag (the NFP owner dropped the reply).
    Abandoned,
}
impl Cancellable for AmiiboScan {
    fn cancelled() -> Self {
        Self::Abandoned
    }
}

/// Amiibo tag access for the cabinet applet (owner: NFP).
pub trait AmiiboTags: Send + Sync {
    fn open_settings(&self) -> Result<u64, ServiceFault>;
    fn complete_settings(
        &self,
        target: u64,
        operation: super::provider::AmiiboOperation,
        figure: &str,
        nickname: Option<&str>,
    ) -> Result<Vec<u8>, ServiceFault>;
    fn close_settings(&self, target: u64);
    /// Adds the player 1 device in the tag-search state. The NFP owner sends
    /// `found` once any device reaches the tag-found state, not only the one
    /// this call adds. Called with the applet session lock held: answer
    /// later, never block. The answer may run the applet synchronously on the
    /// sending thread, which then calls `update_nickname`: send `found` (or
    /// drop it) without holding locks that `update_nickname` or `end_search`
    /// take.
    fn begin_search(&self, found: Reply<AmiiboScan>) -> Result<(), ServiceFault>;
    /// Stores a new nickname for the amiibo.
    fn update_nickname(&self, amiibo_id: &str, nickname: &str) -> Result<(), ServiceFault>;
    /// Ends the cabinet search by removing the first NFP device; an empty
    /// device list is a fault.
    fn end_search(&self) -> Result<(), ServiceFault>;
}

/// Program transitions requested by `IApplicationFunctions` (owner: the runtime).
pub trait ProgramTransition: Send + Sync {
    /// Starts another program; `kind` is the guest's program specify kind.
    fn execute_program(&self, kind: u32, value: u64) -> Result<(), ServiceFault>;
}

/// Ends a process that asked to exit through `ISelfController::Exit`
/// (owner: the runtime). The console answers Exit and then terminates the
/// process from outside; the guest sleeps until it does.
pub trait ApplicationExit: Send + Sync {
    /// Requests the termination of process `pid`; the owner terminates it
    /// outside the current request, never inside it.
    fn exit(&self, pid: u64) -> Result<(), ServiceFault>;
}

/// Installed system titles (owner: the runtime's system content).
pub trait SystemContent: Send + Sync {
    /// Reads one file from an installed system data archive's RomFS (error
    /// applet message text). `Ok(None)` when the archive or file is absent;
    /// errors reading installed content propagate.
    fn read_system_data(&self, title_id: u64, path: &str) -> Result<Option<Vec<u8>>, ServiceFault>;
}

/// Seam implementations available to AM and the library applets.
#[derive(Clone, Default)]
pub struct Seams {
    pub display_layers: Option<Arc<dyn DisplayLayers>>,
    pub capture: Option<Arc<dyn Capture>>,
    pub backlight: Option<Arc<dyn Backlight>>,
    pub npads: Option<Arc<dyn NpadAssignment>>,
    pub amiibo: Option<Arc<dyn AmiiboTags>>,
    pub program_transition: Option<Arc<dyn ProgramTransition>>,
    pub application_exit: Option<Arc<dyn ApplicationExit>>,
    pub system_content: Option<Arc<dyn SystemContent>>,
}

/// Returns the seam or an explicit fault naming the missing owner.
pub fn require<'a, T: ?Sized>(
    seam: &'a Option<Arc<T>>,
    owner: &'static str,
) -> Result<&'a T, ServiceFault> {
    seam.as_deref()
        .ok_or_else(|| ServiceFault::Native(Box::new(Unavailable(owner))))
}

/// An AM dependency whose owner is not composed into this runtime.
#[derive(Debug)]
pub struct Unavailable(pub &'static str);
impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} is not available", self.0)
    }
}
impl std::error::Error for Unavailable {}
