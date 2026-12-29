use crate::{Result, SessionEvent};
use jinnxd_catalog::{LaunchContent, LaunchOptions, SelectionStore};
use jinnxd_content::keys::KeySet;
use jinnxd_gpu::shader_session::{PrewarmMode, ProcessShaderSession, TranslationTarget};
use jinnxd_kernel::{Process, ProcessRegistry};
use jinnxd_services::{
    applet::{functions::UserChannel, provider::AppletProvider},
    application::AccountStore,
    filesystem::{FsAccessLogSink, RomFsMods, process_services::NroPatches},
    sdk::AudioSettings,
    system::{logging::LogSink, prepo::PlayReportSink},
};
use std::sync::Arc;

/// The callback that receives a session's events.
pub type EventSink = Arc<dyn Fn(SessionEvent) + Send + Sync>;
type SaveRecovery =
    Arc<dyn Fn(&std::path::Path, u64, &jinnxd_filesystem::SaveAccess) -> Result<()> + Send + Sync>;

/// Application storage and mod policy operate on the final loader result.
pub trait ApplicationHooks: Send + Sync {
    /// Runs under the session lifecycle lock and must not call session controls.
    fn set_enabled_cheats(&self, _: &[String]) -> bool {
        false
    }
    fn disabled_mod_paths(&self) -> std::collections::BTreeSet<String> {
        std::collections::BTreeSet::new()
    }
    /// Collection precedes unpacked saves and executable loading. Package/NCA
    /// launches also search the configured mod roots; ExeFS retries do not recollect.
    fn collect_mods(&self, _: u64, _: &jinnxd_catalog::AddOnContentCatalog, _: bool) -> Result<()> {
        Ok(())
    }
    /// The program replacements of the enabled mods the last collection found for the program.
    fn program_replacements(&self) -> jinnxd_mods::ProgramReplacements {
        jinnxd_mods::ProgramReplacements::default()
    }
    fn prepare(&self, launch: &mut LaunchContent, options: LaunchOptions) -> Result<()>;
    fn prepare_exefs(
        &self,
        exefs: jinnxd_catalog::OpenedExeFs,
        options: LaunchOptions,
    ) -> Result<LaunchContent> {
        let mut launch = exefs
            .prepare(None, options)
            .map_err(|e| crate::Error::content(&e))?;
        self.prepare(&mut launch, options)?;
        Ok(launch)
    }
    fn process_created(
        &self,
        _: &Process,
        _: &LaunchContent,
        _firmware_version: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }
    /// Where the launch keeps what it learns about the title between sessions; none for a launch
    /// without an identity.
    fn title_cache_directory(&self, _: &LaunchContent) -> Option<std::path::PathBuf> {
        None
    }
    /// `prewarm` is the launch's static prewarm path: `Prepare` for the
    /// prepare-shaders action, `Stored` for a launch that plays. `translation` is the GPU path
    /// whose translations the static prewarm prepares and serves.
    fn shader_session(
        &self,
        _: &LaunchContent,
        _: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
        _: Option<std::path::PathBuf>,
        _: PrewarmMode,
        _: TranslationTarget,
    ) -> Result<Option<ProcessShaderSession>> {
        Ok(None)
    }
    fn poll(&self, _: &ProcessRegistry) -> Result<()> {
        Ok(())
    }
    fn pause(&self, _: bool) -> Result<()> {
        Ok(())
    }
    fn update_input(&self, _: &[jinnxd_common::input::ControllerSample]) {}
    fn shutdown(&self) -> Result<()> {
        Ok(())
    }
    fn user_channel(&self) -> Arc<dyn UserChannel>;
}

/// Hosts can replace UI, output and reporting without changing guest composition.
#[derive(Default)]
pub struct RuntimeProviders {
    pub keys: Option<KeySet>,
    pub selections: Option<SelectionStore>,
    pub selection_overrides: Option<jinnxd_catalog::LaunchSelectionOverrides>,
    pub accounts: Option<Arc<AccountStore>>,
    pub applets: Option<Arc<dyn AppletProvider>>,
    pub application: Option<Arc<dyn ApplicationHooks>>,
    pub romfs_mods: Option<RomFsMods>,
    pub nro_patches: Option<NroPatches>,
    pub audio: Option<AudioSettings>,
    pub guest_log: Option<LogSink>,
    pub fs_access_log: Option<FsAccessLogSink>,
    pub play_report: Option<PlayReportSink>,
    pub fatal_log: Option<jinnxd_services::system::fatal::FatalSink>,
    pub event_sink: Option<EventSink>,
    pub cache_activity: Option<crate::CacheActivitySink>,
    pub save_recovery: Option<SaveRecovery>,
    /// Watches the decompression of NSZ and XCZ content before the game
    /// starts, and can cancel it.
    pub decompression: Option<Arc<dyn jinnxd_catalog::DecompressionMonitor>>,
}

pub fn application_state_options(
    options: &crate::RuntimeOptions,
) -> crate::ApplicationStateOptions {
    let mut state = crate::ApplicationStateOptions::new(options.data_directory.clone());
    state.cpu_cache = options.cpu.persistent_cache;
    state.shader_cache = options.gpu.shader_cache;
    state.shader.dump_directory = options.gpu.shader_dump_directory.clone();
    state
}
