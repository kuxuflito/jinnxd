//! The setup steps and the Keys and firmware page on the worker: the first
//! run, a step on its own (the library banner, a game-start fix), the page,
//! their picks and their installs. Every setup command is answered with the
//! step's view, or `None` once it closed; every page command with the page's
//! view.
use super::{Backend, Purpose, folders::FolderError};
use crate::frontend_services::{
    recovery, storage, store::Result, system_files::SystemFiles, worker::Output,
};
use jinnxd_catalog::{ContentLoader, KeyDiscovery, SelectionStore};
use jinnxd_content::keys::KeySet;
use jinnxd_host::{
    frontend::services::{
        Event, SetupCommand, SetupDialog, SetupLine, SetupStep, SetupView, SystemFilesCommand,
        SystemFilesFailure, SystemFilesResult, SystemFilesStatus, SystemFilesView,
    },
    ui::Entry,
};
use std::path::{Path, PathBuf};

/// What a setup step picks in the storage browser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend_services) enum Pick {
    /// A `.keys` file, or a folder that holds `prod.keys`.
    Keys,
    /// A firmware ZIP or XCI, or a folder of firmware archives.
    Firmware,
    /// The games folder.
    Folder,
}

/// Where a keys or firmware pick, its install and its dialogs show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend_services) enum At {
    Step,
    Page,
}

/// A firmware package read for the confirmation.
struct Package {
    path: PathBuf,
    version: String,
    at: At,
}

/// A step or the page as it shows, to show again with a dialog over it.
enum Shown {
    Step(SetupView),
    Page(SystemFilesView),
}
impl Shown {
    fn with(&self, dialog: SetupDialog) -> Event {
        match self {
            Self::Step(view) => Event::Setup(Some(SetupView {
                dialog: Some(dialog),
                ..view.clone()
            })),
            Self::Page(view) => Event::SystemFilesPage(SystemFilesView {
                dialog: Some(dialog),
                ..view.clone()
            }),
        }
    }
}

/// A setup page's run: the first run, or one step on its own.
struct Flow {
    first_run: bool,
    step: SetupStep,
    /// The previous step's result, shown under this step's rows.
    carry: Option<SetupLine>,
    /// A game-start fix: the game to start after a success.
    launch_after: Option<Entry>,
    /// The fix opened the storage browser at once: cancelling it closes the
    /// step.
    at_once: bool,
}
impl Flow {
    fn new(first_run: bool, step: SetupStep) -> Self {
        Self {
            first_run,
            step,
            carry: None,
            launch_after: None,
            at_once: false,
        }
    }
}

#[derive(Default)]
pub(super) struct Setup {
    flow: Option<Flow>,
    status: SystemFilesStatus,
    /// The firmware read for the confirmation.
    package: Option<Package>,
    /// The failure under a step's rows.
    failure: Option<SetupLine>,
    /// The line under the page's rows.
    page_result: Option<SystemFilesResult>,
    /// The folder of the last keys or firmware pick; the next one starts
    /// there.
    pick_folder: Option<PathBuf>,
}

impl Backend {
    /// Reads the keys and firmware, then opens the first step on a first run.
    pub(in crate::frontend_services) fn start_setup(&mut self, first_run: bool, output: &Output) {
        self.read_system_files(output);
        if first_run {
            self.setup.flow = Some(Flow::new(true, SetupStep::Keys));
            self.show_setup(output);
        }
    }
    /// Reads the installed keys and firmware again and sends them.
    pub(super) fn read_system_files(&mut self, output: &Output) {
        let keys_file = self.keys_file();
        let files = SystemFiles {
            data: &self.store.data,
            keys_file: keys_file.as_deref(),
        };
        self.setup.status = files.status(self.loader.keys(), self.options);
        output.deliver(Event::SystemFiles(self.setup.status.clone()));
    }
    fn keys_file(&self) -> Option<PathBuf> {
        self.store
            .effective()
            .ok()
            .and_then(|config| config.paths.keys_file)
    }
    /// Reads the keys again: the keys file the settings name, or the data
    /// folder's.
    pub(super) fn reload_keys(&mut self) -> Result<()> {
        let mut keys = KeySet::default();
        let system = self.store.data.join("system");
        match self.keys_file() {
            Some(path) => jinnxd_catalog::load_keys_file(&path, &system, &mut keys)
                .map(drop)
                .map_err(|e| e.to_string())?,
            None => KeyDiscovery::new(None, system)
                .reload(&mut keys)
                .map(drop)
                .map_err(|e| e.to_string())?,
        }
        self.loader = ContentLoader::new(keys, SelectionStore::new(self.store.data.join("games")));
        Ok(())
    }
    pub(super) fn setup_command(&mut self, command: SetupCommand, output: &Output) -> Result<()> {
        let step = self.setup.flow.as_ref().map(|flow| flow.step);
        match command {
            // Firmware without keys: Install keys goes back to the Keys step.
            SetupCommand::InstallKeys if step == Some(SetupStep::Firmware) => {
                self.go_to(SetupStep::Keys, None)
            }
            SetupCommand::InstallKeys if step == Some(SetupStep::Keys) => {
                return self.begin_pick(At::Step, Pick::Keys, output).map(drop);
            }
            SetupCommand::InstallFirmware if step == Some(SetupStep::Firmware) => {
                return self.begin_pick(At::Step, Pick::Firmware, output).map(drop);
            }
            SetupCommand::AddFolder if step == Some(SetupStep::GamesFolder) => {
                return self.begin_pick(At::Step, Pick::Folder, output).map(drop);
            }
            SetupCommand::Next | SetupCommand::Back if self.setup.package.is_none() => {
                match self
                    .setup
                    .flow
                    .as_ref()
                    .map(|flow| command_moves(&command, flow))
                {
                    Some(Move::Close) => {
                        self.close_setup(output);
                        return Ok(());
                    }
                    Some(Move::Finish) => {
                        self.finish_setup(output);
                        return Ok(());
                    }
                    Some(Move::To(step)) => self.go_to(step, None),
                    Some(Move::Stay) | None => {}
                }
            }
            SetupCommand::Install => {
                if let Some(package) = self.take_package(At::Step) {
                    self.install_firmware(package, output);
                    return Ok(());
                }
            }
            SetupCommand::Cancel => drop(self.take_package(At::Step)),
            SetupCommand::BannerOpen if self.setup.flow.is_none() => {
                if !self.setup.status.keys {
                    self.open_step(Flow::new(false, SetupStep::Keys));
                }
            }
            SetupCommand::FixKeys { entry } if self.setup.flow.is_none() => {
                let mut flow = Flow::new(false, SetupStep::Keys);
                flow.launch_after = Some(entry);
                self.open_step(flow);
                let opened = self.begin_pick(At::Step, Pick::Keys, output)?;
                if let Some(flow) = &mut self.setup.flow {
                    flow.at_once = opened;
                }
                return Ok(());
            }
            _ => {}
        }
        self.show_setup(output);
        Ok(())
    }
    /// A Keys and firmware page command. Opening the page drops an earlier
    /// result and confirmation and reads the status again.
    pub(super) fn system_files_command(
        &mut self,
        command: SystemFilesCommand,
        output: &Output,
    ) -> Result<()> {
        match command {
            SystemFilesCommand::Open => {
                self.setup.page_result = None;
                drop(self.take_package(At::Page));
                self.read_system_files(output);
            }
            SystemFilesCommand::InstallKeys => {
                return self.begin_pick(At::Page, Pick::Keys, output).map(drop);
            }
            SystemFilesCommand::InstallFirmware => {
                return self.begin_pick(At::Page, Pick::Firmware, output).map(drop);
            }
            SystemFilesCommand::Install => {
                if let Some(package) = self.take_package(At::Page) {
                    self.install_firmware(package, output);
                    return Ok(());
                }
            }
            SystemFilesCommand::Cancel => drop(self.take_package(At::Page)),
        }
        self.show(At::Page, output);
        Ok(())
    }
    /// The package read for `at`'s confirmation, which closes.
    fn take_package(&mut self, at: At) -> Option<Package> {
        self.setup.package.take_if(|package| package.at == at)
    }
    fn open_step(&mut self, flow: Flow) {
        self.setup.flow = Some(flow);
        self.setup.failure = None;
        self.setup.package = None;
    }
    fn go_to(&mut self, step: SetupStep, carry: Option<SetupLine>) {
        if let Some(flow) = &mut self.setup.flow {
            flow.step = step;
            flow.carry = carry;
        }
        self.setup.failure = None;
        self.setup.package = None;
    }
    /// An install or the folder succeeded on its step: the first run moves
    /// on, carrying the result line; a step on its own closes, and a fix
    /// then starts its game.
    fn succeeded(&mut self, line: Option<SetupLine>, output: &Output) {
        let Some(flow) = &mut self.setup.flow else {
            return;
        };
        if !flow.first_run {
            let game = flow.launch_after.take();
            self.close_setup(output);
            if let Some(entry) = game {
                output.deliver(Event::Launch(entry));
            }
            return;
        }
        match next_step(flow.step) {
            Some(step) => {
                self.go_to(step, line);
                self.show_setup(output);
            }
            None => self.finish_setup(output),
        }
    }
    /// Done on the last step: setup is not shown again.
    fn finish_setup(&mut self, output: &Output) {
        recovery::setup_done(&self.store);
        self.close_setup(output);
    }
    fn close_setup(&mut self, output: &Output) {
        self.setup.flow = None;
        self.setup.failure = None;
        self.setup.package = None;
        output.deliver(Event::Setup(None));
    }
    fn fail(
        &mut self,
        at: At,
        failure: SystemFilesFailure,
        path: Option<PathBuf>,
        output: &Output,
    ) {
        match at {
            At::Step => self.setup.failure = Some(SetupLine::Failed(failure, path)),
            At::Page => self.setup.page_result = Some(SystemFilesResult::Failed(failure, path)),
        }
        self.show(at, output);
    }
    /// The page's install succeeded, or the step's, which moves on.
    fn installed(&mut self, at: At, line: SetupLine, output: &Output) {
        match at {
            At::Step => self.succeeded(Some(line), output),
            At::Page => {
                self.setup.page_result = Some(match line {
                    SetupLine::KeysInstalled => SystemFilesResult::KeysInstalled,
                    _ => SystemFilesResult::FirmwareInstalled,
                });
                self.show_page(output);
            }
        }
    }
    fn playing(&self) -> bool {
        self.resources.ensure_idle(None).is_err()
    }
    /// Opens the storage browser over the step or the page; false when it
    /// refuses the pick and shows why, or another pick is open.
    fn begin_pick(&mut self, at: At, pick: Pick, output: &Output) -> Result<bool> {
        if pick != Pick::Folder && self.playing() {
            self.fail(at, SystemFilesFailure::GameRunning, None, output);
            return Ok(false);
        }
        if pick == Pick::Firmware && !self.setup.status.keys {
            self.fail(at, SystemFilesFailure::KeysNeeded, None, output);
            return Ok(false);
        }
        match at {
            At::Step => self.setup.failure = None,
            At::Page => self.setup.page_result = None,
        }
        self.show(at, output);
        self.browse(Purpose::Setup(pick, at), output)
    }
    /// Where a keys or firmware pick starts: the folder of the last one,
    /// else the content start.
    pub(super) fn setup_pick_start(&self) -> PathBuf {
        self.setup
            .pick_folder
            .clone()
            .filter(|folder| folder.is_dir())
            .unwrap_or_else(|| storage::content_start(&self.library_folders()))
    }
    pub(super) fn setup_pick_cancelled(&mut self, at: At, output: &Output) -> Result<()> {
        if at == At::Page {
            self.show_page(output);
        } else if self.setup.flow.as_ref().is_some_and(|flow| flow.at_once) {
            // A fix opened the browser at once: nothing was asked of the step.
            self.close_setup(output);
        } else {
            self.show_setup(output);
        }
        Ok(())
    }
    pub(super) fn setup_picked(
        &mut self,
        pick: Pick,
        at: At,
        path: PathBuf,
        output: &Output,
    ) -> Result<()> {
        if let Some(flow) = self.setup.flow.as_mut().filter(|_| at == At::Step) {
            flow.at_once = false;
        }
        if pick != Pick::Folder {
            // The next keys or firmware pick starts in the folder that holds this one.
            self.setup.pick_folder = path.parent().map(Path::to_owned);
        }
        if pick != Pick::Folder && self.playing() {
            self.fail(at, SystemFilesFailure::GameRunning, None, output);
            return Ok(());
        }
        match pick {
            Pick::Keys => self.install_keys(path, at, output),
            Pick::Firmware => self.read_firmware(path, at, output),
            // A folder already in the list does the step's job too.
            Pick::Folder => match self.add_folder(&path) {
                Ok(added) => {
                    if added {
                        self.refresh(output)?;
                    }
                    self.succeeded(None, output);
                }
                Err(error) => {
                    // A full disk reads as not enough space; any other
                    // failure gives its own message.
                    self.setup.failure = Some(match error {
                        FolderError::Save(save) if save.disk_full() => {
                            SetupLine::Failed(SystemFilesFailure::NotEnoughSpace, None)
                        }
                        error => SetupLine::FolderFailed(error.to_string()),
                    });
                    self.show_setup(output);
                }
            },
        }
        Ok(())
    }
    fn install_keys(&mut self, path: PathBuf, at: At, output: &Output) {
        self.show_dialog(at, SetupDialog::InstallingKeys, output);
        let installed = SystemFiles {
            data: &self.store.data,
            keys_file: None,
        }
        .install_keys(&path);
        if installed.is_ok() {
            // Installed; a key set that does not load now is read again at
            // the next launch.
            if let Err(error) = self.reload_keys() {
                log::warn!(target: "Application", "Couldn't reload the keys: {error}");
            }
        }
        self.read_system_files(output);
        match installed {
            Ok(()) => {
                // Games that could not be read without keys show now.
                if let Err(error) = self.refresh(output) {
                    output.emit(Event::Error { message: error });
                }
                self.installed(at, SetupLine::KeysInstalled, output);
            }
            Err(failure) => self.fail(at, failure, Some(path), output),
        }
    }
    fn read_firmware(&mut self, path: PathBuf, at: At, output: &Output) {
        self.show_dialog(at, SetupDialog::ReadingFirmware, output);
        let read = SystemFiles {
            data: &self.store.data,
            keys_file: None,
        }
        .read_firmware(&path, self.loader.keys(), self.options);
        match read {
            Ok(version) => {
                self.setup.package = Some(Package { path, version, at });
                self.show(at, output);
            }
            Err(failure) => self.fail(at, failure, Some(path), output),
        }
    }
    fn install_firmware(&mut self, package: Package, output: &Output) {
        let Package { path, version, at } = package;
        if self.playing() {
            self.fail(at, SystemFilesFailure::GameRunning, None, output);
            return;
        }
        let installing = |percent| SetupDialog::InstallingFirmware {
            version: version.clone(),
            percent,
        };
        let Some(shown) = self.shown(at) else {
            return;
        };
        output.deliver(shown.with(installing(0)));
        let mut reported = 0;
        let installed = SystemFiles {
            data: &self.store.data,
            keys_file: None,
        }
        .install_firmware(&path, self.loader.keys(), self.options, &mut |percent| {
            if percent != reported {
                reported = percent;
                output.deliver(shown.with(installing(percent)));
            }
        });
        self.read_system_files(output);
        match installed {
            Ok(()) => self.installed(at, SetupLine::FirmwareInstalled(version), output),
            Err(failure) => self.fail(at, failure, Some(path), output),
        }
    }
    /// The step or the page as it shows; `None` while no step is open.
    fn shown(&self, at: At) -> Option<Shown> {
        match at {
            At::Step => self.setup_view().map(Shown::Step),
            At::Page => Some(Shown::Page(self.page_view())),
        }
    }
    fn show_dialog(&self, at: At, dialog: SetupDialog, output: &Output) {
        if let Some(shown) = self.shown(at) {
            output.deliver(shown.with(dialog));
        }
    }
    fn show(&self, at: At, output: &Output) {
        match at {
            At::Step => self.show_setup(output),
            At::Page => self.show_page(output),
        }
    }
    fn show_setup(&self, output: &Output) {
        output.deliver(Event::Setup(self.setup_view()));
    }
    fn show_page(&self, output: &Output) {
        output.deliver(Event::SystemFilesPage(self.page_view()));
    }
    /// The firmware confirmation for `at`, while its package waits.
    fn firmware_confirmation(&self, at: At) -> Option<SetupDialog> {
        let package = self
            .setup
            .package
            .as_ref()
            .filter(|package| package.at == at)?;
        Some(SetupDialog::Confirm {
            version: package.version.clone(),
            replaces: self.setup.status.firmware.clone(),
            file: package
                .path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
        })
    }
    /// The page: the status, the confirmation over it while there is one,
    /// and the last result.
    fn page_view(&self) -> SystemFilesView {
        SystemFilesView {
            status: self.setup.status.clone(),
            dialog: self.firmware_confirmation(At::Page),
            result: self.setup.page_result.clone(),
        }
    }
    /// The step as it shows: the firmware confirmation over it while there
    /// is one; under the rows a failure, else the step's own status when it
    /// is met (or Firmware waits for keys), else the previous step's result.
    fn setup_view(&self) -> Option<SetupView> {
        let flow = self.setup.flow.as_ref()?;
        let status = &self.setup.status;
        let dialog = self.firmware_confirmation(At::Step);
        let line = self.setup.failure.clone().or_else(|| match flow.step {
            SetupStep::Keys if status.keys => Some(SetupLine::KeysInstalled),
            SetupStep::Firmware if !status.keys => Some(SetupLine::KeysFirst),
            SetupStep::Firmware if status.firmware.is_some() => {
                status.firmware.clone().map(SetupLine::FirmwareInstalled)
            }
            _ => flow.carry.clone(),
        });
        Some(SetupView {
            step: flow.step,
            first_run: flow.first_run,
            keys_installed: status.keys,
            dialog,
            line,
        })
    }
}

/// Where Next (Skip, Done) or Back takes a step.
enum Move {
    Close,
    Finish,
    To(SetupStep),
    Stay,
}
fn command_moves(command: &SetupCommand, flow: &Flow) -> Move {
    // A step on its own has none before or after it.
    if !flow.first_run {
        return Move::Close;
    }
    match command {
        SetupCommand::Next => next_step(flow.step).map_or(Move::Finish, Move::To),
        _ => previous_step(flow.step).map_or(Move::Stay, Move::To),
    }
}
fn next_step(step: SetupStep) -> Option<SetupStep> {
    match step {
        SetupStep::Keys => Some(SetupStep::Firmware),
        SetupStep::Firmware => Some(SetupStep::GamesFolder),
        SetupStep::GamesFolder => Some(SetupStep::NameAndAvatar),
        SetupStep::NameAndAvatar => None,
    }
}
fn previous_step(step: SetupStep) -> Option<SetupStep> {
    match step {
        SetupStep::Keys => None,
        SetupStep::Firmware => Some(SetupStep::Keys),
        SetupStep::GamesFolder => Some(SetupStep::Firmware),
        SetupStep::NameAndAvatar => Some(SetupStep::GamesFolder),
    }
}
