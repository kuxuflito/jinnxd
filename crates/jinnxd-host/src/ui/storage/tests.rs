use super::*;
use crate::frontend::services::*;
use crate::input::Input;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Default)]
struct Port {
    commands: Mutex<Vec<Command>>,
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.commands.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    fn last(&self) -> Command {
        self.commands
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("a command")
    }
    fn listed(&self) -> StorageRequest {
        match self.last() {
            Command::Storage(StorageCommand::List(request)) => request,
            command => panic!("not a listing: {command:?}"),
        }
    }
}

fn entry(folder: &Path, name: &str, is_folder: bool) -> StorageEntry {
    StorageEntry {
        name: name.into(),
        path: folder.join(name),
        folder: is_folder,
    }
}
/// Answers the outstanding listing with `entries`.
fn answer(screens: &mut StorageScreens, port: &Arc<Port>, entries: Vec<StorageEntry>) {
    let request = port.listed();
    let services: Services = port.clone();
    let page = StoragePage {
        sequence: request.sequence,
        parent: request.folder.parent().map(Path::to_path_buf),
        folder: request.folder,
        entries,
        more: false,
        error: None,
    };
    screens.storage_event(&services, StorageEvent::Page(page));
}
fn press(screens: &mut StorageScreens, action: Action, times: usize) {
    for _ in 0..times {
        screens.act(action);
    }
}
fn open(select: StorageSelect) -> (StorageScreens, Arc<Port>) {
    let port = Arc::new(Port::default());
    let services: Services = port.clone();
    let mut screens = StorageScreens::default();
    screens.storage_event(
        &services,
        StorageEvent::Open(StorageOptions {
            title: "Install keys".into(),
            start: "/start".into(),
            select,
            extensions: vec![".keys".into()],
            locations: vec![StorageLocation {
                label: "Home".into(),
                path: "/home".into(),
            }],
        }),
    );
    (screens, port)
}
/// The first entry of a pick that takes folders.
const FIRST_ENTRY: usize = 6;

#[test]
fn back_walks_the_history_with_its_focus_then_cancels_the_pick() {
    let (mut screens, port) = open(StorageSelect::FolderOrFile);
    let start = Path::new("/start");
    assert_eq!(port.listed().folder, start);
    // A stale page changes nothing.
    let services: Services = port.clone();
    screens.storage_event(
        &services,
        StorageEvent::Page(StoragePage {
            sequence: port.listed().sequence + 7,
            folder: start.into(),
            parent: None,
            entries: Vec::new(),
            more: false,
            error: None,
        }),
    );
    answer(&mut screens, &port, vec![entry(start, "a", true)]);
    press(&mut screens, Action::Down, FIRST_ENTRY);
    screens.act(Action::Accept);
    assert_eq!(port.listed().folder, start.join("a"));
    answer(
        &mut screens,
        &port,
        vec![entry(&start.join("a"), "b", true)],
    );
    press(&mut screens, Action::Down, FIRST_ENTRY);
    screens.act(Action::Accept);
    assert_eq!(port.listed().folder, start.join("a/b"));
    answer(&mut screens, &port, Vec::new());
    press(&mut screens, Action::Back, 2);
    // The start folder's focus is back on "a".
    screens.act(Action::Accept);
    assert_eq!(port.listed().folder, start.join("a"));
    // Back drops the outstanding listing; the next Back cancels the pick.
    press(&mut screens, Action::Back, 2);
    assert!(matches!(
        port.last(),
        Command::Storage(StorageCommand::Chosen(None))
    ));
    assert!(!screens.shown());
}

#[test]
fn search_and_hidden_files_list_again_and_a_file_is_chosen() {
    let (mut screens, port) = open(StorageSelect::File);
    let start = Path::new("/start");
    answer(&mut screens, &port, vec![entry(start, "prod.keys", false)]);
    // Hidden files (row 3) lists the folder again with them shown.
    press(&mut screens, Action::Down, 3);
    screens.act(Action::Accept);
    let request = port.listed();
    assert!(request.show_hidden);
    assert_eq!(request.folder, start);
    answer(&mut screens, &port, vec![entry(start, "prod.keys", false)]);
    // Search (row 2) opens the keyboard over the folder.
    screens.act(Action::Up);
    screens.act(Action::Accept);
    screens
        .keyboard_mut()
        .expect("the search keyboard")
        .input(&Input::Text("prod".into()));
    screens.act(Action::Submit);
    let request = port.listed();
    assert_eq!(request.query, "prod");
    assert!(
        request.show_hidden,
        "the search keeps the listing's options"
    );
    assert!(screens.keyboard().is_none());
    answer(&mut screens, &port, vec![entry(start, "prod.keys", false)]);
    // A file pick has no "Select this folder": the entry follows Refresh.
    press(&mut screens, Action::Down, 3);
    screens.act(Action::Accept);
    assert!(matches!(
        port.last(),
        Command::Storage(StorageCommand::Chosen(Some(path))) if path == start.join("prod.keys")
    ));
}

#[test]
fn folders_confirm_cancel_removal_and_wait_for_answer() {
    let port = Arc::new(Port::default());
    let services: Services = port.clone();
    let mut screens = StorageScreens::default();
    screens.open_folders(&services);
    let request = |port: &Port| match port.last() {
        Command::Folders { request, operation } => (request, operation),
        command => panic!("not a folders request: {command:?}"),
    };
    let (opened, operation) = request(&port);
    assert_eq!(operation, FoldersOperation::Open);
    let folder = |path: &str, available| GameFolder {
        path: PathBuf::from(path),
        available,
    };
    screens.folders_event(FoldersEvent {
        request: opened,
        result: Ok(FoldersDocument {
            folders: vec![folder("/games", true), folder("/usb", false)],
            notice: None,
        }),
    });
    // Up wraps from Add folder to Back; Down returns to Add folder and then
    // the first folder.
    screens.act(Action::Up);
    press(&mut screens, Action::Down, 2);
    // The confirmation starts on Cancel, which returns to the folder.
    screens.act(Action::Accept);
    screens.act(Action::Accept);
    screens.act(Action::Accept);
    screens.act(Action::Down);
    screens.act(Action::Accept);
    let (removing, operation) = request(&port);
    assert_eq!(operation, FoldersOperation::Remove("/games".into()));
    // While the answer is outstanding only Back acts: it closes the screen.
    let sent = port.commands.lock().unwrap().len();
    press(&mut screens, Action::Accept, 2);
    assert_eq!(port.commands.lock().unwrap().len(), sent);
    screens.folders_event(FoldersEvent {
        request: removing + 1,
        result: Err("stale".into()),
    });
    screens.act(Action::Back);
    assert!(!screens.shown());
}
