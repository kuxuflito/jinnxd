use super::{Fingerprint, Incoming, State, Version, open, recover_before_launch, write};
use jinnxd_diagnostics::saves::{Job, SaveKey, SaveManager};
use jinnxd_filesystem::SaveAccess;
use jinnxd_local::ObjectId;
use std::{fs, path::PathBuf, sync::atomic::AtomicBool};

const TITLE: u64 = 0x0100_0000_0000_2000;
const SAVE: SaveKey = SaveKey {
    title: TITLE,
    user: None,
};

struct Recovery {
    data: tempfile::TempDir,
    manager: SaveManager,
    journal: PathBuf,
}

impl Recovery {
    fn new() -> Self {
        let data = tempfile::tempdir().unwrap();
        let manager = SaveManager::open(data.path()).unwrap();
        let journal = data
            .path()
            .join("remote/saves")
            .join(ObjectId::digest(b"pairing").to_string())
            .join(format!("{TITLE:016x}/device/state.json"));
        Self {
            data,
            manager,
            journal,
        }
    }

    fn set_save(&mut self, bytes: &[u8]) -> Fingerprint {
        let source = tempfile::tempdir().unwrap();
        fs::write(source.path().join("data"), bytes).unwrap();
        self.manager
            .import(
                SAVE,
                source.path(),
                None,
                &mut Job::new(&AtomicBool::new(false), &mut |_| {}),
            )
            .unwrap();
        self.local().unwrap()
    }

    fn local(&self) -> Option<Fingerprint> {
        let access = SaveAccess::acquire(self.data.path(), TITLE).unwrap();
        self.manager
            .fingerprint_with_access(
                SAVE,
                &mut Job::new(&AtomicBool::new(false), &mut |_| {}),
                &access,
            )
            .unwrap()
    }

    fn recover(&self) -> State {
        let access = SaveAccess::acquire(self.data.path(), TITLE).unwrap();
        recover_before_launch(self.data.path(), TITLE, &access).unwrap();
        open(&self.journal).unwrap()
    }
}

#[test]
fn launch_recovers_import_committed_before_journal_update() {
    let mut recovery = Recovery::new();
    let local = recovery.set_save(b"server save");
    let revision = ObjectId::digest(b"server revision");
    write(
        &recovery.journal,
        &State {
            incoming: Some(Incoming {
                revision: revision.clone(),
                fingerprint: local,
                previous: None,
                user: None,
            }),
            ..State::default()
        },
    )
    .unwrap();

    for _ in 0..2 {
        let state = recovery.recover();
        assert_eq!(state.parent.as_ref(), Some(&revision));
        assert_eq!(state.local, Some(local));
        assert!(state.incoming.is_none());
        assert!(state.conflict.is_none());
        assert_eq!(recovery.local(), Some(local));
    }
}

#[test]
fn launch_discards_intent_for_import_that_did_not_commit() {
    let mut recovery = Recovery::new();
    let local = recovery.set_save(b"local save");
    let parent = ObjectId::digest(b"earlier revision");
    write(
        &recovery.journal,
        &State {
            parent: Some(parent.clone()),
            local: Some(local),
            incoming: Some(Incoming {
                revision: ObjectId::digest(b"server revision"),
                fingerprint: [0; 32],
                previous: Some(local),
                user: None,
            }),
            ..State::default()
        },
    )
    .unwrap();

    let state = recovery.recover();
    assert_eq!(state.parent, Some(parent));
    assert_eq!(state.local, Some(local));
    assert!(state.incoming.is_none());
    assert!(state.conflict.is_none());
    assert_eq!(recovery.local(), Some(local));
}

#[test]
fn launch_retains_a_save_changed_after_import_intent() {
    let mut recovery = Recovery::new();
    let local = recovery.set_save(b"changed local save");
    let revision = ObjectId::digest(b"server revision");
    let previous = [1; 32];
    let parent = ObjectId::digest(b"earlier revision");
    write(
        &recovery.journal,
        &State {
            parent: Some(parent.clone()),
            local: Some(previous),
            incoming: Some(Incoming {
                revision: revision.clone(),
                fingerprint: [0; 32],
                previous: Some(previous),
                user: None,
            }),
            ..State::default()
        },
    )
    .unwrap();

    let state = recovery.recover();
    assert_eq!(state.parent, Some(parent));
    assert_eq!(state.local, Some(previous));
    assert!(state.incoming.is_none());
    assert_eq!(
        state.conflict,
        Some(Version {
            server: Some(revision),
            local: Some(local),
        }),
    );
    assert_eq!(recovery.local(), Some(local));
}
