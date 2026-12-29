use jinnxd_filesystem::{
    DirectorySave, FileSystem, FsError, MultiCommitManager, OpenMode, SaveOptions,
};
mod support;
use std::sync::Arc;
use support::Temp;
#[test]
fn failed_provisional_commit_rolls_back_visited_saves() {
    let t = Temp::new();
    let a = Temp::new();
    let b = Temp::new();
    let context = Arc::new(DirectorySave::open(&t.0, SaveOptions::default()).unwrap());
    let first = Arc::new(DirectorySave::open(&a.0, SaveOptions::default()).unwrap());
    let second = Arc::new(
        DirectorySave::open(
            &b.0,
            SaveOptions {
                multi_commit_supported: false,
                ..SaveOptions::default()
            },
        )
        .unwrap(),
    );
    first.create_file("/new", 0).unwrap();
    second.create_file("/new", 0).unwrap();
    let mut manager = MultiCommitManager::default();
    manager.add(first.clone()).unwrap();
    manager.add(second.clone()).unwrap();
    assert_eq!(
        manager.commit(|| Ok(context.clone())),
        Err(FsError::fs(6384))
    );
    assert_eq!(first.entry_type("/new"), Err(FsError::PATH_NOT_FOUND));
    assert_eq!(second.entry_type("/new"), Err(FsError::PATH_NOT_FOUND));
    assert_eq!(
        context.entry_type("/commitinfo"),
        Err(FsError::PATH_NOT_FOUND)
    );
}
#[test]
fn final_commit_attempts_every_save_and_returns_first_error() {
    let t = Temp::new();
    let a = Temp::new();
    let b = Temp::new();
    let context = Arc::new(DirectorySave::open(&t.0, SaveOptions::default()).unwrap());
    let first = Arc::new(DirectorySave::open(&a.0, SaveOptions::default()).unwrap());
    let second = Arc::new(DirectorySave::open(&b.0, SaveOptions::default()).unwrap());
    first.create_file("/new", 0).unwrap();
    let _writer = first.open_file("/new", OpenMode::WRITE).unwrap();
    second.create_file("/new", 0).unwrap();
    let mut manager = MultiCommitManager::default();
    manager.add(first.clone()).unwrap();
    assert_eq!(manager.add(first.clone()), Err(FsError::DUPLICATE_COMMIT));
    manager.add(second.clone()).unwrap();
    assert_eq!(
        manager.commit(|| Ok(context.clone())),
        Err(FsError::WRITABLE_FILE_OPEN)
    );
    assert!(b.0.join("0/new").exists());
    assert!(!a.0.join("0/new").exists());
    assert_eq!(
        context.entry_type("/commitinfo"),
        Err(FsError::PATH_NOT_FOUND)
    );
}

#[test]
fn member_limits_and_directory_context_recovery_match_source() {
    use jinnxd_filesystem::HostFileSystem;
    let context = Temp::new();
    let fs = Arc::new(HostFileSystem::open(&context.0, true).unwrap());
    let mut manager = MultiCommitManager::default();
    let roots: Vec<_> = (0..11).map(|_| Temp::new()).collect();
    for root in &roots[..10] {
        manager
            .add(Arc::new(HostFileSystem::open(&root.0, false).unwrap()))
            .unwrap();
    }
    assert_eq!(
        manager.add(Arc::new(HostFileSystem::open(&roots[10].0, false).unwrap())),
        Err(FsError::COMMIT_LIMIT)
    );
    fs.create_file("/commitinfo", 512).unwrap();
    fs.open_file("/commitinfo", OpenMode::WRITE)
        .unwrap()
        .write(0, &[0xff; 24], true)
        .unwrap();
    MultiCommitManager::recover_directory_context(fs.as_ref()).unwrap();
    assert_eq!(fs.entry_type("/commitinfo"), Err(FsError::PATH_NOT_FOUND));
}

#[test]
fn successful_multi_commit_commits_context_exactly_three_times() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let t = Temp::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let clock_calls = calls.clone();
    let context = Arc::new(
        DirectorySave::open_with_clock(
            &t.0,
            SaveOptions::default(),
            Arc::new(move || {
                clock_calls.fetch_add(1, Ordering::SeqCst);
                Some(123)
            }),
        )
        .unwrap(),
    );
    MultiCommitManager::default()
        .commit(|| Ok(context.clone()))
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        context.entry_type("/commitinfo"),
        Err(FsError::PATH_NOT_FOUND)
    );
}
