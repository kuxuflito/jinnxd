use super::*;
use crate::frontend_services::{
    game_tools::GameTools,
    lease::{LaunchPurpose, Target},
    precompile::Precompile,
};
use std::{fs, path::Path, time::Instant};
static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
struct Fixture {
    root: PathBuf,
    tools: Option<GameTools>,
    precompile: Precompile,
    resources: Arc<Resources>,
    entries: Vec<Entry>,
    output: Output,
    ready: Receiver<()>,
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "game-tools-owner-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let resources = Arc::new(Resources::default());
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let (wake, ready) = mpsc::sync_channel(32);
        let output = Output {
            waker: Arc::new(Mutex::new(Some(Arc::new(move || {
                let _ = wake.try_send(());
            })))),
            events: Arc::new(Mutex::new(EventBuffer::default())),
            cancel: Default::default(),
            closed: Default::default(),
        };
        Self {
            tools: Some(GameTools::new(root.join("games"), resources.clone())),
            precompile: Precompile::new(&store),
            root,
            resources,
            entries: vec![],
            output,
            ready,
        }
    }
    fn command(&mut self, visit: u64, request: u64, operation: GameToolsCommand) {
        self.tools
            .as_mut()
            .unwrap()
            .command(visit, request, operation, &self.entries, &self.output)
            .unwrap();
    }
    fn next(&mut self, accepts: impl Fn(&GameToolsDocument) -> bool) -> GameToolsDocument {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            self.tools
                .as_mut()
                .unwrap()
                .poll(&mut self.precompile, &self.entries, &self.output);
            while let Some(event) = self.output.events.lock().unwrap().queued.pop_front() {
                if let Event::GameTools(GameToolsEvent {
                    result: Ok(document),
                    ..
                }) = event
                    && accepts(&document)
                {
                    return document;
                }
            }
            assert!(Instant::now() < deadline, "game tools owner watchdog");
            let _ = self.ready.recv_timeout(Duration::from_millis(20));
        }
    }
    fn cartridge(&mut self, title: u64, valid_padding: bool) -> Entry {
        let path = self.root.join(format!("{title:x}.xci"));
        let mut bytes = vec![0xff; 0x8200];
        bytes[0x100..0x104].copy_from_slice(b"HEAD");
        bytes[0x10d] = 0xfa;
        bytes[0x118..0x11c].copy_from_slice(&63_u32.to_le_bytes());
        if !valid_padding {
            bytes[0x8000] = 0;
        }
        fs::write(&path, bytes).unwrap();
        let entry = entry(path, title);
        self.entries.push(entry.clone());
        entry
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        drop(self.tools.take());
        fs::remove_dir_all(&self.root).unwrap();
    }
}
fn entry(path: PathBuf, title: u64) -> Entry {
    Entry {
        path,
        application_id: title,
        name: format!("Game {title:x}"),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
fn put(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

#[test]
fn queued_cache_work_blocks_aliases_and_invalidates_old_visit() {
    let mut fixture = Fixture::new();
    let game = entry(fixture.root.join("game.nro"), 0x2000);
    fs::write(&game.path, b"fixture").unwrap();
    let cache = fixture.root.join("games/0000000000002000/cache");
    put(&cache.join("cpu/unknown.bin"), b"cpu");
    put(&cache.join("shader/unknown.bin"), b"shader");
    put(
        &cache.join("prepared.json"),
        br#"{"cpu":{"prepared":true},"shaders":{"prepared":true}}"#,
    );
    fixture.command(1, 1, GameToolsCommand::Open(game.clone()));
    fixture.next(|view| matches!(view, GameToolsDocument::Game(view) if view.clear_cpu.enabled));
    fixture.command(1, 2, GameToolsCommand::Run(GameToolsTask::ClearCpu));
    let alias = Target::new(0x4000, &game.path).unwrap();
    assert!(
        fixture
            .resources
            .acquire(alias.clone(), LaunchPurpose::Guest)
            .is_err()
    );
    fixture.command(1, 3, GameToolsCommand::Close);
    fixture.command(2, 4, GameToolsCommand::Open(game));
    fixture.next(|view| matches!(view, GameToolsDocument::Game(view) if view.cpu_bytes == 0 && view.progress.is_none()));
    assert!(!cache.join("cpu/unknown.bin").exists());
    assert!(cache.join("shader/unknown.bin").exists());
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(cache.join("prepared.json")).unwrap()).unwrap();
    assert!(record.get("cpu").is_none());
    assert!(record.get("shaders").is_some());
    assert!(
        fixture
            .resources
            .acquire(alias, LaunchPurpose::Guest)
            .is_ok()
    );
}

#[test]
fn batch_stop_is_immediate_and_unreached_games_remain_retryable() {
    let mut fixture = Fixture::new();
    let good = fixture.cartridge(0x2000, true);
    let bad = fixture.cartridge(0x4000, false);
    fixture.command(1, 1, GameToolsCommand::OpenBatch);
    fixture.next(|view| matches!(view, GameToolsDocument::Batch(_)));
    fixture.command(1, 2, GameToolsCommand::StartBatch);
    let mut events = fixture.output.events.lock().unwrap();
    let job = events
        .queued
        .iter()
        .find_map(|event| match event {
            Event::GameTools(GameToolsEvent {
                result: Ok(GameToolsDocument::Batch(view)),
                ..
            }) => {
                assert!(view.result.is_none());
                view.progress.as_ref().map(|progress| progress.job)
            }
            _ => None,
        })
        .unwrap();
    events.queued.clear();
    drop(events);
    let (commands, _receive) = mpsc::sync_channel(1);
    let port = Port {
        waker: fixture.output.waker.clone(),
        commands,
        events: fixture.output.events.clone(),
        cancel: fixture.output.cancel.clone(),
        closed: fixture.output.closed.clone(),
    };
    port.try_send(Command::RefreshLibrary).unwrap();
    assert_eq!(port.try_send(Command::RefreshLibrary), Err(SendError::Full));
    port.try_send(Command::CancelJob(job)).unwrap();
    let GameToolsDocument::Batch(stopped) = fixture.next(|view| matches!(view, GameToolsDocument::Batch(view) if view.progress.is_none() && view.result.is_some())) else { unreachable!() };
    let result = stopped.result.unwrap();
    assert_eq!((result.trimmed, result.failed, result.skipped), (0, 0, 0));
    assert!(
        stopped
            .games
            .iter()
            .all(|game| game.on && game.error.is_none())
    );
    assert_eq!(fs::metadata(&good.path).unwrap().len(), 0x8200);
    assert_eq!(fs::metadata(&bad.path).unwrap().len(), 0x8200);
    fixture.command(1, 3, GameToolsCommand::StartBatch);
    let GameToolsDocument::Batch(done) = fixture.next(|view| matches!(view, GameToolsDocument::Batch(view) if view.progress.is_none() && view.result.as_ref().is_some_and(|result| result.trimmed + result.failed > 0))) else { unreachable!() };
    let result = done.result.unwrap();
    assert_eq!((result.trimmed, result.failed, result.skipped), (1, 1, 0));
    assert!(!done.games[0].on && done.games[0].error.is_none());
    assert!(done.games[1].on && done.games[1].error.is_some());
    assert_eq!(fs::metadata(&good.path).unwrap().len(), 0x8000);
    assert_eq!(fs::metadata(&bad.path).unwrap().len(), 0x8200);
}

#[test]
fn verify_package_checks_valid_and_corrupted_nup() {
    const BUNDLE: &[u8] =
        include_bytes!("../../../../../crates/jinnxd-content/tests/data/nup-bundle.nup");
    let mut fixture = Fixture::new();
    let path = fixture.root.join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let game = entry(path.clone(), 0x3000);
    fixture.command(1, 1, GameToolsCommand::Open(game.clone()));
    let GameToolsDocument::Game(opened) = fixture.next(
        |view| matches!(view, GameToolsDocument::Game(view) if view.file == GameFileKind::Nup && view.verify.enabled),
    ) else {
        unreachable!()
    };
    assert_eq!(opened.file, GameFileKind::Nup);
    fixture.command(1, 2, GameToolsCommand::Run(GameToolsTask::VerifyPackage));
    let GameToolsDocument::Game(done) = fixture.next(|view| {
        matches!(view, GameToolsDocument::Game(view) if view.progress.is_none() && view.notice.is_some())
    }) else {
        unreachable!()
    };
    assert!(done.error.is_none());
    assert!(done.notice.is_some());

    let mut broken = BUNDLE.to_vec();
    // Offset 3200 is an uncompressed file extent inside nup-bundle.nup.
    broken[3200] ^= 0xff;
    fs::write(&path, broken).unwrap();
    fixture.command(1, 3, GameToolsCommand::Run(GameToolsTask::VerifyPackage));
    let GameToolsDocument::Game(failed) = fixture.next(|view| {
        matches!(view, GameToolsDocument::Game(view) if view.progress.is_none() && view.error.is_some())
    }) else {
        unreachable!()
    };
    assert!(failed.notice.is_none());
    assert!(failed.error.is_some());
}
