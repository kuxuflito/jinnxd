use super::{
    queue::{Outcome, Queue},
    record::{self, GameFacts, Machine, PartResult},
};
use jinnxd_host::{
    frontend::services::{
        GpuIdentity, PrecompileCommand, PrecompileParts, PrecompileState, StaleReason,
    },
    ui::Entry,
};
use std::path::PathBuf;

const BOTH: PrecompileParts = PrecompileParts {
    cpu: true,
    shaders: true,
};

const CPU: PrecompileParts = PrecompileParts {
    cpu: true,
    shaders: false,
};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("precompile-{name}-{}", std::process::id()));
    drop(std::fs::remove_dir_all(&root));
    root
}
fn queued(queue: &Queue) -> Vec<u64> {
    queue.queued().collect()
}

#[test]
fn queue_orders_pauses_and_removes_jobs() {
    let root = scratch("queue");
    let mut queue = Queue::load(&root);
    assert!(queue.paused(), "a loaded queue starts stopped");
    assert!(!queue.request(1, BOTH, false, false));
    assert!(!queue.request(2, BOTH, false, false));
    assert!(!queue.request(3, CPU, true, false));
    assert_eq!(queued(&queue), [3, 1, 2]);
    assert!(!queue.paused());
    assert_eq!(queue.start_next().map(|job| job.parts), Some(CPU));

    // Pause puts the running game back first and stops the queue.
    assert!(queue.pause());
    assert_eq!(queued(&queue), [3, 1, 2]);
    assert!(queue.start_next().is_none(), "one job at a time");
    assert_eq!(
        queue.finish(Outcome::Succeeded).map(|(_, outcome)| outcome),
        Some(Outcome::Cancelled)
    );
    assert!(queue.start_next().is_none(), "the queue is stopped");

    // Requesting while a game plays only queues, and stops the queue.
    queue.resume();
    assert_eq!(queue.start_next().map(|job| job.title), Some(3));
    assert!(queue.request(1, CPU, true, true));
    assert!(queue.paused());
    assert_eq!(queued(&queue), [3, 1, 2]);
    queue.finish(Outcome::Cancelled);

    // Removing the running game stops it; its job ends as cancelled.
    queue.resume();
    assert_eq!(queue.start_next().map(|job| job.title), Some(3));
    assert!(queue.remove(3));
    assert!(queue.running().is_none());
    assert!(!queue.remove(2), "a queued game is not running");
    assert_eq!(queued(&queue), [1]);
    queue.finish(Outcome::Failed("ignored".into()));
    assert!(!queue.failed(3));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn queue_reopens_stopped_and_marks_the_running_game_failed() {
    let root = scratch("restart");
    let mut queue = Queue::load(&root);
    queue.request(1, BOTH, false, false);
    queue.request(2, CPU, false, false);
    queue.start_next();
    queue.progress(super::queue::Part::Cpu, 0.5);
    queue.progress(super::queue::Part::Cpu, 0.25);
    assert_eq!(
        queue.job().and_then(|job| job.cpu),
        Some(0.5),
        "progress never moves back"
    );
    drop(queue);

    let mut restarted = Queue::load(&root);
    assert!(restarted.paused());
    assert!(restarted.failed(1));
    assert_eq!(queued(&restarted), [2]);
    restarted.resume();
    let job = restarted.start_next().map(|job| (job.title, job.parts));
    assert_eq!(job, Some((2, CPU)));
    restarted.finish(Outcome::Failed("broken".into()));
    assert!(restarted.failed(2));
    restarted.request(2, CPU, false, false);
    restarted.start_next();
    restarted.finish(Outcome::Succeeded);
    assert!(!restarted.failed(2), "a success clears the failure");
    std::fs::remove_dir_all(&root).unwrap();
}

const TITLE: u64 = 0x0100_0000_0000_1000;
const SHADERS: PrecompileParts = PrecompileParts {
    cpu: false,
    shaders: true,
};

fn machine() -> Machine {
    Machine {
        cpu_format: 28,
        cpu_features: "7fff".into(),
        platform: "sysv-x64".into(),
        shader_code: 14,
        gpu: Some(GpuIdentity {
            key: "1002:1636:aaaa".into(),
            driver: "radv".into(),
            driver_version: "25.1".into(),
        }),
    }
}
fn facts(version: &str) -> GameFacts {
    GameFacts {
        version: version.into(),
        mods: String::new(),
        call_flags: true,
        shader_settings: String::new(),
        cpu_cache: true,
        shader_store: true,
        target: jinnxd_content::GuestTarget::Nx1,
    }
}
fn write(games: &std::path::Path, cpu: bool, result: PartResult) {
    record::write_part(games, TITLE, &machine(), &facts("1.0.0"), cpu, result).unwrap();
}

#[test]
fn record_gives_each_state_and_the_parts_to_run() {
    let games = scratch("record");
    let evaluate = |game: &GameFacts| record::evaluate(&games, TITLE, &machine(), game);
    let status = evaluate(&facts("1.0.0"));
    assert_eq!(status.state, PrecompileState::None);
    assert_eq!(status.parts, BOTH);

    write(&games, true, PartResult::Complete);
    let status = evaluate(&facts("1.0.0"));
    assert_eq!(status.state, PrecompileState::Partial);
    assert_eq!(status.parts, SHADERS);

    write(&games, false, PartResult::Stopped);
    assert_eq!(evaluate(&facts("1.0.0")).state, PrecompileState::Partial);
    write(&games, false, PartResult::Complete);
    let status = evaluate(&facts("1.0.0"));
    assert_eq!(status.state, PrecompileState::Prepared);
    assert!(!status.parts.any());
    std::fs::remove_dir_all(&games).unwrap();
}

#[test]
fn nx2_precompile_prepares_without_shaders() {
    let games = scratch("nx2-record");
    let nx2 = GameFacts {
        shader_store: false,
        target: jinnxd_content::GuestTarget::Nx2,
        ..facts("1.0.0")
    };
    let initial = record::evaluate(&games, TITLE, &machine(), &nx2);
    assert_eq!(initial.state, PrecompileState::None);
    assert_eq!(initial.parts, CPU);

    record::write_part(&games, TITLE, &machine(), &nx2, true, PartResult::Complete).unwrap();
    let prepared = record::evaluate(&games, TITLE, &machine(), &nx2);
    assert_eq!(prepared.state, PrecompileState::Prepared);
    assert!(!prepared.parts.any());
    std::fs::remove_dir_all(&games).unwrap();
}

#[test]
fn every_change_names_its_reason_and_the_first_one_wins() {
    let games = scratch("reasons");
    write(&games, true, PartResult::Complete);
    write(&games, false, PartResult::Complete);
    let gpu = |key: &str, version: &str| {
        let mut machine = machine();
        machine.gpu = Some(GpuIdentity {
            key: key.into(),
            driver: "radv".into(),
            driver_version: version.into(),
        });
        machine
    };
    let game = facts("1.0.0");
    let mut cases: Vec<(Machine, GameFacts, StaleReason, PrecompileParts)> = vec![
        (
            gpu("10de:2204:aaaa", "25.1"),
            game.clone(),
            StaleReason::GpuChanged,
            SHADERS,
        ),
        (
            gpu("1002:1636:bbbb", "25.2"),
            game.clone(),
            StaleReason::DriverChanged,
            SHADERS,
        ),
        (machine(), facts("1.1.0"), StaleReason::GameUpdated, BOTH),
    ];
    let mut changed = |change: fn(&mut Machine, &mut GameFacts), reason, parts| {
        let (mut machine, mut game) = (machine(), facts("1.0.0"));
        change(&mut machine, &mut game);
        cases.push((machine, game, reason, parts));
    };
    use StaleReason::*;
    changed(|_, game| game.mods = "off".into(), ModsChanged, BOTH);
    changed(|machine, _| machine.cpu_format += 1, EmulatorUpdated, CPU);
    changed(
        |machine, _| machine.shader_code += 1,
        EmulatorUpdated,
        SHADERS,
    );
    changed(
        |machine, _| machine.cpu_features = "ff".into(),
        CpuChanged,
        CPU,
    );
    changed(
        |machine, _| machine.platform = "windows-x64".into(),
        CpuChanged,
        CPU,
    );
    changed(|_, game| game.call_flags = false, SettingsChanged, CPU);
    changed(|_, game| game.cpu_cache = false, CacheMissing, CPU);
    changed(|_, game| game.shader_store = false, CacheMissing, SHADERS);
    changed(
        |_, game| game.shader_settings = "Host forced".into(),
        SettingsChanged,
        SHADERS,
    );
    // An earlier change is the reason; every change's part runs.
    changed(
        |machine, game| {
            machine.shader_code += 1;
            game.call_flags = false;
        },
        EmulatorUpdated,
        BOTH,
    );
    for (machine, game, reason, parts) in cases {
        let status = record::evaluate(&games, TITLE, &machine, &game);
        assert_eq!(status.state, PrecompileState::Stale, "{reason:?}");
        assert_eq!((status.reason, status.parts), (Some(reason), parts));
    }

    let updated = record::evaluate(&games, TITLE, &machine(), &facts("1.1.0"));
    assert_eq!(
        updated.reason_detail,
        Some(("1.0.0".into(), "1.1.0".into()))
    );
    let driver = record::evaluate(&games, TITLE, &gpu("1002:1636:bbbb", "25.2"), &game);
    assert_eq!(driver.reason_detail, Some(("25.1".into(), "25.2".into())));
    let mut unknown = machine();
    unknown.gpu = None;
    assert_eq!(
        record::evaluate(&games, TITLE, &unknown, &game).state,
        PrecompileState::Prepared,
        "the GPU is compared once the frontend has sent it"
    );
    std::fs::remove_dir_all(&games).unwrap();
}

#[test]
fn record_keeps_fields_it_does_not_know() {
    let games = scratch("fields");
    let path = games.join(format!("{TITLE:016x}/cache/prepared.json"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, br#"{"driver":"radv","cpu":{"units":12}}"#).unwrap();
    write(&games, true, PartResult::Complete);
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(value["driver"], "radv");
    assert_eq!(value["cpu"]["units"], 12);
    assert_eq!(value["cpu"]["result"], "complete");
    assert_eq!(value["cpu"]["gameVersion"], "1.0.0");
    std::fs::remove_dir_all(&games).unwrap();
}

#[test]
fn a_close_keeps_the_running_game_first_and_failed_by_nothing() {
    let root = scratch("close");
    let mut queue = Queue::load(&root);
    queue.request(1, CPU, false, false);
    queue.request(2, CPU, false, false);
    queue.start_next();
    queue.pause();
    drop(queue);
    let reopened = Queue::load(&root);
    assert!(!reopened.failed(1));
    assert_eq!(queued(&reopened), [1, 2]);
    std::fs::remove_dir_all(&root).unwrap();
}

fn game() -> Entry {
    Entry {
        path: "game.nsp".into(),
        application_id: TITLE,
        name: "Game".into(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
fn precompile(root: &std::path::Path) -> super::Precompile {
    super::Precompile::new(&crate::frontend_services::store::ConfigStore::new(
        root.join("settings.json"),
        root.to_owned(),
        Vec::new(),
    ))
}
/// Queues and starts a shaders-only job; its token.
fn start_shaders(precompile: &mut super::Precompile) -> u64 {
    precompile.queue.request(TITLE, SHADERS, false, false);
    precompile.start_next(&[game()], &Default::default(), &mut |_| {
        unreachable!("a shaders-only job starts no CPU part")
    });
    precompile
        .shader_job()
        .expect("the job waits for its shader part")
}
fn finished(job: u64) -> PrecompileCommand {
    PrecompileCommand::ShadersFinished {
        job,
        result: Err("Shader preparation cancelled.".into()),
    }
}

#[test]
fn only_the_waiting_job_starts_its_shader_part_and_once() {
    use super::Launch;
    let root = scratch("launch");
    let mut precompile = precompile(&root);
    let job = start_shaders(&mut precompile);
    assert!(matches!(
        precompile.launch(Some(job + 1)),
        Launch::Refused(_)
    ));
    assert!(matches!(precompile.launch(Some(job)), Launch::Now));
    assert!(matches!(precompile.launch(Some(job)), Launch::Refused(_)));
    // A game's launch stops the queue and waits for the running shader part.
    assert!(matches!(precompile.launch(None), Launch::Held));
    precompile.command(finished(job), &[game()], &Default::default());
    assert!(!precompile.busy(), "the stopped part ends the job");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_launch_before_the_shader_part_starts_ends_the_job_at_once() {
    use super::{Launch, Stage};
    let root = scratch("launch-early");
    let mut precompile = precompile(&root);
    let job = start_shaders(&mut precompile);
    // The frontend has the request but has not started the part yet.
    if let Some(Stage::Shaders { sent, .. }) = &mut precompile.stage {
        *sent = true;
    }
    // Waiting for the part would hold the launch the frontend waits behind.
    assert!(matches!(precompile.launch(None), Launch::Now));
    assert!(!precompile.busy());
    assert!(precompile.queue.paused());
    assert_eq!(queued(&precompile.queue), [TITLE], "the job waits first");

    // The request's late launch and end change nothing, nor end a later job.
    assert!(matches!(precompile.launch(Some(job)), Launch::Refused(_)));
    precompile.queue.resume();
    let next = start_shaders(&mut precompile);
    assert_ne!(next, job);
    precompile.command(finished(job), &[game()], &Default::default());
    assert_eq!(precompile.shader_job(), Some(next));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_queue_stays_stopped_while_a_game_plays() {
    use super::super::lease::Resources;
    let root = scratch("playing");
    let mut precompile = precompile(&root);
    let resources = std::sync::Arc::new(Resources::default());
    let playing = resources
        .acquire(
            super::super::lease::Target::new(TITLE, &game().path).unwrap(),
            super::super::lease::LaunchPurpose::Guest,
        )
        .unwrap();
    precompile.command(PrecompileCommand::Resume, &[], &resources);
    assert!(precompile.queue.paused());
    drop(playing);
    precompile.command(PrecompileCommand::Resume, &[], &resources);
    assert!(!precompile.queue.paused());
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn unreadable_record_is_replaced_and_cleared_part_is_dropped() {
    let games = scratch("repair");
    let path = games.join(format!("{TITLE:016x}/cache/prepared.json"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"{ not json").unwrap();
    let evaluate = || record::evaluate(&games, TITLE, &machine(), &facts("1.0.0")).state;
    write(&games, true, PartResult::Complete);
    write(&games, false, PartResult::Complete);
    assert_eq!(evaluate(), PrecompileState::Prepared);

    record::remove_part(&games, TITLE, false).unwrap();
    assert_eq!(evaluate(), PrecompileState::Partial, "shaders not run");
    record::remove_part(&games, TITLE, true).unwrap();
    assert_eq!(evaluate(), PrecompileState::None);
    std::fs::remove_dir_all(&games).unwrap();
}

#[test]
fn shader_part_without_gpu_is_precompiled_on_any_gpu() {
    let games = scratch("unknown-gpu");
    let mut unknown = machine();
    unknown.gpu = None;
    write(&games, true, PartResult::Complete);
    write(&games, false, PartResult::Complete);
    record::write_part(
        &games,
        TITLE,
        &unknown,
        &facts("1.0.0"),
        false,
        PartResult::Complete,
    )
    .unwrap();
    let path = games.join(format!("{TITLE:016x}/cache/prepared.json"));
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert!(value["shaders"].get("driverKey").is_none());
    let status = record::evaluate(&games, TITLE, &machine(), &facts("1.0.0"));
    assert_eq!(status.state, PrecompileState::Prepared);
    std::fs::remove_dir_all(&games).unwrap();
}
