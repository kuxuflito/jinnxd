//! The lifecycle test guest in the frontend, with the real services, runtime
//! and renderer: stopping and relaunching it, its failure and its own exit.
use super::frontend_tests::run_real_frontend;
use jinnxd_content::GuestTarget;
use jinnxd_host::{
    test_support::{Control, Notice},
    ui::Entry,
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::mpsc::Receiver,
    time::{Duration, Instant},
};

/// How long one step may take before the test fails instead of hanging.
const WATCHDOG: Duration = Duration::from_secs(60);
/// How long a thread that ended may stay listed before it is reaped.
const THREAD_EXIT: Duration = Duration::from_secs(2);
/// The time between two listings of the threads.
const THREAD_POLL: Duration = Duration::from_millis(50);
/// Threads of one session, which end with it. `GPU.MainThread` is checked
/// by the per-name counts instead: rayon's global pool starts its workers
/// from that thread, they take its name and they live as long as the
/// process.
const SESSION_THREADS: [&str; 2] = ["Preparation", "MainLoop"];
/// The prefix of the guest's threads' names.
const GUEST_THREAD: &str = "guest-thread-";

/// The guest's build `name` in the directory `JINNXD_LIFECYCLE_GUESTS` names.
fn build(name: &str) -> PathBuf {
    let directory = std::env::var_os("JINNXD_LIFECYCLE_GUESTS")
        .expect("JINNXD_LIFECYCLE_GUESTS must name the lifecycle guest's build directory");
    Path::new(&directory).join(name)
}

/// The names of the process's threads, with how many threads have each.
fn threads() -> BTreeMap<String, usize> {
    let mut names = BTreeMap::new();
    for task in std::fs::read_dir("/proc/self/task").unwrap() {
        // A thread that ended after the listing has no name to read.
        if let Ok(name) = std::fs::read_to_string(task.unwrap().path().join("comm")) {
            *names.entry(name.trim_end().to_owned()).or_default() += 1;
        }
    }
    names
}

/// One frontend running the guest from `root`: launches whichever build is
/// copied to the library's one game, and checks every phase and thread
/// listing against the first.
struct Lifecycle<'frontend> {
    control: &'frontend Control,
    notices: &'frontend Receiver<Notice>,
    /// The library's game, which each launch replaces with a build.
    game: PathBuf,
    marker: PathBuf,
    /// The device, compiler, renderer and presenter of the first phase.
    owners: Option<[usize; 4]>,
    /// The threads once the first session ended.
    idle_threads: Option<BTreeMap<String, usize>>,
    /// The view the frontend last reported.
    view: String,
    /// Each `GameFailed`'s thread, stage and whether it panicked.
    failures: Vec<(&'static str, String, bool)>,
}
impl<'frontend> Lifecycle<'frontend> {
    fn new(root: &Path, control: &'frontend Control, notices: &'frontend Receiver<Notice>) -> Self {
        Self {
            control,
            notices,
            game: game(root),
            marker: root.join("data/sdcard/jinnxd-lifecycle/presented"),
            owners: None,
            idle_threads: None,
            view: String::new(),
            failures: Vec::new(),
        }
    }

    /// Takes the next notice, if one comes soon, and checks that a phase
    /// reports the frontend's first owners.
    fn next(&mut self) -> Option<Notice> {
        let notice = self.notices.recv_timeout(Duration::from_millis(100)).ok()?;
        match &notice {
            Notice::FrontendError(error) => panic!("frontend: {error}"),
            Notice::FrontendPhase {
                device,
                compiler,
                renderer,
                presenter,
                ..
            } => {
                let owners = [*device, *compiler, *renderer, *presenter];
                assert_eq!(
                    *self.owners.get_or_insert(owners),
                    owners,
                    "frontend owners"
                );
            }
            Notice::GameFailed {
                thread,
                stage,
                panicked,
            } => self.failures.push((thread, stage.clone(), *panicked)),
            Notice::FrontendView(view) => self.view.clone_from(view),
            _ => {}
        }
        Some(notice)
    }

    /// Takes notices until the frontend reports the phase `wanted`.
    fn wait_phase(&mut self, wanted: &str) {
        let deadline = Instant::now() + WATCHDOG;
        while !matches!(self.next(), Some(Notice::FrontendPhase { phase, .. }) if phase == wanted) {
            assert!(
                Instant::now() < deadline,
                "watchdog: no {wanted} phase in the {} view",
                self.view
            );
        }
    }

    /// Waits until the frontend shows the view `wanted`, or already does.
    fn wait_view(&mut self, wanted: &str) {
        let deadline = Instant::now() + WATCHDOG;
        while self.view != wanted {
            assert!(Instant::now() < deadline, "watchdog: no {wanted} view");
            self.next();
        }
    }

    /// Launches the guest's build `name` from the library and waits until
    /// the guest has presented its marker frame.
    fn launch(&mut self, name: &str) {
        match std::fs::remove_file(&self.marker) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("{}: {error}", self.marker.display()),
        }
        std::fs::copy(build(name), &self.game).unwrap();
        self.control.frontend_confirm();
        let deadline = Instant::now() + WATCHDOG;
        while !self.marker.exists() {
            assert!(
                Instant::now() < deadline,
                "watchdog: {name} presented no marker"
            );
            assert!(
                self.failures.is_empty(),
                "{name} failed: {:?}",
                self.failures
            );
            self.next();
        }
    }

    /// Stops the running guest from the pause menu and waits for the
    /// library.
    fn stop(&mut self) {
        self.wait_view("Gameplay");
        // The menu drops a press that comes as a screen changes, so B
        // repeats until the pause menu shows.
        for _ in 0..10 {
            self.control.frontend_back();
            let deadline = Instant::now() + Duration::from_secs(3);
            while self.view != "Pause" && Instant::now() < deadline {
                self.next();
            }
            if self.view == "Pause" {
                break;
            }
        }
        assert_eq!(self.view, "Pause", "B opened no pause menu");
        // Stop game is the third row.
        self.control.frontend_down();
        self.control.frontend_down();
        self.control.frontend_confirm();
        self.wait_phase("retired");
        self.wait_phase("library");
    }

    /// Checks that the session's threads ended with it, and that the
    /// threads left are those the first session left. The first listing is
    /// taken once it stops changing.
    fn check_threads(&mut self) {
        let mut left = threads();
        let session = |name: &String| {
            SESSION_THREADS.contains(&name.as_str()) || name.starts_with(GUEST_THREAD)
        };
        assert!(
            !left.keys().any(session),
            "a session thread outlived its session: {left:?}"
        );
        let deadline = Instant::now() + THREAD_EXIT;
        let Some(idle) = &self.idle_threads else {
            // The first listing is the one that two snapshots agree on.
            loop {
                std::thread::sleep(THREAD_POLL);
                let next = threads();
                if next == left {
                    break;
                }
                assert!(Instant::now() < deadline, "threads kept changing: {next:?}");
                left = next;
            }
            self.idle_threads = Some(left);
            return;
        };
        while left != *idle && Instant::now() < deadline {
            std::thread::sleep(THREAD_POLL);
            left = threads();
        }
        assert_eq!(left, *idle, "threads after the session");
    }

    /// Runs the run build until its marker, stops it and checks its threads.
    fn run_and_stop(&mut self) {
        self.launch("lifecycle-guest.nro");
        self.stop();
        self.check_threads();
    }
}

/// The library's one game, under `root`.
fn game(root: &Path) -> PathBuf {
    root.join("lifecycle-guest.nro")
}

/// Runs `check` on a frontend whose library holds the guest.
fn run(test: &str, check: impl FnOnce(&mut Lifecycle<'_>) + Send + 'static) {
    let root = std::env::temp_dir().join(format!("jinnxd-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let entry = Entry {
        path: game(&root),
        application_id: 0,
        name: "jinnxd lifecycle guest".into(),
        publisher: String::new(),
        display_version: "1.0.0".into(),
        file_size: 0,
        own_update: false,
        target: GuestTarget::Nx1,
        facts: Default::default(),
    };
    let frontend_root = root.clone();
    run_real_frontend(&root, entry, move |control, notices| {
        check(&mut Lifecycle::new(&frontend_root, control, notices));
    });
    std::fs::remove_dir_all(root).unwrap();
}

/// Each stop ends the session's threads and leaves the frontend's owners and
/// threads as they were, so the next launch presents again.
#[test]
#[ignore = "requires native WSI, shader objects, UI assets and JINNXD_LIFECYCLE_GUESTS"]
fn lifecycle_guest_stops_and_relaunches_with_one_presenter() {
    run("lifecycle-relaunch", |lifecycle| {
        for _ in 0..3 {
            lifecycle.run_and_stop();
        }
    });
}

/// The guest's abort fails its session on `MainLoop` while it runs, the
/// library shows it, the failed session leaves the threads a stopped one
/// leaves, and the next launch runs.
#[test]
#[ignore = "requires native WSI, shader objects, UI assets and JINNXD_LIFECYCLE_GUESTS"]
fn aborting_guest_returns_to_library_with_its_failure() {
    run("lifecycle-abort", |lifecycle| {
        lifecycle.run_and_stop();
        lifecycle.launch("lifecycle-guest-abort.nro");
        lifecycle.wait_phase("library");
        assert_eq!(
            lifecycle.failures,
            [("MainLoop", "Running".to_owned(), false)]
        );
        lifecycle.check_threads();
        // OK closes the failure's notice over the library.
        lifecycle.wait_view("GameFailed");
        lifecycle.control.frontend_confirm();
        lifecycle.wait_view("Library");
        lifecycle.failures.clear();
        lifecycle.run_and_stop();
    });
}

/// The guest's own exit ends its session without a failure and leaves the
/// threads a stopped session leaves.
#[test]
#[ignore = "requires native WSI, shader objects, UI assets and JINNXD_LIFECYCLE_GUESTS"]
fn exiting_guest_returns_to_library() {
    run("lifecycle-exit", |lifecycle| {
        lifecycle.run_and_stop();
        lifecycle.launch("lifecycle-guest-exit.nro");
        lifecycle.wait_phase("retired");
        lifecycle.wait_phase("library");
        assert!(lifecycle.failures.is_empty(), "{:?}", lifecycle.failures);
        lifecycle.check_threads();
    });
}
