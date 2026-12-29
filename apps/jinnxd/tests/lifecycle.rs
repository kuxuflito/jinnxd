//! How the shipping binary ends while the lifecycle test guest runs: after
//! Ctrl-C once and twice, a window close and the guest's failure. Each test
//! runs `jinnxd` as a child process on the X server `DISPLAY` names.
#![cfg(target_os = "linux")]

use rustix::process::{Pid, Signal, kill_process};
use std::{
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    time::{Duration, Instant},
};
use x11rb::{
    connection::Connection,
    protocol::xproto::{AtomEnum, ClientMessageEvent, ConnectionExt, EventMask, MapState, Window},
};

/// How long the guest may take to present its marker frame.
const MARKER_WATCHDOG: Duration = Duration::from_secs(60);
/// How long a stop may take: under every join deadline of the teardown owner
/// (10 s or longer). A stage it gives up on fails the session, so the exit
/// status catches every give-up, whatever its deadline.
const STOP: Duration = Duration::from_secs(9);
/// How long a second Ctrl-C may take to end the process.
const ESCALATION: Duration = Duration::from_secs(2);
/// How long the abort build may take from its marker to the end of the launch.
const FAILURE: Duration = Duration::from_secs(20);
/// The status after a second Ctrl-C.
const ESCALATED_STATUS: i32 = 130;
/// How long the first Ctrl-C may stay pending.
const DELIVERY: Duration = Duration::from_secs(2);

/// How `jinnxd` opens the guest.
#[derive(Clone, Copy)]
enum Mode {
    /// `jinnxd launch GUEST`: the game in a window of its own.
    Launch,
    /// `jinnxd GUEST`: the frontend, with the game started in it.
    Frontend,
}

/// A running `jinnxd`, killed if the test ends before it does.
struct Emulator {
    child: Child,
    data: PathBuf,
}
impl Emulator {
    /// Starts `jinnxd` on the guest's build `name` with a fresh data
    /// directory and waits until the guest presented its marker frame.
    fn start(test: &str, mode: Mode, name: &str) -> Self {
        let directory = std::env::var_os("JINNXD_LIFECYCLE_GUESTS")
            .expect("JINNXD_LIFECYCLE_GUESTS must name the lifecycle guest's build directory");
        let data = std::env::temp_dir().join(format!("jinnxd-{test}-{}", std::process::id()));
        match std::fs::remove_dir_all(&data) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("{}: {error}", data.display()),
        }
        let mut command = Command::new(env!("CARGO_BIN_EXE_jinnxd"));
        if let Mode::Launch = mode {
            command.arg("launch");
        }
        let child = command
            .arg(Path::new(&directory).join(name))
            .arg("--data-directory")
            .arg(&data)
            .args(["--set", "audio.backend", "dummy"])
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET")
            .spawn()
            .unwrap();
        let mut emulator = Self { child, data };
        emulator.wait_for_marker();
        emulator
    }

    fn wait_for_marker(&mut self) {
        let marker = self.data.join("sdcard/jinnxd-lifecycle/presented");
        let deadline = Instant::now() + MARKER_WATCHDOG;
        while !marker.exists() {
            if let Some(status) = self.child.try_wait().unwrap() {
                panic!("jinnxd ended before the guest's marker: {status}");
            }
            assert!(Instant::now() < deadline, "watchdog: no marker");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn pid(&self) -> Pid {
        Pid::from_child(&self.child)
    }

    fn interrupt(&self) {
        kill_process(self.pid(), Signal::INT).unwrap();
    }

    /// Whether a SIGINT is waiting to be delivered to the process.
    fn interrupt_pending(&self) -> bool {
        // Signal N is bit N - 1 of the pending-signal masks.
        let interrupt = 1u64 << (Signal::INT.as_raw() - 1);
        let status =
            std::fs::read_to_string(format!("/proc/{}/status", self.pid().as_raw_pid())).unwrap();
        status
            .lines()
            .filter_map(|line| {
                line.strip_prefix("SigPnd:\t")
                    .or_else(|| line.strip_prefix("ShdPnd:\t"))
            })
            .any(|mask| u64::from_str_radix(mask, 16).unwrap() & interrupt != 0)
    }

    /// Sends the window manager's close request to each of the process's
    /// windows and returns how many it found. A window that is gone by the
    /// time it is read is not the process's.
    fn close_windows(&self) -> usize {
        let pid = u32::try_from(self.pid().as_raw_pid()).unwrap();
        let (connection, screen) = x11rb::connect(None).unwrap();
        let atom = |name: &[u8]| {
            connection
                .intern_atom(false, name)
                .unwrap()
                .reply()
                .unwrap()
                .atom
        };
        let (process_id, protocols, delete) = (
            atom(b"_NET_WM_PID"),
            atom(b"WM_PROTOCOLS"),
            atom(b"WM_DELETE_WINDOW"),
        );
        let property = |window: Window, name, kind: AtomEnum| {
            let reply = connection
                .get_property(false, window, name, kind, 0, u32::MAX)
                .unwrap()
                .reply()
                .ok();
            let values = reply.as_ref().and_then(|reply| reply.value32());
            values.map(Iterator::collect).unwrap_or_default()
        };
        let root = connection.setup().roots[screen].root;
        let windows: Vec<Window> = connection
            .query_tree(root)
            .unwrap()
            .reply()
            .unwrap()
            .children
            .into_iter()
            .filter(|&window| {
                let viewable = connection
                    .get_window_attributes(window)
                    .unwrap()
                    .reply()
                    .is_ok_and(|attributes| attributes.map_state == MapState::VIEWABLE);
                let owned: Vec<u32> = property(window, process_id, AtomEnum::CARDINAL);
                let closable: Vec<u32> = property(window, protocols, AtomEnum::ATOM);
                viewable && owned == [pid] && closable.contains(&delete)
            })
            .collect();
        for &window in &windows {
            let request = ClientMessageEvent::new(
                32,
                window,
                protocols,
                [delete, x11rb::CURRENT_TIME, 0, 0, 0],
            );
            // Keep the sender connected until the server processes the request.
            connection
                .send_event(false, window, EventMask::NO_EVENT, request)
                .unwrap()
                .check()
                .unwrap();
        }
        windows.len()
    }

    /// The process's exit status, once it ends within `limit`.
    fn ended_within(&mut self, limit: Duration) -> ExitStatus {
        let status = self.ended_before(Instant::now() + limit);
        status.unwrap_or_else(|| panic!("jinnxd still runs after {limit:?}"))
    }

    /// The process's exit status if it ends before `deadline`.
    fn ended_before(&mut self, deadline: Instant) -> Option<ExitStatus> {
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return Some(status);
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
impl Drop for Emulator {
    fn drop(&mut self) {
        if self.child.try_wait().is_ok_and(|status| status.is_none()) {
            let (Ok(()) | Err(_)) = self.child.kill();
            let (Ok(_) | Err(_)) = self.child.wait();
        }
        let (Ok(()) | Err(_)) = std::fs::remove_dir_all(&self.data);
    }
}

/// Ctrl-C stops the game and the process ends as a stop does.
fn stops_on_ctrl_c(test: &str, mode: Mode) {
    let mut emulator = Emulator::start(test, mode, "lifecycle-guest.nro");
    emulator.interrupt();
    let status = emulator.ended_within(STOP);
    assert_eq!(status.code(), Some(0), "{status}");
}

/// The window's close request stops the game and ends the process as a
/// stop does.
fn stops_on_window_close(test: &str, mode: Mode) {
    let mut emulator = Emulator::start(test, mode, "lifecycle-guest.nro");
    let deadline = Instant::now() + STOP;
    assert_eq!(emulator.close_windows(), 1, "jinnxd's windows");
    let status = emulator
        .ended_before(deadline)
        .unwrap_or_else(|| panic!("jinnxd still runs after {STOP:?}"));
    assert_eq!(status.code(), Some(0), "{status}");
}

#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn launch_stops_cleanly_on_ctrl_c() {
    stops_on_ctrl_c("launch-ctrl-c", Mode::Launch);
}

#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn parked_fifo_wait_stops_cleanly_on_ctrl_c() {
    let mut emulator = Emulator::start("parked-fifo", Mode::Launch, "lifecycle-guest-park.nro");
    emulator.interrupt();
    let status = emulator.ended_within(STOP);
    assert_eq!(status.code(), Some(0), "{status}");
}

#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn frontend_stops_cleanly_on_ctrl_c() {
    stops_on_ctrl_c("frontend-ctrl-c", Mode::Frontend);
}

/// A second Ctrl-C while the first one's stop runs ends the process at once.
#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn second_ctrl_c_exits_at_once_with_status_130() {
    let mut emulator = Emulator::start("second-ctrl-c", Mode::Frontend, "lifecycle-guest.nro");
    emulator.interrupt();
    // Two pending SIGINTs are one: the second is sent once the first was
    // delivered.
    let deadline = Instant::now() + DELIVERY;
    while emulator.interrupt_pending() {
        assert!(Instant::now() < deadline, "the first Ctrl-C stayed pending");
        std::thread::sleep(Duration::from_millis(1));
    }
    emulator.interrupt();
    let status = emulator.ended_within(ESCALATION);
    assert_eq!(status.code(), Some(ESCALATED_STATUS), "{status}");
}

#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn closing_the_launch_window_stops_cleanly() {
    stops_on_window_close("launch-close", Mode::Launch);
}

#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn closing_the_frontend_window_stops_cleanly() {
    stops_on_window_close("frontend-close", Mode::Frontend);
}

/// The guest's abort fails the launch.
#[test]
#[ignore = "requires an X server, Vulkan and JINNXD_LIFECYCLE_GUESTS"]
fn aborting_guest_fails_the_launch() {
    let mut emulator = Emulator::start("launch-abort", Mode::Launch, "lifecycle-guest-abort.nro");
    let status = emulator.ended_within(FAILURE);
    assert_eq!(status.code(), Some(1), "{status}");
}
