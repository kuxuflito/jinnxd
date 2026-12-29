use crate as cpu;
use std::{
    io::Read,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// Isolates native crashes and process-global measurements from other tests.
/// The child process starts with `environment` added, so configuration read
/// once per process applies to the body.
pub(crate) fn in_child_process(
    module: &str,
    name: &str,
    environment: &[(&str, &str)],
    body: impl FnOnce(),
) {
    const CHILD: &str = "JINNXD_CPU_TEST_CHILD";
    let module = module.split_once("::").unwrap().1;
    let test = format!("{module}::{name}");
    let marker = format!("JINNXD_CHILD_COMPLETE {test}");
    if std::env::var(CHILD).as_deref() == Ok(test.as_str()) {
        body();
        eprintln!("{marker}");
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test, "--nocapture", "--test-threads=1"])
        .env(CHILD, &test)
        .envs(environment.iter().copied())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let (status, timed_out, stdout, stderr) = thread::scope(|scope| {
        let stdout = scope.spawn(move || {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).map(|_| bytes)
        });
        let stderr = scope.spawn(move || {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes).map(|_| bytes)
        });
        let deadline = Instant::now() + Duration::from_secs(120);
        let (status, timed_out) = loop {
            match child.try_wait() {
                Ok(Some(status)) => break (status, false),
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(10));
                }
                Ok(None) => {
                    let killed = child.kill();
                    let reaped = child.wait();
                    assert!(
                        killed.is_ok(),
                        "{test}: kill failed: {killed:?}; reap: {reaped:?}"
                    );
                    break (reaped.unwrap(), true);
                }
                Err(error) => {
                    let killed = child.kill();
                    let reaped = child.wait();
                    panic!("{test}: wait failed: {error}; kill: {killed:?}; reap: {reaped:?}");
                }
            }
        };
        (
            status,
            timed_out,
            stdout.join().unwrap().unwrap(),
            stderr.join().unwrap().unwrap(),
        )
    });
    let stdout = String::from_utf8_lossy(&stdout);
    let stderr = String::from_utf8_lossy(&stderr);
    eprint!("{stdout}{stderr}");
    assert!(!timed_out, "{test} did not finish within 120 s");
    assert!(
        status.success(),
        "{test} failed in its child process: {status}"
    );
    assert!(
        stderr.lines().any(|line| line == marker),
        "{test} did not complete its body"
    );
    assert!(
        stdout.lines().any(|line| line == "running 1 test"),
        "{test} did not select exactly one case"
    );
    assert_eq!(
        stdout
            .lines()
            .filter(|line| line.starts_with("test result: ok. 1 passed; 0 failed; 0 ignored;"))
            .count(),
        1,
        "{test} did not pass exactly one case"
    );
}

#[path = "../tests/support/raw_execution.rs"]
pub(crate) mod raw_execution;
