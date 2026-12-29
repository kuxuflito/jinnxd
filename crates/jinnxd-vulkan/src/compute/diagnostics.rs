//! Optional host-call tracing. These intervals do not measure GPU execution.
use std::{
    io::Write,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};
static NEXT: AtomicU64 = AtomicU64::new(1);
static START: OnceLock<Instant> = OnceLock::new();
pub(super) struct Trace {
    job: u64,
    enabled: bool,
}
impl Trace {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            job: NEXT.fetch_add(1, Ordering::Relaxed),
            enabled,
        }
    }
    pub(super) fn now(&self) -> u128 {
        START.get_or_init(Instant::now).elapsed().as_nanos()
    }
    pub(super) fn event(&self, stage: &str, edge: &str) {
        self.event_at(stage, edge, self.now());
    }
    pub(super) fn event_at(&self, stage: &str, edge: &str, ns: u128) {
        if self.enabled {
            #[cfg(feature = "fault-injection")]
            if stage == "driver" && edge == "enter" {
                use crate::fault::{self, FaultPoint};
                if fault::take(FaultPoint::ComputeDiagnosticPanic) {
                    panic!("injected post-return diagnostic panic");
                }
                if fault::take(FaultPoint::ComputeDiagnosticWrite) {
                    self.write_event(&mut BrokenPipe, stage, edge, ns);
                    return;
                }
            }
            self.write_event(&mut std::io::stderr().lock(), stage, edge, ns);
        }
    }
    fn write_event(&self, output: &mut impl Write, stage: &str, edge: &str, ns: u128) {
        let thread = std::thread::current();
        // Logging failure must not change compilation or native ownership.
        let _ = writeln!(
            output,
            "{{\"event\":\"compile\",\"job\":{},\"worker\":\"{}\",\"thread\":\"{:?}\",\"stage\":\"{}\",\"edge\":\"{}\",\"ns\":{}}}",
            self.job,
            thread.name().unwrap_or("unnamed"),
            thread.id(),
            stage,
            edge,
            ns
        );
    }
}
#[cfg(feature = "fault-injection")]
struct BrokenPipe;
#[cfg(feature = "fault-injection")]
impl Write for BrokenPipe {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
