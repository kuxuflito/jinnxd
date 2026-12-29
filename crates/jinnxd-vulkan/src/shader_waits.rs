//! The time shaders that are not ready hold up the threads a frame waits on,
//! which the status bar shows.
use jinnxd_common::host_time::HostInstant;
use std::{
    sync::{Mutex, MutexGuard},
    thread::{self, ThreadId},
    time::Duration,
};

/// The waits since [`longest_shader_wait`] was last called. Waits are rare and
/// long beside the lock, which each takes when it starts and when it ends.
static WAITS: Mutex<ShaderWaits> = Mutex::new(ShaderWaits(Vec::new()));

fn waits() -> MutexGuard<'static, ShaderWaits> {
    WAITS.lock().unwrap_or_else(|error| error.into_inner())
}

/// The longest time that shaders not ready held up one thread since the last
/// call, with the part so far of a wait that runs. The rest of such a wait
/// counts in the next call. Threads that wait at once are not added up, so it
/// is never more than the time between the calls.
pub fn longest_shader_wait() -> Duration {
    waits().take(HostInstant::now)
}

/// The current thread, which a frame waits on, held up by a shader that is not
/// ready, until dropped. A thread starts one only once it must wait or do the
/// shader's work itself, so a ready shader costs no clock read.
#[must_use = "the wait ends when this is dropped"]
pub struct ShaderWait(ThreadId);
impl ShaderWait {
    pub fn start() -> Self {
        let thread = thread::current().id();
        let mut waits = waits();
        waits.start(thread, HostInstant::now());
        Self(thread)
    }
}
impl Drop for ShaderWait {
    fn drop(&mut self) {
        let mut waits = waits();
        waits.end(self.0, HostInstant::now());
    }
}

/// The threads that waited in the current window.
struct ShaderWaits(Vec<ThreadWaits>);
struct ThreadWaits {
    thread: ThreadId,
    /// The start of the wait that runs, or of the window if that is later.
    since: Option<HostInstant>,
    /// The waits that ended in the window.
    ended: Duration,
}
impl ShaderWaits {
    fn start(&mut self, thread: ThreadId, now: HostInstant) {
        match self.of(thread) {
            Some(waits) => {
                debug_assert!(waits.since.is_none(), "a shader wait inside another");
                waits.since = Some(now);
            }
            None => self.0.push(ThreadWaits {
                thread,
                since: Some(now),
                ended: Duration::ZERO,
            }),
        }
    }
    fn end(&mut self, thread: ThreadId, now: HostInstant) {
        if let Some(waits) = self.of(thread)
            && let Some(since) = waits.since.take()
        {
            waits.ended += now.duration_since(since);
        }
    }
    fn of(&mut self, thread: ThreadId) -> Option<&mut ThreadWaits> {
        self.0.iter_mut().find(|waits| waits.thread == thread)
    }
    /// The longest total of one thread, and starts the next window with the
    /// waits that run. Reads the clock only when a thread waited.
    fn take(&mut self, now: impl FnOnce() -> HostInstant) -> Duration {
        if self.0.is_empty() {
            return Duration::ZERO;
        }
        let now = now();
        let mut longest = Duration::ZERO;
        self.0.retain_mut(|waits| {
            let running = waits.since.map(|since| now.duration_since(since));
            longest = longest.max(waits.ended + running.unwrap_or_default());
            waits.ended = Duration::ZERO;
            waits.since = running.map(|_| now);
            running.is_some()
        });
        longest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait across windows counts its part of each, and waits of two threads
    /// at once are not added up.
    #[test]
    fn windows_split_waits_and_take_the_longest_thread() {
        let [draws, records] = [(); 2].map(|()| thread::spawn(|| ()).thread().id());
        let begin = HostInstant::now();
        let at = |milliseconds| begin + Duration::from_millis(milliseconds);
        let mut waits = ShaderWaits(Vec::new());
        waits.start(records, at(100));
        waits.start(draws, at(300));
        waits.end(draws, at(350));
        waits.start(draws, at(400));
        waits.end(draws, at(420));
        assert_eq!(waits.take(|| at(500)), Duration::from_millis(400));
        waits.end(records, at(530));
        assert_eq!(waits.take(|| at(1000)), Duration::from_millis(30));
        assert_eq!(waits.take(|| at(1500)), Duration::ZERO);
    }
}
