//! Deterministic host failures and callback thread observation at native
//! boundaries, for lifecycle regression tests.
use std::{
    cell::RefCell,
    io,
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

thread_local! {
    static FAILED_CALLBACK_SPAWNS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static CALLBACK_THREADS: RefCell<Option<Arc<AtomicUsize>>> = const { RefCell::new(None) };
}

/// Makes the next spawn of the named hosted callback from this thread fail, as
/// native thread creation fails at a task limit. A failure that has not
/// happened when the guard drops is withdrawn.
pub fn fail_callback_spawn(name: &str) -> CallbackSpawnFailure {
    FAILED_CALLBACK_SPAWNS.with(|names| names.borrow_mut().push(name.to_owned()));
    CallbackSpawnFailure {
        name: name.to_owned(),
        _thread: PhantomData,
    }
}

#[must_use = "the failure is withdrawn when the guard drops"]
pub struct CallbackSpawnFailure {
    name: String,
    _thread: PhantomData<*const ()>,
}
impl Drop for CallbackSpawnFailure {
    fn drop(&mut self) {
        let _ = take_failure(&self.name);
    }
}

fn take_failure(name: &str) -> bool {
    FAILED_CALLBACK_SPAWNS.with(|names| {
        let mut names = names.borrow_mut();
        let index = names.iter().position(|failed| failed == name);
        index.map(|index| names.remove(index)).is_some()
    })
}

pub(crate) fn callback_spawn(name: &str) -> io::Result<()> {
    if take_failure(name) {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "injected native thread creation failure",
        ));
    }
    Ok(())
}

/// Counts the hosted callbacks spawned from this thread, and from those
/// callbacks, whose native threads have not finished their body. Counting
/// stops for new spawns from this thread when the handle drops.
pub fn track_callback_threads() -> CallbackThreads {
    let live = Arc::new(AtomicUsize::new(0));
    CALLBACK_THREADS.with(|tracker| *tracker.borrow_mut() = Some(live.clone()));
    CallbackThreads {
        live,
        _thread: PhantomData,
    }
}

pub struct CallbackThreads {
    live: Arc<AtomicUsize>,
    _thread: PhantomData<*const ()>,
}
impl CallbackThreads {
    pub fn live(&self) -> usize {
        self.live.load(Ordering::Acquire)
    }
}
impl Drop for CallbackThreads {
    fn drop(&mut self) {
        CALLBACK_THREADS.with(|tracker| tracker.borrow_mut().take());
    }
}

/// Counted from creation until the callback's body and its captures are
/// dropped, whether it ran or its thread could not be created.
struct LiveCallback(Arc<AtomicUsize>);
impl LiveCallback {
    fn new(live: Arc<AtomicUsize>) -> Self {
        live.fetch_add(1, Ordering::AcqRel);
        Self(live)
    }
}
impl Drop for LiveCallback {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Wraps a callback thread's body so a tracker on the spawning thread counts
/// it and callbacks it spawns.
pub(crate) fn tracked<T>(
    run: impl FnOnce() -> T + Send + 'static,
) -> impl FnOnce() -> T + Send + 'static {
    let tracker = CALLBACK_THREADS.with(|tracker| tracker.borrow().clone());
    let live = tracker.clone().map(LiveCallback::new);
    move || {
        let _live = live;
        CALLBACK_THREADS.with(|current| *current.borrow_mut() = tracker);
        run()
    }
}
