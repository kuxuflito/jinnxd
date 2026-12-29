//! SDL as the host platform: process-wide startup, the window event loop and
//! the one SDL event pump that windowing and controllers share.
//!
//! SDL requires video calls and event pumping on the thread that started
//! video. The session's event thread owns `EventLoop`, the window and the
//! pump; other threads reach it only through `EventLoopProxy`.
mod events;
mod window;
pub(crate) use events::{PlatformEvent, WindowEvent};
#[cfg(test)]
pub(crate) use events::{decode, poll_raw};
pub(crate) use window::{
    Fullscreen, Placement, create_window, inside_gamescope, set_cursor_visible, set_fullscreen,
};
#[cfg(feature = "rmlui")]
pub(crate) use window::{WindowDisplay, set_text_input};

use sdl3_sys::events::{
    SDL_ADDEVENT, SDL_AddEventWatch, SDL_EVENT_WINDOW_EXPOSED, SDL_Event, SDL_EventType,
    SDL_PeepEvents, SDL_RegisterEvents, SDL_RemoveEventWatch, SDL_WaitEventTimeout,
};
use std::{
    cell::Cell,
    ffi::c_void,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

/// How long one wait for events lasts at most. SDL can lose the wake-up of an
/// event queued from another thread: its waiting loop checks its queue, then
/// publishes the window that wake-ups go to, and an event queued between the
/// two sends none. The loop then sleeps until its timeout with the event
/// queued, so every wait ends within this bound and such an event is handled
/// late instead of never.
const LONGEST_WAIT: Duration = Duration::from_millis(100);

/// Starts SDL on the calling thread with the settings every SDL owner in the
/// process shares.
pub(crate) fn start() -> Result<sdl3::Sdl, sdl3::Error> {
    for (name, value) in [
        ("SDL_APP_NAME", "jinnxd"),
        // Ctrl-C belongs to the session's handler.
        ("SDL_NO_SIGNAL_HANDLERS", "1"),
        // A run ends on the close request; destroying its window between
        // runs must not queue a quit for the next one.
        ("SDL_QUIT_ON_LAST_WINDOW_CLOSE", "0"),
        // The input update thread reads the controllers, so waiting for
        // events does not poll them every millisecond.
        ("SDL_AUTO_UPDATE_JOYSTICKS", "0"),
    ] {
        sdl3::hint::set(name, value);
    }
    sdl3::init()
}

/// One event the loop hands to its owner.
pub(crate) enum LoopEvent<T> {
    Platform(PlatformEvent),
    User(T),
}

/// The owner of the event loop.
pub(crate) trait Handler<T> {
    /// Handles one event after the loop wakes.
    fn handle(&mut self, event: LoopEvent<T>);
    /// Runs about every 10 ms while the system holds the event thread in a
    /// modal move or resize loop (Windows); posted events wait for the loop.
    ///
    /// It runs inside SDL's event watch, with SDL's watcher lock held, and
    /// some SDL threads push events while holding SDL's controller lock: it
    /// must not call controller functions or wait on a lock or thread that
    /// might.
    fn resizing(&mut self);
}

thread_local! {
    /// Whether this thread runs an event loop, the only thread whose events
    /// the event watch handles.
    static EVENT_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// SDL video and the queue other threads post to. Posted events wait in the
/// queue across runs, until the loop is dropped.
pub(crate) struct EventLoop<T> {
    receiver: mpsc::Receiver<T>,
    /// Boxed: SDL's event watch holds its address.
    live: Box<Live<T>>,
    proxy: EventLoopProxy<T>,
    video: sdl3::VideoSubsystem,
    _sdl: sdl3::Sdl,
}
impl<T: 'static> EventLoop<T> {
    /// Starts SDL video on the calling thread, which becomes the event thread.
    pub(crate) fn new() -> Result<Self, sdl3::Error> {
        let sdl = start()?;
        // Native Wayland whenever a compositor answers, X11 otherwise. An
        // SDL_VIDEO_DRIVER environment variable takes precedence.
        #[cfg(target_os = "linux")]
        sdl3::hint::set("SDL_VIDEO_DRIVER", "wayland,x11");
        // The display may sleep while the window is open.
        sdl3::hint::set("SDL_VIDEO_ALLOW_SCREENSAVER", "1");
        // The UI draws its own on-screen keyboard; text input must not open
        // the system's.
        sdl3::hint::set("SDL_ENABLE_SCREEN_KEYBOARD", "0");
        let video = sdl.video()?;
        // SAFETY: SDL is initialized; registering event types is thread-safe.
        let event_type = unsafe { SDL_RegisterEvents(1) };
        if event_type == 0 {
            return Err(sdl3::get_error());
        }
        let (sender, receiver) = mpsc::channel();
        let live = Box::new(Live {
            handler: Cell::new(None),
        });
        EVENT_THREAD.set(true);
        // SAFETY: the box outlives the registration, which Drop removes
        // before SDL quits.
        if !unsafe { SDL_AddEventWatch(Some(watch::<T>), live.address()) } {
            return Err(sdl3::get_error());
        }
        Ok(Self {
            receiver,
            live,
            proxy: EventLoopProxy {
                sender,
                wake: Arc::new(Wake {
                    event_type,
                    pending: AtomicBool::new(false),
                    open: Mutex::new(true),
                }),
            },
            video,
            _sdl: sdl,
        })
    }
    pub(crate) fn create_proxy(&self) -> EventLoopProxy<T> {
        self.proxy.clone()
    }
    pub(crate) fn video(&self) -> &sdl3::VideoSubsystem {
        &self.video
    }
    /// Waits until an event arrives, `deadline` passes or `LONGEST_WAIT`
    /// ends, then hands every queued SDL event and every posted event to
    /// `handler`.
    pub(crate) fn dispatch(&mut self, deadline: Option<Instant>, handler: &mut dyn Handler<T>) {
        // Every use of the handler below, and the event watch's, goes through
        // this pointer; the watch uses it only inside the SDL calls made
        // here, while this function does not.
        let handler: *mut (dyn Handler<T> + '_) = handler;
        // SAFETY: the handler only lives for this call; `armed` clears the
        // erased pointer before the call returns.
        let handler: *mut dyn Handler<T> = unsafe { std::mem::transmute(handler) };
        let live = &*self.live;
        let wait = deadline.map_or(LONGEST_WAIT, |deadline| {
            deadline
                .saturating_duration_since(Instant::now())
                .min(LONGEST_WAIT)
        });
        // Round up so the wait does not end just before the deadline.
        let timeout = i32::try_from(wait.as_micros().div_ceil(1000)).unwrap_or(i32::MAX);
        let mut event = std::mem::MaybeUninit::<SDL_Event>::uninit();
        // SAFETY: SDL writes one whole event into the storage when it returns
        // true; this thread started video, as SDL requires for waiting.
        let woke = live.armed(handler, || unsafe {
            SDL_WaitEventTimeout(event.as_mut_ptr(), timeout)
        });
        if woke {
            // SAFETY: the successful wait initialized the event.
            self.platform(unsafe { event.assume_init_ref() }, handler);
            while let Some(event) = live.armed(handler, events::poll_raw) {
                self.platform(&event, handler);
            }
        }
        // Clearing before draining: a post that finds the flag set has
        // already queued its event, so this drain receives it.
        self.proxy.wake.pending.store(false, Ordering::SeqCst);
        while let Ok(event) = self.receiver.try_recv() {
            // SAFETY: see the pointer's comment.
            unsafe { (*handler).handle(LoopEvent::User(event)) };
        }
    }
    fn platform(&self, event: &SDL_Event, handler: *mut dyn Handler<T>) {
        // SAFETY: every event variant starts with its type.
        if unsafe { event.r#type } == self.proxy.wake.event_type {
            return;
        }
        // SAFETY: see `dispatch`.
        unsafe { (*handler).handle(LoopEvent::Platform(events::decode(event))) };
    }
}
impl<T> Drop for EventLoop<T> {
    fn drop(&mut self) {
        // SAFETY: removes the registration `new` added, with the same address.
        unsafe { SDL_RemoveEventWatch(Some(watch::<T>), self.live.address()) };
        EVENT_THREAD.set(false);
        // Proxies on other threads stop pushing wake-ups before SDL quits.
        *self.proxy.wake.open.lock().unwrap() = false;
    }
}

/// The event loop's state that SDL's event watch reaches; only the event
/// thread uses it.
struct Live<T> {
    /// The loop's handler while the event thread is inside an SDL call.
    handler: Cell<Option<*mut dyn Handler<T>>>,
}
impl<T> Live<T> {
    fn address(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
    /// Runs the SDL call `call` with the handler reachable from the watch.
    fn armed<R>(&self, handler: *mut dyn Handler<T>, call: impl FnOnce() -> R) -> R {
        self.handler.set(Some(handler));
        let result = call();
        self.handler.set(None);
        result
    }
    /// One step of a modal move or resize: the handler publishes the window
    /// size.
    fn resize(&self) {
        // Taken for the call, so a step nested inside it finds no handler.
        if let Some(handler) = self.handler.take() {
            // SAFETY: the handler is set only while `dispatch` waits in an
            // SDL call on this thread and does not use it.
            unsafe { (*handler).resizing() };
            self.handler.set(Some(handler));
        }
    }
}

/// SDL's event watch: on Windows, SDL reports each step of a modal move or
/// resize loop as an exposure with `data1` = 1 from the event thread.
unsafe extern "C" fn watch<T>(userdata: *mut c_void, event: *mut SDL_Event) -> bool {
    if !EVENT_THREAD.get() {
        return true;
    }
    // SAFETY: SDL passes a valid event; every variant starts with its type,
    // and an exposure is a window event.
    let live_resize = unsafe {
        SDL_EventType((*event).r#type) == SDL_EVENT_WINDOW_EXPOSED && (*event).window.data1 == 1
    };
    if live_resize {
        // SAFETY: the watch is registered for the lifetime of the boxed
        // state, and this is the event thread.
        let live = unsafe { &*userdata.cast::<Live<T>>().cast_const() };
        // A panic must not unwind into SDL.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.resize())).is_err() {
            log::error!(target: "Application", "A window resize step panicked inside SDL's event watch.");
            std::process::abort();
        }
    }
    true
}

/// Posts events to the loop from any thread.
pub(crate) struct EventLoopProxy<T> {
    sender: mpsc::Sender<T>,
    wake: Arc<Wake>,
}
impl<T> Clone for EventLoopProxy<T> {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            wake: self.wake.clone(),
        }
    }
}
impl<T> EventLoopProxy<T> {
    /// Queues `event` and wakes the loop; returns the event once the loop is
    /// gone.
    pub(crate) fn send_event(&self, event: T) -> Result<(), T> {
        self.sender.send(event).map_err(|error| error.0)?;
        self.wake.wake();
        Ok(())
    }
}

/// Wakes a waiting loop with one SDL event per drain.
struct Wake {
    event_type: u32,
    /// A wake-up is queued and the loop has not drained since.
    pending: AtomicBool,
    /// SDL is running: the loop has not been dropped.
    open: Mutex<bool>,
}
impl Wake {
    fn wake(&self) {
        if self.pending.swap(true, Ordering::SeqCst) {
            return;
        }
        let open = self.open.lock().unwrap();
        if *open {
            // SAFETY: SDL_Event is plain data, so zero is a valid value.
            let mut event: SDL_Event = unsafe { std::mem::zeroed() };
            event.r#type = self.event_type;
            // Peeking the event in, unlike pushing it, skips SDL's event
            // watch and its lock, so a thread that posts while holding a lock
            // cannot wait on the watch. It still wakes a waiting loop, except
            // when SDL loses the wake-up (see `LONGEST_WAIT`).
            // SAFETY: SDL_PeepEvents may be called from any thread and copies
            // the event; `open` holds SDL running while it does. A full queue
            // drops the wake-up, but its events end the loop's wait, and the
            // drain that follows clears `pending`.
            let _queued = unsafe { SDL_PeepEvents(&mut event, 1, SDL_ADDEVENT, 0, 0) };
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use sdl3_sys::events::SDL_EVENT_WINDOW_MOVED;
    use std::thread;

    /// Serializes tests that start SDL: it allows one owning thread, and its
    /// hints are process-wide.
    pub(crate) static SDL_TEST: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct Recorder {
        posted: Vec<u32>,
        steps: usize,
    }
    impl Handler<u32> for Recorder {
        fn handle(&mut self, event: LoopEvent<u32>) {
            if let LoopEvent::User(event) = event {
                self.posted.push(event);
            }
        }
        fn resizing(&mut self) {
            self.steps += 1;
        }
    }

    fn window_event(kind: SDL_EventType, data1: i32) -> SDL_Event {
        // SAFETY: SDL_Event is plain data, so zero is a valid value.
        let mut event: SDL_Event = unsafe { std::mem::zeroed() };
        event.window.r#type = kind;
        event.window.data1 = data1;
        event
    }

    #[test]
    fn modal_resize_steps_reach_the_handler() {
        let _serial = SDL_TEST.lock().unwrap_or_else(|error| error.into_inner());
        sdl3::hint::set_with_priority("SDL_VIDEO_DRIVER", "offscreen", &sdl3::hint::Hint::Override);
        let mut events = EventLoop::<u32>::new().unwrap();
        let proxy = events.create_proxy();
        proxy.send_event(1).unwrap();
        let mut recorder = Recorder::default();
        let handler: *mut dyn Handler<u32> = &mut recorder;
        let live = events.live.address();
        let step = |mut event: SDL_Event| {
            // SAFETY: the watch runs as SDL would run it on this thread
            // during an SDL call, with the loop's state registered.
            unsafe { watch::<u32>(live, &mut event) }
        };
        // Other window events and exposures outside a modal loop are not steps.
        events.live.armed(handler, || {
            step(window_event(SDL_EVENT_WINDOW_EXPOSED, 0));
            step(window_event(SDL_EVENT_WINDOW_MOVED, 1));
        });
        // Another thread's exposure is not a step either.
        let address = live as usize;
        thread::spawn(move || {
            let mut event = window_event(SDL_EVENT_WINDOW_EXPOSED, 1);
            // SAFETY: the watch returns before touching the state on a
            // thread without an event loop.
            unsafe { watch::<u32>(address as *mut c_void, &mut event) }
        })
        .join()
        .unwrap();
        events.live.armed(handler, || {
            step(window_event(SDL_EVENT_WINDOW_EXPOSED, 1));
            step(window_event(SDL_EVENT_WINDOW_EXPOSED, 1));
        });
        events.dispatch(Some(Instant::now()), &mut recorder);
        assert_eq!(recorder.steps, 2);
        assert_eq!(recorder.posted, [1]);
    }
}
