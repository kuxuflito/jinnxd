//! What a window gives a stopping guest session: the render loop that runs the
//! guest's last GAL commands, and the presenter that lets its frames go.
use super::{Error, Frame, Presenter, Result};
use crate::guest::teardown::GuestWindow;
use jinnxd_kernel::GuestMemoryRelease;
use jinnxd_vulkan::gal::{RenderLoop, WindowPresenter};
use std::{
    thread,
    time::{Duration, Instant},
};

/// How long a closed renderer may take to run its last commands.
const RENDERER_CLOSE: Duration = Duration::from_secs(5);
/// How long a draining loop parks between polls; GAL work wakes it sooner.
const DRAIN_WAIT: Duration = Duration::from_millis(1);

/// A window whose presenter shows a guest's frames.
pub(super) trait GuestPresentation<'surface>: WindowPresenter {
    fn presenter(&mut self) -> &mut Presenter<'surface>;
}

/// The render loop and window of a stopping guest.
pub(super) struct StoppingWindow<'window, W> {
    consumer: &'window mut RenderLoop,
    window: &'window mut W,
    /// What the presenter shows once it lets the guest's frames go.
    background: &'window Frame,
    /// The render loop's first failure.
    pub(super) rendered: Result<()>,
}
impl<'window, W> StoppingWindow<'window, W> {
    pub(super) fn new(
        consumer: &'window mut RenderLoop,
        window: &'window mut W,
        background: &'window Frame,
    ) -> Self {
        Self {
            consumer,
            window,
            background,
            rendered: Ok(()),
        }
    }
}
impl<'surface, W: GuestPresentation<'surface>> GuestWindow for StoppingWindow<'_, W> {
    fn render(&mut self) {
        let polled = self.consumer.poll(self.window);
        if self.rendered.is_ok() {
            self.rendered = polled.map(drop);
        }
    }
    /// Waits without blocking for the presenter's GPU work on the guest's
    /// images, then shows the background in their place.
    fn release_frames(&mut self) -> Result<bool> {
        let (presenter, background) = (self.window.presenter(), self.background);
        self.consumer.with_queue(|queue| {
            if !presenter.try_quiesce_guest(queue)? {
                return Ok(false);
            }
            presenter.set_frame(background.clone())?;
            Ok(true)
        })
    }
}

/// Runs `finish`, which executes the commands a guest left with the renderer
/// and waits until the GPU has completed them, then releases the guest's
/// memory. If `finish` fails, the GPU may still use the memory, which then
/// stays with its holders.
pub(super) fn finish_then_release<T>(
    guest_memory: Option<GuestMemoryRelease>,
    finish: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let finished = finish();
    if let Some(guest_memory) = guest_memory {
        match &finished {
            Ok(_) => guest_memory.release(),
            Err(error) => guest_memory.leave_to_gpu(error),
        }
    }
    finished
}

/// Closes the renderer and runs its last commands, after which the presenter
/// drains.
pub(super) fn close_renderer(
    consumer: &mut RenderLoop,
    window: &mut impl WindowPresenter,
) -> Result<()> {
    consumer.close();
    let deadline = Instant::now() + RENDERER_CLOSE;
    while consumer.poll(window)? {
        if Instant::now() >= deadline {
            let message = format!(
                "the renderer didn't finish its commands within {} seconds",
                RENDERER_CLOSE.as_secs()
            );
            log::error!(target: "Gpu", "Closing the renderer: {message}");
            return Err(Error::Message(message));
        }
        thread::park_timeout(DRAIN_WAIT);
    }
    Ok(())
}
