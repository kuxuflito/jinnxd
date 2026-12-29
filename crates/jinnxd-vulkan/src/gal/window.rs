use super::{TextureViewId, command::ColdCommand, stream::Shared};
use crate::graphics::ImageView;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageCrop {
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub is_stretched: bool,
    pub aspect_ratio_x: f32,
    pub aspect_ratio_y: f32,
}

/// Main-renderer boundaries surrounding separately owned presentation commands.
pub trait PresentationCommands {
    fn image_creation<'a>(
        &'a mut self,
        temporary: impl FnOnce() -> crate::Result<crate::graphics::ImageCreation<'a>>,
    ) -> crate::Result<crate::graphics::ImageCreation<'a>> {
        temporary()
    }
    fn acquired(&mut self, queue: &mut crate::Queue) -> crate::Result<()>;
    fn effect_capture(&mut self, queue: &mut crate::Queue) -> crate::Result<()>;
    fn before_submit(&mut self, queue: &mut crate::Queue) -> crate::Result<()>;
}

pub trait WindowPresenter {
    fn drain(&mut self, queue: &mut crate::Queue) -> crate::Result<()>;

    fn present(
        &mut self,
        queue: &mut crate::Queue,
        main: &mut impl PresentationCommands,
        texture: Arc<ImageView>,
        crop: ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    ) -> crate::Result<()>;
}

#[derive(Default)]
struct PermitState {
    pending: bool,
    closed: bool,
}
#[derive(Default)]
pub(super) struct FramePermit {
    state: Mutex<PermitState>,
    changed: Condvar,
}
impl FramePermit {
    fn acquire(&self) -> crate::Result<()> {
        let mut state = self.state.lock().unwrap();
        while state.pending && !state.closed {
            state = self.changed.wait(state).unwrap();
        }
        if state.closed {
            return Err(crate::Error::Unsupported("GAL window closed"));
        }
        state.pending = true;
        Ok(())
    }
    pub(super) fn entered(&self) {
        self.state.lock().unwrap().pending = false;
        self.changed.notify_one();
    }
    pub(super) fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.changed.notify_all();
    }
    /// Releases a frame a retired producer published but never presented.
    pub(super) fn reset(&self) {
        self.state.lock().unwrap().pending = false;
        self.changed.notify_all();
    }
}
#[derive(Clone)]
pub struct ThreadedWindow {
    pub(super) shared: Arc<Shared>,
}
impl ThreadedWindow {
    pub fn present(
        &self,
        texture: TextureViewId,
        crop: ImageCrop,
        swap: impl FnOnce() + Send + 'static,
    ) -> crate::Result<()> {
        self.shared.frame.acquire()?;
        if let Err(error) = self.shared.send_cold(ColdCommand::Present {
            texture,
            crop,
            swap: Box::new(swap),
        }) {
            self.shared.frame.entered();
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    #[test]
    fn entering_present_admits_next_frame_before_swap_returns() {
        let permit = Arc::new(FramePermit::default());
        permit.acquire().unwrap();
        let other = permit.clone();
        let (send, receive) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            send.send(other.acquire()).unwrap();
        });
        let held = receive.recv_timeout(Duration::from_millis(20));
        permit.entered();
        let admitted = receive.recv_timeout(Duration::from_secs(2));
        permit.close();
        worker.join().unwrap();
        assert!(held.is_err());
        assert!(admitted.unwrap().is_ok());
    }
    #[test]
    fn shutdown_releases_a_blocked_present_with_an_error() {
        let permit = Arc::new(FramePermit::default());
        permit.acquire().unwrap();
        let other = permit.clone();
        let worker = std::thread::spawn(move || other.acquire());
        permit.close();
        assert!(worker.join().unwrap().is_err());
    }
}
