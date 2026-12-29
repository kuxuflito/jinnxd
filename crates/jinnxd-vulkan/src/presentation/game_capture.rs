use super::*;
use crate::graphics::{RenderBatch, RenderResults, RenderSubmission};

/// Game pixels after anti-aliasing and crop, before host scaling and overlays.
/// Retains the native byte format and frame flips.
pub struct GameCapture {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    data: Vec<u8>,
    pub flip_x: bool,
    pub flip_y: bool,
}
impl GameCapture {
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}
#[derive(Default)]
pub(super) struct PendingCapture {
    requested: bool,
    pending: Option<CaptureSubmission>,
}
enum CaptureStatus {
    Idle,
    Pending,
    Ready,
}
struct CaptureSubmission {
    frame: Frame,
    request: Option<RenderSubmission>,
    results: Option<RenderResults>,
    failure: Option<Arc<Error>>,
}
impl PendingCapture {
    fn ready(&mut self, nonblocking: bool) -> Result<CaptureStatus> {
        let Some(capture) = &mut self.pending else {
            return Ok(CaptureStatus::Idle);
        };
        if let Some(error) = &capture.failure {
            return Err(error.clone().into());
        }
        if capture.results.is_none() {
            let result = if nonblocking {
                capture.request.as_mut().unwrap().try_complete()
            } else {
                capture.request.take().unwrap().wait().map(Some)
            };
            capture.results = match result {
                Ok(results) => results,
                Err(error) => {
                    let error = Arc::new(error);
                    capture.failure = Some(error.clone());
                    return Err(error.into());
                }
            };
            if capture.results.is_some() {
                capture.request = None;
            }
        }
        Ok(if capture.results.is_some() {
            CaptureStatus::Ready
        } else {
            CaptureStatus::Pending
        })
    }
    pub(super) fn requested(&self) -> bool {
        self.requested && self.pending.is_none()
    }
    pub(super) fn admit(&mut self, frame: &Frame, queue: &mut Queue) -> Result<()> {
        let mut batch = RenderBatch::new(queue.device().clone());
        batch.readbacks.push(frame.view.clone());
        let request = batch.submit(queue)?;
        self.pending = Some(CaptureSubmission {
            frame: frame.clone(),
            request: Some(request),
            results: None,
            failure: None,
        });
        self.requested = false;
        Ok(())
    }
    pub(super) fn advance(
        &mut self,
        nonblocking: bool,
        on_capture: &mut impl FnMut(GameCapture) -> Result<()>,
    ) -> Result<bool> {
        match self.ready(nonblocking)? {
            CaptureStatus::Idle => Ok(true),
            CaptureStatus::Pending => Ok(false),
            CaptureStatus::Ready => {
                let capture = self.take_ready()?;
                on_capture(capture)?;
                Ok(true)
            }
        }
    }
    fn take_ready(&mut self) -> Result<GameCapture> {
        let capture = self.pending.as_ref().unwrap();
        let frame = &capture.frame;
        let results = capture.results.as_ref().unwrap();
        let bytes = results
            .readbacks
            .first()
            .ok_or(Error::Unsupported("game capture result"))?;
        let [bw, bh, bpp] = frame.view.transfer_block()?;
        if bw != 1 || bh != 1 {
            return Err(Error::Unsupported("compressed game capture"));
        }
        let [x, y, width, height] = frame.crop;
        let stride = (frame.extent[0] as usize)
            .checked_mul(bpp as usize)
            .ok_or(Error::Unsupported("game capture size"))?;
        let row_size = (width as usize)
            .checked_mul(bpp as usize)
            .ok_or(Error::Unsupported("game capture size"))?;
        let size = row_size
            .checked_mul(height as usize)
            .ok_or(Error::Unsupported("game capture size"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|error| Error::Message(format!("game capture allocation: {error}")))?;
        for row in y..y + height {
            let start = row as usize * stride + x as usize * bpp as usize;
            let source = bytes
                .get(start..start + row_size)
                .ok_or(Error::Unsupported("game capture crop"))?;
            data.extend_from_slice(source);
        }
        let capture = GameCapture {
            width,
            height,
            format: frame.view.format(),
            data,
            flip_x: frame.flip[0],
            flip_y: frame.flip[1],
        };
        self.pending = None;
        Ok(capture)
    }
}
impl Presenter<'_> {
    /// Redraw an immutable host/completed guest frame without admitting a new
    /// guest screenshot or waiting for unrelated guest producer preparation.
    pub fn try_present_ui(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
    ) -> Result<PresentOutcome> {
        let requested = std::mem::replace(&mut self.game_capture.requested, false);
        let result = self.try_present(queue, overlay, capture);
        self.game_capture.requested |= requested;
        result
    }
    /// Redraws the retained frame and delivers the game capture
    /// [`Self::request_game_capture`] asked for, as a paused guest's
    /// screenshot of its last frame. The readback can span several presents;
    /// this is called for each until `on_capture` has run.
    pub fn try_present_capturing(
        &mut self,
        queue: &mut Queue,
        overlay: Option<&mut dyn Overlay>,
        capture: bool,
        mut on_capture: impl FnMut(GameCapture) -> Result<()>,
    ) -> Result<PresentOutcome> {
        self.try_present_with(queue, overlay, capture, &mut on_capture)
    }
    pub fn request_game_capture(&mut self) {
        self.game_capture.requested = true;
    }
    /// Withdraws a request no frame has taken; a readback already under
    /// way still completes.
    pub fn cancel_game_capture(&mut self) {
        self.game_capture.requested = false;
    }
}
