//! The decoding thread of a video decoder session: sends each queued frame
//! to the decoder as it arrives and queues the pictures that come back for
//! the output thread, up to the free surfaces.
//!
//! A picture carries the number of the frame that showed it through the
//! decoder, so a frame that shows no picture (a hidden reference frame, a
//! frame the decoder rejects) is told apart from one whose picture the
//! decoder still holds. When no frame has arrived for [`STARVED_AFTER`] and
//! no picture is ready for the output thread, the oldest picture held back
//! is taken without more input, so a guest that waits for each picture
//! before submitting the next frame gets it. An end-of-stream frame drains
//! the decoder; if it shows no picture itself, an end-of-stream entry without
//! a surface takes its place. A cancellation resets the decoder and drops
//! what it holds.

use super::decode_worker::{Input, Picture, Shared, State, log_decode_error};
use jinnxd_codec::{CodecError, FrameDecoder, Received, Sent, Surface};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How long the decoding thread waits for a frame before it takes a picture
/// held back: two display frames at 60 Hz. Taking one blocks the thread
/// until the oldest frame in flight is decoded and leaves fewer frames in
/// flight, which a movie player that keeps frames queued never needs.
const STARVED_AFTER: Duration = Duration::from_millis(33);
/// Frames kept in flight for a codec that reorders pictures. H.264 shows a
/// frame's picture within its decoded picture buffer of at most 16 frames,
/// so a frame this far behind the newest shows none: one its decoder
/// rejected or dropped.
const MAX_REORDER_IN_FLIGHT: usize = 32;

/// A frame sent to the decoder whose picture has not come back.
struct InFlight {
    number: i64,
    presentation_us: u64,
    end_of_stream: bool,
}

/// What the decoding thread does next, outside the session's lock.
enum Step {
    /// Reset the decoder after a cancellation.
    Reset,
    /// Take the picture of the last frame sent, or while draining, the next
    /// one.
    Receive(Surface),
    /// Take the oldest picture held back, waiting for its frame.
    ReceiveHeld(Surface),
    Send(Input),
}

struct Decoding<'a> {
    shared: &'a Shared,
    decoder: FrameDecoder,
    epoch: u64,
    /// Frames sent whose pictures have not come back, oldest first.
    in_flight: VecDeque<InFlight>,
    /// A frame the decoder had no room for, sent again after a receive.
    held: Option<Input>,
    /// Whether the last send found the decoder full and nothing has been
    /// received since.
    full: bool,
    /// Whether the last frame sent has been received for: the decoder takes
    /// one receive per frame.
    needs_input: bool,
    /// From the end-of-stream frame's send until the decoder has returned
    /// every picture.
    draining: bool,
    /// When the last frame was taken from the input queue.
    last_input: Instant,
}

/// The decoding thread's loop; returns when the session closes.
pub(super) fn run(shared: &Shared, decoder: FrameDecoder) {
    let mut decoding = Decoding {
        shared,
        decoder,
        epoch: shared.state.lock().unwrap().epoch,
        in_flight: VecDeque::new(),
        held: None,
        full: false,
        needs_input: false,
        draining: false,
        last_input: Instant::now(),
    };
    while let Some(step) = decoding.next_step() {
        match step {
            Step::Reset => decoding.decoder.reset(),
            Step::Receive(mut surface) => {
                let received = decoding.decoder.receive(&mut surface);
                decoding.received(surface, received);
            }
            Step::ReceiveHeld(mut surface) => {
                let received = decoding.decoder.receive_held(&mut surface);
                decoding.received_held(surface, received);
            }
            Step::Send(input) => decoding.send(input),
        }
    }
}

impl Decoding<'_> {
    /// Waits until there is a step to take; `None` when the session closes.
    /// A picture is received before a frame is sent, so the decoder holds
    /// as few as it can, and no frame is sent until the frame before it has
    /// had its receive, which waits for a free surface. A held picture is
    /// waited for only when nothing else can be done, the output thread has
    /// no picture and no frame has arrived for [`STARVED_AFTER`].
    fn next_step(&mut self) -> Option<Step> {
        let mut state = self.shared.state.lock().unwrap();
        loop {
            if state.closed {
                return None;
            }
            if state.epoch != self.epoch {
                self.forget(&mut state);
                return Some(Step::Reset);
            }
            if state.running {
                let owed = !self.in_flight.is_empty() && !self.needs_input;
                if (self.draining || owed)
                    && let Some(surface) = state.surfaces.pop()
                {
                    return Some(Step::Receive(surface));
                }
                if !self.draining && !self.full && !owed {
                    if let Some(input) = self.held.take() {
                        return Some(Step::Send(input));
                    }
                    if let Some(input) = state.inputs.pop_front() {
                        state.ask_for_input();
                        self.last_input = Instant::now();
                        return Some(Step::Send(input));
                    }
                }
                let holding = !self.draining
                    && self.held.is_none()
                    && !self.in_flight.is_empty()
                    && state.pictures.is_empty();
                if holding {
                    let waited = self.last_input.elapsed();
                    if waited < STARVED_AFTER {
                        let wait = self
                            .shared
                            .changed
                            .wait_timeout(state, STARVED_AFTER - waited);
                        state = wait.unwrap().0;
                        continue;
                    }
                    if let Some(surface) = state.surfaces.pop() {
                        return Some(Step::ReceiveHeld(surface));
                    }
                }
            }
            state = self.shared.changed.wait(state).unwrap();
        }
    }

    /// Drops the frames sent before a cancellation.
    fn forget(&mut self, state: &mut State) {
        self.epoch = state.epoch;
        self.in_flight.clear();
        state
            .spare
            .extend(self.held.take().map(|input| input.bitstream));
        self.full = false;
        self.needs_input = false;
        self.draining = false;
    }

    fn send(&mut self, input: Input) {
        self.needs_input = false;
        match self.decoder.send(&input.bitstream, input.number) {
            Ok(Sent::Full) => {
                self.full = true;
                self.held = Some(input);
                return;
            }
            Ok(Sent::Accepted) => {}
            Err(error) => log_decode_error(&error),
        }
        self.in_flight.push_back(InFlight {
            number: input.number,
            presentation_us: input.presentation_us,
            end_of_stream: input.end_of_stream,
        });
        let ended = input.end_of_stream && self.end_stream();
        let shared = self.shared;
        let mut state = shared.state.lock().unwrap();
        if ended {
            self.finish_stream(&mut state);
        }
        state.spare.push(input.bitstream);
    }

    /// Starts draining after the end-of-stream frame; false when the decoder
    /// is unavailable, so nothing is left to drain.
    fn end_stream(&mut self) -> bool {
        match self.decoder.end_stream() {
            Ok(()) => {
                self.draining = true;
                false
            }
            Err(error) => {
                log_decode_error(&error);
                true
            }
        }
    }

    /// Queues the picture of a receive; after one per frame sent, the next
    /// waits for another frame.
    fn received(&mut self, surface: Surface, received: Result<Received, CodecError>) {
        self.full = false;
        if !self.draining {
            self.needs_input = true;
        }
        if received == Ok(Received::Ended) {
            self.draining = false;
            let shared = self.shared;
            self.finish_stream(&mut shared.state.lock().unwrap());
        }
        self.queue(surface, received);
    }

    /// Queues a held picture; with none held, the frames in flight showed
    /// none.
    fn received_held(&mut self, surface: Surface, received: Result<Received, CodecError>) {
        if received == Ok(Received::NeedsInput) {
            self.in_flight.clear();
        }
        self.queue(surface, received);
    }

    /// Queues `surface` for the output thread if it holds the picture of a
    /// frame in flight, and frees it otherwise.
    fn queue(&mut self, surface: Surface, received: Result<Received, CodecError>) {
        let shared = self.shared;
        let mut state = shared.state.lock().unwrap();
        match received {
            Ok(Received::Picture(number)) if state.epoch == self.epoch => {
                if let Some(frame) = self.take_shown(number) {
                    state.pictures.push_back(Picture {
                        surface: Some(surface),
                        number: frame.number,
                        presentation_us: frame.presentation_us,
                        end_of_stream: frame.end_of_stream,
                    });
                    shared.changed.notify_all();
                    return;
                }
            }
            Ok(_) => {}
            Err(error) => log_decode_error(&error),
        }
        state.surfaces.push(surface);
    }

    /// The frame that showed the picture numbered `number`. For non-reordering
    /// codecs (VP8, VP9, AV1), earlier frames showed no picture and are
    /// dropped. For reordering codecs (H.264 with B-frames), pictures may
    /// emerge out of submission order so only the matching entry is removed.
    /// `None` for a second picture of one frame. Without a number, the oldest
    /// frame is taken.
    fn take_shown(&mut self, number: Option<i64>) -> Option<InFlight> {
        let Some(number) = number else {
            return self.in_flight.pop_front();
        };
        if self.decoder.codec().reorders() {
            let pos = self.in_flight.iter().position(|f| f.number == number)?;
            let frame = self.in_flight.remove(pos);
            while self.in_flight.len() > MAX_REORDER_IN_FLIGHT {
                self.in_flight.pop_front();
            }
            return frame;
        }
        while self.in_flight.front()?.number < number {
            self.in_flight.pop_front();
        }
        (self.in_flight.front()?.number == number)
            .then(|| self.in_flight.pop_front())
            .flatten()
    }

    /// Every picture of the stream has come back: the frames left showed
    /// none, and an end-of-stream frame among them reports its end in a
    /// slot without a surface, unless the stream was cancelled.
    fn finish_stream(&mut self, state: &mut State) {
        if let Some(last) = self.in_flight.back()
            && last.end_of_stream
            && state.epoch == self.epoch
        {
            state.pictures.push_back(Picture {
                surface: None,
                number: last.number,
                presentation_us: last.presentation_us,
                end_of_stream: true,
            });
            self.shared.changed.notify_all();
        }
        self.in_flight.clear();
    }
}
