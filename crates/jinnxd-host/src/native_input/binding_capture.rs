//! Binding capture and input tests. Each frontend delivery update samples the
//! requested device and binds the next single input pressed after the capture
//! began: a controller's controls held then are withheld, and keys are waited
//! for until they are released. Navigation is suspended during capture.
use super::{
    InputDelivery, keyboard,
    navigation::{PAUSE_CHORD, PAUSE_CHORD_HOLD},
    profile,
};
use crate::input::Scancode;
use jinnxd_common::input::ControllerStyle;
use std::time::{Duration, Instant};

/// Capture gives up when nothing is bound within this time.
const TIMEOUT: Duration = Duration::from_secs(15);
/// A stick moved beyond this is captured as that stick.
const STICK_CAPTURE: f32 = 0.65;
/// Stick deadzone for a neutral pad; no button may be held either.
const NEUTRAL_DEAD_ZONE: f32 = 0.15;
/// The key that cancels, and is never bound.
const ESCAPE: &str = "Escape";
const STICKS: [&str; 2] = ["Left", "Right"];

/// The device a capture listens to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureDevice {
    Keyboard,
    /// A controller, by its driver ID.
    Pad(String),
}
/// What a capture binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureKind {
    Key,
    Button,
    Stick,
    /// The input test: every active input is reported and nothing is bound.
    Test,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureRequest {
    /// A new capture has a new sequence; updates name the one they belong to.
    pub sequence: u64,
    pub device: CaptureDevice,
    pub kind: CaptureKind,
}
/// Why a capture ended without a binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureError {
    Cancelled,
    Disconnected,
    /// Nothing was pressed in time.
    NoInput,
}
/// What a capture reports, each time it changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureState {
    /// `ready` while the next input binds: not while a key held at the start
    /// or two inputs pressed together are still held. The input test's active
    /// inputs while it is ready.
    Listening {
        ready: bool,
        inputs: Vec<&'static str>,
    },
    /// The bound input, by its profile name, or why there is none.
    Ended(Result<&'static str, CaptureError>),
}

/// What one update saw of the device.
pub(super) struct Observation<'a> {
    pub(super) connected: bool,
    /// Nothing the capture waits for is held.
    pub(super) neutral: bool,
    pub(super) cancel: bool,
    /// The pause chord is held on one controller.
    pub(super) chord: bool,
    /// A button of the pause chord is held, which can be its start.
    pub(super) chord_button: bool,
    pub(super) inputs: &'a [&'static str],
}

/// Captures deliberate input after release, with the pause chord reserved for
/// cancelling.
pub(super) struct Sampler {
    started: Instant,
    ready: bool,
    /// A lone button of the pause chord, bound on its release unless another
    /// input joins it.
    chord_button: Option<&'static str>,
    chord_started: Option<Instant>,
}
impl Sampler {
    pub(super) fn new(started: Instant) -> Self {
        Self {
            started,
            ready: false,
            chord_button: None,
            chord_started: None,
        }
    }
    pub(super) fn ready(&self) -> bool {
        self.ready
    }
    /// The capture's end, if this update ends it. An input test
    /// (`observe_only`) never binds and never times out.
    pub(super) fn update(
        &mut self,
        now: Instant,
        seen: &Observation<'_>,
        observe_only: bool,
    ) -> Option<Result<&'static str, CaptureError>> {
        if seen.cancel {
            return Some(Err(CaptureError::Cancelled));
        }
        if !seen.connected {
            return Some(Err(CaptureError::Disconnected));
        }
        if !observe_only && now.duration_since(self.started) >= TIMEOUT {
            return Some(Err(CaptureError::NoInput));
        }
        if seen.chord {
            self.chord_button = None;
            self.ready = false;
            let started = *self.chord_started.get_or_insert(now);
            return (now.duration_since(started) >= PAUSE_CHORD_HOLD)
                .then_some(Err(CaptureError::Cancelled));
        }
        if self.chord_started.take().is_some() || !self.ready {
            self.ready = seen.neutral;
            return None;
        }
        if observe_only {
            return None;
        }
        match *seen.inputs {
            [_, _, ..] => {
                self.ready = false;
                self.chord_button = None;
                None
            }
            [input] if seen.chord_button => {
                self.chord_button = Some(input);
                None
            }
            _ if self.chord_button.is_some() => {
                let button = self.chord_button.take();
                if seen.neutral {
                    button.map(Ok)
                } else {
                    self.ready = false;
                    None
                }
            }
            [input] => Some(Ok(input)),
            [] => None,
        }
    }
}

/// The running capture of the frontend delivery.
pub(super) struct BindingCapture {
    request: CaptureRequest,
    sampler: Sampler,
    /// The profile a pad is read through: buttons by their pad names.
    profile: Option<profile::InputProfile>,
    inputs: Vec<&'static str>,
    reported: Option<CaptureState>,
    ended: bool,
}
impl BindingCapture {
    fn new(request: CaptureRequest, now: Instant) -> Self {
        let profile = match &request.device {
            CaptureDevice::Keyboard => None,
            CaptureDevice::Pad(id) => Some(profile::InputProfile::default_controller(
                id,
                "",
                0,
                ControllerStyle::Pro,
                false,
            )),
        };
        Self {
            request,
            sampler: Sampler::new(now),
            profile,
            inputs: Vec::new(),
            reported: None,
            ended: false,
        }
    }
}

/// The profile name of a key as capture binds it: Grave, never its alias
/// Tilde, and none for keys the profiles don't offer.
fn key_name(key: Scancode) -> Option<&'static str> {
    keyboard::KEY_NAMES
        .iter()
        .copied()
        .filter(|&name| name != "Tilde" && keyboard::supported_key(name))
        .find(|&name| keyboard::physical_key(name) == Some(key))
}

impl InputDelivery {
    /// The mapping sheet starts, changes or ends its capture. The
    /// controllers are reset either way, so input held across the change acts
    /// only after it is released.
    pub fn capture_bindings(&mut self, request: Option<CaptureRequest>) {
        if self
            .binding_capture
            .as_ref()
            .map(|capture| &capture.request)
            == request.as_ref()
        {
            return;
        }
        self.binding_capture = request.map(|request| BindingCapture::new(request, Instant::now()));
        self.frontend_taps.clear();
        self.reset_controllers();
    }
    /// The window thread passes every keyboard event of the frontend's window
    /// here, also while the frontend owns input routing, so a key can be
    /// captured.
    pub fn on_frontend_input(&mut self, input: &crate::input::Input) {
        use crate::input::Input;
        match input {
            Input::Key(key, down) => {
                self.frontend_keys.retain(|held| held != key);
                if *down {
                    self.frontend_keys.push(*key);
                    if self.binding_capture.is_some() && !self.frontend_taps.contains(key) {
                        self.frontend_taps.push(*key);
                    }
                }
            }
            Input::Focus(false) => {
                self.frontend_keys.clear();
                self.frontend_taps.clear();
            }
            _ => {}
        }
    }
    /// One update of the running capture; reports what changed.
    pub(super) fn update_binding_capture(&mut self) {
        let taps = std::mem::take(&mut self.frontend_taps);
        let Some(capture) = self
            .binding_capture
            .as_mut()
            .filter(|capture| !capture.ended)
        else {
            return;
        };
        self.gamepads
            .navigation_samples(&mut self.navigation_samples);
        // Any controller's pause chord cancels, as it opens the menu elsewhere.
        let mut chords = self
            .navigation_samples
            .iter()
            .map(|sample| sample.buttons & PAUSE_CHORD);
        let chord = chords.clone().any(|held| held == PAUSE_CHORD);
        // Only a button capture can bind a button of the chord.
        let chord_button =
            capture.request.kind == CaptureKind::Button && chords.any(|held| held != 0);
        capture.inputs.clear();
        // The frontend's keys count for every capture: Esc cancels
        // and every capture waits for a held key's release.
        let mut keys = self.frontend_keys.clone();
        keys.extend(taps.iter().filter(|key| !self.frontend_keys.contains(key)));
        let cancel = keyboard::physical_key(ESCAPE).is_some_and(|escape| keys.contains(&escape));
        let test = capture.request.kind == CaptureKind::Test;
        let (connected, neutral) = match (&capture.request.device, &capture.profile) {
            (CaptureDevice::Pad(id), Some(profile)) => {
                // The input test shows every held control, a stuck one too,
                // and waits for none.
                let state = if test {
                    self.gamepads.raw(id, profile)
                } else {
                    self.gamepads.guest_state(id, profile)
                };
                match state {
                    Some(state) => {
                        pad_inputs(&state, capture.request.kind, &mut capture.inputs);
                        (true, keys.is_empty() && (test || at_rest(&state)))
                    }
                    None => (false, false),
                }
            }
            _ => {
                let names = keys.iter().filter_map(|&key| key_name(key));
                capture.inputs.extend(names.filter(|&name| name != ESCAPE));
                (true, keys.is_empty())
            }
        };
        let seen = Observation {
            connected,
            neutral,
            cancel,
            chord,
            chord_button,
            inputs: &capture.inputs,
        };
        let state = match capture.sampler.update(Instant::now(), &seen, test) {
            Some(end) => {
                capture.ended = true;
                CaptureState::Ended(end)
            }
            None => CaptureState::Listening {
                ready: capture.sampler.ready(),
                inputs: if test && capture.sampler.ready() {
                    capture.inputs.clone()
                } else {
                    Vec::new()
                },
            },
        };
        if capture.reported.as_ref() != Some(&state) {
            capture.reported = Some(state.clone());
            self.controller_events
                .push(super::ControllerEvent::Capture {
                    sequence: capture.request.sequence,
                    state,
                });
        }
    }
}

/// No button held and both sticks near rest.
fn at_rest(state: &super::PadState) -> bool {
    state.buttons == 0
        && state
            .sticks
            .iter()
            .flatten()
            .all(|axis| axis.abs() < NEUTRAL_DEAD_ZONE)
}

/// A pad's inputs for `kind`: its buttons by pad name, its moved sticks, or
/// both for the input test.
fn pad_inputs(state: &super::PadState, kind: CaptureKind, inputs: &mut Vec<&'static str>) {
    if kind != CaptureKind::Stick {
        inputs.extend(
            profile::PAD_NAMES
                .iter()
                .enumerate()
                .skip(1)
                .filter(|&(bit, _)| state.buttons & (1 << bit) != 0)
                .map(|(_, &name)| name),
        );
    }
    if matches!(kind, CaptureKind::Stick | CaptureKind::Test) {
        inputs.extend(
            STICKS
                .iter()
                .zip(state.sticks)
                .filter(|(_, [x, y])| x.abs() > STICK_CAPTURE || y.abs() > STICK_CAPTURE)
                .map(|(&name, _)| name),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seen<'a>(neutral: bool, inputs: &'a [&'static str]) -> Observation<'a> {
        Observation {
            connected: true,
            neutral,
            cancel: false,
            chord: false,
            chord_button: false,
            inputs,
        }
    }
    /// A lone button of the pause chord.
    fn chord_button<'a>(inputs: &'a [&'static str]) -> Observation<'a> {
        Observation {
            chord_button: true,
            ..seen(false, inputs)
        }
    }
    fn at(start: Instant, milliseconds: u64) -> Instant {
        start + Duration::from_millis(milliseconds)
    }
    #[test]
    fn capture_waits_for_opening_release_and_refuses_two_inputs() {
        let start = Instant::now();
        let mut capture = Sampler::new(start);
        assert_eq!(capture.update(start, &seen(false, &["A"]), false), None);
        assert_eq!(capture.update(at(start, 10), &seen(true, &[]), false), None);
        assert_eq!(
            capture.update(at(start, 20), &seen(false, &["A", "B"]), false),
            None
        );
        assert_eq!(capture.update(at(start, 30), &seen(true, &[]), false), None);
        assert_eq!(
            capture.update(at(start, 40), &seen(false, &["B"]), false),
            Some(Ok("B"))
        );
    }
    #[test]
    fn disconnect_timeout_and_cancel_end_without_a_binding() {
        let start = Instant::now();
        let gone = Observation {
            connected: false,
            ..seen(true, &[])
        };
        assert_eq!(
            Sampler::new(start).update(at(start, 1), &gone, false),
            Some(Err(CaptureError::Disconnected))
        );
        assert_eq!(
            Sampler::new(start).update(at(start, 15_000), &seen(true, &[]), false),
            Some(Err(CaptureError::NoInput))
        );
        // The input test never times out.
        assert_eq!(
            Sampler::new(start).update(at(start, 15_000), &seen(true, &[]), true),
            None
        );
        let cancel = Observation {
            cancel: true,
            ..seen(true, &[])
        };
        assert_eq!(
            Sampler::new(start).update(at(start, 1), &cancel, false),
            Some(Err(CaptureError::Cancelled))
        );
    }
    #[test]
    fn the_pause_chord_cancels_without_binding_its_first_button() {
        let start = Instant::now();
        let mut capture = Sampler::new(start);
        capture.update(start, &seen(true, &[]), false);
        assert_eq!(
            capture.update(at(start, 10), &chord_button(&["LeftTrigger"]), false),
            None
        );
        let chord = Observation {
            chord: true,
            ..chord_button(&["LeftTrigger", "RightTrigger", "Plus"])
        };
        assert_eq!(capture.update(at(start, 100), &chord, false), None);
        assert_eq!(
            capture.update(at(start, 1600), &chord, false),
            Some(Err(CaptureError::Cancelled))
        );
    }
    #[test]
    fn a_lone_chord_button_binds_on_its_release() {
        let start = Instant::now();
        let mut capture = Sampler::new(start);
        capture.update(start, &seen(true, &[]), false);
        assert_eq!(
            capture.update(at(start, 10), &chord_button(&["Plus"]), false),
            None
        );
        assert_eq!(
            capture.update(at(start, 100), &seen(true, &[]), false),
            Some(Ok("Plus"))
        );
    }
}
