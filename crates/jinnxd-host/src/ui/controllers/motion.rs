//! Motion mode, live sensor readings and gyroscope calibration for a
//! controller setup. The input owner reports readings while the page is open.
use super::{
    super::{
        focus::{Ends, step},
        input::Action,
        markup::{preview, push_escaped},
        storage::{Sheet, write_row},
    },
    Step,
    calibration::{Calibration, Outcome},
    sheet::target_scope,
};
use crate::{
    frontend::services::{ControllersOperation, MappingTarget},
    native_input::{ControllerRow, MotionDevice, MotionReading, MotionRequest, MotionStatus},
};
use serde_json::{Value, json};
use std::{borrow::Cow, fmt::Write, time::Instant};

const ROW_LENGTHS: (usize, usize) = (45, 40);
/// Graphemes shown of the controller in the scope line, and of the help line.
const TARGET_LENGTH: usize = 60;
const HELP_LENGTH: usize = 170;
/// The scope line is cut while it is built.
const SCOPE_LENGTH: usize = usize::MAX;
/// Motion mode, Test motion, Calibrate, Back.
const ROWS: usize = 4;
const TEST_ROW: usize = 1;
const CALIBRATE_ROW: usize = 2;
const BIAS_FIELDS: [&str; 6] = [
    "gyro_bias_x",
    "gyro_bias_y",
    "gyro_bias_z",
    "right_gyro_bias_x",
    "right_gyro_bias_y",
    "right_gyro_bias_z",
];
/// The settings that reverse the turn around the controller's X, Y and Z axes.
const INVERSION_FIELDS: [&str; 3] = ["invert_gyro_pitch", "invert_gyro_yaw", "invert_gyro_roll"];
/// A bias beyond this, in °/s, is not a resting reading.
const BIAS_LIMIT: f32 = 10.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Rows,
    Test,
    Calibration,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Automatic,
    /// Enabled through another source, from older settings.
    Custom,
    Off,
}

pub(super) struct MotionPage {
    identity: String,
    document: Option<Value>,
    written: Option<Value>,
    view: View,
    focus: usize,
    error: Option<String>,
    request: MotionRequest,
    /// The last reading of the current request.
    reading: Option<MotionReading>,
    calibration: Option<Calibration>,
}
impl MotionPage {
    /// The page of `row`'s setup reading it with the request `sequence`,
    /// waiting for the setup (the request to send).
    pub(super) fn open(row: &ControllerRow, sequence: u64) -> (Self, ControllersOperation) {
        let read = ControllersOperation::Read(MappingTarget::Setup(row.identity.clone()));
        let page = Self {
            identity: row.identity.clone(),
            document: None,
            written: None,
            view: View::Rows,
            focus: 0,
            error: None,
            request: MotionRequest {
                sequence,
                device: device(row),
            },
            reading: None,
            calibration: None,
        };
        (page, read)
    }
    /// What the input owner should read.
    pub(super) fn request(&self) -> &MotionRequest {
        &self.request
    }
    /// The controller's connection changed: read it afresh with `sequence`.
    pub(super) fn row_changed(&mut self, row: &ControllerRow, sequence: u64) {
        let device = device(row);
        if device != self.request.device {
            self.request = MotionRequest { sequence, device };
            self.reading = None;
            self.calibration = None;
        }
    }
    pub(super) fn read(&mut self, result: Result<Value, String>) {
        match result {
            Ok(document) => self.document = Some(document),
            Err(error) => self.error = Some(error),
        }
    }
    pub(super) fn written(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.document = self.written.take().or(self.document.take()),
            Err(error) => {
                self.written = None;
                self.error = Some(error);
            }
        }
    }
    fn motion(&self) -> Option<&Value> {
        self.document
            .as_ref()?
            .get("motion")
            .filter(|motion| motion.is_object())
    }
    fn gamepad(&self) -> bool {
        self.document
            .as_ref()
            .is_some_and(|document| document["backend"] != "WindowKeyboard")
    }
    fn mode(&self) -> Mode {
        match self.motion() {
            Some(motion) if motion["enable_motion"] == true => {
                if motion["motion_backend"] == "GamepadDriver" {
                    Mode::Automatic
                } else {
                    Mode::Custom
                }
            }
            _ => Mode::Off,
        }
    }
    /// The saved calibration belongs to the controller read now; before the
    /// first reading, to the controller's own identity.
    fn calibrated(&self, row: Option<&ControllerRow>) -> bool {
        let Some(saved) = self
            .motion()
            .and_then(|motion| motion["calibration_device_id"].as_str())
        else {
            return false;
        };
        match &self.reading {
            Some(reading) => {
                !saved.is_empty()
                    && saved == reading.identity
                    && reading.status != MotionStatus::Disconnected
            }
            None => row.is_some_and(|row| !saved.is_empty() && row.identity == saved),
        }
    }
    /// The saved bias of the left (or only) side, then the right side.
    fn bias(&self) -> [f32; 6] {
        let motion = self.motion();
        BIAS_FIELDS.map(|field| {
            motion
                .and_then(|motion| motion[field].as_f64())
                .unwrap_or(0.) as f32
        })
    }

    /// A reading for the request `sequence`, arrived at `now`.
    /// Also says whether the page shows anything new.
    pub(super) fn reading(
        &mut self,
        sequence: u64,
        reading: MotionReading,
        now: Instant,
    ) -> (Step, bool) {
        if sequence != self.request.sequence {
            return (Step::Stay, false);
        }
        let before = self.shown();
        let step = self.take(reading, now);
        let shown = !matches!(step, Step::Stay) || self.shown() != before;
        (step, shown)
    }
    /// What the page shows of its readings: a reading that changes none of
    /// it needs no new frame.
    fn shown(&self) -> String {
        let sheet = Shown {
            page: self,
            row: None,
            pending: false,
        };
        let mut out = status_label(self.reading.as_ref()).to_owned();
        sheet.write_list(&mut out);
        out.push_str(&sheet.help());
        out
    }
    fn take(&mut self, reading: MotionReading, now: Instant) -> Step {
        let outcome = self
            .calibration
            .as_mut()
            .and_then(|calibration| calibration.update(&reading, now));
        let identity = reading.identity.clone();
        self.reading = Some(reading);
        match outcome {
            None => Step::Stay,
            Some(outcome) => {
                self.calibration = None;
                self.view = View::Rows;
                self.focus = CALIBRATE_ROW;
                match outcome {
                    Outcome::Failed(error) => {
                        self.error = Some(error.into());
                        Step::Stay
                    }
                    Outcome::Bias(bias) => self.save_calibration(bias, &identity),
                }
            }
        }
    }
    /// Writes measured gyroscope biases and the controller's calibration identity.
    fn save_calibration(&mut self, bias: [f32; 6], identity: &str) -> Step {
        if identity.is_empty() {
            self.error = Some("Controller changed. Calibrate again.".into());
            return Step::Stay;
        }
        if bias
            .iter()
            .any(|value| !value.is_finite() || value.abs() > BIAS_LIMIT)
        {
            self.error = Some("Calibration readings are invalid. Try again.".into());
            return Step::Stay;
        }
        self.write(|motion| {
            for (field, value) in BIAS_FIELDS.iter().zip(bias) {
                motion[*field] = json!(value);
            }
            motion["calibration_device_id"] = json!(identity);
        })
    }
    /// Writes the setup with its motion settings changed by `change`; a setup
    /// without them starts from their defaults.
    fn write(&mut self, change: impl FnOnce(&mut Value)) -> Step {
        let Some(mut document) = self.document.clone() else {
            return Step::Stay;
        };
        if !self.gamepad() {
            self.error = Some("Needs a gamepad.".into());
            return Step::Stay;
        }
        if !document["motion"].is_object() {
            document["motion"] = json!({"motion_backend": "GamepadDriver", "sensitivity": 100, "gyro_deadzone": 1, "enable_motion": false});
        }
        change(&mut document["motion"]);
        self.written = Some(document.clone());
        Step::Send(ControllersOperation::Write {
            target: MappingTarget::Setup(self.identity.clone()),
            value: document,
        })
    }

    /// Back closes the page from the rows or returns to the rows from a test
    /// or calibration.
    pub(super) fn act(&mut self, action: Action, now: Instant) -> Step {
        let rows = self.view == View::Rows;
        if action == Action::Back || !rows && action == Action::Accept {
            self.error = None;
            self.calibration = None;
            if rows {
                return Step::Close;
            }
            self.focus = if self.view == View::Test {
                TEST_ROW
            } else {
                CALIBRATE_ROW
            };
            self.view = View::Rows;
            return Step::Stay;
        }
        if !rows {
            return Step::Stay;
        }
        match action {
            Action::Up => self.focus = step(self.focus, ROWS, -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, ROWS, 1, Ends::Wrap),
            Action::Accept => return self.activate(now),
            _ => {}
        }
        Step::Stay
    }
    fn activate(&mut self, now: Instant) -> Step {
        match self.focus {
            0 => {
                let enable = self.mode() != Mode::Automatic;
                self.error = None;
                self.write(|motion| {
                    motion["enable_motion"] = json!(enable);
                    if enable {
                        motion["motion_backend"] = json!("GamepadDriver");
                    }
                })
            }
            TEST_ROW => {
                self.view = View::Test;
                self.focus = 0;
                Step::Stay
            }
            CALIBRATE_ROW if self.mode() != Mode::Automatic => {
                self.error = Some("Choose Automatic motion before calibrating.".into());
                Step::Stay
            }
            CALIBRATE_ROW => {
                self.calibration = Some(Calibration::new(now));
                self.view = View::Calibration;
                self.focus = 0;
                self.error = None;
                Step::Stay
            }
            _ => self.act(Action::Back, now),
        }
    }

    /// Test motion's readouts: tilt in degrees and turn in °/s, with
    /// the bias removed once calibrated, and the axes the setup inverts
    /// reversed.
    fn write_test(&self, out: &mut String, row: Option<&ControllerRow>) {
        out.push_str(
            "<h2>Test motion</h2><p class=\"mapping-prompt\">Tilt and turn your controller.</p>",
        );
        let Some(reading) = self
            .reading
            .as_ref()
            .filter(|r| r.status == MotionStatus::Ready)
        else {
            return;
        };
        let bias = if self.calibrated(row) {
            self.bias()
        } else {
            [0.; 6]
        };
        let inverted =
            INVERSION_FIELDS.map(|field| self.motion().is_some_and(|motion| motion[field] == true));
        let turn = |gyro: [f32; 3], bias: &[f32]| {
            std::array::from_fn::<f32, 3, _>(|axis| {
                let rate = gyro[axis] - bias[axis];
                if inverted[axis] { -rate } else { rate }
            })
        };
        let [ax, ay, az] = reading.left.acceleration;
        let tilt = |a: f32| (f64::from(a).atan2(f64::from(ay)).to_degrees()).round_ties_even();
        let [x, y, z] = turn(reading.left.gyroscope, &bias[..3]);
        write!(
            out,
            "<p class=\"mapping-listening\">Tilt X {}° · Tilt Z {}°</p><p class=\"mapping-prompt\">Turn X {x:.1} · Y {y:.1} · Z {z:.1} °/s</p>",
            tilt(ax),
            tilt(az)
        )
        .expect("String formatting");
        if reading.paired {
            let [x, y, z] = turn(reading.right.gyroscope, &bias[3..]);
            write!(
                out,
                "<p class=\"mapping-prompt\">Right · Turn X {x:.1} · Y {y:.1} · Z {z:.1} °/s</p>"
            )
            .expect("String formatting");
        }
    }
}

/// What the input owner reads for `row`.
fn device(row: &ControllerRow) -> MotionDevice {
    match &row.driver_id {
        _ if row.keyboard => MotionDevice::Keyboard,
        Some(id) => MotionDevice::Pad(id.clone()),
        None => MotionDevice::Away,
    }
}
fn status_label(reading: Option<&MotionReading>) -> &'static str {
    match reading.map(|reading| reading.status) {
        Some(MotionStatus::Ready) => "Motion sensors ready",
        Some(MotionStatus::Unsupported) => "No motion sensors",
        Some(MotionStatus::Disconnected) => "Device disconnected · reconnect to continue",
        Some(MotionStatus::Unavailable) => "Sensors unavailable",
        Some(MotionStatus::Waiting) | None => "Waiting for sensor…",
    }
}

/// The page with its controller, as it shows.
pub(super) struct Shown<'a> {
    pub(super) page: &'a MotionPage,
    pub(super) row: Option<&'a ControllerRow>,
    pub(super) pending: bool,
}
impl Sheet for Shown<'_> {
    fn title(&self) -> Cow<'_, str> {
        "Motion".into()
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        let target = preview(
            &self.row.map(target_scope).unwrap_or_default(),
            TARGET_LENGTH,
        );
        Some(format!("{target} · {}", status_label(self.page.reading.as_ref())).into())
    }
    fn scope_length(&self) -> usize {
        SCOPE_LENGTH
    }
    fn write_list(&self, out: &mut String) {
        let page = self.page;
        if self.pending {
            write_row(out, "Working…", "", ROW_LENGTHS);
            return;
        }
        match page.view {
            View::Rows => {
                let mode = match page.mode() {
                    Mode::Automatic => "Automatic",
                    Mode::Custom => "Custom",
                    Mode::Off => "Off",
                };
                let calibrated = if page.calibrated(self.row) {
                    "Calibrated"
                } else {
                    "Not calibrated"
                };
                write_row(out, "Motion mode", mode, ROW_LENGTHS);
                write_row(out, "Test motion", "", ROW_LENGTHS);
                write_row(out, "Calibrate", calibrated, ROW_LENGTHS);
                write_row(out, "Back", "", ROW_LENGTHS);
            }
            View::Calibration => {
                let progress = page.calibration.as_ref().map_or(0., Calibration::progress);
                out.push_str("<h2>Place the controller on a flat surface</h2><p class=\"mapping-prompt\">Keep it still.</p><p class=\"mapping-listening\">");
                push_escaped(
                    out,
                    &format!("{}%", (f64::from(progress) * 100.).round_ties_even()),
                );
                out.push_str("</p>");
                write_row(out, "Cancel calibration", "", ROW_LENGTHS);
            }
            View::Test => {
                page.write_test(out, self.row);
                write_row(out, "Back", "", ROW_LENGTHS);
            }
        }
    }
    fn help(&self) -> Cow<'_, str> {
        if let Some(error) = &self.page.error {
            return error.as_str().into();
        }
        match self.page.view {
            View::Calibration => "Moving it restarts calibration.".into(),
            View::Test => "".into(),
            View::Rows if self.page.mode() == Mode::Custom => {
                "Set to Automatic to use this controller's gyro.".into()
            }
            View::Rows => "".into(),
        }
    }
    fn help_length(&self) -> usize {
        HELP_LENGTH
    }
    fn focus(&self) -> usize {
        if self.pending { 0 } else { self.page.focus }
    }
}
