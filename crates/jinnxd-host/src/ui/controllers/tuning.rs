//! Controller tuning groups and their bounded fields, shown as "‹ value ›"
//! rows. Left / Right step the focused value and write the setup immediately.
//! Field paths address values inside the setup body.
use super::{
    super::{
        focus::{Ends, step},
        input::Action,
        storage::{Sheet, write_row},
    },
    Step,
    sheet::target_scope,
};
use crate::{
    frontend::services::{ControllersOperation, MappingTarget},
    native_input::ControllerRow,
};
use serde_json::{Value, json};
use std::borrow::Cow;

const ROW_LENGTHS: (usize, usize) = (45, 40);
const SCOPE_LENGTH: usize = 70;
const HELP_LENGTH: usize = 190;

/// How a number shows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    /// A fraction, shown in percent.
    Fraction,
    /// A whole percentage.
    Percent,
    Times,
    Plain,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Number {
        fallback: f64,
        minimum: f64,
        maximum: f64,
        step: f64,
        unit: Unit,
        whole: bool,
    },
    Toggle,
    /// The light mode, from the `led` object's three switches.
    Lights,
    /// A channel of `led.led_color`, by its bit shift.
    Channel(u32),
}
impl Kind {
    fn options(self) -> Option<&'static [(&'static str, &'static str)]> {
        match self {
            Kind::Toggle => Some(&[("false", "Off"), ("true", "On")]),
            Kind::Lights => Some(&[
                ("unchanged", "Default"),
                ("color", "Custom color"),
                ("off", "Off"),
                ("rainbow", "Rainbow"),
            ]),
            Kind::Number { .. } | Kind::Channel(_) => None,
        }
    }
    /// The range, the step and whether the value is a whole number.
    fn bounds(self) -> Option<(f64, f64, f64, bool)> {
        match self {
            Kind::Number {
                minimum,
                maximum,
                step,
                whole,
                ..
            } => Some((minimum, maximum, step, whole)),
            Kind::Channel(_) => Some((0., 255., 1., true)),
            Kind::Toggle | Kind::Lights => None,
        }
    }
}

#[derive(Debug, PartialEq)]
struct Spec {
    key: &'static str,
    group: &'static str,
    label: &'static str,
    kind: Kind,
    help: &'static str,
}
const fn number(
    key: &'static str,
    group: &'static str,
    label: &'static str,
    (fallback, minimum, maximum, step): (f64, f64, f64, f64),
    unit: Unit,
    help: &'static str,
) -> Spec {
    let whole = matches!(unit, Unit::Percent);
    Spec {
        key,
        group,
        label,
        kind: Kind::Number {
            fallback,
            minimum,
            maximum,
            step,
            unit,
            whole,
        },
        help,
    }
}
const fn toggle(key: &'static str, group: &'static str, label: &'static str) -> Spec {
    Spec {
        key,
        group,
        label,
        kind: Kind::Toggle,
        help: "",
    }
}
const fn gyro_inversion(key: &'static str, label: &'static str, help: &'static str) -> Spec {
    Spec {
        help,
        ..toggle(key, "Gyro", label)
    }
}
const fn channel(key: &'static str, label: &'static str, shift: u32) -> Spec {
    Spec {
        key,
        group: "Lights",
        label,
        kind: Kind::Channel(shift),
        help: "Used by Custom color.",
    }
}
const DEADZONE_HELP: &str = "Ignore small stick movements. Raise if the stick drifts.";
const RANGE_HELP: &str = "Stick sensitivity.";
const STICK_DEADZONE: (f64, f64, f64, f64) = (0.1, 0., 1., 0.01);
const STICK_RANGE: (f64, f64, f64, f64) = (1., 0., 2., 0.05);
const MOTOR: (f64, f64, f64, f64) = (1., 0., 10., 0.1);
/// The fields in order; their groups in order of first appearance.
const FIELDS: [Spec; 24] = [
    number(
        "deadzone_left",
        "Left stick",
        "Deadzone",
        STICK_DEADZONE,
        Unit::Fraction,
        DEADZONE_HELP,
    ),
    number(
        "range_left",
        "Left stick",
        "Range",
        STICK_RANGE,
        Unit::Fraction,
        RANGE_HELP,
    ),
    toggle(
        "left_joycon_stick.invert_stick_x",
        "Left stick",
        "Invert horizontal",
    ),
    toggle(
        "left_joycon_stick.invert_stick_y",
        "Left stick",
        "Invert vertical",
    ),
    toggle(
        "left_joycon_stick.rotate90_cw",
        "Left stick",
        "Rotate clockwise",
    ),
    number(
        "deadzone_right",
        "Right stick",
        "Deadzone",
        STICK_DEADZONE,
        Unit::Fraction,
        DEADZONE_HELP,
    ),
    number(
        "range_right",
        "Right stick",
        "Range",
        STICK_RANGE,
        Unit::Fraction,
        RANGE_HELP,
    ),
    toggle(
        "right_joycon_stick.invert_stick_x",
        "Right stick",
        "Invert horizontal",
    ),
    toggle(
        "right_joycon_stick.invert_stick_y",
        "Right stick",
        "Invert vertical",
    ),
    toggle(
        "right_joycon_stick.rotate90_cw",
        "Right stick",
        "Rotate clockwise",
    ),
    number(
        "trigger_threshold",
        "Triggers",
        "Activation threshold",
        (0.5, 0., 1., 0.05),
        Unit::Fraction,
        "How far to press an analog trigger before it counts as a button.",
    ),
    toggle("rumble.enable_rumble", "Vibration", "Vibration"),
    number(
        "rumble.strong_rumble",
        "Vibration",
        "Strong motor",
        MOTOR,
        Unit::Times,
        "",
    ),
    number(
        "rumble.weak_rumble",
        "Vibration",
        "Weak motor",
        MOTOR,
        Unit::Times,
        "",
    ),
    toggle("rumble.use_hd_rumble", "Vibration", "HD rumble"),
    Spec {
        key: "led.mode",
        group: "Lights",
        label: "Light mode",
        kind: Kind::Lights,
        help: "For controllers with lights.",
    },
    channel("led.red", "Red", 16),
    channel("led.green", "Green", 8),
    channel("led.blue", "Blue", 0),
    number(
        "motion.sensitivity",
        "Gyro",
        "Sensitivity",
        (100., 0., 200., 5.),
        Unit::Percent,
        "Gyro sensitivity.",
    ),
    number(
        "motion.gyro_deadzone",
        "Gyro",
        "Deadzone",
        (1., 0., 100., 0.1),
        Unit::Plain,
        "Ignore small gyro movement.",
    ),
    gyro_inversion(
        "motion.invert_gyro_pitch",
        "Invert pitch (Turn X)",
        "Reverses tilting up and down.",
    ),
    gyro_inversion(
        "motion.invert_gyro_yaw",
        "Invert yaw (Turn Y)",
        "Reverses turning left and right with the controller held flat.",
    ),
    gyro_inversion(
        "motion.invert_gyro_roll",
        "Invert roll (Turn Z)",
        "Reverses rolling sideways, or turning left and right with a handheld held upright.",
    ),
];

/// A field of a setup with its value as text.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Field {
    spec: &'static Spec,
    pub(super) value: String,
}
impl Field {
    pub(super) fn key(&self) -> &'static str {
        self.spec.key
    }
    /// Formats the value between adjustment arrows.
    fn display(&self) -> String {
        let number = self.value.parse::<f64>().ok();
        let value = match (self.spec.kind, number) {
            (kind, _) if kind.options().is_some() => kind
                .options()
                .into_iter()
                .flatten()
                .find(|(value, _)| *value == self.value)
                .map_or(self.value.clone(), |(_, label)| (*label).to_owned()),
            (
                Kind::Number {
                    unit: Unit::Fraction,
                    ..
                },
                Some(number),
            ) => {
                format!("{}%", (number * 100.).round_ties_even())
            }
            (
                Kind::Number {
                    unit: Unit::Percent,
                    ..
                },
                Some(number),
            ) => format!("{}%", number.round()),
            (
                Kind::Number {
                    unit: Unit::Times, ..
                },
                Some(_),
            ) => format!("{}×", self.value),
            _ => self.value.clone(),
        };
        format!("‹  {value}  ›")
    }
    /// The value one step or option away in `direction`, kept in range.
    fn stepped(&self, direction: f64) -> Option<String> {
        if let Some(options) = self.spec.kind.options() {
            let index = options.iter().position(|(value, _)| *value == self.value);
            let next = index.map_or(0, |index| index as isize + direction as isize);
            let next = next.clamp(0, options.len() as isize - 1) as usize;
            return Some(options[next].0.to_owned());
        }
        let (minimum, maximum, step, _) = self.spec.kind.bounds()?;
        let current = self
            .value
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())?;
        Some(number_text(
            round3(current + direction * step).clamp(minimum, maximum),
        ))
    }
}

/// The tuning fields of a gamepad's setup body; the keyboard has none.
pub(super) fn read(body: &Value) -> Vec<Field> {
    if !matches!(
        body["backend"].as_str(),
        Some("GamepadSDL3" | "GamepadSDL2")
    ) {
        return Vec::new();
    }
    let led = &body["led"];
    let color = led["led_color"].as_u64().unwrap_or(0);
    FIELDS
        .iter()
        .map(|spec| {
            let value = match spec.kind {
                Kind::Number { fallback, .. } => number_text(
                    lookup(body, spec.key)
                        .and_then(Value::as_f64)
                        .unwrap_or(fallback),
                ),
                Kind::Toggle => lookup(body, spec.key)
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    .to_string(),
                Kind::Lights => {
                    let on = |switch: &str| led[switch].as_bool() == Some(true);
                    if on("turn_off_led") {
                        "off"
                    } else if on("use_rainbow") {
                        "rainbow"
                    } else if on("enable_led") {
                        "color"
                    } else {
                        "unchanged"
                    }
                    .to_owned()
                }
                Kind::Channel(shift) => ((color >> shift) & 255).to_string(),
            };
            Field { spec, value }
        })
        .collect()
}

/// Sets the field `key` of `body` to `value` once it is checked, adding a
/// missing section. A controller's setup always has its rumble section.
pub(super) fn edit(body: &mut Value, key: &str, value: &str) -> Result<(), &'static str> {
    let field = read(body)
        .into_iter()
        .find(|field| field.key() == key)
        .ok_or("Needs a gamepad.")?;
    let kind = field.spec.kind;
    let mut number = 0.;
    if let Some(options) = kind.options() {
        if !options.iter().any(|(option, _)| *option == value) {
            return Err("Choose one of the available values.");
        }
    } else if let Some((minimum, maximum, _, whole)) = kind.bounds() {
        number = value
            .parse::<f64>()
            .ok()
            .filter(|number| {
                number.is_finite()
                    && (minimum..=maximum).contains(number)
                    && (!whole || number.fract() == 0.)
            })
            .ok_or("Choose a value inside this setting's range.")?;
    }
    let (section, last) = key
        .split_once('.')
        .map_or((None, key), |(section, last)| (Some(section), last));
    let target = match section {
        None => body,
        Some(section) => {
            if !body[section].is_object() {
                body[section] = match section {
                    "motion" => {
                        json!({"motion_backend": "GamepadDriver", "enable_motion": false, "sensitivity": 100, "gyro_deadzone": 1})
                    }
                    _ => json!({}),
                };
            }
            &mut body[section]
        }
    };
    match kind {
        Kind::Lights => {
            target["enable_led"] = json!(value == "color");
            target["turn_off_led"] = json!(value == "off");
            target["use_rainbow"] = json!(value == "rainbow");
        }
        Kind::Channel(shift) => {
            let color = target["led_color"].as_u64().unwrap_or(0);
            target["led_color"] = json!((color & !(255 << shift)) | ((number as u64) << shift));
        }
        Kind::Toggle => target[last] = json!(value == "true"),
        Kind::Number { whole: true, .. } => target[last] = json!(number as i64),
        Kind::Number { .. } => target[last] = json!(number),
    }
    Ok(())
}

fn lookup<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    key.split('.').try_fold(body, |node, part| node.get(part))
}
/// Rounds to three decimals, with ties to even.
fn round3(value: f64) -> f64 {
    (value * 1000.).round_ties_even() / 1000.
}
/// Formats a number with up to three fractional digits and no trailing zeroes.
fn number_text(value: f64) -> String {
    let text = format!("{:.3}", (value * 1000.).round() / 1000.);
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".into()
    } else {
        text.into()
    }
}

/// The page: the groups, or one group's fields.
pub(super) struct TuningPage {
    identity: String,
    /// The setup as read or last written; `None` until it is read.
    document: Option<Value>,
    /// The setup written by the outstanding request.
    written: Option<Value>,
    /// The open group.
    group: Option<&'static str>,
    /// The groups view's focus to return to.
    group_focus: usize,
    focus: usize,
    error: Option<String>,
}
impl TuningPage {
    /// The page of the setup `identity`, waiting for it (the request to send).
    pub(super) fn open(identity: String) -> (Self, ControllersOperation) {
        let read = ControllersOperation::Read(MappingTarget::Setup(identity.clone()));
        let page = Self {
            identity,
            document: None,
            written: None,
            group: None,
            group_focus: 0,
            focus: 0,
            error: None,
        };
        (page, read)
    }
    fn fields(&self) -> Vec<Field> {
        self.document.as_ref().map(read).unwrap_or_default()
    }
    fn groups(&self) -> Vec<&'static str> {
        let mut groups: Vec<&'static str> = Vec::new();
        for field in self.fields() {
            if !groups.contains(&field.spec.group) {
                groups.push(field.spec.group);
            }
        }
        groups
    }
    fn group_fields(&self) -> Vec<Field> {
        let mut fields = self.fields();
        fields.retain(|field| Some(field.spec.group) == self.group);
        fields
    }
    fn count(&self) -> usize {
        match self.group {
            None => self.groups().len() + 1,
            Some(_) => self.group_fields().len() + 1,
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
        self.focus = self.focus.min(self.count() - 1);
    }
    pub(super) fn act(&mut self, action: Action) -> Step {
        if action == Action::Back {
            self.error = None;
            return match self.group.take() {
                Some(_) => {
                    self.focus = self.group_focus;
                    Step::Stay
                }
                None => Step::Close,
            };
        }
        let count = self.count();
        match action {
            Action::Up => self.focus = step(self.focus, count, -1, Ends::Wrap),
            Action::Down => self.focus = step(self.focus, count, 1, Ends::Wrap),
            _ => {}
        }
        let Some(_) = self.group else {
            if !matches!(action, Action::Accept | Action::Right) {
                return Step::Stay;
            }
            let groups = self.groups();
            let Some(&group) = groups.get(self.focus) else {
                return self.act(Action::Back);
            };
            self.group_focus = self.focus;
            self.group = Some(group);
            self.focus = 0;
            return Step::Stay;
        };
        let fields = self.group_fields();
        let Some(field) = fields.get(self.focus) else {
            return if action == Action::Accept {
                self.act(Action::Back)
            } else {
                Step::Stay
            };
        };
        let direction = match action {
            Action::Left => -1.,
            Action::Right | Action::Accept => 1.,
            _ => return Step::Stay,
        };
        match field.stepped(direction) {
            Some(value) if value != field.value => self.write(field.key(), &value),
            _ => Step::Stay,
        }
    }
    fn write(&mut self, key: &str, value: &str) -> Step {
        let Some(mut document) = self.document.clone() else {
            return Step::Stay;
        };
        if let Err(error) = edit(&mut document, key, value) {
            self.error = Some(error.into());
            return Step::Stay;
        }
        self.error = None;
        self.written = Some(document.clone());
        Step::Send(ControllersOperation::Write {
            target: MappingTarget::Setup(self.identity.clone()),
            value: document,
        })
    }
}

/// The page with its controller, as it shows.
pub(super) struct Shown<'a> {
    pub(super) page: &'a TuningPage,
    pub(super) row: Option<&'a ControllerRow>,
    pub(super) pending: bool,
}
impl Sheet for Shown<'_> {
    fn title(&self) -> Cow<'_, str> {
        self.page.group.unwrap_or("Sticks & vibration").into()
    }
    fn scope(&self) -> Option<Cow<'_, str>> {
        Some(self.row.map(target_scope).unwrap_or_default().into())
    }
    fn scope_length(&self) -> usize {
        SCOPE_LENGTH
    }
    fn write_list(&self, out: &mut String) {
        if self.pending {
            write_row(out, "Working…", "", ROW_LENGTHS);
            return;
        }
        match self.page.group {
            None => {
                for group in self.page.groups() {
                    write_row(out, group, "", ROW_LENGTHS);
                }
            }
            Some(_) => {
                for field in self.page.group_fields() {
                    write_row(out, field.spec.label, &field.display(), ROW_LENGTHS);
                }
            }
        }
        write_row(out, "Back", "", ROW_LENGTHS);
    }
    fn help(&self) -> Cow<'_, str> {
        if let Some(error) = &self.page.error {
            return error.as_str().into();
        }
        match self.page.group {
            None if self.page.groups().is_empty() => "Needs a gamepad.".into(),
            None => "".into(),
            Some(_) => self
                .page
                .group_fields()
                .get(self.page.focus)
                .map_or("", |field| field.spec.help)
                .into(),
        }
    }
    fn help_length(&self) -> usize {
        HELP_LENGTH
    }
    fn focus(&self) -> usize {
        if self.pending { 0 } else { self.page.focus }
    }
}
