use super::{
    ControllerInfo, InputError,
    keyboard::{self, KEY_NAMES, physical_key},
};
use crate::input::Scancode;
use jinnxd_common::input::ControllerStyle;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// How far a trigger is pressed, of full scale, before it counts as a button
/// unless a profile sets its own.
pub(super) const TRIGGER_THRESHOLD: f32 = 0.5;
pub(super) const PAD_NAMES: [&str; 28] = [
    "Unbound",
    "A",
    "B",
    "X",
    "Y",
    "LeftStick",
    "RightStick",
    "LeftShoulder",
    "RightShoulder",
    "LeftTrigger",
    "RightTrigger",
    "DpadUp",
    "DpadDown",
    "DpadLeft",
    "DpadRight",
    "Minus",
    "Plus",
    "Guide",
    "Misc1",
    "Paddle1",
    "Paddle2",
    "Paddle3",
    "Paddle4",
    "Touchpad",
    "SingleLeftTrigger0",
    "SingleRightTrigger0",
    "SingleLeftTrigger1",
    "SingleRightTrigger1",
];
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Binding {
    None,
    Key(Scancode),
    Pad(u8),
}
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stick {
    pub directions: [Binding; 4],
    pub source: usize,
    pub invert: [bool; 2],
    pub rotate: bool,
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub(super) struct MotionConfig {
    #[serde(
        default = "invalid_motion_backend",
        deserialize_with = "motion_backend"
    )]
    pub motion_backend: String,
    #[serde(skip)]
    pub cemu_config: bool,
    pub sensitivity: i32,
    pub gyro_deadzone: f32,
    /// Reverses tilting up and down, the turn around the controller's X axis.
    pub invert_gyro_pitch: bool,
    /// Reverses turning left and right, around the controller's Y axis.
    pub invert_gyro_yaw: bool,
    /// Reverses rolling sideways, around the controller's Z axis.
    pub invert_gyro_roll: bool,
    pub enable_motion: bool,
    pub slot: i32,
    pub alt_slot: i32,
    pub mirror_input: bool,
    pub dsu_server_host: String,
    pub dsu_server_port: u16,
    /// The motion identity of the controller the biases were measured on;
    /// they apply only while that controller plays.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_device_id: Option<String>,
    /// The gyroscope's resting reading in °/s, left (or only) side then the
    /// right side of a Joy-Con pair, as saved by the frontend's calibration.
    #[serde(flatten)]
    pub gyro_bias: GyroBias,
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub(super) struct GyroBias {
    #[serde(skip_serializing_if = "is_zero")]
    pub gyro_bias_x: f32,
    #[serde(skip_serializing_if = "is_zero")]
    pub gyro_bias_y: f32,
    #[serde(skip_serializing_if = "is_zero")]
    pub gyro_bias_z: f32,
    #[serde(skip_serializing_if = "is_zero")]
    pub right_gyro_bias_x: f32,
    #[serde(skip_serializing_if = "is_zero")]
    pub right_gyro_bias_y: f32,
    #[serde(skip_serializing_if = "is_zero")]
    pub right_gyro_bias_z: f32,
}
impl GyroBias {
    /// The bias of one side: the right side of a Joy-Con pair, else the left.
    pub(super) fn side(&self, right: bool) -> [f32; 3] {
        if right {
            [
                self.right_gyro_bias_x,
                self.right_gyro_bias_y,
                self.right_gyro_bias_z,
            ]
        } else {
            [self.gyro_bias_x, self.gyro_bias_y, self.gyro_bias_z]
        }
    }
}
fn is_zero(value: &f32) -> bool {
    *value == 0.
}
/// A controller's vibration. A new controller gets the default, and a saved
/// setup gets it for a section or field it lacks.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub(super) struct RumbleConfig {
    pub strong_rumble: f32,
    pub weak_rumble: f32,
    pub enable_rumble: bool,
    #[serde(rename = "use_hd_rumble")]
    pub hd: bool,
}
impl Default for RumbleConfig {
    fn default() -> Self {
        Self {
            strong_rumble: 1.,
            weak_rumble: 1.,
            enable_rumble: true,
            hd: false,
        }
    }
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub(super) struct LedConfig {
    pub enable_led: bool,
    pub turn_off_led: bool,
    pub use_rainbow: bool,
    pub led_color: u32,
}
/// Primary startup choice, before resolving a native device and loading its profile.
#[derive(Clone, Debug, Default)]
pub struct PrimaryInputSelection {
    pub player: u32,
    pub id: Option<String>,
    pub profile_name: Option<String>,
}
/// Loaded profiles become native bindings once, rather than parsing
/// strings or rebuilding configuration objects on every sampling tick.
#[derive(Clone, Debug, PartialEq)]
pub struct InputProfile {
    pub id: String,
    pub name: String,
    pub player: u32,
    pub style: ControllerStyle,
    pub dynamic: bool,
    pub(super) keyboard: bool,
    pub(super) buttons: [Binding; 20],
    pub(super) sticks: [Stick; 2],
    pub(super) deadzone: [f32; 2],
    pub(super) range: [f32; 2],
    pub(super) trigger: f32,
    pub(super) motion: Option<MotionConfig>,
    pub(super) rumble: Option<RumbleConfig>,
    pub(super) led: Option<LedConfig>,
}
impl InputProfile {
    /// A keyboard's profile, rather than a controller's.
    pub fn keyboard(&self) -> bool {
        self.keyboard
    }
    /// Stable editable representation used by profile files and the controller panel.
    pub fn to_value(&self) -> Value {
        let binding = |binding: Binding| -> String {
            match binding {
                Binding::None => "Unbound".into(),
                Binding::Key(key) => super::hotkey_name(key).unwrap_or("Unbound").into(),
                Binding::Pad(index) => PAD_NAMES[index as usize].into(),
            }
        };
        let stick = |s: &Stick, button: Binding| {
            serde_json::json!({
                "stick_up":binding(s.directions[0]), "stick_down":binding(s.directions[1]),
                "stick_left":binding(s.directions[2]), "stick_right":binding(s.directions[3]),
                "stick_button":binding(button), "joystick":(["Unbound","Left","Right"][s.source]),
                "invert_stick_x":s.invert[0],"invert_stick_y":s.invert[1],"rotate90_cw":s.rotate,
            })
        };
        let b = &self.buttons;
        serde_json::json!({
            "backend":if self.keyboard {"WindowKeyboard"} else {"GamepadSDL3"},
            "id":self.id,"name":self.name,"player_index":self.player,"controller_type":self.style.bits(),
            "enable_dynamic_gamepad_swap":self.dynamic,
            "left_joycon":{"button_l":binding(b[6]),"button_zl":binding(b[8]),"button_minus":binding(b[11]),
                "dpad_left":binding(b[12]),"dpad_up":binding(b[13]),"dpad_right":binding(b[14]),"dpad_down":binding(b[15]),"button_sl":binding(b[16]),"button_sr":binding(b[17])},
            "right_joycon":{"button_a":binding(b[0]),"button_b":binding(b[1]),"button_x":binding(b[2]),"button_y":binding(b[3]),
                "button_r":binding(b[7]),"button_zr":binding(b[9]),"button_plus":binding(b[10]),"button_sl":binding(b[18]),"button_sr":binding(b[19])},
            "left_joycon_stick":stick(&self.sticks[0],b[4]),"right_joycon_stick":stick(&self.sticks[1],b[5]),
            "deadzone_left":self.deadzone[0],"deadzone_right":self.deadzone[1],"range_left":self.range[0],"range_right":self.range[1],"trigger_threshold":self.trigger,
            "motion":self.motion,"rumble":self.rumble,"led":self.led,
        })
    }
    pub fn from_json(json: &str) -> Result<Self, InputError> {
        Self::from_value(serde_json::from_str(json)?)
    }
    pub(super) fn from_value(value: Value) -> Result<Self, InputError> {
        let keyboard = match discriminator(
            &value,
            "backend",
            &["Invalid", "WindowKeyboard", "GamepadSDL2", "GamepadSDL3"],
        ) {
            Some(1) => true,
            Some(2 | 3) => false,
            _ => return Err(InputError::UnsupportedBackend("input")),
        };
        if let Some(backend) = value.get("backend") {
            let decoded = if backend.is_null() {
                Err(InputError::Invalid("invalid root input backend"))
            } else {
                enum_value(
                    backend,
                    &["Invalid", "WindowKeyboard", "GamepadSDL2", "GamepadSDL3"],
                    "invalid root input backend",
                )
            };
            decoded.map_err(|error| {
                InputError::Json(<serde_json::Error as serde::de::Error>::custom(error))
            })?;
        }
        let player = player_index(&value["player_index"])?;
        let raw_style = if let Some(value) = value["controller_type"].as_i64() {
            i32::try_from(value).map_err(|_| InputError::Invalid("invalid controller style"))?
                as u32
        } else {
            let mut bits = 0;
            for name in value["controller_type"]
                .as_str()
                .unwrap_or("None")
                .split(',')
                .map(str::trim)
            {
                bits |= match name {
                    "None" => 0,
                    "ProController" => 1,
                    "Handheld" => 2,
                    "JoyconPair" => 4,
                    "JoyconLeft" => 8,
                    "JoyconRight" => 16,
                    "Invalid" => 32,
                    "Pokeball" => 64,
                    "SystemExternal" => 1 << 29,
                    "System" => 1 << 30,
                    other => other
                        .parse::<i32>()
                        .map_err(|_| InputError::Invalid("unknown controller style"))?
                        as u32,
                };
            }
            bits
        };
        let style = ControllerStyle::from_bits(raw_style);
        let binding = |value: &Value| -> Result<Binding, InputError> {
            if keyboard {
                let index = enum_value(value, KEY_NAMES, "unknown keyboard binding")?;
                let name = KEY_NAMES
                    .get(index as usize)
                    .ok_or(InputError::Invalid("unknown keyboard binding"))?;
                match physical_key(name) {
                    Some(key) => Ok(Binding::Key(key)),
                    None if keyboard::unbound_key(name) => Ok(Binding::None),
                    None => Err(InputError::Invalid("unknown keyboard binding")),
                }
            } else {
                let alias = match value.as_str() {
                    Some(name) if name.trim().eq_ignore_ascii_case("Back") => {
                        Value::String("Minus".into())
                    }
                    Some(name) if name.trim().eq_ignore_ascii_case("Start") => {
                        Value::String("Plus".into())
                    }
                    _ => value.clone(),
                };
                let index = enum_value(&alias, &PAD_NAMES, "unknown controller binding")?;
                if !(0..PAD_NAMES.len() as i32).contains(&index) {
                    return Err(InputError::Invalid("unknown controller binding"));
                }
                Ok(if index == 0 {
                    Binding::None
                } else {
                    Binding::Pad(index as u8)
                })
            }
        };
        let left = &value["left_joycon"];
        let right = &value["right_joycon"];
        let ls = &value["left_joycon_stick"];
        let rs = &value["right_joycon_stick"];
        let fields = [
            &right["button_a"],
            &right["button_b"],
            &right["button_x"],
            &right["button_y"],
            &ls["stick_button"],
            &rs["stick_button"],
            &left["button_l"],
            &right["button_r"],
            &left["button_zl"],
            &right["button_zr"],
            &right["button_plus"],
            &left["button_minus"],
            &left["dpad_left"],
            &left["dpad_up"],
            &left["dpad_right"],
            &left["dpad_down"],
            &left["button_sl"],
            &left["button_sr"],
            &right["button_sl"],
            &right["button_sr"],
        ];
        let mut buttons = [Binding::None; 20];
        for (target, field) in buttons.iter_mut().zip(fields) {
            *target = binding(field)?;
        }
        let stick = |v: &Value| -> Result<Stick, InputError> {
            let mut directions = [Binding::None; 4];
            for (direction, field) in
                directions
                    .iter_mut()
                    .zip(["stick_up", "stick_down", "stick_left", "stick_right"])
            {
                *direction = binding(&v[field])?;
            }
            let source = enum_value(
                &v["joystick"],
                &["Unbound", "Left", "Right"],
                "unknown stick binding",
            )?;
            if !(0..3).contains(&source) {
                return Err(InputError::Invalid("unknown stick binding"));
            }
            Ok(Stick {
                directions,
                source: source as usize,
                invert: [flag(v, "invert_stick_x"), flag(v, "invert_stick_y")],
                rotate: flag(v, "rotate90_cw"),
            })
        };
        let optional = |key: &str| value.get(key).filter(|v| !v.is_null()).cloned();
        Ok(Self {
            id: string(&value, "id"),
            name: string(&value, "name"),
            player,
            style,
            dynamic: flag(&value, "enable_dynamic_gamepad_swap"),
            keyboard,
            buttons,
            sticks: [stick(ls)?, stick(rs)?],
            deadzone: [
                round3(number(&value, "deadzone_left")),
                round3(number(&value, "deadzone_right")),
            ],
            range: [number(&value, "range_left"), number(&value, "range_right")],
            trigger: round3(number(&value, "trigger_threshold")),
            motion: optional("motion")
                .map(|value| {
                    let selected = discriminator(
                        &value,
                        "motion_backend",
                        &["Invalid", "GamepadDriver", "CemuHook"],
                    )
                    .ok_or(InputError::UnsupportedBackend("motion"))?;
                    if !matches!(selected, 1 | 2) {
                        return Err(InputError::UnsupportedBackend("motion"));
                    }
                    // The discriminator and root backend property are read separately;
                    // runtime uses both to select motion handling.
                    let mut config: MotionConfig = serde_json::from_value(value)?;
                    config.cemu_config = selected == 2;
                    Ok::<_, InputError>(config)
                })
                .transpose()?,
            rumble: optional("rumble")
                .map(serde_json::from_value)
                .transpose()?
                .or_else(|| (!keyboard).then(RumbleConfig::default)),
            led: optional("led").map(serde_json::from_value).transpose()?,
        })
    }
    pub(super) fn primary(
        selection: &PrimaryInputSelection,
        devices: &[ControllerInfo],
        root: &Path,
    ) -> Result<Option<Self>, InputError> {
        if selection.player >= 9 {
            return Err(InputError::Invalid("invalid input player"));
        }
        let Some(id) = selection
            .id
            .as_deref()
            .or((selection.player == 0).then_some("0"))
        else {
            return Ok(None);
        };
        let keyboard = id == "0";
        let device = if keyboard {
            None
        } else {
            devices.iter().find(|device| device.id == id)
        };
        if !keyboard && device.is_none() {
            return Ok(None);
        }
        let mut profile = match selection.profile_name.as_deref() {
            None | Some("default") => {
                if keyboard {
                    Self::default_keyboard(selection.player, ControllerStyle::JoyPair)
                } else {
                    let device = device.expect("selected controller");
                    let nintendo = device.vendor_id.map_or_else(
                        || device.name.to_ascii_lowercase().contains("nintendo"),
                        |vendor| vendor == 0x057e,
                    );
                    Self::default_controller(
                        id,
                        &device.name,
                        selection.player,
                        ControllerStyle::JoyPair,
                        nintendo,
                    )
                }
            }
            Some(name) => {
                let path = root
                    .join(if keyboard { "keyboard" } else { "controller" })
                    .join(format!("{name}.json"));
                let json = match std::fs::read_to_string(path) {
                    Ok(json) => json,
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::InvalidData
                        ) =>
                    {
                        return Ok(None);
                    }
                    Err(error) => return Err(error.into()),
                };
                match Self::from_json(&json) {
                    Ok(profile) => profile,
                    Err(error @ InputError::UnsupportedBackend(_)) => return Err(error),
                    Err(_) => return Ok(None),
                }
            }
        };
        profile.id = id.into();
        profile.player = selection.player;
        if !profile.keyboard && profile.range.iter().all(|range| *range <= 0.) {
            profile.range = [1.; 2];
        }
        Ok(Some(profile))
    }
    pub fn default_keyboard(player: u32, style: ControllerStyle) -> Self {
        let json = serde_json::json!({"backend":"WindowKeyboard","id":"0","name":"Keyboard","player_index":player,
            "left_joycon":{"dpad_up":"Up","dpad_down":"Down","dpad_left":"Left","dpad_right":"Right","button_minus":"Minus","button_l":"E","button_zl":"Q"},
            "right_joycon":{"button_a":"Z","button_b":"X","button_x":"C","button_y":"V","button_plus":"Plus","button_r":"U","button_zr":"O"},
            "left_joycon_stick":{"stick_up":"W","stick_down":"S","stick_left":"A","stick_right":"D","stick_button":"F"},
            "right_joycon_stick":{"stick_up":"I","stick_down":"K","stick_left":"J","stick_right":"L","stick_button":"H"}});
        let mut profile = Self::from_value(json).unwrap();
        profile.style = style;
        profile
    }
    pub(super) fn default_controller(
        id: &str,
        name: &str,
        player: u32,
        style: ControllerStyle,
        nintendo: bool,
    ) -> Self {
        let json = serde_json::json!({"backend":"GamepadSDL3","id":id,"name":name,"player_index":player,
            "deadzone_left":0.1,"deadzone_right":0.1,"range_left":1.,"range_right":1.,"trigger_threshold":TRIGGER_THRESHOLD,
            "left_joycon":{"dpad_up":"DpadUp","dpad_down":"DpadDown","dpad_left":"DpadLeft","dpad_right":"DpadRight","button_minus":"Minus","button_l":"LeftShoulder","button_zl":"LeftTrigger","button_sl":"SingleLeftTrigger0","button_sr":"SingleRightTrigger0"},
            "right_joycon":{"button_a":if nintendo {"A"}else{"B"},"button_b":if nintendo {"B"}else{"A"},"button_x":if nintendo {"X"}else{"Y"},"button_y":if nintendo {"Y"}else{"X"},"button_plus":"Plus","button_r":"RightShoulder","button_zr":"RightTrigger","button_sl":"SingleLeftTrigger1","button_sr":"SingleRightTrigger1"},
            "left_joycon_stick":{"joystick":"Left","stick_button":"LeftStick"},"right_joycon_stick":{"joystick":"Right","stick_button":"RightStick"},
            "motion":{"motion_backend":"GamepadDriver","enable_motion":true,"sensitivity":100,"gyro_deadzone":1.}});
        let mut profile = Self::from_value(json).unwrap();
        profile.style = style;
        profile
    }
    pub(super) fn for_device(
        &self,
        device: &AssignedDevice,
        name: &str,
        root: &Path,
    ) -> Result<Self, InputError> {
        let mut result = None;
        if let Some(profile) = device
            .profile_name
            .as_ref()
            .filter(|p| !p.trim().is_empty())
        {
            let path = root
                .join(if device.keyboard() {
                    "keyboard"
                } else {
                    "controller"
                })
                .join(format!("{profile}.json"));
            match std::fs::read_to_string(path) {
                Ok(json) => {
                    result = Self::from_json(&json)
                        .ok()
                        .filter(|p| p.keyboard == device.keyboard())
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        let mut result = result.unwrap_or_else(|| {
            if self.keyboard == device.keyboard() {
                self.clone()
            } else if device.keyboard() {
                Self::default_keyboard(self.player, self.style)
            } else {
                Self::default_controller(
                    &device.id,
                    name,
                    self.player,
                    self.style,
                    name.contains("Nintendo"),
                )
            }
        });
        result.id = device.id.clone();
        result.name = name.into();
        result.player = self.player;
        result.dynamic = true;
        Ok(result)
    }
}
fn string(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or("").into()
}
fn number(v: &Value, key: &str) -> f32 {
    v[key].as_f64().unwrap_or(0.) as f32
}
fn flag(v: &Value, key: &str) -> bool {
    v[key].as_bool().unwrap_or(false)
}
fn round3(v: f32) -> f32 {
    (v * 1000.).round_ties_even() / 1000.
}
// Scan properties recursively in document order, stopping at the first
// matching string parsed by enum_text, including unsupported numeric values.
fn discriminator(value: &Value, field: &str, names: &[&str]) -> Option<i32> {
    match value {
        Value::Object(fields) => fields.iter().find_map(|(key, value)| {
            if key == field
                && let Some(raw) = value.as_str()
                && let Some(number) = enum_text(raw, names, false)
                && (field != "motion_backend" || (0..=255).contains(&number))
            {
                return Some(number);
            }
            discriminator(value, field, names)
        }),
        Value::Array(values) => values.iter().find_map(|v| discriminator(v, field, names)),
        _ => None,
    }
}
fn enum_text(raw: &str, names: &[&str], insensitive: bool) -> Option<i32> {
    let raw = raw.trim();
    if let Ok(number) = raw.parse() {
        return Some(number);
    }
    raw.split(',').try_fold(0, |bits, part| {
        names
            .iter()
            .position(|name| {
                if insensitive {
                    name.eq_ignore_ascii_case(part.trim())
                } else {
                    *name == part.trim()
                }
            })
            .map(|index| bits | index as i32)
    })
}
fn invalid_motion_backend() -> String {
    "Invalid".into()
}
fn motion_backend<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let value = Value::deserialize(d)?;
    if value.is_null() {
        return Err(serde::de::Error::custom("invalid root motion backend"));
    }
    let number = enum_value(
        &value,
        &["Invalid", "GamepadDriver", "CemuHook"],
        "unknown motion backend",
    )
    .map_err(serde::de::Error::custom)?;
    let number = u8::try_from(number).map_err(serde::de::Error::custom)?;
    Ok(match number {
        0 => "Invalid".into(),
        1 => "GamepadDriver".into(),
        2 => "CemuHook".into(),
        n => n.to_string(),
    })
}
fn enum_value(value: &Value, names: &[&str], error: &'static str) -> Result<i32, InputError> {
    match value {
        Value::Null => Ok(0),
        Value::String(name) => enum_text(name, names, true).ok_or(InputError::Invalid(error)),
        Value::Number(number) => number
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .ok_or(InputError::Invalid(error)),
        _ => Err(InputError::Invalid(error)),
    }
}
/// A profile's or assignment's `player_index`, as a number or its name
/// (`Player1`..`Player8`, `Handheld`): 0 to 8.
fn player_index(v: &Value) -> Result<u32, InputError> {
    let index = enum_value(
        v,
        &[
            "Player1", "Player2", "Player3", "Player4", "Player5", "Player6", "Player7", "Player8",
            "Handheld",
        ],
        "invalid input player",
    )?;
    if (0..9).contains(&index) {
        Ok(index as u32)
    } else {
        Err(InputError::Invalid("invalid input player"))
    }
}
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct AssignedDevice {
    #[serde(rename = "type")]
    #[serde(deserialize_with = "device_kind")]
    pub kind: String,
    pub id: String,
    pub profile_name: Option<String>,
}
impl Default for AssignedDevice {
    fn default() -> Self {
        Self {
            kind: "Keyboard".into(),
            id: String::new(),
            profile_name: None,
        }
    }
}
impl AssignedDevice {
    pub(super) fn keyboard(&self) -> bool {
        self.kind == "Keyboard"
    }
    pub(super) fn controller(&self) -> bool {
        self.kind == "Controller"
    }
}
fn device_kind<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let value = Value::deserialize(d)?;
    let number = enum_value(
        &value,
        &["Keyboard", "Controller"],
        "invalid assigned device",
    )
    .map_err(serde::de::Error::custom)?;
    Ok(match number {
        0 => "Keyboard".into(),
        1 => "Controller".into(),
        n => n.to_string(),
    })
}
#[derive(Clone, Debug)]
pub struct PlayerAssignment {
    pub player: u32,
    pub dynamic: bool,
    pub devices: Vec<AssignedDevice>,
}
impl PlayerAssignment {
    pub fn from_json(json: &str) -> Result<Self, InputError> {
        let value: Value = serde_json::from_str(json)?;
        Ok(Self {
            player: player_index(&value["player_index"])?,
            dynamic: flag(&value, "enable_dynamic_input_swap"),
            devices: serde_json::from_value(value["devices"].clone())?,
        })
    }
    pub(super) fn normalize(mut self, profile: &InputProfile) -> Self {
        let mut devices: Vec<AssignedDevice> = Vec::new();
        for device in self.devices.drain(..).filter(|d| !d.id.trim().is_empty()) {
            if let Some(old) = devices
                .iter_mut()
                .find(|d| d.kind == device.kind && d.id == device.id)
            {
                if device
                    .profile_name
                    .as_ref()
                    .is_some_and(|p| !p.trim().is_empty())
                    || old
                        .profile_name
                        .as_ref()
                        .is_none_or(|p| p.trim().is_empty())
                {
                    old.profile_name = device.profile_name;
                }
            } else {
                devices.push(device);
            }
        }
        if !self.dynamic {
            let index = devices
                .iter()
                .position(|d| {
                    (if profile.keyboard {
                        d.keyboard()
                    } else {
                        d.controller()
                    }) && d.id == profile.id
                })
                .unwrap_or(0);
            if !devices.is_empty() {
                self.devices.push(devices.swap_remove(index));
            } else if !profile.id.trim().is_empty() {
                self.devices.push(AssignedDevice {
                    kind: if profile.keyboard {
                        "Keyboard"
                    } else {
                        "Controller"
                    }
                    .into(),
                    id: profile.id.clone(),
                    profile_name: None,
                });
            }
        } else {
            self.devices = devices;
        }
        self
    }
}
