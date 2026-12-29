//! Input samples shared by native input delivery and guest HID owners.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyboardSample {
    pub modifiers: u64,
    pub keys: [u64; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseSample {
    pub position: [i32; 2],
    pub wheel: [i32; 2],
    pub buttons: u32,
    pub connected: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TouchPoint {
    pub position: [u32; 2],
    pub diameter: [u32; 2],
    pub angle: u32,
    pub attributes: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControllerSample {
    /// Source PlayerIndex: players 1..8 are 0..7, handheld is 8.
    pub player: u32,
    pub buttons: u64,
    pub left_stick: [i32; 2],
    pub right_stick: [i32; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionSample {
    pub player: u32,
    pub acceleration: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub rotation: [f32; 3],
    pub orientation: [f32; 9],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ControllerStyle {
    None = 0,
    Pro = 1,
    Handheld = 2,
    JoyPair = 4,
    JoyLeft = 8,
    JoyRight = 16,
    Invalid = 32,
    Pokeball = 64,
    SystemExternal = 1 << 29,
    System = 1 << 30,
    Other(u32),
}
impl ControllerStyle {
    pub const fn from_bits(value: u32) -> Self {
        match value {
            0 => Self::None,
            1 => Self::Pro,
            2 => Self::Handheld,
            4 => Self::JoyPair,
            8 => Self::JoyLeft,
            16 => Self::JoyRight,
            32 => Self::Invalid,
            64 => Self::Pokeball,
            0x20000000 => Self::SystemExternal,
            0x40000000 => Self::System,
            other => Self::Other(other),
        }
    }
    pub const fn bits(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Pro => 1,
            Self::Handheld => 2,
            Self::JoyPair => 4,
            Self::JoyLeft => 8,
            Self::JoyRight => 16,
            Self::Invalid => 32,
            Self::Pokeball => 64,
            Self::SystemExternal => 1 << 29,
            Self::System => 1 << 30,
            Self::Other(bits) => bits,
        }
    }
}

/// The input player of the handheld place, after Players 1 to 8.
pub const HANDHELD_PLAYER: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerAssignment {
    pub player: u32,
    pub style: ControllerStyle,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vibration {
    pub amplitude_low: f32,
    pub frequency_low: f32,
    pub amplitude_high: f32,
    pub frequency_high: f32,
}
impl Vibration {
    /// A motor at rest, at the console's default frequencies.
    pub const NEUTRAL: Self = Self {
        amplitude_low: 0.0,
        frequency_low: 160.0,
        amplitude_high: 0.0,
        frequency_high: 320.0,
    };
}

/// Called synchronously by native sampling; implementations must not wait for
/// guest execution or retain these borrowed sample slices.
pub trait InputSink: Send + Sync {
    fn configure(
        &self,
        assignments: &[ControllerAssignment],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
    fn joy_hold(&self) -> u64;
    /// Whether the game accepts a controller at the handheld place: the
    /// Handheld player and the Handheld style are both among those it supports.
    fn accepts_handheld(&self) -> bool;
    /// What the left and right motors of `player` play now.
    fn vibration(&self, player: u32) -> [Vibration; 2];
    fn sample(
        &self,
        keyboard: Option<KeyboardSample>,
        mouse: MouseSample,
        touch_updates: &[&[TouchPoint]],
        controllers: &[ControllerSample],
        motion: &[MotionSample],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
}
