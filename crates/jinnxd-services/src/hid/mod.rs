//! Guest HID owns the boot shared storage; native input supplies plain samples.
mod npad;
mod ring;
mod server;
mod vibration;
pub use server::HidServer;
mod adjunct;
mod registrations;
pub use registrations::hle_factories;
#[cfg(test)]
mod tests;

use jinnxd_common::input::*;
use jinnxd_kernel::{
    MemoryPages, PreparationError, ReadableEvent, SharedMemory, WritableEvent, event_pair,
};
use ring::Ring;
use std::sync::{Arc, Mutex};

const DEBUG_PAD: Ring = Ring {
    offset: 0,
    size: 0x20,
    sampling_offset: 0,
};
const TOUCH: Ring = Ring {
    offset: 0x400,
    size: 0x290,
    sampling_offset: 0,
};
const MOUSE: Ring = Ring {
    offset: 0x3400,
    size: 0x28,
    sampling_offset: 0,
};
const KEYBOARD: Ring = Ring {
    offset: 0x3800,
    size: 0x30,
    sampling_offset: 0,
};
const DEBUG_MOUSE: Ring = Ring {
    offset: 0x3dc00,
    size: 0x28,
    sampling_offset: 0,
};

#[derive(Debug)]
pub enum HidError {
    Memory(PreparationError),
    Invalid(&'static str),
    Allocation(std::collections::TryReserveError),
}
impl std::fmt::Display for HidError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(e) => e.fmt(f),
            Self::Invalid(e) => f.write_str(e),
            Self::Allocation(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for HidError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Memory(e) => Some(e),
            Self::Invalid(_) => None,
            Self::Allocation(e) => Some(e),
        }
    }
}
impl From<PreparationError> for HidError {
    fn from(e: PreparationError) -> Self {
        Self::Memory(e)
    }
}
impl From<std::collections::TryReserveError> for HidError {
    fn from(e: std::collections::TryReserveError) -> Self {
        Self::Allocation(e)
    }
}

#[derive(Clone, Copy)]
pub enum Device {
    DebugPad,
    Touch,
    Mouse,
    DebugMouse,
    Keyboard,
}

pub(crate) struct DeviceState {
    touch_active: bool,
    mouse_active: bool,
    keyboard_active: bool,
    pub configured: [u32; 9],
    pub styles: [u32; 9],
    pub supported_styles: u32,
    pub supported_players: [bool; 9],
    pub docked: bool,
    pub joy_hold: u64,
    /// Connections minus disconnections, where a
    /// style change counts as a connection.
    active_count: i32,
    /// Last "No matching controllers" warning, repeated at most
    /// every two seconds.
    no_match_notified: Option<std::time::Instant>,
}
pub struct HidState {
    pub(crate) wake: jinnxd_kernel::SchedulerWake,
    pub shared_memory: Arc<SharedMemory>,
    pub infrared_memory: Arc<SharedMemory>,
    pub(crate) state: Mutex<DeviceState>,
    pub(crate) style_events: [(ReadableEvent, WritableEvent); 9],
    vibration: Mutex<vibration::VibrationState>,
}
impl HidState {
    pub fn new(
        wake: &jinnxd_kernel::SchedulerWake,
        shared_memory: Arc<SharedMemory>,
        infrared_memory: Arc<SharedMemory>,
    ) -> Result<Arc<Self>, HidError> {
        shared_memory.update(|pages| -> Result<(), HidError> {
            zero(pages, 0, 0x40000)?;
            for ring in [&DEBUG_PAD, &TOUCH, &MOUSE, &KEYBOARD] {
                ring.initialize(pages)?;
            }
            // The debug mouse ring has zero entries.
            for player in 0..10 {
                npad::initialize(pages, player)?;
            }
            for offset in [0x3e204, 0x3e208, 0x3e20c] {
                pages.write(offset, &1u32.to_le_bytes())?;
            }
            Ok(())
        })?;
        Ok(Arc::new(Self {
            wake: wake.clone(),
            shared_memory,
            infrared_memory,
            state: Mutex::new(DeviceState {
                touch_active: true,
                mouse_active: false,
                keyboard_active: false,
                configured: [0; 9],
                styles: [0; 9],
                supported_styles: 31,
                supported_players: [true; 9],
                docked: false,
                joy_hold: 0,
                active_count: 0,
                no_match_notified: None,
            }),
            style_events: std::array::from_fn(|_| event_pair(wake)),
            vibration: Mutex::new(vibration::VibrationState::default()),
        }))
    }
    pub fn configure(&self, assignments: &[ControllerAssignment]) -> Result<(), HidError> {
        let mut configured = [0; 9];
        for assignment in assignments {
            if assignment.player > 8 {
                return Err(HidError::Invalid("player must be player 1..8 or handheld"));
            }
            let player = if assignment.style == ControllerStyle::Handheld {
                HANDHELD_PLAYER as usize
            } else {
                assignment.player as usize
            };
            configured[player] = assignment.style.bits();
            log::info!(
                target: "Hid",
                "Configure: Configured Controller {} to {}",
                controller_type_name(assignment.style.bits()),
                player_name(player)
            );
        }
        self.state.lock().unwrap().configured = configured;
        self.assign_vibration(configured.map(|style| style != 0));
        Ok(())
    }
    pub fn set_docked(&self, docked: bool) {
        self.state.lock().unwrap().docked = docked;
    }
    pub fn joy_hold(&self) -> u64 {
        self.state.lock().unwrap().joy_hold
    }
    pub fn accepts_handheld(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.supported_players[HANDHELD_PLAYER as usize]
            && state.supported_styles & ControllerStyle::Handheld.bits() != 0
    }
    pub fn set_joy_hold(&self, value: u64) {
        self.state.lock().unwrap().joy_hold = value;
    }
    fn activate_npads(&self) -> Result<(), HidError> {
        let controllers = std::array::from_fn::<_, 9, _>(|player| ControllerSample {
            player: player as u32,
            ..Default::default()
        });
        let motion = std::array::from_fn::<_, 9, _>(|player| MotionSample {
            player: player as u32,
            ..Default::default()
        });
        let mut state = self.state.lock().unwrap();
        self.shared_memory.update(|pages| {
            for _ in 0..17 {
                npad::update(self, pages, &mut state, &controllers, &motion)?;
            }
            Ok(())
        })
    }
    pub fn activate(&self, device: Device) -> Result<(), HidError> {
        let mut state = self.state.lock().unwrap();
        match device {
            Device::Touch => state.touch_active = true,
            Device::Mouse => state.mouse_active = true,
            Device::Keyboard => state.keyboard_active = true,
            Device::DebugPad | Device::DebugMouse => {}
        }
        self.shared_memory.update(|pages| {
            for _ in 0..17 {
                match device {
                    Device::DebugPad => empty(pages, &DEBUG_PAD)?,
                    Device::DebugMouse => empty(pages, &DEBUG_MOUSE)?,
                    Device::Touch => touch(pages, state.touch_active, &[])?,
                    Device::Mouse => mouse(pages, state.mouse_active, MouseSample::default())?,
                    Device::Keyboard => {
                        keyboard(pages, state.keyboard_active, KeyboardSample::default())?
                    }
                }
            }
            Ok(())
        })
    }
    pub fn sample(
        &self,
        keyboard: Option<KeyboardSample>,
        mouse: MouseSample,
        touch_updates: &[&[TouchPoint]],
        controllers: &[ControllerSample],
        motion: &[MotionSample],
    ) -> Result<(), HidError> {
        let mut state = self.state.lock().unwrap();
        self.shared_memory.update(|pages| {
            npad::update(self, pages, &mut state, controllers, motion)?;
            if let Some(sample) = keyboard {
                self::keyboard(pages, state.keyboard_active, sample)?;
            }
            self::mouse(pages, state.mouse_active, mouse)?;
            for touches in touch_updates {
                touch(pages, state.touch_active, touches)?;
            }
            empty(pages, &DEBUG_PAD)
        })
    }
}
impl InputSink for HidState {
    fn configure(
        &self,
        assignments: &[ControllerAssignment],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        HidState::configure(self, assignments).map_err(|e| Box::new(e) as _)
    }
    fn joy_hold(&self) -> u64 {
        HidState::joy_hold(self)
    }
    fn accepts_handheld(&self) -> bool {
        HidState::accepts_handheld(self)
    }
    fn vibration(&self, player: u32) -> [Vibration; 2] {
        HidState::vibration(self, player)
    }
    fn sample(
        &self,
        keyboard: Option<KeyboardSample>,
        mouse: MouseSample,
        touch_updates: &[&[TouchPoint]],
        controllers: &[ControllerSample],
        motion: &[MotionSample],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        HidState::sample(self, keyboard, mouse, touch_updates, controllers, motion)
            .map_err(|e| Box::new(e) as _)
    }
}

/// Formats controller type flags as names in
/// ascending order, or the number when a bit has no name.
pub(crate) fn controller_type_name(bits: u32) -> String {
    const NAMES: [(u64, &str); 10] = [
        (0, "None"),
        (1, "ProController"),
        (1 << 1, "Handheld"),
        (1 << 2, "JoyconPair"),
        (1 << 3, "JoyconLeft"),
        (1 << 4, "JoyconRight"),
        (1 << 5, "Invalid"),
        (1 << 6, "Pokeball"),
        (1 << 29, "SystemExternal"),
        (1 << 30, "System"),
    ];
    // The number of an unnamed combination prints as the enum's signed `int`.
    crate::log_flags(u64::from(bits), &NAMES).unwrap_or_else(|| (bits as i32).to_string())
}
/// Formats a player slot name for logs.
pub(crate) fn player_name(index: usize) -> String {
    match index {
        0..=7 => format!("Player{}", index + 1),
        8 => "Handheld".into(),
        9 => "Unknown".into(),
        10 => "Auto".into(),
        other => other.to_string(),
    }
}
/// Formats an Npad ID name for logs.
pub(crate) fn npad_id_name(id: u32) -> String {
    match id {
        0..=7 => format!("Player{}", id + 1),
        16 => "Unknown".into(),
        32 => "Handheld".into(),
        other => (other as i32).to_string(),
    }
}

fn empty(pages: &MemoryPages, ring: &Ring) -> Result<(), HidError> {
    let mut bytes = [0; 0x290];
    bytes[..8].copy_from_slice(&ring.next_sampling(pages)?.to_le_bytes());
    ring.write(pages, &bytes[..ring.size])?;
    Ok(())
}
fn keyboard(pages: &MemoryPages, active: bool, sample: KeyboardSample) -> Result<(), HidError> {
    if !active {
        KEYBOARD.clear(pages)?;
        return Ok(());
    }
    let mut bytes = [0; 0x30];
    bytes[..8].copy_from_slice(&KEYBOARD.next_sampling(pages)?.to_le_bytes());
    bytes[8..16].copy_from_slice(&sample.modifiers.to_le_bytes());
    for (i, word) in sample.keys.iter().enumerate() {
        bytes[16 + i * 8..24 + i * 8].copy_from_slice(&word.to_le_bytes());
    }
    KEYBOARD.write(pages, &bytes)?;
    Ok(())
}
fn mouse(pages: &MemoryPages, active: bool, sample: MouseSample) -> Result<(), HidError> {
    let mut bytes = [0; 0x28];
    let mut old = [0; 0x28];
    MOUSE.current(pages, &mut old)?;
    bytes[..8].copy_from_slice(
        &u64::from_le_bytes(old[..8].try_into().unwrap())
            .wrapping_add(1)
            .to_le_bytes(),
    );
    if active {
        let previous = [
            i32::from_le_bytes(old[8..12].try_into().unwrap()),
            i32::from_le_bytes(old[12..16].try_into().unwrap()),
        ];
        let fields = [
            sample.position[0],
            sample.position[1],
            sample.position[0].wrapping_sub(previous[0]),
            sample.position[1].wrapping_sub(previous[1]),
            sample.wheel[0],
            sample.wheel[1],
        ];
        for (i, word) in fields.iter().enumerate() {
            bytes[8 + i * 4..12 + i * 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes[32..36].copy_from_slice(&sample.buttons.to_le_bytes());
        bytes[36..40].copy_from_slice(&(u32::from(sample.connected) << 1).to_le_bytes());
    }
    MOUSE.write(pages, &bytes)?;
    Ok(())
}
fn touch(pages: &MemoryPages, active: bool, points: &[TouchPoint]) -> Result<(), HidError> {
    let mut bytes = [0; 0x290];
    let sample = TOUCH.next_sampling(pages)?;
    bytes[..8].copy_from_slice(&sample.to_le_bytes());
    if active {
        bytes[8..12].copy_from_slice(&(points.len() as i32).to_le_bytes());
        for (i, point) in points.iter().take(16).enumerate() {
            let entry = &mut bytes[16 + i * 40..56 + i * 40];
            entry[..8].copy_from_slice(&sample.to_le_bytes());
            for (j, word) in [
                point.attributes,
                i as u32,
                point.position[0],
                point.position[1],
                point.diameter[0],
                point.diameter[1],
                point.angle,
            ]
            .iter()
            .enumerate()
            {
                entry[8 + j * 4..12 + j * 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    TOUCH.write(pages, &bytes)?;
    Ok(())
}
fn zero(pages: &MemoryPages, address: u64, size: u64) -> Result<(), PreparationError> {
    let bytes = [0; 4096];
    let mut offset = 0;
    while offset < size {
        let count = (size - offset).min(4096) as usize;
        pages.write(address + offset, &bytes[..count])?;
        offset += count as u64;
    }
    Ok(())
}
