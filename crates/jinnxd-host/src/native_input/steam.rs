//! Steam's virtual gamepads and the physical pads they stand for.
//!
//! A game Steam starts sees each controller Steam handles as a Steam virtual
//! gamepad, which reports a name, vendor and product that Steam gives it for
//! the physical pad but has no motion sensors. Steam names the physical pads in
//! SDL's ignore list so that SDL hides them. jinnxd lifts that list when the
//! process starts (see `lift_steam_ignore_list`), so SDL finds the physical
//! pads as well, and opens one only to read its motion sensors for the virtual
//! gamepad that stands for it, or, while several could be that pad, to tell
//! them apart by their input (see `SteamMotion`). Its buttons never act as a
//! controller's: buttons, sticks and triggers stay with the virtual gamepad,
//! which Steam mutes while its menu is open. Rumble goes to the virtual gamepad
//! too, except HD rumble, which `HdRumble` writes to the physical pad. Valve's
//! own controllers stay in the list (see `VALVE`); a Deck-style Valve
//! controller's motion is read from its hidraw node instead (see
//! `deck_motion`).
use super::{
    InputError,
    activity_match::{ActivityMatch, Side},
    deck_motion::{DeckMotion, ReportState},
    gamepads::{Controls, Sensors, enable_motion},
    seats::identity,
};
use sdl3::{GamepadSubsystem, gamepad::Gamepad, joystick::JoystickId};
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

/// Whether SDL reports Steam's virtual gamepads; Steam sets it when it starts
/// a game.
const ALLOW_VIRTUAL_GAMEPAD: &str = "SDL_GAMECONTROLLER_ALLOW_STEAM_VIRTUAL_GAMEPAD";
/// The vendor and product IDs SDL ignores, as `0xVVVV/0xPPPP` pairs, or
/// `@` and the path of a file that holds them.
const IGNORE_DEVICES: &str = "SDL_GAMECONTROLLER_IGNORE_DEVICES";
/// Valve's vendor ID. Valve's controllers (Steam Controllers, the Steam
/// Deck's built-in controls) are Steam's own, and SDL's drivers for them
/// reconfigure settings Steam manages, such as trackpad modes and lizard
/// mode. Their entries stay in the ignore list, so no SDL driver takes them
/// or writes to them and they are never SDL motion sources. The entry of Steam's
/// virtual gamepad itself is Valve's too; SDL never applies the list to it.
const VALVE: u16 = 0x28de;

/// What `lift_steam_ignore_list` did with the list Steam set; empty when there
/// was no list to lift. Written once when the process starts.
static STEAM_LIST: OnceLock<SteamList> = OnceLock::new();

enum SteamList {
    /// The physical pads taken out of the list, by vendor and product ID (see
    /// `vendor_product`). Steam stands in for them.
    Lifted(Vec<u32>),
    /// The environment could not be changed, so SDL still hides the pads the
    /// list names.
    Unchanged,
}

/// Takes the pads Steam stands in for out of SDL's ignore list, in the
/// environment variable that holds it, and leaves only Valve's.
///
/// The variable itself has to change, not only SDL's copy: on Linux, Steam's
/// overlay library replaces the C library's `open` in the process and refuses
/// the event node of every pad the variable names. The overlay reads the
/// variable at each call and SDL reads it when it first needs a hint, so this
/// runs before SDL starts.
///
/// Must be called before the process starts any thread: outside Windows the
/// list stays as it is when other threads run. It also stays outside Steam,
/// when the virtual gamepads are not allowed, and when it is in a file.
pub fn lift_steam_ignore_list() {
    let allowed = std::env::var(ALLOW_VIRTUAL_GAMEPAD).is_ok_and(|value| value == "1");
    let list = std::env::var(IGNORE_DEVICES).unwrap_or_default();
    if !allowed || list.is_empty() || list.starts_with('@') {
        return;
    }
    if !environment_can_change() {
        STEAM_LIST.get_or_init(|| SteamList::Unchanged);
        return;
    }
    let (valve, pads): (Vec<_>, Vec<_>) = parse_vendor_product_list(&list)
        .into_iter()
        .partition(|&(vendor, _)| vendor == VALVE);
    let kept: Vec<_> = valve
        .iter()
        .map(|(vendor, product)| format!("0x{vendor:04x}/0x{product:04x}"))
        .collect();
    // SAFETY: `environment_can_change` holds: no other thread runs that could
    // use the environment during the call, or the system is Windows, which
    // guards it.
    unsafe { std::env::set_var(IGNORE_DEVICES, kept.join(",")) };
    STEAM_LIST.get_or_init(|| {
        SteamList::Lifted(
            pads.into_iter()
                .map(|(vendor, product)| vendor_product(vendor, product))
                .collect(),
        )
    });
}

/// Whether changing the environment is sound now: no other thread runs.
#[cfg(target_os = "linux")]
fn environment_can_change() -> bool {
    std::fs::read_dir("/proc/self/task").is_ok_and(|threads| threads.count() == 1)
}
/// Always: Windows guards the environment against concurrent access itself.
#[cfg(windows)]
fn environment_can_change() -> bool {
    true
}
#[cfg(not(any(windows, target_os = "linux")))]
fn environment_can_change() -> bool {
    false
}

/// A vendor and product ID as one value: the vendor in the high half, the
/// product in the low half.
pub(super) fn vendor_product(vendor: u16, product: u16) -> u32 {
    u32::from(vendor) << 16 | u32::from(product)
}

/// Reads a list as SDL does: hexadecimal numbers that each start with `0x`,
/// taken in vendor and product pairs, whatever separates them.
fn parse_vendor_product_list(list: &str) -> Vec<(u16, u16)> {
    let mut numbers = list.split("0x").skip(1).map(|field| {
        let end = field
            .find(|c: char| !c.is_ascii_hexdigit())
            .unwrap_or(field.len());
        u64::from_str_radix(&field[..end], 16).map_or(0, |value| value as u16)
    });
    let mut pads = Vec::new();
    while let (Some(vendor), Some(product)) = (numbers.next(), numbers.next()) {
        pads.push((vendor, product));
    }
    pads
}

/// The vendor and product ID a gamepad reports from Steam's information about
/// it, when it has some: SDL reports those instead of the IDs in the
/// gamepad's GUID only for a Steam virtual gamepad, so they differ.
pub(super) fn steam_reported(subsystem: &GamepadSubsystem, instance: JoystickId) -> Option<u32> {
    let (mut vendor, mut product) = (0, 0);
    // SAFETY: the out pointers are live locals; SDL accepts null for the
    // version and CRC it does not write.
    unsafe {
        sdl3_sys::joystick::SDL_GetJoystickGUIDInfo(
            subsystem.guid_for_id(instance).raw(),
            &mut vendor,
            &mut product,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
    }
    let reported = reported_vendor_product(subsystem, instance);
    (reported != vendor_product(vendor, product)).then_some(reported)
}

/// The vendor and product ID SDL reports for a connected gamepad.
fn reported_vendor_product(subsystem: &GamepadSubsystem, instance: JoystickId) -> u32 {
    vendor_product(
        subsystem.vendor_for_id(instance).unwrap_or(0),
        subsystem.product_for_id(instance).unwrap_or(0),
    )
}

/// The vendor and product ID of a connected gamepad's own device, which SDL
/// checks against Steam's list. SDL's Switch driver reports Nintendo's IDs
/// instead for licensed pads of other makers.
fn device_vendor_product(subsystem: &GamepadSubsystem, instance: JoystickId) -> u32 {
    let reported = reported_vendor_product(subsystem, instance);
    if subsystem.guid_for_id(instance).raw().data[GUID_DRIVER] != HIDAPI_DRIVER {
        return reported;
    }
    let Ok(path) = subsystem.path_for_id(instance) else {
        return reported;
    };
    hid_vendor_product_at(&path).unwrap_or(reported)
}
/// The byte of an SDL joystick GUID that names the SDL driver of the device.
const GUID_DRIVER: usize = 14;
/// The `GUID_DRIVER` value of SDL's HIDAPI drivers.
const HIDAPI_DRIVER: u8 = b'h';

/// The vendor and product ID of the HID device at `path`, if it is connected.
fn hid_vendor_product_at(path: &str) -> Option<u32> {
    // SAFETY: the list and its paths stay valid until it is freed below, and
    // SDL ends it with null. SDL enumerates HID devices for its joysticks
    // under the joystick lock, so holding that lock keeps the two apart.
    unsafe {
        sdl3_sys::joystick::SDL_LockJoysticks();
        let devices = sdl3_sys::hidapi::SDL_hid_enumerate(0, 0);
        let mut next = devices;
        let mut found = None;
        while let Some(device) = next.as_ref() {
            if !device.path.is_null()
                && std::ffi::CStr::from_ptr(device.path).to_bytes() == path.as_bytes()
            {
                found = Some(vendor_product(device.vendor_id, device.product_id));
                break;
            }
            next = device.next;
        }
        sdl3_sys::hidapi::SDL_hid_free_enumeration(devices);
        sdl3_sys::joystick::SDL_UnlockJoysticks();
        found
    }
}

/// What a connected gamepad is to Steam.
pub(super) enum SteamRole {
    /// A Steam virtual gamepad for whose pad Steam names these IDs.
    VirtualGamepad(u32),
    /// A physical pad with these IDs of its own, which Steam's list names.
    PhysicalPad(u32),
    /// Neither: an ordinary controller.
    None,
}

/// What a virtual gamepad and the physical pad behind it have in common.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PairingKey {
    /// The vendor and product ID.
    Ids(u32),
    /// Only the vendor ID: no connected device on the other side had the same
    /// product ID when the device got its key. Steam can name another product
    /// of the vendor; it names the wireless HORIPAD for Steam (`0f0d:0196`) as
    /// the wired one (`0f0d:01ab`).
    Vendor(u16),
}
impl PairingKey {
    /// The key of a device with the IDs `vendor_product`, given the IDs on
    /// the other side.
    fn new(vendor_product: u32, mut others: impl Iterator<Item = u32>) -> Self {
        if others.any(|other| other == vendor_product) {
            Self::Ids(vendor_product)
        } else {
            Self::Vendor((vendor_product >> 16) as u16)
        }
    }
}

/// What a Steam virtual gamepad stands for.
pub(super) struct StandIn {
    /// Steam's handle of the virtual gamepad when it was opened.
    pub(super) handle: u64,
    /// The IDs Steam names for the physical pad it stands for.
    pub(super) vendor_product: u32,
    /// Set by `SteamMotion::pair` while it is not paired.
    key: PairingKey,
    /// The physical pad that supplies its motion.
    motion_pad: Option<JoystickId>,
    /// The Deck-style Valve controller that supplies its motion.
    deck: DeckSource,
    /// Its inputs at the last poll, while it is a candidate (see
    /// `active_inputs`).
    active: u64,
}
/// The Deck-style Valve controller a virtual gamepad reads its motion from.
enum DeckSource {
    /// Not a Valve model, no readable node, or not Deck-style.
    Unavailable,
    Open {
        deck: DeckMotion,
        /// The controller supplied motion before it went away and a retry
        /// opened it again.
        returning: bool,
    },
    /// The controller supplied motion and went away; its nodes are looked
    /// for again at `retry`.
    Lost { retry: Instant },
}
/// How often the nodes of a controller that went away are looked for.
const DECK_RETRY_INTERVAL: Duration = Duration::from_secs(1);
impl StandIn {
    /// Opens the controller's hidraw nodes when it stands for a Valve
    /// controller, whose motion SDL does not read (see `VALVE`).
    pub(super) fn new(handle: u64, vendor_product: u32) -> Self {
        let deck = if vendor_product >> 16 == u32::from(VALVE) {
            match DeckMotion::open(vendor_product) {
                Ok(deck) => DeckSource::Open {
                    deck,
                    returning: false,
                },
                Err(error) => {
                    log::info!(
                        target: "Hid",
                        "Steam's virtual gamepad for {:04x}:{:04x} has no motion source: {error}",
                        vendor_product >> 16,
                        vendor_product & 0xffff
                    );
                    DeckSource::Unavailable
                }
            }
        } else {
            DeckSource::Unavailable
        };
        Self {
            handle,
            vendor_product,
            key: PairingKey::Ids(vendor_product),
            motion_pad: None,
            deck,
            active: 0,
        }
    }
    /// What its Deck-style controller reads; `None` without one.
    pub(super) fn deck_sensors(&self) -> Option<Sensors> {
        match &self.deck {
            DeckSource::Unavailable => None,
            DeckSource::Open { deck, .. } => {
                Some(deck.reading().map_or(Sensors::Waiting, |(accel, gyro)| {
                    Sensors::Reading(accel, gyro)
                }))
            }
            DeckSource::Lost { .. } => Some(Sensors::Waiting),
        }
    }
    /// Reads the reports its Deck-style controller sent since the last call.
    /// A controller that supplied motion and went away is looked for once
    /// every `DECK_RETRY_INTERVAL` until it supplies motion again; one that
    /// never supplied motion is closed for good.
    pub(super) fn read_deck_reports(&mut self, now: Instant) {
        let lost = DeckSource::Lost {
            retry: now + DECK_RETRY_INTERVAL,
        };
        match &mut self.deck {
            DeckSource::Unavailable => {}
            DeckSource::Open { deck, returning } => {
                let supplied = *returning || deck.reading().is_some();
                match deck.read_reports(now) {
                    ReportState::Open => {}
                    ReportState::Gone(error) if supplied => {
                        log::warn!(
                            target: "Hid",
                            "{} went away: {error}; Steam's virtual gamepad has no motion until it returns.",
                            deck.name()
                        );
                        self.deck = lost;
                    }
                    ReportState::Gone(error) => {
                        log::warn!(
                            target: "Hid",
                            "{} went away: {error}; Steam's virtual gamepad has no motion source.",
                            deck.name()
                        );
                        self.deck = DeckSource::Unavailable;
                    }
                    ReportState::NotDeckStyle if *returning => self.deck = lost,
                    ReportState::NotDeckStyle => {
                        log::info!(
                            target: "Hid",
                            "{} sends no Deck state reports; Steam's virtual gamepad has no motion source.",
                            deck.name()
                        );
                        self.deck = DeckSource::Unavailable;
                    }
                }
            }
            DeckSource::Lost { retry } if now >= *retry => {
                if let Ok(deck) = DeckMotion::open(self.vendor_product) {
                    self.deck = DeckSource::Open {
                        deck,
                        returning: true,
                    };
                } else {
                    self.deck = lost;
                }
            }
            DeckSource::Lost { .. } => {}
        }
    }
}

/// A Steam virtual gamepad as the pairing sees it.
pub(super) struct VirtualGamepad<'a> {
    pub(super) stand_in: &'a mut StandIn,
    pub(super) gamepad: &'a Gamepad,
    pub(super) instance: JoystickId,
    pub(super) name: &'a str,
}

/// A physical pad open to supply a virtual gamepad's motion.
pub(super) struct MotionPad {
    pub(super) name: String,
    /// Its identity as SDL reports it (see `seats::identity::of`).
    pub(super) identity: String,
    pub(super) instance: JoystickId,
    pub(super) gamepad: Gamepad,
    /// Its inputs at the last poll, while it is a candidate (see
    /// `active_inputs`).
    active: u64,
}

/// A connected physical pad named in Steam's list. It is not a controller of
/// its own.
struct PhysicalPad {
    instance: JoystickId,
    vendor_product: u32,
    /// Set by each `SteamMotion::pair`.
    key: PairingKey,
    state: PhysicalPadState,
    /// The virtual gamepad whose motion it supplies.
    supplies: Option<JoystickId>,
}
enum PhysicalPadState {
    /// Not open: no virtual gamepad takes its motion.
    Closed,
    /// It cannot be opened or has no accelerometer and gyroscope.
    Unusable,
    Open(MotionPad),
}
impl PhysicalPad {
    /// Open and supplying no virtual gamepad.
    fn free(&self) -> bool {
        matches!(self.state, PhysicalPadState::Open(_)) && self.supplies.is_none()
    }
}

/// The connected physical pads Steam's list names, and which of them supply
/// a virtual gamepad's motion.
///
/// A virtual gamepad lacking motion pairs at once when it is the only one
/// with its `PairingKey` and one free physical pad with that key is open. When
/// several of either wait, the key is ambiguous: all its free pads stay open
/// and `ActivityMatch` tells from their input which pad drives which virtual
/// gamepad. A virtual gamepad has no motion until it is paired, and a pairing
/// lasts while both stay connected, so a wrong identification lasts until one
/// of them reconnects. Only a pairing by vendor ends earlier: when a virtual
/// gamepad with the pad's own IDs connects.
///
/// Steam can combine two Joy-Cons into one virtual gamepad. The half whose
/// input identifies it then supplies its motion.
pub(super) struct SteamMotion {
    /// The vendor and product IDs of the pads Steam stands in for, none
    /// outside Steam.
    steam_pads: &'static [u32],
    /// In connection order.
    pads: Vec<PhysicalPad>,
    /// The ambiguous keys with the evidence about them.
    ambiguous: Vec<(PairingKey, ActivityMatch)>,
}
impl SteamMotion {
    pub(super) fn new() -> Self {
        let steam_pads: &[u32] = match STEAM_LIST.get() {
            Some(SteamList::Lifted(pads)) => pads,
            Some(SteamList::Unchanged) => {
                log::warn!(
                    target: "Hid",
                    "Controllers Steam handles have no motion, except Valve's own: Steam's list of ignored controllers could not be changed."
                );
                &[]
            }
            None => &[],
        };
        Self {
            steam_pads,
            pads: Vec::new(),
            ambiguous: Vec::new(),
        }
    }
    /// Decides from the device's IDs, without opening the gamepad.
    pub(super) fn role(&self, subsystem: &GamepadSubsystem, instance: JoystickId) -> SteamRole {
        if let Some(reported) = steam_reported(subsystem, instance) {
            return SteamRole::VirtualGamepad(reported);
        }
        if self.steam_pads.is_empty() {
            return SteamRole::None;
        }
        let device = device_vendor_product(subsystem, instance);
        if self.steam_pads.contains(&device) {
            SteamRole::PhysicalPad(device)
        } else {
            SteamRole::None
        }
    }
    pub(super) fn contains(&self, instance: JoystickId) -> bool {
        self.pads.iter().any(|pad| pad.instance == instance)
    }
    pub(super) fn add(
        &mut self,
        instance: JoystickId,
        vendor_product: u32,
    ) -> Result<(), InputError> {
        self.pads.try_reserve(1)?;
        self.pads.push(PhysicalPad {
            instance,
            vendor_product,
            key: PairingKey::Ids(vendor_product),
            state: PhysicalPadState::Closed,
            supplies: None,
        });
        Ok(())
    }
    /// Forgets a disconnected physical pad, closing it.
    pub(super) fn remove(&mut self, instance: JoystickId) {
        self.pads.retain(|pad| pad.instance != instance);
    }
    /// The physical pad that supplies the motion of `stand_in`.
    pub(super) fn motion_pad(&self, stand_in: &StandIn) -> Option<&MotionPad> {
        let instance = stand_in.motion_pad?;
        self.pads.iter().find_map(|pad| match &pad.state {
            PhysicalPadState::Open(open) if pad.instance == instance => Some(open),
            _ => None,
        })
    }
    /// Pairs after a connection change: releases the pairings that ended,
    /// opens the closed pads of each key a virtual gamepad lacks motion for,
    /// since whether a pad is usable is known only once it is open, then
    /// resolves the pairings.
    pub(super) fn pair<'a>(
        &mut self,
        subsystem: &GamepadSubsystem,
        virtual_gamepads: impl Iterator<Item = VirtualGamepad<'a>>,
    ) {
        let mut virtual_gamepads: Vec<_> = virtual_gamepads.collect();
        let named: Vec<_> = virtual_gamepads
            .iter()
            .map(|virtual_gamepad| virtual_gamepad.stand_in.vendor_product)
            .collect();
        for virtual_gamepad in &mut virtual_gamepads {
            let stand_in = &mut *virtual_gamepad.stand_in;
            let supplier = stand_in
                .motion_pad
                .and_then(|instance| self.pads.iter().find(|pad| pad.instance == instance));
            let keeps_pairing = supplier.is_some_and(|pad| match stand_in.key {
                PairingKey::Ids(_) => true,
                PairingKey::Vendor(_) => !named.contains(&pad.vendor_product),
            });
            if !keeps_pairing {
                stand_in.motion_pad = None;
                let pads = self.pads.iter().map(|pad| pad.vendor_product);
                stand_in.key = PairingKey::new(stand_in.vendor_product, pads);
            }
        }
        for pad in &mut self.pads {
            pad.key = PairingKey::new(pad.vendor_product, named.iter().copied());
            let wanted = virtual_gamepads.iter().any(|virtual_gamepad| {
                virtual_gamepad.stand_in.motion_pad.is_none()
                    && virtual_gamepad.stand_in.key == pad.key
            });
            if wanted && matches!(pad.state, PhysicalPadState::Closed) {
                pad.state = open_motion_pad(subsystem, pad.instance);
            }
        }
        self.resolve(&mut virtual_gamepads);
    }
    /// Whether `stand_in` waits for its physical pad to be identified among
    /// the open pads with its key.
    pub(super) fn awaits_identification(&self, stand_in: &StandIn) -> bool {
        stand_in.motion_pad.is_none() && self.ambiguous.iter().any(|(key, _)| *key == stand_in.key)
    }
    /// Whether some key is ambiguous, so its pads have to be identified.
    pub(super) fn identifying(&self) -> bool {
        !self.ambiguous.is_empty()
    }
    /// Ends the activity episodes that have lasted their time. Returns the
    /// first physical pad and virtual gamepad identified as one controller;
    /// the others' episodes end at a later poll.
    pub(super) fn close_episodes(&mut self, now: Instant) -> Option<(JoystickId, JoystickId)> {
        self.ambiguous
            .iter_mut()
            .find_map(|(_, matching)| matching.close(now))
    }
    /// Records the new input of each free physical pad of an ambiguous key.
    pub(super) fn poll_physical_pads(&mut self, now: Instant) {
        for pad in &mut self.pads {
            let free = pad.supplies.is_none();
            let PhysicalPadState::Open(open) = &mut pad.state else {
                continue;
            };
            let Some((_, matching)) = self
                .ambiguous
                .iter_mut()
                .find(|(key, _)| *key == pad.key)
                .filter(|_| free)
            else {
                continue;
            };
            if new_input(&mut open.active, &open.gamepad) {
                matching.input(now, Side::PhysicalPad, pad.instance);
            }
        }
    }
    /// Records the new input of an unpaired virtual gamepad of an ambiguous key.
    pub(super) fn poll_virtual_gamepad(&mut self, now: Instant, virtual_gamepad: VirtualGamepad) {
        let stand_in = virtual_gamepad.stand_in;
        if stand_in.motion_pad.is_some() {
            return;
        }
        let Some((_, matching)) = self
            .ambiguous
            .iter_mut()
            .find(|(key, _)| *key == stand_in.key)
        else {
            return;
        };
        if new_input(&mut stand_in.active, virtual_gamepad.gamepad) {
            matching.input(now, Side::VirtualGamepad, virtual_gamepad.instance);
        }
    }
    /// Pairs `physical_pad` with the virtual gamepad `instance`, as
    /// identified from their input, then resolves the rest.
    pub(super) fn identified<'a>(
        &mut self,
        physical_pad: JoystickId,
        instance: JoystickId,
        virtual_gamepads: impl Iterator<Item = VirtualGamepad<'a>>,
    ) {
        let mut virtual_gamepads: Vec<_> = virtual_gamepads.collect();
        if let Some(virtual_gamepad) = virtual_gamepads
            .iter_mut()
            .find(|virtual_gamepad| virtual_gamepad.instance == instance)
            && virtual_gamepad.stand_in.motion_pad.is_none()
            && self
                .pads
                .iter()
                .any(|pad| pad.instance == physical_pad && pad.free())
        {
            self.supply(physical_pad, virtual_gamepad);
        }
        self.resolve(&mut virtual_gamepads);
    }
    /// Pairs each key with one virtual gamepad and one free pad waiting,
    /// notes the ambiguous keys and closes the pads that are neither paired nor
    /// candidates.
    fn resolve(&mut self, virtual_gamepads: &mut [VirtualGamepad]) {
        for pad in &mut self.pads {
            pad.supplies = virtual_gamepads
                .iter()
                .find(|virtual_gamepad| virtual_gamepad.stand_in.motion_pad == Some(pad.instance))
                .map(|virtual_gamepad| virtual_gamepad.instance);
        }
        let mut ambiguous = Vec::new();
        for index in 0..virtual_gamepads.len() {
            if virtual_gamepads[index].stand_in.motion_pad.is_some() {
                continue;
            }
            let key = virtual_gamepads[index].stand_in.key;
            let waiting = virtual_gamepads
                .iter()
                .filter(|v| v.stand_in.motion_pad.is_none() && v.stand_in.key == key)
                .count();
            // By vendor alone, a pad without sensors can be the one a virtual
            // gamepad stands for.
            let other_candidate = matches!(key, PairingKey::Vendor(_))
                && self
                    .pads
                    .iter()
                    .any(|pad| pad.key == key && matches!(pad.state, PhysicalPadState::Unusable));
            let mut free = self
                .pads
                .iter()
                .filter(|pad| pad.key == key && pad.free())
                .map(|pad| pad.instance);
            match (waiting, free.next(), free.next()) {
                (1, Some(pad), None) if !other_candidate => {
                    self.supply(pad, &mut virtual_gamepads[index]);
                }
                (_, Some(_), _) if !ambiguous.contains(&key) => ambiguous.push(key),
                _ => {}
            }
        }
        self.ambiguous.retain(|(key, _)| ambiguous.contains(key));
        for key in ambiguous {
            if !self.ambiguous.iter().any(|(known, _)| *known == key) {
                self.ambiguous.push((key, ActivityMatch::default()));
            }
        }
        for virtual_gamepad in virtual_gamepads.iter_mut() {
            virtual_gamepad.stand_in.active = active_inputs(virtual_gamepad.gamepad);
        }
        for (key, matching) in &mut self.ambiguous {
            let candidate = |instance| {
                self.pads
                    .iter()
                    .any(|pad| pad.instance == instance && pad.key == *key && pad.free())
                    || virtual_gamepads.iter().any(|v| {
                        v.instance == instance
                            && v.stand_in.motion_pad.is_none()
                            && v.stand_in.key == *key
                    })
            };
            matching.retain(candidate);
        }
        for pad in &mut self.pads {
            let candidate = self.ambiguous.iter().any(|(key, _)| *key == pad.key);
            if pad.free() && !candidate {
                pad.state = PhysicalPadState::Closed;
            }
        }
    }
    /// Makes `physical_pad` supply the motion of `virtual_gamepad`.
    fn supply(&mut self, physical_pad: JoystickId, virtual_gamepad: &mut VirtualGamepad) {
        let Some(pad) = self
            .pads
            .iter_mut()
            .find(|pad| pad.instance == physical_pad)
        else {
            return;
        };
        let PhysicalPadState::Open(open) = &pad.state else {
            return;
        };
        log::info!(
            target: "Hid",
            "{} supplies the motion of Steam's virtual gamepad {}.",
            open.name,
            virtual_gamepad.name
        );
        pad.supplies = Some(virtual_gamepad.instance);
        virtual_gamepad.stand_in.motion_pad = Some(physical_pad);
    }
}

/// The inputs a gamepad holds, as bits: each button pressed, and each stick
/// or trigger axis past half its travel.
fn active_inputs(gamepad: &Gamepad) -> u64 {
    let controls = Controls::read(gamepad);
    let mut active = u64::from(controls.buttons);
    for (index, axis) in controls.positions.iter().flatten().enumerate() {
        if axis.abs() > HALF_TRAVEL {
            active |= 1 << (AXIS_BITS + index as u32);
        }
    }
    active
}
/// Half of an axis's travel, of full scale.
const HALF_TRAVEL: f32 = 0.5;
/// The bit of the first axis in `active_inputs`, after every button's.
const AXIS_BITS: u32 = 32;
/// Reads `gamepad`'s inputs into `active`. Returns whether one became active.
fn new_input(active: &mut u64, gamepad: &Gamepad) -> bool {
    let now = active_inputs(gamepad);
    let new = now & !*active != 0;
    *active = now;
    new
}

/// Opens a physical pad for its motion sensors.
fn open_motion_pad(subsystem: &GamepadSubsystem, instance: JoystickId) -> PhysicalPadState {
    let gamepad = match subsystem.open(instance) {
        Ok(gamepad) => gamepad,
        Err(error) => {
            log::warn!(target: "Hid", "Could not open a physical pad for its motion: {error}");
            return PhysicalPadState::Unusable;
        }
    };
    if !enable_motion(&gamepad) {
        return PhysicalPadState::Unusable;
    }
    let identity = identity::of(
        gamepad.vendor_id().unwrap_or(0),
        gamepad.product_id().unwrap_or(0),
        gamepad.serial_number().as_deref(),
    );
    PhysicalPadState::Open(MotionPad {
        name: gamepad.name().unwrap_or_default(),
        identity,
        instance,
        active: active_inputs(&gamepad),
        gamepad,
    })
}
