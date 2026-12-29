use super::*;

const BASE: u64 = 0x9a00;
const COMMON_START: u64 = 0x28;
const COMMON_STRIDE: u64 = 0x350;
const SIX_START: u64 = 0x1758;
const SIX_STRIDE: u64 = 0x708;

fn common(player: usize, kind: usize) -> Ring {
    Ring {
        offset: BASE + player as u64 * 0x5000 + COMMON_START + kind as u64 * COMMON_STRIDE,
        size: 0x28,
        sampling_offset: 0,
    }
}
fn six(player: usize, kind: usize) -> Ring {
    Ring {
        offset: BASE + player as u64 * 0x5000 + SIX_START + kind as u64 * SIX_STRIDE,
        size: 0x60,
        sampling_offset: 8,
    }
}
pub(super) fn initialize(pages: &MemoryPages, player: usize) -> Result<(), HidError> {
    for kind in 0..7 {
        common(player, kind).initialize(pages)?;
    }
    for kind in 0..6 {
        six(player, kind).initialize(pages)?;
    }
    Ring {
        offset: BASE + player as u64 * 0x5000 + 0x4228,
        size: 0x10,
        sampling_offset: 0,
    }
    .initialize(pages)?;
    Ok(())
}
fn setup(
    owner: &HidState,
    pages: &MemoryPages,
    state: &mut DeviceState,
    player: usize,
    style: u32,
) -> Result<(), HidError> {
    let previous = state.styles[player];
    if previous == style {
        return Ok(());
    }
    if style == 0 {
        state.active_count -= 1;
        log::info!(
            target: "Hid",
            "SetupNpad: Disconnected Controller {} from {}",
            controller_type_name(previous),
            player_name(player)
        );
    }
    let base = BASE + player as u64 * 0x5000;
    zero(pages, base, 0x43f8)?;
    initialize(pages, player)?;
    state.styles[player] = if matches!(style, 1 | 2 | 4 | 8 | 16 | 64) {
        style
    } else {
        0
    };
    if style != 0 {
        let (device, orientation, footer) = match style {
            1 => (1u32, 0x6800u64, 12),
            2 => (12, 0x6800, 4),
            4 => (48, 0x6800, if state.docked { 5 } else { 4 }),
            8 => (16, 0x5000, if state.docked { 6 } else { 2 }),
            16 => (32, 0x3000, if state.docked { 7 } else { 3 }),
            64 => (64, 0, 0),
            _ => (0, 0, 0),
        };
        pages.write(base, &state.styles[player].to_le_bytes())?;
        pages.write(
            base + 4,
            &u32::from(style == 8 || style == 16).to_le_bytes(),
        )?;
        for (offset, color) in [
            (12, 0x828282u32),
            (16, 0x0f0f0f),
            (24, 0x0ab9e6),
            (28, 0x0f0f0f),
            (32, 0xff3c28),
            (36, 0x0f0f0f),
        ] {
            pages.write(base + offset, &color.to_le_bytes())?;
        }
        pages.write(base + 0x4188, &device.to_le_bytes())?;
        pages.write(base + 0x4190, &(orientation | 0x38).to_le_bytes())?;
        for offset in [0x419c, 0x41a0, 0x41a4] {
            pages.write(base + offset, &4u32.to_le_bytes())?;
        }
        pages.write(base + 0x41ac, &[footer])?;
    }
    owner.style_events[player].1.signal();
    if style != 0 {
        state.active_count += 1;
        log::info!(
            target: "Hid",
            "SetupNpad: Connected Controller {} to {}",
            controller_type_name(style),
            player_name(player)
        );
    }
    Ok(())
}
fn common_kind(style: u32) -> usize {
    match style {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        64 => 5,
        _ => 6,
    }
}
fn six_kind(style: u32, right: bool) -> usize {
    match style {
        2 => 1,
        4 => {
            if right {
                3
            } else {
                2
            }
        }
        8 => 4,
        16 => 5,
        _ => 0,
    }
}
pub(super) fn at_rest(owner: &HidState, style: u32, player: usize) -> Result<bool, HidError> {
    if style == 0 {
        return Ok(true);
    }
    let mut bytes = [0; 0x60];
    six(player, six_kind(style, false)).current(owner.shared_memory.pages(), &mut bytes)?;
    let total = |offset: usize| {
        (0..3)
            .map(|i| {
                f32::from_le_bytes(
                    bytes[offset + i * 4..offset + i * 4 + 4]
                        .try_into()
                        .unwrap(),
                )
                .abs()
            })
            .sum::<f32>()
    };
    Ok(total(16) <= 1. && total(28) <= 1.)
}
// `NpadAttribute` bits of a common state entry.
const CONNECTED: u32 = 1 << 0;
const WIRED: u32 = 1 << 1;
const LEFT_CONNECTED: u32 = 1 << 2;
const LEFT_WIRED: u32 = 1 << 3;
const RIGHT_CONNECTED: u32 = 1 << 4;
const RIGHT_WIRED: u32 = 1 << 5;
/// The attributes of a connected controller of `style`. Handheld Joy-Con sit
/// on the console's rails, so both are connected and wired; a game that finds
/// either side missing on the handheld controller asks for controllers again.
fn attributes(style: u32) -> u32 {
    CONNECTED
        | match style {
            1 => WIRED,
            2 => WIRED | LEFT_CONNECTED | LEFT_WIRED | RIGHT_CONNECTED | RIGHT_WIRED,
            4 => LEFT_CONNECTED | RIGHT_CONNECTED,
            8 => LEFT_CONNECTED,
            16 => RIGHT_CONNECTED,
            _ => 0,
        }
}
fn common_sample(
    pages: &MemoryPages,
    player: usize,
    kind: usize,
    input: Option<&ControllerSample>,
    style: u32,
) -> Result<(), HidError> {
    let ring = common(player, kind);
    let mut bytes = [0; 0x28];
    bytes[..8].copy_from_slice(&ring.next_sampling(pages)?.to_le_bytes());
    if let Some(input) = input {
        bytes[8..16].copy_from_slice(&input.buttons.to_le_bytes());
        for (i, value) in input
            .left_stick
            .into_iter()
            .chain(input.right_stick)
            .enumerate()
        {
            bytes[16 + i * 4..20 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        let attributes = attributes(style);
        bytes[32..36].copy_from_slice(&attributes.to_le_bytes());
    }
    ring.write(pages, &bytes)?;
    Ok(())
}
fn motion_sample(
    pages: &MemoryPages,
    player: usize,
    kind: usize,
    sample: Option<&MotionSample>,
    connected: bool,
) -> Result<(), HidError> {
    let ring = six(player, kind);
    let mut bytes = [0; 0x60];
    bytes[8..16].copy_from_slice(&ring.next_sampling(pages)?.to_le_bytes());
    if let Some(sample) = sample {
        for (i, value) in sample
            .acceleration
            .into_iter()
            .chain(sample.angular_velocity)
            .chain(sample.rotation)
            .chain(sample.orientation)
            .enumerate()
        {
            bytes[16 + i * 4..20 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes[88..92].copy_from_slice(&u32::from(connected).to_le_bytes());
    ring.write(pages, &bytes)?;
    Ok(())
}
/// Publishes one sample of every player. `pages` are the shared memory's,
/// inside its `update`.
pub(super) fn update(
    owner: &HidState,
    pages: &MemoryPages,
    state: &mut DeviceState,
    controllers: &[ControllerSample],
    motions: &[MotionSample],
) -> Result<(), HidError> {
    for player in 0..9 {
        let mut style = state.configured[player];
        if style == 2 && state.docked {
            style = 0;
        }
        if style == 4 && state.supported_styles & 4 == 0 && state.supported_styles & 1 != 0 {
            style = 1;
        } else if style == 1 && state.supported_styles & 1 == 0 && state.supported_styles & 4 != 0 {
            style = 4;
        }
        if style & state.supported_styles == 0 || !state.supported_players[player] {
            style = 0;
        }
        setup(owner, pages, state, player, style)?;
    }
    if state.active_count == 0
        && state
            .no_match_notified
            .is_none_or(|last| last.elapsed() > std::time::Duration::from_millis(2000))
    {
        let players: Vec<_> = (0..9)
            .filter(|&player| state.supported_players[player])
            .map(player_name)
            .collect();
        log::warn!(
            target: "Hid",
            "Remap: No matching controllers found. Application requests '{}' on '{}'",
            controller_type_name(state.supported_styles),
            players.join(", ")
        );
        state.no_match_notified = Some(std::time::Instant::now());
    }
    let mut updated = [false; 10];
    for input in controllers {
        let player = input.player as usize;
        if player >= 10 {
            return Err(HidError::Invalid("invalid gamepad player"));
        }
        updated[player] = true;
        if player == 9 || state.styles[player] == 0 {
            continue;
        }
        let style = state.styles[player];
        let selected = common_kind(style);
        common_sample(pages, player, selected, Some(input), style)?;
        if style & (1 << 29) == 0 {
            common_sample(pages, player, 6, Some(input), style)?;
        }
        for kind in 0..6 {
            if kind != selected {
                common_sample(pages, player, kind, None, 0)?;
            }
        }
    }
    for (player, updated) in updated.into_iter().enumerate() {
        if !updated {
            for kind in 0..6 {
                common_sample(pages, player, kind, None, 0)?;
            }
        }
    }
    let mut updated = [false; 10];
    let mut input = 0;
    while input < motions.len() {
        let sample = &motions[input];
        let player = sample.player as usize;
        if player >= 10 {
            return Err(HidError::Invalid("invalid motion player"));
        }
        updated[player] = true;
        if player != 9 && state.styles[player] != 0 {
            let style = state.styles[player];
            let selected = six_kind(style, false);
            motion_sample(pages, player, selected, Some(sample), true)?;
            for kind in [0, 1, 2, 4, 5] {
                if kind != selected {
                    motion_sample(pages, player, kind, None, false)?;
                }
            }
            if style == 4 {
                input += 1;
                if input >= motions.len() {
                    return Ok(());
                }
                let right = &motions[input];
                let right_player = right.player as usize;
                if right_player < 9 && state.styles[right_player] != 0 {
                    motion_sample(
                        pages,
                        right_player,
                        six_kind(state.styles[right_player], true),
                        Some(right),
                        true,
                    )?;
                } else if right_player >= 10 {
                    return Err(HidError::Invalid("invalid paired motion player"));
                }
            } else {
                motion_sample(pages, player, 3, None, true)?;
            }
        }
        input += 1;
    }
    for (player, updated) in updated.into_iter().enumerate() {
        if !updated {
            for kind in 0..6 {
                motion_sample(pages, player, kind, None, true)?;
            }
        }
    }
    Ok(())
}

impl crate::applet::seams::NpadAssignment for HidState {
    fn validate(&self, min: i32, max: i32, accepted: u32) -> crate::applet::seams::NpadValidation {
        let state = self.state.lock().unwrap();
        let mut count = 0;
        let mut primary = 9;
        for player in 0..9 {
            // The style the game sees, which may differ from the configured
            // one: a Joy-Con pair plays as a Pro Controller where a game
            // takes only those.
            if state.styles[player] & accepted != 0 && state.supported_players[player] {
                count += 1;
                if primary == 9 {
                    primary = player as u32;
                }
            }
        }
        crate::applet::seams::NpadValidation {
            valid: count >= min && count <= max && primary != 9,
            configured_count: count,
            primary_index: primary,
        }
    }
    fn supported_players(&self) -> Vec<u32> {
        self.state
            .lock()
            .unwrap()
            .supported_players
            .iter()
            .enumerate()
            .filter_map(|(i, &yes)| yes.then_some(i as u32))
            .collect()
    }
}
