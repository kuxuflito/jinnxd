//! One-time conversion of per-player profiles into setups and a player order.
//! It runs while no setups are saved; `input.profiles` and `input.assignments`
//! are left unchanged.
use super::{identity, setups::Setup};
use crate::native_input::{ControllerInfo, InputProfile};
use jinnxd_common::input::ControllerStyle;
use serde_json::{Value, json};

/// Players in order (Player 1 … Player 8, then Handheld). Each profile becomes
/// a setup for its controller's identity, found among `connected` by driver
/// ID, or its model from the driver ID when it isn't connected. The first
/// player's profile wins when two players resolve to one identity. A Handheld
/// profile's type becomes a Joy-Con pair: handheld play is a place, not a
/// type. Each gamepad joins the order once, at its first player; the keyboard
/// has a setup but no place. Profiles that can't be identified are skipped.
pub(super) fn convert(
    profiles: &[InputProfile],
    connected: &[ControllerInfo],
) -> (Vec<Value>, Vec<String>) {
    let mut sorted: Vec<&InputProfile> = profiles.iter().collect();
    sorted.sort_by_key(|profile| profile.player);
    let mut setups: Vec<(String, Value)> = Vec::new();
    let mut order = Vec::new();
    let mut placed: Vec<&str> = Vec::new();
    for profile in sorted {
        let identity = if profile.keyboard {
            Some(identity::KEYBOARD.to_owned())
        } else {
            connected
                .iter()
                .find(|c| !c.keyboard() && c.id == profile.id && identity::is_valid(&c.identity))
                .map(|c| c.identity.clone())
                .or_else(|| identity::from_driver_id(&profile.id))
        };
        let Some(identity) = identity.filter(|identity| !identity.is_empty()) else {
            log::warn!(target: "Configuration", "Controller conversion: player {}'s controller has no identity; skipped.", profile.player + 1);
            continue;
        };
        let mut body = Setup::body(profile);
        if profile.style == ControllerStyle::Handheld {
            body["controller_type"] = json!(ControllerStyle::JoyPair.bits());
        }
        match setups.iter().find(|(saved, _)| *saved == identity) {
            None => setups.push((identity.clone(), body)),
            // Identical controllers without a serial number share their
            // model's setup: the first player's wins.
            Some((_, kept)) if *kept != body => {
                log::warn!(target: "Configuration", "Controller conversion: player {}'s profile was dropped; {identity} has one setup, an earlier player's, and the mappings differ.", profile.player + 1);
            }
            Some(_) => {}
        }
        if !profile.keyboard && !placed.contains(&profile.id.as_str()) {
            placed.push(&profile.id);
            order.push(identity);
        }
    }
    let setups = setups
        .into_iter()
        .map(|(identity, config)| json!({"identity": identity, "config": config}))
        .collect();
    (setups, order)
}
