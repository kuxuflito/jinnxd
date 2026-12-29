use super::*;
use crate::native_input::{ControllerInfo, KEYBOARD_ID, Playing};

fn controller(id: &str) -> ConnectedController {
    ConnectedController {
        info: ControllerInfo {
            id: id.into(),
            name: format!("Pad {id}"),
            vendor_id: None,
            identity: String::new(),
            model_identity: String::new(),
        },
        playing: None,
    }
}
fn roster(pads: &[&str]) -> Vec<ConnectedController> {
    std::iter::once(KEYBOARD_ID)
        .chain(pads.iter().copied())
        .map(controller)
        .collect()
}
fn request(minimum: i32, maximum: i32) -> ControllerSupportRequest {
    ControllerSupportRequest {
        min_players: minimum,
        max_players: maximum,
        single_mode: false,
        supported_styles: ControllerStyle::Pro.bits() | ControllerStyle::JoyPair.bits(),
        supported_players: Vec::new(),
        docked: true,
        identification_colors: Vec::new(),
        explain_texts: Vec::new(),
    }
}
fn order(applet: &ControllerApplet, roster: &[ConnectedController]) -> Vec<String> {
    applet
        .players(roster)
        .into_iter()
        .map(|player| player.info.id)
        .collect()
}
const ID: UiRequestId = UiRequestId {
    guest: 1,
    serial: 1,
    generation: 0,
};

#[test]
fn joins_fill_free_slots_and_continue_waits_for_the_minimum() {
    let roster = roster(&["a", "b", "c"]);
    let mut applet = ControllerApplet::game(ID, &request(2, 4), "Game", &roster);
    // Opening without the minimum focuses Use keyboard; Continue does nothing.
    assert_eq!(applet.focus(), 4 + 1);
    applet.act(Action::Left, &roster);
    assert_eq!(applet.act(Action::Accept, &roster), None);
    applet.joined("b", &roster);
    applet.joined("b", &roster);
    assert_eq!(applet.act(Action::Accept, &roster), None);
    applet.joined("a", &roster);
    assert_eq!(applet.act(Action::Accept, &roster), Some(Outcome::Apply));
    assert_eq!(order(&applet, &roster), ["b", "a"]);
    let joined = applet.players(&roster);
    assert!(
        joined
            .iter()
            .all(|player| player.style == ControllerStyle::Pro)
    );
}

#[test]
fn picked_controller_swaps_slots_and_x_frees_slot() {
    let roster = roster(&["a", "b", "c"]);
    let mut applet = ControllerApplet::game(ID, &request(0, 3), "Game", &roster);
    for pad in ["a", "b", "c"] {
        applet.joined(pad, &roster);
    }
    applet.act(Action::Up, &roster);
    assert_eq!(applet.focus(), 0);
    for action in [Action::Accept, Action::Right] {
        applet.act(action, &roster);
    }
    applet.roster_changed(&roster);
    assert!(applet.swap.is_some(), "an unchanged roster keeps the slide");
    for action in [Action::Right, Action::Accept] {
        applet.act(action, &roster);
    }
    assert_eq!(order(&applet, &roster), ["b", "c", "a"]);
    assert_eq!(applet.focus(), 2);
    applet.act(Action::X, &roster);
    assert_eq!(order(&applet, &roster), ["b", "c"]);
    assert_eq!(applet.act(Action::Back, &roster), Some(Outcome::Cancel));
}

#[test]
fn reorder_has_a_slot_per_connected_controller_in_join_order() {
    let mut roster = roster(&["a", "b"]);
    let mut applet = ControllerApplet::reorder(&roster);
    // Done is focused and enabled from the start.
    assert_eq!(applet.focus(), 2);
    applet.joined("b", &roster);
    applet.joined("a", &roster);
    roster.push(controller("c"));
    applet.roster_changed(&roster);
    assert_eq!(applet.focus(), 3, "the focus stays on Done");
    assert_eq!(applet.act(Action::Accept, &roster), Some(Outcome::Apply));
    assert_eq!(order(&applet, &roster), ["b", "a"]);
    // A controller that joined here leaves its slot when it disconnects.
    roster.retain(|c| c.info.id != "b");
    applet.roster_changed(&roster);
    assert_eq!(order(&applet, &roster), ["a"]);
}

#[test]
fn playing_controller_keeps_card_after_join_and_disconnect() {
    let mut roster = roster(&["a", "b", "c"]);
    for (player, pad) in roster.iter_mut().skip(1).enumerate() {
        pad.playing = Some(Playing {
            player: player as u32 + 1,
            style: ControllerStyle::Pro,
        });
    }
    // Two slots: c plays as Player 3 and isn't shown.
    let mut applet = ControllerApplet::game(ID, &request(0, 2), "Game", &roster);
    assert_eq!(order(&applet, &roster), ["a", "b"]);
    applet.act(Action::Up, &roster);
    assert_eq!(applet.focus(), 0);
    applet.act(Action::X, &roster);
    applet.joined("c", &roster);
    roster.retain(|controller| controller.info.id != "c");
    applet.roster_changed(&roster);
    let slot = applet.assignment.slots()[0].as_ref().unwrap();
    assert_eq!(slot.device, "c");
    assert!(!slot.connected);
}
