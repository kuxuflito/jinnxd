use super::*;

fn keyboard() -> ControllerInfo {
    ControllerInfo::keyboard_device()
}
/// A Pro Controller with serial `serial`, connected as driver ID `id`.
fn pad(id: &str, serial: &str) -> ControllerInfo {
    ControllerInfo {
        id: id.into(),
        name: format!("Pad {serial}"),
        vendor_id: Some(0x057e),
        identity: identity::of(0x057e, 0x2009, Some(serial)),
        model_identity: identity::model(0x057e, 0x2009),
    }
}
fn saved(order: &[&ControllerInfo]) -> ControllerSettings {
    ControllerSettings::Saved {
        setups: Vec::new(),
        order: order.iter().map(|c| c.identity.clone()).collect(),
    }
}
/// (driver ID, input player, type) of each player.
fn players(seats: &Seats) -> Vec<(String, u32, ControllerStyle)> {
    seats
        .profiles()
        .into_iter()
        .map(|p| (p.id, p.player, p.style))
        .collect()
}

#[test]
fn a_saved_controller_that_is_away_leaves_no_gap_outside_a_game() {
    let (friend, own) = (pad("1-a", "F"), pad("0-a", "A"));
    let (mut seats, seated) = Seats::start(
        &saved(&[&friend, &own]),
        &[],
        vec![keyboard(), own.clone()],
        true,
    );
    assert!(seated.save.is_none(), "the order is unchanged");
    // Yesterday's friend's pad is not connected: the user's pad is Player 1,
    // and the keyboard doesn't play.
    assert_eq!(
        players(&seats),
        [("0-a".into(), 0, ControllerStyle::JoyPair)]
    );
    // The friend's place stays in the order for when it comes back.
    let seated = seats.update(vec![keyboard(), own, friend]);
    assert!(seated.save.is_none());
    assert_eq!(
        players(&seats)
            .into_iter()
            .map(|(id, player, _)| (id, player))
            .collect::<Vec<_>>(),
        [("1-a".into(), 0), ("0-a".into(), 1)]
    );
    // With no pad at all the keyboard plays as Player 1.
    seats.update(vec![keyboard()]);
    assert_eq!(players(&seats), [("0".into(), 0, ControllerStyle::JoyPair)]);
}

#[test]
fn a_reorder_keeps_every_saved_controller_in_the_order() {
    let known: Vec<ControllerInfo> = (0..10)
        .map(|n| pad(&format!("{n}-x"), &n.to_string()))
        .collect();
    let order: Vec<&ControllerInfo> = known.iter().collect();
    let connected = vec![keyboard(), pad("0-x", "9"), pad("1-x", "4")];
    let (mut seats, _) = Seats::start(&saved(&order), &[], connected, true);
    let saved = seats
        .reorder(
            &[
                ("0-x".into(), ControllerStyle::Pro),
                ("1-x".into(), ControllerStyle::Pro),
            ],
            false,
        )
        .unwrap();
    // Ten saved controllers, two connected: the joined lead and nobody's
    // place is dropped.
    let expected: Vec<String> = [9, 4, 0, 1, 2, 3, 5, 6, 7, 8]
        .iter()
        .map(|n| known[*n].identity.clone())
        .collect();
    assert_eq!(saved, expected);
}

#[test]
fn built_in_pad_stays_handheld_undocked_through_reorder() {
    let deck = pad("0-d", "deck");
    let (mut seats, _) = Seats::start(&saved(&[]), &[], vec![keyboard(), deck.clone()], false);
    let handheld = [("0-d".into(), HANDHELD_PLAYER, ControllerStyle::Handheld)];
    assert_eq!(players(&seats), handheld);
    seats.reorder(&[("0-d".into(), ControllerStyle::Pro)], false);
    assert_eq!(players(&seats), handheld);
    // The pad joins a game's screen as a left Joy-Con while the game accepts
    // Handheld: Player 1 is still the handheld place, and no type is saved.
    seats.game_started();
    let saved = seats.reorder(&[("0-d".into(), ControllerStyle::JoyLeft)], true);
    assert_eq!(saved, Some(vec![deck.identity.clone()]));
    assert_eq!(players(&seats), handheld);
    seats.game_stopped();
    assert_eq!(players(&seats), handheld);
    assert_eq!(
        seats.playing("0-d").unwrap().style,
        ControllerStyle::Handheld
    );
}

#[test]
fn game_reserves_disconnected_seat_and_benches_unjoined_pads() {
    let (a, b, c) = (pad("0-a", "A"), pad("1-a", "B"), pad("2-a", "C"));
    let connected = vec![keyboard(), a.clone(), b.clone(), c.clone()];
    let (mut seats, _) = Seats::start(&saved(&[&a, &b, &c]), &[], connected.clone(), true);
    seats.game_started();
    // The game's own screen: C then A joined; B sits the game out.
    seats.reorder(
        &[
            ("2-a".into(), ControllerStyle::Pro),
            ("0-a".into(), ControllerStyle::Pro),
        ],
        true,
    );
    assert_eq!(seats.playing("2-a").map(|p| p.player), Some(1));
    assert_eq!(seats.playing("1-a"), None);
    // C leaves: its spot is held, and A stays Player 2.
    let seated = seats.update(vec![keyboard(), a.clone(), b.clone()]);
    assert_eq!(seated.disconnected, [1]);
    assert_eq!(seats.playing("0-a").map(|p| p.player), Some(2));
    // C comes back under another driver ID and takes its spot again.
    seats.update(vec![keyboard(), a.clone(), b.clone(), pad("3-a", "C")]);
    assert_eq!(seats.playing("3-a").map(|p| p.player), Some(1));
    // At game stop everyone plays again in the saved order.
    seats.game_stopped();
    assert_eq!(seats.playing("1-a").map(|p| p.player), Some(3));
}

#[test]
fn old_per_player_profiles_become_setups_and_an_order_once() {
    let a = pad("0-a", "A");
    let mut handheld = a.default_profile(8, ControllerStyle::Handheld);
    handheld.name = "Deck".into();
    let keyboard_profile = InputProfile::default_keyboard(0, ControllerStyle::Pro);
    let second = a.default_profile(1, ControllerStyle::Pro);
    let (seats, seated) = Seats::start(
        &ControllerSettings::Convert { order: None },
        &[handheld, keyboard_profile, second],
        vec![keyboard(), a.clone()],
        true,
    );
    let save = seated.save.unwrap();
    // The keyboard has a setup but no place; the pad joins the order once.
    assert_eq!(save.order, std::slice::from_ref(&a.identity));
    let setups = save.setups.unwrap();
    let identities: Vec<_> = setups
        .iter()
        .map(|s| s["identity"].as_str().unwrap())
        .collect();
    assert_eq!(identities, [identity::KEYBOARD, a.identity.as_str()]);
    // Player 2's profile came first in player order, so it wins over the
    // handheld one, whose type would have become a Joy-Con pair.
    assert_eq!(
        setups[1]["config"]["controller_type"],
        ControllerStyle::Pro.bits()
    );
    assert_eq!(players(&seats), [("0-a".into(), 0, ControllerStyle::Pro)]);
}

/// (identity, player, held, sitting out, keyboard) of each row.
fn rows(seats: &Seats) -> Vec<(String, u32, bool, bool, bool)> {
    seats
        .list()
        .rows
        .into_iter()
        .map(|r| (r.identity, r.player, r.held, r.sitting_out, r.keyboard))
        .collect()
}

#[test]
fn the_list_shows_seats_then_who_sits_out_then_the_keyboard() {
    let (a, b, c) = (pad("0-a", "A"), pad("1-a", "B"), pad("2-a", "C"));
    let connected = vec![keyboard(), a.clone(), b.clone(), c.clone()];
    let (mut seats, _) = Seats::start(&saved(&[&a, &b, &c]), &[], connected, true);
    seats.game_started();
    seats.reorder(
        &[
            ("2-a".into(), ControllerStyle::Pro),
            ("0-a".into(), ControllerStyle::Pro),
        ],
        true,
    );
    seats.update(vec![keyboard(), a.clone(), b.clone()]);
    assert_eq!(
        rows(&seats),
        [
            (c.identity.clone(), 1, true, false, false),
            (a.identity.clone(), 2, false, false, false),
            (b.identity.clone(), 0, false, true, false),
            (identity::KEYBOARD.into(), 0, false, false, true),
        ]
    );
    // The held row keeps the name its controller reported.
    assert_eq!(seats.list().rows[0].name, c.name);
}

#[test]
fn pad_without_serial_edits_model_setup_and_shows_name() {
    let mut model = pad("0-m", "M");
    model.identity = model.model_identity.clone();
    let (mut seats, _) = Seats::start(
        &saved(&[&model]),
        &[],
        vec![keyboard(), model.clone()],
        true,
    );
    let row = seats.list().rows[0].clone();
    assert!(row.model);
    assert_eq!(row.name, model.name);
    let change = seats
        .edit(&model.identity, SetupEdit::Name("  Couch  ".into()))
        .unwrap();
    let Some(SetupChange::Saved(body)) = change else {
        panic!("not written: {change:?}");
    };
    assert_eq!(body["name"], "Couch");
    assert_eq!(seats.list().rows[0].name, "Couch");
    assert!(
        seats
            .edit(&model.identity, SetupEdit::Name(" ".into()))
            .is_err()
    );
    assert!(
        seats
            .edit(
                &model.identity,
                SetupEdit::Name("x".repeat(NAME_LENGTH + 1))
            )
            .is_err()
    );
    // A controller not in the list can't be changed.
    let away = pad("9-z", "Z");
    assert!(
        seats
            .edit(&away.identity, SetupEdit::Name("Z".into()))
            .is_err()
    );
}

#[test]
fn a_type_edit_plays_at_once_and_handheld_is_not_a_type() {
    let a = pad("0-a", "A");
    let (mut seats, _) = Seats::start(&saved(&[&a]), &[], vec![keyboard(), a.clone()], true);
    assert!(
        seats
            .edit(&a.identity, SetupEdit::Style(ControllerStyle::Handheld))
            .is_err()
    );
    seats
        .edit(&a.identity, SetupEdit::Style(ControllerStyle::JoyRight))
        .unwrap();
    assert_eq!(seats.list().rows[0].style, ControllerStyle::JoyRight);
    assert_eq!(
        players(&seats),
        [("0-a".into(), 0, ControllerStyle::JoyRight)]
    );
}

#[test]
fn a_reset_forgets_every_setup_and_keeps_players_in_a_game() {
    let (a, b) = (pad("0-a", "A"), pad("1-a", "B"));
    let (mut seats, _) = Seats::start(
        &saved(&[&b, &a]),
        &[],
        vec![keyboard(), a.clone(), b.clone()],
        true,
    );
    seats
        .edit(&a.identity, SetupEdit::Name("Mine".into()))
        .unwrap();
    seats.game_started();
    seats.reset();
    let list = seats.list();
    assert!(!list.damaged);
    assert_eq!(list.rows[1].name, a.name);
    assert_eq!(seats.playing("1-a").map(|p| p.player), Some(1));
}

#[test]
fn setup_keeps_motion_calibration_until_removed() {
    let a = pad("0-a", "A");
    let (mut seats, _) = Seats::start(&saved(&[&a]), &[], vec![keyboard(), a.clone()], true);
    let mut body = seats.setup_body(&a.identity).unwrap();
    body["motion"] = serde_json::json!({"motion_backend": "GamepadDriver", "enable_motion": true,
        "calibration_device_id": "serial:x", "gyro_bias_x": 0.5, "right_gyro_bias_z": -1.0});
    let change = seats.edit(&a.identity, SetupEdit::Body(body)).unwrap();
    let Some(SetupChange::Saved(saved)) = change else {
        panic!("not written: {change:?}");
    };
    assert_eq!(saved["motion"]["calibration_device_id"], "serial:x");
    assert_eq!(saved["motion"]["gyro_bias_x"], 0.5);
    assert_eq!(saved["motion"]["right_gyro_bias_z"], -1.0);
    // Reset to defaults: the controller plays the defaults again.
    assert_eq!(
        seats.edit(&a.identity, SetupEdit::Remove).unwrap(),
        Some(SetupChange::Removed)
    );
    let defaults = seats.setup_body(&a.identity).unwrap();
    assert!(defaults["motion"].get("calibration_device_id").is_none());
    assert!(defaults["motion"].get("gyro_bias_x").is_none());
}
