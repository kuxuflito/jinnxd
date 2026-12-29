use super::*;
use crate::{
    frontend::services::{
        AvatarSource, AvatarView, Event, PickerOperation, SendError, ServicePort,
    },
    input::Input,
};
use std::sync::{Arc, Mutex};

const SECOND_USER: UserId = UserId([2, 0]);
const THIRD_USER: UserId = UserId([3, 0]);

#[derive(Default)]
struct Port(Mutex<Vec<Command>>);
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.0.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    /// The last request and its operation.
    fn last(&self) -> (u64, UsersOperation) {
        match self.0.lock().unwrap().last().cloned() {
            Some(Command::Users { request, operation }) => (request, operation),
            other => panic!("no users request: {other:?}"),
        }
    }
    fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

fn card(id: UserId, plays: bool) -> UserCard {
    UserCard {
        id,
        name: format!("User {}", id.0[0]),
        picture: Arc::from([]),
        plays,
        deletable: id != UserId::DEFAULT && !plays,
    }
}
fn listing(users: Vec<UserCard>, can_add: bool) -> UsersEvent {
    UsersEvent::Users(UsersView { users, can_add })
}
fn avatar(source: AvatarSource) -> AvatarView {
    AvatarView {
        picker: 0,
        name: "User 2".into(),
        source,
        switch: Vec::new(),
        switch_chosen: None,
        styles: vec!["Bottts", "Pixel art"],
        style_svgs: vec![Arc::from("<svg/>"), Arc::from("<svg/>")],
        style: 1,
        picture: None,
        file_name: String::new(),
        backgrounds: &[0xff0000, 0x00ff00],
        background: 0,
    }
}
fn screens() -> (UsersScreens, Arc<Port>) {
    let port = Arc::new(Port::default());
    let mut users = UsersScreens::new();
    users.connect(Some(port.clone()));
    (users, port)
}
fn answer(users: &mut UsersScreens, port: &Port, result: Result<UsersDone, String>) {
    let (request, _) = port.last();
    users.event(UsersEvent::Done { request, result });
}
/// Answers the last request, an opening, with a picker it opened.
fn opened(users: &mut UsersScreens, port: &Port) -> u64 {
    let (request, _) = port.last();
    let view = AvatarView {
        picker: request,
        ..avatar(AvatarSource::Generated)
    };
    users.event(UsersEvent::Done {
        request,
        result: Ok(UsersDone::Picker(view)),
    });
    request
}
fn page(users: &UsersScreens) -> (Page, usize) {
    let page = users.page.as_ref().expect("page");
    (page.page, page.focus)
}
fn type_name(keyboard: &mut Keyboard, name: &str) {
    keyboard.input(&Input::Text(name.into()));
}

#[test]
fn cards_wrap_into_rows_of_five_from_the_fifth_card() {
    assert_eq!(move_in_cards(Action::Down, 1, 4), None);
    assert_eq!(move_in_cards(Action::Right, 3, 4), Some(3));
    assert_eq!(move_in_cards(Action::Down, 2, 7), Some(6));
    assert_eq!(move_in_cards(Action::Down, 4, 7), Some(6));
    assert_eq!(move_in_cards(Action::Down, 6, 7), None);
    assert_eq!(move_in_cards(Action::Up, 6, 7), Some(1));
    assert_eq!(move_in_cards(Action::Up, 1, 7), Some(1));
}

#[test]
fn users_open_on_player_and_delete_focuses_cancel() {
    let (mut users, port) = screens();
    users.open();
    assert!(matches!(port.last().1, UsersOperation::Open));
    // Before the first view only a disabled Add user shows.
    assert_eq!(users.page_count(), 1);
    users.act(Action::Accept);
    assert!(users.naming.is_none());
    let view = vec![
        card(UserId::DEFAULT, false),
        card(SECOND_USER, true),
        card(THIRD_USER, false),
    ];
    users.event(listing(view.clone(), true));
    assert_eq!(page(&users), (Page::List, 1));

    users.act(Action::Right);
    users.act(Action::Accept);
    assert_eq!(page(&users), (Page::User(THIRD_USER), PLAY_ROW));
    for _ in 0..3 {
        users.act(Action::Down);
    }
    users.act(Action::Accept);
    assert_eq!(page(&users), (Page::Confirm(THIRD_USER), 1));
    users.act(Action::Back);
    assert_eq!(page(&users), (Page::User(THIRD_USER), DELETE_ROW));
    let sent = port.count();
    users.act(Action::Accept);
    users.act(Action::Accept);
    assert_eq!(port.count(), sent, "Cancel deletes nothing");
    users.act(Action::Accept);
    users.act(Action::Left);
    users.act(Action::Accept);
    assert!(matches!(port.last().1, UsersOperation::Delete(THIRD_USER)));

    // Saves follows Avatar for a user who can't be deleted, and wraps to Play.
    users.act(Action::Back);
    users.act(Action::Left);
    users.act(Action::Accept);
    assert_eq!(page(&users), (Page::User(SECOND_USER), PLAY_ROW));
    users.act(Action::Up);
    assert_eq!(page(&users).1, saves_row(Some(&view[1])));
    assert_eq!(users.act(Action::Accept), Some(Effect::Saves(SECOND_USER)));

    // The user gone, the page returns to the list on who plays.
    users.event(listing(vec![card(UserId::DEFAULT, true)], true));
    assert_eq!(page(&users), (Page::List, 0));
}

#[test]
fn adding_names_then_picks_and_lands_on_the_new_user() {
    let (mut users, port) = screens();
    users.open();
    users.event(listing(vec![card(UserId::DEFAULT, true)], true));
    users.act(Action::Right);
    users.act(Action::Accept);
    // B on the keyboard creates nothing and returns to Add user.
    let sent = port.count();
    users.act(Action::Back);
    assert!(users.naming.is_none());
    assert_eq!((port.count(), page(&users)), (sent, (Page::List, 1)));

    users.act(Action::Accept);
    let keyboard = users.keyboard_mut(false).expect("keyboard");
    users_submit(keyboard, "   ");
    assert!(users.naming.is_some(), "a blank name is not submitted");
    type_name(users.keyboard_mut(false).unwrap(), " User 2 ");
    users.act(Action::Submit);
    let (_, operation) = port.last();
    assert!(
        matches!(operation, UsersOperation::OpenPicker(PickerFor::NewUser(name)) if name == "User 2")
    );
    opened(&mut users, &port);
    assert_eq!(page(&users).0, Page::Avatar(None));
    assert!(users.group_keys(false));

    users.act(Action::Down);
    users.act(Action::Down);
    users.act(Action::Right);
    users.act(Action::Accept);
    assert!(matches!(
        port.last().1,
        UsersOperation::Use {
            source: AvatarSource::Generated,
            ..
        }
    ));
    users.event(listing(
        vec![card(UserId::DEFAULT, true), card(SECOND_USER, false)],
        true,
    ));
    answer(&mut users, &port, Ok(UsersDone::Saved(SECOND_USER)));
    assert!(users.picker.is_none());
    assert_eq!(page(&users), (Page::List, 1));
}

fn users_submit(keyboard: &mut Keyboard, name: &str) {
    type_name(keyboard, name);
    assert_eq!(keyboard.act(Action::Submit), None);
}

#[test]
fn picker_failure_shows_on_users_and_back_returns_to_users() {
    let (mut users, port) = screens();
    users.open();
    users.event(listing(vec![card(UserId::DEFAULT, true)], true));
    users.act(Action::Accept);
    users.act(Action::Down);
    users.act(Action::Down);
    users.act(Action::Accept);
    answer(&mut users, &port, Err("Not enough space.".into()));
    assert!(users.page.as_ref().unwrap().error.is_some());
    users.act(Action::Accept);
    opened(&mut users, &port);
    assert_eq!(page(&users).0, Page::Avatar(Some(UserId::DEFAULT)));
    users.act(Action::Back);
    assert!(matches!(port.last().1, UsersOperation::ClosePicker(_)));
    assert_eq!(page(&users), (Page::User(UserId::DEFAULT), AVATAR_ROW));
}

fn request(mode: UserSelectMode, invalid: Vec<UserId>, skip: bool) -> UserSelectRequest {
    UserSelectRequest {
        mode,
        invalid_users: invalid,
        permit_creation: true,
        show_skip: skip,
    }
}
const ID: UiRequestId = UiRequestId {
    guest: 1,
    serial: 1,
    generation: 1,
};
fn prompt_focus(users: &UsersScreens) -> usize {
    users.prompt.as_ref().expect("prompt").focus
}

#[test]
fn user_select_starts_selectable_and_skip_keeps_column() {
    let (mut users, _port) = screens();
    let all: Vec<_> = (1..=6).map(|n| card(UserId([n, 0]), n == 2)).collect();
    users.event(listing(all, true));
    let invalid = request(UserSelectMode::Select, vec![UserId([2, 0])], true);
    users.follow_prompt(Some((ID, &invalid)));
    assert_eq!(prompt_focus(&users), 0, "the player is invalid");
    users.prompt_act(Action::Accept);
    assert_eq!(
        users.take_answer(),
        Some((ID, UserSelection::Selected(UserId([1, 0]))))
    );

    let next = UiRequestId { serial: 2, ..ID };
    let select = request(UserSelectMode::Select, Vec::new(), true);
    users.follow_prompt(Some((next, &select)));
    assert_eq!(prompt_focus(&users), 1);
    users.prompt_act(Action::Down);
    assert_eq!(prompt_focus(&users), 6);
    users.prompt_act(Action::Down);
    assert_eq!(prompt_focus(&users), 7, "Skip after the cards and Add user");
    users.prompt_act(Action::Up);
    assert_eq!(prompt_focus(&users), 6);
    users.prompt_act(Action::Down);
    users.prompt_act(Action::Accept);
    assert_eq!(users.take_answer(), Some((next, UserSelection::Skipped)));
}

#[test]
fn add_keyboard_back_returns_and_full_creator_cancels() {
    let (mut users, port) = screens();
    users.event(listing(vec![card(UserId::DEFAULT, true)], true));
    users.follow_prompt(Some((
        ID,
        &request(UserSelectMode::Select, Vec::new(), false),
    )));
    users.prompt_act(Action::Right);
    users.prompt_act(Action::Accept);
    assert!(users.keyboard(true).is_some());
    users.prompt_act(Action::Back);
    assert_eq!(prompt_focus(&users), 1);
    assert!(users.take_answer().is_none());
    users.prompt_act(Action::Back);
    assert_eq!(users.take_answer(), Some((ID, UserSelection::Cancelled)));

    users.follow_prompt(None);
    users.event(listing(vec![card(UserId::DEFAULT, true)], false));
    let sent = port.count();
    users.follow_prompt(Some((
        ID,
        &request(UserSelectMode::Create, Vec::new(), false),
    )));
    assert_eq!(users.take_answer(), Some((ID, UserSelection::Cancelled)));
    assert!(!users.prompt_shown());
    assert_eq!(port.count(), sent);
}

#[test]
fn the_icon_editor_answers_with_its_user_once_use_saves() {
    let (mut users, port) = screens();
    users.event(listing(
        vec![card(UserId::DEFAULT, true), card(SECOND_USER, false)],
        true,
    ));
    users.follow_prompt(Some((
        ID,
        &request(UserSelectMode::IconEditor(SECOND_USER), Vec::new(), false),
    )));
    assert!(matches!(
        port.last().1,
        UsersOperation::OpenPicker(PickerFor::User(SECOND_USER))
    ));
    opened(&mut users, &port);
    assert!(users.group_keys(true) && !users.group_keys(false));
    users.prompt_act(Action::Down);
    users.prompt_act(Action::Down);
    users.prompt_act(Action::Right);
    users.prompt_act(Action::Accept);
    answer(&mut users, &port, Ok(UsersDone::Saved(SECOND_USER)));
    assert_eq!(
        users.take_answer(),
        Some((ID, UserSelection::Selected(SECOND_USER)))
    );
}

#[test]
fn the_picker_cycles_sources_and_use_waits_for_a_preview() {
    let mut picker = Picker::new(avatar(AvatarSource::Generated));
    assert_eq!(picker.focus(), 1, "the chosen style");
    assert_eq!(
        picker.act(Action::NextGroup),
        Some(Outcome::Operation(PickerOperation::Source(
            AvatarSource::ImageFile
        )))
    );
    picker.act(Action::Down);
    assert_eq!(picker.act(Action::Accept), None, "no image yet");
    picker.act(Action::Up);
    assert_eq!(picker.act(Action::Accept), Some(Outcome::ChooseFile));
    picker.update(AvatarView {
        picture: Some(Arc::from([0xff, 0xd8])),
        file_name: "picture.png".into(),
        ..avatar(AvatarSource::ImageFile)
    });
    picker.act(Action::Down);
    assert_eq!(
        picker.act(Action::Accept),
        Some(Outcome::Use(AvatarSource::ImageFile))
    );
    assert_eq!(
        picker.act(Action::NextGroup),
        Some(Outcome::Operation(PickerOperation::Source(
            AvatarSource::Switch
        )))
    );
    // Without firmware avatars Switch offers only a disabled Use.
    assert_eq!(picker.focus(), 0);
    assert_eq!(picker.act(Action::Accept), None);
    assert_eq!(
        picker.act(Action::PreviousGroup),
        Some(Outcome::Operation(PickerOperation::Source(
            AvatarSource::ImageFile
        )))
    );
}

#[test]
fn switch_grid_scrolls_by_row_below_backgrounds() {
    let mut view = avatar(AvatarSource::Switch);
    view.switch = (0..20u8).map(|n| Arc::from([n])).collect();
    view.switch_chosen = Some(19);
    view.picture = Some(Arc::from([1]));
    let mut picker = Picker::new(view);
    let pick = |picker: &mut Picker| match picker.act(Action::Accept) {
        Some(Outcome::Operation(PickerOperation::PickSwitch(index))) => index,
        other => panic!("not a tile: {other:?}"),
    };
    // Rows: two swatches, Use, then the last two grid rows.
    assert_eq!(picker.focus(), 2 + 1 + 6 + 1);
    assert_eq!(pick(&mut picker), 19);
    picker.act(Action::Up);
    picker.act(Action::Up);
    assert_eq!(pick(&mut picker), 7, "one row scrolled back");
    picker.act(Action::Up);
    picker.act(Action::Up);
    assert_eq!(picker.focus(), 2, "Use, the grid at its top");
    for _ in 0..3 {
        picker.act(Action::Down);
    }
    assert_eq!(pick(&mut picker), 12, "one row scrolled down");
}

#[test]
fn late_prompt_picker_closes_without_closing_page_picker() {
    let (mut users, port) = screens();
    users.open();
    users.event(listing(vec![card(UserId::DEFAULT, true)], true));
    users.act(Action::Accept);
    users.act(Action::Down);
    users.act(Action::Down);
    users.act(Action::Accept);
    let page_picker = opened(&mut users, &port);
    // A game's Select a user over the page adds a user, then backs out of
    // the wait before the services open its picker.
    users.follow_prompt(Some((
        ID,
        &request(UserSelectMode::Select, Vec::new(), false),
    )));
    users.prompt_act(Action::Right);
    users.prompt_act(Action::Accept);
    type_name(users.keyboard_mut(true).unwrap(), "X");
    users.prompt_act(Action::Submit);
    users.prompt_act(Action::Back);
    let late = opened(&mut users, &port);
    assert!(matches!(port.last().1, UsersOperation::ClosePicker(picker) if picker == late));
    users.prompt_act(Action::Back);
    users.follow_prompt(None);
    // The page's picker still names its own.
    assert_eq!(page(&users).0, Page::Avatar(Some(UserId::DEFAULT)));
    users.act(Action::Down);
    users.act(Action::Down);
    users.act(Action::Right);
    users.act(Action::Accept);
    assert!(matches!(
        port.last().1,
        UsersOperation::Use { picker, .. } if picker == page_picker
    ));
}
