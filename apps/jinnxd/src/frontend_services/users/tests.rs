use super::*;
use jinnxd_host::frontend::services::{AvatarSource, PickerOperation};

struct Fixture {
    root: std::path::PathBuf,
    accounts: Arc<AccountStore>,
    users: Users,
    resources: Arc<Resources>,
    requests: u64,
    /// The last picker opened.
    picker: u64,
}
impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("users-{name}-{}", std::process::id()));
        let accounts = Arc::new(AccountStore::open(&root.join("system"), None).unwrap());
        let users = Users::new(accounts.clone(), &root).unwrap();
        Self {
            root,
            accounts,
            users,
            resources: Arc::new(Resources::default()),
            requests: 0,
            picker: 0,
        }
    }
    fn run(&mut self, operation: UsersOperation) -> std::result::Result<UsersDone, String> {
        let context = Context {
            resources: &self.resources,
            avatars: &|| None,
        };
        self.requests += 1;
        let done = self.users.operate(self.requests, operation, &context);
        if let Ok(UsersDone::Picker(view)) = &done {
            self.picker = view.picker;
        }
        done
    }
    fn pick(&mut self, operation: PickerOperation) -> std::result::Result<UsersDone, String> {
        let picker = self.picker;
        self.run(UsersOperation::Picker { picker, operation })
    }
    fn save(&mut self, source: AvatarSource) -> std::result::Result<UsersDone, String> {
        let picker = self.picker;
        self.run(UsersOperation::Use { picker, source })
    }
    fn add(&mut self, name: &str) -> UserId {
        self.run(UsersOperation::OpenPicker(PickerFor::NewUser(name.into())))
            .unwrap();
        self.pick(PickerOperation::PickFile(self.image())).unwrap();
        match self.save(AvatarSource::ImageFile) {
            Ok(UsersDone::Saved(user)) => user,
            other => panic!("not saved: {other:?}"),
        }
    }
    /// A 3 × 2 PNG with a transparent column.
    fn image(&self) -> std::path::PathBuf {
        let path = self.root.join("picture.png");
        let mut encoded = Vec::new();
        let mut encoder = png::Encoder::new(&mut encoded, 3, 2);
        encoder.set_color(png::ColorType::Rgba);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(
                &[[255, 0, 0, 255], [0, 0, 0, 0], [0, 0, 255, 255]]
                    .concat()
                    .repeat(2),
            )
            .unwrap();
        writer.finish().unwrap();
        std::fs::write(&path, encoded).unwrap();
        path
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn added_user_follows_default_with_trimmed_name_and_picture() {
    let mut f = Fixture::new("add");
    let added = f.add("  Noor ");
    let view = f.users.view(&f.resources);
    let ids: Vec<_> = view.users.iter().map(|user| user.id).collect();
    assert_eq!(ids, [UserId::DEFAULT, added]);
    assert_eq!(view.users[1].name, "Noor");
    assert_eq!(&view.users[1].picture[..2], &[0xff, 0xd8]);
    assert!(view.users[0].plays && !view.users[0].deletable);
    assert!(view.users[1].deletable && view.can_add);
}

#[test]
fn trimmed_names_are_validated_and_ninth_user_is_refused() {
    let mut f = Fixture::new("limits");
    for name in ["   ", &"界".repeat(11)] {
        let opened = f.run(UsersOperation::OpenPicker(PickerFor::NewUser(name.into())));
        assert_eq!(opened.unwrap_err(), SAVE_FAILED);
    }
    let unknown = f.run(UsersOperation::OpenPicker(PickerFor::User(UserId([7, 7]))));
    assert_eq!(unknown.unwrap_err(), AVATAR_OPEN_FAILED);
    for index in 1..MAX_USERS {
        f.add(&format!("User {index}"));
    }
    assert!(!f.users.view(&f.resources).can_add);
    let ninth = f.run(UsersOperation::OpenPicker(PickerFor::NewUser(
        "Ninth".into(),
    )));
    assert_eq!(ninth.unwrap_err(), SAVE_FAILED);
    let renamed = f.run(UsersOperation::Rename {
        user: UserId::DEFAULT,
        name: format!(" {} ", "界".repeat(10)),
    });
    assert!(renamed.is_ok());
    assert_eq!(f.users.view(&f.resources).users[0].name, "界".repeat(10));
}

#[test]
fn running_guest_holds_player_choice_and_refuses_deletion() {
    let mut f = Fixture::new("running");
    let second = f.add("Second");
    let mut lease = f
        .resources
        .acquire(
            super::super::lease::Target::new(7, std::path::Path::new("game.nro")).unwrap(),
            super::super::lease::LaunchPurpose::Guest,
        )
        .unwrap();
    lease.prepared();
    f.run(UsersOperation::Play(second)).unwrap();
    assert_eq!(f.users.pending, Some(second));
    assert_ne!(f.accounts.last_opened_user(), Some(second));
    let view = f.users.view(&f.resources);
    assert!(view.users[1].plays);
    assert!(view.users.iter().all(|user| !user.deletable));
    assert_eq!(
        f.run(UsersOperation::Delete(second)).unwrap_err(),
        DELETE_FAILED
    );
    drop(lease);
    f.users.apply_pending(&f.resources).unwrap();
    assert_eq!(f.accounts.last_opened_user(), Some(second));
    assert_eq!(
        f.run(UsersOperation::Delete(UserId::DEFAULT)).unwrap_err(),
        DELETE_FAILED
    );
}

#[test]
fn deleting_another_user_keeps_who_plays() {
    let mut f = Fixture::new("delete");
    let second = f.add("Second");
    let third = f.add("Third");
    f.run(UsersOperation::Play(second)).unwrap();
    f.run(UsersOperation::Delete(third)).unwrap();
    assert!(!f.accounts.contains(third));
    assert_eq!(f.accounts.last_opened_user(), Some(second));
}

#[test]
fn picker_tracks_choices_and_uses_generated_without_firmware() {
    let mut f = Fixture::new("picker");
    let Ok(UsersDone::Picker(view)) =
        f.run(UsersOperation::OpenPicker(PickerFor::User(UserId::DEFAULT)))
    else {
        panic!("no picker");
    };
    assert_eq!(view.source, AvatarSource::Generated);
    assert!(view.switch.is_empty());
    assert_eq!(view.style_svgs.len(), view.styles.len());
    let Ok(UsersDone::Picker(view)) = f.pick(PickerOperation::Background(3)) else {
        panic!("no picker");
    };
    assert_eq!(view.background, 3);
    let Ok(UsersDone::Picker(shuffled)) = f.pick(PickerOperation::Shuffle) else {
        panic!("no picker");
    };
    assert_ne!(shuffled.style_svgs, view.style_svgs);
    let unreadable = f.root.join("not-a-picture.png");
    std::fs::write(&unreadable, b"text").unwrap();
    let read = f.pick(PickerOperation::PickFile(unreadable));
    assert_eq!(read.unwrap_err(), READ_FAILED);
    let image = f.image();
    let Ok(UsersDone::Picker(view)) = f.pick(PickerOperation::PickFile(image)) else {
        panic!("no picker");
    };
    assert_eq!(
        (view.source, view.file_name.as_str()),
        (AvatarSource::ImageFile, "picture.png")
    );
    assert!(view.picture.is_some());
    let saved = f.save(AvatarSource::Generated);
    assert!(matches!(saved, Ok(UsersDone::Saved(UserId::DEFAULT))));
    let closed = f.pick(PickerOperation::Shuffle);
    assert_eq!(closed.unwrap_err(), AVATAR_OPEN_FAILED);
}

#[test]
fn a_replaced_picker_takes_no_operations_and_closes_only_itself() {
    let mut f = Fixture::new("identity");
    f.run(UsersOperation::OpenPicker(PickerFor::User(UserId::DEFAULT)))
        .unwrap();
    let page = f.picker;
    f.run(UsersOperation::OpenPicker(PickerFor::NewUser("X".into())))
        .unwrap();
    let prompt = f.picker;
    // The replaced picker's close leaves the open one.
    f.run(UsersOperation::ClosePicker(page)).unwrap();
    assert!(f.pick(PickerOperation::Shuffle).is_ok());
    f.run(UsersOperation::ClosePicker(prompt)).unwrap();
    // The page's Use no longer reaches a picker: no user "X" is created.
    f.picker = page;
    assert_eq!(f.save(AvatarSource::Generated).unwrap_err(), SAVE_FAILED);
    assert_eq!(
        f.pick(PickerOperation::Shuffle).unwrap_err(),
        AVATAR_OPEN_FAILED
    );
    assert_eq!(f.users.view(&f.resources).users.len(), 1);
}

#[test]
fn the_view_look_changes_with_every_write_and_only_then() {
    let mut f = Fixture::new("look");
    let before = f.users.view_look(&f.resources);
    assert_eq!(f.users.view_look(&f.resources), before);
    f.run(UsersOperation::Rename {
        user: UserId::DEFAULT,
        name: "Noor".into(),
    })
    .unwrap();
    let renamed = f.users.view_look(&f.resources);
    assert_ne!(renamed, before);
    f.run(UsersOperation::OpenPicker(PickerFor::User(UserId::DEFAULT)))
        .unwrap();
    f.save(AvatarSource::Generated).unwrap();
    assert_ne!(f.users.view_look(&f.resources), renamed);
}
