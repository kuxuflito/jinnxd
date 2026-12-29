//! The users: applies the changes of the Users screens and the guest's user
//! prompts to the account store, and keeps the users view and the one open
//! avatar picker.
mod avatars;
mod firmware;
mod generated;
mod picker;

use super::{lease::Resources, store::Result};
use jinnxd_filesystem::{EmulatedStorage, FileSystem, SaveAccessError, SaveRepository};
use jinnxd_host::frontend::services::{
    PickerFor, PlayingUser, UserCard, UsersDone, UsersOperation, UsersView,
};
use jinnxd_services::application::{AccountStore, UserId, UserProfile};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    path::Path,
    sync::Arc,
};

pub(in crate::frontend_services) use firmware::ARCHIVE as AVATAR_ARCHIVE;

pub(super) const SAVE_FAILED: &str = "Couldn't save user.";
const DELETE_FAILED: &str = "Couldn't delete user.";
const AVATAR_OPEN_FAILED: &str = "Couldn't open avatars.";
pub(super) const READ_FAILED: &str = "Couldn't read image.";
/// The console's user limit.
const MAX_USERS: usize = 8;
const MAX_NAME_BYTES: usize = 32;

/// How the playing user looks to the frontend, cheap to compare: the user
/// and a hash of its name and picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlayingLook {
    NoUser,
    User { id: UserId, look: u64 },
}

/// What a users operation needs from the services.
pub(super) struct Context<'a> {
    pub resources: &'a Resources,
    /// The RomFS of the firmware's avatar archive, when installed.
    pub avatars: &'a dyn Fn() -> Option<Arc<dyn FileSystem>>,
}

/// Who plays, whether users can be deleted, the accounts' revision.
pub(super) type ViewLook = (UserId, bool, u64);

pub(super) struct Users {
    pub accounts: Arc<AccountStore>,
    /// Who plays, chosen while a game ran; it takes effect when the game
    /// stops.
    pub pending: Option<UserId>,
    saves: SaveRepository,
    picker: Option<picker::Picker>,
    /// The firmware's avatars, kept once found.
    switch: Vec<firmware::SwitchAvatar>,
    generated: generated::Generated,
}
impl Users {
    pub(super) fn new(accounts: Arc<AccountStore>, data: &Path) -> Result<Self> {
        Ok(Self {
            accounts,
            pending: None,
            saves: SaveRepository::new(Arc::new(
                EmulatedStorage::new(data).map_err(|e| e.to_string())?,
            )),
            picker: None,
            switch: Vec::new(),
            generated: generated::Generated::default(),
        })
    }
    /// Applies `operation`, sent as `request`: what changed, or the
    /// screen's message for why nothing did.
    pub(super) fn operate(
        &mut self,
        request: u64,
        operation: UsersOperation,
        context: &Context<'_>,
    ) -> std::result::Result<UsersDone, String> {
        match operation {
            UsersOperation::Open => self.picker = None,
            UsersOperation::Play(user) => self.play(user, context.resources)?,
            UsersOperation::Rename { user, name } => self.rename(user, &name)?,
            UsersOperation::Delete(user) => self.delete(user, context.resources)?,
            UsersOperation::OpenPicker(target) => {
                return self.open_picker(request, target, context);
            }
            UsersOperation::Picker { picker, operation } => {
                let open = open(&mut self.picker, picker).ok_or(AVATAR_OPEN_FAILED)?;
                open.apply(operation, self.switch.len(), &mut self.generated)?;
                return Ok(UsersDone::Picker(self.picker_view()?));
            }
            UsersOperation::Use { picker, source } => {
                let open = open(&mut self.picker, picker).ok_or(SAVE_FAILED)?;
                let jpeg = open.picture(source, &self.switch, &mut self.generated)?;
                let user = match open.target.clone() {
                    PickerFor::User(user) => self.set_picture(user, jpeg)?,
                    PickerFor::NewUser(name) => self.add(&name, jpeg)?,
                };
                self.picker = None;
                return Ok(UsersDone::Saved(user));
            }
            UsersOperation::ClosePicker(picker) => {
                if open(&mut self.picker, picker).is_some() {
                    self.picker = None;
                }
            }
        }
        Ok(UsersDone::Changed)
    }
    fn open_picker(
        &mut self,
        request: u64,
        target: PickerFor,
        context: &Context<'_>,
    ) -> std::result::Result<UsersDone, String> {
        match &target {
            PickerFor::User(user) if !self.accounts.contains(*user) => {
                return Err(fail(
                    AVATAR_OPEN_FAILED,
                    format!("Avatar of user {user}: no such user."),
                ));
            }
            PickerFor::NewUser(name) if !valid_name(name) => {
                return Err(fail(
                    SAVE_FAILED,
                    "Add user rejected: the name must be 1 to 32 UTF-8 bytes after trimming.",
                ));
            }
            PickerFor::NewUser(_) if self.accounts.users().len() >= MAX_USERS => {
                return Err(fail(
                    SAVE_FAILED,
                    "Add user rejected: there are eight users.",
                ));
            }
            _ => {}
        }
        if self.switch.is_empty()
            && let Some(romfs) = (context.avatars)()
        {
            self.switch = firmware::avatars(romfs.as_ref());
        }
        let target = match target {
            PickerFor::NewUser(name) => PickerFor::NewUser(name.trim().to_owned()),
            target => target,
        };
        self.picker = Some(picker::Picker::new(
            request,
            target,
            !self.switch.is_empty(),
            &mut self.generated,
        ));
        Ok(UsersDone::Picker(self.picker_view()?))
    }
    fn picker_view(
        &self,
    ) -> std::result::Result<jinnxd_host::frontend::services::AvatarView, String> {
        let picker = self.picker.as_ref().ok_or(AVATAR_OPEN_FAILED)?;
        let name = match &picker.target {
            PickerFor::User(user) => self.name(*user),
            PickerFor::NewUser(name) => name.clone(),
        };
        Ok(picker.view(name, &self.switch))
    }
    fn name(&self, user: UserId) -> String {
        self.accounts
            .profile(user)
            .and_then(|profile| profile.lock().unwrap().name.clone())
            .unwrap_or_default()
    }
    /// The users, the default user first, then in creation order.
    pub(super) fn view(&self, resources: &Resources) -> UsersView {
        let (plays, deletable) = self.roles(resources);
        let users: Vec<_> = self
            .ordered()
            .into_iter()
            .map(|profile| UserCard {
                id: profile.user_id,
                name: profile.name.clone().unwrap_or_default(),
                picture: profile.image.as_deref().unwrap_or_default().into(),
                plays: profile.user_id == plays,
                deletable: deletable && profile.user_id != UserId::DEFAULT,
            })
            .collect();
        UsersView {
            can_add: users.len() < MAX_USERS,
            users,
        }
    }
    /// What [`Self::view`] shows, without reading the profiles: who plays,
    /// whether users can be deleted and the accounts' revision.
    pub(super) fn view_look(&self, resources: &Resources) -> ViewLook {
        let (plays, deletable) = self.roles(resources);
        (plays, deletable, self.accounts.revision())
    }
    /// Who plays, and whether users can be deleted: not while a game runs.
    fn roles(&self, resources: &Resources) -> (UserId, bool) {
        let plays = self
            .pending
            .or(self.accounts.last_opened_user())
            .unwrap_or(UserId::DEFAULT);
        (plays, resources.ensure_idle(None).is_ok())
    }
    fn ordered(&self) -> Vec<UserProfile> {
        let mut users = self.accounts.users();
        users.sort_by_key(|profile| profile.user_id != UserId::DEFAULT);
        users
    }
    /// Adds a user with a new random ID.
    fn add(&self, name: &str, picture: Vec<u8>) -> std::result::Result<UserId, String> {
        if !valid_name(name) {
            return Err(fail(
                SAVE_FAILED,
                "Add user rejected: the name must be 1 to 32 UTF-8 bytes after trimming.",
            ));
        }
        if self.accounts.users().len() >= MAX_USERS {
            return Err(fail(
                SAVE_FAILED,
                "Add user rejected: there are eight users.",
            ));
        }
        let user = loop {
            let mut bytes = [0; 16];
            getrandom::getrandom(&mut bytes)
                .map_err(|error| fail(SAVE_FAILED, format!("Add user: no random ID: {error}")))?;
            let user = UserId::from_bytes(bytes);
            if !user.is_null() && !self.accounts.contains(user) {
                break user;
            }
        };
        self.accounts
            .add_user(user, name.trim(), picture)
            .map_err(|error| write_failed(&error, format!("Add user {user}")))?;
        Ok(user)
    }
    fn rename(&self, user: UserId, name: &str) -> std::result::Result<(), String> {
        if !valid_name(name) {
            return Err(fail(
                SAVE_FAILED,
                format!("Rename user {user}: the name must be 1 to 32 UTF-8 bytes after trimming."),
            ));
        }
        self.require(user, SAVE_FAILED, "Rename user")?;
        self.accounts
            .set_name(user, name.trim())
            .map_err(|error| write_failed(&error, format!("Rename user {user}")))
    }
    fn set_picture(&self, user: UserId, picture: Vec<u8>) -> std::result::Result<UserId, String> {
        self.require(user, SAVE_FAILED, "Set picture of user")?;
        self.accounts
            .set_image(user, picture)
            .map_err(|error| write_failed(&error, format!("Set picture of user {user}")))?;
        Ok(user)
    }
    /// Makes `user` the one games start with; while a game runs, once it
    /// stops, so the running game keeps its user.
    fn play(&mut self, user: UserId, resources: &Resources) -> std::result::Result<(), String> {
        self.require(user, SAVE_FAILED, "Play as user")?;
        if resources.ensure_idle(None).is_err() {
            self.pending = (self.accounts.last_opened_user() != Some(user)).then_some(user);
            return Ok(());
        }
        self.pending = None;
        self.accounts
            .open_user(user)
            .map_err(|error| write_failed(&error, format!("Play as user {user}")))
    }
    /// Opens the user chosen while a game ran, once no game holds the
    /// resources. The choice is used up even when it can no longer open, and a
    /// user deleted since is skipped.
    pub(super) fn apply_pending(&mut self, resources: &Resources) -> Result<()> {
        resources.ensure_retired()?;
        match self.pending.take() {
            Some(user) if self.accounts.contains(user) => {
                self.accounts.open_user(user).map_err(|e| e.to_string())
            }
            _ => Ok(()),
        }
    }
    /// Deletes the user's saves, then the user. Who played before still
    /// plays unless it was that user.
    fn delete(&mut self, user: UserId, resources: &Resources) -> std::result::Result<(), String> {
        self.require(user, DELETE_FAILED, "Delete user")?;
        if user == UserId::DEFAULT {
            return Err(fail(
                DELETE_FAILED,
                "Delete user: the default user can't be deleted.",
            ));
        }
        if resources.ensure_idle(None).is_err() {
            return Err(fail(
                DELETE_FAILED,
                format!("Delete user {user}: a game is running; its save data may be in use."),
            ));
        }
        let playing = self.accounts.last_opened_user();
        self.accounts
            .delete_user(user, &self.saves)
            .map_err(|error| match error.downcast_ref::<SaveAccessError>() {
                Some(SaveAccessError::StopTheGameFirst) => error.to_string(),
                _ => fail(DELETE_FAILED, format!("Delete user {user}: {error}")),
            })?;
        if self.pending == Some(user) {
            self.pending = None;
        }
        if let Some(playing) = playing
            && playing != user
            && self.accounts.contains(playing)
            && let Err(error) = self.accounts.open_user(playing)
        {
            log::error!(target: "Application", "Delete user {user}: deleted, but couldn't restore the user who plays ({playing}): {error}");
        }
        Ok(())
    }
    /// The user in effect: the last opened one. A choice made while a game
    /// runs is pending and not in effect yet.
    pub(super) fn playing(&self) -> Option<PlayingUser> {
        let id = self.accounts.last_opened_user()?;
        let profile = self.accounts.profile(id)?;
        let profile = profile.lock().unwrap();
        Some(PlayingUser {
            id,
            name: profile.name.clone().unwrap_or_default(),
            picture: profile.image.as_deref().unwrap_or_default().into(),
        })
    }
    /// The look of [`Self::playing`], without copying the picture.
    pub(super) fn playing_look(&self) -> PlayingLook {
        let Some((id, profile)) = self
            .accounts
            .last_opened_user()
            .and_then(|id| Some((id, self.accounts.profile(id)?)))
        else {
            return PlayingLook::NoUser;
        };
        let profile = profile.lock().unwrap();
        let mut hasher = DefaultHasher::new();
        profile
            .name
            .as_deref()
            .unwrap_or_default()
            .hash(&mut hasher);
        profile
            .image
            .as_deref()
            .unwrap_or_default()
            .hash(&mut hasher);
        PlayingLook::User {
            id,
            look: hasher.finish(),
        }
    }
    fn require(&self, user: UserId, error: &str, what: &str) -> std::result::Result<(), String> {
        if self.accounts.contains(user) {
            Ok(())
        } else {
            Err(fail(error, format!("{what} {user}: no such user.")))
        }
    }
}

/// The trimmed name is 1 to 32 bytes of UTF-8. Names are rejected, never cut.
fn valid_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty() && trimmed.len() <= MAX_NAME_BYTES
}

/// A profiles write failed: a full disk says so, as every other write of the
/// frontend does.
fn write_failed(error: &std::io::Error, what: String) -> String {
    let message = if error.kind() == std::io::ErrorKind::StorageFull {
        "Not enough space."
    } else {
        SAVE_FAILED
    };
    fail(
        message,
        format!("{what}: couldn't write the profiles: {error}"),
    )
}

/// Logs why a change failed and gives the screen's message.
/// The open picker, if it is `id`: a screen's operation on a picker another
/// opening replaced does nothing.
fn open(picker: &mut Option<picker::Picker>, id: u64) -> Option<&mut picker::Picker> {
    picker.as_mut().filter(|open| open.id == id)
}

fn fail(message: &str, reason: impl std::fmt::Display) -> String {
    log::error!(target: "Application", "{reason}");
    message.into()
}

#[cfg(test)]
mod tests;
