use super::{
    manager::{AsyncContext, ManagerService},
    profiles::{self, SavedAccounts, SavedProfile},
    wire,
};
use crate::filesystem::LoadedPrograms;
use jinnxd_filesystem::SaveAccess;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

pub type ProfileClock = Arc<dyn Fn() -> i64 + Send + Sync>;
/// HLE, SDK and save identities all contain High first, then Low.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UserId(pub [u64; 2]);
impl UserId {
    pub const DEFAULT: Self = Self([1, 0]);
    pub fn is_null(self) -> bool {
        self.0 == [0, 0]
    }
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Self([
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ])
    }
    pub fn to_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&self.0[0].to_le_bytes());
        bytes[8..].copy_from_slice(&self.0[1].to_le_bytes());
        bytes
    }
    fn parse(hex: &str) -> io::Result<Self> {
        if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid account ID",
            ));
        }
        Ok(Self([
            u64::from_str_radix(&hex[..16], 16).unwrap(),
            u64::from_str_radix(&hex[16..], 16).unwrap(),
        ]))
    }
    fn random() -> io::Result<Self> {
        let mut bytes = [0; 16];
        getrandom::getrandom(&mut bytes).map_err(io::Error::other)?;
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        Ok(Self([
            u64::from_be_bytes(bytes[..8].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..].try_into().unwrap()),
        ]))
    }
}
impl std::fmt::Display for UserId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}{:016x}", self.0[0], self.0[1])
    }
}
#[derive(Clone)]
pub struct UserProfile {
    pub user_id: UserId,
    pub name: Option<String>,
    pub image: Option<Vec<u8>>,
    pub last_modified_timestamp: i64,
    pub open: bool,
    pub online: bool,
}
struct Entry {
    key: String,
    profile: Arc<Mutex<UserProfile>>,
}
/// The users that were open when a program stored them for the program that
/// starts after it.
#[derive(Clone, Default)]
pub struct StoredOpenedUsers(Vec<Arc<Mutex<UserProfile>>>);
struct Accounts {
    profiles: Vec<Entry>,
    last_opened: UserId,
    last_user: Option<Arc<Mutex<UserProfile>>>,
    stored_opened: StoredOpenedUsers,
}
impl Accounts {
    fn new() -> Self {
        Self {
            profiles: Vec::new(),
            last_opened: UserId::DEFAULT,
            last_user: None,
            stored_opened: StoredOpenedUsers::default(),
        }
    }
    fn find(&self, id: UserId) -> Option<Arc<Mutex<UserProfile>>> {
        let key = id.to_string();
        self.profiles
            .iter()
            .find(|p| p.key == key)
            .map(|p| p.profile.clone())
    }
    fn insert(&mut self, key: String, profile: UserProfile) {
        let entry = Entry {
            key,
            profile: Arc::new(Mutex::new(profile)),
        };
        if let Some(i) = self.profiles.iter().position(|p| p.key == entry.key) {
            self.profiles[i] = entry;
        } else {
            self.profiles.push(entry);
        }
    }
    /// Adds profiles in order, stopping at the first invalid ID. If every
    /// entry is valid, reads the last opened user. Returns the number added
    /// and a diagnostic for any failure; preceding entries remain loaded.
    fn load_saved(
        &mut self,
        saved: SavedAccounts,
        clock: &ProfileClock,
    ) -> (usize, Result<(), &'static str>) {
        const INVALID_ID: &str = "invalid account ID";
        let Some(profiles) = saved.profiles else {
            return (0, Err("profile list is missing"));
        };
        let mut added = 0;
        for item in profiles {
            let parsed = item
                .user_id
                .and_then(|key| Some((UserId::parse(&key).ok()?, key)));
            let Some((id, key)) = parsed else {
                return (added, Err(INVALID_ID));
            };
            self.insert(
                key,
                UserProfile {
                    user_id: id,
                    name: item.name,
                    image: item.image,
                    last_modified_timestamp: if item.last_modified_timestamp == 0 {
                        clock()
                    } else {
                        item.last_modified_timestamp
                    },
                    open: false,
                    online: false,
                },
            );
            added += 1;
        }
        match saved.last_opened.and_then(|id| UserId::parse(&id).ok()) {
            Some(id) => {
                self.last_opened = id;
                (added, Ok(()))
            }
            None => (added, Err(INVALID_ID)),
        }
    }
    fn last_in_map(&self) -> Option<Arc<Mutex<UserProfile>>> {
        self.last_user
            .as_ref()
            .filter(|last| self.profiles.iter().any(|p| Arc::ptr_eq(&p.profile, last)))
            .cloned()
    }
}
/// Nested profile location accepted for migration into `system/Profiles.json`.
const NESTED_PROFILES: &str = "system/system/Profiles.json";
/// Unparsable nested profile files already reported in this process.
static REPORTED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
static NEXT_CLAIM: AtomicU64 = AtomicU64::new(0);
/// A profile file and the entries that can be loaded from it.
struct ProfileFile {
    saved: SavedAccounts,
    /// The number of profiles added before a failure, if any.
    read: usize,
    /// Whether the whole file loads, including the last opened user.
    complete: bool,
}
impl ProfileFile {
    /// `None` when the file does not deserialize, so no profiles can be added.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let saved = profiles::load(bytes).ok()?;
        let clock: ProfileClock = Arc::new(|| 0);
        let (read, result) = Accounts::new().load_saved(saved.clone(), &clock);
        Some(Self {
            saved,
            read,
            complete: result.is_ok(),
        })
    }
    /// Whether loading fails before any profile is added.
    fn keeps_nothing(&self) -> bool {
        self.read == 0 && !self.complete
    }
    /// The profiles that load successfully.
    fn profiles(&self) -> &[SavedProfile] {
        &self.saved.profiles.as_deref().unwrap_or_default()[..self.read]
    }
    /// The saved last opened user, when the complete file loads.
    fn last_opened(&self) -> Option<UserId> {
        let id = self.saved.last_opened.as_deref()?;
        self.complete.then(|| UserId::parse(id).ok()).flatten()
    }
}
/// Renames `from` to `to`; `false` when `from` is gone because another
/// process moved it first.
fn moved(from: &Path, to: &Path) -> io::Result<bool> {
    match fs::rename(from, to) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}
/// Moves `file` to the first unused path of `base`, `base.1`, `base.2` and so
/// on, and returns that path.
fn keep_as(file: &Path, base: &Path) -> io::Result<PathBuf> {
    let kept = reserve_copy(base)?;
    if let Err(error) = fs::rename(file, &kept) {
        let _ = fs::remove_file(&kept);
        return Err(error);
    }
    Ok(kept)
}
/// Creates an empty file at the first unused path of `base`, `base.1`,
/// `base.2` and so on, to be replaced by a copy. Creating the file reserves the
/// name, so a copy never replaces an earlier one, also not another process's.
fn reserve_copy(base: &Path) -> io::Result<PathBuf> {
    for n in 0..u32::MAX {
        let mut name = base.as_os_str().to_owned();
        if n > 0 {
            name.push(format!(".{n}"));
        }
        let path = PathBuf::from(name);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::ErrorKind::AlreadyExists.into())
}
/// Retains the real profile objects shared by account sessions and Friends.
pub struct AccountStore {
    path: PathBuf,
    clock: ProfileClock,
    state: Mutex<Accounts>,
    /// Counts the writes of `state`.
    revision: AtomicU64,
}
impl AccountStore {
    pub fn open(root: &Path, initial_name: Option<&str>) -> io::Result<Self> {
        Self::with_clock(
            root,
            initial_name,
            Arc::new(|| chrono::Local::now().naive_local().and_utc().timestamp()),
        )
    }
    pub fn with_clock(
        root: &Path,
        initial_name: Option<&str>,
        clock: ProfileClock,
    ) -> io::Result<Self> {
        let path = root.join("system/Profiles.json");
        if let Err(error) = Self::migrate_nested_profiles(root) {
            log::warn!(
                target: "Application",
                "Kept {} for a later launch because it could not be moved to {}: {error}",
                root.join(NESTED_PROFILES).display(),
                path.display()
            );
        }
        let mut state = Accounts::new();
        let failure = match fs::read(&path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => Some(error.to_string()),
            Ok(bytes) => match profiles::load(&bytes) {
                Err(()) => Some("Invalid JSON.".to_owned()),
                Ok(saved) => state.load_saved(saved, &clock).1.err().map(str::to_owned),
            },
        };
        if let Some(message) = failure {
            log::error!(
                target: "Application",
                "Failed to load profiles from {}: {message}",
                path.display()
            );
        }
        if state.find(UserId::DEFAULT).is_none() {
            state.insert(
                UserId::DEFAULT.to_string(),
                UserProfile {
                    user_id: UserId::DEFAULT,
                    name: Some("Player".into()),
                    image: Some(include_bytes!("assets/default-user.jpg").to_vec()),
                    last_modified_timestamp: clock(),
                    open: false,
                    online: false,
                },
            );
            state.last_opened = UserId::DEFAULT;
        } else if let Some(name) = initial_name.filter(|n| !n.is_empty()) {
            match state
                .profiles
                .iter()
                .find(|p| p.profile.lock().unwrap().name.as_deref() == Some(name))
                .map(|p| p.profile.lock().unwrap().user_id)
            {
                Some(id) => state.last_opened = id,
                None => log::warn!(
                    target: "Application",
                    "The requested profile '{name}' was not found"
                ),
            }
        }
        if let Some(profile) = state.find(state.last_opened) {
            let mut p = profile.lock().unwrap();
            p.open = true;
            p.last_modified_timestamp = clock();
            drop(p);
            state.last_user = Some(profile);
        }
        let store = Self {
            path,
            clock,
            state: Mutex::new(state),
            revision: AtomicU64::new(0),
        };
        store.save(&store.state.lock().unwrap())?;
        Ok(store)
    }
    fn migrate_nested_profiles(root: &Path) -> io::Result<()> {
        let contents = match fs::read(root.join(NESTED_PROFILES)) {
            Ok(contents) => contents,
            // No nested file, or another process has moved it.
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        Self::migrate_nested_contents(root, &contents)
    }
    /// Migrates `contents` from `<root>/system/system/Profiles.json` into
    /// `<root>/system/Profiles.json`. Only profiles before an invalid entry
    /// count as loaded; the last opened user requires a fully valid file.
    ///
    /// A nested file that fails before loading any profile stays in place,
    /// with one warning per process. If the destination is absent or fails
    /// before loading any profile, the nested file replaces it; an invalid
    /// destination is kept as `Profiles.json.corrupt`. Missing nested profiles
    /// are otherwise inserted
    /// after the destination's loadable entries, before any invalid entry.
    /// The nested file is kept as `Profiles.json.migrated`. Numbered suffixes
    /// prevent copies from replacing each other. The default profile is skipped
    /// because opening the store creates it. Only the process that moves the
    /// nested file reports the move and keeps a copy.
    pub(super) fn migrate_nested_contents(root: &Path, contents: &[u8]) -> io::Result<()> {
        let nested = root.join(NESTED_PROFILES);
        let path = root.join("system/Profiles.json");
        let Some(earlier) = ProfileFile::parse(contents).filter(|file| !file.keeps_nothing())
        else {
            // Aliases share a warning, but the message keeps the supplied path.
            // Failure to resolve the identity must not fail migration.
            let identity = fs::canonicalize(&nested).unwrap_or_else(|_| nested.clone());
            let mut reported = REPORTED.lock().unwrap_or_else(PoisonError::into_inner);
            if reported.insert(identity) {
                log::warn!(
                    target: "Application",
                    "Kept {} because it could not be parsed",
                    nested.display()
                );
            }
            return Ok(());
        };
        let current = match fs::read(&path) {
            Ok(bytes) => Some((ProfileFile::parse(&bytes), bytes)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let current = match current {
            None => {
                if moved(&nested, &path)? {
                    log::info!(
                        target: "Application",
                        "Moved profiles from {} to {}",
                        nested.display(),
                        path.display()
                    );
                }
                return Ok(());
            }
            Some((Some(current), _)) if !current.keeps_nothing() => current,
            Some((_, bytes)) => {
                let corrupt = reserve_copy(&path.with_extension("json.corrupt"))?;
                if let Err(error) = jinnxd_catalog::write_file_atomically(&corrupt, &bytes) {
                    let _ = fs::remove_file(&corrupt);
                    return Err(error);
                }
                if moved(&nested, &path)? {
                    log::warn!(
                        target: "Application",
                        "Kept {} as {} because it could not be parsed, then moved profiles from {} to {}",
                        path.display(),
                        corrupt.display(),
                        nested.display(),
                        path.display()
                    );
                } else {
                    // The destination is not replaced here, so the copy is not needed.
                    let _ = fs::remove_file(&corrupt);
                }
                return Ok(());
            }
        };
        let id = |profile: &SavedProfile| {
            profile
                .user_id
                .as_deref()
                .and_then(|id| UserId::parse(id).ok())
        };
        // Keep the destination's last opened user, or the default when loading
        // fails; report which nested last opened user it replaces.
        let opened = current.last_opened().unwrap_or(UserId::DEFAULT);
        let replaced = earlier
            .last_opened()
            .filter(|&last| last != opened)
            .map(|last| {
                let name = earlier
                    .profiles()
                    .iter()
                    .find(|&profile| id(profile) == Some(last))
                    .and_then(|profile| profile.name.as_deref());
                match name {
                    Some(name) => format!("; {last} ({name}) is no longer the last opened user"),
                    None => format!("; {last} is no longer the last opened user"),
                }
            })
            .unwrap_or_default();
        let known: Vec<UserId> = current.profiles().iter().filter_map(id).collect();
        let missing: Vec<SavedProfile> = earlier
            .profiles()
            .iter()
            .filter(|profile| {
                id(profile).is_some_and(|id| id != UserId::DEFAULT && !known.contains(&id))
            })
            .cloned()
            .collect();
        if !missing.is_empty() {
            let read = current.read;
            let mut merged = current.saved;
            merged
                .profiles
                .get_or_insert_default()
                .splice(read..read, missing);
            let bytes = serde_json::to_vec_pretty(&merged).map_err(io::Error::other)?;
            jinnxd_catalog::write_file_atomically(&path, &bytes)?;
        }
        // Claiming the file first means that, of several processes merging at
        // once, only the one that moves it chooses a name for it.
        let mut claim = nested.as_os_str().to_owned();
        claim.push(format!(
            ".{}-{}.claim",
            std::process::id(),
            NEXT_CLAIM.fetch_add(1, Ordering::Relaxed)
        ));
        let claim = PathBuf::from(claim);
        if !moved(&nested, &claim)? {
            return Ok(());
        }
        let kept = match keep_as(&claim, &nested.with_extension("json.migrated")) {
            Ok(kept) => kept,
            Err(error) => {
                let _ = fs::rename(&claim, &nested);
                return Err(error);
            }
        };
        log::info!(
            target: "Application",
            "Merged profiles from {} into {}{replaced}",
            kept.display(),
            path.display()
        );
        Ok(())
    }
    fn save(&self, state: &Accounts) -> io::Result<()> {
        // Every change is saved: the state changed even if the write fails.
        self.revision.fetch_add(1, Ordering::Release);
        let saved = SavedAccounts {
            last_opened: Some(state.last_opened.to_string()),
            profiles: Some(
                state
                    .profiles
                    .iter()
                    .map(|entry| {
                        let p = entry.profile.lock().unwrap();
                        SavedProfile {
                            user_id: Some(p.user_id.to_string()),
                            name: p.name.clone(),
                            image: p.image.clone(),
                            last_modified_timestamp: p.last_modified_timestamp,
                            account_state: if p.open { "Open" } else { "Closed" }.into(),
                            online_play_state: if p.online { "Open" } else { "Closed" }.into(),
                        }
                    })
                    .collect(),
            ),
        };
        // Replace the file atomically so an interrupted write cannot leave a
        // partial profile file that the next open would discard.
        let bytes = serde_json::to_vec_pretty(&saved).map_err(io::Error::other)?;
        jinnxd_catalog::write_file_atomically(&self.path, &bytes)
    }
    /// Changes whenever the users, their names, pictures or the last opened
    /// user change, so a reader can tell that nothing changed without
    /// copying the profiles.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }
    /// Every profile in store order.
    pub fn users(&self) -> Vec<UserProfile> {
        let state = self.state.lock().unwrap();
        state
            .profiles
            .iter()
            .map(|entry| entry.profile.lock().unwrap().clone())
            .collect()
    }
    pub fn contains(&self, id: UserId) -> bool {
        self.state.lock().unwrap().find(id).is_some()
    }
    /// The profile object most recently opened,
    /// retained even after its entry is replaced or deleted.
    pub fn last_opened_user(&self) -> Option<UserId> {
        let state = self.state.lock().unwrap();
        state.last_user.as_ref().map(|p| p.lock().unwrap().user_id)
    }
    pub(crate) fn last_opened_name(&self) -> Option<Option<String>> {
        self.state
            .lock()
            .unwrap()
            .last_user
            .as_ref()
            .map(|profile| profile.lock().unwrap().name.clone())
    }
    pub fn profile(&self, id: UserId) -> Option<Arc<Mutex<UserProfile>>> {
        self.state.lock().unwrap().find(id)
    }
    pub fn add_user(&self, id: UserId, name: &str, image: Vec<u8>) -> io::Result<()> {
        let id = if id.is_null() { UserId::random()? } else { id };
        let mut state = self.state.lock().unwrap();
        state.insert(
            id.to_string(),
            UserProfile {
                user_id: id,
                name: Some(name.into()),
                image: Some(image),
                last_modified_timestamp: (self.clock)(),
                open: false,
                online: false,
            },
        );
        self.save(&state)
    }
    pub fn open_user(&self, id: UserId) -> io::Result<()> {
        let mut state = self.state.lock().unwrap();
        if let Some(profile) = state.find(id) {
            if let Some(last) = state.last_in_map() {
                let mut p = last.lock().unwrap();
                p.open = false;
                p.last_modified_timestamp = (self.clock)();
            }
            let mut p = profile.lock().unwrap();
            p.open = true;
            p.last_modified_timestamp = (self.clock)();
            drop(p);
            state.last_user = Some(profile);
            state.last_opened = id;
        }
        self.save(&state)
    }
    pub fn close_user(&self, id: UserId) -> io::Result<()> {
        let state = self.state.lock().unwrap();
        if let Some(profile) = state.find(id) {
            let mut p = profile.lock().unwrap();
            p.open = false;
            p.last_modified_timestamp = (self.clock)();
        }
        self.save(&state)
    }
    pub fn set_online(&self, id: UserId, enabled: bool) -> io::Result<()> {
        let state = self.state.lock().unwrap();
        if let Some(profile) = state.find(id) {
            if enabled && let Some(last) = state.last_in_map() {
                let mut p = last.lock().unwrap();
                p.online = false;
                p.last_modified_timestamp = (self.clock)();
            }
            let mut p = profile.lock().unwrap();
            p.online = enabled;
            p.last_modified_timestamp = (self.clock)();
        }
        self.save(&state)
    }
    pub fn set_name(&self, id: UserId, name: &str) -> io::Result<()> {
        self.update_enumerated(id, |p| p.name = Some(name.into()))
    }
    pub fn set_image(&self, id: UserId, image: Vec<u8>) -> io::Result<()> {
        self.update_enumerated(id, |p| p.image = Some(image))
    }
    fn update_enumerated(&self, id: UserId, f: impl FnOnce(&mut UserProfile)) -> io::Result<()> {
        let state = self.state.lock().unwrap();
        if let Some(entry) = state
            .profiles
            .iter()
            .find(|p| p.profile.lock().unwrap().user_id == id)
        {
            let mut p = entry.profile.lock().unwrap();
            f(&mut p);
            p.last_modified_timestamp = (self.clock)();
        }
        self.save(&state)
    }
    pub(super) fn store_opened_users(&self) {
        let mut state = self.state.lock().unwrap();
        state.stored_opened = StoredOpenedUsers(
            state
                .profiles
                .iter()
                .filter(|p| p.profile.lock().unwrap().open)
                .map(|p| p.profile.clone())
                .collect(),
        );
    }
    /// Takes the stored users of a program that has ended.
    pub fn take_stored_opened_users(&self) -> StoredOpenedUsers {
        std::mem::take(&mut self.state.lock().unwrap().stored_opened)
    }
    /// Gives a program the users that the one before it stored.
    pub fn set_stored_opened_users(&self, users: StoredOpenedUsers) {
        self.state.lock().unwrap().stored_opened = users;
    }
    /// Deletes every matching user-space save through the privileged filesystem
    /// client before removing the profile.
    pub fn delete_user(
        &self,
        id: UserId,
        saves: &jinnxd_filesystem::SaveRepository,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let entries: Vec<_> = saves
            .list(1)?
            .into_iter()
            .filter(|(attribute, _)| attribute.user() == id.0)
            .collect();
        let data = saves.storage();
        let mut titles = BTreeSet::new();
        let mut access = Vec::new();
        for (attribute, value) in &entries {
            let key = SaveAccess::save_key(*attribute, value.save_id());
            if titles.insert(key) {
                access.push(SaveAccess::acquire(data.root(), key)?);
            }
        }
        for (_, value) in entries {
            saves.delete(1, value.save_id())?;
        }
        {
            let mut state = self.state.lock().unwrap();
            let key = id.to_string();
            state.profiles.retain(|p| p.key != key);
        }
        self.open_user(UserId::DEFAULT)?;
        self.save(&self.state.lock().unwrap())?;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccountAccess {
    Application,
    System,
    Administrator,
}
pub struct AccountService {
    store: Arc<AccountStore>,
    access: AccountAccess,
    programs: Arc<LoadedPrograms>,
    /// The frontend creates users when a game asks, so applications may
    /// request registration.
    user_creation: bool,
}
impl AccountService {
    pub fn new(
        store: Arc<AccountStore>,
        access: AccountAccess,
        programs: Arc<LoadedPrograms>,
        user_creation: bool,
    ) -> Self {
        Self {
            store,
            access,
            programs,
            user_creation,
        }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let state = self.store.state.lock().unwrap();
        Ok(match c.command_id {
            0 => wire::data((state.profiles.len() as i32).to_le_bytes()),
            1 => {
                let id = UserId::from_bytes(wire::input(c, 0)?);
                if id.is_null() {
                    ServiceReply::error(0x287c)
                } else {
                    wire::data([u8::from(state.find(id).is_some())])
                }
            }
            2 | 3 | 60 | 131 | 141 => write_users(c, &state, c.command_id)?,
            140 if self.access != AccountAccess::Application => write_users(c, &state, 2)?,
            4 => wire::data(
                state
                    .last_user
                    .as_ref()
                    .ok_or_else(|| wire::native("no last opened account"))?
                    .lock()
                    .unwrap()
                    .user_id
                    .to_bytes(),
            ),
            5 | 205 => {
                let id = UserId::from_bytes(wire::input(c, 0)?);
                if c.command_id == 5 && id.is_null() {
                    return Ok(ServiceReply::error(0x287c));
                }
                match state.find(id) {
                    Some(profile) => wire::object(Arc::new(ProfileService {
                        profile,
                        editor: c.command_id == 205,
                    })),
                    None => {
                        log::warn!(
                            target: "ServiceAcc",
                            "{}: User 0x{id} not found!",
                            if c.command_id == 5 { "GetProfile" } else { "GetProfileEditor" }
                        );
                        ServiceReply::error(0xc87c)
                    }
                }
            }
            50 => wire::data([u8::from(
                self.access != AccountAccess::Application || self.user_creation,
            )]),
            51 => {
                if let Some(entry) = state.profiles.first() {
                    let [required] = wire::input::<1>(c, 0)?;
                    if required != 0 {
                        crate::stub!(
                            class "ServiceAcc",
                            "TrySelectUserWithoutInteraction",
                            "isNetworkServiceAccountRequired" = "True"
                        );
                    }
                    wire::data(entry.profile.lock().unwrap().user_id.to_bytes())
                } else {
                    let mut r = wire::data([0; 16]);
                    r.result = 0xc87c;
                    r
                }
            }
            101 | 102 | 130 => {
                let id = UserId::from_bytes(wire::input(c, 0)?);
                if id.is_null() {
                    ServiceReply::error(0x287c)
                } else {
                    wire::object(Arc::new(ManagerService::new(
                        self.store.clone(),
                        id,
                        self.access == AccountAccess::Application,
                    )))
                }
            }
            103 => wire::object(Arc::new(AsyncContext::spawn(
                &crate::receiving_host(c.host)?.scheduler_wake(),
                false,
                "CheckNetworkServiceAvailabilityAsyncImpl",
            )?)),
            110 | 111 => {
                let id = UserId::from_bytes(wire::input(c, 0)?);
                if id.is_null() {
                    return Ok(ServiceReply::error(0x287c));
                }
                if c.command_id == 110 {
                    let Some(buffer) = c.message.buffers(jinnxd_ipc::BufferKind::Send).next()
                    else {
                        return Ok(ServiceReply::error(0x407c));
                    };
                    if buffer.size != 0x24000 {
                        return Ok(ServiceReply::error(0x3e7c));
                    }
                    wire::read(
                        c,
                        jinnxd_ipc::BufferRange {
                            address: buffer.address,
                            size: buffer.size,
                        },
                    )?;
                    crate::stub!(class "ServiceAcc", "StoreSaveDataThumbnail");
                } else {
                    crate::stub!(class "ServiceAcc", "ClearSaveDataThumbnail");
                }
                ServiceReply::default()
            }
            100 | 140 | 150 | 160 => {
                let pid = wire::client_pid(c)?;
                let program = self
                    .programs
                    .get(pid)
                    .ok_or_else(|| wire::native("application process metadata missing"))?;
                if c.command_id == 150 {
                    let reply = wire::data([program.control.user_account_switch_lock()]);
                    crate::stub!(class "ServiceAcc", "IsUserAccountSwitchLocked");
                    reply
                } else {
                    crate::stub!(
                        class "ServiceAcc",
                        "InitializeApplicationInfo",
                        "TitleId" = program.program_id
                    );
                    ServiceReply::default()
                }
            }
            _ => unreachable!(),
        })
    }
}
fn write_users(
    c: &mut RequestContext<'_>,
    state: &Accounts,
    command: u32,
) -> Result<ServiceReply, ServiceFault> {
    let Some(range) = c.receive_buffers.first().copied() else {
        return Ok(ServiceReply::error(0x407c));
    };
    crate::fill_with_zeros(c.host, range.address, range.size as i32)?;
    let profiles: Vec<_> = if matches!(command, 60 | 131) {
        state.stored_opened.0.clone()
    } else {
        state
            .profiles
            .iter()
            .filter(|p| command != 3 || p.profile.lock().unwrap().open)
            .map(|p| p.profile.clone())
            .collect()
    };
    let mut offset = 0;
    for profile in profiles {
        if offset + 16 > range.size {
            break;
        }
        let p = profile.lock().unwrap();
        c.host
            .write(
                range.address.wrapping_add(offset),
                &p.user_id.0[0].to_le_bytes(),
            )
            .map_err(ServiceFault::Host)?;
        c.host
            .write(
                range.address.wrapping_add(offset + 8),
                &p.user_id.0[1].to_le_bytes(),
            )
            .map_err(ServiceFault::Host)?;
        offset += 16;
    }
    Ok(ServiceReply::default())
}
impl Service for AccountService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && (matches!(id, 0..=5 | 50 | 51)
                || match self.access {
                    AccountAccess::Application => matches!(
                        id,
                        60 | 100 | 101 | 103 | 110 | 111 | 130 | 131 | 140 | 141 | 150 | 160
                    ),
                    AccountAccess::System => matches!(id, 102 | 140),
                    AccountAccess::Administrator => matches!(id, 102 | 140 | 205),
                }))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
struct ProfileService {
    profile: Arc<Mutex<UserProfile>>,
    editor: bool,
}
impl Service for ProfileService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && (matches!(id, 0 | 1 | 10 | 11) || self.editor && matches!(id, 100 | 101)))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match self.handle(c) {
            Ok(r) => r,
            Err(e) => crate::fault_reply(e),
        }
    }
}
impl ProfileService {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, jinnxd_ipc::ServiceFault> {
        use super::wire;
        let profile = self.profile.lock().unwrap();
        Ok(match c.command_id {
            0 | 1 => {
                if c.command_id == 0 {
                    c.require_hle_reply_pointer(0)?;
                    let range = *c
                        .receive_buffers
                        .first()
                        .ok_or_else(|| wire::native("profile output descriptor missing"))?;
                    crate::fill_with_zeros(c.host, range.address, 128)?;
                    c.host
                        .write(range.address, &0i32.to_le_bytes())
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    c.host
                        .write(range.address.wrapping_add(4), &1i32.to_le_bytes())
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    c.host
                        .write(range.address.wrapping_add(8), &[1])
                        .map_err(jinnxd_ipc::ServiceFault::Host)?;
                    crate::stub!(class "ServiceAcc", "Get");
                }
                let mut base = profile.user_id.to_bytes().to_vec();
                base.extend(profile.last_modified_timestamp.to_le_bytes());
                let mut name = [0; 32];
                let bytes = profile.name.as_deref().unwrap_or_default().as_bytes();
                let count = bytes.len().min(31);
                name[..count].copy_from_slice(&bytes[..count]);
                base.extend(name);
                let mut reply = wire::data(base);
                if c.command_id == 0 {
                    reply.pointer_sizes.push((0, 0x80));
                }
                reply
            }
            10 => wire::data(
                (profile
                    .image
                    .as_ref()
                    .ok_or_else(|| wire::native("profile image is null"))?
                    .len() as i32)
                    .to_le_bytes(),
            ),
            11 => {
                let range = wire::receive_alias(c, 0)?;
                let image = profile
                    .image
                    .as_ref()
                    .ok_or_else(|| wire::native("profile image is null"))?;
                if image.len() as u64 > range.size {
                    return Ok(ServiceReply::error(0x3e7c));
                }
                c.host
                    .write(range.address, image)
                    .map_err(jinnxd_ipc::ServiceFault::Host)?;
                wire::data(
                    (profile
                        .image
                        .as_ref()
                        .ok_or_else(|| wire::native("profile image is null"))?
                        .len() as i32)
                        .to_le_bytes(),
                )
            }
            100 | 101 => {
                let range = wire::pointer(c, 0)?;
                wire::read(c, range)?;
                if c.command_id == 101 {
                    let image = wire::send_alias(c, 0)?;
                    wire::read(c, image)?;
                    crate::stub!(
                        class "ServiceAcc",
                        "StoreWithImage",
                        "userDataSize" = range.size,
                        "profileImageSize" = image.size
                    );
                } else {
                    crate::stub!(class "ServiceAcc", "Store", "userDataSize" = range.size);
                }
                ServiceReply::default()
            }
            _ => unreachable!(),
        })
    }
}
