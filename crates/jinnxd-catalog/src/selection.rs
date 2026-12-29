use crate::{CatalogError, ContentFormat, Result};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

/// The kind of a game file, which is also the kind of the updates that apply to it: a NUP takes
/// only NUP updates, and any other game file only updates in packages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateKind {
    Package,
    Nup,
}
impl UpdateKind {
    pub const ALL: [Self; 2] = [Self::Package, Self::Nup];

    /// The kind of a game or update file.
    pub fn of(path: &Path) -> Self {
        match ContentFormat::of(path) {
            Some(ContentFormat::Nup) => Self::Nup,
            _ => Self::Package,
        }
    }
}

/// A title's known update files and the one selected for each kind of game file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TitleUpdates {
    /// The selected package update; empty for no update.
    selected: String,
    /// The selected NUP update; empty for no update, `None` when nothing has been saved for
    /// NUPs, which leaves each NUP with the update it bundles.
    selected_nup: Option<String>,
    pub paths: Vec<String>,
}
impl TitleUpdates {
    /// No update selected for either kind.
    fn no_update() -> Self {
        Self {
            selected_nup: Some(String::new()),
            ..Self::default()
        }
    }
    /// The update file selected for game files of `kind`: empty for no update, `None` when
    /// nothing has been saved and the game file's own update applies. Only a NUP has one, so
    /// packages always have a selection.
    pub fn selected(&self, kind: UpdateKind) -> Option<&str> {
        match kind {
            UpdateKind::Package => Some(&self.selected),
            UpdateKind::Nup => self.selected_nup.as_deref(),
        }
    }
    /// Selects the update file `path` for the game files of its kind.
    pub fn select(&mut self, path: String) {
        match UpdateKind::of(Path::new(&path)) {
            UpdateKind::Package => self.selected = path,
            UpdateKind::Nup => self.selected_nup = Some(path),
        }
    }
    pub fn select_no_update(&mut self, kind: UpdateKind) {
        match kind {
            UpdateKind::Package => self.selected.clear(),
            UpdateKind::Nup => self.selected_nup = Some(String::new()),
        }
    }
    /// Whether both select the same updates, whatever other files they know.
    pub fn same_selection(&self, other: &Self) -> bool {
        self.selected == other.selected && self.selected_nup == other.selected_nup
    }
}
impl<'de> Deserialize<'de> for TitleUpdates {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        // JsonHelper validates each property as read and keeps the last value;
        // decoding through a generic object would hide invalid earlier values.
        struct UpdatesVisitor;
        impl<'de> serde::de::Visitor<'de> for UpdatesVisitor {
            type Value = TitleUpdates;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an update selection object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut selected = String::new();
                let mut selected_nup = None;
                let mut paths = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "selected" => {
                            selected = map.next_value::<Option<String>>()?.unwrap_or_default()
                        }
                        "selected_nup" => selected_nup = Some(map.next_value::<Option<String>>()?),
                        "paths" => {
                            paths = map.next_value::<Option<Vec<String>>>()?.unwrap_or_default()
                        }
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                // A file without `selected_nup` has one selection for the title: it is a
                // NUP's or a package's, or no update for both.
                if UpdateKind::of(Path::new(&selected)) == UpdateKind::Nup {
                    let nup = std::mem::take(&mut selected);
                    selected_nup.get_or_insert(Some(nup));
                } else if selected.is_empty() {
                    selected_nup.get_or_insert(Some(String::new()));
                }
                Ok(TitleUpdates {
                    selected,
                    selected_nup: selected_nup.flatten(),
                    paths,
                })
            }
        }
        deserializer.deserialize_map(UpdatesVisitor)
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DlcContainer {
    pub path: Option<String>,
    pub dlc_nca_list: Option<Vec<DlcNca>>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DlcNca {
    pub path: Option<String>,
    pub title_id: u64,
    pub is_enabled: bool,
}
impl<'de> Deserialize<'de> for DlcContainer {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct ContainerVisitor;
        impl<'de> serde::de::Visitor<'de> for ContainerVisitor {
            type Value = DlcContainer;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a DLC container object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut value = DlcContainer::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "path" => value.path = map.next_value()?,
                        "dlc_nca_list" => value.dlc_nca_list = map.next_value()?,
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(value)
            }
        }
        deserializer.deserialize_map(ContainerVisitor)
    }
}
impl<'de> Deserialize<'de> for DlcNca {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct NcaVisitor;
        impl<'de> serde::de::Visitor<'de> for NcaVisitor {
            type Value = DlcNca;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a DLC NCA object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut value = DlcNca::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "path" => value.path = map.next_value()?,
                        "title_id" => value.title_id = map.next_value()?,
                        "is_enabled" => value.is_enabled = map.next_value()?,
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(value)
            }
        }
        deserializer.deserialize_map(NcaVisitor)
    }
}

#[derive(Clone)]
pub struct SelectionStore {
    root: PathBuf,
}
impl SelectionStore {
    pub fn new(games_directory: PathBuf) -> Self {
        Self {
            root: games_directory,
        }
    }
    fn path(&self, application_base: u64, name: &str) -> PathBuf {
        self.root
            .join(format!("{application_base:016x}"))
            .join(name)
    }
    /// Where the NCAs an application's NSZ and XCZ packages decompress to
    /// are kept: a part of the game's cache, next to its CPU and shader caches.
    pub(crate) fn nca_cache(&self, application_base: u64) -> PathBuf {
        self.path(application_base, "cache")
            .join(crate::NCA_CACHE_PART)
    }
    /// The file that stores an application's selected updates and known update paths.
    pub fn updates_path(&self, application_base: u64) -> PathBuf {
        self.path(application_base, "updates.json")
    }
    /// The file that stores an application's DLC containers and enabled content.
    pub fn dlc_path(&self, application_base: u64) -> PathBuf {
        self.path(application_base, "dlc.json")
    }
    /// The application's known and selected updates. An `updates.json` that is not a file
    /// selects no update.
    pub fn updates(&self, application_base: u64) -> Result<TitleUpdates> {
        let path = self.updates_path(application_base);
        match fs::metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(TitleUpdates::default())
            }
            Err(error) => Err(error.into()),
            Ok(metadata) if !metadata.is_file() => Ok(TitleUpdates::no_update()),
            Ok(_) => read(&path),
        }
    }
    /// The update selected for the game file `game`, as [`TitleUpdates::selected`] gives it. A
    /// path that is not a file applies no update.
    pub fn saved_update(&self, application_base: u64, game: &Path) -> Result<Option<PathBuf>> {
        Ok(self
            .updates(application_base)?
            .selected(UpdateKind::of(game))
            .map(PathBuf::from))
    }
    pub fn dlc(&self, application_base: u64) -> Result<Vec<DlcContainer>> {
        let path = self.dlc_path(application_base);
        if !path.is_file() {
            return Ok(Vec::new());
        }
        read::<Option<Vec<DlcContainer>>>(&path)?.ok_or(CatalogError::NullDlcList)
    }
    pub fn save_updates(&self, application_base: u64, value: &TitleUpdates) -> Result<()> {
        write(&self.updates_path(application_base), value)
    }
    pub fn save_dlc(&self, application_base: u64, value: &[DlcContainer]) -> Result<()> {
        write(&self.dlc_path(application_base), value)
    }
}
pub(crate) fn read<T: DeserializeOwned + Default>(path: &Path) -> Result<T> {
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(T::default()),
        Err(e) => return Err(e.into()),
    };
    let mut data = Vec::new();
    file.take((4 << 20) + 1).read_to_end(&mut data)?;
    if data.len() > 4 << 20 {
        return Err(CatalogError::ResourceLimit);
    }
    // The file may start with a UTF-8 byte order mark; it is read as whitespace.
    if data.starts_with(&[0xef, 0xbb, 0xbf]) {
        data[..3].fill(b' ');
    }
    strip_json_extensions(&mut data);
    Ok(serde_json::from_slice(&data)?)
}
/// Preserve System.Text.Json's comment and trailing-comma options without
/// relaxing JSON strings, identifiers or numbers. Removed bytes become spaces.
fn strip_json_extensions(data: &mut [u8]) {
    let mut i = 0;
    while i < data.len() {
        match data[i] {
            b'"' => {
                i += 1;
                while i < data.len() {
                    if data[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if data[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            b'/' if data.get(i + 1) == Some(&b'/') => {
                while i < data.len() && !matches!(data[i], b'\n' | b'\r') {
                    data[i] = b' ';
                    i += 1;
                }
            }
            b'/' if data.get(i + 1) == Some(&b'*') => {
                let start = i;
                i += 2;
                while i + 1 < data.len() && &data[i..i + 2] != b"*/" {
                    i += 1
                }
                if i + 1 >= data.len() {
                    return;
                } // Leave the opener for serde's syntax error.
                i += 2;
                data[start..i].fill(b' ');
            }
            _ => i += 1,
        }
    }
    i = 0;
    while i < data.len() {
        if data[i] == b'"' {
            i += 1;
            while i < data.len() {
                if data[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if data[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if data[i] == b',' {
            let next = data[i + 1..].iter().find(|b| !b.is_ascii_whitespace());
            let previous = data[..i].iter().rev().find(|b| !b.is_ascii_whitespace());
            if matches!(next, Some(b'}' | b']'))
                && previous.is_some_and(|b| !matches!(b, b'{' | b'[' | b',' | b':'))
            {
                data[i] = b' '
            }
        }
        i += 1;
    }
}
pub(crate) fn write<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(crate::write_file_atomically(path, &bytes)?)
}
