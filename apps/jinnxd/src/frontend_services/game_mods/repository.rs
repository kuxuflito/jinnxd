//! The mod repository, format 1 as its `FORMAT.md` defines it: the index of the mods the Mods
//! menu offers, read from a web address or a folder, and the files an install fetches. The last
//! index read is kept at `<data>/cache/mod-repository/index.json` with the base it came from,
//! for when the repository cannot be read.
use super::importing::safe_path;
use crate::frontend_services::store::{self, Result};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

/// The index format this version reads.
const FORMAT: u64 = 1;
/// The largest index read.
const MAX_INDEX_BYTES: u64 = 16 << 20;
/// How long a read index is used before the menu reads it again.
const READ_INTERVAL: Duration = Duration::from_secs(60);
/// How long an index read waits for a connection and for each read before the kept copy serves:
/// the menu waits for it.
const INDEX_WAIT: Duration = Duration::from_secs(3);
/// How long an index read may take in all.
const INDEX_TOTAL_WAIT: Duration = Duration::from_secs(10);
/// How long a download waits for a connection and for each read; a download that keeps
/// receiving data has no total limit.
const DOWNLOAD_WAIT: Duration = Duration::from_secs(20);
/// The kept copy of the last index read, under the data folder.
const CACHE_FILE: &str = "cache/mod-repository/index.json";

/// The repository's mods and its menu categories.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Index {
    pub(super) categories: Vec<Category>,
    pub(super) mods: Vec<Mod>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Category {
    pub(super) id: String,
    pub(super) name: String,
    /// At most one mod of the category is enabled for a game.
    pub(super) exclusive: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Mod {
    pub(super) application_id: String,
    pub(super) id: String,
    pub(super) name: String,
    pub(super) version: String,
    pub(super) category: String,
    pub(super) summary: String,
    pub(super) authors: Vec<String>,
    pub(super) licence: String,
    #[serde(default)]
    pub(super) conflicts: Vec<String>,
    pub(super) games: Vec<Game>,
    /// Per-game settings the mod suggests, in the layout of a game's settings file.
    #[serde(default)]
    pub(super) settings: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub(super) variants: Vec<Variant>,
    pub(super) files: Vec<File>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Game {
    pub(super) version: String,
    pub(super) build_id: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Variant {
    pub(super) id: String,
    pub(super) name: String,
    /// Settings the variant suggests besides the mod's; its value wins on the same setting.
    #[serde(default)]
    pub(super) settings: serde_json::Map<String, serde_json::Value>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct File {
    /// The file's path from the base.
    pub(super) source: String,
    pub(super) destination: Destination,
    pub(super) variant: Option<String>,
    /// Where the file goes in its mod folder, or from the SD card root.
    pub(super) path: String,
    pub(super) size: u64,
    pub(super) sha256: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Destination {
    Mod,
    Sdcard,
}

impl Mod {
    /// The game the mod is for.
    pub(super) fn application(&self) -> Option<u64> {
        let id = &self.application_id;
        (id.len() == 16
            && id
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
        .then(|| u64::from_str_radix(id, 16).ok())
        .flatten()
    }

    /// Whether the mod fits the game whose `main` module has build id `build`.
    pub(super) fn fits(&self, build: &[u8]) -> bool {
        self.games
            .iter()
            .filter_map(|game| hex_bytes(&game.build_id))
            .any(|listed| same_build(&listed, build))
    }

    /// The mod folder of `variant`.
    pub(super) fn folder(&self, variant: Option<&str>) -> String {
        folder_name(&self.id, variant)
    }

    /// The mod's folders: one per variant, or one.
    pub(super) fn folders(&self) -> Vec<(Option<&str>, String)> {
        if self.variants.is_empty() {
            vec![(None, self.folder(None))]
        } else {
            self.variants
                .iter()
                .map(|variant| (Some(variant.id.as_str()), self.folder(Some(&variant.id))))
                .collect()
        }
    }

    /// Whether this mod and `other` may not be enabled together: either lists the other.
    pub(super) fn conflicts_with(&self, other: &Mod) -> bool {
        self.conflicts.contains(&other.id) || other.conflicts.contains(&self.id)
    }

    /// Why the entry cannot be installed safely: ids that are not folder names, or files whose
    /// paths or hashes are not of the format.
    fn invalid(&self) -> Option<String> {
        if self.application().is_none() {
            return Some(format!("application id '{}'", self.application_id));
        }
        if let Some(id) = std::iter::once(&self.id)
            .chain(self.variants.iter().map(|variant| &variant.id))
            .find(|id| !word_id(id))
        {
            return Some(format!("id '{id}'"));
        }
        for file in &self.files {
            let variant_known = match &file.variant {
                Some(variant) => self.variants.iter().any(|known| &known.id == variant),
                None => self.variants.is_empty() || file.destination == Destination::Sdcard,
            };
            if !variant_known
                || safe_path(&file.source).is_err()
                || safe_path(&file.path).is_err()
                || hex_bytes(&file.sha256).is_none_or(|hash| hash.len() != 32)
            {
                return Some(format!("file '{}'", file.source));
            }
        }
        None
    }
}

/// The folder of mod `id`'s `variant`: `<mod id>`, or `<mod id>.<variant id>`.
pub(super) fn folder_name(id: &str, variant: Option<&str>) -> String {
    match variant {
        Some(variant) => format!("{id}.{variant}"),
        None => id.to_owned(),
    }
}

/// Lower-case words of letters and digits joined by `-`, as mod and variant ids are.
fn word_id(id: &str) -> bool {
    !id.is_empty()
        && id.split('-').all(|word| {
            !word.is_empty()
                && word
                    .bytes()
                    .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9'))
        })
}

/// The bytes of hex digits `text`, of either case.
fn hex_bytes(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(text.get(at..at + 2)?, 16).ok())
        .collect()
}

/// Two build ids match when one is the other followed only by zero bytes.
fn same_build(a: &[u8], b: &[u8]) -> bool {
    let trimmed = |bytes: &[u8]| {
        let end = bytes
            .iter()
            .rposition(|&byte| byte != 0)
            .map_or(0, |at| at + 1);
        bytes[..end].to_vec()
    };
    trimmed(a) == trimmed(b)
}

/// Where a repository is: a base URL or a local folder.
#[derive(Clone)]
pub(super) enum Location {
    Web(url::Url),
    Folder(PathBuf),
}

/// What a read of the repository fetches, which sets how long it waits.
#[derive(Clone, Copy)]
pub(super) enum Fetch {
    /// The index, which the menu waits for.
    Index,
    /// A file an install downloads.
    File,
}

impl Location {
    /// The location the `mods.repository` setting `setting` names; none when it is not a
    /// usable web address.
    pub(super) fn of(setting: &str) -> Option<Self> {
        if setting.starts_with("http://") || setting.starts_with("https://") {
            let base = format!("{}/", setting.trim_end_matches('/'));
            url::Url::parse(&base).ok().map(Self::Web)
        } else {
            Some(Self::Folder(PathBuf::from(setting)))
        }
    }

    /// A reader of the file at `relative`, a path from the base.
    pub(super) fn open(
        &self,
        relative: &str,
        fetch: Fetch,
    ) -> std::result::Result<Box<dyn Read>, String> {
        let relative = safe_path(relative)
            .map_err(|_| format!("{relative} is not a path inside the repository"))?;
        match self {
            Self::Web(base) => {
                let mut url = base.clone();
                url.path_segments_mut()
                    .map_err(|()| format!("{base} is not a base address"))?
                    .pop_if_empty()
                    .extend(
                        relative
                            .components()
                            .map(|part| part.as_os_str().to_string_lossy()),
                    );
                let (wait, total) = match fetch {
                    Fetch::Index => (INDEX_WAIT, Some(INDEX_TOTAL_WAIT)),
                    Fetch::File => (DOWNLOAD_WAIT, None),
                };
                let agent: ureq::Agent = jinnxd_services::network::http::agent_config(&url)
                    .max_redirects(5)
                    .timeout_resolve(Some(wait))
                    .timeout_connect(Some(wait))
                    .timeout_per_read(Some(wait))
                    .timeout_global(total)
                    .build()
                    .into();
                let response = agent
                    .get(url.as_str())
                    .call()
                    .map_err(|error| error.to_string())?;
                Ok(Box::new(response.into_body().into_reader()))
            }
            Self::Folder(base) => std::fs::File::open(base.join(relative))
                .map(|file| Box::new(file) as Box<dyn Read>)
                .map_err(|error| error.to_string()),
        }
    }
}

/// An index the menu shows, with where it came from and whether it is the repository's
/// current one.
#[derive(Clone)]
pub(super) struct Listing {
    pub(super) index: Arc<Index>,
    pub(super) location: Location,
    pub(super) out_of_date: bool,
}

/// The last index read, which the menu uses for a minute. The services worker keeps one.
#[derive(Default)]
pub(crate) struct RepositoryReads {
    last: Option<(String, Instant, Listing)>,
}

impl RepositoryReads {
    /// The index of the repository at `base`, read again when `refresh` asks, when the last
    /// read is older than a minute or was of another base. When the repository cannot be read,
    /// the copy kept under `data` serves if it came from `base`.
    pub(super) fn listing(&mut self, base: &str, data: &Path, refresh: bool) -> Result<Listing> {
        if !refresh
            && let Some((last, at, listing)) = &self.last
            && last == base
            && at.elapsed() < READ_INTERVAL
        {
            return Ok(listing.clone());
        }
        let location = Location::of(base).ok_or_else(|| unreadable(base))?;
        let cache = data.join(CACHE_FILE);
        let read = read_index(&location)
            .map_err(|error| {
                log::warn!(target: "Application", "Couldn't read the mod repository at {base}: {error}");
                unreadable(base)
            })
            .and_then(|bytes| {
                parse(base, &bytes).inspect_err(|error| {
                    log::warn!(target: "Application", "{error}");
                })
            });
        let listing = match read {
            Ok(index) => {
                keep(&cache, base, &index);
                Listing {
                    index: Arc::new(index),
                    location,
                    out_of_date: false,
                }
            }
            Err(error) => Listing {
                index: Arc::new(kept(&cache, base).ok_or(error)?),
                location,
                out_of_date: true,
            },
        };
        self.last = Some((base.to_owned(), Instant::now(), listing.clone()));
        Ok(listing)
    }
}

/// The bytes of the repository's index, refused past `MAX_INDEX_BYTES`.
fn read_index(location: &Location) -> std::result::Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    location
        .open("index.json", Fetch::Index)?
        .take(MAX_INDEX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_INDEX_BYTES {
        return Err(format!("index.json is larger than {MAX_INDEX_BYTES} bytes"));
    }
    Ok(bytes)
}

fn unreadable(base: &str) -> String {
    format!("Couldn't read the mod repository at {base}.")
}

/// The index in `bytes` from the repository at `base`: refused unless its format is 1; its
/// entries that cannot be installed safely are left out.
pub(super) fn parse(base: &str, bytes: &[u8]) -> Result<Index> {
    let document: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|_| format!("The mod repository at {base} has a damaged index."))?;
    let format = document["format"].as_u64();
    if format != Some(FORMAT) {
        return Err(format!(
            "The mod repository at {base} uses an index format this version can't read."
        ));
    }
    let mut index: Index = serde_json::from_value(document)
        .map_err(|_| format!("The mod repository at {base} has a damaged index."))?;
    index.mods.retain(|entry| match entry.invalid() {
        Some(reason) => {
            log::warn!(target: "Application", "Skipping mod '{}' of the mod repository at {base}: invalid {reason}", entry.id);
            false
        }
        None => true,
    });
    Ok(index)
}

/// The kept copy of the last index read.
#[derive(Deserialize, Serialize)]
struct Kept {
    base: String,
    index: Index,
}

fn keep(cache: &Path, base: &str, index: &Index) {
    let kept = Kept {
        base: base.to_owned(),
        index: index.clone(),
    };
    let written = serde_json::to_vec(&kept)
        .map_err(|error| error.to_string())
        .and_then(|bytes| store::durable_bytes(cache, &bytes).map_err(|error| error.to_string()));
    if let Err(error) = written {
        log::warn!(target: "Application", "Couldn't keep the mod repository's index at {}: {error}", cache.display());
    }
}

/// The kept index of the repository at `base`.
pub(super) fn kept_index(data: &Path, base: &str) -> Option<Index> {
    kept(&data.join(CACHE_FILE), base)
}

fn kept(cache: &Path, base: &str) -> Option<Index> {
    let bytes = std::fs::read(cache).ok()?;
    let kept: Kept = serde_json::from_slice(&bytes).ok()?;
    (kept.base == base).then_some(kept.index)
}
