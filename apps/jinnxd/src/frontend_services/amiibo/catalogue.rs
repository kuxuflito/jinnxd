use super::super::collation::Collation;
pub(super) use jinnxd_catalog::write_file_atomically as atomic_write;
use jinnxd_host::frontend::services::AmiiboFigure;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::HashSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Where the amiibo catalogue is published: the figures, their image
/// addresses and the games that read them.
const URL: &str = "https://raw.githubusercontent.com/Ryubing/Nfc/refs/heads/main/tags.json";
const MAX_BYTES: usize = 8 << 20;
const DAY: u64 = 24 * 60 * 60;
const RETRY: u64 = 10 * 60;
#[derive(Clone, Copy)]
pub(super) enum Refresh {
    Daily,
    Forced,
}
pub(super) struct Entry {
    pub figure: AmiiboFigure,
    pub image: Option<String>,
    games: HashSet<String>,
}
#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "PascalCase")]
struct Check {
    checked: String,
    #[serde(rename = "ETag")]
    etag: Option<String>,
}
pub(super) struct Catalogue {
    folder: PathBuf,
    entries: Vec<Entry>,
    check: Check,
    failed: Option<u64>,
    stamp: Option<(u64, SystemTime)>,
    memory_only: bool,
}
impl Catalogue {
    pub(super) fn new(folder: PathBuf) -> Self {
        let entries = read_bounded(&folder.join("Amiibo.json"), MAX_BYTES)
            .and_then(|bytes| parse(&bytes))
            .unwrap_or_default();
        let check = read_bounded(&folder.join("Amiibo.check.json"), 4096)
            .and_then(|bytes| serde_json::from_slice(&bytes).map_err(io::Error::other))
            .unwrap_or_default();
        Self {
            stamp: stamp(&folder.join("Amiibo.json")),
            memory_only: false,
            folder,
            entries,
            check,
            failed: None,
        }
    }
    pub(super) fn query(
        &mut self,
        title: u64,
        show_all: bool,
        online: bool,
        refresh: Refresh,
    ) -> (Vec<AmiiboFigure>, Option<&'static str>) {
        if let Err(error) = self.refresh(online, matches!(refresh, Refresh::Forced)) {
            log::warn!(target: "Application", "Couldn't refresh Amiibo catalogue: {error}");
        }
        let title = format!("{title:016X}");
        let collation = Collation::for_user();
        let mut figures: Vec<_> = self
            .entries
            .iter()
            .filter(|entry| show_all || entry.games.contains(&title))
            .map(|entry| entry.figure.clone())
            .collect();
        figures.sort_by(|a, b| {
            collation
                .compare(&a.series, &b.series)
                .then_with(|| collation.compare(&a.name, &b.name))
        });
        let error = if self.entries.is_empty() {
            Some(if online {
                "Couldn't connect."
            } else {
                "Online Amiibo catalogue is off."
            })
        } else {
            None
        };
        (figures, error)
    }
    fn refresh(&mut self, online: bool, force: bool) -> io::Result<()> {
        self.load_cache();
        if !online {
            return Ok(());
        }
        let now = epoch();
        let cached = !self.entries.is_empty();
        let checked = chrono::DateTime::parse_from_rfc3339(&self.check.checked)
            .ok()
            .and_then(|time| u64::try_from(time.timestamp()).ok());
        let due =
            force || !cached || checked.is_none_or(|checked| now < checked || now - checked >= DAY);
        if !due
            || !force
                && cached
                && self
                    .failed
                    .is_some_and(|failed| now >= failed && now - failed < RETRY)
        {
            return Ok(());
        }
        let tag = if force || !cached {
            None
        } else {
            self.check.etag.as_deref()
        };
        let conditional = tag.is_some();
        let response = download(URL, tag, MAX_BYTES);
        self.accept_response(response, conditional, now)
    }
    fn accept_response(
        &mut self,
        response: io::Result<Download>,
        conditional: bool,
        now: u64,
    ) -> io::Result<()> {
        match response {
            Ok(response) if response.status == 304 && conditional => {
                self.check.checked = chrono::Utc::now().to_rfc3339();
                self.failed = None;
            }
            Ok(response) if response.status == 200 => {
                let entries = match parse(&response.bytes) {
                    Ok(entries) => entries,
                    Err(error) => {
                        self.failed = Some(now);
                        return Err(error);
                    }
                };
                self.entries = entries;
                self.check = Check {
                    checked: chrono::Utc::now().to_rfc3339(),
                    etag: response.etag,
                };
                self.failed = None;
                let path = self.folder.join("Amiibo.json");
                match atomic_write(&path, &response.bytes) {
                    Ok(()) => {
                        self.stamp = stamp(&path);
                        self.memory_only = false;
                    }
                    Err(error) => {
                        self.memory_only = true;
                        log::warn!(target: "Application", "Couldn't save Amiibo catalogue: {error}");
                        return Ok(());
                    }
                }
            }
            result => {
                let error = result
                    .err()
                    .unwrap_or_else(|| io::Error::other("Unexpected catalogue HTTP status"));
                self.failed = Some(now);
                return Err(error);
            }
        }
        if let Err(error) = atomic_write(
            &self.folder.join("Amiibo.check.json"),
            &serde_json::to_vec(&self.check).map_err(io::Error::other)?,
        ) {
            log::warn!(target: "Application", "Couldn't save Amiibo catalogue check: {error}");
        }
        Ok(())
    }
    pub(super) fn image(&self, id: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|entry| entry.figure.id == id)?
            .image
            .as_deref()
    }
    fn load_cache(&mut self) {
        let path = self.folder.join("Amiibo.json");
        let current = stamp(&path);
        if self.memory_only || current == self.stamp {
            return;
        }
        self.stamp = current;
        self.entries = read_bounded(&path, MAX_BYTES)
            .and_then(|bytes| parse(&bytes))
            .unwrap_or_default();
    }
}
fn stamp(path: &Path) -> Option<(u64, SystemTime)> {
    let metadata = fs::metadata(path).ok()?;
    Some((metadata.len(), metadata.modified().ok()?))
}
fn parse(bytes: &[u8]) -> io::Result<Vec<Entry>> {
    let root: Value = serde_json::from_slice(bytes).map_err(io::Error::other)?;
    let rows = root["amiibo"]
        .as_array()
        .ok_or_else(|| io::Error::other("No Amiibo catalogue"))?;
    let mut ids = HashSet::new();
    let mut entries = Vec::new();
    for row in rows {
        let text = |key| row[key].as_str().unwrap_or_default();
        let (head, tail, name, series) = (
            text("head"),
            text("tail"),
            text("name"),
            text("amiiboSeries"),
        );
        if !half_id(head) || !half_id(tail) || name.trim().is_empty() || series.trim().is_empty() {
            continue;
        }
        let id = format!("{head}{tail}");
        if !ids.insert(id.to_ascii_uppercase()) {
            continue;
        }
        let games = row["gamesSwitch"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|game| game["gameID"].as_array().into_iter().flatten())
            .filter_map(Value::as_str)
            .map(str::to_ascii_uppercase)
            .collect();
        let image = text("image");
        let image = image.starts_with("https://").then(|| image.to_owned());
        entries.push(Entry {
            figure: AmiiboFigure {
                id,
                name: name.into(),
                series: series.into(),
                picture: None,
            },
            image,
            games,
        });
    }
    if entries.is_empty() {
        Err(io::Error::other("Empty Amiibo catalogue"))
    } else {
        Ok(entries)
    }
}
fn half_id(id: &str) -> bool {
    id.len() == 8 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}
pub(super) fn figure_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}
pub(super) fn epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
pub(super) struct Download {
    pub status: u16,
    pub etag: Option<String>,
    pub bytes: Vec<u8>,
}
pub(super) fn download(url: &str, etag: Option<&str>, maximum: usize) -> io::Result<Download> {
    let mut current = url::Url::parse(url).map_err(io::Error::other)?;
    for _ in 0..5 {
        if current.scheme() != "https" {
            return Err(io::Error::other("Amiibo URL requires HTTPS"));
        }
        let agent: ureq::Agent = jinnxd_services::network::http::agent_config(&current)
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(15)))
            .build()
            .into();
        let mut request = agent.get(current.as_str());
        if let Some(etag) = etag {
            request = request.header("If-None-Match", etag);
        }
        let mut response = request.call().map_err(io::Error::other)?;
        if response.status().is_redirection() && response.status().as_u16() != 304 {
            let location = response
                .headers()
                .get("Location")
                .and_then(|header| header.to_str().ok())
                .ok_or_else(|| io::Error::other("Missing Amiibo redirect"))?;
            current = current.join(location).map_err(io::Error::other)?;
            continue;
        }
        let status = response.status().as_u16();
        let etag = response
            .headers()
            .get("ETag")
            .and_then(|header| header.to_str().ok())
            .map(str::to_owned);
        if response
            .headers()
            .get("Content-Length")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<usize>().ok())
            .is_some_and(|length| length > maximum)
        {
            return Err(io::Error::other("Amiibo download exceeds size limit"));
        }
        let mut bytes = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(maximum as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > maximum {
            return Err(io::Error::other("Amiibo download exceeds size limit"));
        }
        return Ok(Download {
            status,
            etag,
            bytes,
        });
    }
    Err(io::Error::other("Too many Amiibo redirects"))
}
pub(super) fn read_bounded(path: &Path, maximum: usize) -> io::Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    if file.metadata()?.len() > maximum as u64 {
        return Err(io::Error::other("Amiibo file exceeds size limit"));
    }
    let mut bytes = Vec::new();
    file.take(maximum as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > maximum {
        return Err(io::Error::other("Amiibo file exceeds size limit"));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_catalogue_replace_preserves_the_persisted_check() {
        let folder = std::env::temp_dir().join(format!("amiibo-check-{}", std::process::id()));
        fs::create_dir_all(folder.join("Amiibo.json")).unwrap();
        let previous = Check {
            checked: "2026-10-25T10:00:00Z".into(),
            etag: Some("\"previous\"".into()),
        };
        let check_path = folder.join("Amiibo.check.json");
        atomic_write(&check_path, &serde_json::to_vec(&previous).unwrap()).unwrap();
        let mut catalogue = Catalogue::new(folder.clone());
        catalogue
            .accept_response(
                Ok(Download {
                    status: 200,
                    etag: Some("\"downloaded\"".into()),
                    bytes: serde_json::to_vec(&serde_json::json!({"amiibo": [{
                        "head": "00000000", "tail": "00000001",
                        "name": "Figure", "amiiboSeries": "Series"
                    }]}))
                    .unwrap(),
                }),
                false,
                epoch(),
            )
            .unwrap();
        assert!(catalogue.memory_only);
        assert_eq!(catalogue.entries.len(), 1);
        assert_eq!(catalogue.check.etag.as_deref(), Some("\"downloaded\""));
        let saved: Check = serde_json::from_slice(&fs::read(&check_path).unwrap()).unwrap();
        assert_eq!(saved.checked, previous.checked);
        assert_eq!(saved.etag, previous.etag);
        let restarted = Catalogue::new(folder);
        assert_eq!(restarted.check.checked, saved.checked);
        assert_eq!(restarted.check.etag, saved.etag);
    }
}
