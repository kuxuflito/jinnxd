use crate::access::Grant;
use axum::{
    Extension, Json,
    body::Body,
    extract::{Path as Route, State},
    http::{HeaderMap, StatusCode, header},
    response::Response,
};
use jinnxd_diagnostics::saves::{SaveArchiveKind, verify_save_archive};
use jinnxd_local::{ObjectId, SaveHistory, SaveOwner, SaveRevision, StagedObject};
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

const MAX_ARCHIVE_BYTES: u64 = 4 << 30;

pub(crate) struct Saves {
    directory: PathBuf,
}

impl Saves {
    pub(crate) fn new(directory: &Path) -> Self {
        Self {
            directory: directory.join("saves"),
        }
    }

    fn title_directory(&self, title: u64) -> PathBuf {
        self.directory.join(format!("{title:016x}"))
    }

    fn directory(&self, title: u64, owner: &SaveOwner) -> PathBuf {
        self.title_directory(title).join(owner.to_string())
    }

    pub(super) fn histories(&self, title: u64) -> io::Result<Vec<(SaveOwner, SaveHistory)>> {
        let entries = match fs::read_dir(self.title_directory(title)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut histories = Vec::new();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let Some(owner) = name
                .to_str()
                .and_then(|name| name.parse::<SaveOwner>().ok())
            else {
                continue;
            };
            let history = read_history(&entry.path())?;
            if history.current.is_some() || !history.revisions.is_empty() {
                histories.push((owner, history));
            }
        }
        histories.sort_by_cached_key(|(owner, _)| owner.to_string());
        Ok(histories)
    }
}

fn authorized(grant: &Grant, title: &str, owner: &str) -> Result<(u64, SaveOwner), StatusCode> {
    if title.len() != 16 || !title.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let title = u64::from_str_radix(title, 16).map_err(|_| StatusCode::BAD_REQUEST)?;
    let owner = owner.parse().map_err(|_| StatusCode::BAD_REQUEST)?;
    if !grant.can_access_save(&owner) {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok((title, owner))
}

pub(crate) async fn index(
    State(server): State<Arc<crate::http::Server>>,
    Extension(grant): Extension<Grant>,
    Route((title, owner)): Route<(String, String)>,
) -> Result<Json<SaveHistory>, StatusCode> {
    let (title, owner) = authorized(&grant, &title, &owner)?;
    let directory = server.saves.directory(title, &owner);
    Ok(Json(
        blocking(move || read_history(&directory).map_err(unavailable)).await?,
    ))
}

pub(crate) async fn archive(
    State(server): State<Arc<crate::http::Server>>,
    Extension(grant): Extension<Grant>,
    Route((title, owner, revision)): Route<(String, String, ObjectId)>,
) -> Result<Response, StatusCode> {
    let (title, owner) = authorized(&grant, &title, &owner)?;
    let directory = server.saves.directory(title, &owner);
    let (directory, snapshot) = blocking(move || {
        let history = read_history(&directory).map_err(unavailable)?;
        let revision = history
            .revisions
            .into_iter()
            .find(|entry| entry.id == revision)
            .ok_or(StatusCode::NOT_FOUND)?;
        Ok((directory, revision.snapshot))
    })
    .await?;
    crate::http::file_response(
        directory.join("archives").join(snapshot.id.to_string()),
        snapshot.length,
        "application/zip",
    )
    .await
}

pub(crate) async fn upload(
    State(server): State<Arc<crate::http::Server>>,
    Extension(grant): Extension<Grant>,
    Route((title, owner)): Route<(String, String)>,
    headers: HeaderMap,
    body: Body,
) -> Result<(StatusCode, Json<SaveRevision>), StatusCode> {
    let (title, owner) = authorized(&grant, &title, &owner)?;
    let length = crate::http::content_length(&headers)?;
    if length > MAX_ARCHIVE_BYTES {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let parent = expected_revision(&headers)?;
    let directory = server.saves.directory(title, &owner);
    let kind = match owner {
        SaveOwner::Profile(_) => SaveArchiveKind::User,
        SaveOwner::Device => SaveArchiveKind::Device,
    };
    let reader = crate::http::body_reader(body);
    let response = blocking(move || {
        let staged = StagedObject::copy(&directory.join("archives"), ".zip", reader, length)
            .map_err(|error| match error {
                jinnxd_local::ObjectError::Length(_) => StatusCode::BAD_REQUEST,
                _ => unavailable(error),
            })?;
        verify_save_archive(staged.path(), title, kind)
            .map_err(|_| StatusCode::UNPROCESSABLE_ENTITY)?;
        publish(&directory, staged, parent).map_err(unavailable)
    })
    .await?;
    let status = if response.committed {
        StatusCode::CREATED
    } else {
        StatusCode::CONFLICT
    };
    Ok((status, Json(response)))
}

fn expected_revision(headers: &HeaderMap) -> Result<Option<ObjectId>, StatusCode> {
    match (
        headers.get(header::IF_MATCH),
        headers.get(header::IF_NONE_MATCH),
    ) {
        (Some(parent), None) => parent
            .to_str()
            .ok()
            .and_then(|parent| parent.strip_prefix('"')?.strip_suffix('"'))
            .and_then(|parent| parent.parse().ok())
            .map(Some)
            .ok_or(StatusCode::BAD_REQUEST),
        (None, Some(fresh)) if fresh == "*" => Ok(None),
        (None, None) => Err(StatusCode::PRECONDITION_REQUIRED),
        _ => Err(StatusCode::BAD_REQUEST),
    }
}

fn publish(
    directory: &Path,
    staged: StagedObject,
    parent: Option<ObjectId>,
) -> Result<SaveRevision, Box<dyn std::error::Error>> {
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("history.lock"))?;
    lock.lock()?;
    let mut history = read_history(directory)?;
    let snapshot = staged.object().clone();
    let id = ObjectId::digest(&serde_json::to_vec(&(&parent, &snapshot))?);
    if let Some(existing) = history.revisions.iter().find(|revision| revision.id == id) {
        return Ok(existing.clone());
    }
    let committed = history.current == parent;
    let revision = SaveRevision {
        id,
        parent,
        snapshot,
        committed,
    };
    staged.publish(
        &directory
            .join("archives")
            .join(revision.snapshot.id.to_string()),
    )?;
    if committed {
        history.current = Some(revision.id.clone());
    }
    history.revisions.push(revision.clone());
    jinnxd_catalog::write_file_atomically(
        &directory.join("history.json"),
        &serde_json::to_vec(&history)?,
    )?;
    Ok(revision)
}

fn read_history(directory: &Path) -> io::Result<SaveHistory> {
    match File::open(directory.join("history.json")) {
        Ok(file) => Ok(serde_json::from_reader(std::io::BufReader::new(file))?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(SaveHistory::default()),
        Err(error) => Err(error),
    }
}

async fn blocking<T: Send + 'static>(
    task: impl FnOnce() -> Result<T, StatusCode> + Send + 'static,
) -> Result<T, StatusCode> {
    tokio::task::spawn_blocking(task)
        .await
        .map_err(unavailable)?
}

fn unavailable(error: impl std::fmt::Display) -> StatusCode {
    crate::http::internal(error)
}
