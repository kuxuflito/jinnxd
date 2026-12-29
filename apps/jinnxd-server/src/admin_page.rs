use crate::{
    access::{Access, Grant},
    admin_library, admin_preparation,
    catalog::{Catalog, Error as CatalogError},
    html::{self, Page},
    http::internal,
    jobs::{EnqueueError, Jobs},
    listener::{HTTP_PORT, restrict_loopback_hosts, shutdown_signal},
    pairing::Requests,
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use jinnxd_local::{ObjectId, PAIRING_CODE_LENGTH, PreparationJob};
use serde::Deserialize;
use std::{ffi::OsString, fmt::Write, io, net::SocketAddr, path::PathBuf};

pub(super) struct Options {
    address: SocketAddr,
    certificate: Option<PathBuf>,
}

impl Options {
    pub(super) fn parse(args: &[OsString]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut options = Self {
            address: SocketAddr::from(([127, 0, 0, 1], 8788)),
            certificate: None,
        };
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            let value = args.next().ok_or("admin page options require values")?;
            match flag.to_str() {
                Some("--bind") => {
                    options.address = value.to_str().ok_or("invalid bind address")?.parse()?;
                }
                Some("--certificate") => options.certificate = Some(value.into()),
                _ => {
                    return Err(
                        format!("unknown admin page option {}", flag.to_string_lossy()).into(),
                    );
                }
            }
        }
        Ok(options)
    }
}

#[derive(Clone)]
struct AdminPage {
    directory: PathBuf,
    certificate: Option<PathBuf>,
}

pub(super) async fn serve(directory: PathBuf, options: Options) -> io::Result<()> {
    Catalog::new(directory.clone())
        .refresh_package_choices()
        .map_err(io::Error::other)?;
    let listener = tokio::net::TcpListener::bind(options.address).await?;
    let listening = listener.local_addr()?;
    let state = AdminPage {
        directory,
        certificate: options.certificate,
    };
    let router = Router::new()
        .route("/", get(|| async { Redirect::to("/library") }))
        .route("/pairing", get(page))
        .route("/pairing/{request}/{decision}", post(decide))
        .route("/library", get(library))
        .route("/library/{release}", get(release_details))
        .route("/library/{release}/cover", get(cover))
        .route("/library/{release}/base", post(publish_base))
        .route(
            "/library/{release}/publish",
            post(publish_selection).layer(DefaultBodyLimit::max(64 * 1024)),
        )
        .route(
            "/library/{release}/preparation",
            post(enqueue).layer(DefaultBodyLimit::max(64 * 1024)),
        )
        .with_state(state);
    let router = restrict_loopback_hosts(router, listening, HTTP_PORT);
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn page(State(state): State<AdminPage>) -> Result<Response, StatusCode> {
    let html = tokio::task::spawn_blocking(move || {
        let fingerprint = state
            .certificate
            .as_deref()
            .map(crate::http::certificate_fingerprint)
            .transpose()?;
        let requests = Requests::new(&state.directory).list()?;
        Ok::<_, io::Error>(pairing_document(&requests, fingerprint.as_ref()))
    })
    .await
    .map_err(internal)?
    .map_err(internal)?;
    Ok(html::response(html))
}

fn pairing_document(requests: &[ObjectId], fingerprint: Option<&ObjectId>) -> String {
    let mut html = html::document(Page::Pairing);
    html.push_str(
        "<div class=\"section-head\"><h1>Pairing requests</h1><a href=\"/pairing\">Refresh</a></div>",
    );
    if requests.is_empty() {
        html.push_str(
            "<p>No pending requests. Select <strong>Pair</strong> in the emulator to send one.</p>",
        );
    } else {
        html.push_str(
            "<p>Match the code shown in jinnxd, then select <strong>Approve</strong>.</p>",
        );
    }
    for request in requests {
        let id = request.to_string();
        let code = &id[..PAIRING_CODE_LENGTH];
        write!(
            html,
            r#"<form class="request" method="post">
<code>{code}</code>
<div class="actions">
<button formaction="/pairing/{id}/deny" type="submit">Deny</button>
<button class="approve" formaction="/pairing/{id}/approve" type="submit">Approve</button>
</div>
</form>"#
        )
        .expect("writing to a String cannot fail");
    }
    if let Some(fingerprint) = fingerprint {
        write!(
            html,
            "<details><summary>Server fingerprint</summary><code>{fingerprint}</code></details>"
        )
        .expect("writing to a String cannot fail");
    }
    html
}

async fn library(State(state): State<AdminPage>) -> Result<Response, StatusCode> {
    tokio::task::spawn_blocking(move || {
        let mut html = html::document(Page::Library);
        html.push_str("<h1>Library</h1>");
        admin_library::list(&state.directory, &mut html).map_err(internal)?;
        Ok(html::response(html))
    })
    .await
    .map_err(internal)?
}

async fn release_details(
    State(state): State<AdminPage>,
    Path(id): Path<ObjectId>,
) -> Result<Response, StatusCode> {
    tokio::task::spawn_blocking(move || {
        let catalog = Catalog::new(state.directory.clone());
        let library = catalog.library().map_err(internal)?;
        let release = library
            .releases
            .iter()
            .find(|release| release.id == id)
            .ok_or(StatusCode::NOT_FOUND)?;
        let mut html = html::document(Page::Library);
        html.push_str("<a class=\"back\" href=\"/library\">Back to Library</a>");
        admin_library::release_heading(&mut html, release);
        let choices = catalog.choices(release, &library.releases);
        match choices {
            Ok(choices) => admin_library::write_choices(&mut html, release, Some(&choices)),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't list content choices for {id}: {error}");
                admin_library::write_choices(&mut html, release, None);
            }
        }
        admin_preparation::write_controls(&mut html, &id, &Jobs::new(&state.directory))
            .map_err(internal)?;
        admin_library::details(&state.directory, release, &library.releases, &mut html)
            .map_err(internal)?;
        crate::cache_diagnostics::Reports::new(&state.directory)
            .write_history(&mut html, &id)
            .map_err(internal)?;
        Ok(html::response(html))
    })
    .await
    .map_err(internal)?
}

async fn cover(
    State(state): State<AdminPage>,
    Path(id): Path<ObjectId>,
) -> Result<Response, StatusCode> {
    let (path, length) = tokio::task::spawn_blocking(move || {
        let catalog = Catalog::new(state.directory);
        let thumbnail = catalog
            .release(&id)
            .map_err(internal)?
            .and_then(|release| release.thumbnail)
            .ok_or(StatusCode::NOT_FOUND)?;
        Ok::<_, StatusCode>((catalog.object_path(&thumbnail.id), thumbnail.length))
    })
    .await
    .map_err(internal)??;
    crate::http::file_response(path, length, "image/png").await
}

async fn publish_base(
    State(state): State<AdminPage>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
) -> Result<Redirect, StatusCode> {
    same_origin(&headers)?;
    let base = tokio::task::spawn_blocking(move || {
        let catalog = Catalog::new(state.directory);
        let release = catalog
            .release(&id)
            .map_err(internal)?
            .ok_or(StatusCode::NOT_FOUND)?;
        catalog.publish_base(&release).map_err(internal)
    })
    .await
    .map_err(internal)??;
    Ok(Redirect::to(&format!("/library/{base}")))
}

async fn publish_selection(
    State(state): State<AdminPage>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
    form: Bytes,
) -> Result<Redirect, StatusCode> {
    same_origin(&headers)?;
    let selected = tokio::task::spawn_blocking(move || {
        let catalog = Catalog::new(state.directory);
        match catalog.publish_selection(&id, &form) {
            Ok(Some(id)) => Ok(id),
            Ok(None) => Err(StatusCode::NOT_FOUND),
            Err(CatalogError::InvalidSelection) => Err(StatusCode::BAD_REQUEST),
            Err(error) => Err(internal(error)),
        }
    })
    .await
    .map_err(internal)??;
    Ok(Redirect::to(&format!("/library/{selected}")))
}

async fn enqueue(
    State(state): State<AdminPage>,
    Path(release): Path<ObjectId>,
    headers: HeaderMap,
    form: Bytes,
) -> Result<Redirect, StatusCode> {
    same_origin(&headers)?;
    let target = form_urlencoded::parse(&form)
        .find_map(|(key, value)| (key == "target").then_some(value))
        .and_then(|value| serde_json::from_str(&value).ok())
        .ok_or(StatusCode::BAD_REQUEST)?;
    let location = format!("/library/{release}#preparation");
    tokio::task::spawn_blocking(move || {
        Jobs::new(&state.directory)
            .enqueue(PreparationJob { release, target })
            .map_err(|error| match error {
                EnqueueError::UnknownRelease => StatusCode::NOT_FOUND,
                EnqueueError::ContributionTarget => StatusCode::BAD_REQUEST,
                error => internal(error),
            })
    })
    .await
    .map_err(internal)??;
    Ok(Redirect::to(&location))
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Decision {
    Approve,
    Deny,
}

async fn decide(
    State(state): State<AdminPage>,
    Path((request, decision)): Path<(ObjectId, Decision)>,
    headers: HeaderMap,
) -> Result<Response, StatusCode> {
    same_origin(&headers)?;
    let result = tokio::task::spawn_blocking(move || {
        let requests = Requests::new(&state.directory);
        let request = request.to_string();
        match decision {
            Decision::Approve => requests
                .approve(&request, &Access::new(&state.directory), &Grant::default())
                .map(drop),
            Decision::Deny => requests.deny(&request),
        }
    })
    .await
    .map_err(internal)?;
    match result {
        Ok(()) => Ok(Redirect::to("/pairing").into_response()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok((
            StatusCode::NOT_FOUND,
            "This pairing request expired or was already handled.",
        )
            .into_response()),
        Err(error) => Err(internal(error)),
    }
}

fn same_origin(headers: &HeaderMap) -> Result<(), StatusCode> {
    if headers
        .get("sec-fetch-site")
        .is_some_and(|site| site == "same-origin")
    {
        Ok(())
    } else {
        Err(StatusCode::FORBIDDEN)
    }
}
