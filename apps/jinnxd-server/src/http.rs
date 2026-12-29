use crate::{
    access::{Access, Grant},
    artifacts::Contribution,
    catalog::Catalog,
    listener::{HTTP_PORT, HTTPS_PORT, restrict_loopback_hosts, shutdown_signal},
};
use axum::{
    Extension, Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use futures_util::TryStreamExt;
use jinnxd_local::{
    Advertisement, CacheDiagnostics, CacheManifest, Object, ObjectError, ObjectId, PackageFormat,
    SaveAccess, StagedObject,
};
use std::{io, net::SocketAddr, path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;
use tokio_util::io::{ReaderStream, StreamReader, SyncIoBridge};
mod workers;

const MAX_CONCURRENT_CONTRIBUTION_UPLOADS: usize = 8;

/// The key of the grant that authorized a request, as its handlers receive it.
#[derive(Clone)]
struct GrantKey(ObjectId);

pub(crate) struct TlsFiles {
    pub(crate) certificate: PathBuf,
    pub(crate) key: PathBuf,
}

pub(crate) fn certificate_fingerprint(path: &std::path::Path) -> io::Result<ObjectId> {
    use rustls::pki_types::{CertificateDer, pem::PemObject};
    let leaf = CertificateDer::from_pem_file(path).map_err(io::Error::other)?;
    jinnxd_local::public_key_fingerprint(&leaf).map_err(io::Error::other)
}

pub(crate) struct Announcement {
    pub(crate) name: String,
    pub(crate) hostname: String,
}

pub(crate) struct Server {
    catalog: Catalog,
    access: Access,
    pub(crate) saves: crate::saves::Saves,
    pub(crate) artifacts: crate::artifacts::Artifacts,
    // Temporary upload files use separate capacity until pending storage admits them.
    contribution_upload_slots: Semaphore,
    cache_diagnostics: crate::cache_diagnostics::Reports,
    imports: PathBuf,
    pairing: crate::pairing::Requests,
    jobs: crate::jobs::Jobs,
}

pub(crate) async fn serve(
    directory: PathBuf,
    address: SocketAddr,
    tls: Option<TlsFiles>,
    announcement: Option<Announcement>,
) -> Result<(), io::Error> {
    if !address.ip().is_loopback() && tls.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "LAN binding requires HTTPS",
        ));
    }
    let access = Access::new(&directory);
    let jobs = crate::jobs::Jobs::new(&directory);
    jobs.list()?;
    let server = Arc::new(Server {
        imports: directory.join("imports"),
        pairing: crate::pairing::Requests::new(&directory),
        jobs,
        saves: crate::saves::Saves::new(&directory),
        artifacts: crate::artifacts::Artifacts::new(&directory),
        contribution_upload_slots: Semaphore::new(MAX_CONCURRENT_CONTRIBUTION_UPLOADS),
        cache_diagnostics: crate::cache_diagnostics::Reports::new(&directory),
        catalog: Catalog::new(directory),
        access,
    });
    let listener = std::net::TcpListener::bind(address)?;
    listener.set_nonblocking(true)?;
    let listening = listener.local_addr()?;
    let default_port = if tls.is_some() { HTTPS_PORT } else { HTTP_PORT };
    let router = restrict_loopback_hosts(routes(server), listening, default_port);
    let handle = axum_server::Handle::new();
    let stop = handle.clone();
    let interrupt = tokio::spawn(async move {
        shutdown_signal().await;
        stop.shutdown();
    });
    let result = async {
        if let Some(tls) = tls {
            drop(rustls::crypto::ring::default_provider().install_default());
            let fingerprint = certificate_fingerprint(&tls.certificate)?;
            let config =
                axum_server::tls_rustls::RustlsConfig::from_pem_file(tls.certificate, tls.key)
                    .await?;
            let listener = axum_server::from_tcp_rustls(listener, config)?.handle(handle);
            let advertisement = announcement
                .map(|announcement| {
                    Advertisement::start(
                        &announcement.name,
                        &announcement.hostname,
                        listening,
                        &fingerprint,
                    )
                })
                .transpose()
                .map_err(io::Error::other)?;
            let served = listener.serve(router.into_make_service()).await;
            let withdrawn = match advertisement {
                Some(advertisement) => {
                    tokio::task::spawn_blocking(move || advertisement.withdraw())
                        .await
                        .map_err(io::Error::other)
                        .and_then(|result| result.map_err(io::Error::other))
                }
                None => Ok(()),
            };
            served.and(withdrawn)
        } else {
            axum_server::from_tcp(listener)?
                .handle(handle)
                .serve(router.into_make_service())
                .await
        }
    }
    .await;
    interrupt.abort();
    result
}

async fn pairing(
    State(server): State<Arc<Server>>,
    method: Method,
    headers: HeaderMap,
) -> Result<Response, StatusCode> {
    use crate::pairing::{Action, Status};
    let token = token(&headers).ok_or(StatusCode::UNAUTHORIZED)?;
    let token = token
        .parse::<ObjectId>()
        .map_err(|_| StatusCode::UNAUTHORIZED)?;
    let request = Access::token_digest(&token);
    let action = if method == Method::POST {
        Action::Submit
    } else {
        Action::Poll
    };
    let status = tokio::task::spawn_blocking(move || {
        server.pairing.status(&server.access, &request, action)
    })
    .await
    .map_err(internal)?
    .map_err(internal)?;
    Ok(match status {
        Status::Approved(credential) => Json(credential).into_response(),
        Status::Pending => StatusCode::ACCEPTED.into_response(),
        Status::Expired => StatusCode::NOT_FOUND.into_response(),
    })
}

async fn import(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, StatusCode> {
    const MAX_PACKAGE_BYTES: u64 = 128 << 30;
    if !grant.library_upload {
        return Err(StatusCode::FORBIDDEN);
    }
    let length = content_length(&headers)?;
    if length > MAX_PACKAGE_BYTES {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let extension = headers
        .get("x-jinnxd-package-format")
        .and_then(|value| value.to_str().ok())
        .filter(|extension| extension.bytes().all(|byte| byte.is_ascii_alphanumeric()))
        .ok_or(StatusCode::BAD_REQUEST)?;
    let path = PathBuf::from(format!("{id}.{extension}"));
    let format = PackageFormat::from_path(&path).ok_or(StatusCode::BAD_REQUEST)?;
    let destination = server.imports.join(format!("{id}.{}", format.extension()));
    let input = body_reader(body);
    tokio::task::spawn_blocking(move || {
        retain_object(&destination, Object { id, length }, input)?;
        Ok(StatusCode::CREATED)
    })
    .await
    .map_err(internal)?
}

async fn profile_access(Extension(grant): Extension<Grant>) -> Json<bool> {
    Json(grant.contribute_profiles)
}

async fn shader_access(Extension(grant): Extension<Grant>) -> Json<bool> {
    Json(grant.build_worker)
}

async fn capture_access(Extension(grant): Extension<Grant>) -> Json<bool> {
    Json(grant.contribute_shaders)
}

async fn upload_profile(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path((release, id)): Path<(ObjectId, ObjectId)>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, StatusCode> {
    if !grant.contribute_profiles {
        return Err(StatusCode::FORBIDDEN);
    }
    upload_contribution(
        server,
        release,
        id,
        headers,
        body,
        Contribution::Profile,
        grant_key,
    )
    .await
}

async fn upload_shader(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path((release, id)): Path<(ObjectId, ObjectId)>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, StatusCode> {
    if !grant.build_worker {
        return Err(StatusCode::FORBIDDEN);
    }
    upload_contribution(
        server,
        release,
        id,
        headers,
        body,
        Contribution::Shader,
        grant_key,
    )
    .await
}

async fn upload_capture(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path((release, id)): Path<(ObjectId, ObjectId)>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, StatusCode> {
    if !grant.contribute_shaders {
        return Err(StatusCode::FORBIDDEN);
    }
    upload_contribution(
        server,
        release,
        id,
        headers,
        body,
        Contribution::Capture,
        grant_key,
    )
    .await
}

async fn upload_contribution(
    server: Arc<Server>,
    release: ObjectId,
    id: ObjectId,
    headers: HeaderMap,
    body: Body,
    kind: Contribution,
    grant_key: ObjectId,
) -> Result<StatusCode, StatusCode> {
    let length = content_length(&headers)?;
    if length > kind.max_upload_bytes() {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let input = body_reader(body);
    tokio::task::spawn_blocking(move || {
        let _slot = server
            .contribution_upload_slots
            .try_acquire()
            .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
        if server
            .catalog
            .release(&release)
            .map_err(internal)?
            .is_none()
        {
            return Err(StatusCode::NOT_FOUND);
        }
        let staged = stage_object(
            &server.artifacts.upload_directory(),
            &Object { id, length },
            input,
        )?;
        server
            .artifacts
            .uploads(kind, &release, &grant_key)
            .and_then(|uploads| uploads.retain(staged))
            .map_err(|error| match error {
                crate::artifacts::Error::UploadsFull => StatusCode::INSUFFICIENT_STORAGE,
                error => internal(error),
            })?;
        Ok(StatusCode::CREATED)
    })
    .await
    .map_err(internal)?
}

async fn commit_captures(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path(release): Path<ObjectId>,
    Json(manifest): Json<CacheManifest>,
) -> Result<StatusCode, StatusCode> {
    if !grant.contribute_shaders {
        return Err(StatusCode::FORBIDDEN);
    }
    if !matches!(
        manifest.target,
        jinnxd_local::CacheTarget::ShaderCapture { .. }
    ) {
        return Err(StatusCode::BAD_REQUEST);
    }
    publish_shaders(server, release, manifest, Contribution::Capture, grant_key).await
}

async fn commit_shaders(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path(release): Path<ObjectId>,
    Json(manifest): Json<CacheManifest>,
) -> Result<StatusCode, StatusCode> {
    if !grant.build_worker {
        return Err(StatusCode::FORBIDDEN);
    }
    if !matches!(
        manifest.target,
        jinnxd_local::CacheTarget::Shader { .. }
            | jinnxd_local::CacheTarget::ShaderTranslation { .. }
    ) {
        return Err(StatusCode::BAD_REQUEST);
    }
    publish_shaders(server, release, manifest, Contribution::Shader, grant_key).await
}

async fn publish_shaders(
    server: Arc<Server>,
    release: ObjectId,
    manifest: CacheManifest,
    kind: Contribution,
    grant_key: ObjectId,
) -> Result<StatusCode, StatusCode> {
    tokio::task::spawn_blocking(move || {
        let application = server
            .catalog
            .release(&release)
            .map_err(internal)?
            .ok_or(StatusCode::NOT_FOUND)?;
        let uploads = server
            .artifacts
            .uploads(kind, &release, &grant_key)
            .map_err(internal)?;
        server
            .artifacts
            .contribute_shaders(&application, &manifest, &uploads)
            .map_err(|error| match error {
                crate::artifacts::Error::Invalid => StatusCode::BAD_REQUEST,
                error => internal(error),
            })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(internal)?
}

async fn commit_profiles(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(grant_key)): Extension<GrantKey>,
    Path(release): Path<ObjectId>,
    Json(manifest): Json<CacheManifest>,
) -> Result<StatusCode, StatusCode> {
    if !grant.contribute_profiles {
        return Err(StatusCode::FORBIDDEN);
    }
    tokio::task::spawn_blocking(move || {
        let application = server
            .catalog
            .release(&release)
            .map_err(internal)?
            .ok_or(StatusCode::NOT_FOUND)?;
        let uploads = server
            .artifacts
            .uploads(Contribution::Profile, &release, &grant_key)
            .map_err(internal)?;
        server
            .artifacts
            .contribute_profiles(&release, application.application_id, &manifest, &uploads)
            .map_err(|error| match error {
                crate::artifacts::Error::Profile => StatusCode::BAD_REQUEST,
                error => internal(error),
            })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(internal)?
}

fn retain_object(
    destination: &std::path::Path,
    object: Object,
    input: impl io::Read,
) -> Result<(), StatusCode> {
    let directory = destination
        .parent()
        .ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    stage_object(directory, &object, input)?
        .publish(destination)
        .map_err(internal)
}

fn stage_object(
    directory: &std::path::Path,
    object: &Object,
    input: impl io::Read,
) -> Result<StagedObject, StatusCode> {
    let stage = StagedObject::copy(directory, "", input, object.length).map_err(upload_error)?;
    stage.verify(object).map_err(upload_error)?;
    Ok(stage)
}

fn upload_error(error: ObjectError) -> StatusCode {
    match error {
        ObjectError::Length(_) | ObjectError::Digest(_) => StatusCode::BAD_REQUEST,
        ObjectError::Io(error)
            if error
                .get_ref()
                .is_some_and(|source| source.is::<axum::Error>()) =>
        {
            log::warn!(target: "Server", "Couldn't read the upload request body: {error}");
            StatusCode::BAD_REQUEST
        }
        error => internal(error),
    }
}

pub(crate) fn body_reader(body: Body) -> impl io::Read + Send {
    SyncIoBridge::new(StreamReader::new(
        body.into_data_stream().map_err(io::Error::other),
    ))
}

pub(crate) fn content_length(headers: &HeaderMap) -> Result<u64, StatusCode> {
    headers
        .get(header::CONTENT_LENGTH)
        .ok_or(StatusCode::LENGTH_REQUIRED)?
        .to_str()
        .ok()
        .and_then(|length| length.parse().ok())
        .ok_or(StatusCode::BAD_REQUEST)
}

async fn authorize(
    State(server): State<Arc<Server>>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(token) = token(request.headers()) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    match server.access.authorize(token).await {
        Ok(Some((grant, grant_key))) => {
            let extensions = request.extensions_mut();
            extensions.insert(grant);
            extensions.insert(GrantKey(grant_key));
            next.run(request).await
        }
        Ok(None) => StatusCode::UNAUTHORIZED.into_response(),
        Err(error) => internal(error).into_response(),
    }
}

fn token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
}

async fn save_access(Extension(grant): Extension<Grant>) -> Json<SaveAccess> {
    Json(SaveAccess {
        profile: grant.profile,
        device_saves: grant.device_saves,
    })
}

async fn upload_cache_diagnostics(
    State(server): State<Arc<Server>>,
    Path(release): Path<ObjectId>,
    Json(report): Json<CacheDiagnostics>,
) -> Result<StatusCode, StatusCode> {
    if report.cpu.is_none() && report.shaders.is_none() {
        return Err(StatusCode::BAD_REQUEST);
    }
    tokio::task::spawn_blocking(move || {
        if server
            .catalog
            .release(&release)
            .map_err(internal)?
            .is_none()
        {
            return Err(StatusCode::NOT_FOUND);
        }
        server
            .cache_diagnostics
            .record(&release, report)
            .map_err(internal)?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(internal)?
}

fn routes(server: Arc<Server>) -> Router {
    Router::new()
        .route("/v1/library", get(library))
        .route("/v1/library/imports/{id}", put(import))
        .route("/v1/releases/{id}", get(release))
        .route("/v1/save-access", get(save_access))
        .route(
            "/v1/cache-diagnostics/{release}",
            post(upload_cache_diagnostics).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/v1/profile-contributions", get(profile_access))
        .route("/v1/profile-contributions/{release}", post(commit_profiles))
        .route(
            "/v1/profile-contributions/{release}/{object}",
            put(upload_profile),
        )
        .route("/v1/shader-contributions", get(shader_access))
        .route("/v1/shader-captures", get(capture_access))
        .route(
            "/v1/shader-captures/{release}",
            post(commit_captures).layer(DefaultBodyLimit::max(8 << 20)),
        )
        .route(
            "/v1/shader-captures/{release}/{object}",
            put(upload_capture),
        )
        .route(
            "/v1/shader-contributions/{release}",
            post(commit_shaders).layer(DefaultBodyLimit::max(8 << 20)),
        )
        .route(
            "/v1/shader-contributions/{release}/{object}",
            put(upload_shader),
        )
        .route("/v1/objects/{id}", get(object))
        .route(
            "/v1/prepared/{release}/{target}",
            get(crate::artifacts::manifest),
        )
        .route(
            "/v1/prepared/{release}/{target}/{generation}/objects/{id}",
            get(crate::artifacts::object),
        )
        .route(
            "/v1/saves/{title}/{owner}/revisions",
            get(crate::saves::index).post(crate::saves::upload),
        )
        .route(
            "/v1/saves/{title}/{owner}/revisions/{revision}/archive",
            get(crate::saves::archive),
        )
        .merge(workers::routes())
        .route_layer(middleware::from_fn_with_state(server.clone(), authorize))
        .route("/v1/pairing", get(pairing).post(pairing))
        .with_state(server)
}

async fn library(
    State(server): State<Arc<Server>>,
    headers: HeaderMap,
) -> Result<Response, StatusCode> {
    let bytes = catalog_task(move || server.catalog.library_bytes()).await?;
    let etag = format!("\"{}\"", ObjectId::digest(&bytes));
    let etag = HeaderValue::from_str(&etag).map_err(internal)?;
    let unchanged = headers.get(header::IF_NONE_MATCH) == Some(&etag);
    let mut response = if unchanged {
        StatusCode::NOT_MODIFIED.into_response()
    } else {
        let mut response = Response::new(Body::from(bytes));
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        response
    };
    response.headers_mut().insert(header::ETAG, etag);
    Ok(response)
}

async fn release(
    State(server): State<Arc<Server>>,
    Path(id): Path<ObjectId>,
) -> Result<Json<jinnxd_local::Release>, StatusCode> {
    let release = catalog_task(move || server.catalog.release(&id))
        .await?
        .ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(release))
}

async fn object(
    State(server): State<Arc<Server>>,
    Path(id): Path<ObjectId>,
) -> Result<Response, StatusCode> {
    let path = server.catalog.object_path(&id);
    let advertised = catalog_task(move || server.catalog.find_object(&id)).await?;
    let advertised = advertised.ok_or(StatusCode::NOT_FOUND)?;
    file_response(path, advertised.length, "application/octet-stream").await
}

pub(crate) async fn file_response(
    path: PathBuf,
    declared_length: u64,
    content_type: &'static str,
) -> Result<Response, StatusCode> {
    let file = tokio::fs::File::open(&path)
        .await
        .map_err(|error| internal(format_args!("Couldn't open {}: {error}", path.display())))?;
    let length = file
        .metadata()
        .await
        .map_err(|error| {
            internal(format_args!(
                "Couldn't read the metadata for {}: {error}",
                path.display()
            ))
        })?
        .len();
    if length != declared_length {
        return Err(internal(format_args!(
            "{} has {length} bytes, expected {declared_length}",
            path.display()
        )));
    }
    let mut response = Response::new(Body::from_stream(ReaderStream::new(file)));
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(length));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    Ok(response)
}

async fn catalog_task<T: Send + 'static>(
    read: impl FnOnce() -> Result<T, crate::catalog::Error> + Send + 'static,
) -> Result<T, StatusCode> {
    tokio::task::spawn_blocking(read)
        .await
        .map_err(internal)?
        .map_err(internal)
}

pub(crate) fn internal(error: impl std::fmt::Display) -> StatusCode {
    log::error!(target: "Server", "Request failed: {error}");
    StatusCode::INTERNAL_SERVER_ERROR
}
