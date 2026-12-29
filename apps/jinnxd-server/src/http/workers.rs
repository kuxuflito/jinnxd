use super::{GrantKey, Server, body_reader, content_length, internal, retain_object};
use crate::{access::Grant, jobs::Phase};
use axum::{
    Extension, Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{post, put},
};
use jinnxd_local::{CacheManifest, CacheTarget, Object, ObjectId};
use std::sync::Arc;

pub(super) fn routes() -> Router<Arc<Server>> {
    Router::new()
        .route("/v1/preparation/claim", post(claim))
        .route("/v1/preparation/{id}/renew", post(renew))
        .route("/v1/preparation/{id}/objects/{object}", put(upload))
        .route(
            "/v1/preparation/{id}/complete",
            post(complete).layer(DefaultBodyLimit::max(8 << 20)),
        )
        .route("/v1/preparation/{id}/failed", post(failed))
}

async fn claim(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(worker)): Extension<GrantKey>,
    Json(targets): Json<Vec<CacheTarget>>,
) -> Result<Response, StatusCode> {
    require_worker(&grant)?;
    if targets.len() > 8 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let claim = tokio::task::spawn_blocking(move || server.jobs.claim(&worker, &targets))
        .await
        .map_err(internal)?
        .map_err(internal)?;
    Ok(match claim {
        Some(claim) => Json(claim).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    })
}

async fn renew(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(worker)): Extension<GrantKey>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
) -> Result<StatusCode, StatusCode> {
    let credential = claim_credential(&grant, &headers)?;
    let valid = tokio::task::spawn_blocking(move || server.jobs.renew(&id, &worker, &credential))
        .await
        .map_err(internal)?
        .map_err(internal)?;
    Ok(claim_status(valid))
}

async fn upload(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(worker)): Extension<GrantKey>,
    Path((id, object)): Path<(ObjectId, ObjectId)>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, StatusCode> {
    let credential = claim_credential(&grant, &headers)?;
    let length = content_length(&headers)?;
    if length > 1 << 30 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let input = body_reader(body);
    tokio::task::spawn_blocking(move || {
        if server
            .jobs
            .specification(&id, &worker, &credential)
            .map_err(internal)?
            .is_none()
        {
            return Err(StatusCode::CONFLICT);
        }
        retain_object(
            &server.artifacts.object_path(&object),
            Object {
                id: object.clone(),
                length,
            },
            input,
        )?;
        if !server
            .jobs
            .record_upload(&id, &worker, &credential, &object)
            .map_err(internal)?
        {
            return Err(StatusCode::CONFLICT);
        }
        Ok(StatusCode::CREATED)
    })
    .await
    .map_err(internal)?
}

async fn complete(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(worker)): Extension<GrantKey>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
    Json(manifest): Json<CacheManifest>,
) -> Result<StatusCode, StatusCode> {
    let credential = claim_credential(&grant, &headers)?;
    tokio::task::spawn_blocking(move || {
        let Some(job) = server
            .jobs
            .specification(&id, &worker, &credential)
            .map_err(internal)?
        else {
            return Err(StatusCode::CONFLICT);
        };
        let release = server
            .catalog
            .release(&job.release)
            .map_err(internal)?
            .ok_or(StatusCode::NOT_FOUND)?;
        let validation = server
            .artifacts
            .validate_worker(&job, &release, &manifest, |object| {
                server.jobs.upload_marker(&credential, object).try_exists()
            });
        if let Err(error) = validation {
            if server
                .jobs
                .specification(&id, &worker, &credential)
                .map_err(internal)?
                .is_none()
            {
                return Err(StatusCode::CONFLICT);
            }
            return Err(match error {
                crate::artifacts::Error::Invalid => StatusCode::UNPROCESSABLE_ENTITY,
                error => internal(error),
            });
        }
        let phase = Phase::Publishing {
            credential: credential.clone(),
            manifest,
        };
        let valid = server
            .jobs
            .finish(&id, &worker, &credential, phase)
            .map_err(internal)?;
        Ok(claim_status(valid))
    })
    .await
    .map_err(internal)?
}

async fn failed(
    State(server): State<Arc<Server>>,
    Extension(grant): Extension<Grant>,
    Extension(GrantKey(worker)): Extension<GrantKey>,
    Path(id): Path<ObjectId>,
    headers: HeaderMap,
    Json(reason): Json<String>,
) -> Result<StatusCode, StatusCode> {
    let credential = claim_credential(&grant, &headers)?;
    let reason = reason
        .chars()
        .filter(|character| !character.is_control())
        .take(256)
        .collect();
    let valid = tokio::task::spawn_blocking(move || {
        server
            .jobs
            .finish(&id, &worker, &credential, Phase::Failed(reason))
    })
    .await
    .map_err(internal)?
    .map_err(internal)?;
    Ok(claim_status(valid))
}

fn require_worker(grant: &Grant) -> Result<(), StatusCode> {
    if !grant.build_worker {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(())
}

fn claim_credential(grant: &Grant, headers: &HeaderMap) -> Result<ObjectId, StatusCode> {
    let credential = headers
        .get("x-jinnxd-claim")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
        .ok_or(StatusCode::BAD_REQUEST)?;
    require_worker(grant)?;
    Ok(credential)
}

fn claim_status(valid: bool) -> StatusCode {
    if valid {
        StatusCode::NO_CONTENT
    } else {
        StatusCode::CONFLICT
    }
}
