use crate::{
    CacheDiagnostics, CacheFile, CacheManifest, CacheTarget, Library, Object, ObjectError,
    ObjectId, Package, PackageFormat, PreparationClaim, Release, SaveAccess, SaveHistory,
    SaveOwner, SaveRevision, StagedObject,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    fs::File,
    io,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};
use ureq::http::{Response, Uri};
use ureq::tls::{RootCerts, TlsConfig};
use ureq::unversioned::{
    resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
    transport::{Connector, DefaultConnector, NextTimeout, TcpConnector},
};

const MAX_CATALOG_BYTES: u64 = 64 << 20;
const DIAGNOSTICS_REQUEST_TIMEOUT: Duration = Duration::from_secs(2);

/// An authenticated connection to a configured jinnxd server.
pub struct Client {
    agent: ureq::Agent,
    endpoint: String,
    authorization: String,
}

/// A downloaded catalog and the revision advertised by the server.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CatalogRevision {
    pub library: Library,
    pub etag: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairingStatus {
    Approved(ObjectId),
    Pending,
    Expired,
}

#[derive(Debug)]
struct AnnouncedAddresses(Vec<SocketAddr>);

impl Resolver for AnnouncedAddresses {
    fn resolve(
        &self,
        uri: &Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        if self.0.is_empty() {
            return DefaultResolver::default().resolve(uri, config, timeout);
        }
        let mut addresses = self.empty();
        for &address in &self.0 {
            if addresses.try_push(address).is_err() {
                break;
            }
        }
        Ok(addresses)
    }
}

impl fmt::Debug for Client {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output
            .debug_struct("Client")
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("expected an HTTPS server address or an HTTP loopback address")]
    Endpoint,
    #[error("server returned HTTP {0}")]
    Status(u16),
    #[error("server returned a different release from {0}")]
    Release(ObjectId),
    #[error("server returned an incompatible or invalid cache manifest")]
    Cache,
    #[error("unsupported game package")]
    Package,
    #[error(transparent)]
    Http(#[from] ureq::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl Client {
    /// Wakes requests blocked in transport I/O and closes idle connections.
    pub fn shutdown(&self) {
        self.agent.clone().shutdown();
    }

    pub fn new(endpoint: &str, token: &ObjectId) -> Result<Self, ClientError> {
        Self::with_addresses(endpoint, token, &[])
    }

    /// Uses discovered addresses for transport and verifies TLS by endpoint hostname.
    pub fn with_addresses(
        endpoint: &str,
        token: &ObjectId,
        addresses: &[SocketAddr],
    ) -> Result<Self, ClientError> {
        Self::connect(endpoint, token, addresses, None)
    }

    /// Uses the operator-confirmed TLS fingerprint before sending the credential.
    pub fn with_server_identity(
        endpoint: &str,
        token: &ObjectId,
        addresses: &[SocketAddr],
        fingerprint: ObjectId,
    ) -> Result<Self, ClientError> {
        Self::connect(endpoint, token, addresses, Some(fingerprint))
    }

    fn connect(
        endpoint: &str,
        token: &ObjectId,
        addresses: &[SocketAddr],
        fingerprint: Option<ObjectId>,
    ) -> Result<Self, ClientError> {
        let uri = endpoint.parse::<Uri>().map_err(|_| ClientError::Endpoint)?;
        let authority = uri.authority().ok_or(ClientError::Endpoint)?;
        let host = authority.host().trim_matches(['[', ']']);
        let loopback = host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        if authority.as_str().contains('@')
            || uri.query().is_some()
            || !matches!(uri.path(), "" | "/")
            || (fingerprint.is_some() && uri.scheme_str() != Some("https"))
            || !matches!(
                (uri.scheme_str(), loopback),
                (Some("https"), _) | (Some("http"), true)
            )
        {
            return Err(ClientError::Endpoint);
        }
        let config = ureq::Agent::config_builder()
            .max_redirects(0)
            .http_status_as_error(false)
            .proxy(None)
            .tls_config(
                TlsConfig::builder()
                    .root_certs(RootCerts::PlatformVerifier)
                    .build(),
            )
            .timeout_connect(Some(Duration::from_secs(5)))
            .timeout_recv_response(Some(Duration::from_secs(15)))
            .timeout_recv_body(Some(Duration::from_secs(45)))
            .timeout_per_read(Some(Duration::from_secs(30)))
            .timeout_per_write(Some(Duration::from_secs(30)))
            .build();
        let agent = if let Some(fingerprint) = fingerprint {
            let tls = crate::trust::PairedTls::new(fingerprint).map_err(ureq::Error::from)?;
            ureq::Agent::with_parts(
                config,
                TcpConnector::default().chain(tls),
                AnnouncedAddresses(addresses.to_vec()),
            )
        } else if addresses.is_empty() {
            ureq::Agent::new_with_config(config)
        } else {
            ureq::Agent::with_parts(
                config,
                DefaultConnector::new(),
                AnnouncedAddresses(addresses.to_vec()),
            )
        };
        Ok(Self {
            agent,
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            authorization: format!("Bearer {token}"),
        })
    }

    pub fn submit_pairing(&self) -> Result<PairingStatus, ClientError> {
        let response = self
            .agent
            .post(format!("{}/v1/pairing", self.endpoint))
            .header("authorization", &self.authorization)
            .send_empty()?;
        pairing_status(response)
    }

    pub fn pairing_status(&self) -> Result<PairingStatus, ClientError> {
        let response = self
            .agent
            .get(format!("{}/v1/pairing", self.endpoint))
            .header("authorization", &self.authorization)
            .call()?;
        pairing_status(response)
    }

    pub fn refresh_library(
        &self,
        etag: Option<&str>,
    ) -> Result<Option<CatalogRevision>, ClientError> {
        let request = self
            .agent
            .get(format!("{}/v1/library", self.endpoint))
            .header("authorization", &self.authorization);
        let request = if let Some(etag) = etag {
            request.header("if-none-match", etag)
        } else {
            request
        };
        let response = request.call()?;
        match response.status().as_u16() {
            304 if etag.is_some() => Ok(None),
            200 => {
                let etag = response
                    .headers()
                    .get("etag")
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_owned);
                Ok(Some(CatalogRevision {
                    library: json(response)?,
                    etag,
                }))
            }
            status => Err(ClientError::Status(status)),
        }
    }

    pub fn release(&self, id: &ObjectId) -> Result<Release, ClientError> {
        let release: Release = json(self.get(&format!("/v1/releases/{id}"))?)?;
        let actual = Release::content_id(
            release.application_id,
            release.program_index,
            &release.content,
        )?;
        if &release.id != id || &actual != id {
            return Err(ClientError::Release(id.clone()));
        }
        Ok(release)
    }

    /// Downloads and verifies a package before making it available to the loader.
    pub fn fetch(&self, package: &Package, directory: &Path) -> Result<PathBuf, ClientError> {
        let destination = directory.join(package.filename());
        let repair = match package.object.verify_file(&destination) {
            Ok(()) => return Ok(destination),
            Err(ObjectError::Length(_) | ObjectError::Digest(_)) => true,
            Err(ObjectError::Io(error)) if error.kind() == io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        let mut response = self.download(
            &format!("/v1/objects/{}", package.object.id),
            package.object.length,
        )?;
        let staged = StagedObject::copy(
            directory,
            "",
            response.body_mut().as_reader(),
            package.object.length,
        )?;
        staged.verify(&package.object)?;
        if repair {
            staged.replace(&destination)?;
        } else {
            staged.publish(&destination)?;
        }
        Ok(destination)
    }

    pub fn save_history(&self, title: u64, owner: &SaveOwner) -> Result<SaveHistory, ClientError> {
        json(self.get(&save_path(title, owner))?)
    }

    pub fn save_access(&self) -> Result<SaveAccess, ClientError> {
        json(self.get("/v1/save-access")?)
    }

    pub fn may_contribute(&self, target: &CacheTarget) -> Result<bool, ClientError> {
        let collection = target.contribution_collection().ok_or(ClientError::Cache)?;
        json(self.get(&format!("/v1/{collection}"))?)
    }

    pub fn upload_contribution(
        &self,
        target: &CacheTarget,
        release: &ObjectId,
        object: &Object,
        path: &Path,
    ) -> Result<(), ClientError> {
        let collection = target.contribution_collection().ok_or(ClientError::Cache)?;
        let file = File::open(path)?;
        let response = self
            .agent
            .put(format!(
                "{}/v1/{collection}/{release}/{}",
                self.endpoint, object.id
            ))
            .config()
            .timeout_send_body(Some(transfer_timeout(object.length)))
            .build()
            .header("authorization", &self.authorization)
            .header("content-length", object.length.to_string())
            .send(ureq::SendBody::from_owned_reader(file))?;
        if response.status().as_u16() != 201 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(())
    }

    pub fn publish_contribution(&self, manifest: &CacheManifest) -> Result<(), ClientError> {
        let collection = manifest
            .target
            .contribution_collection()
            .ok_or(ClientError::Cache)?;
        let response = self
            .agent
            .post(format!(
                "{}/v1/{collection}/{}",
                self.endpoint, manifest.release
            ))
            .header("authorization", &self.authorization)
            .header("content-type", "application/json")
            .send(serde_json::to_vec(manifest)?)?;
        if response.status().as_u16() != 204 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(())
    }

    pub fn claim_preparation(
        &self,
        targets: &[CacheTarget],
    ) -> Result<Option<PreparationClaim>, ClientError> {
        let response = self
            .agent
            .post(format!("{}/v1/preparation/claim", self.endpoint))
            .header("authorization", &self.authorization)
            .header("content-type", "application/json")
            .send(serde_json::to_vec(targets)?)?;
        match response.status().as_u16() {
            200 => json(response).map(Some),
            204 => Ok(None),
            status => Err(ClientError::Status(status)),
        }
    }

    pub fn renew_preparation(&self, claim: &PreparationClaim) -> Result<(), ClientError> {
        self.preparation_status(claim, "renew", &())
    }

    pub fn complete_preparation(
        &self,
        claim: &PreparationClaim,
        manifest: &CacheManifest,
    ) -> Result<(), ClientError> {
        self.preparation_status(claim, "complete", manifest)
    }

    pub fn fail_preparation(
        &self,
        claim: &PreparationClaim,
        reason: &str,
    ) -> Result<(), ClientError> {
        self.preparation_status(claim, "failed", &reason)
    }

    fn preparation_status(
        &self,
        claim: &PreparationClaim,
        action: &str,
        value: &impl Serialize,
    ) -> Result<(), ClientError> {
        let id = claim.job.id()?;
        let response = self
            .agent
            .post(format!("{}/v1/preparation/{id}/{action}", self.endpoint))
            .header("authorization", &self.authorization)
            .header("x-jinnxd-claim", claim.credential.to_string())
            .header("content-type", "application/json")
            .send(serde_json::to_vec(value)?)?;
        if response.status().as_u16() != 204 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(())
    }

    pub fn upload_preparation_file(
        &self,
        claim: &PreparationClaim,
        object: &Object,
        path: &Path,
    ) -> Result<(), ClientError> {
        let id = claim.job.id()?;
        let response = self
            .agent
            .put(format!(
                "{}/v1/preparation/{id}/objects/{}",
                self.endpoint, object.id
            ))
            .config()
            .timeout_send_body(Some(transfer_timeout(object.length)))
            .build()
            .header("authorization", &self.authorization)
            .header("x-jinnxd-claim", claim.credential.to_string())
            .header("content-length", object.length.to_string())
            .send(ureq::SendBody::from_owned_reader(File::open(path)?))?;
        if response.status().as_u16() != 201 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(())
    }

    pub fn upload_game(&self, source: &Path) -> Result<ObjectId, ClientError> {
        let format = PackageFormat::from_path(source).ok_or(ClientError::Package)?;
        let object = Object::inspect(source)?;
        let body = ureq::SendBody::from_owned_reader(File::open(source)?);
        let response = self
            .agent
            .put(format!(
                "{}/v1/library/imports/{}",
                self.endpoint, object.id
            ))
            .config()
            .timeout_send_body(Some(transfer_timeout(object.length)))
            .build()
            .header("authorization", &self.authorization)
            .header("content-length", object.length.to_string())
            .header("x-jinnxd-package-format", format.extension())
            .send(body)?;
        if response.status() != 201 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(object.id)
    }

    /// Publishes a save archive, returning a retained conflict when its parent
    /// differs from the server's current head.
    pub fn upload_save(
        &self,
        title: u64,
        owner: &SaveOwner,
        archive: &Path,
        parent: Option<&ObjectId>,
    ) -> Result<SaveRevision, ClientError> {
        let file = File::open(archive)?;
        let length = file.metadata()?.len();
        let request = self
            .agent
            .post(format!("{}{}", self.endpoint, save_path(title, owner)))
            .config()
            .timeout_send_body(Some(transfer_timeout(length)))
            .build()
            .header("authorization", &self.authorization)
            .header("content-type", "application/zip")
            .header("content-length", length.to_string());
        let request = if let Some(parent) = parent {
            request.header("if-match", format!("\"{parent}\""))
        } else {
            request.header("if-none-match", "*")
        };
        let response = request.send(ureq::SendBody::from_owned_reader(file))?;
        match response.status().as_u16() {
            201 | 409 => json(response),
            status => Err(ClientError::Status(status)),
        }
    }

    pub fn fetch_save(
        &self,
        title: u64,
        owner: &SaveOwner,
        revision: &SaveRevision,
        destination: &Path,
    ) -> Result<(), ClientError> {
        let route = format!("{}/{}/archive", save_path(title, owner), revision.id);
        self.fetch_verified(&route, &revision.snapshot, destination)
    }

    pub fn cache_manifest(
        &self,
        release: &ObjectId,
        target: &CacheTarget,
    ) -> Result<CacheManifest, ClientError> {
        let target_id = target.id()?;
        let manifest: CacheManifest =
            json(self.get(&format!("/v1/prepared/{release}/{target_id}"))?)?;
        if &manifest.release != release
            || &manifest.target != target
            || manifest.generation != CacheManifest::content_id(release, target, &manifest.files)?
            || !manifest
                .files
                .iter()
                .all(|file| target.accepts_path(file.program_id, &file.components))
        {
            return Err(ClientError::Cache);
        }
        Ok(manifest)
    }

    /// Submits a completed play session. The same session can be retried after
    /// a lost response.
    pub fn upload_cache_diagnostics(
        &self,
        release: &ObjectId,
        report: &CacheDiagnostics,
    ) -> Result<(), ClientError> {
        let response = self
            .agent
            .post(format!("{}/v1/cache-diagnostics/{release}", self.endpoint))
            .config()
            .timeout_global(Some(DIAGNOSTICS_REQUEST_TIMEOUT))
            .build()
            .header("authorization", &self.authorization)
            .header("content-type", "application/json")
            .send(serde_json::to_vec(report)?)?;
        if response.status().as_u16() != 204 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(())
    }

    pub fn fetch_cache_file(
        &self,
        manifest: &CacheManifest,
        file: &CacheFile,
        destination: &Path,
    ) -> Result<(), ClientError> {
        let target = manifest.target.id()?;
        let route = format!(
            "/v1/prepared/{}/{target}/{}/objects/{}",
            manifest.release, manifest.generation, file.object.id
        );
        self.fetch_verified(&route, &file.object, destination)
    }

    pub fn fetch_thumbnail(
        &self,
        thumbnail: &Object,
        destination: &Path,
    ) -> Result<(), ClientError> {
        self.fetch_verified(
            &format!("/v1/objects/{}", thumbnail.id),
            thumbnail,
            destination,
        )
    }

    fn fetch_verified(
        &self,
        route: &str,
        expected: &Object,
        destination: &Path,
    ) -> Result<(), ClientError> {
        let mut response = self.download(route, expected.length)?;
        let directory = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let staged = StagedObject::copy(
            directory,
            "",
            response.body_mut().as_reader(),
            expected.length,
        )?;
        staged.verify(expected)?;
        staged.publish(destination)?;
        Ok(())
    }

    fn get(&self, route: &str) -> Result<Response<ureq::Body>, ClientError> {
        let response = self
            .agent
            .get(format!("{}{route}", self.endpoint))
            .header("authorization", &self.authorization)
            .call()?;
        check_response(response)
    }

    fn download(&self, route: &str, length: u64) -> Result<Response<ureq::Body>, ClientError> {
        let response = self
            .agent
            .get(format!("{}{route}", self.endpoint))
            .config()
            .timeout_recv_body(Some(transfer_timeout(length)))
            .build()
            .header("authorization", &self.authorization)
            .call()?;
        check_response(response)
    }
}

fn check_response(response: Response<ureq::Body>) -> Result<Response<ureq::Body>, ClientError> {
    if response.status() != 200 {
        return Err(ClientError::Status(response.status().as_u16()));
    }
    Ok(response)
}

fn transfer_timeout(length: u64) -> Duration {
    const MIN_BYTES_PER_SECOND: u64 = 1 << 18;
    Duration::from_secs(30 + length.div_ceil(MIN_BYTES_PER_SECOND))
}

fn pairing_status(response: Response<ureq::Body>) -> Result<PairingStatus, ClientError> {
    match response.status().as_u16() {
        200 => json(response).map(PairingStatus::Approved),
        202 => Ok(PairingStatus::Pending),
        404 => Ok(PairingStatus::Expired),
        status => Err(ClientError::Status(status)),
    }
}

fn save_path(title: u64, owner: &SaveOwner) -> String {
    format!("/v1/saves/{title:016x}/{owner}/revisions")
}

fn json<T: DeserializeOwned>(mut response: Response<ureq::Body>) -> Result<T, ClientError> {
    let body = response
        .body_mut()
        .with_config()
        .limit(MAX_CATALOG_BYTES)
        .reader();
    Ok(serde_json::from_reader(body)?)
}
