use super::{Pairing, PairingFileError};
use crate::frontend_services::Pending;
use jinnxd_host::frontend::services::{LocalServer, LocalServers, ServerAddress};
use jinnxd_local::{
    Client, ClientError, Discovery, DiscoveryEvent, ObjectId, PAIRING_CODE_LENGTH, PairingStatus,
    ParseObjectId, ServerLocation,
};
use jinnxd_services::application::UserId;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender},
    time::{Duration, Instant},
};

const POLL_INTERVAL: Duration = Duration::from_secs(2);
const RETRY_INTERVAL: Duration = Duration::from_secs(10);
const MAX_NEARBY: usize = 32;
const MAX_ROUTE_UPDATES: usize = 32;
const PENDING_FILE: &str = "pending-pairing.json";
const REVOKED_FILE: &str = "revoked-pairing";
pub(super) const REVOKED_MESSAGE: &str = "The server removed this pairing. Pair again.";

#[derive(Debug, thiserror::Error)]
pub(super) enum Error {
    #[error("Choose an available server.")]
    Unavailable,
    #[error("The server key changed. Check its fingerprint again.")]
    IdentityChanged,
    #[error("Enter the server's HTTPS address.")]
    Address,
    #[error("Check the server fingerprint and enter it again.")]
    Fingerprint(#[source] ParseObjectId),
    #[error("Couldn't generate a pairing request. {0}")]
    Random(#[from] getrandom::Error),
    #[error(transparent)]
    File(#[from] PairingFileError),
    #[error("Couldn't start pairing. {0}")]
    Start(#[from] io::Error),
    #[error(transparent)]
    Client(#[from] ClientError),
}

pub(super) struct Servers {
    directory: PathBuf,
    discovery: Option<Discovery>,
    nearby: BTreeMap<String, ServerLocation>,
    pairing: Option<Pairing>,
    revoked: bool,
    pending: Option<Attempt>,
    reconnecting: Option<Pending<Result<Pairing, ClientError>>>,
    next_reconnect: Instant,
    status: Option<String>,
    notice: bool,
}

struct Attempt {
    instance: Option<String>,
    fingerprint: Option<ObjectId>,
    code: String,
    /// Discovery routes for the pinned key, applied between pairing requests.
    routes: SyncSender<ServerLocation>,
    notices: Receiver<AttemptNotice>,
    result: Option<Pending<Result<Option<Pairing>, ClientError>>>,
}

enum AttemptNotice {
    Waiting,
    SaveFailed(PairingFileError),
}

pub(super) enum Change {
    Nearby,
    Connected,
    Revoked,
}

impl Servers {
    pub(super) fn open(directory: &Path) -> Self {
        let (pairing, status) = match Pairing::open(directory) {
            Ok(pairing) => (Some(pairing), None),
            Err(error) if error.is_missing() => (None, None),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't read the server pairing: {error}");
                (
                    None,
                    Some("Couldn't read the server pairing. Pair again.".into()),
                )
            }
        };
        let discovery = match Discovery::start() {
            Ok(discovery) => Some(discovery),
            Err(error) => {
                log::warn!(target: "Library", "Couldn't start local server discovery: {error}");
                None
            }
        };
        let revoked = pairing.as_ref().is_some_and(|pairing| {
            let identity = pairing.identity().to_string();
            let recorded = fs::File::open(directory.join(REVOKED_FILE)).and_then(|file| {
                let mut recorded = Vec::with_capacity(identity.len());
                file.take(identity.len() as u64 + 1)
                    .read_to_end(&mut recorded)?;
                Ok(recorded)
            });
            match recorded {
                Ok(recorded) => recorded == identity.as_bytes(),
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't read the revoked pairing: {error}");
                    false
                }
            }
        });
        let mut servers = Self {
            directory: directory.to_owned(),
            discovery,
            nearby: BTreeMap::new(),
            pairing,
            revoked,
            pending: None,
            reconnecting: None,
            next_reconnect: Instant::now(),
            status,
            notice: true,
        };
        match Pairing::read(&directory.join(PENDING_FILE)) {
            Ok(pairing) => {
                if let Err(error) = servers.start_attempt(pairing) {
                    log::warn!(target: "Library", "Couldn't resume the pending pairing: {error}");
                }
            }
            Err(error) if error.is_missing() => {}
            Err(error) => {
                log::warn!(target: "Library", "Couldn't read the pending pairing: {error}");
            }
        }
        servers
    }

    pub(super) fn pair(
        &mut self,
        address: ServerAddress,
        fingerprint: &str,
        user: Option<UserId>,
    ) -> Result<(), Error> {
        if self.pending.is_some() {
            return Ok(());
        }
        let fingerprint = fingerprint.trim().parse().map_err(Error::Fingerprint)?;
        let (instance, endpoint, addresses) = match address {
            ServerAddress::Nearby(instance) => {
                let location = self.nearby.get(&instance).ok_or(Error::Unavailable)?;
                if !self.can_pair(location) {
                    return Ok(());
                }
                if location.fingerprint != fingerprint {
                    return Err(Error::IdentityChanged);
                }
                (
                    Some(instance),
                    location.endpoint.clone(),
                    location.addresses.clone(),
                )
            }
            ServerAddress::Manual(address) => {
                if self.paired() {
                    return Ok(());
                }
                (None, address.trim().to_owned(), Vec::new())
            }
        };
        let mut random = [0; 32];
        getrandom::getrandom(&mut random)?;
        let pairing = Pairing {
            instance,
            endpoint,
            addresses,
            token: ObjectId::digest(&random),
            local_user: user.map(|user| user.0),
            fingerprint: Some(fingerprint),
        };
        let client = pairing.client().map_err(|error| match error {
            ClientError::Endpoint => Error::Address,
            error => Error::Client(error),
        })?;
        pairing.save_as(&self.directory, PENDING_FILE)?;
        self.start_attempt_with_client(pairing, client)?;
        Ok(())
    }

    fn start_attempt(&mut self, pairing: Pairing) -> Result<(), Error> {
        let client = pairing.client()?;
        Ok(self.start_attempt_with_client(pairing, client)?)
    }

    fn start_attempt_with_client(&mut self, pairing: Pairing, client: Client) -> io::Result<()> {
        self.pending = Some(Attempt::spawn(&self.directory, pairing, client)?);
        self.reconnecting = None;
        self.status = Some("Connecting to the server…".into());
        self.notice = true;
        Ok(())
    }

    pub(super) fn view(&self) -> LocalServers {
        LocalServers {
            nearby: self
                .nearby
                .values()
                .map(|server| LocalServer {
                    instance: server.instance.clone(),
                    name: server.name.clone(),
                    endpoint: server.endpoint.clone(),
                    fingerprint: server.fingerprint.to_string(),
                    can_pair: self.can_pair(server),
                })
                .collect(),
            status: self.status.clone().or_else(|| {
                if self.revoked {
                    Some(REVOKED_MESSAGE.into())
                } else {
                    (self.discovery.is_none() && !self.paired())
                        .then(|| "Enter the server's HTTPS address to pair.".into())
                }
            }),
            pairing: self.pending.is_some(),
            paired: self.paired(),
        }
    }

    pub(super) fn connection(&self) -> Option<&Pairing> {
        self.pairing.as_ref().filter(|_| !self.revoked)
    }

    pub(super) fn retained_pairing(&self) -> Option<&Pairing> {
        self.pairing.as_ref()
    }

    pub(super) fn pairing_in_progress(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn paired(&self) -> bool {
        self.connection().is_some()
    }

    pub(super) fn revoked(&self) -> bool {
        self.revoked
    }

    pub(super) fn mark_revoked(&mut self) {
        if self.revoked {
            return;
        }
        self.revoked = true;
        self.reconnecting = None;
        if self.pending.is_none() {
            self.status = None;
        }
        if let Some(pairing) = &self.pairing
            && let Err(error) = jinnxd_catalog::write_file_atomically(
                &self.directory.join(REVOKED_FILE),
                pairing.identity().to_string().as_bytes(),
            )
        {
            log::warn!(target: "Library", "Couldn't record the revoked pairing: {error}");
        }
    }

    fn can_pair(&self, server: &ServerLocation) -> bool {
        !self.paired()
            || self.pairing.as_ref().is_some_and(|pairing| {
                pairing.instance.as_ref() == Some(&server.instance)
                    && pairing.fingerprint.as_ref() != Some(&server.fingerprint)
            })
    }

    pub(super) fn poll(&mut self) -> Option<Change> {
        self.poll_discovery();
        if let Some(change) = self.poll_attempt().or_else(|| self.poll_reconnection()) {
            return Some(change);
        }
        std::mem::take(&mut self.notice).then_some(Change::Nearby)
    }

    fn poll_attempt(&mut self) -> Option<Change> {
        let attempt = self.pending.as_mut()?;
        for notice in attempt.notices.try_iter() {
            self.status = Some(match notice {
                AttemptNotice::Waiting => format!(
                    "Ask the server operator to approve request {}.",
                    attempt.code
                ),
                AttemptNotice::SaveFailed(error) => {
                    log::warn!(target: "Library", "Couldn't save the pairing: {error}");
                    "Couldn't save the pairing. jinnxd will try again.".into()
                }
            });
            self.notice = true;
        }
        let result = Pending::poll(&mut attempt.result);
        if attempt.result.is_some() {
            return None;
        }
        self.pending = None;
        self.notice = true;
        if let Some(result) = result {
            if let Err(error) = super::remove_if_present(&self.directory.join(PENDING_FILE)) {
                log::warn!(target: "Library", "Couldn't remove the pending pairing: {error}");
            }
            match result {
                Ok(Some(approved)) => {
                    self.pairing = Some(approved);
                    self.revoked = false;
                    self.status = None;
                    return Some(Change::Connected);
                }
                Ok(None) => {
                    self.status = Some("The server declined or expired the request.".into());
                    return None;
                }
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't pair with the server: {error}");
                }
            }
        }
        self.status =
            Some("Couldn't pair with this server. Check its address and fingerprint.".into());
        None
    }

    fn poll_discovery(&mut self) {
        let Some(discovery) = &self.discovery else {
            return;
        };
        for _ in 0..MAX_NEARBY {
            match discovery.receive(Duration::ZERO) {
                Some(DiscoveryEvent::Available(server)) => {
                    if self.nearby.get(&server.instance) == Some(&server) {
                        continue;
                    }
                    if let Some(attempt) = &self.pending
                        && attempt.instance.as_ref() == Some(&server.instance)
                        && attempt.fingerprint.as_ref() == Some(&server.fingerprint)
                    {
                        drop(attempt.routes.try_send(server.clone()));
                    }
                    if self.nearby.len() < MAX_NEARBY || self.nearby.contains_key(&server.instance)
                    {
                        self.notice = true;
                        self.nearby.insert(server.instance.clone(), server);
                    }
                }
                Some(DiscoveryEvent::Removed(instance)) => {
                    self.notice |= self.nearby.remove(&instance).is_some();
                }
                None => break,
            }
        }
    }

    fn poll_reconnection(&mut self) -> Option<Change> {
        if self.pending.is_some() || !self.paired() {
            return None;
        }
        match Pending::poll(&mut self.reconnecting) {
            Some(Ok(pairing)) => match pairing.save(&self.directory) {
                Ok(()) => {
                    self.pairing = Some(pairing);
                    return Some(Change::Connected);
                }
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't save the server address: {error}")
                }
            },
            Some(Err(ClientError::Status(401 | 403))) => {
                self.mark_revoked();
                return Some(Change::Revoked);
            }
            Some(Err(error)) => {
                log::debug!(target: "Library", "Couldn't reconnect to the server: {error}");
            }
            None => {}
        }
        if self.reconnecting.is_none()
            && Instant::now() >= self.next_reconnect
            && let Some(paired) = &self.pairing
            && let Some(location) = paired
                .instance
                .as_ref()
                .and_then(|instance| self.nearby.get(instance))
            && paired.fingerprint.as_ref() == Some(&location.fingerprint)
            && (paired.endpoint != location.endpoint || paired.addresses != location.addresses)
        {
            self.next_reconnect = Instant::now() + RETRY_INTERVAL;
            let mut candidate = paired.clone();
            candidate.endpoint.clone_from(&location.endpoint);
            candidate.addresses.clone_from(&location.addresses);
            match Pending::spawn("Library.Reconnect", move || {
                candidate.client()?.refresh_library(None)?;
                Ok(candidate)
            }) {
                Ok(pending) => self.reconnecting = Some(pending),
                Err(error) => {
                    log::warn!(target: "Library", "Couldn't start server reconnection: {error}");
                }
            }
        }
        None
    }
}

impl Attempt {
    fn spawn(directory: &Path, pairing: Pairing, client: Client) -> io::Result<Self> {
        let directory = directory.to_owned();
        let (routes, locations) = mpsc::sync_channel(MAX_ROUTE_UPDATES);
        let (send, notices) = mpsc::channel();
        let instance = pairing.instance.clone();
        let fingerprint = pairing.fingerprint.clone();
        let code = pairing.identity().to_string()[..PAIRING_CODE_LENGTH].to_owned();
        let result = Pending::spawn("Library.Pairing", move || {
            let Some(mut approved) = request(pairing, client, &locations, &send)? else {
                return Ok(None);
            };
            let mut warned = false;
            while let Err(error) = approved.save(&directory) {
                if !warned && send.send(AttemptNotice::SaveFailed(error)).is_err() {
                    return Ok(None);
                }
                warned = true;
                if wait_for_location(&locations, &mut approved, RETRY_INTERVAL).is_none() {
                    return Ok(None);
                }
            }
            Ok(Some(approved))
        })?;
        Ok(Self {
            instance,
            fingerprint,
            code,
            routes,
            notices,
            result: Some(result),
        })
    }
}

fn request(
    mut pairing: Pairing,
    mut client: Client,
    locations: &Receiver<ServerLocation>,
    notices: &Sender<AttemptNotice>,
) -> Result<Option<Pairing>, ClientError> {
    let mut status = client.submit_pairing()?;
    if status == PairingStatus::Pending && notices.send(AttemptNotice::Waiting).is_err() {
        return Ok(None);
    }
    loop {
        match status {
            PairingStatus::Approved(credential) => {
                pairing.token = credential;
                return Ok(Some(pairing));
            }
            PairingStatus::Expired => return Ok(None),
            PairingStatus::Pending => {}
        }
        let Some(relocated) = wait_for_location(locations, &mut pairing, POLL_INTERVAL) else {
            return Ok(None);
        };
        if relocated {
            client = pairing.client()?;
        }
        status = client.pairing_status()?;
    }
}

fn wait_for_location(
    locations: &Receiver<ServerLocation>,
    pairing: &mut Pairing,
    interval: Duration,
) -> Option<bool> {
    let next = Instant::now() + interval;
    let mut relocated = false;
    while let Some(remaining) = next.checked_duration_since(Instant::now()) {
        match locations.recv_timeout(remaining) {
            Ok(location) => {
                relocated |= pairing.endpoint != location.endpoint
                    || pairing.addresses != location.addresses;
                pairing.endpoint = location.endpoint;
                pairing.addresses = location.addresses;
            }
            Err(RecvTimeoutError::Timeout) => break,
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
    Some(relocated)
}
