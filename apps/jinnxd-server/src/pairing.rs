use crate::access::{Access, Grant};
use jinnxd_local::{ObjectId, PAIRING_CODE_LENGTH};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const LIFETIME: Duration = Duration::from_secs(10 * 60);
const MAX_REQUESTS: usize = 32;

pub(crate) struct Requests {
    directory: PathBuf,
}

pub(crate) enum Action {
    Submit,
    Poll,
}

pub(crate) enum Status {
    Approved(ObjectId),
    Pending,
    Expired,
}

impl Requests {
    pub(crate) fn new(data: &Path) -> Self {
        Self {
            directory: data.join("pairing-requests"),
        }
    }

    pub(crate) fn status(
        &self,
        access: &Access,
        request: &ObjectId,
        action: Action,
    ) -> io::Result<Status> {
        let _lock = self.lock()?;
        let credential = access.approval_token(request)?;
        let grant_key = Access::token_digest(&credential);
        if access.granted(&grant_key)? {
            return Ok(Status::Approved(credential));
        }
        let requests = self.live()?;
        if requests.iter().any(|(_, id)| id == request) {
            return Ok(Status::Pending);
        }
        if matches!(action, Action::Poll) {
            return Ok(Status::Expired);
        }
        let evictions = requests.len().saturating_sub(MAX_REQUESTS - 1);
        for (_, oldest) in requests.iter().take(evictions) {
            fs::remove_file(self.path(oldest))?;
        }
        jinnxd_catalog::write_file_atomically(&self.path(request), &[])?;
        Ok(Status::Pending)
    }

    pub(crate) fn list(&self) -> io::Result<Vec<ObjectId>> {
        let _lock = self.lock()?;
        Ok(self.live()?.into_iter().map(|(_, id)| id).collect())
    }

    pub(crate) fn approve(
        &self,
        prefix: &str,
        access: &Access,
        grant: &Grant,
    ) -> io::Result<ObjectId> {
        let _lock = self.lock()?;
        let id = self.find(prefix)?;
        let credential = access.approval_token(&id)?;
        let grant_key = Access::token_digest(&credential);
        access.write_grant(&grant_key, grant)?;
        fs::remove_file(self.path(&id))?;
        Ok(id)
    }

    pub(crate) fn deny(&self, prefix: &str) -> io::Result<()> {
        let _lock = self.lock()?;
        fs::remove_file(self.path(&self.find(prefix)?))
    }

    fn find(&self, prefix: &str) -> io::Result<ObjectId> {
        let mut matching =
            self.live()?.into_iter().map(|(_, id)| id).filter(|id| {
                prefix.len() >= PAIRING_CODE_LENGTH && id.to_string().starts_with(prefix)
            });
        match (matching.next(), matching.next()) {
            (Some(id), None) => Ok(id),
            (None, _) => Err(io::Error::new(
                io::ErrorKind::NotFound,
                "pairing request not found",
            )),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ambiguous pairing request",
            )),
        }
    }

    fn live(&self) -> io::Result<Vec<(SystemTime, ObjectId)>> {
        let now = SystemTime::now();
        let mut requests = Vec::new();
        for request in fs::read_dir(&self.directory)? {
            let request = request?;
            let Some(id) = request
                .file_name()
                .to_str()
                .and_then(|name| name.parse().ok())
            else {
                continue;
            };
            let modified = request.metadata()?.modified()?;
            if now
                .duration_since(modified)
                .is_ok_and(|elapsed| elapsed >= LIFETIME)
            {
                fs::remove_file(request.path())?;
            } else {
                requests.push((modified, id));
            }
        }
        requests.sort_unstable();
        Ok(requests)
    }

    fn path(&self, id: &ObjectId) -> PathBuf {
        self.directory.join(id.to_string())
    }

    fn lock(&self) -> io::Result<fs::File> {
        fs::create_dir_all(&self.directory)?;
        let lock = fs::File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.directory.join(".lock"))?;
        lock.lock()?;
        Ok(lock)
    }
}
