use jinnxd_local::{ObjectId, SaveOwner};
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub(crate) struct Access {
    directory: PathBuf,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct Grant {
    pub(crate) profile: Option<ObjectId>,
    pub(crate) device_saves: bool,
    pub(crate) library_upload: bool,
    pub(crate) contribute_profiles: bool,
    pub(crate) contribute_shaders: bool,
    pub(crate) build_worker: bool,
}

impl Grant {
    pub(crate) fn can_access_save(&self, owner: &SaveOwner) -> bool {
        match owner {
            SaveOwner::Profile(profile) => self.profile.as_ref() == Some(profile),
            SaveOwner::Device => self.device_saves,
        }
    }
}

impl Access {
    pub(crate) fn new(directory: &Path) -> Self {
        Self {
            directory: directory.join("grants"),
        }
    }

    pub(crate) fn grant(&self, grant: &Grant) -> io::Result<ObjectId> {
        let mut random = [0u8; 32];
        getrandom::fill(&mut random).map_err(io::Error::other)?;
        let token = ObjectId::digest(&random);
        let grant_key = Self::token_digest(&token);
        self.write_grant(&grant_key, grant)?;
        Ok(token)
    }

    pub(crate) fn token_digest(token: &ObjectId) -> ObjectId {
        ObjectId::digest(token.to_string().as_bytes())
    }

    pub(crate) fn approval_token(&self, request: &ObjectId) -> io::Result<ObjectId> {
        let secret = self.approval_secret()?;
        let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, &secret);
        let token = ring::hmac::sign(&key, request.to_string().as_bytes());
        Ok(ObjectId::digest(token.as_ref()))
    }

    fn approval_secret(&self) -> io::Result<[u8; 32]> {
        let path = self.directory.join(".pairing-key");
        let mut key = [0; 32];
        match fs::File::open(&path) {
            Ok(mut file) => {
                file.read_exact(&mut key)?;
                return Ok(key);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        fs::create_dir_all(&self.directory)?;
        getrandom::fill(&mut key).map_err(io::Error::other)?;
        let mut staged = tempfile::NamedTempFile::new_in(&self.directory)?;
        staged.write_all(&key)?;
        staged.as_file().sync_all()?;
        match staged.persist_noclobber(&path) {
            Ok(_) => Ok(key),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                fs::File::open(path)?.read_exact(&mut key)?;
                Ok(key)
            }
            Err(error) => Err(error.error),
        }
    }

    pub(crate) fn write_grant(&self, grant_key: &ObjectId, grant: &Grant) -> io::Result<()> {
        jinnxd_catalog::write_file_atomically(
            &self.directory.join(grant_key.to_string()),
            &serde_json::to_vec(grant)?,
        )
    }

    pub(crate) fn granted(&self, grant_key: &ObjectId) -> io::Result<bool> {
        self.directory.join(grant_key.to_string()).try_exists()
    }

    pub(crate) async fn authorize(&self, token: &str) -> io::Result<Option<(Grant, ObjectId)>> {
        if token.parse::<ObjectId>().is_err() {
            return Ok(None);
        }
        let grant_key = ObjectId::digest(token.as_bytes());
        match tokio::fs::read(self.directory.join(grant_key.to_string())).await {
            Ok(grant) => Ok(Some((serde_json::from_slice(&grant)?, grant_key))),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn revoke(&self, token: &ObjectId) -> io::Result<()> {
        fs::remove_file(self.directory.join(Self::token_digest(token).to_string()))
    }
}
