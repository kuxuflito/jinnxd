use crate::{artifacts::Artifacts, catalog::Catalog};
use jinnxd_local::{CacheManifest, CacheTarget, ObjectId, PreparationClaim, PreparationJob};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const CLAIM_LIFETIME: Duration = Duration::from_secs(120);

pub(crate) struct Jobs {
    directory: PathBuf,
    artifacts: Artifacts,
    catalog: Catalog,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum EnqueueError {
    #[error("The release is not in the Library.")]
    UnknownRelease,
    #[error("This cache type is contributed by clients.")]
    ContributionTarget,
    #[error(transparent)]
    Catalog(#[from] crate::catalog::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Job {
    pub(crate) specification: PreparationJob,
    pub(crate) phase: Phase,
    queued: SystemTime,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) enum Phase {
    Queued,
    Running {
        worker: ObjectId,
        credential: ObjectId,
        expiration: SystemTime,
    },
    Publishing {
        credential: ObjectId,
        manifest: CacheManifest,
    },
    Ready,
    Failed(String),
    Cancelled,
}

impl Phase {
    pub(crate) fn label(&self) -> &str {
        match self {
            Self::Queued => "Queued",
            Self::Running { .. } | Self::Publishing { .. } => "Running",
            Self::Ready => "Ready",
            Self::Failed(_) => "Failed",
            Self::Cancelled => "Cancelled",
        }
    }
}

impl Jobs {
    pub(crate) fn new(data: &Path) -> Self {
        Self {
            directory: data.join("preparation-jobs"),
            artifacts: Artifacts::new(data),
            catalog: Catalog::new(data.to_owned()),
        }
    }

    pub(crate) fn enqueue(&self, specification: PreparationJob) -> Result<ObjectId, EnqueueError> {
        if matches!(
            specification.target,
            CacheTarget::CpuProfile { .. } | CacheTarget::ShaderCapture { .. }
        ) {
            return Err(EnqueueError::ContributionTarget);
        }
        if self.catalog.release(&specification.release)?.is_none() {
            return Err(EnqueueError::UnknownRelease);
        }
        let _lock = self.lock()?;
        let id = specification.id()?;
        if let Some(mut job) = self.read(&id)? {
            self.recover(&id, &mut job)?;
            if matches!(job.phase, Phase::Queued | Phase::Running { .. }) {
                return Ok(id);
            }
        }
        self.write(
            &id,
            &Job {
                specification,
                phase: Phase::Queued,
                queued: SystemTime::now(),
            },
        )?;
        Ok(id)
    }

    pub(crate) fn list(&self) -> io::Result<Vec<(ObjectId, Job)>> {
        let _lock = self.lock()?;
        self.open_jobs()
    }

    pub(crate) fn cancel(&self, id: &ObjectId) -> io::Result<()> {
        let _lock = self.lock()?;
        let Some(mut job) = self.read(id)? else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "preparation job not found",
            ));
        };
        self.recover(id, &mut job)?;
        if let Phase::Running { credential, .. } = &job.phase {
            self.remove_uploads(credential)?;
        }
        if matches!(job.phase, Phase::Queued | Phase::Running { .. }) {
            job.phase = Phase::Cancelled;
            self.write(id, &job)?;
        }
        Ok(())
    }

    pub(crate) fn claim(
        &self,
        worker: &ObjectId,
        targets: &[CacheTarget],
    ) -> io::Result<Option<PreparationClaim>> {
        let _lock = self.lock()?;
        let jobs = self.open_jobs()?;
        if jobs.iter().any(|(_, job)| matches!(&job.phase, Phase::Running { worker: active, .. } if active == worker)) {
            return Ok(None);
        }
        let Some((id, mut job)) = jobs.into_iter().find(|(_, job)| {
            matches!(job.phase, Phase::Queued) && targets.contains(&job.specification.target)
        }) else {
            return Ok(None);
        };
        let mut random = [0; 32];
        getrandom::fill(&mut random).map_err(io::Error::other)?;
        let credential = ObjectId::digest(&random);
        job.phase = Phase::Running {
            worker: worker.clone(),
            credential: credential.clone(),
            expiration: SystemTime::now() + CLAIM_LIFETIME,
        };
        self.write(&id, &job)?;
        Ok(Some(PreparationClaim {
            job: job.specification,
            credential,
        }))
    }

    pub(crate) fn renew(
        &self,
        id: &ObjectId,
        worker: &ObjectId,
        credential: &ObjectId,
    ) -> io::Result<bool> {
        let _lock = self.lock()?;
        let Some(mut job) = self.active(id, worker, credential)? else {
            return Ok(false);
        };
        if let Phase::Running { expiration, .. } = &mut job.phase {
            *expiration = SystemTime::now() + CLAIM_LIFETIME;
        }
        self.write(id, &job)?;
        Ok(true)
    }

    pub(crate) fn finish(
        &self,
        id: &ObjectId,
        worker: &ObjectId,
        credential: &ObjectId,
        phase: Phase,
    ) -> io::Result<bool> {
        let _lock = self.lock()?;
        let Some(mut job) = self.active(id, worker, credential)? else {
            return Ok(false);
        };
        job.phase = phase;
        self.write(id, &job)?;
        self.recover_publication(id, &mut job)?;
        self.remove_uploads(credential)?;
        Ok(true)
    }

    pub(crate) fn specification(
        &self,
        id: &ObjectId,
        worker: &ObjectId,
        credential: &ObjectId,
    ) -> io::Result<Option<PreparationJob>> {
        let _lock = self.lock()?;
        Ok(self
            .active(id, worker, credential)?
            .map(|job| job.specification))
    }

    pub(crate) fn record_upload(
        &self,
        id: &ObjectId,
        worker: &ObjectId,
        credential: &ObjectId,
        object: &ObjectId,
    ) -> io::Result<bool> {
        let _lock = self.lock()?;
        if self.active(id, worker, credential)?.is_none() {
            return Ok(false);
        }
        jinnxd_catalog::write_file_atomically(&self.upload_marker(credential, object), &[])?;
        Ok(true)
    }

    pub(crate) fn upload_marker(&self, credential: &ObjectId, object: &ObjectId) -> PathBuf {
        self.directory
            .join("uploads")
            .join(credential.to_string())
            .join(object.to_string())
    }

    fn remove_uploads(&self, credential: &ObjectId) -> io::Result<()> {
        match fs::remove_dir_all(self.directory.join("uploads").join(credential.to_string())) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn recover_publication(&self, id: &ObjectId, job: &mut Job) -> io::Result<()> {
        if let Phase::Publishing {
            credential,
            manifest,
        } = &job.phase
        {
            self.artifacts
                .publish_manifest(manifest)
                .map_err(io::Error::other)?;
            self.remove_uploads(credential)?;
            job.phase = Phase::Ready;
            self.write(id, job)?;
        }
        Ok(())
    }

    fn active(
        &self,
        id: &ObjectId,
        worker: &ObjectId,
        credential: &ObjectId,
    ) -> io::Result<Option<Job>> {
        Ok(self.read(id)?.filter(|job| {
            matches!(&job.phase, Phase::Running { worker: owner, credential: current, expiration }
                if owner == worker && current == credential && *expiration > SystemTime::now())
        }))
    }

    fn open_jobs(&self) -> io::Result<Vec<(ObjectId, Job)>> {
        let mut jobs = Vec::new();
        for file in fs::read_dir(&self.directory)? {
            let path = file?.path();
            if path.extension().is_none_or(|extension| extension != "json") {
                continue;
            }
            let Some(id) = path
                .file_stem()
                .and_then(|name| name.to_str())
                .and_then(|name| name.parse().ok())
            else {
                continue;
            };
            if let Some(mut job) = self.read(&id)? {
                self.recover(&id, &mut job)?;
                jobs.push((id, job));
            }
        }
        jobs.sort_by_key(|(_, job)| job.queued);
        Ok(jobs)
    }

    fn read(&self, id: &ObjectId) -> io::Result<Option<Job>> {
        let path = self.directory.join(format!("{id}.json"));
        match File::open(path) {
            Ok(input) => Ok(Some(serde_json::from_reader(input)?)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn recover(&self, id: &ObjectId, job: &mut Job) -> io::Result<()> {
        if let Phase::Running {
            credential,
            expiration,
            ..
        } = &job.phase
            && *expiration <= SystemTime::now()
        {
            self.remove_uploads(credential)?;
            job.phase = Phase::Queued;
            self.write(id, job)?;
        }
        self.recover_publication(id, job)
    }

    fn write(&self, id: &ObjectId, job: &Job) -> io::Result<()> {
        jinnxd_catalog::write_file_atomically(
            &self.directory.join(format!("{id}.json")),
            &serde_json::to_vec(job)?,
        )
    }

    fn lock(&self) -> io::Result<File> {
        fs::create_dir_all(&self.directory)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.directory.join(".lock"))?;
        lock.lock()?;
        Ok(lock)
    }
}
