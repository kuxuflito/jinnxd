use crate::{
    artifacts::Artifacts,
    catalog::Catalog,
    prepare::{self, Parts},
};
use jinnxd_local::{CacheManifest, CacheTarget, Client, ClientError, ObjectId, PreparationClaim};
use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

type Failure = Box<dyn std::error::Error + Send + Sync>;

pub(crate) struct Worker {
    pub(crate) data: PathBuf,
    pub(crate) emulator: prepare::Emulator,
    pub(crate) endpoint: String,
    pub(crate) token: ObjectId,
    pub(crate) fingerprint: Option<ObjectId>,
}

impl Worker {
    pub(crate) fn run(self, watch: bool) -> Result<(), Failure> {
        let mut targets = vec![prepare::probe(&self.emulator, "cpu")?];
        let shaders: Result<Vec<CacheTarget>, _> = prepare::probe(&self.emulator, "shader");
        match shaders {
            Ok(shaders) => targets.extend(shaders),
            Err(error) => {
                log::info!(target: "Preparation", "Worker Vulkan target is unavailable: {error}")
            }
        }
        let worker = Arc::new(self);
        let idle = Duration::from_secs(2);
        let mut backoff = idle;
        loop {
            let client = Arc::new(worker.client()?);
            let result = match client.claim_preparation(&targets) {
                Ok(Some(claim)) => worker.clone().process(client, claim).map(|()| true),
                Ok(None) => Ok(false),
                Err(error) => Err(error.into()),
            };
            match result {
                Ok(_) if !watch => return Ok(()),
                Ok(worked) => {
                    backoff = idle;
                    if !worked {
                        thread::sleep(idle);
                    }
                }
                Err(error) if watch && retryable(&error) => {
                    log::warn!(target: "Preparation", "Worker connection interrupted: {error}");
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(30));
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn client(&self) -> Result<Client, ClientError> {
        if let Some(fingerprint) = &self.fingerprint {
            Client::with_server_identity(&self.endpoint, &self.token, &[], fingerprint.clone())
        } else {
            Client::new(&self.endpoint, &self.token)
        }
    }

    fn process(
        self: Arc<Self>,
        client: Arc<Client>,
        claim: PreparationClaim,
    ) -> Result<(), Failure> {
        const RENEW_INTERVAL: Duration = Duration::from_secs(20);
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let transfer = client.clone();
        let work = claim.clone();
        let (sender, result) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("Preparation.Worker".into())
            .spawn(move || {
                drop(sender.send(self.prepare(&transfer, &work, &flag)));
            })?;
        let outcome = loop {
            match result.recv_timeout(RENEW_INTERVAL) {
                Ok(outcome) => break outcome,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    break Err("The preparation worker exited.".into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(error) = client.renew_preparation(&claim) {
                        cancelled.store(true, Ordering::Release);
                        client.shutdown();
                        thread
                            .join()
                            .map_err(|_| "The preparation worker panicked.")?;
                        return match error {
                            ClientError::Status(409) => Ok(()),
                            error => Err(error.into()),
                        };
                    }
                }
            }
        };
        thread
            .join()
            .map_err(|_| "The preparation worker panicked.")?;
        let reported = match outcome {
            Ok(manifest) => match client.complete_preparation(&claim, &manifest) {
                Err(ClientError::Status(400 | 413 | 422)) => {
                    let reason = "The server rejected the preparation artifacts.";
                    log::warn!(target: "Preparation", "{reason}");
                    client.fail_preparation(&claim, reason)
                }
                result => result,
            },
            Err(error) if retryable(&error) => return Err(error),
            Err(error) => {
                log::warn!(target: "Preparation", "Worker couldn't prepare the release: {error}");
                client.fail_preparation(&claim, &error.to_string())
            }
        };
        match reported {
            Ok(()) | Err(ClientError::Status(409)) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn prepare(
        &self,
        client: &Client,
        claim: &PreparationClaim,
        cancelled: &AtomicBool,
    ) -> Result<CacheManifest, Failure> {
        let release = client.release(&claim.job.release)?;
        let work = self.data.join("worker");
        fs::create_dir_all(&work)?;
        let directory = tempfile::tempdir_in(&work)?;
        let root = directory.path();
        let catalog = Catalog::new(root.to_owned());
        let mut installed = BTreeSet::new();
        for package in release.content.packages() {
            check_cancelled(cancelled)?;
            if installed.insert(package.object.id.clone()) {
                let path = client.fetch(package, &root.join("objects"))?;
                fs::rename(path, catalog.object_path(&package.object.id))?;
            }
        }
        let system = root.join("system");
        fs::create_dir_all(&system)?;
        for key in ["prod.keys", "title.keys"] {
            match fs::copy(self.data.join("system").join(key), system.join(key)) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let (parts, input) = match claim.job.target {
            CacheTarget::Cpu { .. } => (
                Parts::Cpu,
                CacheTarget::CpuProfile {
                    format: jinnxd_cpu::dispatch::persistent::PROFILE_FORMAT,
                },
            ),
            CacheTarget::Shader { .. }
            | CacheTarget::ShaderScan { .. }
            | CacheTarget::ShaderTranslation { .. } => (
                Parts::Shaders,
                CacheTarget::ShaderCapture {
                    format: jinnxd_vulkan::compute::SHADER_CAPTURE_FORMAT,
                },
            ),
            CacheTarget::CpuProfile { .. } | CacheTarget::ShaderCapture { .. } => {
                return Err("This cache type is contributed by clients.".into());
            }
        };
        let artifacts = Artifacts::new(root);
        install_input(client, &claim.job.release, root, input)?;
        check_cancelled(cancelled)?;
        prepare::run_release(root, &release, &self.emulator, parts, cancelled)?;
        let manifest = artifacts.completed(&claim.job)?;
        for file in &manifest.files {
            check_cancelled(cancelled)?;
            client.upload_preparation_file(
                claim,
                &file.object,
                &artifacts.object_path(&file.object.id),
            )?;
        }
        Ok(manifest)
    }
}

fn retryable(error: &Failure) -> bool {
    matches!(
        error.downcast_ref::<ClientError>(),
        Some(ClientError::Http(_) | ClientError::Status(408 | 429 | 500..=599))
    )
}

fn install_input(
    client: &Client,
    release: &ObjectId,
    root: &Path,
    target: CacheTarget,
) -> Result<(), Failure> {
    let manifest = match client.cache_manifest(release, &target) {
        Ok(manifest) => manifest,
        Err(ClientError::Status(404)) => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for file in &manifest.files {
        let mut path = root.join(format!("worker-input/games/{:016x}/cache", file.program_id));
        path.extend(&file.components);
        client.fetch_cache_file(&manifest, file, &path)?;
    }
    Artifacts::new(root).publish(&root.join("worker-input"), release, target)?;
    Ok(())
}

fn check_cancelled(cancelled: &AtomicBool) -> io::Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "preparation cancelled",
        ));
    }
    Ok(())
}
