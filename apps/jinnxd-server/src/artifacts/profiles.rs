use super::{Artifacts, CacheFile, CacheManifest, CacheTarget, Error, ObjectId, Uploads};
use jinnxd_cpu::dispatch::persistent::{PROFILE_FORMAT, merge_profiles};
use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
};

impl Artifacts {
    pub(crate) fn contribute_profiles(
        &self,
        release: &ObjectId,
        application_id: u64,
        manifest: &CacheManifest,
        uploads: &Uploads,
    ) -> Result<(), Error> {
        let target = CacheTarget::CpuProfile {
            format: PROFILE_FORMAT,
        };
        if &manifest.release != release
            || manifest.target != target
            || manifest.files.len() > 64
            || CacheManifest::content_id(release, &target, &manifest.files)? != manifest.generation
        {
            return Err(Error::Profile);
        }
        let mut paths = BTreeSet::new();
        for file in &manifest.files {
            if jinnxd_catalog::application_base(file.program_id)
                != jinnxd_catalog::application_base(application_id)
                || !target.accepts_path(file.program_id, &file.components)
                || !paths.insert((
                    file.program_id,
                    file.components.join("/").to_ascii_lowercase(),
                ))
            {
                return Err(Error::Profile);
            }
        }
        let staging = tempfile::tempdir_in(&self.root)?;
        self.seed_profiles(release, staging.path())?;
        let mut changed = false;
        for file in &manifest.files {
            let received = uploads.path(&file.object.id);
            if !received.try_exists()? {
                return Err(Error::Profile);
            }
            file.object.verify_file(&received)?;
            changed |= merge_profiles(&profile_path(staging.path(), file), &received, &|| Ok(()))
                .map_err(|error| {
                if error.kind() == io::ErrorKind::InvalidData {
                    Error::Profile
                } else {
                    error.into()
                }
            })?;
        }
        if changed {
            self.publish(staging.path(), release, target)?;
        }
        uploads.remove(&manifest.files)
    }

    pub(crate) fn seed_profiles(&self, release: &ObjectId, data: &Path) -> Result<(), Error> {
        let target = CacheTarget::CpuProfile {
            format: PROFILE_FORMAT,
        };
        let manifest = match fs::read(self.manifest_path(release, &target.id()?)) {
            Ok(bytes) => serde_json::from_slice::<CacheManifest>(&bytes)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        for file in manifest.files {
            if !target.accepts_path(file.program_id, &file.components) {
                return Err(Error::Profile);
            }
            let destination = profile_path(data, &file);
            fs::create_dir_all(destination.parent().expect("profile parent"))?;
            let source = self.object_path(&file.object.id);
            file.object.verify_file(&source)?;
            // A preparation rewrites its private profile. Do not share the object inode.
            fs::copy(source, destination)?;
        }
        Ok(())
    }
}

fn profile_path(data: &Path, file: &CacheFile) -> PathBuf {
    let mut path = data.join(format!("games/{:016x}/cache", file.program_id));
    path.extend(&file.components);
    path
}
