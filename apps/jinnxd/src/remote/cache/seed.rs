use super::{Cancellation, Error, cache_root_for_release, release_program_id};
use jinnxd_local::Release;
use jinnxd_runtime::prepared_files;
use std::{
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

const LOCAL_SEED: &str = "local-seed";
const SEED_COPY_CHUNK_BYTES: u64 = 1 << 20;

pub(in crate::remote) fn local_seeded(data: &Path, release: &Release) -> bool {
    cache_root_for_release(data, release)
        .join(LOCAL_SEED)
        .is_file()
}

pub(in crate::remote) fn seed_local(
    data: &Path,
    release: &Release,
    cancel: &Cancellation,
) -> Result<(), Error> {
    if local_seeded(data, release) {
        return Ok(());
    }
    cancel.check()?;
    let program = release_program_id(release);
    let _lock = prepared_files::lock_cache_for_installer(data, program)
        .map_err(|source| Error::Lock { program, source })?;
    if local_seeded(data, release) {
        return Ok(());
    }
    let source = prepared_files::cache_root(data, program);
    let destination = cache_root_for_release(data, release);
    for subtree in ["cpu", "shader"] {
        seed_tree(&source.join(subtree), &destination.join(subtree), cancel)?;
    }
    cancel.check()?;
    Ok(jinnxd_catalog::write_file_atomically(
        &destination.join(LOCAL_SEED),
        &[],
    )?)
}

fn seed_tree(source: &Path, destination: &Path, cancel: &Cancellation) -> Result<(), Error> {
    let rows = match fs::read_dir(source) {
        Ok(rows) => rows,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut index = None;
    for row in rows {
        cancel.check()?;
        let row = row?;
        let name = row.file_name();
        let from = row.path();
        let to = destination.join(&name);
        let kind = row.file_type()?;
        if kind.is_dir() {
            seed_tree(&from, &to, cancel)?;
        } else if kind.is_file() && name == "store.bin" {
            // A prewarm index is published after the records it names.
            index = Some((from, to));
        } else if kind.is_file() {
            seed_file(&from, &to, cancel)?;
        }
    }
    if let Some((from, to)) = index {
        seed_file(&from, &to, cancel)?;
    }
    Ok(())
}

fn seed_file(source: &Path, destination: &Path, cancel: &Cancellation) -> Result<(), Error> {
    cancel.check()?;
    if destination.try_exists()? {
        return Ok(());
    }
    let directory = destination.parent().expect("cache record has a parent");
    fs::create_dir_all(directory)?;
    let mut staged = tempfile::NamedTempFile::new_in(directory)?;
    let mut source = File::open(source)?;
    loop {
        cancel.check()?;
        if io::copy(&mut (&mut source).take(SEED_COPY_CHUNK_BYTES), &mut staged)?
            < SEED_COPY_CHUNK_BYTES
        {
            break;
        }
    }
    cancel.check()?;
    staged.as_file().sync_all()?;
    match staged.persist_noclobber(destination) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.error.into()),
    }
}
