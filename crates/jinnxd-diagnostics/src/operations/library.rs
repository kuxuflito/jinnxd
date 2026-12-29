use super::{OperationContext, Progress, Result};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
impl OperationContext {
    pub(super) fn scan(
        &mut self,
        directories: &[PathBuf],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Value> {
        let (files, mut errors) = discover_files(directories, cancel, progress);
        let mut entries = BTreeMap::new();
        for path in files {
            if cancel.load(Ordering::Acquire) {
                return Ok(
                    json!({"entries":entries.into_values().collect::<Vec<_>>(),"errors":errors,"cancelled":true}),
                );
            }
            if !application_file(&path) {
                continue;
            }
            match self.inspect(&path) {
                Ok(Value::Array(mut found)) => {
                    let ids = found
                        .iter()
                        .filter_map(application_id)
                        .filter(|id| *id != 0)
                        .map(|id| id & !0x1fff)
                        .collect();
                    match self.register_bundled_content(&path, &ids) {
                        Ok(true) => {
                            if let Value::Array(refreshed) = self.inspect(&path)? {
                                found = refreshed;
                            }
                        }
                        Ok(false) => {}
                        Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
                    }
                    for entry in found {
                        if let Some(id) = application_id(&entry) {
                            entries.insert(id, entry);
                        }
                    }
                }
                Ok(_) => unreachable!("library inspection returns applications"),
                Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
            }
        }
        Ok(
            json!({"entries":entries.into_values().collect::<Vec<_>>(),"errors":errors,"cancelled":cancel.load(Ordering::Acquire)}),
        )
    }
}
pub(super) fn discover_files(
    directories: &[PathBuf],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> (Vec<PathBuf>, Vec<Value>) {
    let mut pending = directories.to_vec();
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    let mut errors = Vec::new();
    while let Some(directory) = pending.pop() {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let directory = match directory.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                errors.push(json!({"path":directory,"error":error.to_string()}));
                continue;
            }
        };
        if !seen.insert(directory.clone()) {
            continue;
        }
        let rows = match fs::read_dir(&directory) {
            Ok(rows) => rows,
            Err(error) => {
                errors.push(json!({"path":directory,"error":error.to_string()}));
                continue;
            }
        };
        for row in rows {
            let result = row.and_then(|row| {
                let path = row.path().canonicalize()?;
                let metadata = fs::metadata(&path)?;
                Ok((path, metadata))
            });
            match result {
                Ok((path, metadata)) if metadata.is_dir() => pending.push(path),
                Ok((path, metadata)) if metadata.is_file() => files.push(path),
                Ok(_) => {}
                Err(error) => errors.push(json!({"path":directory,"error":error.to_string()})),
            }
        }
        progress(Progress {
            current: files.len() as u64,
            total: None,
            path: directory,
            complete: pending.is_empty(),
        });
    }
    (files, errors)
}
pub(super) fn application_file(path: &Path) -> bool {
    jinnxd_catalog::ContentFormat::of(path).is_some()
}

fn application_id(entry: &Value) -> Option<u64> {
    u64::from_str_radix(entry["application_id"].as_str()?, 16).ok()
}
