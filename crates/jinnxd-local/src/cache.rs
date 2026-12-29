use crate::{Object, ObjectId};
use serde::{Deserialize, Serialize};

/// The runtime and host compatibility of a locally prepared cache.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CacheTarget {
    Cpu {
        schema: u32,
        platform: String,
        features: String,
        call_flags: bool,
        memory_bytes: u64,
        compiler_targets: Vec<String>,
    },
    CpuProfile {
        format: u32,
    },
    Shader {
        generator: u32,
        binary_key: String,
    },
    ShaderScan {
        format: u32,
    },
    ShaderCapture {
        format: u32,
    },
    ShaderTranslation {
        generator: u32,
        host_key: String,
        namespace: String,
    },
}

impl CacheTarget {
    pub fn id(&self) -> Result<ObjectId, serde_json::Error> {
        Ok(ObjectId::digest(&serde_json::to_vec(self)?))
    }
    pub fn accepts_path(&self, program_id: u64, components: &[String]) -> bool {
        let plain_name = |name: &String| {
            let stem = name.split_once('.').map_or(name.as_str(), |(stem, _)| stem);
            !name.is_empty()
                && !name.ends_with('.')
                && !name.starts_with('.')
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
                && !matches!(
                    stem.to_ascii_uppercase().as_str(),
                    "CON"
                        | "PRN"
                        | "AUX"
                        | "NUL"
                        | "COM1"
                        | "COM2"
                        | "COM3"
                        | "COM4"
                        | "COM5"
                        | "COM6"
                        | "COM7"
                        | "COM8"
                        | "COM9"
                        | "LPT1"
                        | "LPT2"
                        | "LPT3"
                        | "LPT4"
                        | "LPT5"
                        | "LPT6"
                        | "LPT7"
                        | "LPT8"
                        | "LPT9"
                )
        };
        if !components.iter().all(plain_name) || program_id == 0 {
            return false;
        }
        match (self, components) {
            (CacheTarget::Cpu { .. }, [cpu, primary, file]) => {
                cpu == "cpu" && primary == "0" && file.ends_with(".ptc2")
            }
            (CacheTarget::CpuProfile { .. }, [cpu, primary, file]) => {
                cpu == "cpu" && primary == "0" && file.ends_with(".info")
            }
            (CacheTarget::ShaderScan { .. }, [shader, file]) => {
                shader == "shader" && file == "static-programs.bin"
            }
            (CacheTarget::ShaderCapture { .. }, [shader, version, title, layer, file]) => {
                shader == "shader"
                    && shader_version(version)
                    && digest(title)
                    && layer == "translated"
                    && cache_record(file)
            }
            (
                CacheTarget::Shader { binary_key, .. },
                [shader, version, title, driver, layer, file],
            ) => {
                shader == "shader"
                    && shader_version(version)
                    && digest(title)
                    && digest(driver)
                    && binary_key
                        .rsplit_once(':')
                        .is_some_and(|(_, hash)| hash.len() == 32 && driver.starts_with(hash))
                    && layer == "binaries"
                    && cache_record(file)
            }
            (
                CacheTarget::ShaderTranslation { namespace, .. },
                [shader, version, title, layer, file],
            ) => {
                shader == "shader"
                    && shader_version(version)
                    && digest(title)
                    && ((layer == "translated" && cache_record(file))
                        || (layer == &format!("prewarm_{namespace}")
                            && (file == "store.bin" || cache_record(file))))
            }
            _ => false,
        }
    }

    pub fn accepts_contribution(&self, program_id: u64, components: &[String]) -> bool {
        self.accepts_path(program_id, components)
            && match self {
                Self::CpuProfile { .. } | Self::Shader { .. } | Self::ShaderCapture { .. } => true,
                Self::ShaderTranslation { .. } => components[3] == "translated",
                _ => false,
            }
    }

    pub(crate) fn contribution_collection(&self) -> Option<&'static str> {
        match self {
            Self::CpuProfile { .. } => Some("profile-contributions"),
            Self::ShaderCapture { .. } => Some("shader-captures"),
            Self::Shader { .. } | Self::ShaderTranslation { .. } => Some("shader-contributions"),
            _ => None,
        }
    }
}

fn shader_version(name: &str) -> bool {
    name.strip_prefix('v')
        .is_some_and(|number| number.parse::<u32>().is_ok())
}

fn digest(name: &str) -> bool {
    name.parse::<ObjectId>().is_ok()
}

fn cache_record(name: &str) -> bool {
    name.strip_suffix(".cache").is_some_and(digest)
}

/// A file relative to the program's local cache directory.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct CacheFile {
    pub program_id: u64,
    pub components: Vec<String>,
    pub object: Object,
}

/// The immutable files a completed preparation makes available.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct CacheManifest {
    pub release: ObjectId,
    pub target: CacheTarget,
    pub generation: ObjectId,
    pub files: Vec<CacheFile>,
}

impl CacheManifest {
    pub fn content_id(
        release: &ObjectId,
        target: &CacheTarget,
        files: &[CacheFile],
    ) -> Result<ObjectId, serde_json::Error> {
        Ok(ObjectId::digest(&serde_json::to_vec(&(
            release, target, files,
        ))?))
    }
}
