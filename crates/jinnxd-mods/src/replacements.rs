//! Program replacements: what replaces a game's program stages, as the `shaders/replacements.toml`
//! files of its enabled mods state it.
//!
//! A program stage is named by its stage hash, the SHA-256 of its bytes from its code address
//! through the end of its constant data. A rule names the stage, the action and what the action
//! needs: for an action that writes an image, the texture handles it reads and writes as the
//! guest program reads them (a constant bank and the byte offset of the handle in it); for a
//! `shader` rule, the SPIR-V module in the same folder that runs in place of the stage's
//! translation and the interface version it is written against. Keys a rule does not use are
//! ignored, so a later format can add them.

use crate::{LOG_TARGET, Mod, full_name};
use jinnxd_shader::{HashText, SHADER_INTERFACE_VERSION, Stage, StageHash, StageModule};
use serde::Deserialize;
use std::{collections::HashMap, path::Path, sync::Arc};

/// The file each enabled mod's `shaders` folder may hold.
const FILE_NAME: &str = "replacements.toml";

/// The rules of an application's enabled mods, one per stage hash, read-only for a session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramReplacements {
    /// Sorted by hash, each hash once.
    rules: Vec<(StageHash, Replacement)>,
}

impl ProgramReplacements {
    /// Whether no rule replaces any program.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The rule for the stage with `hash`.
    pub fn find(&self, hash: &StageHash) -> Option<&Replacement> {
        self.rules
            .binary_search_by(|(known, _)| known.cmp(hash))
            .ok()
            .map(|index| &self.rules[index].1)
    }

    /// The modules of the `shader` rules, by the stage each replaces.
    pub fn stage_modules(&self) -> HashMap<StageHash, StageModule> {
        self.rules
            .iter()
            .filter_map(|(hash, replacement)| match replacement {
                Replacement::Shader(module) => Some((*hash, module.clone())),
                Replacement::Dispatch(_) => None,
            })
            .collect()
    }

    /// The rules of the `shaders` folders `mods`, in order: an enabled mod whose rule names a
    /// stage an earlier mod's rule named is reported and loses.
    pub(crate) fn read(mods: &[Mod]) -> Self {
        let mut rules: Vec<(StageHash, Replacement, &str)> = Vec::new();
        for mod_ in mods.iter().filter(|mod_| mod_.enabled) {
            for (hash, replacement) in read_file(mod_) {
                match rules.iter().find(|(known, ..)| *known == hash) {
                    Some((_, _, owner)) => log::warn!(
                        target: LOG_TARGET,
                        "ProgramReplacements: Mod '{}' replaces program {} that mod '{owner}' replaces; the rule of '{owner}' is used",
                        mod_.name,
                        HashText(&hash)
                    ),
                    None => rules.push((hash, replacement, &mod_.name)),
                }
            }
        }
        let mut rules: Vec<_> = rules
            .into_iter()
            .map(|(hash, replacement, _)| (hash, replacement))
            .collect();
        rules.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        Self { rules }
    }
}

/// What replaces one program stage: the dispatches of a compute stage, or the code of a stage of
/// any kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Replacement {
    Dispatch(DispatchReplacement),
    /// A SPIR-V module that runs in place of the stage's translation.
    Shader(StageModule),
}

/// What replaces the dispatches of a compute stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchReplacement {
    /// The dispatch is not executed.
    Skip,
    /// A filtered copy of the input into the output's full extent.
    Copy(RuleImages),
    /// An FSR 1 upscale into a larger output; a filtered copy into an equal or smaller one.
    Upscale(RuleImages),
}

/// The images a copy or upscale rule reads and writes, and how their values encode light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuleImages {
    /// The texture handle the program samples.
    pub input: Handle,
    /// The image handle the program writes.
    pub output: Handle,
    pub input_encoding: Encoding,
    pub output_encoding: Encoding,
}

/// A texture or image handle as the guest program reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Handle {
    /// The constant bank.
    pub bank: u8,
    /// The byte offset of the handle in the bank, a multiple of four.
    pub offset: u32,
}

/// What the values of an image are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Encoding {
    /// Square roots of linear light from 0 to 1.
    SquareRootLinear,
    /// Linear light from 0 to 1.
    Linear,
    /// Perceptual values, filtered as they are.
    Perceptual,
    /// What the view's format says: linear light in a float format, perceptual values in an
    /// unsigned normalized one.
    #[default]
    Format,
}

/// A rule as the file writes it.
#[derive(Deserialize)]
struct WrittenRule {
    stage: String,
    hash: String,
    action: String,
    output: Option<Handle>,
    input: Option<Handle>,
    #[serde(default)]
    input_encoding: Encoding,
    #[serde(default)]
    output_encoding: Encoding,
    module: Option<String>,
    interface: Option<u32>,
}

#[derive(Deserialize)]
struct WrittenFile {
    #[serde(default)]
    programs: Vec<toml::Value>,
}

/// The valid rules of `mod_`'s `replacements.toml`; each file or rule that is not valid is
/// reported and left out.
fn read_file(mod_: &Mod) -> Vec<(StageHash, Replacement)> {
    let path = mod_.path.join(FILE_NAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            log::warn!(target: LOG_TARGET, "ProgramReplacements: Couldn't read '{}': {error}", full_name(&path));
            return Vec::new();
        }
    };
    let file: WrittenFile = match toml::from_str(&text) {
        Ok(file) => file,
        Err(error) => {
            log::warn!(target: LOG_TARGET, "ProgramReplacements: Ignoring '{}': {error}", full_name(&path));
            return Vec::new();
        }
    };
    let mut rules = Vec::new();
    for (index, value) in file.programs.into_iter().enumerate() {
        match value
            .try_into::<WrittenRule>()
            .map_err(|error| error.to_string())
            .and_then(|written| rule(written, mod_))
        {
            Ok(rule) => rules.push(rule),
            Err(reason) => log::warn!(
                target: LOG_TARGET,
                "ProgramReplacements: Ignoring rule {} of '{}': {reason}",
                index + 1,
                full_name(&path)
            ),
        }
    }
    rules
}

fn rule(written: WrittenRule, mod_: &Mod) -> Result<(StageHash, Replacement), String> {
    let stage = Stage::ALL
        .into_iter()
        .find(|stage| stage.name() == written.stage)
        .ok_or_else(|| format!("stage '{}' is not a stage kind", written.stage))?;
    let hash = parse_hash(&written.hash)
        .ok_or_else(|| format!("hash '{}' is not 64 lower-case hex digits", written.hash))?;
    if written.action == "shader" {
        return Ok((
            hash,
            Replacement::Shader(stage_module(&written, stage, mod_)?),
        ));
    }
    if stage != Stage::Compute {
        return Err(format!(
            "stage '{}' is not compute, which action '{}' needs",
            written.stage, written.action
        ));
    }
    let operation = || {
        let handle = |handle: Option<Handle>, name| {
            let handle = handle.ok_or_else(|| format!("{name} is missing"))?;
            if handle.offset % 4 != 0 {
                return Err(format!(
                    "{name} offset {:#x} is not a multiple of 4",
                    handle.offset
                ));
            }
            Ok(handle)
        };
        Ok::<_, String>(RuleImages {
            input: handle(written.input, "input")?,
            output: handle(written.output, "output")?,
            input_encoding: written.input_encoding,
            output_encoding: written.output_encoding,
        })
    };
    let replacement = match written.action.as_str() {
        "skip" => DispatchReplacement::Skip,
        "copy" => DispatchReplacement::Copy(operation()?),
        "upscale" => DispatchReplacement::Upscale(operation()?),
        other => {
            return Err(format!(
                "action '{other}' is not skip, copy, upscale or shader"
            ));
        }
    };
    Ok((hash, Replacement::Dispatch(replacement)))
}

/// The module a `shader` rule of `mod_` names, read from the mod's `shaders` folder.
fn stage_module(written: &WrittenRule, stage: Stage, mod_: &Mod) -> Result<StageModule, String> {
    match written.interface {
        Some(SHADER_INTERFACE_VERSION) => {}
        Some(version) => {
            return Err(format!(
                "interface version {version} is not {SHADER_INTERFACE_VERSION}, the version jinnxd uses"
            ));
        }
        None => return Err("interface is missing".into()),
    }
    let file = written.module.as_deref().ok_or("module is missing")?;
    if Path::new(file).file_name().and_then(|name| name.to_str()) != Some(file) {
        return Err(format!("module '{file}' is not a file name"));
    }
    let path = mod_.path.join(file);
    let bytes = std::fs::read(&path)
        .map_err(|error| format!("module '{}' can't be read: {error}", full_name(&path)))?;
    let words = spirv_words(&bytes).ok_or_else(|| format!("module '{file}' is not SPIR-V"))?;
    Ok(StageModule {
        stage,
        name: format!("{}/{file}", mod_.name).into(),
        words,
    })
}

/// The SPIR-V magic number, the first word of a module.
const SPIRV_MAGIC: u32 = 0x0723_0203;
/// The words of a module's header.
const SPIRV_HEADER_WORDS: usize = 5;

/// The words of the SPIR-V module `bytes`, in either byte order; none when the bytes are not a
/// whole number of words, are shorter than a header or do not start with the magic number.
fn spirv_words(bytes: &[u8]) -> Option<Arc<[u32]>> {
    if !bytes.len().is_multiple_of(4) || bytes.len() < SPIRV_HEADER_WORDS * 4 {
        return None;
    }
    let word = |chunk: &[u8]| u32::from_le_bytes(chunk.try_into().expect("a four-byte chunk"));
    let swapped = match word(&bytes[..4]) {
        SPIRV_MAGIC => false,
        magic if magic == SPIRV_MAGIC.swap_bytes() => true,
        _ => return None,
    };
    Some(
        bytes
            .chunks_exact(4)
            .map(|chunk| {
                let word = word(chunk);
                if swapped { word.swap_bytes() } else { word }
            })
            .collect(),
    )
}

fn parse_hash(text: &str) -> Option<StageHash> {
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    let bytes = text.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut hash = [0; 32];
    for (value, pair) in hash.iter_mut().zip(bytes.chunks_exact(2)) {
        *value = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{capture_logs, write};

    const FIRST: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

    #[test]
    fn rules_read_handles_and_the_first_mod_wins_a_stage() {
        let root = tempfile::tempdir().unwrap();
        let upscale = format!(
            "[[programs]]\nstage = \"compute\"\nhash = \"{FIRST}\"\naction = \"upscale\"\n\
             output = {{ bank = 0, offset = 0x30 }}\ninput = {{ bank = 2, offset = 0x28 }}\n\
             input_encoding = \"square-root-linear\"\noutput_encoding = \"linear\"\nlater = 1\n\
             [[programs]]\nstage = \"fragment\"\nhash = \"{FIRST}\"\naction = \"skip\"\n\
             [[programs]]\nstage = \"compute\"\nhash = \"{}\"\naction = \"copy\"\n\
             output = {{ bank = 0, offset = 0x31 }}\ninput = {{ bank = 0, offset = 0x28 }}\n",
            "1".repeat(64)
        );
        write(&root.path().join("A/replacements.toml"), upscale.as_bytes());
        let skip =
            format!("[[programs]]\nstage = \"compute\"\nhash = \"{FIRST}\"\naction = \"skip\"\n");
        write(&root.path().join("B/replacements.toml"), skip.as_bytes());
        let mods = ["A", "B"].map(|name| Mod {
            name: name.into(),
            path: root.path().join(name),
            enabled: true,
        });
        let (rules, logs) = capture_logs(|| ProgramReplacements::read(&mods));
        let hash = parse_hash(FIRST).unwrap();
        assert_eq!(
            rules.find(&hash),
            Some(&Replacement::Dispatch(DispatchReplacement::Upscale(
                RuleImages {
                    input: Handle {
                        bank: 2,
                        offset: 0x28
                    },
                    output: Handle {
                        bank: 0,
                        offset: 0x30
                    },
                    input_encoding: Encoding::SquareRootLinear,
                    output_encoding: Encoding::Linear,
                }
            )))
        );
        assert_eq!(rules.rules.len(), 1);
        assert_eq!(
            logs.iter().filter(|(level, _)| level == "Warning").count(),
            3
        );
    }

    /// A `shader` rule is read with its module's words, in either byte order; a rule of another
    /// interface version, or whose module is missing or is not SPIR-V, is refused.
    #[test]
    fn shader_rules_read_modules_and_refuse_unusable_ones() {
        let root = tempfile::tempdir().unwrap();
        let words = [SPIRV_MAGIC, 0x0001_0600, 0, 8, 0];
        let module: Vec<u8> = words.iter().flat_map(|word| word.to_be_bytes()).collect();
        write(&root.path().join("A/lighting.spv"), &module);
        write(&root.path().join("A/text.spv"), b"not a module");
        let rule = |hash: char, module: &str, interface: u32| {
            format!(
                "[[programs]]\nstage = \"fragment\"\nhash = \"{}\"\naction = \"shader\"\n\
                 module = \"{module}\"\ninterface = {interface}\n",
                hash.to_string().repeat(64)
            )
        };
        let file = [
            rule('0', "lighting.spv", SHADER_INTERFACE_VERSION),
            rule('1', "lighting.spv", SHADER_INTERFACE_VERSION + 1),
            rule('2', "absent.spv", SHADER_INTERFACE_VERSION),
            rule('3', "text.spv", SHADER_INTERFACE_VERSION),
            rule('4', "../A/lighting.spv", SHADER_INTERFACE_VERSION),
        ]
        .concat();
        write(&root.path().join("A/replacements.toml"), file.as_bytes());
        let mods = [Mod {
            name: "A".into(),
            path: root.path().join("A"),
            enabled: true,
        }];
        let (rules, logs) = capture_logs(|| ProgramReplacements::read(&mods));
        assert_eq!(
            rules.find(&[0; 32]),
            Some(&Replacement::Shader(StageModule {
                stage: Stage::Fragment,
                name: "A/lighting.spv".into(),
                words: words.into(),
            }))
        );
        assert_eq!(rules.rules.len(), 1);
        assert_eq!(
            logs.iter().filter(|(level, _)| level == "Warning").count(),
            4
        );
    }
}
