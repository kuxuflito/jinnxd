use crate::{
    LaunchOptions, Result,
    archive::{entries, open_nca},
};
use jinnxd_content::{keys::KeySet, nca::NcaContentType};
use jinnxd_filesystem::FileSystem;

/// One program in FS's program index map (`ProgramIndexMapInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramIndexMapEntry {
    pub program_id: u64,
    pub main_program_id: u64,
    pub program_index: u8,
}

/// The program index map registered for an NSP or XCI launch. Every `.nca`
/// file is opened, so an unreadable NCA header is an error. An empty map means
/// nothing is registered.
pub fn program_index_map(
    package: &dyn FileSystem,
    keys: &KeySet,
    options: LaunchOptions,
) -> Result<Vec<ProgramIndexMapEntry>> {
    let mut application_id = 0;
    let mut count = 0;
    let mut has_index = [false; 0x10];
    for name in entries(package)?
        .into_iter()
        .filter(|name| name.ends_with(".nca"))
    {
        let nca = open_nca(
            package,
            &format!("/{name}"),
            keys,
            options.encoding,
            options.nca_limits,
        )?;
        let info = nca.info();
        if info.content_type != NcaContentType::Program {
            continue;
        }
        let main_program_id = crate::application_base(info.program_id);
        if application_id == 0 && main_program_id != 0 {
            application_id = main_program_id;
        }
        if application_id != main_program_id {
            // Only multi-application game cards hold programs of several
            // applications, and none of them is known to hold a multi-program
            // application, so such a package counts as a single program.
            count = 1;
            break;
        }
        has_index[(info.program_id & 0xf) as usize] = true;
    }
    if count == 0 {
        count = has_index.iter().take_while(|present| **present).count();
    }
    Ok((0..count)
        .map(|index| ProgramIndexMapEntry {
            program_id: application_id + index as u64,
            main_program_id: application_id,
            program_index: index as u8,
        })
        .collect())
}
