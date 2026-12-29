//! NVN releases: what the host driver reads from a game's own driver at bind, and the facts
//! recorded for what the driver's code cannot give.
//!
//! A release is identified by the build marker its driver carries and the API version its
//! device-information table answers. Bind reads from the module the marker, the lookup tables
//! and the device-information table, then takes the API version's family facts (`family`) with
//! the build's build-linked facts, the build's nnSdk record (`build`) and the console's values
//! of the items the driver computes at run time (`console`), and reads the memory pool flag
//! mask from the driver's getter. Unlisted builds use the facts of their family's reference
//! build for their API version; bind logs each fallback. An optional item with no recorded value
//! fails when the game queries it; bind requires only the values the host itself needs.
pub(crate) mod build;
pub(crate) mod console;
pub(crate) mod family;
mod fit;
pub(crate) mod storage_class;
pub(crate) mod surface;

use super::{
    device_information::{self, Answer, Answers},
    entries,
    lookup::{Lookup, LookupError},
    module::{ImageError, ModuleImage},
    names,
};
use std::fmt;

const MARKER_PREFIX: &[u8] = b"SDK MW+Nintendo+NintendoSDK_NVN-";
/// The longest marker read after its prefix.
const MAX_MARKER: usize = 64;
const DEVICE_GET_INTEGER: &str = "nvnDeviceGetInteger";
const MEMORY_POOL_GET_FLAGS: &str = "nvnMemoryPoolGetFlags";
/// The device-information items that carry the API version.
const API_MAJOR_ITEM: u32 = 0;
const API_MINOR_ITEM: u32 = 1;

/// The API version a driver's device-information table answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApiVersion {
    major: u32,
    minor: u32,
}
impl fmt::Display for ApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// What bind established about the release a game's driver is.
pub(crate) struct BoundRelease {
    pub(crate) family: &'static family::Family,
    /// Resolved answers and unread optional items; later items answer `beyond`.
    device_information: Box<[Answer]>,
    beyond: Answer,
    /// Resolved alignment of compressible storage, from item 58 or the console table.
    pub(crate) kind_alignment: u64,
    /// Whether the host lookup answers each entry for this build.
    answered: Box<[bool]>,
    pub(crate) sdk: build::SdkFacts,
    /// The memory pool flag bits `nvnMemoryPoolGetFlags` reports: the mask the driver's own
    /// getter applies to the stored word, read at bind.
    pub(crate) pool_flags_reported: u32,
    /// The build-linked facts of the release's build.
    pub(crate) build: &'static family::BuildFacts,
    /// The nnSdk `NvRmMem` layout, recorded for this build only; no other build's is used.
    pub(crate) nvrm_mem: Option<build::NvRmMem>,
    /// The build's marker, the text after `NintendoSDK_NVN-`.
    pub(crate) marker: String,
}
impl BoundRelease {
    pub(crate) fn shader_control(&self) -> &'static family::ShaderControl {
        self.build.shader_control.unwrap_or(self.family.control)
    }

    /// The game's query, including a named unsupported failure for an unresolved optional item.
    pub(crate) fn query_device_information(
        &self,
        item: u32,
    ) -> Result<u32, jinnxd_gpu::HostDriverError> {
        match self.answer(item) {
            Answer::Constant(value) => Ok(value),
            answer => Err(missing_device_information(item, answer)),
        }
    }
    fn answer(&self, item: u32) -> Answer {
        self.device_information
            .get(item as usize)
            .copied()
            .unwrap_or(self.beyond)
    }
    /// Whether the host lookup answers the entry at `index` for this build.
    pub(crate) fn answers(&self, index: usize) -> bool {
        self.answered.get(index).copied().unwrap_or(false)
    }
}

/// A procedure the game's own lookup answers for one name alone: the entry index,
/// the procedure's module offset and the bytes from its start that are its own.
pub(crate) struct Procedure {
    pub(crate) index: usize,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Why bind refuses a game's NVN driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseError {
    /// The driver module's image or its dynamic section cannot be read.
    Unreadable,
    /// The driver module's relocation tables cannot be read.
    Relocations,
    /// The driver module carries no NVN release marker.
    NoMarker,
    /// The driver's lookup tables cannot be read.
    Lookup(LookupError),
    /// The lookup has no `nvnDeviceGetInteger`.
    NoDeviceInformation,
    /// The device-information table does not answer the API version with constants.
    NoApiVersion { marker: String },
    /// No family lists the release's API version.
    NoFamily { marker: String, api: ApiVersion },
    /// A host layout ends past what the release's `entry` writes, which is all the game is known
    /// to allocate.
    LayoutPastExtent {
        marker: String,
        entry: &'static str,
        host: u64,
        driver: u64,
    },
}
impl fmt::Display for ReleaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable => f.write_str("the NVN driver module cannot be read"),
            Self::Relocations => f.write_str("the NVN driver module's relocations cannot be read"),
            Self::NoMarker => f.write_str("the NVN release marker is missing"),
            Self::Lookup(error) => write!(f, "the NVN lookup cannot be read: {error}"),
            Self::NoDeviceInformation => f.write_str("the NVN lookup has no nvnDeviceGetInteger"),
            Self::NoApiVersion { marker } => {
                write!(f, "NVN release {marker} answers no constant API version")
            }
            Self::NoFamily { marker, api } => {
                write!(
                    f,
                    "NVN release {marker} answers API {api}, which no family's facts cover"
                )
            }
            Self::LayoutPastExtent {
                marker,
                entry,
                host,
                driver,
            } => write!(
                f,
                "NVN release {marker}: the host's layout for {entry} ends at {host:#x}, past the {driver:#x} bytes the driver writes"
            ),
        }
    }
}
impl std::error::Error for ReleaseError {}
impl From<ImageError> for ReleaseError {
    fn from(error: ImageError) -> Self {
        match error {
            ImageError::Unreadable => Self::Unreadable,
            ImageError::Relocations => Self::Relocations,
        }
    }
}

/// The release marker in the module's read-only data, if it carries one.
fn marker(image: &ModuleImage) -> Option<String> {
    let data = image.bytes(image.read_only())?;
    let start = data
        .windows(MARKER_PREFIX.len())
        .position(|window| window == MARKER_PREFIX)?
        + MARKER_PREFIX.len();
    let marker = image.string_at(image.read_only().start + start as u64, MAX_MARKER)?;
    String::from_utf8(marker.to_vec()).ok()
}

/// Reads the release of the NVN driver in `image` and binds its recorded facts, with the
/// procedures its lookup answers for one name alone.
pub(crate) fn read(image: &ModuleImage) -> Result<(BoundRelease, Vec<Procedure>), ReleaseError> {
    let marker = marker(image).ok_or(ReleaseError::NoMarker)?;
    let lookup = Lookup::read(image).map_err(ReleaseError::Lookup)?;
    let procedure = lookup
        .procedure(DEVICE_GET_INTEGER)
        .ok_or(ReleaseError::NoDeviceInformation)?;
    let answers = Answers::read(image, procedure);
    let api = match (
        answers.answer(API_MAJOR_ITEM),
        answers.answer(API_MINOR_ITEM),
    ) {
        (Answer::Constant(major), Answer::Constant(minor)) => ApiVersion { major, minor },
        _ => return Err(ReleaseError::NoApiVersion { marker }),
    };
    let Some(family) = family::FAMILIES
        .iter()
        .find(|family| family.apis.contains(&api))
    else {
        return Err(ReleaseError::NoFamily { marker, api });
    };
    let facts = family.builds.iter().find(|facts| facts.marker == marker);
    let sdk = build::BUILDS
        .iter()
        .find(|build| build.marker == marker && build.api == api);
    if facts.is_none() || sdk.is_none() {
        log::info!(target: "Nvn",
            "NVN release {marker} (API {api}) uses build facts from {} and nnSdk facts from {}",
            facts.unwrap_or(family.reference_for(api)).marker,
            sdk.unwrap_or(family.reference_sdk).marker,
        );
    }
    let facts = facts.unwrap_or(family.reference_for(api));
    let sdk = sdk.unwrap_or(family.reference_sdk).sdk;
    fit::check(image, &lookup, &marker, family, facts, sdk)?;
    let pool_flags_reported = lookup
        .procedure(MEMORY_POOL_GET_FLAGS)
        .and_then(|procedure| device_information::returned_over_ones(image, procedure))
        .unwrap_or_else(|| {
            log::info!(target: "Nvn",
                "NVN release {marker}: using {}'s pool flag mask {:#x}; the getter cannot be read",
                facts.marker, facts.pool_flags_reported,
            );
            facts.pool_flags_reported
        });
    let resolve = |item: u32, answer: Answer| {
        let recorded = family
            .computed
            .iter()
            .find(|&&(entry, _)| entry == item)
            .map(|&(_, value)| value);
        match (answer, recorded) {
            (Answer::Constant(value), _) => Answer::Constant(value),
            (_, Some(value)) => Answer::Constant(value),
            (answer, None) => answer,
        }
    };
    // The reader trims a suffix equal to its default answer. Recorded items in that suffix
    // require the console value even when the default itself is computed or unread.
    let count = family
        .computed
        .iter()
        .fold(answers.items().len(), |count, &(item, _)| {
            count.max(item as usize + 1)
        });
    let mut unread: Vec<_> = (0..count as u32)
        .filter(|&item| matches!(answers.answer(item), Answer::Unread { .. }))
        .map(|item| item.to_string())
        .collect();
    if matches!(answers.beyond(), Answer::Unread { .. }) {
        unread.push(format!("{count}.."));
    }
    if !unread.is_empty() {
        log::info!(target: "Nvn",
            "NVN release {marker}: device-information items {} could not be read",
            unread.join(", "),
        );
    }
    let device_information: Box<[Answer]> = (0u32..)
        .take(count)
        .map(|item| resolve(item, answers.answer(item)))
        .collect();
    let Answer::Constant(kind_alignment) =
        device_information[console::KIND_ALIGNMENT_ITEM as usize]
    else {
        unreachable!("every family's computed table resolves the kind-alignment item");
    };
    let beyond = answers.beyond();
    let names_read = lookup.miss_names_read(|name| entries::build_index(name, facts).is_some());
    if names_read == 0 {
        log::info!(target: "Nvn",
            "NVN release {marker}: the lookup miss-path scan read {names_read} names; using recorded names",
        );
    }
    let procedures = lookup
        .own_procedures(image)
        .filter_map(|(name, offset, size)| {
            Some(Procedure {
                index: entries::build_index(name, facts)?,
                offset,
                size,
            })
        })
        .collect();
    let bound = BoundRelease {
        family,
        device_information,
        beyond,
        kind_alignment: u64::from(kind_alignment),
        answered: (0..names::COUNT)
            .map(|index| {
                let name = entries::name(index);
                entries::entry_in_build(index, facts)
                    && (lookup.answers(name) || family.miss_names.contains(&name))
            })
            .collect(),
        sdk,
        pool_flags_reported,
        build: facts,
        nvrm_mem: build::NVRM_MEM
            .iter()
            .find(|&&(build, _)| build == marker)
            .map(|&(_, layout)| layout),
        marker,
    };
    Ok((bound, procedures))
}

#[cold]
fn missing_device_information(item: u32, answer: Answer) -> jinnxd_gpu::HostDriverError {
    let what = match answer {
        Answer::Computed => {
            format!("the unrecorded computed value of device-information item {item}")
        }
        Answer::Unread { offset, word } => format!(
            "device-information item {item}, unread at instruction {word:#010x} at module offset {offset:#x}"
        ),
        Answer::Constant(_) => unreachable!("a constant device-information answer has a value"),
    };
    crate::unsupported::unsupported(DEVICE_GET_INTEGER, what)
}
#[cfg(test)]
#[path = "../tests/common/nvn_driver.rs"]
mod nvn_driver;

#[cfg(test)]
mod tests {
    use super::*;
    use nvn_driver::{Driver, Item};

    const TEXT: usize = 0;
    const READ_ONLY: usize = 0x1000;
    const DATA: usize = 0x2000;
    const END: usize = 0x3000;
    const NAMES: &[&str] = &[
        "BufferGetAddress",
        "CommandBufferBarrier",
        "DeviceFinalize",
        "DeviceGetInteger",
        "DeviceGetProcAddress",
        "DeviceInitialize",
        "MemoryPoolGetFlags",
        "QueueFinish",
        "QueueInitialize",
        "SyncWait",
        "TextureGetWidth",
        "WindowAcquireTexture",
    ];

    /// A release fixture's API version, constants and computed items.
    fn items_for(major: u16, minor: u16, computed: &[(u32, u32)], count: u32) -> Vec<Item> {
        (0..count)
            .map(|item| match item {
                0 => Item::Constant(major),
                1 => Item::Constant(minor),
                _ if computed.iter().any(|&(entry, _)| entry == item) => Item::Computed,
                _ => Item::Constant(item as u16 + 100),
            })
            .collect()
    }

    /// The 53-series fixture's API version, constants and computed items.
    fn items(minor: u16) -> Vec<Item> {
        items_for(53, minor, family::FAMILIES[0].computed, 98)
    }

    /// A module holding a driver with `marker` and `items`.
    fn module(marker: &str, items: &[Item]) -> ModuleImage {
        let mut memory = vec![0; END];
        memory[4..8].copy_from_slice(&8u32.to_le_bytes());
        memory[8..12].copy_from_slice(b"MOD0");
        memory[12..16].copy_from_slice(&((DATA - 8) as u32).to_le_bytes());
        let text = format!("SDK MW+Nintendo+NintendoSDK_NVN-{marker}\0");
        memory[READ_ONLY..READ_ONLY + text.len()].copy_from_slice(text.as_bytes());
        let mut dynamic = nvn_driver::write(
            &mut memory,
            &Driver {
                code: TEXT + 0x100,
                read_only: READ_ONLY + 0x100,
                data: DATA + 0x400,
                names: NAMES,
                miss_names: &[
                    "nvnSyncGetNvRmSyncNVX",
                    "nvnSyncInitializeFromNvRmSyncNVX",
                    "nvnCommandBufferDrawArrays",
                ],
                items,
                texture_extent: nvn_driver::INITIALIZE_BYTES,
            },
        );
        // An empty symbol table, which ends where the string table starts.
        let symbols = READ_ONLY + 0x800;
        dynamic.extend([(6, symbols as u64), (5, symbols as u64), (10, 1), (0, 0)]);
        for (index, (tag, value)) in dynamic.into_iter().enumerate() {
            let at = DATA + 16 * index;
            memory[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            memory[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        let range = |start: usize, end: usize| start as u64..end as u64;
        ModuleImage::new(memory, [range(TEXT, READ_ONLY), range(READ_ONLY, DATA)])
            .expect("the module has a dynamic section")
    }
    fn index(name: &str) -> usize {
        entries::index(name).unwrap()
    }

    #[test]
    fn a_recorded_release_answers_from_its_code_and_records() {
        use build::WindowConnection::{Driver, Sdk};
        for (marker, minor, connection) in [
            ("4_4_1-Release", 105, Sdk),
            ("4_5_0-Release", 105, Sdk),
            ("5_4_150-Release", 209, Driver),
            ("5_4_151-Release", 209, Driver),
            ("8_2_0-Release", 312, Driver),
        ] {
            check_recorded_release(marker, minor, connection);
        }
    }

    fn check_recorded_release(marker: &str, minor: u16, connection: build::WindowConnection) {
        let bound = read(&module(marker, &items(minor))).unwrap().0;
        assert_eq!(bound.build.marker, marker);
        let build::SdkFacts::Binder(window) = bound.sdk else {
            panic!("the release uses a Binder window");
        };
        assert_eq!(window.window_connection, connection);
        assert_eq!(bound.query_device_information(0).unwrap(), 53);
        assert_eq!(bound.query_device_information(1).unwrap(), u32::from(minor));
        assert_eq!(bound.query_device_information(2).unwrap(), 102);
        assert_eq!(bound.query_device_information(23).unwrap(), 2, "recorded");
        assert_eq!(bound.query_device_information(97).unwrap(), 197);
        assert_eq!(
            bound.query_device_information(98).unwrap(),
            0,
            "past the table"
        );
        assert_eq!(bound.query_device_information(u32::MAX).unwrap(), 0);
        assert_eq!(
            bound.pool_flags_reported,
            nvn_driver::POOL_FLAGS_MASK,
            "read"
        );
        assert!(bound.answers(index("nvnQueueFinish")));
        assert!(
            bound.answers(index("nvnBufferGetAddress")),
            "the pool's first name"
        );
        assert!(
            bound.answers(index("nvnTextureGetNvRmSurfaceNVX")),
            "the recorded name survives a partial miss-path read"
        );
        assert!(bound.answers(index("nvnCommandBufferDrawArrays")));
        assert!(!bound.answers(index("nvnCommandBufferDrawElements")));
        assert!(!bound.answers(index("nvnQueueBuilderSetQueuePriority")));
        assert!(!bound.answers(index("nvnCommandBufferBindImagesDeferred")));
        assert!(bound.answers(index("nvnSyncGetNvRmSyncNVX")));
        assert!(bound.answers(index("nvnSyncInitializeFromNvRmSyncNVX")));
    }

    #[test]
    fn an_unlisted_build_uses_the_family_reference() {
        let mut items = items(312);
        items[2] = Item::Computed;
        items[3] = Item::Unreadable;
        let bound = read(&module("8_3_0-Release", &items)).unwrap().0;
        for item in [2, 3] {
            let error = bound.query_device_information(item).unwrap_err();
            assert!(
                error
                    .downcast_ref::<jinnxd_gpu::HostDriverUnsupported>()
                    .is_some()
            );
        }
        assert!(std::ptr::eq(bound.build, bound.family.reference));
        assert_eq!(bound.sdk, bound.family.reference_sdk.sdk);
        assert_eq!(bound.query_device_information(23).unwrap(), 2);
        assert_eq!(bound.pool_flags_reported, nvn_driver::POOL_FLAGS_MASK);
    }
}
