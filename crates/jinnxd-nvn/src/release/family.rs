//! API families: what a game's compiled code and offline-compiled shaders depend on, fixed by
//! the API version its driver answers. Bind takes the family that lists the version; a release
//! whose version no family lists is refused, naming the version.
//!
//! A family also lists driver builds with recorded texture storage layouts and requests, and
//! surface colour maps and size rules (`BuildFacts`). Bind reads layout extents from the driver's
//! own entries. An unlisted build uses the facts of the family's reference build for its API
//! version.
//!
//! Further API facts are written with the entries that use them; each module names them in its
//! doc:
//! - the builder, object and state-object field offsets, extents, enum and flag values and
//!   `SetDefaults` values in `texture`, `sampler`, `memory`, `queue`, `window`, `event` and
//!   `state`, read in the 8.2.0 driver, with the `SetDefaults` extents also checked in 7.3.2;
//! - the stage, binding and target counts in `draw`;
//! - `fields::MAX_EXTENT`, a host bound above every builder extent;
//! - the format indices in `formats`, read in the 7.3.2 and 8.2.0 drivers' format tables. The
//!   20.5.22 driver's format records equal 8.2.0's but for two words of formats 50 to 54, which
//!   the host does not read.
use super::{
    ApiVersion, build, console, fit,
    storage_class::{self, StorageClassRequest},
    surface::{ColorClassAlignment, SurfaceSize, SurfaceSizeOverflow},
};
use crate::{
    draw::{IMAGE_BINDINGS, TEXTURE_BINDINGS},
    names::NameSet,
    surface::{self, ColorFormats},
};
use std::ops::RangeInclusive;

/// Space for every shader stage, including task and mesh.
pub(crate) const STAGES: usize = 8;

/// The facts of one API family.
pub(crate) struct Family {
    /// The API versions whose drivers the facts were read in.
    pub(super) apis: &'static [ApiVersion],
    /// Recorded names answered outside the tables.
    pub(super) miss_names: &'static [&'static str],
    /// Whether this family uses the Switch 2 entry and object semantics.
    pub(crate) switch2: bool,
    pub(crate) control: &'static ShaderControl,
    pub(crate) gob: jinnxd_texture::GobArrangement,
    pub(crate) timestamp: console::TimestampClock,
    pub(crate) constants: DriverConstants,
    pub(crate) handles: HandleBuffer,
    pub(crate) encoding: HandleEncoding,
    pub(crate) gate: GateRule,
    /// The device-information items the family's drivers compute at run time, with the
    /// console's values (`console`).
    pub(super) computed: &'static [(u32, u32)],
    pub(super) builds: &'static [BuildFacts],
    /// The facts an unlisted build takes, unless `api_references` names its API version.
    pub(super) reference: &'static BuildFacts,
    /// The facts an unlisted build of each API version takes where they differ from
    /// `reference`'s: properties of the API version, read in a listed build of it.
    pub(super) api_references: &'static [(ApiVersion, &'static BuildFacts)],
    pub(super) reference_sdk: &'static build::Build,
}
impl Family {
    /// The facts an unlisted build of API version `api` takes.
    pub(super) fn reference_for(&self, api: ApiVersion) -> &'static BuildFacts {
        self.api_references
            .iter()
            .find_map(|&(version, facts)| (version == api).then_some(facts))
            .unwrap_or(self.reference)
    }
}

/// A driver build of the family whose build-linked facts were read.
pub(crate) struct BuildFacts {
    /// The text after the release marker's prefix.
    pub(super) marker: &'static str,
    /// The host entry names eligible for this build.
    pub(crate) name_set: NameSet,
    /// The getter's recorded mask, used only when bind cannot read this driver's getter.
    pub(super) pool_flags_reported: u32,
    /// A shader-control range that differs from the family default.
    pub(super) shader_control: Option<&'static ShaderControl>,
    /// Object extents recorded for this build when the reader cannot measure them.
    pub(super) object_extents: &'static [(&'static str, u64)],
    /// Whether the combined texture handle is zero for texture id zero.
    pub(crate) zero_texture_id_handle: bool,
    /// The `NvColorFormat` values `nvnTextureGetNvRmSurfaceNVX` writes.
    pub(crate) colors: ColorFormats,
    /// The build's storage-class request and the host's texture fields for its replies.
    pub(crate) texture_storage: TextureStorage,
    /// The block-linear size reported by `nvnTextureGetNvRmSurfaceNVX`.
    pub(crate) surface_size: SurfaceSize,
    /// The end of `NVNmemoryPoolBuilder` written by `SetDefaults` and `SetStorage`.
    pub(crate) memory_pool_builder_end: u32,
    /// The byte range bound at graphics constant-buffer slot 0, when recorded for the build.
    pub(crate) graphics_constant_buffer_size: Option<usize>,
}

/// The storage-class request and where the host keeps the resulting class and rounded size.
#[derive(Clone, Copy)]
pub(crate) struct TextureStorage {
    pub(crate) request: &'static StorageClassRequest,
    pub(crate) class_offset: u64,
    pub(crate) size_offset: u64,
}

impl TextureStorage {
    /// The width of the stored class: Ampere keeps the public value including its type.
    pub(crate) fn class_bytes(self) -> u64 {
        match self.request.kind {
            storage_class::StorageKinds::Maxwell => size_of::<u8>() as u64,
            storage_class::StorageKinds::Ampere => size_of::<u32>() as u64,
        }
    }

    /// The layout for builds whose texture initializer writes at least 0x80 bytes.
    const fn new(request: &'static StorageClassRequest) -> Self {
        Self {
            request,
            class_offset: 0x70,
            size_offset: 0x78,
        }
    }
}

/// Whether a release of the family must export `nvnPrivate0`, the word that gates the game's
/// own inline command code (`inline_gate`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateRule {
    /// The family's games carry gated inline code; a driver without the word is not bound.
    Required,
    /// Checked where the driver exports it.
    WhereExported,
}

/// The shader-control versions the family's driver accepts, and its field layout.
pub(crate) struct ShaderControl {
    pub(crate) stages: usize,
    pub(crate) major: u32,
    pub(crate) minors: RangeInclusive<u32>,
    pub(crate) layout: ControlLayout,
}

/// Where a control section keeps its fields. Ampere controls share one layout, which
/// `jinnxd_shader::nvn_control` decodes.
#[derive(Clone, Copy)]
pub(crate) enum ControlLayout {
    Maxwell(MaxwellControl),
    Ampere,
}

/// The offsets of a Maxwell control section's fields.
#[derive(Clone, Copy)]
pub(crate) struct MaxwellControl {
    pub(crate) constants_size: u64,
    /// The offsets of the constant data and of the code from the shader's data.
    pub(crate) constants_offset: u64,
    pub(crate) code_offset: u64,
    /// The stage, in `NVNshaderStage` order.
    pub(crate) stage: u64,
    pub(crate) local_size: u64,
    pub(crate) transform_feedback: TransformFeedbackControl,
}

/// The offsets of a Maxwell control section's transform feedback layout, for each of the four
/// buffers. Buffer `b`'s captured outputs are its `counts[b]` entries in the entry tables,
/// 128 entries per buffer; an entry names a generic output by its index plus 0x20 and captures
/// that many of its components from the first.
///
/// The console's driver copies two more fields with these when it installs a program: a byte
/// per entry, between the output and component tables, and a byte per buffer, beside the
/// strides and counts. The code that consumes them was not found, so what they select is not
/// known; the host captures only with layouts that leave them zero, and fails a draw that
/// captures with any other (`program::transform_feedback`).
#[derive(Clone, Copy)]
pub(crate) struct TransformFeedbackControl {
    /// The output byte of each entry.
    pub(crate) outputs: u64,
    /// The unidentified byte of each entry.
    pub(crate) unidentified_entry_bytes: u64,
    /// The component count byte of each entry.
    pub(crate) components: u64,
    /// The 16-bit stride of each buffer.
    pub(crate) strides: u64,
    /// The unidentified byte of each buffer.
    pub(crate) unidentified_buffer_bytes: u64,
    /// The entry count byte of each buffer.
    pub(crate) counts: u64,
}

impl ShaderControl {
    pub(crate) fn isa(&self) -> jinnxd_shader::ShaderIsa {
        match self.layout {
            ControlLayout::Maxwell(_) => jinnxd_shader::ShaderIsa::Maxwell,
            ControlLayout::Ampere => jinnxd_shader::ShaderIsa::Ampere,
        }
    }
}

pub(crate) use jinnxd_shader::nvn_control::BUFFER_DESCRIPTOR_BYTES;

/// Storage descriptors begin at `storage_base[stage]` in each stage's driver constant
/// buffer. The fixed compute bank also holds the group counts and an array of uniform
/// descriptors at `compute_uniform_base`.
#[derive(Clone, Copy)]
pub(crate) struct DriverConstants {
    /// Bytes of constants supplied by the host.
    pub(crate) bytes: usize,
    /// The hardware constant buffer slot of the buffer.
    pub(crate) slot: u16,
    pub(crate) storage_base: [u16; STAGES],
    pub(crate) compute_groups: usize,
    pub(crate) compute_uniform_base: usize,
    /// The draw's base vertex.
    pub(crate) draw_base_vertex: usize,
    /// The hardware constant buffer slot of uniform binding 0; binding `i` takes the slot `i`
    /// past it.
    pub(crate) first_uniform_slot: usize,
}

/// The hardware constant buffer slot, byte offsets and stride of the texture and sampler handles.
#[derive(Clone, Copy)]
pub(crate) struct HandleBuffer {
    pub(crate) slot: u16,
    first: u32,
    bytes: u32,
    separate_texture_first: u32,
    separate_sampler_first: u32,
}

/// The handle ranges used by texture, sampler and image binds.
#[derive(Clone, Copy)]
pub(crate) enum HandleBinding {
    Combined,
    SeparateTexture,
    SeparateSampler,
    Image,
}

pub(crate) use jinnxd_shader::nvn_control::{SEPARATE_SAMPLER_BINDINGS, SEPARATE_TEXTURE_BINDINGS};

impl HandleBuffer {
    /// The constant-buffer words reserved for this group of bindings.
    pub(crate) fn handle_words(self, binding: HandleBinding) -> std::ops::Range<usize> {
        let (first, count) = match binding {
            HandleBinding::Combined => (self.first, TEXTURE_BINDINGS),
            HandleBinding::SeparateTexture => {
                (self.separate_texture_first, SEPARATE_TEXTURE_BINDINGS)
            }
            HandleBinding::SeparateSampler => {
                (self.separate_sampler_first, SEPARATE_SAMPLER_BINDINGS)
            }
            HandleBinding::Image => (
                self.first + TEXTURE_BINDINGS as u32 * self.bytes,
                IMAGE_BINDINGS,
            ),
        };
        let first = first as usize / size_of::<u32>();
        first..first + count * self.stride_words()
    }

    /// The distance in words between the starts of consecutive handles.
    pub(crate) fn stride_words(self) -> usize {
        self.bytes as usize / size_of::<u32>()
    }
}

/// Texture and sampler indices in a handle returned by the device.
#[derive(Clone, Copy)]
pub(crate) struct HandleEncoding {
    pub(crate) texture_id_mask: u32,
    pub(crate) sampler_id_shift: u32,
    pub(crate) texture: TextureEncoding,
    pub(crate) separate_sampler: SeparateSamplerEncoding,
}

#[derive(Clone, Copy)]
pub(crate) enum TextureEncoding {
    /// The packed 32-bit indices are sign-extended, then bit 32 is set.
    Tagged,
    /// Both indices are sign-extended before packing.
    Wide,
}

/// Where the separate sampler handle's 32-bit sign extension falls relative to the shift.
#[derive(Clone, Copy)]
pub(crate) enum SeparateSamplerEncoding {
    /// The 8.2.0 handle getter keeps the shifted id through bit 51.
    SignExtendThenShift,
    /// The 3.5.1 handle getter truncates the shifted id to 32 bits.
    ShiftThenSignExtend,
}

/// The families whose facts are recorded.
pub(super) const FAMILIES: &[Family] = &[
    FAMILY_F, FAMILY_I, FAMILY_H, FAMILY_G, FAMILY_C, FAMILY_B, FAMILY_A, FAMILY_231,
];

/// The shader control section's version and fields, read in the 7.3.2 and 8.2.0 drivers; the
/// constant data, code and stage offsets are the same in 3.5.1, 8.2.0, 11.4.3, 15.3.1 and
/// 20.5.22. The transform feedback layout is at the same offsets for every minor the 11.4.0
/// driver accepts, 5 through 16: the nine control classes it builds for them read the layout
/// through shared accessors. The offsets match minor 14 and 16 controls of games' capturing
/// vertex programs against the buffer strides, output counts and output locations the console's
/// driver wrote to the GPU for them, as the emulated path logged.
const SHADER_CONTROL: ShaderControl = ShaderControl {
    stages: 6,
    major: 1,
    minors: 5..=15,
    layout: ControlLayout::Maxwell(MaxwellControl {
        constants_size: 0x6fc,
        constants_offset: 0x700,
        code_offset: 0x708,
        stage: 0x714,
        local_size: 0x748,
        transform_feedback: TransformFeedbackControl {
            outputs: 0xdc,
            unidentified_entry_bytes: 0x2dc,
            components: 0x4dc,
            strides: 0x6dc,
            unidentified_buffer_bytes: 0x6e4,
            counts: 0x6e8,
        },
    }),
};
/// G, H and I accept minor 16, whose added words are tessellation parameters
/// (`jinnxd_shader::nvn_control::TessellationFields`).
const SHADER_CONTROL_16: ShaderControl = ShaderControl {
    minors: 5..=16,
    ..SHADER_CONTROL
};
/// The 3.5.1 driver shares F's getters for every accepted minor, but rejects minor 15. Its getters
/// for bytes +0x830..+0x832 return 1 in minors 5 through 12; the host does not consume those bytes.
const SHADER_CONTROL_C: ShaderControl = ShaderControl {
    minors: 5..=14,
    ..SHADER_CONTROL
};
/// As the 8.2.0 and 20.5.22 drivers write the buffer; 7.3.2 emits the same words. On the
/// emulated path, where the game's own driver fills the buffer, Link's Awakening's dispatch had
/// its group counts at 0x200, uniform bindings 1, 7 and 9 at 0x220, 0x280 and 0x2a0, and storage
/// bindings 0 and 1 at 0x310 and 0x320.
const DRIVER_CONSTANTS: DriverConstants = DriverConstants {
    bytes: 0x800,
    slot: 0,
    storage_base: [0x110, 0x510, 0x410, 0x210, 0x310, 0x310, 0, 0],
    compute_groups: 0x200,
    compute_uniform_base: 0x210,
    draw_base_vertex: 0x640,
    first_uniform_slot: 3,
};
/// The graphics handle buffer slot and combined offset are read in 3.5.1, 7.3.2, 8.2.0 and
/// 11.4.3. The separate offsets are read in 8.2.0, 11.4.3, 13.3.9 and 20.5.22.
pub(crate) const HANDLE_BUFFER: HandleBuffer = HandleBuffer {
    slot: 2,
    first: 0x20,
    bytes: 8,
    separate_texture_first: 0x168,
    separate_sampler_first: 0x568,
};
/// Read in the 8.2.0 and 20.5.22 drivers' handle getters.
const HANDLE_ENCODING: HandleEncoding = HandleEncoding {
    texture_id_mask: 0xf_ffff,
    sampler_id_shift: 20,
    texture: TextureEncoding::Tagged,
    separate_sampler: SeparateSamplerEncoding::SignExtendThenShift,
};

/// API 53.209, 53.311 and 53.312 share the shader control and binding layouts.
const FAMILY_F: Family = Family {
    switch2: false,
    gob: jinnxd_texture::GobArrangement::Tegra,
    timestamp: console::TimestampClock::Gm20b,
    apis: &[
        build::BUILD_5_4_151.api,
        ApiVersion {
            major: 53,
            minor: 311,
        },
        ApiVersion {
            major: 53,
            minor: 312,
        },
    ],
    miss_names: &["nvnTextureGetNvRmSurfaceNVX"],
    control: &SHADER_CONTROL,
    constants: DRIVER_CONSTANTS,
    handles: HANDLE_BUFFER,
    encoding: HANDLE_ENCODING,
    // Whether 7.3.2 or 8.2.0 exports the word is not read; their games render through the
    // entries.
    gate: GateRule::WhereExported,
    computed: console::COMPUTED_ITEMS_53,
    builds: &[
        BUILD_5_4_151,
        BuildFacts {
            marker: build::BUILD_5_4_150.marker,
            ..BUILD_5_4_151
        },
        BuildFacts {
            marker: "7_3_2-Release",
            // Read in this release's `nvnMemoryPoolGetFlags`.
            pool_flags_reported: POOL_FLAGS_MASK_30_BITS,
            texture_storage: TextureStorage::new(&storage_class::REQUEST_7_3_2),
            ..BUILD_8_2_0
        },
        BUILD_8_2_0,
    ],
    reference: &BUILD_8_2_0,
    api_references: &[],
    reference_sdk: &build::BUILD_8_2_0,
};

/// API 55.15. Its games write commands inline while `nvnPrivate0` is set, so a driver without
/// the word is not bound.
const FAMILY_I: Family = Family {
    switch2: false,
    gob: jinnxd_texture::GobArrangement::Tegra,
    timestamp: console::TimestampClock::Gm20b,
    apis: &[ApiVersion {
        major: 55,
        minor: 15,
    }],
    miss_names: FAMILY_F.miss_names,
    control: &SHADER_CONTROL_16,
    constants: DRIVER_CONSTANTS,
    handles: HANDLE_BUFFER,
    encoding: HANDLE_ENCODING,
    gate: GateRule::Required,
    computed: console::COMPUTED_ITEMS_55,
    builds: &[
        BUILD_20_5_22,
        BuildFacts {
            marker: "15_3_1-Release",
            colors: &COLORS_15_3_1,
            ..BUILD_20_5_22
        },
    ],
    reference: &BUILD_20_5_22,
    api_references: &[],
    reference_sdk: &build::BUILD_20_5_22,
};

/// The Ampere driver reads the stage from a byte and packs task and mesh
/// storage descriptors after the graphics draw parameters.
const FAMILY_231: Family = Family {
    switch2: true,
    apis: &[
        build::BUILD_19_3_3.api,
        build::BUILD_20_5_15.api,
        build::BUILD_21_4_4.api,
        build::BUILD_22_2_8.api,
    ],
    miss_names: &[],
    control: &SHADER_CONTROL_231,
    gob: jinnxd_texture::GobArrangement::Turing,
    timestamp: console::TimestampClock::Ga10f,
    constants: DriverConstants {
        bytes: 0x900,
        storage_base: [0x110, 0x510, 0x410, 0x210, 0x310, 0x310, 0x670, 0x770],
        ..DRIVER_CONSTANTS
    },
    handles: HANDLE_BUFFER,
    encoding: HandleEncoding {
        texture: TextureEncoding::Wide,
        ..HANDLE_ENCODING
    },
    gate: GateRule::Required,
    computed: console::COMPUTED_ITEMS_231,
    builds: &[BUILD_19_3_3, BUILD_20_5_15, BUILD_21_4_4, BUILD_22_2_8],
    reference: &BUILD_19_3_3,
    api_references: &[
        (build::BUILD_20_5_15.api, &BUILD_20_5_15),
        (build::BUILD_21_4_4.api, &BUILD_21_4_4),
        (build::BUILD_22_2_8.api, &BUILD_22_2_8),
    ],
    reference_sdk: &build::BUILD_19_3_3,
};

const SHADER_CONTROL_231: ShaderControl = ShaderControl {
    stages: STAGES,
    major: 201,
    minors: 0..=11,
    layout: ControlLayout::Ampere,
};
const SHADER_CONTROL_231_30: ShaderControl = ShaderControl {
    minors: 0..=17,
    ..SHADER_CONTROL_231
};

const BUILD_19_3_3: BuildFacts = BuildFacts {
    marker: build::BUILD_19_3_3.marker,
    name_set: NameSet::Common,
    pool_flags_reported: 0x003f_ffff,
    shader_control: None,
    object_extents: &[],
    zero_texture_id_handle: false,
    texture_storage: TextureStorage::new(&storage_class::REQUEST_19_3_3),
    // This lookup has no NvRmSurface export.
    colors: &[],
    surface_size: SurfaceSize::TextureStorage,
    memory_pool_builder_end: crate::memory::BUILDER_END,
    graphics_constant_buffer_size: None,
};

const BUILD_20_5_15: BuildFacts = BuildFacts {
    marker: build::BUILD_20_5_15.marker,
    name_set: NameSet::Nvn22_2_8,
    pool_flags_reported: 0x001f_ffff,
    shader_control: Some(&SHADER_CONTROL_231_30),
    object_extents: fit::WINDOW_EXTENTS_20_5_15,
    zero_texture_id_handle: false,
    ..BUILD_19_3_3
};

const BUILD_21_4_4: BuildFacts = BuildFacts {
    marker: build::BUILD_21_4_4.marker,
    shader_control: BUILD_22_2_8.shader_control,
    ..BUILD_20_5_15
};

const BUILD_22_2_8: BuildFacts = BuildFacts {
    marker: build::BUILD_22_2_8.marker,
    name_set: NameSet::Nvn22_2_8,
    pool_flags_reported: 0x001f_ffff,
    shader_control: Some(&ShaderControl {
        minors: 0..=20,
        ..SHADER_CONTROL_231
    }),
    object_extents: fit::WINDOW_EXTENTS_22_2_8,
    zero_texture_id_handle: true,
    ..BUILD_19_3_3
};

const BUILD_8_2_0: BuildFacts = BuildFacts {
    marker: "8_2_0-Release",
    name_set: NameSet::Common,
    // Read in this release's `nvnMemoryPoolGetFlags`.
    pool_flags_reported: 0x0fff_ffff,
    shader_control: None,
    object_extents: &[],
    zero_texture_id_handle: false,
    colors: surface::COLORS_53,
    texture_storage: TextureStorage::new(&storage_class::REQUEST_8_2_0),
    surface_size: SurfaceSize::TextureStorage,
    memory_pool_builder_end: crate::memory::BUILDER_END,
    graphics_constant_buffer_size: None,
};
const STORAGE_20_5_22: TextureStorage = TextureStorage::new(&storage_class::REQUEST_20_5_22);

/// Surface pitch uses 8.2.0's rule; it was not read in 20.5.22.
const BUILD_20_5_22: BuildFacts = BuildFacts {
    marker: "20_5_22-Release",
    name_set: NameSet::Common,
    // Read in the 20.5.22 pool flag getter.
    pool_flags_reported: 0x01ff_ffff,
    shader_control: None,
    object_extents: &[],
    zero_texture_id_handle: false,
    colors: surface::COLORS_20_5_22,
    texture_storage: STORAGE_20_5_22,
    surface_size: SurfaceSize::TextureStorage,
    memory_pool_builder_end: crate::memory::BUILDER_END,
    graphics_constant_buffer_size: None,
};

/// API 55.8 and 55.12 share I's shader layouts and console values. The driver exports
/// `nvnPrivate0`, which the inspected game modules leave unreferenced.
const FAMILY_H: Family = Family {
    apis: &[build::BUILD_12_3_1.api, build::BUILD_13_3_9.api],
    gate: GateRule::WhereExported,
    builds: &[
        BUILD_13_3_9,
        BuildFacts {
            marker: build::BUILD_13_3_5.marker,
            ..BUILD_13_3_9
        },
        BuildFacts {
            marker: build::BUILD_12_3_1.marker,
            // The initializer writes 0x70 bytes. The host's compared contents end at +0x60.
            texture_storage: TextureStorage {
                class_offset: 0x60,
                size_offset: 0x68,
                ..STORAGE_20_5_22
            },
            ..BUILD_13_3_9
        },
    ],
    reference: &BUILD_13_3_9,
    api_references: &[],
    reference_sdk: &build::BUILD_13_3_9,
    ..FAMILY_I
};

/// The 13.3.9 and 13.3.5 drivers share the 11.4.3 colour map and 20.5.22's request and replies.
const BUILD_13_3_9: BuildFacts = BuildFacts {
    marker: build::BUILD_13_3_9.marker,
    colors: &COLORS_11_4_3,
    ..BUILD_20_5_22
};

/// The 15.3.1 surface colour map equals 20.5.22's except for format 0xd.
const COLORS_15_3_1: [(u32, u64); surface::COLORS_20_5_22.len()] =
    colors_from_reference(surface::COLORS_20_5_22, 0, &[(0xd, 0xf_1088_0710)]);

/// The reference map with `increment` added to each value and `overrides` replacing single entries.
const fn colors_from_reference<const N: usize>(
    reference: ColorFormats,
    increment: u64,
    overrides: &[(u32, u64)],
) -> [(u32, u64); N] {
    assert!(
        N == reference.len(),
        "the colour map must retain every reference entry"
    );
    let mut colors = [(0, 0); N];
    let mut index = 0;
    while index < N {
        let (format, value) = reference[index];
        colors[index] = (format, value + increment);
        index += 1;
    }
    let mut replacement = 0;
    while replacement < overrides.len() {
        let (format, value) = overrides[replacement];
        let mut matched = false;
        index = 0;
        while index < N {
            if colors[index].0 == format {
                colors[index].1 = value;
                matched = true;
            }
            index += 1;
        }
        assert!(matched, "a colour override must match a reference format");
        replacement += 1;
    }
    colors
}

/// G shares F's shader layouts and encoding, and accepts control minor 16.
const FAMILY_G: Family = Family {
    control: &SHADER_CONTROL_16,
    apis: &[
        ApiVersion {
            major: 53,
            minor: 313,
        },
        ApiVersion {
            major: 53,
            minor: 314,
        },
    ],
    // Uses 20.5.22's computed-item table, including item 98. Equality is inferred from
    // shared chip records; runtime values were not read in 11.4.3.
    computed: console::COMPUTED_ITEMS_55,
    builds: &[
        BUILD_11_4_3,
        BuildFacts {
            marker: "11_4_0-Release",
            ..BUILD_11_4_3
        },
        BuildFacts {
            marker: "10_4_1-Release",
            // Read in this release's pool flag getter.
            pool_flags_reported: 0x07ff_ffff,
            // The 10.4.1 surface colour map equals 8.2.0's at every index.
            colors: BUILD_8_2_0.colors,
            // The 20.5.22 request. This release's device init and storage getters were not
            // read, so the request is not checked against it.
            texture_storage: STORAGE_20_5_22,
            ..BUILD_11_4_3
        },
    ],
    reference: &BUILD_11_4_3,
    api_references: &[],
    reference_sdk: &build::BUILD_11_4_3,
    ..FAMILY_F
};

/// The 11.4.0 image equals 11.4.3 for every compared fact. Surface pitch uses 8.2.0's rule; it
/// was not read in 11.4.3.
const BUILD_11_4_3: BuildFacts = BuildFacts {
    marker: "11_4_3-Release",
    // Read in this release's pool flag getter.
    pool_flags_reported: 0x01ff_ffff,
    colors: &COLORS_11_4_3,
    ..BUILD_8_2_0
};

/// The 11.4.3 surface colour map differs from 8.2.0's only in bits 32..35: each nonzero
/// value increases by 1 << 32. Their meaning and gralloc's use of them are not read.
const COLOR_INCREMENT_11_4_3: u64 = 1 << 32;
const COLORS_11_4_3: [(u32, u64); surface::COLORS_53.len()] =
    colors_from_reference(surface::COLORS_53, COLOR_INCREMENT_11_4_3, &[]);

/// API 53.5 (1.6.0) and API 52.32 (0.12.14) share 53.13's separate-sampler encoding,
/// storage-class request and Binder window ownership, with minor bounds of 12 and 9.
const SHADER_CONTROL_B: ShaderControl = ShaderControl {
    minors: 5..=12,
    ..SHADER_CONTROL
};
const SHADER_CONTROL_A: ShaderControl = ShaderControl {
    minors: 5..=9,
    ..SHADER_CONTROL
};
const BUILD_1_6_0: BuildFacts = BuildFacts {
    marker: build::BUILD_1_6_0.marker,
    pool_flags_reported: u32::MAX,
    colors: &COLORS_5_4_151,
    memory_pool_builder_end: crate::memory::COMPACT_BUILDER_END,
    graphics_constant_buffer_size: Some(0x5f00),
    ..BUILD_3_5_1
};
/// The 0.12.14 `NvRmSurfaceComputeSize` aligns block-linear height to `8 << block_height` with
/// no 32-row color-class alignment.
const BUILD_0_12_14: BuildFacts = BuildFacts {
    marker: build::BUILD_0_12_14.marker,
    surface_size: SurfaceSize::PitchTimesHeight {
        color_alignment: None,
        overflow: SurfaceSizeOverflow::Wrap,
    },
    ..BUILD_1_6_0
};
const FAMILY_B: Family = Family {
    apis: &[build::BUILD_1_6_0.api],
    control: &SHADER_CONTROL_B,
    builds: &[BUILD_1_6_0],
    reference: &BUILD_1_6_0,
    api_references: &[],
    reference_sdk: &build::BUILD_1_6_0,
    ..FAMILY_C
};
const FAMILY_A: Family = Family {
    apis: &[build::BUILD_0_12_14.api],
    control: &SHADER_CONTROL_A,
    builds: &[BUILD_0_12_14],
    reference: &BUILD_0_12_14,
    api_references: &[],
    reference_sdk: &build::BUILD_0_12_14,
    ..FAMILY_C
};

/// API 53.13 and 53.105 use the same shader control and separate sampler encoding.
const FAMILY_C: Family = Family {
    apis: &[build::BUILD_3_5_1.api, build::BUILD_4_5_0.api],
    control: &SHADER_CONTROL_C,
    encoding: HandleEncoding {
        separate_sampler: SeparateSamplerEncoding::ShiftThenSignExtend,
        ..HANDLE_ENCODING
    },
    // The 3.5.1 literals and item 59 agree with F. Equality for items 23, 24, 43 and 55
    // is inferred from the shared NvRm query path; their reply values were not read.
    computed: console::COMPUTED_ITEMS_53,
    builds: &[
        BUILD_3_5_1,
        BUILD_4_5_0,
        BuildFacts {
            marker: build::BUILD_4_4_1.marker,
            ..BUILD_4_5_0
        },
    ],
    reference: &BUILD_3_5_1,
    api_references: &[],
    reference_sdk: &build::BUILD_3_5_1,
    ..FAMILY_F
};

/// The 3.5.1 `nvnTextureGetNvRmSurfaceNVX` switch shares F's colour map except for R8 and
/// RG8. Its block-linear size rounds the height before multiplying by pitch. Its storage-class
/// chooser gives the same kinds as 7.3.2 for every request it can form.
const BUILD_3_5_1: BuildFacts = BuildFacts {
    marker: "3_5_1-Release",
    name_set: NameSet::Common,
    // The 3.5.1 pool flag getter returns the stored word without a mask.
    pool_flags_reported: u32::MAX,
    shader_control: None,
    object_extents: &[],
    zero_texture_id_handle: false,
    texture_storage: TextureStorage::new(&storage_class::REQUEST_3_5_1),
    colors: &COLORS_3_5_1,
    surface_size: SurfaceSize::PitchTimesHeight {
        color_alignment: Some(ColorClassAlignment {
            classes: 0xa..=0xf,
            height: 32,
        }),
        overflow: SurfaceSizeOverflow::Wrap,
    },
    memory_pool_builder_end: crate::memory::BUILDER_END,
    graphics_constant_buffer_size: None,
};
const COLORS_3_5_1: [(u32, u64); surface::COLORS_53.len()] = colors_from_reference(
    surface::COLORS_53,
    0,
    &[(0x01, 0xa_0092_0408), (0x0d, 0xa_0084_4710)],
);

const POOL_FLAGS_MASK_30_BITS: u32 = 0x3fff_ffff;

const BUILD_4_5_0: BuildFacts = BuildFacts {
    marker: build::BUILD_4_5_0.marker,
    pool_flags_reported: POOL_FLAGS_MASK_30_BITS,
    graphics_constant_buffer_size: Some(0x5f00),
    ..BUILD_3_5_1
};

const BUILD_5_4_151: BuildFacts = BuildFacts {
    marker: build::BUILD_5_4_151.marker,
    colors: &COLORS_5_4_151,
    surface_size: SurfaceSize::PitchTimesHeight {
        color_alignment: Some(ColorClassAlignment {
            classes: 0xa..=0x10,
            height: 32,
        }),
        overflow: SurfaceSizeOverflow::Zero,
    },
    ..BUILD_4_5_0
};

const COLORS_5_4_151: [(u32, u64); surface::COLORS_53.len()] = colors_from_reference(
    surface::COLORS_53,
    0,
    &[(0x01, 0xa_0920_0408), (0x0d, 0xa_0844_0710)],
);
