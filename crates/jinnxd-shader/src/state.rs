use super::{BindingPolicy, CaptureError, DiscoveryInput, GraphicsHeader, ResourceCapture, Stage};

/// Guest encoding selected by the issuing GPU engine and retained by caches.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderIsa {
    Maxwell,
    Ampere,
}

/// The constant bank holding the guest compiler's jump tables, which a
/// [`DiscoveryInput`] captures for indirect branch discovery: bank 1 for
/// every stage of either instruction set.
pub const COMPILER_CONSTANT_BANK: u32 = 1;

/// Marks a packed [`GraphicsState::viewport_swizzle`] as present, so that a
/// swizzle whose components all encode to zero, `[+X, +X, +X, +X]`, stays
/// distinct from the identity, which packs to zero.
const VIEWPORT_SWIZZLE_PRESENT: u32 = 1 << 12;

/// Packs a clip-space position swizzle `[x, y, z, w]`, each component a
/// hardware viewport swizzle `0 = +X .. 7 = -W`, into the
/// [`GraphicsState::viewport_swizzle`] key: zero for the identity
/// `[+X, +Y, +Z, +W]`, otherwise three bits per component from bit 0 with
/// [`VIEWPORT_SWIZZLE_PRESENT`] set.
pub fn pack_viewport_swizzle(components: [u32; 4]) -> u32 {
    const IDENTITY: [u32; 4] = [0, 2, 4, 6];
    if components == IDENTITY {
        return 0;
    }
    let [x, y, z, w] = components.map(|component| component & 7);
    VIEWPORT_SWIZZLE_PRESENT | x | (y << 3) | (z << 6) | (w << 9)
}

impl ShaderIsa {
    /// The 64-bit words of a graphics stage's shader program header, which
    /// the stage's code follows: 80 bytes for Maxwell and 128 bytes for
    /// Ampere. The last 48 bytes of Ampere's header hold the per-vertex and
    /// extended fragment input maps, which translation does not read.
    pub fn graphics_header_words(self) -> usize {
        match self {
            Self::Maxwell => GRAPHICS_HEADER_WORDS,
            Self::Ampere => AMPERE_HEADER_WORDS,
        }
    }
    /// Whether the code of a compute program, `code` from its first
    /// instruction through the last it reaches
    /// ([`crate::spirv::ShaderMetadata::source_code_bytes`]), contains a
    /// tensor-core matrix multiply-add (`HMMA`). Maxwell has none.
    pub fn has_matrix_multiply_add(self, code: &[u8]) -> bool {
        match self {
            Self::Maxwell => false,
            Self::Ampere => crate::ampere::has_matrix_multiply_add(code),
        }
    }
}

/// The 64-bit words of the version 4 (Ampere) program header, 128 bytes.
const AMPERE_HEADER_WORDS: usize = 16;

/// Host values the Vulkan translation and its capability fallbacks query. Every
/// field comes from the selected device; no accessor defaults are inferred.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostCapabilities {
    pub gather_bias_precision: u32,
    pub reduced_precision: bool,
    pub front_facing_bug: bool,
    pub vector_indexing_bug: bool,
    pub storage_buffer_offset_alignment: u32,
    pub subgroup_size: u32,
    /// Compute stages can be created with full subgroups of the guest warp's
    /// 32 invocations, whatever `subgroup_size` reports.
    pub compute_warp_subgroups: bool,
    /// Single- to half-precision conversions round to nearest even and keep
    /// half subnormals under the `RoundingModeRTE` and `DenormPreserve`
    /// execution modes, declared for 16- and 64-bit floats, and
    /// `RoundingModeRTE` also for 32-bit floats where
    /// `shared_rounding_mode` holds.
    pub exact_half_conversion: bool,
    /// Set only with `exact_half_conversion`, on a device whose rounding mode
    /// applies to every float width: the exact half conversions then declare
    /// `RoundingModeRTE` for 32-bit floats too, the rounding every translated
    /// program assumes.
    #[serde(default)]
    pub shared_rounding_mode: bool,
    /// Matrix multiply-adds (`HMMA`) add pairs of products to their
    /// single-precision sums with the mixed-precision dot product
    /// `OpFDot2MixAcc32VALVE`, which the device enabled; without it, with
    /// one fused multiply-add per product. Either way each block of eight
    /// products is added in an order of the host's and the sum is rounded to
    /// half precision after every block.
    pub mixed_dot_product: bool,
    /// The bytes of workgroup memory a compute workgroup may declare.
    pub max_compute_shared_memory: u32,
    pub bgra_formats: bool,
    pub fragment_shader_interlock: bool,
    pub fragment_shader_ordering_intel: bool,
    pub geometry_shaders: bool,
    pub geometry_shader_passthrough: bool,
    pub image_load_formatted: bool,
    pub layer_vertex_tessellation: bool,
    pub non_constant_texture_offset: bool,
    pub scaled_vertex_formats: bool,
    pub separate_samplers: bool,
    pub shader_ballot: bool,
    pub quad_control: bool,
    pub quad_divergent_implicit_lod: bool,
    /// Color outputs to UNORM targets are rounded as the console's render
    /// output rounds them; false where the host rounds the same way or
    /// speed was chosen over this accuracy.
    pub unorm_output_rounding: bool,
    /// The sample coordinates the host's texture unit already reads as zero
    /// when NaN, as the console's does.
    pub nan_coordinates: NanCoordinates,
    pub shader_float64: bool,
    pub shader_non_uniform_indexing: bool,
    pub snorm_buffer_texture_formats: bool,
    pub texture_gather_offsets: bool,
    pub texture_gather_offset_range: [i32; 2],
    pub texture_shadow_lod: bool,
    pub transform_feedback: bool,
    pub viewport_index_vertex_tessellation: bool,
    pub viewport_mask: bool,
    pub depth_clip_control: bool,
    pub vertex_store_and_atomics: bool,
    /// Programs can reach guest global memory through host device
    /// addresses: the device has `bufferDeviceAddress`, `shaderInt64` and
    /// host memory import. Ampere accesses that no storage buffer binds then
    /// translate their addresses at run time instead of failing.
    pub device_addresses: bool,
    /// The task and mesh shader limits; `None` without task and mesh
    /// shaders.
    pub mesh: Option<crate::MeshLimits>,
    /// The device allows fragment shaders to read `ShadingRateKHR`.
    #[serde(default)]
    pub fragment_shading_rate: bool,
    /// Single-precision denormals can be flushed to zero independently of 16-
    /// and 64-bit float denorm modes (`DenormFlushToZero` for 32-bit floats).
    #[serde(default)]
    pub float32_denorm_flush: bool,
    /// Single-precision denormals can be preserved independently of 16- and
    /// 64-bit float denorm modes (`DenormPreserve` for 32-bit floats).
    #[serde(default)]
    pub float32_denorm_preserve: bool,
    /// Single-precision signed zero, infinity and NaN are preserved
    /// (`SignedZeroInfNanPreserve` for 32-bit floats).
    #[serde(default)]
    pub float32_signed_zero_inf_nan_preserve: bool,
    /// Every supported stage supports `GroupNonUniformVote` and `GroupNonUniformBallot`
    /// (`OpGroupNonUniformAll` and `OpGroupNonUniformBroadcastFirst`), enabling subgroup-uniform
    /// page-table walks in device-address translations.
    #[serde(default)]
    pub subgroup_uniform_address: bool,
    /// Subgroup operations can combine clusters of invocations
    /// (`GroupNonUniformClustered`), which keeps each 32-lane warp of a
    /// wider host subgroup separate in a reduction.
    #[serde(default)]
    pub subgroup_clustered: bool,
    /// The address translations of reads and of writes are declared `DontInline`, so the host's
    /// compiler keeps them out of their callers.
    #[serde(default)]
    pub dont_inline_address_translations: bool,
    /// Compute programs whose results can depend on warp lanes declare linear derivative groups
    /// (`spirv/lane_order.rs` says why).
    #[serde(default)]
    pub linear_compute_lanes: bool,
    /// A ballot of a condition that all active lanes share can also have the bits of inactive
    /// lanes, so guest ballots and votes take conditions that depend on the lane
    /// (`Emitter::in_active_lanes`). Left out where it is false, so the translation keys of
    /// other hosts do not contain it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ballots_include_inactive_lanes: bool,
    /// Stages read every word of their blocks from the stage block
    /// ([`crate::blocks::BlockWord`]), none from the copies in the pushed block. Left out where
    /// it is false, so the translation keys of other hosts do not contain it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub words_from_stage_blocks: bool,
}

/// Which NaN sample and gather coordinates a host's texture unit reads as
/// zero, as the console's texture unit does. The translation replaces NaN
/// with zero in the others, which costs a comparison and a selection per
/// coordinate.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NanCoordinates {
    /// No coordinate is known to be read as zero.
    Unknown,
    /// Every coordinate except a cube map direction.
    ExceptCube,
    /// Every coordinate.
    Zero,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputTopology {
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
}
impl InputTopology {
    pub fn vertex_count(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::LinesAdjacency => 4,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 6,
        }
    }
    pub fn vertex_count_without_adjacency(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines | Self::LinesAdjacency => 2,
            Self::Triangles | Self::TrianglesAdjacency => 3,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TessellationPatch {
    Isolines,
    Triangles,
    Quads,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TessellationSpacing {
    Equal,
    FractionalEven,
    FractionalOdd,
}

/// How the tessellator divides a patch and what it makes of the parts, which the tessellation
/// evaluation stage declares. The serialized names are those of saved captures.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tessellation {
    #[serde(rename = "tessellation_patch")]
    pub patch: TessellationPatch,
    #[serde(rename = "tessellation_spacing")]
    pub spacing: TessellationSpacing,
    /// Triangles wind counterclockwise with the origin of the patch coordinates at the upper
    /// left. The name in saved captures says the opposite: `true` there also means
    /// counterclockwise.
    #[serde(rename = "tessellation_clockwise")]
    pub counter_clockwise: bool,
    /// The tessellator makes a point of each vertex instead of joining them.
    #[serde(rename = "tessellation_point_mode", default)]
    pub point_mode: bool,
}
impl Default for Tessellation {
    /// The parameters of a program that sets none.
    fn default() -> Self {
        Self {
            patch: TessellationPatch::Triangles,
            spacing: TessellationSpacing::Equal,
            counter_clockwise: false,
            point_mode: false,
        }
    }
}
impl Tessellation {
    /// The parameters in a `SET_TESSELLATION_PARAMETERS` word: the patch in bits 0-1, the
    /// spacing in bits 4-5, and in bits 8-9 the output, which is points, lines, clockwise
    /// triangles or counterclockwise triangles.
    pub fn from_register(word: u32) -> Self {
        let output = word >> 8 & 3;
        Self {
            patch: match word & 3 {
                0 => TessellationPatch::Isolines,
                1 => TessellationPatch::Triangles,
                _ => TessellationPatch::Quads,
            },
            spacing: match word >> 4 & 3 {
                1 => TessellationSpacing::FractionalOdd,
                2 => TessellationSpacing::FractionalEven,
                _ => TessellationSpacing::Equal,
            },
            counter_clockwise: output & 1 != 0,
            point_mode: output == 0,
        }
    }

    /// The primitives that reach the stage after the evaluation stage.
    pub fn output_topology(self) -> InputTopology {
        match self.patch {
            _ if self.point_mode => InputTopology::Points,
            TessellationPatch::Isolines => InputTopology::Lines,
            TessellationPatch::Triangles | TessellationPatch::Quads => InputTopology::Triangles,
        }
    }
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlphaTest {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsState {
    pub early_z_force: bool,
    pub topology: InputTopology,
    #[serde(flatten)]
    pub tessellation: Tessellation,
    pub alpha_to_coverage: bool,
    pub alpha_to_coverage_dither: bool,
    pub viewport_transform_disabled: bool,
    pub depth_mode: bool,
    pub program_point_size: bool,
    /// IEEE-754 bits preserve specialization identity, including NaNs.
    pub point_size_bits: u32,
    pub alpha_test: AlphaTest,
    pub alpha_test_reference_bits: u32,
    /// Per-location vertex attribute type: the scalar kind in bits 0-2, bit 3 for an
    /// attribute fetched as 32-bit words with its component count minus one in bits
    /// 4-5, and packed-format flags in bits 6-7.
    pub attribute_types: [u8; 32],
    pub constant_buffer_draw_parameters: bool,
    /// Stages that read CB0 words 400/401 read them from the indirect record through a host binding.
    #[serde(default)]
    pub indirect_draw_parameters: bool,
    pub fragment_output_types: [u8; 8],
    pub dual_source_blend: bool,
    pub y_negate: bool,
    pub origin_upper_left: bool,
    pub halve_primitive_id: bool,
    /// The clip-space position swizzle from [`pack_viewport_swizzle`].
    pub viewport_swizzle: u32,
    /// The mesh methods when `SET_MESH_CONTROL` is enabled.
    pub mesh: Option<crate::MeshState>,
}
impl GraphicsState {
    /// Whether `stage` starts by writing the point size of the state: the vertex stage, and a
    /// tessellation evaluation stage that makes points, which the vertex stage's size does not
    /// reach.
    pub(crate) fn sets_point_size(&self, stage: Stage) -> bool {
        match stage {
            Stage::Vertex => true,
            Stage::TessellationEvaluation => self.tessellation.point_mode,
            _ => false,
        }
    }
    /// Whether the pipeline applies alpha to coverage after the fragment stage.
    pub(crate) fn host_alpha_to_coverage(&self) -> bool {
        host_alpha_to_coverage(self.alpha_to_coverage, self.alpha_to_coverage_dither)
    }
}

/// Whether the pipeline applies alpha to coverage after the fragment stage, given the guest's
/// alpha to coverage and dither switches. The alpha to coverage dither is part of the fragment
/// stage instead (`spirv::graphics::returns`), so the pipeline applies only undithered
/// alpha to coverage.
pub fn host_alpha_to_coverage(enabled: bool, dither: bool) -> bool {
    enabled && !dither
}

/// Graphics state a successfully translated stage group depends on. Each stage
/// ignores the fields its translation is known not to read; every other field
/// is compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsDependencies {
    topology: bool,
    draw_parameters: bool,
    draw_parameter_words: bool,
    read_vertex_attributes: u32,
    frag_coord: bool,
    primitive_id: bool,
    depth_clip_emulation: bool,
    /// The fragment stage declares early fragment tests itself, which the pipeline's
    /// alpha to coverage would make observable.
    early_fragment_tests: bool,
}
impl GraphicsDependencies {
    pub fn from_compiled(compiled: &impl super::spirv::CompiledShaderMetadata) -> Self {
        // A geometry stage, guest or generated for layer output, declares its
        // input topology.
        let mut topology = compiled.stage_metadata(Stage::Geometry).is_some();
        let mut draw_parameters = false;
        let mut draw_parameter_words = false;
        let mut primitive_id = false;
        let mut depth_clip_emulation = false;
        for stage in Stage::ALL {
            if let Some(metadata) = compiled.stage_metadata(stage) {
                topology |= metadata.uses_topology_constant;
                draw_parameters |= metadata.uses_draw_parameters;
                primitive_id |= metadata.uses_primitive_id;
                depth_clip_emulation |= metadata.uses_depth_clip_emulation;
                if stage != Stage::Fragment {
                    draw_parameter_words |= metadata.reads_draw_parameter_words;
                }
            }
        }
        let read_vertex_attributes = compiled
            .stage_metadata(Stage::Vertex)
            .map_or(u32::MAX, |metadata| metadata.read_vertex_attributes);
        let fragment = compiled.stage_metadata(Stage::Fragment);
        let frag_coord = fragment.is_some_and(|metadata| metadata.uses_frag_coord);
        let early_fragment_tests = fragment.is_some_and(|metadata| metadata.early_fragment_tests);
        Self {
            topology,
            draw_parameters,
            draw_parameter_words,
            read_vertex_attributes,
            frag_coord,
            primitive_id,
            depth_clip_emulation,
            early_fragment_tests,
        }
    }
    /// Whether the stage with `header`, translated with `captured`, also
    /// serves `current`, comparing only fields the stage's translation reads.
    pub fn matches(
        self,
        header: &GraphicsHeader,
        captured: &GraphicsState,
        current: &GraphicsState,
    ) -> bool {
        let stage = header.stage;
        if (stage == Stage::Fragment && self.frag_coord && captured.y_negate != current.y_negate)
            || (self.primitive_id && captured.halve_primitive_id != current.halve_primitive_id)
            || captured.mesh != current.mesh
        {
            return false;
        }
        if stage == Stage::Fragment {
            let writes_alpha_channel = header.fragment_output_map & 8 != 0;
            let captured_test = alpha_test_mode(writes_alpha_channel, captured.alpha_test);
            let current_test = alpha_test_mode(writes_alpha_channel, current.alpha_test);
            if captured.early_z_force != current.early_z_force
                || (writes_alpha_channel
                    && (captured.alpha_to_coverage && captured.alpha_to_coverage_dither)
                        != (current.alpha_to_coverage && current.alpha_to_coverage_dither))
                || (self.early_fragment_tests
                    && captured.host_alpha_to_coverage() != current.host_alpha_to_coverage())
                || captured_test != current_test
                || alpha_test_reference_bits(
                    writes_alpha_channel,
                    captured_test,
                    captured.alpha_test_reference_bits,
                ) != alpha_test_reference_bits(
                    writes_alpha_channel,
                    current_test,
                    current.alpha_test_reference_bits,
                )
                || (header.writes_color_target(1)
                    && captured.dual_source_blend != current.dual_source_blend)
                || captured.origin_upper_left != current.origin_upper_left
                || (0..captured.fragment_output_types.len()).any(|target| {
                    header.writes_color_target(target)
                        && captured.fragment_output_types[target]
                            != current.fragment_output_types[target]
                })
            {
                return false;
            }
        } else if captured.viewport_transform_disabled != current.viewport_transform_disabled
            || (self.depth_clip_emulation && captured.depth_mode != current.depth_mode)
            || (!captured.viewport_transform_disabled
                && captured.viewport_swizzle != current.viewport_swizzle)
            || (self.topology && captured.topology != current.topology)
        {
            return false;
        }
        if stage == Stage::Vertex
            && (read_attribute_types_differ(
                self.read_vertex_attributes,
                &captured.attribute_types,
                &current.attribute_types,
            ) || (self.draw_parameters
                && captured.constant_buffer_draw_parameters
                    != current.constant_buffer_draw_parameters))
        {
            return false;
        }
        if stage == Stage::TessellationEvaluation && captured.tessellation != current.tessellation {
            return false;
        }
        if captured.sets_point_size(stage) && captured.point_size_bits != current.point_size_bits {
            return false;
        }
        !self.draw_parameter_words
            || stage == Stage::Fragment
            || captured.indirect_draw_parameters == current.indirect_draw_parameters
    }
    /// The graphics fields read by this stage group, with unread fields canonicalized.
    /// Equal keys are exactly the states accepted by `matches` for the same header.
    pub fn variant_key(self, header: &GraphicsHeader, state: &GraphicsState) -> GraphicsState {
        let stage = header.stage;
        let mut key = state.clone();
        if stage != Stage::Fragment || !self.frag_coord {
            key.y_negate = false;
        }
        if !self.primitive_id {
            key.halve_primitive_id = false;
        }
        if stage == Stage::Fragment {
            let writes_alpha_channel = header.fragment_output_map & 8 != 0;
            // Dithering depends on the conjunction and color target 0's alpha channel; the
            // pipeline's alpha to coverage matters only to early fragment tests.
            let dithered =
                writes_alpha_channel && key.alpha_to_coverage && key.alpha_to_coverage_dither;
            let host = self.early_fragment_tests && key.host_alpha_to_coverage();
            key.alpha_to_coverage = dithered || host;
            key.alpha_to_coverage_dither = dithered;
            key.alpha_test = alpha_test_mode(writes_alpha_channel, key.alpha_test);
            key.alpha_test_reference_bits = alpha_test_reference_bits(
                writes_alpha_channel,
                key.alpha_test,
                key.alpha_test_reference_bits,
            );
            if !header.writes_color_target(1) {
                key.dual_source_blend = false;
            }
            // Only stages before the fragment stage transform positions or read topology.
            key.viewport_transform_disabled = false;
            key.depth_mode = false;
            key.viewport_swizzle = 0;
            key.topology = InputTopology::Points;
            // Only written color targets are declared as outputs.
            for (target, ty) in key.fragment_output_types.iter_mut().enumerate() {
                if !header.writes_color_target(target) {
                    *ty = 0;
                }
            }
        } else {
            // Only the fragment stage reads its return, color-output and execution-mode fields.
            key.early_z_force = false;
            key.alpha_to_coverage = false;
            key.alpha_to_coverage_dither = false;
            key.alpha_test = AlphaTest::Always;
            key.alpha_test_reference_bits = 0;
            key.fragment_output_types = [0; 8];
            key.dual_source_blend = false;
            key.origin_upper_left = false;
            if !self.depth_clip_emulation {
                key.depth_mode = false;
            }
            if key.viewport_transform_disabled {
                key.viewport_swizzle = 0;
            }
        }
        if stage != Stage::Vertex {
            // Vertex inputs and draw parameters are vertex-stage values.
            key.attribute_types = [0; 32];
            key.constant_buffer_draw_parameters = false;
        } else {
            for (index, ty) in key.attribute_types.iter_mut().enumerate() {
                if self.read_vertex_attributes & (1 << index) == 0 {
                    *ty = 0;
                }
            }
        }
        if stage != Stage::TessellationEvaluation {
            // Only the tessellation evaluation stage declares these tessellation modes.
            key.tessellation = Tessellation::default();
        }
        if !state.sets_point_size(stage) {
            key.point_size_bits = 0;
        }
        if !self.topology {
            // Topology is specialized only when a translated stage declares or reads it.
            key.topology = InputTopology::Points;
        }
        if !self.draw_parameters {
            // Draw parameters affect translation only when a stage reads their binding.
            key.constant_buffer_draw_parameters = false;
        }
        if !self.draw_parameter_words || stage == Stage::Fragment {
            // Non-fragment readers of draw-parameter words select the indirect record binding.
            key.indirect_draw_parameters = false;
        }
        // No translation reads this flag; the stage that sets PointSize takes point_size_bits.
        key.program_point_size = false;
        key
    }
    pub fn matches_parameters(self, captured: &StageParameters, current: &StageParameters) -> bool {
        match (captured, current) {
            (StageParameters::Compute(a), StageParameters::Compute(b)) => a == b,
            (
                StageParameters::Graphics {
                    header: a,
                    state: sa,
                },
                StageParameters::Graphics {
                    header: b,
                    state: sb,
                },
            ) => a == b && self.matches(a, sa, sb),
            _ => false,
        }
    }
}

fn alpha_test_mode(writes_alpha_channel: bool, test: AlphaTest) -> AlphaTest {
    if writes_alpha_channel || test == AlphaTest::Never {
        test
    } else {
        AlphaTest::Always
    }
}

/// Whether two vertex input type tables differ at a location the stage reads.
fn read_attribute_types_differ(read: u32, captured: &[u8; 32], current: &[u8; 32]) -> bool {
    if captured == current {
        return false;
    }
    let mut locations = read;
    while locations != 0 {
        let location = locations.trailing_zeros() as usize;
        if captured[location] != current[location] {
            return true;
        }
        locations &= locations - 1;
    }
    false
}

fn alpha_test_reference_bits(
    writes_alpha_channel: bool,
    test: AlphaTest,
    reference_bits: u32,
) -> u32 {
    if writes_alpha_channel && !matches!(test, AlphaTest::Always | AlphaTest::Never) {
        reference_bits
    } else {
        0
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeState {
    pub local_size: [u32; 3],
    pub local_memory_bytes: u32,
    pub shared_memory_bytes: u32,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StageParameters {
    Compute(ComputeState),
    Graphics {
        header: Box<GraphicsHeader>,
        state: Box<GraphicsState>,
    },
}

/// The 64-bit words of a graphics stage's shader program header.
pub const GRAPHICS_HEADER_WORDS: usize = 10;
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct StageCapture {
    isa: ShaderIsa,
    raw_graphics_header: Option<[u64; GRAPHICS_HEADER_WORDS]>,
    discovery: DiscoveryInput,
    parameters: StageParameters,
    resources: ResourceCapture,
}
impl StageCapture {
    pub fn isa(&self) -> ShaderIsa {
        self.isa
    }

    pub(super) fn recorded_failure(
        mut self,
        discovery: DiscoveryInput,
        failed_textures: &std::collections::BTreeMap<super::TextureKey, super::CaptureError>,
        failed_lengths: &std::collections::BTreeSet<u32>,
        pools: [bool; 2],
        constant_buffer_use: bool,
        incomplete: bool,
    ) -> Self {
        self.discovery = discovery;
        self.resources = self.resources.recorded_failure_journal(
            failed_textures,
            failed_lengths,
            pools,
            constant_buffer_use,
            incomplete,
        );
        self
    }
    pub(super) fn recorded_queries(
        &self,
        code: std::sync::Arc<[u64]>,
        cb1: &std::collections::BTreeMap<u32, u32>,
        textures: &std::collections::BTreeMap<super::TextureKey, super::TextureState>,
        comparisons: &std::collections::BTreeMap<super::TextureKey, super::TextureComparison>,
        lengths: &std::collections::BTreeMap<u32, u32>,
        fixed: &super::FixedQueries,
    ) -> Self {
        Self {
            isa: self.isa,
            raw_graphics_header: self.raw_graphics_header,
            discovery: self.discovery.recorded(code, cb1),
            parameters: self.parameters.clone(),
            resources: self
                .resources
                .recorded_queries(textures, comparisons, lengths, fixed),
        }
    }
    pub fn with_resources(mut self, resources: ResourceCapture) -> Self {
        self.discovery = self.discovery.recoverable(resources.has_guest_snapshot());
        self.resources = resources.with_stage(self.stage());
        self
    }
    /// The guest's local size is kept as captured, including a zero dimension:
    /// translation rejects it, and the compiler fails such a program at
    /// admission, so its dispatch is skipped.
    pub fn compute(
        isa: ShaderIsa,
        words: &[u64],
        cb1: &[u8],
        state: ComputeState,
        resources: ResourceCapture,
    ) -> Result<Self, CaptureError> {
        Ok(Self {
            isa,
            raw_graphics_header: None,
            discovery: DiscoveryInput::capture(words, cb1, Stage::Compute)
                .recoverable(resources.has_guest_snapshot()),
            parameters: StageParameters::Compute(state),
            resources: resources.with_stage(Stage::Compute),
        })
    }
    /// Words hold the instruction set's shader program header followed by
    /// code. The capture keeps the header's first 80 bytes, the part
    /// translation reads, as its raw header.
    pub fn graphics(
        isa: ShaderIsa,
        words: &[u64],
        cb1: &[u8],
        state: GraphicsState,
        resources: ResourceCapture,
    ) -> Result<Self, CaptureError> {
        let header = GraphicsHeader::parse(isa, words)?;
        Self::graphics_with_header(isa, words, cb1, state, header, resources)
    }
    /// A task or mesh program, whose header names the vertex or tessellation
    /// type of the bank it is bound to. A mesh program takes the header that
    /// names its per-primitive outputs.
    pub fn mesh(
        isa: ShaderIsa,
        words: &[u64],
        cb1: &[u8],
        state: GraphicsState,
        stage: crate::MeshStage,
        resources: ResourceCapture,
    ) -> Result<Self, CaptureError> {
        let mut header = GraphicsHeader::parse(isa, words)?;
        header.stage = stage.stage();
        if let crate::MeshStage::Mesh { primitive_header } = stage {
            header.primitive_header = primitive_header;
        }
        Self::graphics_with_header(isa, words, cb1, state, header, resources)
    }
    fn graphics_with_header(
        isa: ShaderIsa,
        words: &[u64],
        cb1: &[u8],
        state: GraphicsState,
        header: GraphicsHeader,
        resources: ResourceCapture,
    ) -> Result<Self, CaptureError> {
        let stage = header.stage;
        let code = &words[isa.graphics_header_words()..];
        Ok(Self {
            isa,
            raw_graphics_header: Some(words[..GRAPHICS_HEADER_WORDS].try_into().unwrap()),
            discovery: DiscoveryInput::capture(code, cb1, header.stage)
                .recoverable(resources.has_guest_snapshot()),
            parameters: StageParameters::Graphics {
                header: Box::new(header),
                state: Box::new(state),
            },
            resources: resources.with_stage(stage),
        })
    }
    pub fn stage(&self) -> Stage {
        match &self.parameters {
            StageParameters::Compute(_) => Stage::Compute,
            StageParameters::Graphics { header, .. } => header.stage,
        }
    }
    pub fn raw_graphics_header(&self) -> Option<&[u64; GRAPHICS_HEADER_WORDS]> {
        self.raw_graphics_header.as_ref()
    }
    pub fn discovery(&self) -> &DiscoveryInput {
        &self.discovery
    }
    pub fn parameters(&self) -> &StageParameters {
        &self.parameters
    }
    pub fn resources(&self) -> &ResourceCapture {
        &self.resources
    }
}

/// Complete immutable ownership boundary for compilation workers. Graphics
/// stages are ordered vertex through fragment; vertex A precedes vertex B.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CompilationInput {
    stages: Box<[StageCapture]>,
    vertex_a: Option<Box<StageCapture>>,
    host: HostCapabilities,
    bindings: BindingPolicy,
    options: CompileOptions,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompileOptions {
    pub analyze_vertex_inputs: bool,
    /// Texture accesses select their texture and sampler from the whole texture and sampler
    /// pools by their handle, read on the GPU; bound handles are read from this constant
    /// buffer slot. Without it, translation resolves each handle's texture.
    pub pool_handles: Option<u8>,
    /// How the program reaches its constant banks, storage buffers and support bytes.
    #[serde(default)]
    pub buffers: crate::blocks::BufferForm,
    /// How address accesses reach memory.
    #[serde(default)]
    pub address_translation: AddressTranslation,
    /// How a mesh pipeline runs its task program.
    #[serde(default, skip_serializing_if = "TaskStage::is_native")]
    pub task_stage: TaskStage,
}
/// How a mesh pipeline runs its task program (the host driver's `graphics.task_stage`).
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub enum TaskStage {
    /// In the host's task stage, which launches the mesh workgroups with the payload.
    #[default]
    Native,
    /// As a compute program: each task workgroup stores its payload and its mesh launch record
    /// in memory, and the mesh program draws without a task stage and loads the payload of its
    /// draw index (`crate::blocks::TASK_PAYLOADS_ENTRY`).
    Compute,
}
impl TaskStage {
    fn is_native(&self) -> bool {
        *self == Self::Native
    }
}
/// How a program translates the guest GPU address of a global access that no storage buffer
/// binds (`crate::device_address`).
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub enum AddressTranslation {
    /// Through the GPU and copy tables, with each invocation's read cache: the emulated
    /// renderer's form.
    #[default]
    Tables,
    /// Through the segment table to the sparse buffers the GPU address space is bound in: the
    /// host driver's form.
    Segments,
}
fn ordinal(stage: Stage) -> u8 {
    match stage {
        Stage::Compute => 0,
        Stage::Vertex => 1,
        Stage::TessellationControl => 2,
        Stage::TessellationEvaluation => 3,
        Stage::Geometry => 4,
        Stage::Fragment => 5,
        // A mesh pipeline's task and mesh programs run before its fragment
        // stage, in place of the vertex through geometry stages.
        Stage::Task => 1,
        Stage::Mesh => 2,
    }
}
/// Compact dependencies of a successful translation, without guest code,
/// uniform snapshots, generated modules or worker query journals. Code identity
/// must be established separately before this footprint selects a record.
#[derive(Debug)]
pub struct SuccessfulSpecialization {
    host: HostCapabilities,
    bindings: BindingPolicy,
    options: CompileOptions,
    graphics: GraphicsDependencies,
    stages: Box<[StageSpecialization]>,
    vertex_a: Option<StageSpecialization>,
}
#[derive(Debug)]
struct StageSpecialization {
    isa: ShaderIsa,
    parameters: StageParameters,
    cb1: Vec<(u32, Option<u32>)>,
    resources: ResourceCapture,
    textures: Box<[super::TextureDescriptor]>,
    images: Box<[super::TextureDescriptor]>,
}
impl StageSpecialization {
    fn new(stage: &StageCapture, metadata: &super::spirv::ShaderMetadata) -> Self {
        Self {
            isa: stage.isa,
            parameters: stage.parameters.clone(),
            cb1: stage
                .discovery
                .specialization_cb1(&metadata.source_cb1_words),
            resources: stage.resources.specialization_only(metadata),
            textures: metadata.textures.clone().into_boxed_slice(),
            images: metadata.images.clone().into_boxed_slice(),
        }
    }
    fn matches(&self, current: &StageCapture, graphics: GraphicsDependencies) -> bool {
        self.isa == current.isa
            && graphics.matches_parameters(&self.parameters, &current.parameters)
            && current.discovery.matches_cb1_values(&self.cb1)
            && self.resources.matches_specialization(
                &current.resources,
                &self.textures,
                &self.images,
            )
    }
}
impl SuccessfulSpecialization {
    pub fn matches(&self, current: &CompilationInput) -> bool {
        self.host == current.host
            && self.bindings == current.bindings
            && self.options == current.options
            && self.stages.len() == current.stages.len()
            && self
                .stages
                .iter()
                .zip(current.stages.iter())
                .all(|(old, new)| old.matches(new, self.graphics))
            && match (&self.vertex_a, &current.vertex_a) {
                (None, None) => true,
                (Some(old), Some(new)) => old.matches(new, self.graphics),
                _ => false,
            }
    }
}
impl CompilationInput {
    pub fn successful_specialization(
        &self,
        compiled: &impl super::spirv::CompiledShaderMetadata,
    ) -> Option<SuccessfulSpecialization> {
        let stages = self
            .stages
            .iter()
            .map(|stage| {
                compiled
                    .stage_metadata(stage.stage())
                    .map(|metadata| StageSpecialization::new(stage, metadata))
            })
            .collect::<Option<Vec<_>>>()?
            .into_boxed_slice();
        let vertex_a = match &self.vertex_a {
            Some(stage) => Some(StageSpecialization::new(
                stage,
                compiled.stage_metadata(Stage::Vertex)?,
            )),
            None => None,
        };
        Some(SuccessfulSpecialization {
            host: self.host,
            bindings: self.bindings,
            options: self.options,
            graphics: GraphicsDependencies::from_compiled(compiled),
            stages,
            vertex_a,
        })
    }
    /// Complete verification after the compact index has selected a successful
    /// candidate. Hashes only filter candidates; the stored code is checked here.
    pub fn matches_successful(
        &self,
        other: &Self,
        specialization: &SuccessfulSpecialization,
    ) -> bool {
        specialization.matches(other)
            && self
                .stages
                .iter()
                .zip(other.stages.iter())
                .all(|(old, new)| {
                    old.isa == new.isa
                        && old.raw_graphics_header == new.raw_graphics_header
                        && old.discovery.matches_canonical(&new.discovery)
                })
            && match (&self.vertex_a, &other.vertex_a) {
                (None, None) => true,
                (Some(old), Some(new)) => {
                    old.isa == new.isa
                        && old.raw_graphics_header == new.raw_graphics_header
                        && old.discovery.matches_canonical(&new.discovery)
                }
                _ => false,
            }
    }
    pub fn specialization_only(
        &self,
        compiled: &impl super::spirv::CompiledShaderMetadata,
    ) -> Self {
        let mut result = self.clone();
        for stage in &mut result.stages {
            if let Some(metadata) = compiled.stage_metadata(stage.stage()) {
                stage.discovery = stage.discovery.clone().dense_specialization_only(
                    metadata.source_code_bytes,
                    &metadata.source_cb1_words,
                );
                stage.resources = stage.resources.specialization_only(metadata);
                // A static prewarm program is translated again with integer
                // types at its integer-only vertex inputs; record the types
                // that translation used.
                if stage.resources.is_static_prewarm()
                    && let StageParameters::Graphics { state, .. } = &mut stage.parameters
                    && let Some(usage) = metadata.vertex_inputs
                {
                    usage.apply_to_attribute_types(&mut state.attribute_types);
                }
            }
        }
        if let Some(stage) = &mut result.vertex_a
            && let Some(metadata) = compiled.stage_metadata(Stage::Vertex)
        {
            stage.discovery = stage.discovery.clone().dense_specialization_only(
                metadata.vertex_a_code_bytes,
                &metadata.source_cb1_words,
            );
            stage.resources = stage.resources.specialization_only(metadata);
        }
        result
    }
    /// Enable resource reads on a private worker capture, before translation.
    pub fn with_resource_query_journals(mut self) -> Self {
        for stage in self
            .stages
            .iter_mut()
            .chain(self.vertex_a.iter_mut().map(|s| s.as_mut()))
        {
            stage.resources = stage.resources.clone().with_query_journal();
        }
        self
    }
    /// Cache probes are speculative; only the selected translation owns reads.
    pub fn reset_resource_query_journals(&self) {
        for stage in self
            .stages
            .iter()
            .chain(self.vertex_a.iter().map(|s| s.as_ref()))
        {
            stage.resources.reset_query_journal();
        }
    }
    /// A cached translation supplies its resource specialization through metadata.
    pub fn record_cached_resource_queries(
        &self,
        compiled: &impl super::spirv::CompiledShaderMetadata,
    ) {
        self.reset_resource_query_journals();
        for stage in self
            .stages
            .iter()
            .chain(self.vertex_a.iter().map(|s| s.as_ref()))
        {
            if let Some(metadata) = compiled.stage_metadata(stage.stage()) {
                stage.resources.record_specialization_queries(metadata);
            }
        }
    }
    /// Final discovery reads and resource values consulted by the failed worker.
    /// Failed lookups stay part of the identity until the resource is repaired.
    pub fn failure_identity(&self, discovered: &Self) -> Option<Self> {
        if self.stages.len() != discovered.stages.len()
            || self.vertex_a.is_some() != discovered.vertex_a.is_some()
        {
            return None;
        }
        let mut result = self.clone();
        let stages = result
            .stages
            .iter_mut()
            .zip(discovered.stages.iter())
            .chain(
                result
                    .vertex_a
                    .iter_mut()
                    .zip(discovered.vertex_a.iter())
                    .map(|(stage, source)| (stage.as_mut(), source.as_ref())),
            );
        for (stage, source) in stages {
            if stage.isa != source.isa || stage.stage() != source.stage() {
                return None;
            }
            stage.discovery = match stage.isa {
                ShaderIsa::Ampere => stage.discovery.clone().all_reads(),
                ShaderIsa::Maxwell => match crate::maxwell::discover(source.discovery()) {
                    Ok(program) => stage
                        .discovery
                        .clone()
                        .specialization_only(program.code_size, &program.cb1_offsets),
                    Err(_) => stage.discovery.clone().all_reads(),
                },
            };
            stage.resources = stage.resources.failure_identity()?;
        }
        Some(result)
    }
    /// Admission checks consume stage parameters before reading guest code or CB1.
    pub fn admission_failure_identity(&self) -> Option<Self> {
        let mut result = self.clone();
        for stage in result
            .stages
            .iter_mut()
            .chain(result.vertex_a.iter_mut().map(|s| s.as_mut()))
        {
            stage.discovery = stage.discovery.clone().specialization_only(0, &[]);
            stage.resources = stage.resources.failure_identity()?;
        }
        Some(result)
    }
    pub fn matches_canonical(&self, other: &Self) -> bool {
        if self.host != other.host
            || self.bindings != other.bindings
            || self.options != other.options
            || self.stages.len() != other.stages.len()
        {
            return false;
        }
        if self.stages.iter().zip(&other.stages).any(|(a, b)| {
            a.isa != b.isa
                || a.parameters != b.parameters
                || !a.discovery.matches_canonical(&b.discovery)
                || !a.resources.matches_canonical(&b.resources)
        }) {
            return false;
        }
        match (&self.vertex_a, &other.vertex_a) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.isa == b.isa
                    && a.parameters == b.parameters
                    && a.discovery.matches_canonical(&b.discovery)
                    && a.resources.matches_canonical(&b.resources)
            }
            _ => false,
        }
    }
    pub fn with_integer_vertex_inputs(mut self, usage: super::spirv::VertexInputUsage) -> Self {
        for stage in self.stages.iter_mut() {
            if let StageParameters::Graphics { state, .. } = &mut stage.parameters {
                usage.apply_to_attribute_types(&mut state.attribute_types);
            }
        }
        self
    }
    pub fn with_unaligned_storage_buffers(mut self, unaligned: bool) -> Self {
        for stage in self
            .stages
            .iter_mut()
            .chain(self.vertex_a.iter_mut().map(|s| s.as_mut()))
        {
            stage.resources = stage
                .resources
                .clone()
                .with_unaligned_storage_buffers(unaligned);
        }
        self
    }
    /// Changes the storage buffer alignment that a stored capture's stages were translated for.
    /// A stage whose translation did not read it keeps none.
    pub fn with_read_storage_buffer_alignment(mut self, unaligned: bool) -> Self {
        for stage in self
            .stages
            .iter_mut()
            .chain(self.vertex_a.as_deref_mut())
            .filter(|stage| stage.resources.read_unaligned_storage_buffers().is_some())
        {
            stage.resources = stage
                .resources
                .clone()
                .with_unaligned_storage_buffers(unaligned);
        }
        self
    }
    pub(super) fn with_recorded_stages(
        &self,
        stages: Vec<StageCapture>,
        vertex_a: Option<StageCapture>,
    ) -> Self {
        Self {
            stages: stages.into_boxed_slice(),
            vertex_a: vertex_a.map(Box::new),
            host: self.host,
            bindings: self.bindings,
            options: self.options,
        }
    }
    pub fn compute(
        stage: StageCapture,
        host: HostCapabilities,
        bindings: BindingPolicy,
        options: CompileOptions,
    ) -> Result<Self, CaptureError> {
        if stage.stage() != Stage::Compute {
            return Err(CaptureError::InvalidStageGroup);
        }
        Ok(Self {
            stages: vec![stage].into_boxed_slice(),
            vertex_a: None,
            host,
            bindings,
            options,
        })
    }
    pub fn graphics(
        stages: Vec<StageCapture>,
        vertex_a: Option<StageCapture>,
        host: HostCapabilities,
        bindings: BindingPolicy,
        options: CompileOptions,
    ) -> Result<Self, CaptureError> {
        if stages.is_empty()
            || stages.iter().any(|s| s.stage() == Stage::Compute)
            || stages
                .windows(2)
                .any(|s| s[0].isa != s[1].isa || ordinal(s[0].stage()) >= ordinal(s[1].stage()))
            || vertex_a.as_ref().is_some_and(|a| {
                a.isa != stages[0].isa
                    || a.stage() != Stage::Vertex
                    || stages[0].stage() != Stage::Vertex
            })
        {
            return Err(CaptureError::InvalidStageGroup);
        }
        Ok(Self {
            stages: stages.into_boxed_slice(),
            vertex_a: vertex_a.map(|mut stage| {
                stage.discovery = stage.discovery.vertex_a();
                Box::new(stage)
            }),
            host,
            bindings,
            options,
        })
    }
    /// Owned capture payload, including code, CB1 and resource specialization.
    pub fn input_bytes(&self) -> Option<usize> {
        self.stages
            .iter()
            .chain(self.vertex_a.iter().map(|s| s.as_ref()))
            .try_fold(size_of::<Self>(), |sum, stage| {
                let parameters = match &stage.parameters {
                    StageParameters::Compute(_) => 0,
                    StageParameters::Graphics { .. } => {
                        size_of::<GraphicsHeader>().checked_add(size_of::<GraphicsState>())?
                    }
                };
                sum.checked_add(size_of::<StageCapture>())?
                    .checked_add(parameters)?
                    .checked_add(stage.discovery.input_bytes()?)?
                    .checked_add(stage.resources.input_bytes()?)
            })
    }
    pub fn stages(&self) -> &[StageCapture] {
        &self.stages
    }
    pub fn vertex_a(&self) -> Option<&StageCapture> {
        self.vertex_a.as_deref()
    }
    /// The unaligned storage buffer flag the program was translated with,
    /// taken from a stage whose translation reads it; `None` when no stage
    /// declares storage buffers.
    pub fn unaligned_storage_buffers(&self) -> Option<bool> {
        self.stages
            .iter()
            .chain(self.vertex_a.as_deref())
            .find_map(|stage| stage.resources.read_unaligned_storage_buffers())
    }
    pub fn host(&self) -> &HostCapabilities {
        &self.host
    }
    /// Reuses captured guest inputs with the receiving compiler's capabilities and options.
    pub fn retarget(
        mut self,
        host: HostCapabilities,
        bindings: BindingPolicy,
        options: CompileOptions,
    ) -> Option<Self> {
        let vertex_formats = |caps: &HostCapabilities| {
            (
                caps.scaled_vertex_formats,
                caps.vertex_store_and_atomics,
                caps.geometry_shaders,
            )
        };
        // Captured vertex types depend on how the source device fetched the guest attributes.
        if vertex_formats(&self.host) != vertex_formats(&host)
            && (self.vertex_a.is_some()
                || self
                    .stages
                    .iter()
                    .any(|stage| stage.stage() == Stage::Vertex))
        {
            return None;
        }
        self.host = host;
        self.bindings = bindings;
        self.options = options;
        Some(self)
    }
    pub fn bindings(&self) -> BindingPolicy {
        self.bindings
    }
    pub fn options(&self) -> CompileOptions {
        self.options
    }
}

#[cfg(test)]
mod dependency_tests {
    use super::*;

    fn test_state() -> GraphicsState {
        GraphicsState {
            early_z_force: false,
            topology: InputTopology::Triangles,
            tessellation: Tessellation::default(),
            alpha_to_coverage: false,
            alpha_to_coverage_dither: false,
            viewport_transform_disabled: false,
            depth_mode: false,
            program_point_size: false,
            point_size_bits: 1f32.to_bits(),
            alpha_test: AlphaTest::Always,
            alpha_test_reference_bits: 0,
            attribute_types: [0; 32],
            constant_buffer_draw_parameters: false,
            indirect_draw_parameters: false,
            fragment_output_types: [0; 8],
            dual_source_blend: false,
            y_negate: false,
            origin_upper_left: true,
            halve_primitive_id: false,
            viewport_swizzle: 0,
            mesh: None,
        }
    }

    fn test_header(stage: Stage, fragment_output_map: u32) -> GraphicsHeader {
        GraphicsHeader {
            stage,
            geometry_passthrough: false,
            local_memory_bytes: 0,
            threads_per_input_primitive: 0,
            output_topology: 0,
            max_output_vertices: 0,
            interpolation: [[0; 4]; 32],
            fragment_output_map,
            fragment_sample_mask: false,
            fragment_depth: false,
            primitive_header: None,
        }
    }

    #[test]
    fn dependencies_and_variant_key_ignore_unread_state() {
        let dependencies = GraphicsDependencies {
            topology: false,
            draw_parameters: false,
            draw_parameter_words: false,
            read_vertex_attributes: 1 << 0,
            frag_coord: false,
            primitive_id: false,
            depth_clip_emulation: false,
            early_fragment_tests: false,
        };
        let vertex_header = test_header(Stage::Vertex, 0);
        let captured = test_state();
        let mut changed = test_state();
        changed.attribute_types[5] = 2;
        changed.attribute_types[24] = 1;
        changed.depth_mode = true;
        changed.viewport_transform_disabled = true;
        changed.viewport_swizzle = 0x123;
        changed.y_negate = true;
        changed.halve_primitive_id = true;
        // Every vertex stage reads the viewport transform switch, and the
        // swizzle while the transform is enabled.
        assert!(!dependencies.matches(&vertex_header, &captured, &changed));
        let mut transform_disabled = captured.clone();
        transform_disabled.viewport_transform_disabled = true;
        assert!(dependencies.matches(&vertex_header, &transform_disabled, &changed));
        assert_eq!(
            dependencies.variant_key(&vertex_header, &transform_disabled),
            dependencies.variant_key(&vertex_header, &changed)
        );

        changed.attribute_types[0] = 2;
        assert!(!dependencies.matches(&vertex_header, &transform_disabled, &changed));
        assert_ne!(
            dependencies.variant_key(&vertex_header, &transform_disabled),
            dependencies.variant_key(&vertex_header, &changed)
        );

        // A fragment stage writing neither target 0's alpha channel nor
        // target 1 reads no alpha test, coverage, blend or primitive state.
        let fragment_header = test_header(Stage::Fragment, 0x1);
        let mut fragment_state = test_state();
        fragment_state.y_negate = true;
        fragment_state.halve_primitive_id = true;
        fragment_state.dual_source_blend = true;
        fragment_state.alpha_to_coverage = true;
        fragment_state.alpha_to_coverage_dither = true;
        fragment_state.alpha_test = AlphaTest::Greater;
        fragment_state.alpha_test_reference_bits = 0x3f00_0000;
        assert!(dependencies.matches(&fragment_header, &captured, &fragment_state));
        assert_eq!(
            dependencies.variant_key(&fragment_header, &captured),
            dependencies.variant_key(&fragment_header, &fragment_state)
        );

        // An alpha test of Never discards whatever the alpha channel holds.
        fragment_state.alpha_test = AlphaTest::Never;
        assert!(!dependencies.matches(&fragment_header, &captured, &fragment_state));
        assert_ne!(
            dependencies.variant_key(&fragment_header, &captured),
            dependencies.variant_key(&fragment_header, &fragment_state)
        );
    }
}
