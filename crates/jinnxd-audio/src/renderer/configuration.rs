//! Packed guest configuration. Counts remain unsigned until their actual consumers.

/// The console whose renderer server a guest's renderer requests reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererPlatform {
    Switch,
    Switch2,
}

/// The revision word's low three bytes, which hold its marker.
const REVISION_MARKER_MASK: u32 = 0x00ff_ffff;
/// "REV": the Switch library marker, which the Switch 2 server also accepts.
const SWITCH_REVISION_MARKER: u32 = 0x0056_4552;
/// "REv": the Switch 2 library marker.
const SWITCH2_REVISION_MARKER: u32 = 0x0076_4552;
/// The highest revision number the Switch server opens, and the Switch 2
/// server with the Switch marker.
const SWITCH_LATEST_REVISION: i32 = 15;
/// The highest revision number the Switch 2 server opens with the Switch 2
/// marker. Newer SDKs send 16, which the reference implementations accept
/// with this marker only; it adds no renderer feature they know of.
const SWITCH2_MARKER_LATEST_REVISION: i32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RendererConfiguration {
    pub sample_rate: u32,
    pub sample_count: u32,
    pub mix_buffer_count: u32,
    pub sub_mix_count: u32,
    pub voice_count: u32,
    pub sink_count: u32,
    pub effect_count: u32,
    pub performance_frame_count: u32,
    pub voice_drop_enabled: bool,
    pub rendering_device: u8,
    pub execution_mode: u8,
    pub splitter_count: u32,
    pub splitter_destination_count: u32,
    pub external_context_size: u32,
    pub revision: i32,
}

impl RendererConfiguration {
    pub const WIRE_SIZE: usize = 0x34;
    pub const BASE_REVISION: i32 = 0x3056_4552;

    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::WIRE_SIZE)?;
        let word = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        Some(Self {
            sample_rate: word(0),
            sample_count: word(4),
            mix_buffer_count: word(8),
            sub_mix_count: word(12),
            voice_count: word(16),
            sink_count: word(20),
            effect_count: word(24),
            performance_frame_count: word(28),
            voice_drop_enabled: bytes[32] != 0,
            rendering_device: bytes[34],
            execution_mode: bytes[35],
            splitter_count: word(36),
            splitter_destination_count: word(40),
            external_context_size: word(44),
            revision: word(48) as i32,
        })
    }

    /// The revision number encoded in the revision word. Validation checks
    /// only the upper bound, with no magic check.
    pub fn revision_number(&self) -> i32 {
        self.revision.wrapping_sub(Self::BASE_REVISION) >> 24
    }

    /// Whether the Switch server opens this revision number: at most 15. It
    /// checks no marker.
    pub fn valid_revision(&self) -> bool {
        self.revision_number() <= SWITCH_LATEST_REVISION
    }

    /// Whether a renderer server for `platform` opens this revision.
    ///
    /// The Switch 2 server requires the "REV" marker in the low three bytes
    /// with a revision number from 1 to 15, or the "REv" marker with one
    /// from 1 to 16. Both markers number revisions alike, so feature checks
    /// compare the number only.
    pub fn valid_revision_for(&self, platform: RendererPlatform) -> bool {
        match platform {
            RendererPlatform::Switch => self.valid_revision(),
            RendererPlatform::Switch2 => {
                let latest = match self.revision as u32 & REVISION_MARKER_MASK {
                    SWITCH_REVISION_MARKER => SWITCH_LATEST_REVISION,
                    SWITCH2_REVISION_MARKER => SWITCH2_MARKER_LATEST_REVISION,
                    _ => return false,
                };
                (1..=latest).contains(&self.revision_number())
            }
        }
    }

    pub fn supports_revision(&self, minimum: i32) -> bool {
        self.revision_number() >= minimum
    }

    /// The work buffer size the guest must provide. The element sizes match the
    /// recorded runs; the renderer's own state does not depend on them.
    pub fn work_buffer_size(&self) -> u64 {
        let align =
            |value: u64, alignment: u64| value.wrapping_add(alignment - 1) & !(alignment - 1);
        let mut size = 0u64;
        let mut add = |count: u64, element: u64, alignment: u64| {
            size = align(size, alignment).wrapping_add(count.wrapping_mul(element));
        };
        let channels = self.mix_buffer_count.wrapping_add(6);
        let mixes = self.sub_mix_count.wrapping_add(1);
        add(u64::from(self.sample_count.wrapping_mul(channels)), 4, 16);
        add(
            u64::from(
                240u32
                    .wrapping_mul(channels)
                    .wrapping_mul(self.sink_count.wrapping_add(self.sub_mix_count)),
            ),
            4,
            16,
        );
        add(align(u64::from(self.mix_buffer_count), 64), 4, 64);
        add(u64::from(self.voice_count), 536, 16);
        add(u64::from(self.voice_count), 4, 16);
        add(u64::from(self.voice_count), 208, 16);
        add(u64::from(self.voice_count), 216, 16);
        add(u64::from(mixes), 0x940, 16);
        add(u64::from(self.effect_count.wrapping_mul(mixes)), 4, 16);
        add(u64::from(mixes), 4, 16);
        if self.supports_revision(2) {
            let nodes = mixes as i32;
            let edges = nodes.wrapping_mul(nodes).wrapping_add(63) & !63;
            let graph = nodes
                .wrapping_mul(nodes)
                .wrapping_mul(4)
                .wrapping_add(nodes.wrapping_mul(12))
                .wrapping_add(edges.wrapping_mul(3));
            let graph = graph.wrapping_add(15) & !15;
            // The signed graph size is sign-extended to 64 bits before it is added.
            size = size.wrapping_add(graph as u64);
        }
        let mut add = |count: u64, element: u64, alignment: u64| {
            size = align(size, alignment).wrapping_add(count.wrapping_mul(element));
        };
        add(
            u64::from(
                self.effect_count
                    .wrapping_add(self.voice_count.wrapping_mul(4)),
            ),
            0x20,
            16,
        );
        if self.supports_revision(2) {
            add(u64::from(self.splitter_count), 0x20, 16);
            add(
                u64::from(self.splitter_destination_count),
                if self.supports_revision(12) {
                    0x128
                } else {
                    0xe0
                },
                16,
            );
            if self.supports_revision(5) {
                add(u64::from(self.splitter_destination_count), 4, 16);
            }
        }
        if self.supports_revision(12)
            && self.splitter_count > 0
            && self.splitter_destination_count > 0
        {
            add(
                u64::from(self.splitter_destination_count.wrapping_mul(4)),
                0x20,
                16,
            );
        }
        add(u64::from(self.voice_count), 216, 16);
        if self.performance_frame_count > 0 {
            let entries = self
                .voice_count
                .wrapping_add(self.effect_count)
                .wrapping_add(self.sub_mix_count)
                .wrapping_add(self.sink_count)
                .wrapping_add(1) as i32;
            let (entry_size, header_size) = if self.supports_revision(5) {
                (24i32, 48i32)
            } else {
                (16, 24)
            };
            let frame = entries
                .wrapping_mul(entry_size)
                .wrapping_add(100 * entry_size)
                .wrapping_add(header_size) as u64;
            let performance = frame
                .wrapping_mul(u64::from(self.performance_frame_count.wrapping_add(1)))
                .wrapping_add(12);
            size = size.wrapping_add(align(performance, 256));
        }
        align(size, 4096)
    }
}
