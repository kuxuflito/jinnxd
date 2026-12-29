//! Storage-class requests: how a driver build asks for a texture's storage class, and what its
//! storage getters derive from the reply. A build-linked fact of its family
//! (`family::BuildFacts`).
use super::console;
use crate::texture::{
    LINEAR, LINEAR_ALIGNMENT, LINEAR_RENDER_TARGET, LINEAR_RENDER_TARGET_ALIGNMENT, PITCH_FLAGS,
};

/// The sample words a request carries, which select a reply column.
const SAMPLE_WORDS: usize = 6;
/// Format indices 0 through 160: 3.5.1's helper bound (read); the 7.3.2 and 20.5.22
/// tables have the same length (inferred from their records and table adjacency).
const FORMAT_COUNT: usize = 161;

/// The storage classes the chooser answers for a row of formats, by sample word, to a request
/// with the compressible flag clear and set; None where no reply is read.
#[derive(Clone, Copy)]
pub(crate) struct ClassRow {
    pub(crate) plain: [Option<u8>; SAMPLE_WORDS],
    pub(crate) compressible: [Option<u8>; SAMPLE_WORDS],
}

/// A texture flag that changes the chooser's reply: with `flag` set, a reply of `from` becomes
/// `to`, in the column of `sample_word` only, or in every column for None.
#[derive(Clone, Copy)]
pub(crate) struct FlagRule {
    pub(crate) flag: u32,
    pub(crate) sample_word: Option<u8>,
    pub(crate) from: u8,
    pub(crate) to: u8,
}

/// How a driver asks for a texture's storage class, and what its storage getters derive from
/// the reply: every fact the host's storage-class path reads. A compressible class's size and
/// alignment round to device-information item 58 in every family.
pub(crate) struct StorageClassRequest {
    pub(crate) kind: StorageKinds,
    /// Texture flags that select pitch storage. A texture with any of them, or a buffer texture,
    /// gets `pitch_class` without a request.
    pub(crate) pitch_flags: u32,
    pub(crate) pitch_class: u8,
    /// Whether the builder's storage-class getter returns `pitch_class` for pitch and buffer
    /// storage. False where it returns a device word whose value is not read.
    pub(crate) builder_pitch_class_read: bool,
    /// The texture flag that asks for a compressible class.
    pub(crate) compressible_flag: u32,
    /// Texture flags the request passes on whose replies are not read; a request with any of
    /// them faults.
    pub(crate) unread_flags: u32,
    pub(crate) flag_rules: &'static [FlagRule],
    /// The request's sample word for each sample count up to eight; None where the count's
    /// replies are not read, and a request with that count faults.
    pub(crate) sample_words: [Option<u8>; 9],
    /// The request's sample word for counts above eight; None when those replies are unread.
    pub(crate) sample_word_fallback: Option<u8>,
    /// Reply rows indexed by format; a missing row uses `unmapped`.
    pub(crate) rows: &'static [Option<&'static ClassRow>],
    /// The reply row for formats absent from `rows`, including indices beyond the table.
    pub(crate) unmapped: &'static ClassRow,
    /// Texture flags that select a storage alignment, with that alignment; the first flag the
    /// texture has applies.
    pub(crate) alignments: &'static [(u32, u64)],
    /// A buffer texture's storage alignment is its texel bytes, except for 12-byte texels,
    /// whose alignment is this.
    pub(crate) twelve_byte_buffer_alignment: u64,
}
/// The public storage class and the GPU kind carried by a page mapping.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StorageKinds {
    Maxwell,
    Ampere,
}
impl StorageKinds {
    pub(crate) fn plain(self, kind: u8) -> bool {
        match self {
            Self::Maxwell => matches!(kind, 0 | console::GENERIC_STORAGE_CLASS),
            Self::Ampere => kind == AMPERE_GENERIC,
        }
    }

    pub(crate) fn mapping_kind(self, class: u32) -> Option<u8> {
        match self {
            Self::Ampere if class == 0x100 => Some(AMPERE_GENERIC),
            Self::Ampere => u8::try_from(class & !0x300).ok(),
            Self::Maxwell => u8::try_from(class & !0x100).ok(),
        }
    }
}

impl StorageClassRequest {
    /// The class the chooser answers for `format` and `flags` in sample word `word`.
    pub(crate) fn reply(&self, format: u32, flags: u32, word: u8) -> Option<u8> {
        let row = self
            .rows
            .get(format as usize)
            .copied()
            .flatten()
            .unwrap_or(self.unmapped);
        let columns = match flags & self.compressible_flag != 0 {
            true => &row.compressible,
            false => &row.plain,
        };
        let class = (*columns.get(usize::from(word))?)?;
        Some(
            self.flag_rules
                .iter()
                .find(|rule| {
                    flags & rule.flag != 0
                        && rule.from == class
                        && rule.sample_word.is_none_or(|rule_word| rule_word == word)
                })
                .map_or(class, |rule| rule.to),
        )
    }
    /// Whether some reply of the request is `class`.
    pub(crate) fn answers(&self, class: u8) -> bool {
        self.rows
            .iter()
            .flatten()
            .copied()
            .chain([self.unmapped])
            .any(|row| {
                row.plain
                    .iter()
                    .chain(&row.compressible)
                    .any(|&reply| reply == Some(class))
            })
            || self.flag_rules.iter().any(|rule| rule.to == class)
    }
}

/// Flag 6 aligns storage to 128 bytes and the linear flag to 32, ahead of every other rule,
/// read in 3.5.1, 7.3.2 and 20.5.22's `nvnTextureBuilderGetStorageAlignment`.
const ALIGNMENTS: &[(u32, u64)] = &[
    (LINEAR_RENDER_TARGET, LINEAR_RENDER_TARGET_ALIGNMENT),
    (LINEAR, LINEAR_ALIGNMENT),
];
/// Flag 3 asks for a compressible class, read in 3.5.1, 7.3.2 and 20.5.22; `PITCH_FLAGS`,
/// flags 4 and 6, select pitch storage.
const COMPRESSIBLE_FLAG: u32 = 1 << 3;
/// The class of pitch and buffer storage: 3.5.1 and 7.3.2's constant, 20.5.22's device word
/// `+0x1b18`, which device init stores 0 in and nothing else writes.
const PITCH_CLASS: u8 = 0;
/// Read in 3.5.1, 7.3.2 and 20.5.22: a buffer texture with 12-byte texels aligns to 4 bytes.
const TWELVE_BYTE_BUFFER_ALIGNMENT: u64 = 4;

/// The 7.3.2 driver's storage-class request. The flags and alignment arms follow its storage
/// getters and `nvnTextureInitialize`. The replies are observations on the emulated path,
/// single-sampled only; whether they come from the system or from the game's own modules is
/// open.
pub(super) const REQUEST_7_3_2: StorageClassRequest = StorageClassRequest {
    kind: StorageKinds::Maxwell,
    pitch_flags: PITCH_FLAGS,
    pitch_class: PITCH_CLASS,
    builder_pitch_class_read: true,
    compressible_flag: COMPRESSIBLE_FLAG,
    unread_flags: (1 << 8) | (1 << 12),
    flag_rules: &[],
    sample_words: [Some(0), None, None, None, None, None, None, None, None],
    sample_word_fallback: None,
    rows: &ROWS_7_3_2,
    unmapped: &UNREAD,
    alignments: ALIGNMENTS,
    twelve_byte_buffer_alignment: TWELVE_BYTE_BUFFER_ALIGNMENT,
};

/// `console::OBSERVED_REPLIES`, in sample word 0.
const CLASSES_7_3_2: [ClassRow; console::OBSERVED_REPLIES.len()] = {
    let mut rows = [ClassRow {
        plain: [None; SAMPLE_WORDS],
        compressible: [None; SAMPLE_WORDS],
    }; console::OBSERVED_REPLIES.len()];
    let mut index = 0;
    while index < rows.len() {
        let (_, _, plain, compressible) = console::OBSERVED_REPLIES[index];
        rows[index].plain[0] = plain;
        rows[index].compressible[0] = compressible;
        index += 1;
    }
    rows
};
const ROWS_7_3_2: [Option<&ClassRow>; FORMAT_COUNT] = {
    let mut rows = [None; FORMAT_COUNT];
    let mut index = 0;
    while index < console::OBSERVED_REPLIES.len() {
        let (first, last, _, _) = console::OBSERVED_REPLIES[index];
        let mut format = first;
        while format <= last {
            rows[format] = Some(&CLASSES_7_3_2[index]);
            format += 1;
        }
        index += 1;
    }
    rows
};

/// The 3.5.1 request: its format records were read to equal 7.3.2's for every format it
/// accepts. Its chooser's replies equal 7.3.2's; the shared 20.5.22 rows match those replies
/// and the read format groups. The compressible kind split of 34..36, 55, 64, 109..120 and
/// 153..156 is inferred from the matching request fields and chooser tables across releases.
/// Its pitch tests, compressible flag, sample words and alignment arms are read in 3.5.1.
/// Flag 8 reaches the special request; flag 12 is not passed. A chooser result with no kind
/// stores 0 with status 0, so the class byte is 0, not an unread reply.
pub(super) const REQUEST_3_5_1: StorageClassRequest = StorageClassRequest {
    kind: StorageKinds::Maxwell,
    pitch_flags: PITCH_FLAGS,
    pitch_class: PITCH_CLASS,
    builder_pitch_class_read: true,
    compressible_flag: COMPRESSIBLE_FLAG,
    unread_flags: 0,
    // The 3.5.1 and 7.3.2 special requests use the same flag-8 word and replies as 20.5.22.
    flag_rules: &FLAG_8_RULES,
    sample_words: REQUEST_20_5_22.sample_words,
    sample_word_fallback: Some(0),
    rows: REQUEST_20_5_22.rows,
    // The 3.5.1 gate is closed for format 0 and for every index above 160.
    unmapped: &NO_REQUEST,
    alignments: ALIGNMENTS,
    twelve_byte_buffer_alignment: TWELVE_BYTE_BUFFER_ALIGNMENT,
};

/// The 20.5.22 driver's storage-class request and chooser replies. The 10.4.1, 12.3.1, 13.3.5
/// and 13.3.9 drivers form the same requests and return the same classes for them. The sample
/// word is indexed by sample count. The rows hold the four words the request sends (0, 1, 3 and
/// 5). Formats whose record has no request get class 0.
pub(super) const REQUEST_20_5_22: StorageClassRequest = StorageClassRequest {
    kind: StorageKinds::Maxwell,
    pitch_flags: PITCH_FLAGS,
    pitch_class: PITCH_CLASS,
    builder_pitch_class_read: true,
    compressible_flag: COMPRESSIBLE_FLAG,
    unread_flags: 0,
    flag_rules: &FLAG_RULES_20_5_22,
    sample_words: [
        Some(0),
        Some(1),
        Some(1),
        Some(0),
        Some(3),
        Some(0),
        Some(0),
        Some(0),
        Some(5),
    ],
    sample_word_fallback: Some(0),
    rows: &format_rows::<FORMAT_COUNT>(&[
        (1, 9, &GENERIC),
        (10, 12, &COMPRESSIBLE_DB),
        (13, 16, &GENERIC),
        (17, 21, &COMPRESSIBLE_DB),
        (22, 24, &COMPRESSIBLE_E9),
        (25, 33, &NO_REQUEST),
        (34, 40, &COMPRESSIBLE_DB),
        (41, 45, &COMPRESSIBLE_E9),
        (46, 48, &COMPRESSIBLE_F5),
        (49, 49, &DEPTH_49),
        (50, 50, &DEPTH_50),
        (51, 51, &DEPTH_51_53),
        (52, 52, &DEPTH_52),
        (53, 53, &DEPTH_51_53),
        (54, 54, &DEPTH_54),
        (55, 56, &COMPRESSIBLE_DB),
        (57, 60, &GENERIC),
        (61, 64, &COMPRESSIBLE_DB),
        (65, 80, &GENERIC),
        (81, 108, &NO_REQUEST),
        // For 3.5.1, the split at 109..120 is inferred through 7.3.2 and 8.2.0's tables.
        (109, 112, &COMPRESSIBLE_DB),
        (113, 117, &COMPRESSIBLE_E9),
        (118, 120, &COMPRESSIBLE_F5),
        (121, 152, &GENERIC),
        // For 3.5.1, the split at 153..156 is inferred through 7.3.2 and 8.2.0's tables.
        (153, 156, &COMPRESSIBLE_DB),
        (157, 160, &GENERIC),
    ]),
    unmapped: &UNREAD,
    alignments: ALIGNMENTS,
    twelve_byte_buffer_alignment: TWELVE_BYTE_BUFFER_ALIGNMENT,
};

/// The 8.2.0, 11.4.0 and 11.4.3 drivers' storage-class request. Their request helpers fill the
/// same fields as 20.5.22's, their format records are equal, and their choosers return 20.5.22's
/// classes for every request the helpers form. Their textures store class 0 for pitch and buffer
/// storage, but the builder getter returns `0x100` with the low byte of a device word: in 8.2.0 a
/// device function sets that word to a value from -7 to 7, and in 11.4.x its writers are not
/// read.
pub(super) const REQUEST_8_2_0: StorageClassRequest = StorageClassRequest {
    builder_pitch_class_read: false,
    ..REQUEST_20_5_22
};

/// On the console's 0x17e GPU every reachable sample column has the same kind.
const AMPERE_GENERIC: u8 = 6;
const AMPERE_COLOR: ClassRow = special(AMPERE_GENERIC, [8; 4]);
const AMPERE_BLOCK: ClassRow = special(AMPERE_GENERIC, [AMPERE_GENERIC; 4]);
pub(super) const REQUEST_19_3_3: StorageClassRequest = StorageClassRequest {
    kind: StorageKinds::Ampere,
    pitch_class: AMPERE_GENERIC,
    flag_rules: &[],
    rows: &format_rows::<163>(&[
        (0, 0, &NO_REQUEST),
        (1, 24, &AMPERE_COLOR),
        (25, 33, &NO_REQUEST),
        (34, 48, &AMPERE_COLOR),
        (49, 49, &special(2, [10; 4])),
        (50, 50, &special(1, [11; 4])),
        (51, 51, &special(3, [12; 4])),
        (52, 52, &special(AMPERE_GENERIC, [9; 4])),
        (53, 53, &special(3, [12; 4])),
        (54, 54, &special(4, [13; 4])),
        (55, 64, &AMPERE_COLOR),
        (65, 80, &AMPERE_BLOCK),
        (81, 108, &NO_REQUEST),
        (109, 120, &AMPERE_COLOR),
        (121, 148, &AMPERE_BLOCK),
        (149, 156, &AMPERE_COLOR),
        (157, 160, &AMPERE_BLOCK),
        (161, 162, &AMPERE_COLOR),
    ]),
    ..REQUEST_20_5_22
};

/// Flag 8 changes format 50's compressible classes, read in 3.5.1, 7.3.2 and 20.5.22.
const FLAG_8_RULES: [FlagRule; 4] = [
    FlagRule {
        flag: 1 << 8,
        sample_word: None,
        from: 0x07,
        to: 0x02,
    },
    FlagRule {
        flag: 1 << 8,
        sample_word: None,
        from: 0x08,
        to: 0x03,
    },
    FlagRule {
        flag: 1 << 8,
        sample_word: None,
        from: 0x09,
        to: 0x04,
    },
    FlagRule {
        flag: 1 << 8,
        sample_word: None,
        from: 0x0a,
        to: 0x05,
    },
];
/// Flag 12 changes two classes of the 4-sample column, read in 20.5.22.
const FLAG_12_RULES: [FlagRule; 2] = [
    FlagRule {
        flag: 1 << 12,
        sample_word: Some(3),
        from: 0xe0,
        to: 0xe2,
    },
    FlagRule {
        flag: 1 << 12,
        sample_word: Some(3),
        from: 0xee,
        to: 0xf0,
    },
];
const FLAG_RULES_20_5_22: [FlagRule; FLAG_12_RULES.len() + FLAG_8_RULES.len()] = {
    let mut rules = [FLAG_12_RULES[0]; FLAG_12_RULES.len() + FLAG_8_RULES.len()];
    let mut index = 0;
    while index < FLAG_12_RULES.len() {
        rules[index] = FLAG_12_RULES[index];
        index += 1;
    }
    index = 0;
    while index < FLAG_8_RULES.len() {
        rules[FLAG_12_RULES.len() + index] = FLAG_8_RULES[index];
        index += 1;
    }
    rules
};

/// Expands inclusive format ranges into the format-indexed reply table at compile time.
const fn format_rows<const N: usize>(
    ranges: &[(usize, usize, &'static ClassRow)],
) -> [Option<&'static ClassRow>; N] {
    let mut rows = [None; N];
    let mut index = 0;
    while index < ranges.len() {
        let (first, last, row) = ranges[index];
        let mut format = first;
        while format <= last {
            rows[format] = Some(row);
            format += 1;
        }
        index += 1;
    }
    rows
}

/// A row whose classes, in sample words 0, 1, 3 and 5, are these.
const fn by_word(classes: [u8; 4]) -> [Option<u8>; SAMPLE_WORDS] {
    [
        Some(classes[0]),
        Some(classes[1]),
        None,
        Some(classes[2]),
        None,
        Some(classes[3]),
    ]
}
const fn generic_or(compressible: [u8; 4]) -> ClassRow {
    ClassRow {
        plain: by_word([console::GENERIC_STORAGE_CLASS; 4]),
        compressible: by_word(compressible),
    }
}
/// A format of its own row (the depth and stencil formats): one plain class in every column.
const fn special(plain: u8, compressible: [u8; 4]) -> ClassRow {
    ClassRow {
        plain: by_word([plain; 4]),
        compressible: by_word(compressible),
    }
}
const GENERIC: ClassRow = generic_or([console::GENERIC_STORAGE_CLASS; 4]);
const COMPRESSIBLE_DB: ClassRow = generic_or([0xdb, 0xcc, 0xe0, 0xe5]);
const COMPRESSIBLE_E9: ClassRow = generic_or([0xe9, 0xcd, 0xee, 0xf3]);
const COMPRESSIBLE_F5: ClassRow = generic_or([0xf5, 0xf7, 0xf9, 0xfb]);
const NO_REQUEST: ClassRow = special(0, [0; 4]);
const UNREAD: ClassRow = ClassRow {
    plain: [None; SAMPLE_WORDS],
    compressible: [None; SAMPLE_WORDS],
};
const DEPTH_49: ClassRow = special(0x2a, [0x2b; 4]);
const DEPTH_50: ClassRow = special(0x01, [0x07, 0x08, 0x09, 0x0a]);
const DEPTH_51_53: ClassRow = special(0x46, [0x51, 0x52, 0x53, 0x54]);
const DEPTH_52: ClassRow = special(0x7b, [0x86, 0x87, 0x88, 0x89]);
const DEPTH_54: ClassRow = special(0xc3, [0xce, 0xcf, 0xd0, 0xd1]);
