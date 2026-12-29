//! Guest structures of the software keyboard.
//!
//! Text fields are UTF-16 strings up to the first NUL, or the whole field
//! when it has none. Text stays in UTF-16 code units because the guest counts
//! lengths and cursors in them.

/// Foreground configuration (`SoftwareKeyboardConfig`, sequential layout).
pub(super) const CONFIG_SIZE: usize = 0x3D4;
/// Inline start argument (`SoftwareKeyboardInitialize`).
pub(super) const INITIALIZE_SIZE: usize = 8;
/// `SoftwareKeyboardCalc` (packed, `SoftwareKeyboardAppear`).
pub(super) const CALC_SIZE: usize = 0x4A0;
/// `SoftwareKeyboardCalcEx` (packed, `SoftwareKeyboardAppearEx`).
pub(super) const CALC_EX_SIZE: usize = 0x4C8;
/// A 1256-byte `CalcEx` layout; only its `CalcEx` prefix is read.
pub(super) const CALC_EX_ALTERNATIVE_SIZE: usize = 1256;
pub(super) const USER_WORD_SIZE: usize = 0x64;
pub(super) const CUSTOMIZE_DIC_SIZE: usize = 0x70;
/// `SoftwareKeyboardDictSet` (2-byte packing).
pub(super) const DICT_SET_SIZE: usize = 0xD0;

/// The `Calc` flag bits the keyboard acts on.
pub(super) mod calc_flags {
    pub const INITIALIZE: u64 = 0x1;
    pub const APPEAR: u64 = 0x4;
    pub const SET_INPUT_TEXT: u64 = 0x8;
    pub const SET_CURSOR_POS: u64 = 0x10;
    pub const SET_UTF8_MODE: u64 = 0x20;
    pub const APPEAR_TRIGGER: u64 = 0x10000;
    /// Any of these bits shows the keyboard.
    pub const MUST_SHOW: u64 = APPEAR | SET_INPUT_TEXT | APPEAR_TRIGGER;
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}
fn i32_at(data: &[u8], offset: usize) -> i32 {
    u32_at(data, offset) as i32
}
/// Guest booleans: any non-zero byte is true.
fn bool_at(data: &[u8], offset: usize) -> bool {
    data[offset] != 0
}
fn text_at(data: &[u8], offset: usize, units: usize) -> Vec<u16> {
    data[offset..offset + units * 2]
        .chunks_exact(2)
        .map(|unit| u16::from_le_bytes([unit[0], unit[1]]))
        .take_while(|&unit| unit != 0)
        .collect()
}

/// The `SoftwareKeyboardConfig` fields the foreground keyboard uses. Text
/// fields are `None` when the configuration is shorter than the structure and
/// the defaults apply.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct KeyboardConfig {
    pub mode: u32,
    pub submit_text: Option<Vec<u16>>,
    pub invalid_char_flag: u32,
    pub(super) initial_cursor_position: u32,
    pub(super) numeric_symbols: String,
    pub header_text: Option<Vec<u16>>,
    pub subtitle_text: Option<Vec<u16>>,
    pub guide_text: Option<Vec<u16>>,
    pub string_length_max: i32,
    pub string_length_min: i32,
    pub password_mode: u32,
    pub(super) input_form_mode: u32,
    pub(super) use_new_line: bool,
    pub use_utf8: bool,
    pub initial_string_offset: i32,
    pub initial_string_length: i32,
    pub check_text: bool,
}
impl KeyboardConfig {
    /// Reads the structure prefix of `data` (at least `CONFIG_SIZE` bytes).
    pub(super) fn parse(data: &[u8]) -> Self {
        Self {
            mode: u32_at(data, 0),
            submit_text: Some(text_at(data, 4, 9)),
            invalid_char_flag: u32_at(data, 28),
            initial_cursor_position: u32_at(data, 32),
            numeric_symbols: numeric_symbols(data),
            header_text: Some(text_at(data, 36, 65)),
            subtitle_text: Some(text_at(data, 166, 129)),
            guide_text: Some(text_at(data, 424, 257)),
            string_length_max: i32_at(data, 940),
            string_length_min: i32_at(data, 944),
            password_mode: u32_at(data, 948),
            input_form_mode: u32_at(data, 952),
            use_new_line: bool_at(data, 956),
            use_utf8: bool_at(data, 957),
            initial_string_offset: i32_at(data, 960),
            initial_string_length: i32_at(data, 964),
            check_text: bool_at(data, 976),
        }
    }
}

/// `SoftwareKeyboardAppear(Ex)` fields shown to the inline frontend.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Appear {
    pub keyboard_mode: u32,
    pub ok_text: Vec<u16>,
    pub cancel_button_disabled: bool,
    pub(super) numeric_symbols: String,
    pub invalid_chars: u32,
    pub text_max_length: i32,
    pub text_min_length: i32,
    pub use_new_line: bool,
}
impl Appear {
    /// The leading fields are shared by `Appear` and `AppearEx`.
    fn parse(data: &[u8]) -> Self {
        Self {
            keyboard_mode: u32_at(data, 0),
            ok_text: text_at(data, 4, 9),
            cancel_button_disabled: bool_at(data, 27),
            numeric_symbols: numeric_symbols(data),
            invalid_chars: u32_at(data, 28),
            text_max_length: i32_at(data, 32),
            text_min_length: i32_at(data, 36),
            use_new_line: bool_at(data, 40),
        }
    }
}

/// The inline `Calc` request fields the keyboard uses, from either layout. `Calc`
/// converts to `CalcEx` field by field, so both read the same values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Calc {
    pub flags: u64,
    pub cursor_pos: i32,
    pub appear: Appear,
    pub input_text: Vec<u16>,
    pub use_utf8: bool,
}
impl Calc {
    /// `None` for an unsupported size.
    pub(super) fn parse(data: &[u8]) -> Option<Self> {
        // The layouts differ only in the appear block: 0x48 or 0x70 bytes.
        let appear_size = match data.len() {
            CALC_SIZE => 0x48,
            CALC_EX_SIZE | CALC_EX_ALTERNATIVE_SIZE => 0x70,
            _ => return None,
        };
        let text = 32 + appear_size;
        Some(Self {
            flags: u64::from_le_bytes(data[8..16].try_into().unwrap()),
            cursor_pos: i32_at(data, 28),
            appear: Appear::parse(&data[32..text]),
            input_text: text_at(data, text, 506),
            use_utf8: bool_at(data, text + 506 * 2),
        })
    }
}

/// The text for host strings: lone surrogates become U+FFFD.
pub(super) fn lossy(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

/// Removes control code units (U+0000-U+001F, U+007F-U+009F).
pub(super) fn strip_control_codes(units: &[u16]) -> Vec<u16> {
    units
        .iter()
        .copied()
        .filter(|&unit| !matches!(unit, 0..=0x1F | 0x7F..=0x9F))
        .collect()
}

/// Optional UTF-16 numeric keys, shared by the foreground and appearance layouts.
fn numeric_symbols(data: &[u8]) -> String {
    let mut symbols = String::new();
    for offset in [22, 24] {
        let unit = u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap());
        if let Some(symbol) = char::from_u32(u32::from(unit))
            && !symbol.is_control()
            && !symbols.contains(symbol)
        {
            symbols.push(symbol);
        }
    }
    symbols
}

/// The versioned foreground extension; legacy common-structure requests have no flag.
pub(super) fn cancel_disabled(launch: &[u8], config: &[u8]) -> bool {
    if launch.len() != 32 || u32_at(launch, 0) != 1 || u32_at(launch, 4) != 32 {
        return false;
    }
    let version = u32_at(launch, 8);
    let minimum = if version >= 0x6000b {
        0x4c8
    } else if version >= 0x30007 {
        0x400
    } else {
        0x3e0
    };
    config.len() >= minimum && version >= 0x8000d && config[0x4b5] != 0
}
