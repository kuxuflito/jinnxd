//! Markup pieces shared by several screens.
use std::fmt::Write;
use unicode_segmentation::UnicodeSegmentation;

pub(super) fn push_escaped(output: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#39;"),
            '\0' => output.push('\u{fffd}'),
            _ => output.push(character),
        }
    }
}
/// A key, button or value name as a label: a space before each capital or
/// digit that follows a small letter, so `ShiftLeft` reads `Shift Left`.
pub(super) fn spaced(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let mut previous = None;
    for character in name.chars() {
        if previous.is_some_and(|previous: char| previous.is_ascii_lowercase())
            && (character.is_ascii_uppercase() || character.is_ascii_digit())
        {
            out.push(' ');
        }
        out.push(character);
        previous = Some(character);
    }
    out
}
/// Escapes `text` on one line, cut after `maximum` graphemes with an ellipsis.
pub(super) fn push_preview(output: &mut String, text: &str, maximum: usize) {
    push_escaped(output, &preview(text, maximum));
}
/// [`push_preview`]'s text, unescaped.
pub(super) fn preview(text: &str, maximum: usize) -> String {
    let mut single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((cut, _)) = single_line.grapheme_indices(true).nth(maximum) {
        single_line.truncate(cut);
        single_line.push('…');
    }
    single_line
}
/// Graphemes per line and lines per page of a paged message.
const MESSAGE_LINE: usize = 40;
const MESSAGE_PAGE: usize = 6;
/// Splits `message` into pages, each with its lines joined by `\n`. Every
/// paragraph starts a line, and
/// a line cut at its length ends after its last space when it has one.
pub(super) fn message_pages(message: &str) -> Vec<String> {
    let message = message.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines = Vec::new();
    for paragraph in message.split('\n') {
        let graphemes: Vec<&str> = paragraph.graphemes(true).collect();
        if graphemes.is_empty() {
            lines.push(String::new());
        }
        let mut rest = graphemes.as_slice();
        while !rest.is_empty() {
            let mut take = MESSAGE_LINE.min(rest.len());
            if take < rest.len()
                && let Some(space) = (1..take).rev().find(|&i| rest[i].trim().is_empty())
            {
                take = space + 1;
            }
            lines.push(rest[..take].concat());
            rest = &rest[take..];
        }
    }
    lines
        .chunks(MESSAGE_PAGE)
        .map(|page| page.join("\n"))
        .collect()
}

/// Gives every control from `start` on its document position: the native
/// side gathers a group breadth first, so controls at different depths
/// would otherwise focus out of order.
pub(super) fn number_controls(out: &mut String, start: usize) {
    const TAG: &str = "<div class=\"control";
    let mut numbered = String::with_capacity(out.len() - start + 512);
    let mut rest = &out[start..];
    let mut index = 0;
    while let Some(at) = rest.find(TAG) {
        let end = at + rest[at..].find('>').expect("a control tag ends");
        numbered.push_str(&rest[..end]);
        write!(numbered, " data-nav-index=\"{index}\"").expect("String formatting");
        index += 1;
        rest = &rest[end..];
    }
    numbered.push_str(rest);
    out.truncate(start);
    out.push_str(&numbered);
}

/// Bytes as B, whole KiB, MiB with one decimal or GiB with two.
pub(super) fn write_size(out: &mut String, bytes: u64) {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let value = bytes as f64;
    match bytes {
        0..KIB => write!(out, "{bytes} B"),
        KIB..MIB => write!(out, "{:.0} KiB", value / KIB as f64),
        MIB..GIB => write!(out, "{:.1} MiB", value / MIB as f64),
        _ => write!(out, "{:.2} GiB", value / GIB as f64),
    }
    .expect("String formatting");
}

/// A familiar symbol, beside a label or in place of one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ActionIcon {
    #[default]
    Back,
    Check,
    Clock,
    Controllers,
    Docked,
    Down,
    Exit,
    Favorite,
    Folder,
    FullScreen,
    Handheld,
    Info,
    Letters,
    Menu,
    Mods,
    Play,
    Precompile,
    Processor,
    Refresh,
    Save,
    Search,
    Servers,
    Settings,
    Shaders,
    Toolbox,
    Trim,
    Up,
    Updates,
    Users,
    Warning,
}
impl ActionIcon {
    fn file(self) -> &'static str {
        match self {
            Self::Back => "actions/back",
            Self::Check => "check",
            Self::Clock => "actions/clock",
            Self::Controllers => "actions/controllers",
            Self::Docked => "status/docked",
            Self::Down => "actions/down",
            Self::Exit => "actions/exit",
            Self::Favorite => "actions/favorite",
            Self::Folder => "actions/folder",
            Self::FullScreen => "actions/full-screen",
            Self::Handheld => "status/handheld",
            Self::Info => "actions/info",
            Self::Letters => "actions/letters",
            Self::Menu => "actions/menu",
            Self::Mods => "actions/mods",
            Self::Play => "actions/play",
            Self::Precompile => "actions/precompile",
            Self::Processor => "status/processor",
            Self::Refresh => "actions/refresh",
            Self::Save => "actions/save",
            Self::Search => "actions/search",
            Self::Servers => "actions/servers",
            Self::Settings => "actions/settings",
            Self::Shaders => "status/shaders",
            Self::Toolbox => "actions/toolbox",
            Self::Trim => "actions/trim",
            Self::Up => "actions/up",
            Self::Updates => "actions/updates",
            Self::Users => "actions/users",
            Self::Warning => "actions/warning",
        }
    }
    /// Writes the symbol with the classes `class`.
    pub(super) fn write(self, out: &mut String, class: &str) {
        let file = self.file();
        write!(out, "<svg class=\"{class}\" src=\"icons/{file}.svg\" />")
            .expect("String formatting");
    }
    /// Writes the symbol with the class `class` in `colour`.
    pub(super) fn write_tinted(self, out: &mut String, class: &str, colour: [u8; 3]) {
        let file = self.file();
        write!(
            out,
            "<svg class=\"{class}\" src=\"icons/{file}.svg\" style=\"image-color: "
        )
        .expect("String formatting");
        push_colour(out, colour);
        out.push_str("\" />");
    }
}

/// Writes the symbol before a control's label.
pub(super) fn push_action_icon(out: &mut String, icon: ActionIcon) {
    icon.write(out, "action-icon");
}

/// Writes `colour` as RCSS reads it.
pub(super) fn push_colour(out: &mut String, [red, green, blue]: [u8; 3]) {
    write!(out, "#{red:02x}{green:02x}{blue:02x}").expect("String formatting");
}
