//! The prompt bar: the actions the focused screen accepts, each with its
//! controller button and keyboard key. A screen states its prompts once; the
//! same statement renders the hint and decides which buttons reach the screen.
use super::input::Action;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Prompts {
    /// Page `x` of `y`, for screens that page.
    pub page: Option<(usize, usize)>,
    pub moves: bool,
    /// Up / Down move and Left / Right adjust the focused value.
    pub adjust: bool,
    pub accept: Option<&'static str>,
    pub x: Option<&'static str>,
    pub y: Option<&'static str>,
    pub groups: Option<&'static str>,
    pub back: Option<&'static str>,
    /// Buttons accepted without a hint entry.
    pub unlisted: &'static [Action],
    /// Places Back before L / R and Y in keyboard and mapping hints.
    pub back_first: bool,
}
impl Prompts {
    /// Whether the focused screen accepts `action`. Directions, text editing
    /// and the pause chord are always delivered; the screen decides what they do.
    pub fn accepts(&self, action: Action) -> bool {
        if self.unlisted.contains(&action) {
            return true;
        }
        match action {
            Action::Accept => self.accept.is_some(),
            Action::Back => self.back.is_some(),
            Action::X => self.x.is_some(),
            Action::Y => self.y.is_some(),
            Action::PreviousGroup | Action::NextGroup => {
                self.groups.is_some() || self.page.is_some()
            }
            _ => true,
        }
    }
    /// Appends the entries in the fixed order: paging, move, select, the
    /// screen's own buttons, then back; `back_first` puts back before L / R
    /// and Y.
    pub(crate) fn write(&self, out: &mut String) {
        let mut entry = |pad: &str, keyboard: &str, label: std::fmt::Arguments<'_>| {
            let shape = if pad.len() == 1 { "" } else { " prompt-wide" };
            write!(
                out,
                "<span class=\"prompt-entry\"><span class=\"prompt-pad{shape}\">{pad}</span>\
                 <span class=\"prompt-or\"> / </span><span class=\"prompt-key\">{keyboard}</span> \
                 <span class=\"prompt-label\">{label}</span></span> "
            )
            .expect("String formatting");
        };
        if let Some((page, pages)) = self.page {
            entry(
                "L / R",
                "PgUp / PgDn",
                format_args!("Page {} of {pages}", page + 1),
            );
        }
        if self.moves && self.adjust {
            entry("D-pad", "Up / Down", format_args!("Move"));
            entry("D-pad", "Left / Right", format_args!("Adjust"));
        } else if self.moves {
            entry("D-pad", "Arrows", format_args!("Move"));
        }
        let (y, groups, back) = (
            (("Y", "Tab"), self.y),
            (("L / R", "PgUp / PgDn"), self.groups),
            (("B", "Esc"), self.back),
        );
        let order = if self.back_first {
            [back, groups, y]
        } else {
            [y, groups, back]
        };
        for ((pad, keyboard), label) in [(("A", "Enter"), self.accept), (("X", "F5"), self.x)]
            .into_iter()
            .chain(order)
        {
            if let Some(label) = label {
                entry(pad, keyboard, format_args!("{label}"));
            }
        }
    }
}
