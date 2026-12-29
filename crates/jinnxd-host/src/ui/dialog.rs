//! The compact dialog the screens share: a confirmation, or the progress of
//! a job, in a 460 dp sheet over the dimmed screen (`dialog.rml`). The screen
//! that opens a dialog owns its state; this module holds the focus rules,
//! the prompts and the markup.
use super::{
    focus::{Ends, step},
    input::Action,
    markup::push_escaped,
    prompts::Prompts,
    view::{Group, Slot, View},
};
use std::fmt::Write;

/// What a key does on a confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// The answer at this index, left to right.
    Choose(usize),
    /// Back closes the dialog, as the safe answer does.
    Dismiss,
}

/// The focus of a confirmation's answers. They sit side by side; focus
/// starts on the last, the safe one, and stops at both ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Choices {
    focus: usize,
    count: usize,
}
impl Choices {
    pub(super) fn new(count: usize) -> Self {
        Self {
            focus: count.saturating_sub(1),
            count,
        }
    }
    pub(super) fn prompts() -> Prompts {
        Prompts {
            moves: true,
            accept: Some("Select"),
            back: Some("Cancel"),
            ..Default::default()
        }
    }
    /// Left and Up focus the previous answer, Right and Down the next.
    pub(super) fn act(&mut self, action: Action) -> Option<Outcome> {
        let delta = match action {
            Action::Left | Action::Up => -1,
            Action::Right | Action::Down => 1,
            Action::Accept => return Some(Outcome::Choose(self.focus)),
            Action::Back => return Some(Outcome::Dismiss),
            _ => return None,
        };
        self.focus = step(self.focus, self.count, delta, Ends::Clamp);
        None
    }
}

/// The share of the work done, with the count beside the bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Done {
    /// The work does not know its size: an empty bar and no count.
    Unknown,
    /// 0..=1, counted as a percentage.
    Fraction(f64),
}
impl Done {
    /// `current` of `total` units; unknown without a total.
    pub(super) fn of(current: u64, total: Option<u64>) -> Self {
        match total {
            Some(total) if total > 0 => Self::Fraction((current as f64 / total as f64).min(1.0)),
            _ => Self::Unknown,
        }
    }
}

/// The title names the object, the detail line (empty for none) says what it
/// is or where; the error line (empty for none) says why the last answer failed.
pub(super) struct Heading<'a> {
    pub(super) title: &'a str,
    pub(super) detail: &'a str,
    pub(super) error: &'a str,
}

pub(super) fn render_confirmation<'a>(
    view: &mut View,
    heading: &Heading<'_>,
    answers: impl IntoIterator<Item = &'a str>,
    choices: Choices,
) -> jinnxd_vulkan::Result<()> {
    view.slot(Slot::DialogHeading, |out| {
        write_heading(out, heading, Kind::Confirmation)
    })?;
    view.slot(Slot::DialogBody, |out| {
        out.push_str("<div class=\"mods-confirm-actions\">");
        for answer in answers {
            out.push_str("<div class=\"control\">");
            push_escaped(out, answer);
            out.push_str("</div>");
        }
        out.push_str("</div>");
        write_hint(out, &Choices::prompts());
    })?;
    view.focus(Group::DialogControls, Some(choices.focus))
}

pub(super) fn render_progress(
    view: &mut View,
    heading: &Heading<'_>,
    done: Done,
) -> jinnxd_vulkan::Result<()> {
    view.slot(Slot::DialogHeading, |out| {
        write_heading(out, heading, Kind::Progress)
    })?;
    view.slot(Slot::DialogBody, |out| {
        let fraction = match done {
            Done::Unknown => 0.0,
            Done::Fraction(fraction) => fraction,
        };
        write!(
            out,
            "<div class=\"tools-progress-line\"><div class=\"tools-bar\"><div class=\"tools-fill\" \
             style=\"width: {:.1}%\"></div></div><span class=\"tools-count\">",
            fraction * 100.0
        )
        .expect("String formatting");
        if let Done::Fraction(fraction) = done {
            write!(out, "{}%", (fraction * 100.0) as u32).expect("String formatting");
        }
        out.push_str("</span></div>");
    })?;
    view.focus(Group::DialogControls, None)
}

/// Heading layout: a question wraps its
/// title and spaces its detail line; a progress title stays on one line.
#[derive(Clone, Copy)]
pub(super) enum Kind {
    Confirmation,
    Progress,
}

pub(super) fn write_heading(out: &mut String, heading: &Heading<'_>, kind: Kind) {
    let (title, detail) = match kind {
        Kind::Confirmation => (" class=\"question\"", "question-detail"),
        // Heading and body occupy separate slots whose margins do not
        // collapse; the body's top margin supplies their spacing.
        Kind::Progress => ("", "progress-detail"),
    };
    write!(out, "<h1{title}>").expect("String formatting");
    push_escaped(out, heading.title);
    out.push_str("</h1>");
    for (class, text) in [
        (detail, heading.detail),
        ("operation-error dialog-error", heading.error),
    ] {
        if !text.is_empty() {
            write!(out, "<p class=\"{class}\">").expect("String formatting");
            push_escaped(out, text);
            out.push_str("</p>");
        }
    }
}

pub(super) fn write_hint(out: &mut String, prompts: &Prompts) {
    out.push_str("<p class=\"modal-hint\">");
    prompts.write(out);
    out.push_str("</p>");
}
