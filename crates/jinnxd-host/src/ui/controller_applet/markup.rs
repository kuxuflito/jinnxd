//! The screen's markup: heading, one card per slot, the buttons, the save
//! error and the hint.
use super::{Button, ControllerApplet, Request, assignment::Holder};
use crate::{
    native_input::{ConnectedController, PAUSE_CHORD_HINT},
    ui::markup::push_escaped,
};
use jinnxd_common::input::ControllerStyle;
use std::fmt::Write;

/// An optional slot's colour bar keeps this share of the game's alpha channel (see
/// `.applet-slot.optional` in `applets.rcss`).
const OPTIONAL_ALPHA_TENTHS: u32 = 6;

impl ControllerApplet {
    pub(in crate::ui) fn write(&self, out: &mut String, roster: &[ConnectedController]) {
        let slots = self.assignment.slots();
        let next_join = slots.iter().position(Option::is_none);
        self.write_heading(out, slots.len(), next_join.is_some());
        let single = if slots.len() == 1 { " single" } else { "" };
        write!(
            out,
            "<div class=\"applet-slots slots-{}{single}\">",
            slots.len()
        )
        .expect("String formatting");
        for (index, slot) in slots.iter().enumerate() {
            self.write_slot(out, index, slot.as_ref(), next_join, roster);
        }
        out.push_str("</div><div class=\"applet-actions\">");
        for &button in self.buttons() {
            let disabled = button == Button::Continue && !self.can_continue();
            out.push_str(if disabled {
                "<div class=\"control applet-action disabled\">"
            } else {
                "<div class=\"control applet-action\">"
            });
            out.push_str(match button {
                Button::Continue if self.reorders() => "Done",
                Button::Continue => "Continue",
                Button::UseKeyboard => "Use keyboard",
                Button::Reset => "Reset",
                Button::Cancel => "Cancel",
                Button::Menu => "Menu",
            });
            out.push_str("</div>");
        }
        out.push_str("</div>");
        if self.failed {
            out.push_str(
                "<p class=\"operation-error applet-error\">Couldn't save controllers.</p>",
            );
        }
        if self.assignment.moving().is_some() {
            out.push_str("<p class=\"modal-hint moving-hint\">Left / Right Move player · A / Enter or B / Esc Place</p>");
        } else {
            out.push_str("<p class=\"modal-hint\">L + R Join · D-pad / Arrows Move · A / Enter Select · X / F5 Remove · B / Esc Cancel");
            if !self.reorders() {
                write!(out, " · {PAUSE_CHORD_HINT} Menu").expect("String formatting");
            }
            out.push_str("</p>");
        }
        out.push_str("</div>");
    }
    /// Opens the screen's container and writes its title and subtitle: the
    /// game and its request, and the join hint while a slot is free.
    fn write_heading(&self, out: &mut String, maximum: usize, joinable: bool) {
        let Request::Game { game, minimum, .. } = &self.request else {
            out.push_str(
                "<div class=\"controller-applet reorder\"><h1>Reorder controllers</h1><p class=\"subtitle\">",
            );
            if joinable {
                out.push_str(
                    "<span class=\"applet-join\">Press L + R on a controller to join</span>",
                );
            }
            out.push_str("</p>");
            return;
        };
        out.push_str("<div class=\"controller-applet\"><h1>Controllers</h1><p class=\"subtitle\">");
        push_escaped(out, game);
        out.push_str(" · ");
        let minimum = *minimum;
        match (maximum, minimum) {
            (1, _) => out.push_str("<span class=\"applet-request request-single\">1 player"),
            (max, min) if min == max => write!(
                out,
                "<span class=\"applet-request request-needed\">{max} players needed"
            )
            .expect("String formatting"),
            (max, 0) => write!(
                out,
                "<span class=\"applet-request request-up-to\">Up to {max} players"
            )
            .expect("String formatting"),
            (max, min) => write!(
                out,
                "<span class=\"applet-request request-range\">{min}–{max} players"
            )
            .expect("String formatting"),
        }
        out.push_str("</span>");
        if joinable {
            out.push_str(
                "<span class=\"applet-join\"> · Press L + R on a controller to join</span>",
            );
        }
        out.push_str("</p>");
    }
    /// A card: the fixed frame (colour bar, player, the game's text) and the
    /// controller's tile inside it, which slides on a swap. The tile being
    /// moved is raised.
    fn write_slot(
        &self,
        out: &mut String,
        index: usize,
        holder: Option<&Holder>,
        next_join: Option<usize>,
        roster: &[ConnectedController],
    ) {
        let (minimum, color, text) = match &self.request {
            Request::Game {
                minimum,
                colors,
                texts,
                ..
            } => (*minimum, colors.get(index).copied(), texts.get(index)),
            Request::Reorder => (0, None, None),
        };
        let moving = self.assignment.moving() == Some(index);
        let optional = holder.is_none() && index >= minimum && next_join != Some(index);
        out.push_str("<div class=\"control applet-slot");
        if holder.is_none() {
            out.push_str(" empty");
        }
        if optional {
            out.push_str(" optional");
        }
        if moving {
            out.push_str(" moving");
        }
        if holder.is_some_and(|holder| !holder.connected) {
            out.push_str(" disconnected");
        }
        if let Some((from, to)) = self.swap.filter(|&(from, to)| index == from || index == to) {
            out.push_str(if (index == to) == (to > from) {
                " swap-right"
            } else {
                " swap-left"
            });
        }
        out.push_str("\"><span class=\"applet-bar\"");
        if let Some(rgba) = color {
            let alpha = rgba >> 24;
            let alpha = if optional {
                alpha * OPTIONAL_ALPHA_TENTHS / 10
            } else {
                alpha
            };
            write!(
                out,
                " style=\"background-color: #{:02x}{:02x}{:02x}{alpha:02x};\"",
                rgba & 0xff,
                (rgba >> 8) & 0xff,
                (rgba >> 16) & 0xff
            )
            .expect("String formatting");
        }
        write!(
            out,
            "></span><span class=\"applet-player\">Player {}</span>",
            index + 1
        )
        .expect("String formatting");
        match holder {
            Some(holder) => self.write_tile(out, holder, moving, roster),
            None => out.push_str(
                "<span class=\"applet-tile free\"><span class=\"applet-name\">Press L + R</span></span>",
            ),
        }
        if let Some(text) = text.filter(|text| !text.is_empty()) {
            out.push_str("<span class=\"applet-explain\">");
            push_escaped(out, text);
            out.push_str("</span>");
        }
        out.push_str("</div>");
    }
    fn write_tile(
        &self,
        out: &mut String,
        holder: &Holder,
        moving: bool,
        roster: &[ConnectedController],
    ) {
        out.push_str(if moving {
            "<span class=\"applet-tile raised\">"
        } else {
            "<span class=\"applet-tile\">"
        });
        out.push_str(
            "<span class=\"applet-name filled\"><span class=\"applet-icon\"></span><span class=\"applet-label\">",
        );
        push_escaped(out, &holder.name);
        out.push_str("</span></span><span class=\"applet-type\">");
        // Reorder keeps every style, so a card shows the one its controller plays as.
        let playing = roster
            .iter()
            .find(|c| c.info.id == holder.device)
            .and_then(|c| c.playing)
            .map(|playing| playing.style)
            .filter(|_| self.reorders());
        out.push_str(style_label(playing.unwrap_or(holder.style)));
        out.push_str("</span>");
        if moving {
            out.push_str("<span class=\"applet-tag\">Moving</span>");
        }
        if !holder.connected {
            out.push_str("<span class=\"applet-tag\">Disconnected</span>");
        }
        out.push_str("</span>");
    }
}

/// A controller type as the controller screens name it.
pub(in crate::ui) fn style_label(style: ControllerStyle) -> &'static str {
    match style {
        ControllerStyle::Pro => "Pro Controller",
        ControllerStyle::JoyPair => "Joy-Con pair",
        ControllerStyle::JoyLeft => "Left Joy-Con",
        ControllerStyle::JoyRight => "Right Joy-Con",
        ControllerStyle::Handheld => "Handheld",
        _ => "",
    }
}
