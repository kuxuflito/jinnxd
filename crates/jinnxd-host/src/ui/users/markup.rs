//! Markup for the Users screens and guest user prompts.
use super::{Page, PageState, Stage, UsersScreens, saves_row};
use crate::{
    frontend::services::UserCard,
    ui::{markup::push_escaped, saves::Pictures},
};
use jinnxd_services::applet::provider::UserSelectMode;
use unicode_segmentation::UnicodeSegmentation;

const HINT: &str =
    "<p class=\"modal-hint\">D-pad / Arrows Move · A / Enter Select · B / Esc Back</p>";
const CANCEL_HINT: &str =
    "<p class=\"modal-hint\">D-pad / Arrows Move · A / Enter Select · B / Esc Cancel</p>";

impl UsersScreens {
    /// The sheet of the Users page or setup's picker (`prompt` false), or
    /// of the guest's prompt; the focused control.
    pub(in crate::ui) fn write(&self, out: &mut String, prompt: bool, game: &str) -> Option<usize> {
        if let Some(picker) = self.picker_of(prompt) {
            picker.write(out, &self.pictures);
            return Some(picker.focus());
        }
        if prompt {
            return self.write_prompt(out, game);
        }
        let page = self.page.as_ref()?;
        match page.page {
            Page::List => self.write_list(out, page),
            Page::User(user) | Page::Confirm(user) => {
                let user = self.user(user)?;
                self.write_user(out, page, user);
            }
            Page::Avatar(_) => return None,
        }
        Some(page.focus)
    }
    fn write_list(&self, out: &mut String, page: &PageState) {
        let users = self.listed_users();
        let add = self.shows_add();
        out.push_str("<div class=\"sheet users\"><h1>Users</h1>");
        cards(out, users.len() + usize::from(add));
        for user in users {
            card(out, user, true, &self.pictures);
        }
        if add {
            add_card(out, !page.listed);
        }
        out.push_str("</div>");
        error(out, page.error.as_deref());
        out.push_str(HINT);
        out.push_str("</div>");
    }
    fn write_user(&self, out: &mut String, page: &PageState, user: &UserCard) {
        let confirm = matches!(page.page, Page::Confirm(_));
        // Under the confirmation the page is scenery: its rows take no focus.
        let row = if confirm {
            "user-row"
        } else {
            "control user-row"
        };
        out.push_str("<div class=\"sheet users user-page");
        if confirm {
            out.push_str(" covered");
        }
        out.push_str("\"><h1>");
        push_escaped(out, &user.name);
        out.push_str("</h1><div class=\"user-page-body\">");
        picture(out, user, &self.pictures);
        out.push_str("<div class=\"user-rows\">");
        out.push_str(&format!(
            "<div class=\"{row} play\">Play as this user</div>"
        ));
        out.push_str(&format!(
            "<div class=\"{row} name\"><span class=\"user-label\">Name</span><span class=\"user-value\">"
        ));
        push_escaped(out, &user.name);
        out.push_str("</span></div>");
        out.push_str(&format!("<div class=\"{row} avatar\">Avatar</div>"));
        if saves_row(Some(user)) > super::DELETE_ROW {
            out.push_str(&format!("<div class=\"{row} delete\">Delete user</div>"));
        }
        out.push_str(&format!(
            "<div class=\"{row} saves\">Saves</div></div></div>"
        ));
        error(out, page.error.as_deref());
        if !confirm {
            out.push_str(HINT);
            out.push_str("</div>");
            return;
        }
        out.push_str(
            "</div><div class=\"users-dim\"></div><div class=\"sheet users-confirm\"><h1>Delete ",
        );
        push_escaped(out, &user.name);
        out.push_str(" and their save data?</h1><div class=\"confirm-actions\"><div class=\"control confirm-delete\">Delete</div><div class=\"control confirm-cancel\">Cancel</div></div>");
        out.push_str("<p class=\"modal-hint\">D-pad / Arrows Move · A / Enter Select · B / Esc Cancel</p></div>");
    }
    fn write_prompt(&self, out: &mut String, game: &str) -> Option<usize> {
        let prompt = self.prompt.as_ref()?;
        match prompt.stage {
            Stage::Selector => {}
            // The native side needs a focusable control on every modal: the
            // wait (usually a single frame) offers Cancel.
            Stage::Waiting | Stage::Name(_) | Stage::Picker => {
                let title = match prompt.request.mode {
                    UserSelectMode::NicknameEditor(_) => "Name",
                    UserSelectMode::IconEditor(_) => "Avatar",
                    UserSelectMode::Select | UserSelectMode::Create => "Add user",
                };
                out.push_str(&format!("<div class=\"sheet users user-wait\"><h1>{title}</h1><div class=\"control user-wait-cancel\">Cancel</div><p class=\"modal-hint\">A / Enter or B / Esc Cancel</p></div>"));
                return Some(0);
            }
        }
        let request = &prompt.request;
        let users = self.users();
        let add = self.select_can_add(request);
        out.push_str("<div class=\"sheet users user-select\"><h1>Select a user</h1>");
        if !game.is_empty() {
            out.push_str("<p class=\"subtitle\">");
            push_escaped(out, game);
            out.push_str("</p>");
        }
        cards(out, self.select_cards(request));
        for user in users {
            card(out, user, self.selectable(request, user), &self.pictures);
        }
        if add {
            add_card(out, false);
        }
        out.push_str("</div>");
        if request.show_skip {
            out.push_str("<div class=\"user-select-actions\"><div class=\"control user-skip\">Skip</div></div>");
        } else if self.select_controls(request) == 0 {
            out.push_str("<div class=\"user-select-actions\"><div class=\"control user-select-cancel\">Cancel</div></div>");
        }
        error(out, prompt.error.as_deref());
        out.push_str(CANCEL_HINT);
        out.push_str("</div>");
        Some(prompt.focus)
    }
}

/// The cards' row; five or more wrap into two rows.
fn cards(out: &mut String, count: usize) {
    out.push_str(if count > 4 {
        "<div class=\"user-cards two-rows\">"
    } else {
        "<div class=\"user-cards\">"
    });
}

fn card(out: &mut String, user: &UserCard, selectable: bool, pictures: &Pictures) {
    out.push_str("<div class=\"control user-card");
    if user.plays {
        out.push_str(" plays");
    }
    if !selectable {
        out.push_str(" invalid");
    }
    out.push_str("\">");
    picture(out, user, pictures);
    out.push_str("<span class=\"user-name\">");
    push_escaped(out, &user.name);
    out.push_str("</span>");
    if user.plays {
        out.push_str("<span class=\"user-tag\">Playing</span>");
    }
    out.push_str("</div>");
}

fn add_card(out: &mut String, disabled: bool) {
    out.push_str(if disabled {
        "<div class=\"control user-add disabled\">"
    } else {
        "<div class=\"control user-add\">"
    });
    out.push_str(
        "<span class=\"user-add-box\">+</span><span class=\"user-name\">Add user</span></div>",
    );
}

/// The user's picture, or the name's first grapheme when it does not show.
fn picture(out: &mut String, user: &UserCard, pictures: &Pictures) {
    match pictures.texture(&user.picture) {
        Some(texture) => {
            out.push_str("<img class=\"user-picture\" src=\"");
            push_escaped(out, texture);
            out.push_str("\" />");
        }
        None => {
            out.push_str("<span class=\"user-placeholder\">");
            push_escaped(out, user.name.graphemes(true).next().unwrap_or(""));
            out.push_str("</span>");
        }
    }
}

fn error(out: &mut String, error: Option<&str>) {
    if let Some(error) = error.filter(|error| !error.is_empty()) {
        out.push_str("<p class=\"operation-error users-error\">");
        push_escaped(out, error);
        out.push_str("</p>");
    }
}
