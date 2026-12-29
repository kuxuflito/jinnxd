//! Paged library scan problems, scan retry and access to Game folders.
use super::{Context, Effect, Sheet, Sheets, markup::push_control, menu};
use crate::ui::{
    focus::{Ends, step},
    input::Action,
    library::LibraryProblem,
    markup::{message_pages, push_escaped},
    prompts::Prompts,
};
use std::fmt::Write;

/// The controls, in order.
const CONTROLS: usize = 5;
pub(super) const RETRY: usize = 0;
const FOLDERS: usize = 1;
pub(super) const PREVIOUS: usize = 2;
pub(super) const NEXT: usize = 3;

/// One page of a problem.
struct ProblemPage {
    /// The problem's number, from 1.
    number: usize,
    message: String,
}

/// Every problem's pages, in order: its reason, a blank line and its
/// location.
fn pages(problems: &[LibraryProblem]) -> Vec<ProblemPage> {
    let mut pages = Vec::new();
    for (index, problem) in problems.iter().enumerate() {
        let text = format!("{}\n\n{}", problem.reason, problem.location);
        pages.extend(message_pages(&text).into_iter().map(|message| ProblemPage {
            number: index + 1,
            message,
        }));
    }
    pages
}

/// The last page index of `pages` pages; 0 with none.
fn last(pages: usize) -> usize {
    pages.saturating_sub(1)
}

impl Sheets {
    pub(super) fn act_problems(
        &mut self,
        focus: usize,
        page: usize,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        let back = Sheet::Menu {
            focus: menu::PROBLEMS,
        };
        let last = last(pages(context.library.problems()).len());
        let mut page = page.min(last);
        let focus = match action {
            Action::Back => {
                self.sheet = Some(back);
                return None;
            }
            Action::Up | Action::Left => step(focus, CONTROLS, -1, Ends::Wrap),
            Action::Down | Action::Right => step(focus, CONTROLS, 1, Ends::Wrap),
            _ => focus,
        };
        let mut effect = None;
        if action == Action::Accept {
            match focus {
                RETRY => effect = Some(Effect::Refresh),
                FOLDERS => effect = Some(Effect::Folders),
                PREVIOUS => page = page.saturating_sub(1),
                NEXT => page = (page + 1).min(last),
                _ => {
                    self.sheet = Some(back);
                    return None;
                }
            }
        }
        self.sheet = Some(Sheet::Problems { focus, page });
        effect
    }
    pub(super) fn write_problems(
        out: &mut String,
        page: usize,
        problems: &[LibraryProblem],
        scanning: bool,
        prompts: &Prompts,
    ) {
        let pages = pages(problems);
        let page = page.min(last(pages.len()));
        let shown = pages.get(page);
        out.push_str("<div class=\"sheet choice\"><h1>");
        match shown {
            Some(shown) => write!(out, "Problem {} of {}", shown.number, problems.len())
                .expect("String formatting"),
            None => out.push_str("Problems"),
        }
        out.push_str("</h1><div class=\"choice-message\">");
        match shown {
            Some(shown) => {
                for (index, line) in shown.message.split('\n').enumerate() {
                    if index > 0 {
                        out.push_str("<br />");
                    }
                    push_escaped(out, line);
                }
            }
            None => out.push_str("No problems found."),
        }
        out.push_str("</div><div class=\"choice-actions\">");
        push_control(
            out,
            "",
            if scanning {
                "Cancel scan"
            } else {
                "Retry scan"
            },
        );
        push_control(out, "", "Folders");
        let disabled = |off: bool| if off { "disabled row-disabled" } else { "" };
        push_control(out, disabled(page == 0), "Previous");
        push_control(out, disabled(page + 1 >= pages.len()), "Next");
        push_control(out, "", "Back");
        out.push_str("</div><p class=\"modal-hint\">");
        // Paging shows only when a problem takes more than one page.
        if pages.len() > problems.len() {
            write!(out, "Page {} of {} · ", page + 1, pages.len()).expect("String formatting");
        }
        prompts.write(out);
        out.push_str("</p></div>");
    }
}
