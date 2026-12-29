use super::*;
use crate::ui::markup::{push_escaped, write_size};
use std::fmt::Write;

fn escaped(text: &str) -> String {
    let mut out = String::new();
    push_escaped(&mut out, text);
    out
}
fn size(bytes: u64) -> String {
    let mut out = String::new();
    write_size(&mut out, bytes);
    out
}
fn name(text: &str) -> String {
    format!("<span class=\"content-name\">{}</span>", escaped(text))
}
fn cell(out: &mut String, visit: &Visit, index: usize, classes: &str, body: &str) {
    if visit.confirmation.is_some() || visit.progress_shown() {
        write!(
            out,
            "<div class=\"scenery {classes}{}\">{body}</div>",
            if visit.selected == index {
                " selected"
            } else {
                ""
            }
        )
        .expect("String formatting");
    } else {
        write!(
            out,
            "<div class=\"control {classes}\" data-nav-index=\"{index}\">{body}</div>"
        )
        .expect("String formatting");
    }
}
pub(super) fn write(model: &ServiceModel, prompts: &Prompts, out: &mut String) {
    let Some(visit) = &model.visit else {
        out.push_str("<div class=\"sheet\"><h1>Notice</h1><p class=\"operation-error\">");
        push_escaped(out, &model.notice);
        out.push_str("</p><p class=\"modal-hint\">");
        prompts.write(out);
        out.push_str("</p></div>");
        return;
    };
    let Some(document) = &visit.document else {
        return;
    };
    match document {
        GameToolsDocument::Game(view) => game(model, visit, view, prompts, out),
        GameToolsDocument::Batch(view) => batch(model, visit, view, prompts, out),
    }
}
fn game(
    model: &ServiceModel,
    visit: &Visit,
    view: &GameToolsView,
    prompts: &Prompts,
    out: &mut String,
) {
    let covered = visit.confirmation.is_some() || visit.progress_shown();
    write!(out, "<div class=\"sheet game-tools{}\"><h1>{}</h1><p class=\"subtitle\">{}</p><div class=\"tools-section\"><p class=\"eyebrow\">Cache</p>", if covered { " covered" } else { "" }, escaped(model.title()), escaped(&view.game)).expect("String formatting");
    for (index, label, bytes, class) in [
        (0, "Clear CPU cache", view.cpu_bytes, "tools-clear-cpu"),
        (
            1,
            "Clear shader cache",
            view.shader_bytes,
            "tools-clear-shaders",
        ),
        (
            2,
            "Clear decompressed game files",
            view.decompressed_bytes,
            "tools-clear-decompressed",
        ),
    ] {
        let classes = format!(
            "tools-row {class}{}{}",
            if row(view, index).enabled {
                ""
            } else {
                " row-disabled"
            },
            if bytes > 0 { "" } else { " empty" }
        );
        let body = format!(
            "{}<span class=\"value tools-value\">{}</span>",
            name(label),
            if bytes > 0 {
                size(bytes)
            } else {
                "Empty".into()
            }
        );
        cell(out, visit, index, &classes, &body);
    }
    out.push_str("</div>");
    if view.file == GameFileKind::Cartridge {
        out.push_str(
            "<div class=\"tools-section tools-trim-section\"><p class=\"eyebrow\">Trim</p>",
        );
        let body = name("Trim")
            + &if view.bytes_freed > 0 {
                format!(
                    "<span class=\"value tools-value\">Frees {}</span>",
                    size(view.bytes_freed)
                )
            } else {
                String::new()
            };
        cell(
            out,
            visit,
            CACHE_TASKS.len(),
            &format!(
                "tools-row tools-trim{}",
                if view.trim.enabled {
                    ""
                } else {
                    " row-disabled"
                }
            ),
            &body,
        );
        cell(
            out,
            visit,
            CACHE_TASKS.len() + 1,
            &format!(
                "tools-row tools-untrim{}",
                if view.untrim.enabled {
                    ""
                } else {
                    " row-disabled"
                }
            ),
            &name("Undo trim"),
        );
        out.push_str("</div>");
    }
    if view.file == GameFileKind::Nup {
        out.push_str(
            "<div class=\"tools-section tools-verify-section\"><p class=\"eyebrow\">Package</p>",
        );
        cell(
            out,
            visit,
            CACHE_TASKS.len(),
            &format!(
                "tools-row tools-verify{}",
                if view.verify.enabled {
                    ""
                } else {
                    " row-disabled"
                }
            ),
            &name("Verify package"),
        );
        out.push_str("</div>");
    }
    game_notes(model, visit, view, covered, out);
    page_end(out, covered, prompts);
    if visit.confirmation.is_some()
        && let Some((title, answer)) = confirmation(view, task(view, visit.selected))
    {
        confirm(out, &title, answer, prompts);
    } else if visit.progress_shown()
        && let Some(progress) = &view.progress
    {
        let title = match progress.task {
            GameToolsTask::Trim => "Trimming…",
            GameToolsTask::Untrim => "Undoing trim…",
            GameToolsTask::VerifyPackage => "Verifying package…",
            _ => "Clearing…",
        };
        progress_start(out, title, "");
        bar(
            out,
            progress.fraction,
            &format!("{}%", (progress.fraction.clamp(0., 1.) * 100.) as u32),
        );
        if progress.job.is_some() {
            stop_control(out, "Stop", progress.stopping || visit.stopping, prompts);
        } else {
            out.push_str("<div class=\"control tools-progress-focus\"></div></div></div>");
        }
    }
}
/// The question that confirms `task`, with its answer; a task without one
/// runs when chosen.
pub(super) fn confirmation(
    view: &GameToolsView,
    task: GameToolsTask,
) -> Option<(String, &'static str)> {
    Some(match task {
        GameToolsTask::ClearCpu => ("Clear CPU cache?".into(), "Clear"),
        GameToolsTask::ClearShaders => ("Clear shader cache?".into(), "Clear"),
        GameToolsTask::ClearDecompressed => ("Clear decompressed game files?".into(), "Clear"),
        GameToolsTask::Trim => (format!("Trim “{}”?", view.game), "Trim"),
        GameToolsTask::Untrim => (format!("Undo trim “{}”?", view.game), "Undo trim"),
        GameToolsTask::VerifyPackage => return None,
    })
}
/// The Stop control and key hint that end a job's progress dialog.
fn stop_control(out: &mut String, label: &str, stopping: bool, prompts: &Prompts) {
    write!(
        out,
        "<div class=\"mods-confirm-actions\"><div class=\"control{}\">{label}</div></div><p class=\"modal-hint\">",
        if stopping { " row-disabled" } else { "" }
    )
    .expect("String formatting");
    prompts.write(out);
    out.push_str("</p></div></div>");
}
fn game_notes(
    model: &ServiceModel,
    visit: &Visit,
    view: &GameToolsView,
    covered: bool,
    out: &mut String,
) {
    let help = (!covered)
        .then(|| row(view, visit.selected).reason)
        .flatten();
    let error = if model.notice.is_empty() {
        view.error.as_deref().unwrap_or("")
    } else {
        &model.notice
    };
    let notice = if error.is_empty() {
        view.notice.as_deref().unwrap_or("")
    } else {
        ""
    };
    if !error.is_empty() || !notice.is_empty() || help.is_some() {
        out.push_str("<div class=\"tools-notes\">");
        if !error.is_empty() {
            write!(
                out,
                "<p class=\"operation-error tools-error\">{}</p>",
                escaped(error)
            )
            .expect("String formatting");
        }
        if !notice.is_empty() {
            write!(
                out,
                "<p class=\"tools-help tools-notice\">{}</p>",
                escaped(notice)
            )
            .expect("String formatting");
        }
        if let Some(help) = help {
            write!(out, "<p class=\"tools-help\">{}</p>", reason(help)).expect("String formatting");
        }
        out.push_str("</div>");
    }
}
fn batch(
    model: &ServiceModel,
    visit: &Visit,
    view: &TrimGamesView,
    prompts: &Prompts,
    out: &mut String,
) {
    let covered = visit.confirmation.is_some() || view.progress.is_some();
    let count = view.games.len();
    write!(out, "<div class=\"sheet trim-games{}\"><h1>{}</h1><p class=\"subtitle\">{count} cartridge {}</p><div class=\"trim-body\"><div class=\"trim-list\">", if covered { " covered" } else { "" }, escaped(model.title()), if count == 1 { "file" } else { "files" }).expect("String formatting");
    batch_rows(visit, view, out);
    out.push_str("</div><div class=\"trim-side\">");
    let all = view.games.iter().any(|game| game.reason.is_none());
    for (index, label, class) in [
        (count, "All on", "trim-all-on"),
        (count + 1, "All off", "trim-all-off"),
    ] {
        cell(
            out,
            visit,
            index,
            &format!(
                "trim-action {class}{}",
                if all { "" } else { " row-disabled" }
            ),
            &name(label),
        );
    }
    let selected = view
        .games
        .iter()
        .filter(|game| game.reason.is_none() && game.on)
        .collect::<Vec<_>>();
    let freed = selected
        .iter()
        .fold(0_u64, |sum, game| sum.saturating_add(game.bytes_freed));
    let body = name("Trim")
        + &if freed > 0 {
            format!("<span class=\"value\">Frees {}</span>", size(freed))
        } else {
            String::new()
        };
    cell(
        out,
        visit,
        count + 2,
        &format!(
            "trim-action trim-start{}",
            if selected.is_empty() {
                " row-disabled"
            } else {
                ""
            }
        ),
        &body,
    );
    if let Some(result) = &view.result {
        write!(
            out,
            "<p class=\"trim-result\">Trimmed {} {}.</p>",
            result.trimmed,
            if result.trimmed == 1 { "game" } else { "games" }
        )
        .expect("String formatting");
        if result.failed > 0 {
            write!(
                out,
                "<p class=\"trim-result trim-failed\">{} failed.</p>",
                result.failed
            )
            .expect("String formatting");
        }
        if result.skipped > 0 {
            write!(
                out,
                "<p class=\"trim-result trim-skipped\">{} skipped.</p>",
                result.skipped
            )
            .expect("String formatting");
        }
    }
    if !model.notice.is_empty() {
        write!(
            out,
            "<p class=\"operation-error\">{}</p>",
            escaped(&model.notice)
        )
        .expect("String formatting");
    }
    out.push_str("</div></div>");
    page_end(out, covered, prompts);
    if visit.confirmation.is_some() {
        confirm(
            out,
            &format!(
                "Trim {} {}?",
                selected.len(),
                if selected.len() == 1 { "game" } else { "games" }
            ),
            "Trim",
            prompts,
        );
    } else if let Some(progress) = &view.progress {
        progress_start(out, "Trimming…", " trim-progress");
        if let Some(game) = &progress.game {
            write!(out, "<p class=\"trim-current\">{}</p>", escaped(game))
                .expect("String formatting");
        }
        let count = progress.count.max(1);
        bar(
            out,
            progress.fraction,
            &format!("{} of {count}", (progress.index + 1).clamp(1, count)),
        );
        stop_control(
            out,
            "Stop after this game",
            progress.stopping || visit.stopping,
            prompts,
        );
    }
}
fn batch_rows(visit: &Visit, view: &TrimGamesView, out: &mut String) {
    if view.games.is_empty() {
        out.push_str("<p class=\"trim-empty\">No cartridge files.</p>");
    }
    for (index, game) in view.games.iter().enumerate() {
        let switchable = game.reason.is_none();
        let classes = format!(
            "trim-game scroll-row{}{}",
            if switchable {
                if game.on { " on" } else { " off" }
            } else {
                " row-disabled"
            },
            if game.error.is_some() {
                " trim-error"
            } else {
                ""
            }
        );
        let anchor = if index == visit.anchor_row {
            "<span class=\"scenery selected trim-anchor\"></span>"
        } else {
            ""
        };
        let frees = if switchable && game.bytes_freed > 0 {
            format!(" · Frees {}", size(game.bytes_freed))
        } else {
            String::new()
        };
        let value = if let Some(error) = &game.error {
            format!(
                "<span class=\"value trim-error-text\">{}</span>",
                escaped(error)
            )
        } else if let Some(reason) = game.reason {
            format!(
                "<span class=\"value trim-reason\">{}</span>",
                batch_reason(reason)
            )
        } else {
            format!(
                "<span class=\"value\">{}</span>",
                if game.on { "On" } else { "Off" }
            )
        };
        let body = format!(
            "{anchor}<span class=\"trim-text\">{}<span class=\"trim-size\">{}{frees}</span></span>{value}",
            name(&game.name),
            size(game.file_size)
        );
        cell(out, visit, index, &classes, &body);
    }
}
fn page_end(out: &mut String, covered: bool, prompts: &Prompts) {
    if !covered {
        out.push_str("<p class=\"modal-hint\">");
        prompts.write(out);
        out.push_str("</p>");
    }
    out.push_str("</div>");
}
fn confirm(out: &mut String, title: &str, answer: &str, prompts: &Prompts) {
    write!(out, "<div class=\"mods-dim tools-dim\"></div><div class=\"details-frame\"><div class=\"sheet mods-confirm tools-confirm\"><h1>{}</h1><div class=\"mods-confirm-actions\"><div class=\"control confirm-action\">{}</div><div class=\"control confirm-cancel\">Cancel</div></div><p class=\"modal-hint\">", escaped(title), escaped(answer)).expect("String formatting");
    prompts.write(out);
    out.push_str("</p></div></div>");
}
fn progress_start(out: &mut String, title: &str, classes: &str) {
    write!(out, "<div class=\"mods-dim tools-dim\"></div><div class=\"details-frame\"><div class=\"sheet mods-confirm tools-progress{classes}\"><h1>{}</h1>", escaped(title)).expect("String formatting");
}
fn bar(out: &mut String, fraction: f64, count: &str) {
    write!(out, "<div class=\"tools-progress-line\"><div class=\"tools-bar\"><div class=\"tools-fill\" style=\"width: {:.1}%\"></div></div><span class=\"tools-count\">{}</span></div>", fraction.clamp(0., 1.) * 100., escaped(count)).expect("String formatting");
}
fn reason(reason: GameToolsReason) -> &'static str {
    match reason {
        GameToolsReason::NothingToClear => "Nothing to clear.",
        GameToolsReason::NotTrimmed => "The file isn't trimmed.",
        GameToolsReason::ReadOnly => "The file is read-only.",
        GameToolsReason::Running => "Stop the game first.",
        GameToolsReason::AlreadyTrimmed => "The file is already trimmed.",
        GameToolsReason::CannotTrim => "This file can't be trimmed.",
        GameToolsReason::Working => "A tool is still working on this game.",
    }
}
fn batch_reason(value: GameToolsReason) -> &'static str {
    match value {
        GameToolsReason::AlreadyTrimmed => "Trimmed",
        GameToolsReason::CannotTrim => "Can't trim",
        GameToolsReason::Running => "Running",
        _ => reason(value),
    }
}
