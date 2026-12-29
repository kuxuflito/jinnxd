//! The precompile vocabulary the library and the sheets share: each part's
//! status, the icons, the action label, the reason text and the queue's
//! summary.
use crate::frontend::services::{
    PrecompileGame, PrecompileParts, PrecompileState, Preparation, StaleReason,
};
use crate::ui::{Entry, markup::push_escaped};
use std::fmt::Write;

/// Ring icons from empty to full.
const RING_STEPS: f64 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Cpu,
    Shaders,
}
impl Part {
    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU code",
            Self::Shaders => "Shaders",
        }
    }
}

/// What a part's row shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    Precompiled,
    CompiledDuringPlay,
    Percent(u32),
    Waiting,
    NeedsAgain,
    NotFinished,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PartStatus {
    /// The bar's fill, in percent.
    pub width: u32,
    pub count: Count,
    pub muted: bool,
}

fn runs(game: &PrecompileGame, part: Part) -> bool {
    match part {
        Part::Cpu => game.parts.cpu,
        Part::Shaders => game.parts.shaders,
    }
}
fn progress(game: &PrecompileGame, part: Part) -> Option<f64> {
    match part {
        Part::Cpu => game.cpu,
        Part::Shaders => game.shaders,
    }
}
/// The average progress of the parts that run.
fn overall(game: &PrecompileGame) -> f64 {
    let parts: Vec<f64> = [Part::Cpu, Part::Shaders]
        .into_iter()
        .filter(|&part| runs(game, part))
        .map(|part| progress(game, part).unwrap_or(0.0))
        .collect();
    if parts.is_empty() {
        return 0.0;
    }
    (parts.iter().sum::<f64>() / parts.len() as f64).clamp(0.0, 1.0)
}
/// Rounded down: a part shows 100% only once it is done.
fn percent(value: f64) -> u32 {
    (value.clamp(0.0, 1.0) * 100.0 + 1e-9).floor() as u32
}
/// The running ring's step, from 0 to 23.
pub(crate) fn ring_step(game: &PrecompileGame) -> u32 {
    (overall(game) * (RING_STEPS - 1.0)).round() as u32
}
fn push_icon(out: &mut String, state: PrecompileState, game: &PrecompileGame) {
    out.push_str("<svg src=\"prep/");
    match state {
        PrecompileState::Running => {
            write!(out, "ring-{:02}", ring_step(game)).expect("String formatting")
        }
        PrecompileState::Queued => out.push_str("queued"),
        PrecompileState::Partial => out.push_str("partial"),
        PrecompileState::Prepared => out.push_str("prepared"),
        PrecompileState::Stale => out.push_str("stale"),
        // Callers omit the icon for a game with no precompilation attempt.
        PrecompileState::Failed | PrecompileState::None => out.push_str("failed"),
    }
    out.push_str(".svg\" />");
}
/// A game with a title ID has its own precompile state; the games without
/// one share a cache and have none.
pub(crate) fn game(preparation: &Preparation, title: u64) -> Option<&PrecompileGame> {
    (title != 0)
        .then(|| preparation.games.get(&title))
        .flatten()
}

/// Writes the icon of the game's precompile state; a game that was never
/// precompiled has none.
pub(crate) fn write_state_icon(out: &mut String, preparation: &Preparation, entry: &Entry) {
    let title = entry.application_id;
    let Some(game) = game(preparation, title) else {
        return;
    };
    let state = match game.state {
        PrecompileState::Queued | PrecompileState::Running | PrecompileState::Failed => game.state,
        state => preparation
            .library_states
            .get(&entry.path)
            .and_then(|states| states.get(&title))
            .copied()
            .unwrap_or(state),
    };
    if state != PrecompileState::None {
        push_icon(out, state, game);
    }
}

pub(crate) fn reason_text(reason: Option<StaleReason>) -> &'static str {
    match reason {
        Some(StaleReason::DriverChanged) => "Graphics driver changed",
        Some(StaleReason::GpuChanged) => "Different GPU",
        Some(StaleReason::GameUpdated) => "Game updated",
        Some(StaleReason::ModsChanged) => "Mods changed",
        Some(StaleReason::EmulatorUpdated) => "Emulator updated",
        Some(StaleReason::CpuChanged) => "Different CPU",
        Some(StaleReason::SettingsChanged) => "Settings changed",
        Some(StaleReason::CacheMissing) => "Precompiled files missing",
        None => "Something changed",
    }
}

/// What the library says about a selected game that needs precompiling again
/// or failed.
pub(crate) fn library_note(preparation: &Preparation, title: u64) -> Option<String> {
    let game = game(preparation, title)?;
    match game.state {
        PrecompileState::Stale => {
            let reason = reason_text(game.reason);
            let mut rest = reason.chars();
            let first: String = rest
                .next()
                .into_iter()
                .flat_map(char::to_lowercase)
                .collect();
            Some(format!(
                "Needs precompiling again: {first}{}",
                rest.as_str()
            ))
        }
        PrecompileState::Failed => Some("Couldn't precompile".into()),
        _ => None,
    }
}

pub(crate) fn part_status(game: &PrecompileGame, part: Part) -> PartStatus {
    let status = |width, count, muted| PartStatus {
        width,
        count,
        muted,
    };
    if part == Part::Shaders && !PrecompileParts::supported(game.target).shaders {
        return status(0, Count::CompiledDuringPlay, true);
    }
    if !runs(game, part) || game.state == PrecompileState::Prepared {
        return status(100, Count::Precompiled, false);
    }
    match (game.state, progress(game, part)) {
        (PrecompileState::Running, Some(done)) if done >= 1.0 => {
            status(100, Count::Precompiled, false)
        }
        (PrecompileState::Running, Some(done)) => {
            status(percent(done), Count::Percent(percent(done)), false)
        }
        (PrecompileState::Running | PrecompileState::Queued, _) => status(0, Count::Waiting, true),
        (PrecompileState::Stale, _) => status(100, Count::NeedsAgain, true),
        _ => status(0, Count::NotFinished, true),
    }
}

/// The CPU code and Shaders rows, each with its bar and count.
pub(crate) fn write_rows(out: &mut String, game: &PrecompileGame) {
    out.push_str("<div class=\"prep-rows\">");
    for part in [Part::Cpu, Part::Shaders] {
        let PartStatus {
            width,
            count,
            muted,
        } = part_status(game, part);
        let class = match part {
            Part::Cpu => "cpu",
            Part::Shaders => "shaders",
        };
        let label = part.label();
        write!(
            out,
            "<div class=\"prep-row prep-row-{class}{}\"><span class=\"prep-label\">{label}</span>\
             <div class=\"bar\"><div class=\"fill\" style=\"width: {width}%\"></div></div>\
             <span class=\"prep-count\">",
            if muted { " muted" } else { "" }
        )
        .expect("String formatting");
        match count {
            Count::Precompiled => out.push_str("Precompiled"),
            Count::CompiledDuringPlay => out.push_str("Compiled during play"),
            Count::Percent(value) => write!(out, "{value}%").expect("String formatting"),
            Count::Waiting => out.push_str("Waiting"),
            Count::NeedsAgain => out.push_str("Needs precompiling again"),
            Count::NotFinished => out.push_str("Not finished"),
        }
        out.push_str("</span></div>");
    }
    out.push_str("</div>");
}

/// Why the details' game needs precompiling again, or that it failed.
pub(crate) fn write_reason(out: &mut String, preparation: &Preparation, title: u64) {
    let Some(game) = game(preparation, title) else {
        return;
    };
    match game.state {
        PrecompileState::Failed => out.push_str(
            "<p class=\"prep-reason failed\"><svg src=\"prep/failed.svg\" /><span>Couldn't precompile</span></p>",
        ),
        PrecompileState::Stale => {
            out.push_str("<p class=\"prep-reason\"><svg src=\"prep/stale.svg\" /><span>");
            push_escaped(out, reason_text(game.reason));
            // "to", not an arrow: the UI font has no arrow glyph.
            if let Some((before, after)) = &game.reason_detail
                && !before.is_empty()
                && !after.is_empty()
                && before != after
            {
                out.push_str(" (");
                push_escaped(out, before);
                out.push_str(" to ");
                push_escaped(out, after);
                out.push(')');
            }
            out.push_str("</span></p>");
        }
        _ => {}
    }
}

/// The details' precompile row: stop a job that runs or waits, else precompile.
pub(crate) fn action_label(state: Option<PrecompileState>) -> &'static str {
    match state {
        Some(PrecompileState::Running | PrecompileState::Queued) => "Stop precompiling",
        Some(
            PrecompileState::Stale
            | PrecompileState::Partial
            | PrecompileState::Failed
            | PrecompileState::Prepared,
        ) => "Precompile again",
        Some(PrecompileState::None) | None => "Precompile",
    }
}

/// The running job, then the queued ones.
pub(crate) fn jobs(preparation: &Preparation) -> Vec<u64> {
    let mut jobs: Vec<u64> = preparation.running.into_iter().collect();
    for &title in &preparation.queue {
        if !jobs.contains(&title) {
            jobs.push(title);
        }
    }
    jobs
}

/// The game's catalog name, or what stands for an unknown one.
pub(crate) fn name(preparation: &Preparation, title: u64) -> &str {
    game(preparation, title)
        .map(|game| game.name.as_str())
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("Unknown game")
}

/// A job row's status: the running part and its percent, or what is queued.
pub(crate) fn write_job_status(out: &mut String, game: Option<&PrecompileGame>) {
    let Some(game) = game else {
        out.push_str("Queued");
        return;
    };
    if game.state == PrecompileState::Running {
        let part = if runs(game, Part::Cpu)
            && (game.cpu.unwrap_or(0.0) < 1.0 || !runs(game, Part::Shaders))
        {
            Part::Cpu
        } else {
            Part::Shaders
        };
        match progress(game, part) {
            Some(done) => {
                write!(out, "{} · {}%", part.label(), percent(done)).expect("String formatting")
            }
            None => out.push_str("Starting…"),
        }
        return;
    }
    out.push_str(match (runs(game, Part::Cpu), runs(game, Part::Shaders)) {
        (true, false) => "Queued · CPU code only",
        (false, true) => "Queued · shaders only",
        _ => "Queued",
    });
}

/// The Precompile page's job row.
pub(crate) fn write_job(out: &mut String, preparation: &Preparation, title: u64) {
    let game = game(preparation, title);
    let running = game.filter(|game| game.state == PrecompileState::Running);
    out.push_str("<div class=\"control prep-job\">");
    match running {
        Some(game) => push_icon(out, game.state, game),
        None => out.push_str("<svg src=\"prep/queued.svg\" />"),
    }
    out.push_str("<span class=\"prep-job-name\">");
    push_escaped(out, name(preparation, title));
    out.push_str("</span><span class=\"prep-job-status\">");
    write_job_status(out, game);
    out.push_str("</span>");
    if let Some(game) = running {
        write!(
            out,
            "<span class=\"mini\"><span class=\"mini-fill\" style=\"width: {}%\"></span></span>",
            percent(overall(game))
        )
        .expect("String formatting");
    }
    out.push_str("</div>");
}

/// Whether a summary of the jobs tells that the queue is stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoppedQueue {
    Told,
    LeftOut,
}

/// "Queue stopped" or "1 precompiling", then "N queued"; empty without jobs.
pub(crate) fn job_summary(preparation: &Preparation, stopped: StoppedQueue) -> String {
    let queued = jobs(preparation).len() - usize::from(preparation.running.is_some());
    let first = if stopped == StoppedQueue::Told && preparation.paused {
        "Queue stopped"
    } else if preparation.running.is_some() {
        "1 precompiling"
    } else {
        ""
    };
    let queued = (queued > 0).then(|| format!("{queued} queued"));
    [
        Some(first.to_owned()).filter(|part| !part.is_empty()),
        queued,
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" · ")
}
