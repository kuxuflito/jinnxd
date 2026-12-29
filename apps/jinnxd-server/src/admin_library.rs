use crate::{
    catalog::{Catalog, DlcChoice, Error, ReleaseChoices},
    html::escape,
    saves::Saves,
};
use jinnxd_local::{ObjectId, Release, SaveHistory, SaveOwner, Update};
use std::{collections::BTreeMap, fmt::Write, path::Path};

const UNTITLED_GAME: &str = "Untitled game";

pub(super) fn list(root: &Path, html: &mut String) -> Result<(), Error> {
    let library = Catalog::new(root.to_owned()).library()?;
    if library.releases.is_empty() {
        html.push_str("<p>No games in the Library.</p>");
        return Ok(());
    }

    let mut by_game: BTreeMap<(_, Option<&ObjectId>), Vec<&Release>> = BTreeMap::new();
    for release in &library.releases {
        let standalone = (release.application_id == 0).then_some(&release.id);
        by_game
            .entry((release.application_id, standalone))
            .or_default()
            .push(release);
    }
    let mut games: Vec<_> = by_game.into_values().collect();
    games.sort_by_cached_key(|releases| releases[0].name.to_lowercase());
    for releases in games {
        let game = releases[0];
        html.push_str("<section class=\"game\"><header class=\"game-heading\">");
        cover(html, game);
        html.push_str("<div><h2>");
        escape(html, present(&game.name, UNTITLED_GAME));
        html.push_str("</h2>");
        if game.application_id != 0 {
            write!(html, "<code>{:016x}</code>", game.application_id)
                .expect("writing to a String cannot fail");
        }
        html.push_str("</div></header>");
        release_table(html, &releases);
        html.push_str("</section>");
    }
    Ok(())
}

pub(super) fn release_heading(html: &mut String, release: &Release) {
    html.push_str("<header class=\"game-heading\">");
    cover(html, release);
    html.push_str("<h1>");
    escape(html, present(&release.name, UNTITLED_GAME));
    html.push_str("</h1></header>");
}

pub(super) fn details(
    root: &Path,
    release: &Release,
    releases: &[Release],
    html: &mut String,
) -> Result<(), Error> {
    let histories = Saves::new(root).histories(release.application_id)?;

    selected_content(html, release);
    let related: Vec<_> = releases
        .iter()
        .filter(|other| {
            release.application_id != 0
                && other.application_id == release.application_id
                && other.id != release.id
        })
        .collect();
    if !related.is_empty() {
        html.push_str("<section><h2>Other Library entries</h2>");
        release_table(html, &related);
        html.push_str("</section>");
    }
    save_histories(html, release.application_id, &histories);
    Ok(())
}

fn present<'a>(value: &'a str, fallback: &'static str) -> &'a str {
    let value = value.trim();
    if value.is_empty() { fallback } else { value }
}

fn cover(html: &mut String, release: &Release) {
    if release.thumbnail.is_some() {
        let id = &release.id;
        write!(
            html,
            r#"<img class="cover" src="/library/{id}/cover" width="64" height="64" loading="lazy" alt="">"#,
        )
        .expect("writing to a String cannot fail");
    }
}

fn update_source(release: &Release) -> &'static str {
    let content = &release.content;
    let update = &content.update;
    match update {
        Update::BaseOnly => "None",
        Update::Bundled => "Bundled",
        Update::Versioned { package, .. } if package == &content.base => "Bundled",
        Update::Package(_) | Update::Versioned { .. } => "Separate package",
    }
}

fn release_table(html: &mut String, releases: &[&Release]) {
    html.push_str(
        r#"<table class="library-table"><thead><tr><th>Version</th><th>Update</th><th>DLC</th><th>Content</th></tr></thead><tbody>"#,
    );
    for release in releases {
        let id = &release.id;
        let update = update_source(release);
        let add_ons: usize = release
            .content
            .add_ons
            .iter()
            .map(|group| group.contents.len())
            .sum();
        write!(html, r#"<tr><th scope="row"><a href="/library/{id}">"#)
            .expect("writing to a String cannot fail");
        escape(html, present(&release.version, "Unknown"));
        if matches!(release.content.update, Update::BaseOnly) && add_ons == 0 {
            html.push_str(" <small>Base</small>");
        }
        write!(
            html,
            r#"</a></th><td>{update}</td><td>{add_ons}</td><td><a class="content-link" href="/library/{id}#release-content">Choose version and DLC</a></td></tr>"#,
        )
        .expect("writing to a String cannot fail");
    }
    html.push_str("</tbody></table>");
}

fn selected_content(html: &mut String, release: &Release) {
    let content = &release.content;
    let base = content.base.filename();
    let update = update_source(release);
    let id = &release.id;
    let title = release.application_id;
    let index = release.program_index;
    html.push_str("<section><h2>Release details</h2><dl class=\"metadata\"><dt>Version</dt><dd>");
    escape(html, present(&release.version, "Unknown"));
    html.push_str("</dd>");
    if !release.publisher.trim().is_empty() {
        html.push_str("<dt>Publisher</dt><dd>");
        escape(html, &release.publisher);
        html.push_str("</dd>");
    }
    write!(
        html,
        "<dt>Release ID</dt><dd><code>{id}</code></dd>\
         <dt>Application ID</dt><dd><code>{title:016x}</code></dd>\
         <dt>Program index</dt><dd>{index}</dd>\
         <dt>Base package</dt><dd><code>{base}</code></dd>\
         <dt>Update</dt><dd>{update}</dd>",
    )
    .expect("writing to a String cannot fail");
    if let Some(package) = content
        .update
        .package(&content.base)
        .filter(|package| *package != &content.base)
    {
        let filename = package.filename();
        write!(
            html,
            "<dt>Update package</dt><dd><code>{filename}</code></dd>"
        )
        .expect("writing to a String cannot fail");
    }
    html.push_str("</dl>");

    if !content.add_ons.is_empty() {
        html.push_str(
            r#"<details><summary>Included DLC packages</summary><table class="library-table"><thead><tr><th>Title ID</th><th>Package</th></tr></thead><tbody>"#,
        );
        for group in &content.add_ons {
            let filename = group.package.filename();
            for add_on in &group.contents {
                write!(
                    html,
                    "<tr><th scope=\"row\"><code>{:016x}</code></th><td><code>{filename}</code></td></tr>",
                    add_on.title_id,
                )
                .expect("writing to a String cannot fail");
            }
        }
        html.push_str("</tbody></table></details>");
    }
    html.push_str("</section>");
}

pub(super) fn write_choices(
    html: &mut String,
    release: &Release,
    choices: Option<&ReleaseChoices>,
) {
    html.push_str(r#"<section id="release-content"><h2>Game version and DLC</h2>"#);
    let Some(choices) = choices else {
        html.push_str("<p>Content choices could not be loaded.</p></section>");
        return;
    };
    if choices.unavailable_packages != 0 {
        html.push_str("<p>Some stored packages could not be inspected.</p>");
    }
    if choices.updates.is_empty()
        && choices.dlc.is_empty()
        && matches!(release.content.update, Update::BaseOnly)
        && release.content.add_ons.is_empty()
    {
        html.push_str("<p>The base game is the only available choice.</p></section>");
        return;
    }
    let id = &release.id;
    let current = choices
        .current_update(&release.content)
        .map(|choice| choice.value());
    let checked = if matches!(release.content.update, Update::BaseOnly) {
        " checked"
    } else {
        ""
    };
    write!(
        html,
        r#"<form class="content-picker" method="post" action="/library/{id}/publish"><fieldset><legend>Game version</legend><label class="content-choice"><input type="radio" name="update" value="base" required{checked}><span>Base game"#,
    )
    .expect("writing to a String cannot fail");
    if !choices.base_version.trim().is_empty() {
        html.push_str(" · ");
        escape(html, &choices.base_version);
    }
    html.push_str("</span></label>");
    let mut updates = choices.updates.iter().collect::<Vec<_>>();
    updates.sort_by_key(|choice| std::cmp::Reverse(choice.version));
    for choice in updates {
        let value = choice.value();
        let checked = if current.as_ref() == Some(&value) {
            " checked"
        } else {
            ""
        };
        write!(
            html,
            r#"<label class="content-choice"><input type="radio" name="update" value="{value}"{checked}><span>"#,
        )
        .expect("writing to a String cannot fail");
        escape(html, present(&choice.label, "Unknown version"));
        if choices
            .updates
            .iter()
            .any(|other| other.label == choice.label && other.version != choice.version)
        {
            write!(html, " · {}", choice.version).expect("writing to a String cannot fail");
        }
        if choice.package == release.content.base {
            html.push_str(" · bundled update");
        } else {
            html.push_str(" · separate package");
            if choices
                .updates
                .iter()
                .any(|other| other.version == choice.version && other.package != choice.package)
            {
                let id = choice.package.object.id.to_string();
                write!(html, " {}.{}", &id[..8], choice.package.format.extension())
                    .expect("writing to a String cannot fail");
            }
        }
        html.push_str("</span></label>");
    }
    html.push_str("</fieldset>");
    write_dlc_choices(html, release, choices);
    html.push_str(r#"<p class="content-hint">Add this combination as a Library entry for your paired clients.</p><button class="primary" type="submit">Add to Library</button></form></section>"#);
}

fn write_dlc_choices(html: &mut String, release: &Release, choices: &ReleaseChoices) {
    if choices.dlc.is_empty() {
        return;
    }
    html.push_str("<fieldset><legend>DLC</legend>");
    for (title, packages) in &choices.dlc {
        let number = title & 0xfff;
        let selected = |choice: &DlcChoice| {
            release.content.add_ons.iter().any(|group| {
                group.package == choice.package && group.contents.contains(&choice.content)
            })
        };
        if let [choice] = packages.as_slice() {
            let checked = if selected(choice) { " checked" } else { "" };
            let value = choice.value();
            write!(
                html,
                r#"<label class="content-choice"><input type="checkbox" name="dlc" value="{value}"{checked}><span>DLC {number} <small><code>{title:016x}</code></small></span></label>"#,
            )
            .expect("writing to a String cannot fail");
            continue;
        }
        write!(
            html,
            r#"<label>DLC {number} <code>{title:016x}</code><select name="dlc"><option value="">Disabled</option>"#,
        )
        .expect("writing to a String cannot fail");
        for choice in packages {
            let selected = if selected(choice) { " selected" } else { "" };
            let value = choice.value();
            write!(html, r#"<option value="{value}"{selected}>"#)
                .expect("writing to a String cannot fail");
            escape(html, &choice.package.filename());
            html.push_str(" · ");
            escape(html, &choice.content.path);
            html.push_str("</option>");
        }
        html.push_str("</select></label>");
    }
    html.push_str("</fieldset>");
}

fn save_histories(html: &mut String, title: u64, histories: &[(SaveOwner, SaveHistory)]) {
    html.push_str("<section><h2>Save history</h2>");
    if histories.is_empty() {
        html.push_str("<p>No saves have been uploaded for this game.</p>");
    } else if title == 0 {
        html.push_str("<p>Releases without an application ID share these save histories.</p>");
    }
    for (owner, history) in histories {
        save_history(html, owner, history);
    }
    html.push_str("</section>");
}

fn save_history(html: &mut String, owner: &SaveOwner, history: &SaveHistory) {
    html.push_str("<details class=\"save-owner\" open><summary>");
    match owner {
        SaveOwner::Profile(profile) => {
            write!(html, "Profile <code>{profile}</code>")
                .expect("writing to a String cannot fail");
        }
        SaveOwner::Device => html.push_str("Device save"),
    }
    html.push_str(
        r#"</summary><table class="library-table"><thead><tr><th>Revision</th><th>Parent revision</th><th>Status</th></tr></thead><tbody>"#,
    );
    for revision in history.revisions.iter().rev() {
        let (class, status) = if history.current.as_ref() == Some(&revision.id) {
            ("save-current", "Current")
        } else if revision.committed {
            ("save-previous", "Previous")
        } else {
            ("save-conflict", "Retained conflict")
        };
        let id = &revision.id;
        write!(html, "<tr><th scope=\"row\"><code>{id}</code></th><td>")
            .expect("writing to a String cannot fail");
        match &revision.parent {
            Some(parent) => {
                write!(html, "<code>{parent}</code>").expect("writing to a String cannot fail")
            }
            None => html.push_str("None"),
        }
        write!(html, "</td><td class=\"{class}\">{status}</td></tr>")
            .expect("writing to a String cannot fail");
    }
    html.push_str("</tbody></table></details>");
}
