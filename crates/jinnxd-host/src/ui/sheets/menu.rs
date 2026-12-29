//! The emulator's menu, and the search, exit and server screens it opens.
use super::{
    Context, Effect, Sheet, Sheets,
    markup::{Item, Panel, Shown, push_icon_control},
};
use crate::{
    frontend::{
        editor::{EditorOptions, MAXIMUM_BYTES, TextEditor},
        services::{Command, LocalServer, LocalServers, Screen, ServerAddress},
    },
    ui::{
        FrontendAction,
        focus::{Ends, step},
        hints::Device,
        input::Action,
        keyboard::{Keyboard, Labels, Typed},
        library::LibraryQuery,
        markup::{ActionIcon, push_escaped, spaced},
        prompts::Prompts,
    },
};
use jinnxd_content::GuestTarget;

/// The rows, in order: two on each line, and Exit on its own.
pub(super) const SETTINGS: usize = 0;
pub(super) const CONTROLLERS: usize = 1;
pub(super) const USERS: usize = 2;
pub(super) const FULL_SCREEN: usize = 3;
pub(super) const SEARCH: usize = 4;
pub(super) const CONSOLE: usize = 5;
pub(super) const REFRESH: usize = 6;
pub(super) const FOLDERS: usize = 7;
pub(super) const PROBLEMS: usize = 8;
pub(super) const PRECOMPILE: usize = 9;
pub(super) const TRIM_GAMES: usize = 10;
pub(super) const LOCAL_SERVERS: usize = 11;
pub(super) const EXIT: usize = 12;
/// The first row under the gap between the emulator's rows and the library's.
const LIBRARY_ROWS: usize = SEARCH;

/// The rows of the question before jinnxd closes with a game running.
const CONFIRM_EXIT: usize = 0;
const CANCEL_EXIT: usize = 1;

/// The row that `action` moves to from `focus`.
fn menu_step(focus: usize, action: Action) -> usize {
    match (action, focus) {
        (Action::Left | Action::Right, EXIT) => EXIT,
        (Action::Left | Action::Right, _) => focus ^ 1,
        (Action::Down, EXIT) => SETTINGS,
        (Action::Down, _) => (focus + 2).min(EXIT),
        (Action::Up, EXIT) => TRIM_GAMES,
        (Action::Up, _) => focus.checked_sub(2).unwrap_or(EXIT),
        _ => focus,
    }
}

/// The longest query the search keyboard takes, in UTF-16 units as the
/// editor counts them, with no byte cap.
const QUERY_LENGTH: usize = 80;
const SERVER_ADDRESS_LENGTH: usize = 270;
const FINGERPRINT_LENGTH: usize = 64;

impl Sheets {
    pub(in crate::ui) fn open_menu(&mut self) {
        self.sheet = Some(Sheet::Menu { focus: SETTINGS });
    }
    /// Sends `query` and keeps it once the services have it, so the rows
    /// and the shown games never disagree.
    fn set_query(&mut self, query: LibraryQuery, context: &mut Context) {
        if context.send(Command::LibraryQuery(query.clone())) {
            self.query = query;
        }
    }
    /// A precompile job runs: a scan would wait for the library it holds.
    fn refresh_disabled(&self) -> bool {
        self.preparation.running.is_some()
    }
    pub(super) fn act_menu(
        &mut self,
        focus: usize,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        match action {
            Action::Back | Action::Menu => return None,
            Action::Details => {
                if let Some(entry) = context.library.selected_entry() {
                    self.open_details(entry.clone());
                    return None;
                }
            }
            _ => {}
        }
        let focus = menu_step(focus, action);
        self.sheet = Some(Sheet::Menu { focus });
        if action != Action::Accept {
            return None;
        }
        match focus {
            SEARCH => self.open_search(),
            CONSOLE => {
                let query = LibraryQuery {
                    target: next_console(self.query.target),
                    ..self.query.clone()
                };
                self.set_query(query, context);
            }
            REFRESH if self.refresh_disabled() => {}
            REFRESH => {
                self.sheet = None;
                return Some(Effect::Refresh);
            }
            SETTINGS => {
                self.sheet = None;
                context.send(Command::Open(Screen::Settings { title: None }));
            }
            FOLDERS => return Some(Effect::Folders),
            PROBLEMS => self.sheet = Some(Sheet::Problems { focus: 0, page: 0 }),
            PRECOMPILE => self.sheet = Some(Sheet::Precompile { focus: 0 }),
            TRIM_GAMES => return Some(Effect::GameTools(None)),
            USERS => return Some(Effect::Users),
            CONTROLLERS => return Some(Effect::Controllers),
            LOCAL_SERVERS => self.sheet = Some(Sheet::Servers { focus: 0 }),
            FULL_SCREEN => return Some(Effect::Frontend(FrontendAction::ToggleFullscreen)),
            EXIT if context.active.is_some() => {
                self.sheet = Some(Sheet::Exit { focus: CANCEL_EXIT });
            }
            EXIT => return Some(Effect::Frontend(FrontendAction::Exit)),
            _ => {}
        }
        None
    }
    pub(super) fn act_exit(&mut self, focus: usize, action: Action) -> Option<Effect> {
        self.sheet = Some(match action {
            Action::Up | Action::Down | Action::Left | Action::Right => {
                Sheet::Exit { focus: focus ^ 1 }
            }
            Action::Accept if focus == CONFIRM_EXIT => {
                self.sheet = Some(Sheet::Exit { focus });
                return Some(Effect::Frontend(FrontendAction::Exit));
            }
            Action::Accept | Action::Back => Sheet::Menu { focus: EXIT },
            _ => Sheet::Exit { focus },
        });
        None
    }
    pub(super) fn write_exit(out: &mut String, shown: &Shown, prompts: &Prompts) {
        out.push_str(
            "<div class=\"sheet launch-prompt\"><h1>Exit jinnxd?</h1><p class=\"launch-reason\">",
        );
        push_escaped(out, shown.active.map_or("A game", |game| &game.name));
        out.push_str(
            " is still running. Anything you haven't saved in the game will be lost.</p>\
             <div class=\"prep-actions\">",
        );
        push_icon_control(out, "", "Exit", ActionIcon::Exit);
        push_icon_control(out, "", "Cancel", ActionIcon::Back);
        out.push_str("</div><p class=\"modal-hint\">");
        prompts.write(out);
        out.push_str("</p></div>");
    }
    /// The keyboard starts with the query, which it typed, so the editor
    /// takes it.
    fn open_search(&mut self) {
        let options = EditorOptions {
            maximum: QUERY_LENGTH,
            maximum_bytes: MAXIMUM_BYTES,
            ..Default::default()
        };
        if let Ok(editor) = TextEditor::new(options, &self.query.text) {
            let labels = Labels {
                title: "Search your library".into(),
                subtitle: String::new(),
                guide: "Name or publisher".into(),
                submit: "Search".into(),
            };
            self.sheet = Some(Sheet::Search(Keyboard::new(editor, labels)));
        }
    }
    /// Submitting sets the query; either end closes to the library.
    pub(super) fn act_search(
        &mut self,
        mut keyboard: Keyboard,
        action: Action,
        context: &mut Context,
    ) -> Option<Effect> {
        match keyboard.act(action) {
            Some(Typed::Submit(text)) => {
                let query = LibraryQuery {
                    text,
                    ..self.query.clone()
                };
                self.set_query(query, context);
            }
            Some(Typed::Cancel) => {}
            None => self.sheet = Some(Sheet::Search(keyboard)),
        }
        None
    }
    pub(super) fn write_menu(&self, out: &mut String, focus: usize, shown: &Shown) {
        let problems = match shown.library.problems().len() {
            0 => String::new(),
            count => count.to_string(),
        };
        let console = self
            .query
            .target
            .map_or_else(|| "All".into(), |target| target.to_string());
        let key = shown
            .fullscreen_key
            .filter(|_| shown.device == Device::Keyboard)
            .map(spaced)
            .unwrap_or_default();
        let row = |icon, text, value| Item {
            icon,
            text,
            value,
            ..Default::default()
        };
        let items = [
            row(ActionIcon::Settings, "Settings", ""),
            row(ActionIcon::Controllers, "Controllers", ""),
            row(ActionIcon::Users, "Users", ""),
            row(ActionIcon::FullScreen, shown.fullscreen_label, key.as_str()),
            row(ActionIcon::Search, "Search", self.query.text.as_str()),
            row(ActionIcon::Handheld, "Console", console.as_str()),
            Item {
                disabled: self.refresh_disabled(),
                ..row(
                    ActionIcon::Refresh,
                    if shown.scanning {
                        "Cancel scan"
                    } else {
                        "Refresh"
                    },
                    "",
                )
            },
            row(ActionIcon::Folder, "Folders", ""),
            row(ActionIcon::Warning, "Problems", problems.as_str()),
            row(ActionIcon::Precompile, "Precompile", ""),
            row(ActionIcon::Trim, "Trim games", ""),
            row(ActionIcon::Servers, "Local servers", ""),
            row(ActionIcon::Exit, "Exit jinnxd", ""),
        ];
        let mut panel = Panel::new(focus, shown);
        out.push_str("<div class=\"panel menu\">");
        let (emulator, library) = items.split_at(LIBRARY_ROWS);
        let (library, exit) = library.split_at(EXIT - LIBRARY_ROWS);
        for group in [emulator, library, exit] {
            out.push_str("<div class=\"panel-group\">");
            for line in group.chunks(2) {
                panel.write_line(out, line);
            }
            out.push_str("</div>");
        }
        panel.write_hints(out);
        out.push_str("</div>");
    }

    pub(in crate::ui) fn servers_changed(&mut self, servers: LocalServers) {
        if let Some(Sheet::Servers { focus }) = &mut self.sheet {
            let previous = self.servers.nearby.len();
            *focus = match self.servers.nearby.get(*focus) {
                Some(selected) => servers
                    .nearby
                    .iter()
                    .position(|server| server.instance == selected.instance)
                    .unwrap_or(servers.nearby.len()),
                None => servers.nearby.len() + focus.saturating_sub(previous),
            };
        }
        self.servers = servers;
    }

    pub(in crate::ui) fn unpaired_server(&self) -> Option<&LocalServer> {
        if self.servers.pairing {
            return None;
        }
        self.servers.nearby.iter().find(|server| server.can_pair)
    }

    pub(in crate::ui) fn open_servers(&mut self) {
        let focus = self
            .servers
            .nearby
            .iter()
            .position(|server| server.can_pair)
            .unwrap_or(0);
        self.sheet = Some(Sheet::Servers { focus });
    }

    fn can_enter_server_address(&self) -> bool {
        !self.servers.paired && !self.servers.pairing
    }

    pub(super) fn act_servers(&mut self, focus: usize, action: Action) {
        let manual = self.servers.nearby.len();
        let rows = manual + 2;
        let focus = match action {
            Action::Back => {
                self.sheet = Some(Sheet::Menu {
                    focus: LOCAL_SERVERS,
                });
                return;
            }
            Action::Up => step(focus, rows, -1, Ends::Wrap),
            Action::Down => step(focus, rows, 1, Ends::Wrap),
            Action::Accept => {
                match self.servers.nearby.get(focus) {
                    Some(server) if !self.servers.pairing && server.can_pair => {
                        self.sheet = Some(Sheet::ServerIdentity {
                            server: server.clone(),
                            focus: 1,
                        });
                        return;
                    }
                    Some(_) => {}
                    None if focus == manual => {
                        if self.can_enter_server_address() {
                            self.sheet = Some(Sheet::ServerAddress(server_keyboard(
                                "Enter server address",
                                "HTTPS address shown on the server",
                                "Continue",
                                1,
                                SERVER_ADDRESS_LENGTH,
                            )));
                            return;
                        }
                    }
                    None => {
                        self.sheet = Some(Sheet::Menu {
                            focus: LOCAL_SERVERS,
                        });
                        return;
                    }
                }
                focus
            }
            _ => focus,
        };
        self.sheet = Some(Sheet::Servers { focus });
    }

    pub(super) fn write_servers(&self, out: &mut String, prompts: &Prompts) {
        out.push_str("<div class=\"sheet tools\"><h1>Local servers</h1>");
        if let Some(status) = &self.servers.status {
            out.push_str("<p>");
            push_escaped(out, status);
            out.push_str("</p>");
        } else if self.servers.paired {
            out.push_str("<p>Server paired.</p>");
        } else if self.servers.nearby.is_empty() {
            out.push_str("<p>Looking for local servers…</p>");
        }
        out.push_str("<div class=\"server-actions\">");
        for server in &self.servers.nearby {
            let classes = if self.servers.pairing || !server.can_pair {
                "scroll-row disabled row-disabled"
            } else {
                "scroll-row"
            };
            push_icon_control(
                out,
                classes,
                &format!("Pair with {}", server.name),
                ActionIcon::Servers,
            );
        }
        let manual = if self.can_enter_server_address() {
            "scroll-row"
        } else {
            "scroll-row disabled row-disabled"
        };
        push_icon_control(out, manual, "Enter server address", ActionIcon::Servers);
        push_icon_control(out, "scroll-row", "Back", ActionIcon::Back);
        out.push_str("</div><p class=\"modal-hint\">");
        prompts.write(out);
        out.push_str("</p></div>");
    }

    pub(super) fn act_server_identity(
        &mut self,
        server: LocalServer,
        focus: usize,
        action: Action,
        context: &mut Context,
    ) {
        let focus = match action {
            Action::Up | Action::Down => focus ^ 1,
            Action::Accept | Action::Back => {
                let selected = self
                    .servers
                    .nearby
                    .iter()
                    .position(|current| current.instance == server.instance);
                if action == Action::Accept && focus == 0 && selected.is_some() {
                    context.send(Command::PairServer {
                        address: ServerAddress::Nearby(server.instance),
                        fingerprint: server.fingerprint,
                    });
                }
                self.sheet = Some(Sheet::Servers {
                    focus: selected.unwrap_or(self.servers.nearby.len()),
                });
                return;
            }
            _ => focus,
        };
        self.sheet = Some(Sheet::ServerIdentity { server, focus });
    }

    pub(super) fn act_server_address(&mut self, mut keyboard: Keyboard, action: Action) {
        self.sheet = Some(match keyboard.act(action) {
            Some(Typed::Submit(address)) => Sheet::ServerFingerprint {
                address,
                keyboard: server_keyboard(
                    "Enter server fingerprint",
                    "Public-key fingerprint shown on the server",
                    "Pair",
                    FINGERPRINT_LENGTH,
                    FINGERPRINT_LENGTH,
                ),
            },
            Some(Typed::Cancel) => Sheet::Servers {
                focus: self.servers.nearby.len(),
            },
            None => Sheet::ServerAddress(keyboard),
        });
    }

    pub(super) fn act_server_fingerprint(
        &mut self,
        address: String,
        mut keyboard: Keyboard,
        action: Action,
        context: &mut Context,
    ) {
        self.sheet = Some(match keyboard.act(action) {
            Some(Typed::Submit(fingerprint)) => {
                if context.send(Command::PairServer {
                    address: ServerAddress::Manual(address.clone()),
                    fingerprint,
                }) {
                    Sheet::Servers {
                        focus: self.servers.nearby.len(),
                    }
                } else {
                    Sheet::ServerFingerprint { address, keyboard }
                }
            }
            Some(Typed::Cancel) => Sheet::Servers {
                focus: self.servers.nearby.len(),
            },
            _ => Sheet::ServerFingerprint { address, keyboard },
        });
    }

    pub(super) fn write_server_identity(
        &self,
        out: &mut String,
        server: &LocalServer,
        prompts: &Prompts,
    ) {
        out.push_str("<div class=\"sheet launch-prompt\"><h1>Confirm server identity</h1><p>");
        push_escaped(out, &server.endpoint);
        out.push_str("</p><p class=\"launch-reason\">Compare this fingerprint with the one shown on the server.</p><p>");
        let (first, second) = server
            .fingerprint
            .split_at_checked(32)
            .unwrap_or((&server.fingerprint, ""));
        push_escaped(out, first);
        out.push_str("</p><p>");
        push_escaped(out, second);
        out.push_str("</p><div class=\"prep-actions\">");
        push_icon_control(out, "", "Pair", ActionIcon::Check);
        push_icon_control(out, "", "Back", ActionIcon::Back);
        out.push_str("</div><p class=\"modal-hint\">");
        prompts.write(out);
        out.push_str("</p></div>");
    }
}

fn server_keyboard(
    title: &str,
    guide: &str,
    submit: &str,
    minimum: usize,
    maximum: usize,
) -> Keyboard {
    let editor = TextEditor::new(
        EditorOptions {
            minimum,
            maximum,
            maximum_bytes: maximum,
            ..Default::default()
        },
        "",
    )
    .expect("server pairing keyboard limits");
    Keyboard::new(
        editor,
        Labels {
            title: title.into(),
            subtitle: String::new(),
            guide: guide.into(),
            submit: submit.into(),
        },
    )
}

/// The console the Console row shows after `target`: every game, then each
/// console's games in turn.
fn next_console(target: Option<GuestTarget>) -> Option<GuestTarget> {
    match target {
        None => GuestTarget::ALL.first().copied(),
        Some(target) => GuestTarget::ALL
            .into_iter()
            .skip_while(|console| *console != target)
            .nth(1),
    }
}
