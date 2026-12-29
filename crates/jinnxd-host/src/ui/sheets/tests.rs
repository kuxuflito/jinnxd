use super::{
    prep::{self, Count, Part, PartStatus},
    *,
};
use crate::frontend::services::{
    Event, PrecompileGame, PrecompileParts, SendError, ServicePort, StaleReason,
};
use crate::ui::LibraryProblem;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Port {
    commands: Mutex<Vec<Command>>,
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.commands.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    fn take(&self) -> Vec<Command> {
        std::mem::take(&mut self.commands.lock().unwrap())
    }
}

fn entry(id: u64) -> Entry {
    Entry {
        path: format!("game-{id}.nsp").into(),
        application_id: id,
        name: format!("Game {id}"),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
/// The shader part of `id`'s job 7.
fn part(id: u64) -> ShaderPart {
    ShaderPart {
        entry: entry(id),
        job: 7,
    }
}
fn game(state: PrecompileState) -> PrecompileGame {
    PrecompileGame {
        name: String::new(),
        target: jinnxd_content::GuestTarget::Nx1,
        state,
        reason: None,
        reason_detail: None,
        parts: PrecompileParts {
            cpu: true,
            shaders: true,
        },
        cpu: None,
        shaders: None,
    }
}
fn preparation(
    games: &[(u64, PrecompileGame)],
    running: Option<u64>,
    queue: &[u64],
) -> Preparation {
    Preparation {
        games: games.iter().cloned().collect(),
        library_states: Default::default(),
        queue: queue.to_vec(),
        running,
        paused: false,
    }
}

struct Fixture {
    port: Arc<Port>,
    services: ServiceModel,
    sheets: Sheets,
    active: Option<Entry>,
    scanning: bool,
    library: Library,
    nx2_supported: bool,
}
impl Fixture {
    fn new() -> Self {
        let port = Arc::new(Port::default());
        Self {
            services: ServiceModel::new(port.clone()),
            port,
            sheets: Sheets::default(),
            active: None,
            scanning: false,
            library: Library::new(vec![], vec![]),
            nx2_supported: true,
        }
    }
    fn act(&mut self, action: Action) -> Option<Effect> {
        let mut context = Context {
            services: Some(&mut self.services),
            active: self.active.as_ref(),
            scanning: self.scanning,
            library: &self.library,
            nx2_supported: self.nx2_supported,
        };
        self.sheets.act(action, &mut context)
    }
    fn launch(&mut self, entry: Entry) -> Option<FrontendAction> {
        let mut context = Context {
            services: Some(&mut self.services),
            active: self.active.as_ref(),
            scanning: self.scanning,
            library: &self.library,
            nx2_supported: self.nx2_supported,
        };
        self.sheets.launch(entry, &mut context)
    }
    fn focus(&self) -> Option<usize> {
        match &self.sheets.sheet {
            Some(Sheet::Details(details)) => Some(details.focus),
            Some(Sheet::Prompt(prompt)) => Some(prompt.focus),
            Some(
                Sheet::SaveConflict { focus, .. }
                | Sheet::Precompile { focus }
                | Sheet::Menu { focus }
                | Sheet::Exit { focus }
                | Sheet::Servers { focus }
                | Sheet::ServerIdentity { focus, .. }
                | Sheet::Problems { focus, .. },
            ) => Some(*focus),
            Some(Sheet::Search(_) | Sheet::ServerAddress(_) | Sheet::ServerFingerprint { .. })
            | None => None,
        }
    }
    /// Moves to `row` of the open sheet; the menu's rows are in two columns.
    fn select(&mut self, row: usize) {
        while let Some(focus) = self.focus().filter(|&focus| focus != row) {
            let beside = self.sheets.menu_shown() && focus != menu::EXIT && focus % 2 != row % 2;
            self.act(if beside { Action::Right } else { Action::Down });
        }
    }
    fn prompt(&self) -> Option<PromptKind> {
        match &self.sheets.sheet {
            Some(Sheet::Prompt(prompt)) => Some(prompt.kind),
            _ => None,
        }
    }
}

#[test]
fn details_rows_wrap_and_open_their_pages() {
    let mut fixture = Fixture::new();
    fixture.sheets.open_details(entry(7));
    fixture.act(Action::Right);
    assert_eq!(fixture.focus(), Some(FAVORITE), "beside Play");
    fixture.act(Action::Up);
    assert_eq!(fixture.focus(), Some(TOOLS), "Up wraps to the last row");
    fixture.act(Action::Down);
    assert_eq!(fixture.focus(), Some(PLAY));
    fixture.select(SAVES);
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Saves(e)) if e.application_id == 7));
    assert!(
        fixture.sheets.over_library(),
        "Saves opens over the details"
    );
    for (row, open) in [(CONTENT, "content"), (MODS, "mods"), (TOOLS, "tools")] {
        while fixture.focus() != Some(row) {
            fixture.act(Action::Down);
        }
        let effect = fixture.act(Action::Accept);
        let opened = match effect {
            Some(Effect::Content(e, crate::frontend::services::GameContentPage::Updates)) => {
                ("content", e.application_id)
            }
            Some(Effect::Content(e, crate::frontend::services::GameContentPage::Mods)) => {
                ("mods", e.application_id)
            }
            Some(Effect::GameTools(Some(e))) => ("tools", e.application_id),
            other => panic!("{other:?}"),
        };
        assert_eq!(opened, (open, 7));
        assert_eq!(fixture.focus(), Some(row), "Details stays under the page");
    }
    // Game settings closes Details; its Back returns to the library.
    while fixture.focus() != Some(SETTINGS) {
        fixture.act(Action::Up);
    }
    fixture.act(Action::Accept);
    assert!(fixture.focus().is_none());
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Open(Screen::Settings { title: Some(e) })] if e.application_id == 7
    ));
}

#[test]
fn a_favorite_change_holds_the_details_until_its_answer() {
    let mut fixture = Fixture::new();
    fixture.sheets.open_details(entry(3));
    fixture.act(Action::Favorite);
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::SetFavorite {
            title: 3,
            favorite: true
        }]
    ));
    fixture.act(Action::Down);
    fixture.act(Action::Back);
    assert_eq!(fixture.focus(), Some(PLAY), "no input while saving");
    fixture.sheets.favorite_set(3, Ok(true)).unwrap();
    fixture.act(Action::Right);
    fixture.act(Action::Accept);
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::SetFavorite {
            title: 3,
            favorite: false
        }]
    ));
    fixture
        .sheets
        .favorite_set(3, Err("disk full".into()))
        .unwrap();
    let Some(Sheet::Details(details)) = &fixture.sheets.sheet else {
        panic!("details")
    };
    assert_eq!(details.error.as_deref(), Some("disk full"));
    assert!(
        details.entry.facts.favorite,
        "a failed change keeps the state"
    );
    fixture.act(Action::Back);
    assert!(fixture.focus().is_none());
    assert!(
        fixture.sheets.favorite_set(3, Err("full".into())).is_err(),
        "without the details the library shows the error"
    );
}

#[test]
fn precompile_row_follows_the_state_and_waits_out_a_scan() {
    let mut fixture = Fixture::new();
    fixture.sheets.open_details(entry(5));
    while fixture.focus() != Some(PRECOMPILE) {
        fixture.act(Action::Down);
    }
    fixture.scanning = true;
    fixture.act(Action::Accept);
    assert!(fixture.port.take().is_empty());
    fixture.scanning = false;
    fixture.act(Action::Accept);
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Prepare {
            title: 5,
            front: false,
            playing: false
        })]
    ));
    fixture.sheets.preparation_changed(preparation(
        &[(5, game(PrecompileState::Running))],
        Some(5),
        &[],
    ));
    fixture.sheets.shaders_started(&part(5));
    assert!(matches!(
        fixture.act(Action::Accept),
        Some(Effect::Frontend(FrontendAction::Stop))
    ));
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Remove(5))]
    ));
    // A game without a title ID has no precompile state.
    fixture.sheets.open_details(entry(0));
    while fixture.focus() != Some(PRECOMPILE) {
        fixture.act(Action::Down);
    }
    fixture.act(Action::Accept);
    assert!(fixture.port.take().is_empty());
    assert_eq!(
        prep::action_label(None),
        prep::action_label(Some(PrecompileState::None))
    );
    assert_ne!(
        prep::action_label(Some(PrecompileState::Queued)),
        prep::action_label(Some(PrecompileState::Failed))
    );
}

#[test]
fn stop_prompt_cancels_or_stops_the_queue_before_the_launch() {
    let mut fixture = Fixture::new();
    fixture.sheets.preparation_changed(preparation(
        &[(1, game(PrecompileState::Running))],
        Some(1),
        &[],
    ));
    assert!(fixture.launch(entry(2)).is_none());
    assert_eq!(fixture.prompt(), Some(PromptKind::StopPrecompiling));
    assert_eq!(fixture.focus(), Some(CANCEL));
    assert!(fixture.act(Action::Accept).is_none());
    assert!(fixture.focus().is_none());
    assert!(fixture.port.take().is_empty());

    fixture.launch(entry(2));
    fixture.act(Action::Right);
    assert_eq!(fixture.focus(), Some(STOP_AND_PLAY));
    let launched = fixture.act(Action::Accept);
    assert!(matches!(
        launched,
        Some(Effect::Frontend(FrontendAction::Launch(e))) if e.application_id == 2
    ));
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Pause)]
    ));
}

#[test]
fn stop_prompt_closes_when_the_job_ends_and_none_follows() {
    let mut fixture = Fixture::new();
    let running = (1, game(PrecompileState::Running));
    fixture
        .sheets
        .preparation_changed(preparation(std::slice::from_ref(&running), Some(1), &[3]));
    fixture.launch(entry(2));
    // Between two jobs the next one is still queued: the prompt stays.
    fixture
        .sheets
        .preparation_changed(preparation(&[], None, &[3]));
    assert_eq!(fixture.prompt(), Some(PromptKind::StopPrecompiling));
    fixture.sheets.preparation_changed(Preparation {
        paused: true,
        ..preparation(&[], None, &[3])
    });
    assert!(fixture.prompt().is_none());
}

#[test]
fn not_precompiled_prompt_queues_first_or_plays() {
    let mut fixture = Fixture::new();
    let stale = PrecompileGame {
        reason: Some(StaleReason::GameUpdated),
        ..game(PrecompileState::Stale)
    };
    fixture.sheets.preparation_changed(preparation(
        &[
            (4, stale),
            (6, game(PrecompileState::Partial)),
            (8, game(PrecompileState::Prepared)),
        ],
        None,
        &[],
    ));
    assert!(matches!(
        fixture.launch(entry(8)),
        Some(FrontendAction::Launch(_))
    ));
    assert!(
        fixture.port.take().is_empty(),
        "an idle queue is left alone"
    );

    fixture.launch(entry(4));
    assert_eq!(fixture.prompt(), Some(PromptKind::NotPrecompiled));
    assert_eq!(fixture.focus(), Some(PRECOMPILE_FIRST));
    assert!(fixture.act(Action::Accept).is_none());
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Prepare {
            title: 4,
            front: true,
            playing: false
        })]
    ));

    fixture.launch(entry(6));
    assert_eq!(fixture.prompt(), Some(PromptKind::NotPrecompiled));
    fixture.act(Action::Down);
    assert!(matches!(
        fixture.act(Action::Accept),
        Some(Effect::Frontend(FrontendAction::Launch(e))) if e.application_id == 6
    ));
    fixture.launch(entry(6));
    fixture.act(Action::Back);
    assert!(fixture.focus().is_none());
}

#[test]
fn precompile_page_removes_toggles_and_wraps() {
    let mut fixture = Fixture::new();
    fixture.sheets.preparation_changed(preparation(
        &[
            (1, game(PrecompileState::Running)),
            (2, game(PrecompileState::Queued)),
        ],
        Some(1),
        &[2],
    ));
    assert_eq!(prep::jobs(fixture.sheets.preparation()), [1, 2]);
    fixture.sheets.open_menu();
    fixture.select(menu::PRECOMPILE);
    fixture.act(Action::Accept);
    fixture.act(Action::Up);
    assert_eq!(fixture.focus(), Some(3), "Back is last and Up wraps to it");
    fixture.act(Action::Down);
    assert_eq!(fixture.focus(), Some(0));
    fixture.sheets.shaders_started(&part(1));
    assert!(matches!(
        fixture.act(Action::X),
        Some(Effect::Frontend(FrontendAction::Stop))
    ));
    fixture.act(Action::Down);
    assert!(
        fixture.act(Action::X).is_none(),
        "a queued job only leaves the queue"
    );
    assert!(matches!(
        fixture.port.take().as_slice(),
        [
            Command::Precompile(PrecompileCommand::Remove(1)),
            Command::Precompile(PrecompileCommand::Remove(2))
        ]
    ));
    fixture.act(Action::Down);
    assert!(matches!(
        fixture.act(Action::Accept),
        Some(Effect::Frontend(FrontendAction::Stop))
    ));
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Pause)]
    ));
    fixture.sheets.preparation_changed(Preparation {
        paused: true,
        ..preparation(&[], None, &[2])
    });
    assert_eq!(
        fixture.focus(),
        Some(2),
        "a shorter list keeps the focus in it"
    );
    fixture.act(Action::Up);
    assert!(fixture.act(Action::Accept).is_none());
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Precompile(PrecompileCommand::Resume)]
    ));
    fixture.act(Action::Down);
    fixture.act(Action::Accept);
    assert!(
        matches!(
            fixture.sheets.sheet,
            Some(Sheet::Menu {
                focus: menu::PRECOMPILE
            })
        ),
        "Back returns to the menu on its row"
    );
}

#[test]
fn part_status_and_ring_follow_the_parts_that_run() {
    let status = |width, count, muted| PartStatus {
        width,
        count,
        muted,
    };
    let running = PrecompileGame {
        cpu: Some(0.999),
        shaders: None,
        ..game(PrecompileState::Running)
    };
    assert_eq!(
        prep::part_status(&running, Part::Cpu),
        status(99, Count::Percent(99), false)
    );
    assert_eq!(
        prep::part_status(&running, Part::Shaders),
        status(0, Count::Waiting, true)
    );
    let done = PrecompileGame {
        cpu: Some(1.0),
        ..running.clone()
    };
    assert_eq!(
        prep::part_status(&done, Part::Cpu),
        status(100, Count::Precompiled, false)
    );
    let shaders_only = PrecompileGame {
        parts: PrecompileParts {
            cpu: false,
            shaders: true,
        },
        ..game(PrecompileState::Stale)
    };
    assert_eq!(
        prep::part_status(&shaders_only, Part::Cpu),
        status(100, Count::Precompiled, false)
    );
    assert_eq!(
        prep::part_status(&shaders_only, Part::Shaders),
        status(100, Count::NeedsAgain, true)
    );
    assert_eq!(
        prep::part_status(&game(PrecompileState::Partial), Part::Cpu),
        status(0, Count::NotFinished, true)
    );
    assert_eq!(
        prep::part_status(&game(PrecompileState::Queued), Part::Cpu),
        status(0, Count::Waiting, true)
    );
    // The ring averages the parts that run: (0.5 + 0) / 2 of 23 steps.
    let half = PrecompileGame {
        cpu: Some(0.5),
        shaders: Some(0.0),
        ..game(PrecompileState::Running)
    };
    assert_eq!(prep::ring_step(&half), 6);
    assert_eq!(
        prep::ring_step(&PrecompileGame {
            cpu: Some(1.0),
            shaders: Some(1.0),
            ..half
        }),
        23
    );
}

#[test]
fn details_pages_stack_and_shaders_stay_behind_library() {
    use crate::ui::{FrontendModel, FrontendUpdate, Library, frontend::Layer};
    #[derive(Default)]
    struct Port {
        commands: Mutex<Vec<Command>>,
        events: Mutex<std::collections::VecDeque<Event>>,
    }
    impl ServicePort for Port {
        fn try_send(&self, command: Command) -> Result<(), SendError> {
            self.commands.lock().unwrap().push(command);
            Ok(())
        }
        fn poll(&self) -> Option<Event> {
            self.events.lock().unwrap().pop_front()
        }
    }
    let port = Arc::new(Port::default());
    let mut model = FrontendModel::new(Library::new(vec![entry(1)], vec![]));
    model.connect(Some(port.clone()), None);
    model.act(Action::Details);
    assert_eq!(model.layer(), Layer::Sheet);
    // Down from Play goes to the row under it and the star.
    for _ in FAVORITE..SAVES {
        model.act(Action::Down);
    }
    model.act(Action::Accept);
    assert_eq!(model.layer(), Layer::Saves);
    model.act(Action::Back);
    assert_eq!(model.layer(), Layer::Sheet);

    model.update(FrontendUpdate::PreparingShaders(part(1)));
    model.update(FrontendUpdate::Attached(entry(1)));
    assert_eq!(model.layer(), Layer::Sheet, "the shader part shows no game");
    assert!(!model.pauses_game(), "the shader part is no game to pause");
    let progress = crate::ShaderProgress { done: 2, total: 8 };
    model.update(FrontendUpdate::PreparationProgress(progress));
    model.update(FrontendUpdate::PreparationFinished(Ok("done".into())));
    assert_eq!(model.layer(), Layer::Sheet);
    let commands = std::mem::take(&mut *port.commands.lock().unwrap());
    assert!(matches!(
        &commands[commands.len() - 2..],
        [
            Command::Precompile(PrecompileCommand::ShaderProgress { job: 7, progress: p }),
            Command::Precompile(PrecompileCommand::ShadersFinished { job: 7, result: Ok(()) })
        ] if *p == progress
    ));
}

/// The query each `Command::LibraryQuery` sent carries.
fn queries(port: &Port) -> Vec<LibraryQuery> {
    port.take()
        .into_iter()
        .filter_map(|command| match command {
            Command::LibraryQuery(query) => Some(query),
            _ => None,
        })
        .collect()
}

#[test]
fn menu_moves_in_two_columns_and_edits_the_session_query() {
    use jinnxd_content::GuestTarget;
    let mut fixture = Fixture::new();
    fixture.sheets.open_menu();
    let mut visit = |action| {
        fixture.act(action);
        fixture.focus().unwrap()
    };
    assert_eq!(visit(Action::Up), menu::EXIT, "Up from the first line");
    assert_eq!(visit(Action::Right), menu::EXIT, "it has its line alone");
    assert_eq!(visit(Action::Up), menu::TRIM_GAMES);
    assert_eq!(visit(Action::Right), menu::LOCAL_SERVERS);
    assert_eq!(visit(Action::Down), menu::EXIT);
    assert_eq!(visit(Action::Down), menu::SETTINGS);

    fixture.select(menu::CONSOLE);
    for _ in 0..3 {
        fixture.act(Action::Accept);
    }
    assert_eq!(fixture.focus(), Some(menu::CONSOLE), "the menu stays");
    let consoles: Vec<_> = queries(&fixture.port).iter().map(|q| q.target).collect();
    assert_eq!(
        consoles,
        [Some(GuestTarget::Nx1), Some(GuestTarget::Nx2), None]
    );
    fixture.act(Action::Accept);
    fixture.select(menu::SEARCH);
    fixture.act(Action::Accept);
    fixture
        .sheets
        .keyboard_mut()
        .expect("Search opens the keyboard")
        .input(&crate::input::Input::Text("zelda".into()));
    fixture.act(Action::Submit);
    assert!(
        fixture.sheets.sheet.is_none(),
        "submitting closes to the library"
    );
    let typed = queries(&fixture.port);
    assert_eq!(typed[1].text, "zelda");
    assert_eq!(
        typed[1].target,
        Some(GuestTarget::Nx1),
        "the search keeps the console"
    );
}

#[test]
fn exit_asks_first_while_a_game_runs() {
    let mut fixture = Fixture::new();
    fixture.sheets.open_menu();
    fixture.select(menu::EXIT);
    assert!(matches!(
        fixture.act(Action::Accept),
        Some(Effect::Frontend(FrontendAction::Exit))
    ));
    fixture.active = Some(entry(1));
    assert!(fixture.act(Action::Accept).is_none());
    assert!(fixture.act(Action::Accept).is_none(), "Cancel comes first");
    assert_eq!(fixture.focus(), Some(menu::EXIT));
    fixture.act(Action::Accept);
    fixture.act(Action::Left);
    assert!(matches!(
        fixture.act(Action::Accept),
        Some(Effect::Frontend(FrontendAction::Exit))
    ));
}

#[test]
fn library_refresh_waits_for_job_and_screens_restore_row_focus() {
    let mut fixture = Fixture::new();
    fixture.sheets.preparation_changed(preparation(
        &[(1, game(PrecompileState::Running))],
        Some(1),
        &[],
    ));
    fixture.sheets.open_menu();
    fixture.select(menu::REFRESH);
    assert!(fixture.act(Action::Accept).is_none());
    assert_eq!(
        fixture.focus(),
        Some(menu::REFRESH),
        "inert while a job runs"
    );
    fixture.sheets.preparation_changed(Preparation::default());
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Refresh)));
    assert!(fixture.focus().is_none());

    fixture.sheets.open_menu();
    fixture.select(menu::FOLDERS);
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Folders)));
    assert_eq!(
        fixture.focus(),
        Some(menu::FOLDERS),
        "Folders opens over the sheet"
    );
    fixture.select(menu::USERS);
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Users)));
    assert_eq!(
        fixture.focus(),
        Some(menu::USERS),
        "Users opens over the sheet"
    );
    fixture.select(menu::PROBLEMS);
    fixture.act(Action::Accept);
    fixture.act(Action::Back);
    assert_eq!(fixture.focus(), Some(menu::PROBLEMS));
    fixture.select(menu::SETTINGS);
    fixture.act(Action::Accept);
    assert!(matches!(
        fixture.port.take().as_slice(),
        [Command::Open(Screen::Settings { title: None })]
    ));
    assert!(fixture.focus().is_none(), "Settings returns to the library");
}

#[test]
fn problems_page_through_long_problems_and_offer_the_scan() {
    let mut fixture = Fixture::new();
    let problem = |location: &str, reason: &str| LibraryProblem {
        location: location.into(),
        reason: reason.into(),
    };
    // The reason, a blank line and eight 40-grapheme lines: two pages.
    let long = "x".repeat(300);
    let problems = vec![
        problem("/games/a.nsp", "Unreadable."),
        problem(&long, "Unreadable."),
        problem("/games/c.xci", "No base game."),
    ];
    fixture.library = Library::new(vec![], problems.clone());
    let page = |fixture: &Fixture| match fixture.sheets.sheet {
        Some(Sheet::Problems { page, .. }) => page,
        _ => panic!("Problems is not open"),
    };
    fixture.sheets.open_menu();
    fixture.select(menu::PROBLEMS);
    fixture.act(Action::Accept);
    fixture.select(problems::PREVIOUS);
    fixture.act(Action::Accept);
    assert_eq!(page(&fixture), 0, "Previous does nothing on the first page");
    fixture.act(Action::Right);
    for _ in 0..5 {
        fixture.act(Action::Accept);
    }
    assert_eq!(page(&fixture), 3, "four pages; Next stops on the last");
    // Down from Back wraps to Retry.
    fixture.act(Action::Down);
    fixture.act(Action::Down);
    assert_eq!(fixture.focus(), Some(problems::RETRY));
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Refresh)));
    fixture.act(Action::Right);
    assert!(matches!(fixture.act(Action::Accept), Some(Effect::Folders)));
    // A shorter list keeps the page within it.
    fixture.library = Library::new(vec![], problems[..1].to_vec());
    fixture.select(problems::NEXT);
    fixture.act(Action::Accept);
    assert_eq!(page(&fixture), 0);
}

#[test]
fn unsupported_switch2_game_opens_details_only() {
    let mut fixture = Fixture::new();
    fixture.nx2_supported = false;
    let nx2 = Entry {
        target: jinnxd_content::GuestTarget::Nx2,
        ..entry(42)
    };
    assert!(fixture.launch(nx2.clone()).is_none());
    assert_eq!(
        fixture.sheets.details_entry().map(|e| e.application_id),
        Some(42)
    );
    assert!(fixture.act(Action::Accept).is_none());
    fixture.select(PRECOMPILE);
    fixture.act(Action::Accept);
    assert!(fixture.port.take().is_empty());

    assert!(matches!(
        fixture.launch(entry(1)),
        Some(FrontendAction::Launch(e)) if e.application_id == 1
    ));
}
