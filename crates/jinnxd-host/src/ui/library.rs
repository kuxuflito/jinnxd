//! The library: the games the session's query shows, in three lists shown as
//! rows of tiles.
use crate::frontend::services::{LibraryScan, highlight::highlight};
use crate::{ConfirmedLaunch, LaunchHistory};
use jinnxd_content::GuestTarget;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

mod badges;
pub(super) mod card;
mod launch;
mod lists;
mod motion;
pub(super) mod tiles;
pub(super) use badges::DriverBadge;
pub(crate) use launch::{Departure, LaunchTile, TilePlace};
pub(super) use lists::List;
use lists::{LISTS, Row, initial};
pub use motion::MotionEffects;
use motion::{Motion, Released};

/// A game's registered artwork.
#[derive(Clone, Debug)]
pub(super) struct Artwork {
    /// The texture's name in the UI session.
    pub(super) texture: String,
    pub(super) pixels: Arc<jinnxd_rmlui::Texture>,
    /// The artwork's strongest colour, at full brightness.
    pub(super) colour: [u8; 3],
}

/// The highlight colour of a game without artwork.
const PLAIN_HIGHLIGHT: [u8; 3] = [0xc9, 0xca, 0xd1];
/// The most games whose artwork one request asks for.
const ARTWORK_REQUEST: usize = 24;
/// The games out of view on each side of the shown list whose artwork stays.
const ARTWORK_MARGIN: usize = 4;

/// The wheel movement, in dp, that moves the selection by one game.
const WHEEL_STEP: f32 = 40.;

/// What the window shows of the library, which decides the artwork it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Place {
    list: List,
    /// The place of each list's selected game.
    selected: [usize; LISTS],
    /// The tiles on each side of the selected one.
    neighbours: usize,
}

/// A movement along the shown list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Move {
    Previous,
    Next,
    PreviousPage,
    NextPage,
    PreviousLetter,
    NextLetter,
    First,
    Last,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Entry {
    #[serde(with = "entry_path")]
    pub path: PathBuf,
    pub application_id: u64,
    pub name: String,
    pub publisher: String,
    pub display_version: String,
    pub file_size: u64,
    /// The file carries an update for the game, which applies while no update selection is
    /// saved.
    pub own_update: bool,
    /// The console the game is made for.
    pub target: GuestTarget,
    /// Boxed, so an event that names a game stays small.
    #[serde(skip)]
    pub facts: Box<TitleFacts>,
}

/// What the game's own records say about it, read when the catalog is
/// published.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleFacts {
    pub favorite: bool,
    pub played_seconds: u64,
    /// Microseconds since the Unix epoch.
    pub last_played: Option<i64>,
    /// The game has its own settings file.
    pub custom_settings: bool,
    /// The game starts in TV mode rather than handheld mode.
    pub docked: bool,
    /// The names of the enabled mods.
    pub mods: Vec<String>,
    /// The number of enabled DLC.
    pub dlc: usize,
    /// The number of enabled cheats.
    pub cheats: usize,
}

/// The part of a game's name it is sorted by: a leading "The" does not count.
pub fn sort_name(name: &str) -> &str {
    let name = name.trim_start();
    match name.get(..4) {
        Some(article) if article.eq_ignore_ascii_case("the ") => name[4..].trim_start(),
        _ => name,
    }
}

/// Which catalog games the library shows. It lasts for the session; every
/// start begins with the default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibraryQuery {
    /// Matched against the name, the publisher and the title id.
    pub text: String,
    /// The console whose games show; `None` shows every game.
    pub target: Option<GuestTarget>,
}

/// A game file or folder the library scan could not read.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct LibraryProblem {
    /// The file or folder.
    pub location: String,
    /// Why it could not be read.
    pub reason: String,
}

mod entry_path {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::{
        ffi::OsString,
        path::{Path, PathBuf},
    };

    pub(super) fn serialize<S: Serializer>(path: &Path, serializer: S) -> Result<S::Ok, S::Error> {
        path.as_os_str().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<PathBuf, D::Error> {
        OsString::deserialize(deserializer).map(PathBuf::from)
    }
}

/// A running library scan as the library shows it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scan {
    pub(crate) progress: LibraryScan,
    /// Refresh or F5 asked the scan to stop; it ends at its next check.
    pub(crate) cancelling: bool,
}

#[derive(Clone, Debug)]
pub struct Library {
    /// The shown games, by name.
    entries: Vec<Entry>,
    problems: Vec<LibraryProblem>,
    /// The number of catalog games before the query.
    catalog_size: usize,
    /// A catalog game needs console keys; true until the services mark it.
    needs_keys: bool,
    query: LibraryQuery,
    rows: [Row; LISTS],
    list: List,
    motion: Motion,
    /// Wheel movement that has not made a step yet, in dp.
    wheel: f32,
    /// The width of the row, in dp.
    width: f32,
    /// By catalog path, then application id; looked up by borrowed keys.
    artwork: BTreeMap<PathBuf, BTreeMap<u64, Artwork>>,
    server_only: BTreeSet<PathBuf>,
    sync: BTreeMap<PathBuf, BTreeMap<u64, ReleaseSync>>,
    equivalent_paths: BTreeMap<PathBuf, (PathBuf, u64)>,
    launch_history: LaunchHistory,
    /// Counts the changes of what the tiles show besides their places.
    revision: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReleaseSync {
    pub pending: bool,
    pub conflict: bool,
}
impl Library {
    /// A whole catalog, by name.
    pub fn new(entries: Vec<Entry>, problems: Vec<LibraryProblem>) -> Self {
        let catalog_size = entries.len();
        Self::queried(entries, problems, catalog_size, LibraryQuery::default())
    }
    /// The games `query` shows of a catalog of `catalog_size` games, by name.
    pub fn queried(
        entries: Vec<Entry>,
        problems: Vec<LibraryProblem>,
        catalog_size: usize,
        query: LibraryQuery,
    ) -> Self {
        Self {
            rows: lists::rows(&entries),
            entries,
            problems,
            catalog_size,
            needs_keys: true,
            query,
            list: List::Recent,
            motion: Motion::default(),
            wheel: 0.,
            width: super::view::LAYOUT_WIDTH,
            artwork: BTreeMap::new(),
            server_only: BTreeSet::new(),
            sync: BTreeMap::new(),
            equivalent_paths: BTreeMap::new(),
            launch_history: LaunchHistory::default(),
            revision: 0,
        }
    }
    /// Marks whether a game of the whole catalog, shown or not, needs
    /// console keys.
    pub fn mark_needs_keys(&mut self, needed: bool) {
        self.needs_keys = needed;
    }
    /// The library may need keys: it has a game that needs them, or no
    /// games, or files it could not read.
    pub(super) fn needs_keys(&self) -> bool {
        self.catalog_size == 0 || !self.problems.is_empty() || self.needs_keys
    }
    pub fn with_launch_history(mut self, history: LaunchHistory) -> Self {
        self.launch_history = history;
        self
    }
    pub(super) fn record_launch(&mut self, launch: &ConfirmedLaunch) {
        self.launch_history.record(launch);
    }
    /// Takes a newer library. The shown list stays, and each list keeps its
    /// selected game, or its place when the game is gone.
    pub fn replace(&mut self, mut library: Library) {
        library.list = self.list;
        library.width = self.width;
        library.motion = std::mem::take(&mut self.motion);
        for &list in List::ALL {
            let previous = &self.rows[list as usize];
            let kept = previous.selected().and_then(|index| {
                let index = library.same_game(self, &self.entries[index])?;
                library.rows[list as usize]
                    .games
                    .iter()
                    .position(|&game| game == index)
            });
            let row = &mut library.rows[list as usize];
            row.at = kept.unwrap_or_else(|| previous.at.min(row.games.len().saturating_sub(1)));
            library
                .motion
                .shift(list, row.at as isize - previous.at as isize);
            library.motion.clamp(list, row.games.len());
        }
        library.artwork = std::mem::take(&mut self.artwork);
        library.launch_history = std::mem::take(&mut self.launch_history);
        library.revision = self.revision + 1;
        *self = library;
        self.retain_artwork();
    }
    /// The index of `entry` of the library `previous`: the same title of the
    /// same file, or of its copy on this computer or on a server.
    fn same_game(&self, previous: &Library, entry: &Entry) -> Option<usize> {
        let id = entry.application_id;
        let index = |path: &Path| {
            self.entries
                .iter()
                .position(|entry| entry.path == path && entry.application_id == id)
        };
        index(&entry.path).or_else(|| {
            let local = self
                .equivalent_paths
                .get(&entry.path)
                .filter(|(_, title)| *title == id)
                .map(|(local, _)| local);
            index(local.or_else(|| {
                previous
                    .equivalent_paths
                    .iter()
                    .find(|(_, (local, title))| *local == entry.path && *title == id)
                    .map(|(remote, _)| remote)
            })?)
        })
    }
    pub fn mark_server_only(&mut self, paths: BTreeSet<PathBuf>) {
        self.server_only = paths;
    }
    pub(super) fn needs_download(&self, path: &Path) -> bool {
        self.server_only.contains(path)
    }
    pub fn mark_sync(&mut self, releases: BTreeMap<PathBuf, BTreeMap<u64, ReleaseSync>>) {
        self.sync = releases;
    }
    pub fn mark_equivalent_paths(&mut self, paths: BTreeMap<PathBuf, (PathBuf, u64)>) {
        self.equivalent_paths = paths;
    }
    fn release_sync(&self, entry: &Entry) -> Option<&ReleaseSync> {
        self.sync.get(&entry.path)?.get(&entry.application_id)
    }
    pub(super) fn supports_sync(&self, entry: &Entry) -> bool {
        self.release_sync(entry).is_some()
    }
    pub(super) fn save_conflict(&self, entry: &Entry) -> bool {
        self.release_sync(entry).is_some_and(|state| state.conflict)
    }
    pub(super) fn driver_badges(&self, entry: &Entry) -> impl Iterator<Item = DriverBadge> {
        badges::drivers(
            self.launch_history
                .paths_for(entry.application_id, &entry.path),
        )
    }

    pub(super) fn set_artwork(&mut self, path: PathBuf, id: u64, artwork: Artwork) {
        self.artwork.entry(path).or_default().insert(id, artwork);
        self.revision += 1;
    }
    pub(super) fn artwork(&self, entry: &Entry) -> Option<&Artwork> {
        self.artwork.get(&entry.path)?.get(&entry.application_id)
    }
    /// The colour the interface takes from `entry`.
    pub(super) fn highlight(&self, entry: &Entry) -> [u8; 3] {
        self.artwork(entry)
            .map_or(PLAIN_HIGHLIGHT, |artwork| highlight(artwork.colour))
    }
    /// The colour the interface takes from the selected game.
    pub(super) fn selected_highlight(&self) -> [u8; 3] {
        self.selected_entry()
            .map_or(PLAIN_HIGHLIGHT, |entry| self.highlight(entry))
    }
    /// The strongest colour of the selected game's artwork.
    pub(crate) fn selected_colour(&self) -> Option<[u8; 3]> {
        Some(self.artwork(self.selected_entry()?)?.colour)
    }
    pub(super) fn shown_place(&self) -> Place {
        Place {
            list: self.list,
            selected: self.rows.each_ref().map(|row| row.at),
            neighbours: motion::shown_neighbours(self.width),
        }
    }
    /// Keeps the artwork of the games in and next to the window.
    pub(crate) fn retain_artwork(&mut self) {
        let mut artwork = std::mem::take(&mut self.artwork);
        let wanted: BTreeSet<(&Path, u64)> = self
            .artwork_entries()
            .map(|entry| (entry.path.as_path(), entry.application_id))
            .collect();
        artwork.retain(|path, ids| {
            ids.retain(|id, _| wanted.contains(&(path.as_path(), *id)));
            !ids.is_empty()
        });
        self.artwork = artwork;
        self.revision += 1;
    }
    pub(crate) fn has_artwork(&self, name: &str) -> bool {
        self.artwork
            .values()
            .flat_map(BTreeMap::values)
            .any(|known| known.texture == name)
    }
    /// The games whose artwork the window may show soon, the nearest first:
    /// those of the shown list with some on each side, then those the other
    /// lists would show.
    pub(super) fn artwork_entries(&self) -> impl Iterator<Item = &Entry> {
        let mut seen = BTreeSet::new();
        let shown = motion::shown_neighbours(self.width);
        [
            (self.list, shown + ARTWORK_MARGIN),
            (self.list.step(1), shown),
            (self.list.step(-1), shown),
        ]
        .into_iter()
        .flat_map(move |(list, reach)| {
            let row = &self.rows[list as usize];
            (0..=reach)
                .flat_map(move |distance| {
                    let after = row.at + distance;
                    let before = row.at.checked_sub(distance).filter(|_| distance > 0);
                    [Some(after), before]
                })
                .flatten()
                .filter_map(|place| row.games.get(place).copied())
        })
        .filter(move |&index| seen.insert(index))
        .map(|index| &self.entries[index])
    }
    /// The next games to ask artwork for: those of `artwork_entries` that
    /// have none and are not among the `asked`.
    pub(super) fn missing_artwork(&self, asked: &BTreeSet<(PathBuf, u64)>) -> Vec<(PathBuf, u64)> {
        self.artwork_entries()
            .filter(|entry| self.artwork(entry).is_none())
            .map(|entry| (entry.path.clone(), entry.application_id))
            .filter(|game| !asked.contains(game))
            .take(ARTWORK_REQUEST)
            .collect()
    }

    /// The selected game of the shown list, as an index of `entries`.
    pub fn selected(&self) -> Option<usize> {
        self.rows[self.list as usize].selected()
    }
    pub(super) fn selected_entry(&self) -> Option<&Entry> {
        self.selected().map(|index| &self.entries[index])
    }
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    pub fn problems(&self) -> &[LibraryProblem] {
        &self.problems
    }
    pub(super) fn query(&self) -> &LibraryQuery {
        &self.query
    }
    /// The catalog has no games, whatever the query.
    pub(super) fn catalog_is_empty(&self) -> bool {
        self.catalog_size == 0
    }
    pub(super) fn list(&self) -> List {
        self.list
    }
    /// The games of `list` in its order.
    pub(super) fn games(&self, list: List) -> impl ExactSizeIterator<Item = &Entry> {
        self.rows[list as usize]
            .games
            .iter()
            .map(|&index| &self.entries[index])
    }
    /// The game at `place` of `list`.
    pub(super) fn game(&self, list: List, place: usize) -> &Entry {
        &self.entries[self.rows[list as usize].games[place]]
    }
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }
    /// The shown list has games out of view before the first tile and after the last.
    pub(super) fn continues(&self) -> [bool; 2] {
        let whole = motion::whole_neighbours(self.width);
        let (at, games) = (self.place(self.list), self.games(self.list).len());
        [at > whole, at + whole + 1 < games]
    }
    /// The place of the selected game in `list`.
    pub(super) fn place(&self, list: List) -> usize {
        self.rows[list as usize].at
    }
    fn motion(&self) -> &Motion {
        &self.motion
    }
    /// The row moves by itself: frames must keep coming.
    pub(super) fn moving(&self) -> bool {
        self.motion.moving()
    }
    /// Sets whether the row moves to where it goes or is there at once.
    pub(super) fn set_effects(&mut self, effects: MotionEffects) {
        self.motion.set_effects(effects);
    }
    /// Sets the width of the row, in dp.
    pub(super) fn set_width(&mut self, width: f32) {
        self.width = width;
    }
    pub(super) fn width(&self) -> f32 {
        self.width
    }

    pub(super) fn navigate(&mut self, movement: Move, now: Instant) {
        let row = &self.rows[self.list as usize];
        let Some(last) = row.games.len().checked_sub(1) else {
            return;
        };
        let page = 2 * motion::whole_neighbours(self.width) + 1;
        let at = match movement {
            Move::Previous => row.at.saturating_sub(1),
            Move::Next => row.at + 1,
            Move::PreviousPage => row.at.saturating_sub(page),
            Move::NextPage => row.at + page,
            Move::First => 0,
            Move::Last => last,
            Move::PreviousLetter | Move::NextLetter => self.next_letter(movement),
        }
        .min(last);
        self.select(at, now);
    }
    /// The first game of the letter after or before the selected game's.
    fn next_letter(&self, movement: Move) -> usize {
        let row = &self.rows[self.list as usize];
        let letter = |place: usize| initial(&self.entries[row.games[place]].name);
        let start = |place: usize| {
            let current = letter(place);
            (0..=place)
                .rev()
                .take_while(|&place| letter(place) == current)
                .last()
                .unwrap_or(place)
        };
        if movement == Move::NextLetter {
            let current = letter(row.at);
            return (row.at..row.games.len())
                .find(|&place| letter(place) != current)
                .unwrap_or(row.at);
        }
        start(start(row.at).saturating_sub(1))
    }
    /// Selects the game at `place` of the shown list and moves to it.
    fn select(&mut self, place: usize, now: Instant) {
        self.rows[self.list as usize].at = place;
        self.motion.select(self.list, place, now);
    }
    /// Shows the list `steps` lists below the shown one.
    pub(super) fn switch_list(&mut self, steps: isize, now: Instant) {
        self.settle_throw(now);
        self.list = self.list.step(steps);
        self.motion.switch_list(steps, now);
    }
    /// Shows `list`, which comes from the nearer side.
    pub(super) fn show_list(&mut self, list: List, now: Instant) {
        if list == self.list {
            return;
        }
        self.switch_list(if self.list.step(1) == list { 1 } else { -1 }, now);
    }
    /// Stops a throw at the game it passes.
    fn settle_throw(&mut self, now: Instant) {
        if self.motion.leads_selection() {
            self.select(self.rows[self.list as usize].at, now);
        }
    }

    /// The pointer went down on the library. True when it caught a throw,
    /// which its release then does not act on.
    pub(super) fn press(&mut self, now: Instant) -> bool {
        self.motion.press(self.list, now)
    }
    /// The held pointer moved by `delta` dp.
    pub(super) fn drag(&mut self, delta: [f32; 2], now: Instant) {
        let games = self.rows[self.list as usize].games.len();
        self.motion.drag(self.list, games, delta, now);
        self.follow_motion();
    }
    /// The pointer went up, or its drag was `cancelled`.
    pub(super) fn release(&mut self, cancelled: bool, now: Instant) {
        let games = self.rows[self.list as usize].games.len();
        match self.motion.release(self.list, games, cancelled, now) {
            Released::Nothing => {}
            Released::PreviousList => self.switch_list(-1, now),
            Released::NextList => self.switch_list(1, now),
        }
        self.follow_motion();
    }
    /// The wheel moved by `delta` dp, positive towards the end of the list.
    pub(super) fn wheel(&mut self, delta: f32, now: Instant) {
        self.wheel += delta;
        while self.wheel.abs() >= WHEEL_STEP {
            self.wheel -= WHEEL_STEP.copysign(self.wheel);
            let forward = delta > 0.;
            self.navigate(if forward { Move::Next } else { Move::Previous }, now);
        }
    }
    /// Moves the row to `now`.
    pub(super) fn advance(&mut self, now: Instant) {
        let led = self.motion.leads_selection();
        self.motion.advance(now);
        if led {
            self.follow_nearest();
        }
    }
    fn follow_motion(&mut self) {
        if self.motion.leads_selection() {
            self.follow_nearest();
        }
    }
    /// Selects the game nearest the row's position.
    fn follow_nearest(&mut self) {
        let row = &mut self.rows[self.list as usize];
        let nearest = self.motion.position(self.list).round().max(0.) as usize;
        row.at = nearest.min(row.games.len().saturating_sub(1));
    }
    /// The place in the shown list of the tile at `x` dp from the row's
    /// centre and `y` dp from its centre line.
    pub(super) fn tile_at(&self, [x, y]: [f32; 2]) -> Option<usize> {
        let position = self.motion.position(self.list);
        let shown = motion::shown_neighbours(self.width);
        let nearest = position.round().max(0.) as usize;
        (nearest.saturating_sub(shown)..self.games(self.list).len().min(nearest + shown + 1)).find(
            |&place| {
                let games = place as f32 - position;
                let half = motion::SELECTED_SIZE / 2. * motion::tile_scale(games);
                (x - motion::tile_offset(games)).abs() <= half && y.abs() <= half
            },
        )
    }
    /// Selects the game at `place` of the shown list. False when it was the
    /// selected one.
    pub(super) fn select_place(&mut self, place: usize, now: Instant) -> bool {
        let selects = self.place(self.list) != place;
        self.select(place, now);
        selects
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn game(id: u64, name: &str, last_played: Option<i64>, favorite: bool) -> Entry {
        Entry {
            name: name.into(),
            publisher: "A & B <publisher>".into(),
            display_version: "1".into(),
            path: format!("{id}.nro").into(),
            application_id: id,
            file_size: 100,
            own_update: false,
            target: GuestTarget::Nx1,
            facts: Box::new(TitleFacts {
                last_played,
                favorite,
                ..Default::default()
            }),
        }
    }
    /// By name, as the services send them.
    fn games() -> Vec<Entry> {
        vec![
            game(1, "Astro", None, false),
            game(2, "Atlas", Some(10), true),
            game(3, "The Bends", Some(30), false),
            game(4, "Cosmos", None, true),
            game(5, "Zero", Some(20), true),
        ]
    }
    fn ids(library: &Library, list: List) -> Vec<u64> {
        library
            .games(list)
            .map(|entry| entry.application_id)
            .collect()
    }
    fn selected(library: &Library) -> u64 {
        library.selected_entry().unwrap().application_id
    }

    #[test]
    fn each_list_keeps_its_game_across_switches_and_catalogs() {
        let now = Instant::now();
        let mut library = Library::new(games(), vec![]);
        assert_eq!(ids(&library, List::Recent), [3, 5, 2, 1, 4]);
        assert_eq!(ids(&library, List::Favorites), [5, 2, 4]);
        assert_eq!(ids(&library, List::Names), [1, 2, 3, 4, 5]);
        library.navigate(Move::Next, now);
        library.switch_list(1, now);
        library.navigate(Move::Last, now);
        assert_eq!(selected(&library), 4);
        library.switch_list(1, now);
        assert_eq!(library.list(), List::Names);

        // Game 1 was played and a game was added; game 4 is no favorite.
        let mut newer = games();
        newer[0].facts.last_played = Some(40);
        newer[3].facts.favorite = false;
        newer.insert(0, game(6, "Aria", None, false));
        library.replace(Library::new(newer, vec![]));
        assert_eq!(library.list(), List::Names);
        assert_eq!(selected(&library), 1);
        assert_eq!(library.motion().position(List::Names), 1.);
        library.switch_list(1, now);
        assert_eq!(selected(&library), 5);
        library.switch_list(1, now);
        assert_eq!(selected(&library), 2, "the last favorite takes the place");
    }

    #[test]
    fn pages_and_letters_stop_at_the_ends_of_the_list() {
        let now = Instant::now();
        let mut library = Library::new(games(), vec![]);
        library.navigate(Move::NextPage, now);
        assert_eq!(library.place(List::Recent), 4);
        library.navigate(Move::PreviousPage, now);
        assert_eq!(library.place(List::Recent), 0);

        library.show_list(List::Names, now);
        let mut visit = |movement| {
            library.navigate(movement, now);
            selected(&library)
        };
        assert_eq!(visit(Move::NextLetter), 3, "The Bends is under B");
        assert_eq!(visit(Move::NextLetter), 4);
        assert_eq!(visit(Move::NextLetter), 5);
        assert_eq!(visit(Move::NextLetter), 5);
        assert_eq!(visit(Move::PreviousLetter), 4);
        assert_eq!(visit(Move::PreviousLetter), 3);
        assert_eq!(visit(Move::PreviousLetter), 1, "the first game of A");
        assert_eq!(visit(Move::PreviousLetter), 1);
    }

    #[test]
    fn empty_lists_take_input_and_a_vertical_drag_leaves_them() {
        let start = Instant::now();
        let mut library = Library::new(vec![game(1, "Only", None, false)], vec![]);
        library.show_list(List::Favorites, start);
        assert_eq!(library.selected(), None);
        library.navigate(Move::Next, start);
        library.navigate(Move::NextLetter, start);
        library.press(start);
        for step in 1..5 {
            library.drag([0., 60.], start + Duration::from_millis(step * 16));
        }
        library.release(false, start + Duration::from_millis(80));
        assert_eq!(library.list(), List::Recent);
        assert_eq!(library.selected(), Some(0));
    }

    #[test]
    fn points_find_the_tiles_where_they_are_drawn() {
        let library = Library::new(games(), vec![]);
        assert_eq!(library.tile_at([0., 0.]), Some(0));
        assert_eq!(library.tile_at([131., -131.]), Some(0));
        assert_eq!(library.tile_at([146., 0.]), None, "between two tiles");
        assert_eq!(library.tile_at([252., 91.]), Some(1));
        assert_eq!(library.tile_at([252., 100.]), None);
        assert_eq!(library.tile_at([-252., 0.]), None);
    }
}
