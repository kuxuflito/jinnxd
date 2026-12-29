//! The library's three lists: the same games in the order they were played, the favorites
//! among them, and all by name.
use super::{Entry, sort_name};
use unicode_segmentation::UnicodeSegmentation;

listed_enum! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ui) enum List {
    /// Last played first, then the games never played by name.
    Recent,
    /// The favorites, in the order of `Recent`.
    Favorites,
    Names,
}
}
pub(in crate::ui) const LISTS: usize = List::ALL.len();
impl List {
    pub(in crate::ui) fn label(self) -> &'static str {
        match self {
            Self::Recent => "Last played",
            Self::Favorites => "Favorites",
            Self::Names => "A to Z",
        }
    }
    /// The list `steps` lists below this one; the last is above the first.
    pub(super) fn step(self, steps: isize) -> Self {
        Self::ALL[(self as isize + steps).rem_euclid(LISTS as isize) as usize]
    }
    /// How many lists `other` is below this one, the shorter way round.
    pub(super) fn distance_to(self, other: Self) -> isize {
        let half = LISTS as isize / 2;
        (other as isize - self as isize + half).rem_euclid(LISTS as isize) - half
    }
}

/// One list's games, as indices of the library's entries, and its selected game.
#[derive(Clone, Debug, Default)]
pub(super) struct Row {
    pub(super) games: Vec<usize>,
    /// The place of the selected game in `games`; 0 in an empty list.
    pub(super) at: usize,
}
impl Row {
    pub(super) fn selected(&self) -> Option<usize> {
        self.games.get(self.at).copied()
    }
}

/// The three lists of `entries`, which are in name order, each at its first game.
pub(super) fn rows(entries: &[Entry]) -> [Row; LISTS] {
    let names: Vec<usize> = (0..entries.len()).collect();
    let mut recent = names.clone();
    recent.sort_by_key(|&index| std::cmp::Reverse(entries[index].facts.last_played));
    let favorites = recent
        .iter()
        .copied()
        .filter(|&index| entries[index].facts.favorite)
        .collect();
    [recent, favorites, names].map(|games| Row { games, at: 0 })
}

/// What `name` is listed under by name: its first letter, or "#" when it starts with a digit
/// or a symbol.
pub(in crate::ui) fn initial(name: &str) -> String {
    match sort_name(name).graphemes(true).next() {
        Some(first) if first.starts_with(char::is_alphabetic) => first.to_uppercase(),
        _ => "#".to_owned(),
    }
}
