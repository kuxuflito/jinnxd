use super::Action;
use crate::frontend::services::{
    CheatFileState, GameContentDocument, GameContentOperation, ModsDocument, RepositoryMod,
    RepositoryState,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    NoUpdate,
    Update,
    UpdateAdd,
    Dlc,
    DlcOn,
    DlcOff,
    DlcAdd,
    /// A repository mod's variant, or On for a mod without variants; keyed by [`option_key`].
    ModOption,
    /// Off for a repository mod, keyed by the mod.
    ModOff,
    /// Update, keyed by the mod.
    ModUpdate,
    /// Remove, keyed by the mod; asks first.
    ModRemove,
    RepositoryRefresh,
    Mod,
    ModsOn,
    ModsOff,
    ModsAdd,
    Cheat,
    CheatsOn,
    CheatsOff,
    Empty,
}

pub(super) struct Cell {
    pub(super) kind: Kind,
    pub(super) key: String,
    pub(super) column: usize,
    pub(super) row: usize,
    pub(super) side: usize,
    pub(super) operation: Option<GameContentOperation>,
}
impl Cell {
    pub(super) fn identity(&self) -> (Kind, String) {
        (self.kind, self.key.clone())
    }
}

pub(super) struct CheatEntry<'a> {
    pub(super) group: &'a crate::frontend::services::CheatGroup,
    pub(super) file: &'a crate::frontend::services::CheatFile,
    pub(super) cheat: Option<&'a crate::frontend::services::GameCheat>,
    pub(super) id: String,
}
pub(super) fn cheat_entries(mods: &ModsDocument) -> Vec<CheatEntry<'_>> {
    let mut entries = Vec::new();
    for group in &mods.cheats {
        let mut seen = BTreeMap::<&str, usize>::new();
        for file in &group.files {
            if file.state != CheatFileState::Current {
                entries.push(CheatEntry {
                    group,
                    file,
                    cheat: None,
                    id: String::new(),
                });
                continue;
            }
            for cheat in &file.cheats {
                let occurrence = seen.entry(&cheat.key).or_default();
                entries.push(CheatEntry {
                    group,
                    file,
                    cheat: Some(cheat),
                    id: format!("{}\n{}\n{}", group.name, cheat.key, occurrence),
                });
                *occurrence += 1;
            }
        }
    }
    entries
}

/// The key of a repository mod's option cell.
pub(super) fn option_key(id: &str, variant: Option<&str>) -> String {
    format!("{id}\n{}", variant.unwrap_or_default())
}

/// The actions a repository mod's card shows below its choices: Update when the repository has
/// another version of the installed mod, and Remove when it is installed.
pub(super) fn mod_actions(item: &RepositoryMod) -> (bool, bool) {
    let update = item
        .installed
        .as_ref()
        .is_some_and(|version| *version != item.version);
    (update, item.installed.is_some())
}

struct Builder(Vec<Cell>);
impl Builder {
    fn add(
        &mut self,
        kind: Kind,
        key: &str,
        position: (usize, usize, usize),
        operation: GameContentOperation,
    ) {
        let (column, row, side) = position;
        self.0.push(Cell {
            kind,
            key: key.to_owned(),
            column,
            row,
            side,
            operation: Some(operation),
        });
    }

    fn updates(&mut self, updates: &crate::frontend::services::ContentDocument) {
        self.add(
            Kind::NoUpdate,
            "",
            (0, 0, 0),
            GameContentOperation::SelectUpdate(None),
        );
        for (row, update) in updates.updates.iter().enumerate() {
            if !update.unreadable {
                self.add(
                    Kind::Update,
                    &update.key,
                    (0, row + 1, 0),
                    GameContentOperation::SelectUpdate(Some(update.key.clone())),
                );
            }
        }
        self.add(
            Kind::UpdateAdd,
            "",
            (0, updates.updates.len() + 1, 0),
            GameContentOperation::AddFile,
        );
        for (row, dlc) in updates.dlc.iter().enumerate() {
            if !dlc.unreadable {
                self.add(
                    Kind::Dlc,
                    &dlc.key,
                    (1, row, 0),
                    GameContentOperation::SetDlc {
                        key: dlc.key.clone(),
                        enabled: !dlc.enabled,
                    },
                );
            }
        }
        let mut row = updates.dlc.len();
        if updates.dlc.iter().any(|dlc| !dlc.unreadable) {
            self.add(
                Kind::DlcOn,
                "",
                (1, row, 0),
                GameContentOperation::AllDlc(true),
            );
            self.add(
                Kind::DlcOff,
                "",
                (1, row, 1),
                GameContentOperation::AllDlc(false),
            );
            row += 1;
        }
        self.add(Kind::DlcAdd, "", (1, row, 0), GameContentOperation::AddFile);
    }

    /// The repository's cells from `row` of the first column; returns the next row.
    fn repository(&mut self, mods: &ModsDocument, mut row: usize) -> usize {
        for item in mods
            .repository
            .categories
            .iter()
            .flat_map(|category| &category.mods)
        {
            row = self.repository_mod(item, row);
        }
        if mods.repository.state != RepositoryState::Off {
            self.add(
                Kind::RepositoryRefresh,
                "",
                (0, row, 0),
                GameContentOperation::RefreshRepository,
            );
            row += 1;
        }
        row
    }

    /// A repository mod's cells from `row`: Off, its options, then Update and Remove side by
    /// side; returns the next row.
    fn repository_mod(&mut self, item: &RepositoryMod, mut row: usize) -> usize {
        self.add(
            Kind::ModOff,
            &item.id,
            (0, row, 0),
            GameContentOperation::DeselectMod(item.id.clone()),
        );
        row += 1;
        for option in &item.options {
            self.add(
                Kind::ModOption,
                &option_key(&item.id, option.variant.as_deref()),
                (0, row, 0),
                GameContentOperation::SelectMod {
                    id: item.id.clone(),
                    variant: option.variant.clone(),
                },
            );
            row += 1;
        }
        let (update, remove) = mod_actions(item);
        if update {
            self.add(
                Kind::ModUpdate,
                &item.id,
                (0, row, 0),
                GameContentOperation::UpdateMod(item.id.clone()),
            );
        }
        if remove {
            self.add(
                Kind::ModRemove,
                &item.id,
                (0, row, usize::from(update)),
                GameContentOperation::RemoveMod(item.id.clone()),
            );
        }
        row + usize::from(update || remove)
    }

    fn mods(&mut self, mods: &ModsDocument) {
        if !mods.live {
            let first = self.repository(mods, 0);
            for (row, item) in mods.mods.iter().enumerate() {
                self.add(
                    Kind::Mod,
                    &item.key,
                    (0, first + row, 0),
                    GameContentOperation::SetMod {
                        key: item.key.clone(),
                        enabled: !item.enabled,
                    },
                );
            }
            let mut row = first + mods.mods.len();
            if !mods.mods.is_empty() {
                self.add(
                    Kind::ModsOn,
                    "",
                    (0, row, 0),
                    GameContentOperation::AllMods(true),
                );
                self.add(
                    Kind::ModsOff,
                    "",
                    (0, row, 1),
                    GameContentOperation::AllMods(false),
                );
                row += 1;
            }
            self.add(Kind::ModsAdd, "", (0, row, 0), GameContentOperation::AddMod);
        }
        let entries = cheat_entries(mods);
        let column = usize::from(!mods.live);
        let mut switchable = false;
        for (row, entry) in entries.iter().enumerate() {
            if let Some(cheat) = entry.cheat
                && entry.group.mod_enabled
            {
                self.add(
                    Kind::Cheat,
                    &entry.id,
                    (column, row, 0),
                    GameContentOperation::SetCheat {
                        key: cheat.key.clone(),
                        enabled: !cheat.enabled,
                    },
                );
                switchable = true;
            }
        }
        if switchable {
            self.add(
                Kind::CheatsOn,
                "",
                (column, entries.len(), 0),
                GameContentOperation::AllCheats(true),
            );
            self.add(
                Kind::CheatsOff,
                "",
                (column, entries.len(), 1),
                GameContentOperation::AllCheats(false),
            );
        }
    }
}

pub(super) fn for_document(document: &GameContentDocument) -> Vec<Cell> {
    let mut builder = Builder(Vec::new());
    match document {
        GameContentDocument::Updates(updates) => builder.updates(updates),
        GameContentDocument::Mods(mods) => builder.mods(mods),
        GameContentDocument::Closed => {}
    }
    if builder.0.is_empty() {
        builder.0.push(Cell {
            kind: Kind::Empty,
            key: String::new(),
            column: 0,
            row: 0,
            side: 0,
            operation: None,
        });
    }
    builder.0
}

pub(super) fn move_in_columns(cells: &[Cell], selected: usize, action: Action) -> usize {
    let current = &cells[selected];
    if matches!(action, Action::Up | Action::Down) {
        let row = cells
            .iter()
            .filter(|cell| cell.column == current.column)
            .filter(|cell| {
                if action == Action::Up {
                    cell.row < current.row
                } else {
                    cell.row > current.row
                }
            })
            .map(|cell| cell.row)
            .reduce(|best, row| {
                if action == Action::Up {
                    best.max(row)
                } else {
                    best.min(row)
                }
            });
        return row
            .and_then(|row| {
                cells
                    .iter()
                    .position(|cell| {
                        cell.column == current.column
                            && cell.row == row
                            && cell.side == current.side
                    })
                    .or_else(|| {
                        cells
                            .iter()
                            .position(|cell| cell.column == current.column && cell.row == row)
                    })
            })
            .unwrap_or(selected);
    }
    let side = usize::from(action == Action::Right);
    if ((action == Action::Left && current.side == 1)
        || (action == Action::Right && current.side == 0))
        && let Some(partner) = cells.iter().position(|cell| {
            cell.column == current.column && cell.row == current.row && cell.side == side
        })
    {
        return partner;
    }
    let target = match action {
        Action::Left if current.column == 1 => 0,
        Action::Right if current.column == 0 => 1,
        _ => return selected,
    };
    cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.column == target && cell.side == 0)
        .min_by_key(|(_, cell)| cell.row.abs_diff(current.row))
        .map_or(selected, |(index, _)| index)
}
