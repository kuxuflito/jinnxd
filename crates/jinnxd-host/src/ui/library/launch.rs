//! What the library shows while the selected tile leaves it: the tile, which
//! the window draws over the library's mist, and how far its game has loaded.
use super::{
    Artwork, Library,
    motion::{LIST_DISTANCE, tile_offset, tile_scale},
    tiles::ROW_CENTRE,
};
use crate::LoadStage;
use crate::ui::{Entry, markup::ActionIcon};
use std::sync::Arc;

/// Why a tile leaves the library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Departure {
    /// Its game starts.
    Start,
    /// Its game runs already and goes on.
    Resume,
}

/// The tile that left the library.
#[derive(Clone, Debug)]
pub(crate) struct LaunchTile {
    game: Entry,
    pub(crate) artwork: Arc<jinnxd_rmlui::Texture>,
    pub(crate) highlight: [u8; 3],
    pub(crate) departure: Departure,
    /// The latest stage its game reported.
    pub(crate) stage: Option<LoadStage>,
}
impl LaunchTile {
    /// The tile of `entry`, when it is the selected one and has artwork.
    pub(in crate::ui) fn new(
        library: &Library,
        entry: &Entry,
        departure: Departure,
    ) -> Option<Self> {
        library
            .selected_entry()
            .filter(|selected| same_file(selected, entry))?;
        let Artwork { pixels, .. } = library.artwork(entry)?;
        Some(Self {
            game: entry.clone(),
            artwork: pixels.clone(),
            highlight: library.highlight(entry),
            departure,
            stage: None,
        })
    }
    pub(in crate::ui) fn shows(&self, entry: &Entry) -> bool {
        same_file(&self.game, entry)
    }
    /// Writes what the game loads.
    pub(in crate::ui) fn write_stage(&self, out: &mut String) {
        let (icon, name) = match self.stage {
            None | Some(LoadStage::Starting) => return,
            Some(LoadStage::Decompressing { .. }) => (None, "Decompressing"),
            Some(LoadStage::TranslatedCode { .. }) => (Some(ActionIcon::Processor), "CPU code"),
            Some(LoadStage::Shaders { .. }) => (Some(ActionIcon::Shaders), "Shaders"),
        };
        let count = self.stage.and_then(LoadStage::count).unwrap_or_default();
        if let Some(icon) = icon {
            icon.write(out, "stage-icon");
        }
        out.push_str("<span>");
        out.push_str(name);
        out.push(' ');
        out.push_str(&count);
        out.push_str("</span>");
    }
}
fn same_file(one: &Entry, other: &Entry) -> bool {
    one.path == other.path && one.application_id == other.application_id
}

/// Where a tile is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TilePlace {
    /// Its centre from the window's, in dp.
    pub(crate) centre: [f32; 2],
    /// Its size, 1 for the selected tile's.
    pub(crate) scale: f32,
}
impl TilePlace {
    /// The selected tile's place once the row rests.
    const SELECTED: Self = Self {
        centre: [0., ROW_CENTRE],
        scale: 1.,
    };
}
impl Library {
    /// Where the shown list has the tile that left it, which it keeps free.
    pub(crate) fn place_of(&self, tile: &LaunchTile) -> TilePlace {
        let Some(place) = self
            .games(self.list())
            .position(|entry| same_file(entry, &tile.game))
        else {
            return TilePlace::SELECTED;
        };
        let games = place as f32 - self.motion().position(self.list());
        TilePlace {
            centre: [
                tile_offset(games),
                ROW_CENTRE + self.motion().lift() * LIST_DISTANCE,
            ],
            scale: tile_scale(games),
        }
    }
}
