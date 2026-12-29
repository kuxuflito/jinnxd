//! The library's tiles in the shell document. Each list has a fixed ring of tile elements. A
//! tile keeps its game while the row moves and takes another only once it is out of view, so
//! moving the row changes transforms and colours, not layout.
use super::{
    LaunchTile, Library,
    lists::{LISTS, List, initial},
    motion::{LIST_DISTANCE, shown_neighbours, tile_offset, tile_scale},
    sort_name,
};
use crate::ui::markup::{push_colour, push_escaped};
use crate::ui::view::native_error;
use jinnxd_rmlui::Session;
use jinnxd_vulkan::Result;
use std::fmt::Write;
use unicode_segmentation::UnicodeSegmentation;

/// The centre of the row below the window's centre, in dp; `#row` in `shell.rcss` has it.
pub(in crate::ui) const ROW_CENTRE: f32 = -82.;
/// The tile elements of one list: what a window about four times as wide as high shows.
const RING: usize = 17;
/// The border of a tile that is not selected.
const BORDER: [u8; 3] = [0xa3, 0xa5, 0xaf];
/// How much black covers the artwork of a tile that is not selected.
const SHADE: f32 = 0.38;

/// What a tile element shows.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shown {
    /// The game's place in the list and its distance from the row's position, in games.
    place: usize,
    games: f32,
    border: [u8; 3],
}
#[derive(Debug, Default)]
struct Tile {
    shown: Option<Shown>,
    /// The library's revision and the place `art` and `marks` were written for, and whether
    /// the place was the selected one.
    written: Option<(u64, usize, bool)>,
    /// The texture `art` names.
    texture: Option<String>,
    art: String,
    marks: String,
}
#[derive(Debug, Default)]
struct Lane {
    /// The list's distance below its place, in lists; `None` while it is out of view.
    lift: Option<f32>,
    tiles: [Tile; RING],
}

/// The tiles of the three lists and what their elements show.
pub(in crate::ui) struct Tiles {
    /// The shell's index in its session.
    document: usize,
    lanes: [Lane; LISTS],
    /// The library's revision whose textures the elements may name.
    revision: Option<u64>,
    scratch: String,
}
impl Tiles {
    /// Creates the elements, all hidden, in the element `tiles` of `document`.
    pub(in crate::ui) fn new(session: &mut Session, document: usize) -> Result<Self> {
        let mut markup = String::new();
        for lane in 0..LISTS {
            write!(
                markup,
                "<div id=\"lane-{lane}\" class=\"lane\" style=\"display: none\">"
            )
            .expect("String formatting");
            for tile in 0..RING {
                write!(
                    markup,
                    "<div id=\"tile-{lane}-{tile}\" class=\"tile\" style=\"display: none\">\
                     <div id=\"art-{lane}-{tile}\" class=\"tile-art\"></div>\
                     <div id=\"shade-{lane}-{tile}\" class=\"tile-shade\"></div>\
                     <div id=\"marks-{lane}-{tile}\"></div></div>"
                )
                .expect("String formatting");
            }
            markup.push_str("</div>");
        }
        session
            .set_content(document, "tiles", &markup)
            .map_err(native_error)?;
        Ok(Self {
            document,
            lanes: Default::default(),
            revision: None,
            scratch: String::new(),
        })
    }

    /// Shows the tiles of `library` where they are now, without the one that is `away`.
    /// `focused` is false while something else has the focus. Whether anything changed.
    pub(in crate::ui) fn show(
        &mut self,
        session: &mut Session,
        library: &Library,
        away: Option<&LaunchTile>,
        focused: bool,
    ) -> Result<bool> {
        if self.revision != Some(library.revision()) {
            self.revision = Some(library.revision());
            self.drop_released_artwork(session, library)?;
        }
        let mut changed = false;
        for &list in List::ALL {
            let lift = library.list().distance_to(list) as f32 + library.motion().lift();
            let lift = Some(lift).filter(|lift| lift.abs() < 1.);
            changed |= self.show_lane(session, list, lift)?;
            if lift.is_some() {
                changed |= self.show_tiles(session, library, list, away, focused)?;
            }
        }
        Ok(changed)
    }
    /// Empties the tiles, in view or not, whose artwork the library no longer keeps: its
    /// texture is released once no element names it.
    fn drop_released_artwork(&mut self, session: &mut Session, library: &Library) -> Result<()> {
        for (lane, tiles) in self.lanes.iter_mut().enumerate() {
            for (index, tile) in tiles.tiles.iter_mut().enumerate() {
                if tile
                    .texture
                    .take_if(|texture| !library.has_artwork(texture))
                    .is_some()
                {
                    session
                        .set_content(self.document, &format!("art-{lane}-{index}"), "")
                        .map_err(native_error)?;
                    tile.art.clear();
                    tile.written = None;
                }
            }
        }
        Ok(())
    }
    fn show_lane(&mut self, session: &mut Session, list: List, lift: Option<f32>) -> Result<bool> {
        let lane = &mut self.lanes[list as usize];
        if lane.lift == lift {
            return Ok(false);
        }
        let id = format!("lane-{}", list as usize);
        let mut set = |name: &str, value: Option<&str>| {
            session
                .set_property(self.document, &id, name, value)
                .map_err(native_error)
        };
        if lane.lift.is_none() != lift.is_none() {
            let display = if lift.is_some() { "block" } else { "none" };
            set("display", Some(display))?;
        }
        if let Some(lift) = lift {
            set(
                "transform",
                Some(&format!("translateY({}dp)", lift * LIST_DISTANCE)),
            )?;
            // In its place the lane has the opacity of the row.
            let opacity = (lift != 0.).then(|| (1. - lift.abs()).to_string());
            set("opacity", opacity.as_deref())?;
        }
        lane.lift = lift;
        Ok(true)
    }
    fn show_tiles(
        &mut self,
        session: &mut Session,
        library: &Library,
        list: List,
        away: Option<&LaunchTile>,
        focused: bool,
    ) -> Result<bool> {
        let games = library.games(list).len();
        let position = library.motion().position(list);
        let nearest = position.round().max(0.) as usize;
        let reach = shown_neighbours(library.width()).min(RING / 2);
        let first = nearest.saturating_sub(reach);
        let places = first..(nearest + reach + 1).min(games).max(first);
        let mut shown = [None; RING];
        for (place, entry) in places.clone().zip(library.games(list).skip(places.start)) {
            if away.is_some_and(|tile| tile.shows(entry)) {
                continue;
            }
            let games = place as f32 - position;
            let near = if focused {
                1. - games.abs().min(1.)
            } else {
                0.
            };
            let highlight = library.highlight(entry);
            shown[place % RING] = Some(Shown {
                place,
                games,
                border: std::array::from_fn(|channel| {
                    let [from, to] = [BORDER[channel], highlight[channel]].map(f32::from);
                    (from + (to - from) * near).round() as u8
                }),
            });
        }
        let mut changed = false;
        for (index, shown) in shown.into_iter().enumerate() {
            changed |= self.place_tile(session, list, index, shown)?;
            if let Some(shown) = shown {
                changed |= self.write_tile(session, library, list, index, shown.place)?;
            }
        }
        Ok(changed)
    }
    /// Moves tile `index` of `list` to where `shown` has it, or hides it.
    fn place_tile(
        &mut self,
        session: &mut Session,
        list: List,
        index: usize,
        shown: Option<Shown>,
    ) -> Result<bool> {
        let tile = &mut self.lanes[list as usize].tiles[index];
        let before = tile.shown;
        if before == shown {
            return Ok(false);
        }
        let element = format!("{}-{index}", list as usize);
        let mut set = |part: &str, name: &str, value: &str| {
            session
                .set_property(
                    self.document,
                    &format!("{part}-{element}"),
                    name,
                    Some(value),
                )
                .map_err(native_error)
        };
        if before.is_none() != shown.is_none() {
            let display = if shown.is_some() { "block" } else { "none" };
            set("tile", "display", display)?;
        }
        if let Some(shown) = shown {
            if before.is_none_or(|before| before.games != shown.games) {
                let transform = format!(
                    "translateX({}dp) scale({})",
                    tile_offset(shown.games),
                    tile_scale(shown.games)
                );
                set("tile", "transform", &transform)?;
                let shade = (SHADE * shown.games.abs().min(1.) * 255.).round() as u8;
                set("shade", "background-color", &format!("#000000{shade:02x}"))?;
            }
            if before.is_none_or(|before| before.border != shown.border) {
                let mut border = String::new();
                push_colour(&mut border, shown.border);
                set("tile", "border-color", &border)?;
            }
        }
        tile.shown = shown;
        Ok(true)
    }
    /// Writes the game at `place` of `list` to tile `index`: its artwork, its star and, over
    /// the first game of a letter, the letter.
    fn write_tile(
        &mut self,
        session: &mut Session,
        library: &Library,
        list: List,
        index: usize,
        place: usize,
    ) -> Result<bool> {
        let tile = &mut self.lanes[list as usize].tiles[index];
        let selected = place == library.place(list);
        let written = Some((library.revision(), place, selected));
        if tile.written == written {
            return Ok(false);
        }
        tile.written = written;
        let entry = library.game(list, place);
        let mut changed = false;
        let scratch = &mut self.scratch;
        scratch.clear();
        let artwork = library.artwork(entry);
        tile.texture = artwork.map(|artwork| artwork.texture.clone());
        match artwork {
            Some(artwork) => {
                scratch.push_str("<img src=\"");
                push_escaped(scratch, &artwork.texture);
                scratch.push_str("\" />");
            }
            None => {
                scratch.push_str("<div class=\"tile-placeholder\">");
                let name = sort_name(&entry.name);
                push_escaped(scratch, name.graphemes(true).next().unwrap_or(""));
                scratch.push_str("</div>");
            }
        }
        let mut write = |part: &str, shown: &mut String, markup: &mut String| -> Result<bool> {
            if shown == markup {
                return Ok(false);
            }
            session
                .set_content(
                    self.document,
                    &format!("{part}-{}-{index}", list as usize),
                    markup,
                )
                .map_err(native_error)?;
            std::mem::swap(shown, markup);
            Ok(true)
        };
        changed |= write("art", &mut tile.art, scratch)?;
        scratch.clear();
        if entry.facts.favorite {
            scratch.push_str("<div class=\"tile-star\"><svg src=\"icons/star.svg\" /></div>");
        }
        if list == List::Names && !selected {
            let letter = initial(&entry.name);
            let first = place
                .checked_sub(1)
                .is_none_or(|before| initial(&library.game(list, before).name) != letter);
            if first {
                scratch.push_str("<div class=\"tile-letter\">");
                push_escaped(scratch, &letter);
                scratch.push_str("</div>");
            }
        }
        changed |= write("marks", &mut tile.marks, scratch)?;
        Ok(changed)
    }
}
