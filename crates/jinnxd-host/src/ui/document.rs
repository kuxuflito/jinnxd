use super::{
    FrontendAction, FrontendModel, FrontendUpdate, Library, Preview,
    input::Action,
    library::{self, Place},
    pointer::{Gesture, Pointer},
    view::{LAYOUT_HEIGHT, LAYOUT_WIDTH, Toward, View},
};
use crate::frontend::services::Artwork;
use jinnxd_vulkan::{Result, ui::UiFrame};
use std::{collections::VecDeque, time::Instant};

const ARTWORK_UPLOADS_PER_FRAME: usize = 2;
const MAX_PENDING_ARTWORK: usize = 36;

/// Constructed and dropped by the render owner. The native session never crosses
/// a thread boundary; only its owned geometry reaches the Send overlay renderer.
pub(crate) struct Document {
    view: View,
    frontend: FrontendModel,
    frames: super::frame::FrameMapper,
    artwork: Vec<(String, usize)>,
    pending_artwork: VecDeque<(u64, Artwork)>,
    /// Host actions of keys polled as they arrived, for the next `frontend_input`.
    actions: Vec<FrontendAction>,
    /// The catalog generation and the place in the library whose artwork is
    /// kept.
    artwork_window: Option<(u64, Place)>,
    /// The registered texture of the playing user's picture.
    user_picture: Option<String>,
    /// Pictures registered so far; each gets a new texture name.
    user_pictures: u64,
    pointer: Pointer,
    /// The last press on the library stopped its row, and does nothing else.
    caught_row: bool,
    /// The size of the last frame, in pixels.
    size: [u32; 2],
    /// Pixels per dp in the last frame.
    dp: f32,
}

impl Document {
    #[cfg(feature = "test-support")]
    pub(crate) fn artwork_count(&self) -> usize {
        self.artwork.len()
    }
    #[cfg(feature = "test-support")]
    pub(crate) fn selected(&self) -> Option<usize> {
        self.frontend.library().selected()
    }
    /// The Library preview: the frontend's documents with a catalog and no services.
    pub(crate) fn new(preview: Preview) -> Result<Self> {
        Self::new_frontend(preview.assets, preview.library)
    }
    pub(crate) fn new_frontend(assets: std::path::PathBuf, library: Library) -> Result<Self> {
        let mut document = Self {
            view: View::new(&assets)?,
            frontend: FrontendModel::new(library),
            frames: super::frame::FrameMapper::default(),
            artwork: Vec::new(),
            pending_artwork: VecDeque::new(),
            actions: Vec::new(),
            artwork_window: None,
            user_picture: None,
            user_pictures: 0,
            pointer: Pointer::default(),
            caught_row: false,
            size: [LAYOUT_WIDTH, LAYOUT_HEIGHT].map(|extent| extent as u32),
            dp: 1.,
        };
        document.update_content()?;
        Ok(document)
    }
    pub(crate) fn set_motion_effects(&mut self, effects: super::MotionEffects) {
        self.frontend.set_motion_effects(effects);
    }
    pub(crate) fn frontend_model(&self) -> &FrontendModel {
        &self.frontend
    }
    pub(crate) fn frontend_connect(&mut self, frontend: &crate::frontend::Frontend) -> Result<()> {
        self.frontend
            .connect(frontend.services.clone(), frontend.applets.clone());
        if frontend.starting {
            self.frontend.await_start();
        }
        self.update_content()
    }
    pub(crate) fn frontend_poll(&mut self) -> Result<Vec<crate::frontend::services::Event>> {
        let effects = self.frontend.poll();
        let window = (
            self.frontend.catalog_generation,
            self.frontend.library().shown_place(),
        );
        if self.frontend.library_shown() && self.artwork_window != Some(window) {
            self.artwork_window = Some(window);
            self.release_artwork()?;
        }
        let mut forwarded = Vec::new();
        for effect in effects {
            match effect {
                crate::frontend::services::Event::Artwork {
                    generation,
                    entries,
                } if generation == self.frontend.catalog_generation => {
                    self.pending_artwork
                        .extend(entries.into_iter().map(|art| (generation, art)));
                    self.pending_artwork.truncate(MAX_PENDING_ARTWORK);
                }
                crate::frontend::services::Event::Artwork { .. } => {}
                crate::frontend::services::Event::PlayingUser(user) => {
                    self.show_playing_user(user)?
                }
                effect => forwarded.push(effect),
            }
        }
        self.update_content()?;
        Ok(forwarded)
    }

    fn upload_artwork(&mut self) -> Result<()> {
        let library = self.frontend.library();
        let wanted: Vec<_> = library
            .artwork_entries()
            .filter(|entry| library.artwork(entry).is_none())
            .collect();
        let nearness = |art: &Artwork| {
            wanted.iter().position(|entry| {
                entry.path == art.path && entry.application_id == art.application_id
            })
        };
        self.pending_artwork.retain(|(generation, art)| {
            *generation == self.frontend.catalog_generation && nearness(art).is_some()
        });
        self.pending_artwork
            .make_contiguous()
            .sort_by_key(|(_, art)| nearness(art));
        for _ in 0..ARTWORK_UPLOADS_PER_FRAME {
            let Some((generation, art)) = self.pending_artwork.pop_front() else {
                break;
            };
            let name = format!("catalog/{generation:016x}-{:016x}.png", art.identity);
            let bytes = art.texture.rgba.len();
            if self.artwork.iter().map(|(_, size)| size).sum::<usize>() + bytes > 64 << 20 {
                continue;
            }
            self.view
                .session()
                .register_texture(&name, &art.texture)
                .map_err(super::view::native_error)?;
            self.frontend.library_mut().set_artwork(
                art.path,
                art.application_id,
                library::Artwork {
                    texture: name.clone(),
                    pixels: art.texture,
                    colour: art.colour,
                },
            );
            self.artwork.push((name, bytes));
        }
        Ok(())
    }
    /// Shows the playing user's picture, or the name's first grapheme when
    /// the picture does not decode, and releases the texture it replaces
    /// once no document names it.
    fn show_playing_user(
        &mut self,
        user: Option<crate::frontend::services::PlayingUser>,
    ) -> Result<()> {
        let mut texture = None;
        if let Some(user) = &user
            && let Ok(picture) = jinnxd_rmlui::Texture::decode(&user.picture)
        {
            self.user_pictures += 1;
            let name = format!("users/{:016x}.png", self.user_pictures);
            self.view
                .session()
                .register_texture(&name, &picture)
                .map_err(super::view::native_error)?;
            texture = Some(name);
        }
        let released = std::mem::replace(&mut self.user_picture, texture.clone());
        self.frontend
            .set_playing_user(user.map(|user| super::frontend::UserPicture {
                id: user.id,
                name: user.name,
                texture,
            }));
        self.update_content()?;
        if let Some(name) = released {
            self.view
                .session()
                .unregister_texture(&name)
                .map_err(super::view::native_error)?;
        }
        Ok(())
    }
    /// Drops the artwork no list shows soon, after no document names it.
    fn release_artwork(&mut self) -> Result<()> {
        self.frontend.library_mut().retain_artwork();
        self.update_content()?;
        let library = self.frontend.library();
        for (name, _) in self
            .artwork
            .iter()
            .filter(|(name, _)| !library.has_artwork(name))
        {
            self.view
                .session()
                .unregister_texture(name)
                .map_err(super::view::native_error)?;
        }
        self.artwork.retain(|(name, _)| library.has_artwork(name));
        Ok(())
    }
    /// Window input: held keys, typed text, compositions and the pointer,
    /// whose positions are in pixels. Every key edge is polled as it
    /// arrives, so two taps between frames act twice. Returns whether the
    /// batch changed the view.
    pub(crate) fn frontend_raw(
        &mut self,
        inputs: impl IntoIterator<Item = crate::input::Input>,
    ) -> Result<bool> {
        let revision = self.view.revision();
        for input in inputs {
            self.frontend.input(&input);
            if matches!(input, crate::input::Input::Key(..))
                && self.frontend.poll_input(Instant::now(), &mut self.actions)
            {
                self.pointer.take_hover();
                self.update_content()?;
                self.view.reveal_focus()?;
            }
            if let Some(gesture) = self.pointer.input(&input, self.dp) {
                self.gesture(gesture)?;
            }
        }
        Ok(self.view.revision() != revision)
    }
    fn gesture(&mut self, gesture: Gesture) -> Result<()> {
        let now = Instant::now();
        match gesture {
            Gesture::Press => self.caught_row = self.frontend.press_row(now),
            Gesture::Click(point) => {
                self.frontend.release_row(false, now);
                self.click(point, now)?;
            }
            Gesture::Drag { point, delta } => {
                if !self
                    .frontend
                    .drag_row(delta.map(|pixels| pixels / self.dp), now)
                {
                    self.scroll(point, delta)?;
                }
            }
            Gesture::Release => self.frontend.release_row(false, now),
            Gesture::Cancel => self.frontend.release_row(true, now),
            Gesture::Wheel { point, delta } => {
                if !self
                    .frontend
                    .wheel_row(-(delta[0] + delta[1]) / self.dp, now)
                {
                    self.scroll(point, delta)?;
                }
            }
        }
        self.update_content()
    }
    fn scroll(&mut self, point: [f32; 2], delta: [f32; 2]) -> Result<()> {
        if self.frontend.pointer_follows_drawing() {
            self.view.scroll(point, delta.map(|pixels| -pixels))?;
        }
        Ok(())
    }
    fn click(&mut self, point: [f32; 2], now: Instant) -> Result<()> {
        if !self.frontend.row_has_input() {
            if self.focus_at(point)? {
                return self.pointer_action(Action::Accept);
            }
            if self.view.beside_sheet(point)? {
                return self.pointer_action(Action::Back);
            }
            return Ok(());
        }
        if self.caught_row {
            return Ok(());
        }
        if let Some(target) = self
            .view
            .pick_library(self.frontend.library_buttons(), point)?
        {
            self.frontend
                .press_library_button(target, now, &mut self.actions);
            return Ok(());
        }
        let [x, y] =
            std::array::from_fn(|axis| (point[axis] - self.size[axis] as f32 / 2.) / self.dp);
        let row = library::tiles::ROW_CENTRE;
        if self.frontend.click_tile([x, y - row], now) {
            return self.pointer_action(Action::Accept);
        }
        Ok(())
    }
    /// Steers the focus of the active sheet to the item under the pointer
    /// while preserving the scroll position.
    fn focus_at(&mut self, point: [f32; 2]) -> Result<bool> {
        if !self.frontend.pointer_follows_drawing() {
            return Ok(false);
        }
        let Some(mut target) = self.view.pick(point)? else {
            return Ok(false);
        };
        // A traversal can visit each control once; a wrap cannot keep it running.
        for _ in 0..target.controls {
            let action = match target.toward {
                Toward::Here => return Ok(true),
                Toward::Up => Action::Up,
                Toward::Down => Action::Down,
                Toward::Left => Action::Left,
                Toward::Right => Action::Right,
            };
            let revision = self.view.revision();
            self.frontend.pointer_action(action, &mut self.actions);
            self.view
                .preserve_scroll(|view| self.frontend.render(view))?;
            if self.view.revision() == revision {
                return Ok(false);
            }
            let Some(next) = self.view.pick(point)? else {
                return Ok(false);
            };
            target = next;
        }
        Ok(target.toward == Toward::Here)
    }
    fn pointer_action(&mut self, action: Action) -> Result<()> {
        self.frontend.pointer_action(action, &mut self.actions);
        self.update_content()
    }
    /// A screen is up: the frontend captures input.
    pub(crate) fn frontend_visible(&self) -> bool {
        self.frontend.visible()
    }
    /// The frontend draws: a screen is up, or one is still fading out over
    /// the game. Drawing alone never captures input.
    pub(crate) fn frontend_drawn(&self) -> bool {
        self.frontend.visible() || self.frontend.notice_shown() || self.view.animating()
    }
    /// A transition runs or a marquee moves, so frames must keep coming.
    pub(crate) fn frontend_animating(&self) -> bool {
        self.view.animating() || (self.frontend.library_shown() && self.frontend.library().moving())
    }
    /// Polls each controller edge, then held input, returning host actions
    /// and whether an action was applied during these polls.
    pub(crate) fn frontend_input(
        &mut self,
        events: impl IntoIterator<Item = crate::native_input::NavigationEvent>,
    ) -> Result<(Vec<FrontendAction>, bool)> {
        let mut actions = std::mem::take(&mut self.actions);
        let mut had_events = false;
        let mut acted = false;
        for event in events {
            had_events = true;
            self.frontend.navigation(event);
            acted |= self.frontend.poll_input(Instant::now(), &mut actions);
        }
        acted |= self.frontend.poll_input(Instant::now(), &mut actions);
        self.update_content()?;
        if acted || had_events {
            self.pointer.take_hover();
            self.view.reveal_focus()?;
        }
        Ok((actions, acted))
    }
    /// Follows what `raw` and `events` hold and release while the menu takes
    /// no input. A key released then must not stay held into the next screen,
    /// where a held key waits for its release before it acts again; a key
    /// pressed then waits for its release too. Nothing acts: a pointer press
    /// is dropped, so its release does not click.
    pub(crate) fn frontend_held_input(
        &mut self,
        raw: &[crate::input::Input],
        events: &[crate::native_input::NavigationEvent],
    ) {
        use crate::input::{Input, MouseButton};
        self.frontend.follow_held_input(raw, events);
        for input in raw {
            match input {
                Input::Button(MouseButton::Left, false) => {
                    if self.pointer.cancel_press() {
                        self.frontend.release_row(true, Instant::now());
                    }
                }
                Input::Focus(false) | Input::Capture(_) => {
                    if self.pointer.input(input, self.dp).is_some() {
                        self.frontend.release_row(true, Instant::now());
                    }
                }
                _ => {}
            }
        }
    }
    /// What the input owner reports about the controllers.
    pub(crate) fn frontend_controllers(
        &mut self,
        events: impl IntoIterator<Item = crate::native_input::ControllerEvent>,
    ) -> Result<bool> {
        let mut shown = false;
        for event in events {
            shown |= self.frontend.controller_event(event);
        }
        self.update_content()?;
        Ok(shown)
    }
    pub(crate) fn frontend_update(&mut self, update: FrontendUpdate) -> Result<()> {
        self.frontend.update(update);
        self.update_content()
    }
    pub(crate) fn connect_amiibo(
        &mut self,
        nfc: Option<std::sync::Arc<jinnxd_services::nfc::NfcState>>,
    ) {
        self.frontend.connect_amiibo(nfc);
    }
    /// Shows the status bar with `line`, or hides it.
    pub(crate) fn status_bar(&mut self, line: Option<&super::StatusLine<'_>>) -> Result<()> {
        self.view.status_bar(line)
    }
    fn update_content(&mut self) -> Result<()> {
        self.frontend.render(&mut self.view)
    }
    /// Lays out and draws the documents. The focus follows the pointer here,
    /// once per frame, since the mouse reports far more often than frames
    /// come.
    pub(crate) fn frame(&mut self, size: [u32; 2]) -> Result<UiFrame> {
        self.dp = super::view::dp_ratio(size);
        self.size = size;
        self.frontend
            .advance_row(size[0] as f32 / self.dp, Instant::now());
        self.update_content()?;
        if self.frontend.library_shown() && !self.pending_artwork.is_empty() {
            self.upload_artwork()?;
            self.update_content()?;
        }
        if let Some(point) = self.pointer.take_hover() {
            self.focus_at(point)?;
        }
        let frame = self.view.frame(size)?;
        Ok(self.frames.map(frame))
    }
}

#[cfg(all(test, feature = "test-support"))]
mod tests {
    use super::*;
    use crate::frontend::services::{Command, Event, SendError, ServicePort};
    use crate::native_input::{NavigationEvent, PadButton};
    use crate::ui::view::Doc;
    use jinnxd_rmlui::ElementBox;
    use std::sync::{Arc, Mutex};

    struct Port(
        Mutex<std::collections::VecDeque<Event>>,
        Mutex<Vec<Command>>,
    );
    impl ServicePort for Port {
        fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
            self.1.lock().unwrap().push(command);
            Ok(())
        }
        fn poll(&self) -> Option<Event> {
            self.0.lock().unwrap().pop_front()
        }
    }
    fn entry(index: u64) -> crate::ui::Entry {
        crate::ui::Entry {
            path: format!("fixture-{index}.nro").into(),
            application_id: index,
            name: format!("Fixture {index}"),
            publisher: "Publisher".into(),
            display_version: "1".into(),
            file_size: 1,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        }
    }

    impl Document {
        fn element(&mut self, document: Doc, id: &str, selected: bool) -> Option<ElementBox> {
            self.view
                .session()
                .element_box(document as usize, id, selected)
                .unwrap()
        }
        fn press(&mut self, button: PadButton) {
            self.frontend_input([NavigationEvent::Press(button)])
                .unwrap();
            self.frontend_input([NavigationEvent::Release(button)])
                .unwrap();
        }
    }
    fn assets() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui")
    }

    #[test]
    fn save_scroll_keeps_focus_and_clicks_distant_visible_rows() {
        use crate::frontend::services::{SaveRow, SavesEvent, SavesListing, SavesPage};
        use jinnxd_diagnostics::saves::{SaveKey, SaveRecord};
        use jinnxd_services::application::UserId;
        let mut document =
            Document::new_frontend(assets(), Library::new(vec![entry(1)], vec![])).unwrap();
        let rows = (1..=80)
            .map(|user| SaveRow {
                record: SaveRecord {
                    key: SaveKey {
                        title: 1,
                        user: Some(UserId([user, 0])),
                    },
                    size: 1,
                    changed: None,
                    backups: 0,
                    last_backup: None,
                    has_save: true,
                },
                game: "Game".into(),
                owner: Some(format!("User {user}")),
                picture: None,
            })
            .collect();
        let listing = SavesListing {
            page: SavesPage::Game(1),
            title: "Game".into(),
            rows,
            users: Vec::new(),
            imports_device: false,
        };
        let events = Arc::new(Port(
            Mutex::new([Event::Saves(SavesEvent::Listing(listing))].into()),
            Mutex::new(Vec::new()),
        ));
        document.frontend.connect(
            Some(events.clone() as crate::frontend::services::Services),
            None,
        );
        document.frontend.act(crate::ui::input::Action::Details);
        for _ in 0..4 {
            document.frontend.act(crate::ui::input::Action::Down);
        }
        document.frontend.act(crate::ui::input::Action::Accept);
        document.frontend_poll().unwrap();
        let assert_visible = |document: &mut Document| {
            document.frame([1280, 720]).unwrap();
            let body = document.element(Doc::Saves, "saves-body", false).unwrap();
            let row = document.element(Doc::Saves, "saves-body", true).unwrap();
            assert!(row.y >= body.y && row.y + row.height <= body.y + body.height);
        };
        for _ in 0..80 {
            document.press(PadButton::Down);
        }
        assert_visible(&mut document);
        document.press(PadButton::Up);
        assert_visible(&mut document);
        for _ in 0..76 {
            document.press(PadButton::Up);
        }
        assert_visible(&mut document);
        let body = document.element(Doc::Saves, "saves-body", false).unwrap();
        document
            .frontend_raw([
                crate::input::Input::Pointer(f64::from(body.x + 100.), f64::from(body.y + 100.)),
                crate::input::Input::Wheel([0., -200.]),
            ])
            .unwrap();
        document.frame([1280, 720]).unwrap();
        let scrolled = document.element(Doc::Saves, "saves-body", true).unwrap();
        assert!(scrolled.y < body.y + 22.);
        // Right keeps the row selected and brings it back at the nearest edge.
        document.press(PadButton::Right);
        document.frame([1280, 720]).unwrap();
        let revealed = document.element(Doc::Saves, "saves-body", true).unwrap();
        assert!((revealed.y - (body.y + 22.)).abs() <= 0.5);
        for _ in 0..3 {
            document.press(PadButton::Up);
        }
        let point = [body.x + body.width / 2., body.y + body.height / 2.];
        document
            .frontend_raw([
                crate::input::Input::Pointer(f64::from(point[0]), f64::from(point[1])),
                crate::input::Input::Wheel([0., -200.]),
            ])
            .unwrap();
        let hit = document
            .view
            .session()
            .pick(Doc::Saves as usize, "saves-body", "control", point)
            .unwrap()
            .unwrap();
        assert!(hit.index > 64);
        document
            .frontend_raw([crate::input::Input::Pointer(
                f64::from(point[0]),
                f64::from(point[1]),
            )])
            .unwrap();
        document.frame([1280, 720]).unwrap();
        let hovered = document.element(Doc::Saves, "saves-body", true).unwrap();
        assert!(hovered.y <= point[1] && point[1] <= hovered.y + hovered.height);
        let after_hover = document
            .view
            .session()
            .pick(Doc::Saves as usize, "saves-body", "control", point)
            .unwrap()
            .unwrap();
        assert_eq!(after_hover.index, hit.index);
        document
            .frontend_raw([
                crate::input::Input::Button(crate::input::MouseButton::Left, true),
                crate::input::Input::Button(crate::input::MouseButton::Left, false),
            ])
            .unwrap();
        document.press(PadButton::South);
        assert!(events.1.lock().unwrap().iter().any(|command| matches!(
            command, Command::Saves(crate::frontend::services::SavesCommand::BackUp(save))
                if save.user == Some(UserId([u64::try_from(hit.index).unwrap() + 1, 0]))
        )));
    }

    /// A layout for one screen shape is off center on others, and rows that
    /// wrap by width put their last key on the next row at some window
    /// heights, where moves and taps miss it.
    #[test]
    fn centered_keyboard_keys_are_where_moves_and_taps_go() {
        use crate::input::{Input, MouseButton};
        const COLUMNS: usize = 10;
        const CHARACTER_ROWS: usize = 4;
        for size in [[1280, 690], [1920, 1200], [2560, 1080], [1024, 768]] {
            let mut document =
                Document::new_frontend(assets(), Library::new(vec![entry(1)], vec![])).unwrap();
            document.frontend.connect(
                Some(Arc::new(Port(Mutex::default(), Mutex::default()))),
                None,
            );
            document.press(PadButton::Minus);
            document.press(PadButton::Down);
            document.press(PadButton::Down);
            document.press(PadButton::South);
            assert!(document.frontend.text_input(), "Search opens the keyboard");
            // The first frame starts the opening movement; draw past it.
            document.frame(size).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(250));
            document.frame(size).unwrap();
            let key = |document: &mut Document| {
                document.frame(size).unwrap();
                document.element(Doc::Keyboard, "keyboard", true).unwrap()
            };
            let first = key(&mut document);
            let mut last = first;
            let mut taps = Vec::new();
            for row in 0..CHARACTER_ROWS {
                let start = key(&mut document);
                assert!(
                    (start.x - first.x).abs() < 1.,
                    "{size:?} row {row} starts left"
                );
                assert!(row == 0 || start.y > last.y, "{size:?} row {row} is below");
                last = start;
                for _ in 1..COLUMNS {
                    document.press(PadButton::Right);
                    let next = key(&mut document);
                    assert!(next.x > last.x, "{size:?} Right moves right in row {row}");
                    assert!(
                        (next.y - start.y).abs() < 1.,
                        "{size:?} Right stays in row {row}"
                    );
                    last = next;
                }
                taps.push(last);
                for _ in 1..COLUMNS {
                    document.press(PadButton::Left);
                }
                document.press(PadButton::Down);
            }
            let [width, height] = size.map(|extent| extent as f32);
            assert!(
                (first.x + last.x + last.width - width).abs() < 2.,
                "{size:?} the keys are centered"
            );
            assert!(first.x >= 0. && last.y + last.height <= height);
            for tapped in taps {
                let point = [tapped.x + tapped.width / 2., tapped.y + tapped.height / 2.];
                document
                    .frontend_raw([
                        Input::Pointer(point[0].into(), point[1].into()),
                        Input::Button(MouseButton::Left, true),
                        Input::Button(MouseButton::Left, false),
                    ])
                    .unwrap();
                let focused = key(&mut document);
                assert_eq!(
                    [focused.x, focused.y],
                    [tapped.x, tapped.y],
                    "{size:?} a tap takes the key under it"
                );
            }
        }
    }

    #[test]
    fn two_taps_between_frames_move_twice() {
        use crate::input::Input;
        use crate::input::Scancode;
        let entries = (0..3).map(entry).collect();
        let mut document = Document::new_frontend(assets(), Library::new(entries, vec![])).unwrap();
        let right = |down| Input::Key(Scancode::RIGHT, down);
        document
            .frontend_raw([right(true), right(false), right(true), right(false)])
            .unwrap();
        document.frontend_input([]).unwrap();
        assert_eq!(document.selected(), Some(2));
        document.press(PadButton::Left);
        document.press(PadButton::Left);
        assert_eq!(document.selected(), Some(0));
        let (_, acted) = document
            .frontend_input([
                NavigationEvent::Press(PadButton::Right),
                NavigationEvent::Release(PadButton::Right),
                NavigationEvent::Press(PadButton::Right),
            ])
            .unwrap();
        assert!(acted, "controller edges request a redraw");
        assert_eq!(document.selected(), Some(2));
    }

    #[test]
    fn search_requires_a_fresh_enter_for_each_transition() {
        use crate::input::{Input, Scancode};
        let mut document =
            Document::new_frontend(assets(), Library::new(vec![entry(1)], vec![])).unwrap();
        document.frontend.connect(
            Some(Arc::new(Port(Mutex::default(), Mutex::default()))),
            None,
        );
        document
            .frontend_raw([
                Input::Key(Scancode::TAB, true),
                Input::Key(Scancode::TAB, false),
            ])
            .unwrap();
        assert_eq!(document.frontend.layer(), crate::ui::frontend::Layer::Sheet);
        for _ in 0..2 {
            document
                .frontend_raw([
                    Input::Key(Scancode::DOWN, true),
                    Input::Key(Scancode::DOWN, false),
                ])
                .unwrap();
        }
        document
            .frontend_raw([Input::Key(Scancode::RETURN, true)])
            .unwrap();
        for _ in 0..4 {
            assert!(document.frontend_input([]).unwrap().0.is_empty());
            assert!(document.frontend.text_input(), "Search keeps text entry");
        }
        document
            .frontend_raw([
                Input::Key(Scancode::RETURN, false),
                Input::Key(Scancode::RETURN, true),
            ])
            .unwrap();
        assert!(!document.frontend.text_input(), "Search returns to Library");
        for _ in 0..4 {
            assert!(document.frontend_input([]).unwrap().0.is_empty());
        }
        document
            .frontend_raw([
                Input::Key(Scancode::RETURN, false),
                Input::Key(Scancode::RETURN, true),
            ])
            .unwrap();
        assert!(matches!(
            document.frontend_input([]).unwrap().0.as_slice(),
            [FrontendAction::Launch(entry)] if entry.application_id == 1
        ));
        assert!(document.frontend_input([]).unwrap().0.is_empty());
    }

    #[test]
    fn fade_starts_on_first_draw_and_uses_animation_clock() {
        let fade = std::time::Duration::from_millis(180);
        let mut document =
            Document::new_frontend(assets(), Library::new(vec![entry(0)], vec![])).unwrap();
        document
            .frontend_update(FrontendUpdate::Attached(entry(0)))
            .unwrap();
        document
            .frontend_update(FrontendUpdate::GuestFrameReady(None))
            .unwrap();
        while document.frontend_animating() {
            document.frame([1280, 720]).unwrap();
        }
        document.frontend_update(FrontendUpdate::Menu).unwrap();
        // The first frame that draws the menu comes after the fade's length.
        std::thread::sleep(fade * 2);
        assert!(
            document.frontend_animating(),
            "frames are wanted for the fade"
        );
        // Frames come slower than the fade: RmlUi advances it by at most
        // 100 ms a frame, so it takes the first frame and two more.
        let mut frames = 0;
        while document.frontend_animating() {
            document.frame([1280, 720]).unwrap();
            frames += 1;
            assert!(frames < 10, "the fade never ends");
            std::thread::sleep(fade + fade / 2);
        }
        assert_eq!(frames, 3);
    }

    /// The middle of the tile `tiles` after the selected one, in a 1280x720 window.
    fn tile(tiles: f32) -> crate::input::Input {
        let row = 360. + library::tiles::ROW_CENTRE;
        crate::input::Input::Pointer(f64::from(640. + 252. * tiles), f64::from(row))
    }
    fn settle(document: &mut Document) {
        while document.frontend_animating() {
            std::thread::sleep(std::time::Duration::from_millis(5));
            document.frame([1280, 720]).unwrap();
        }
    }
    const CLICK: [crate::input::Input; 2] = [
        crate::input::Input::Button(crate::input::MouseButton::Left, true),
        crate::input::Input::Button(crate::input::MouseButton::Left, false),
    ];

    #[test]
    fn a_click_selects_a_tile_and_another_plays_it() {
        use crate::input::Input;
        let entries = (0..3).map(entry).collect();
        let mut document = Document::new_frontend(assets(), Library::new(entries, vec![])).unwrap();
        document.frame([1280, 720]).unwrap();
        document.frontend_raw([Input::Pointer(1., 1.)]).unwrap();
        document.frontend_raw(CLICK).unwrap();
        assert_eq!(document.selected(), Some(0), "a click on no tile");
        document.frontend_raw([tile(1.)]).unwrap();
        document.frame([1280, 720]).unwrap();
        assert_eq!(document.selected(), Some(0), "motion selects nothing");
        document.frontend_raw(CLICK).unwrap();
        assert_eq!(document.selected(), Some(1));
        assert!(document.frontend_input([]).unwrap().0.is_empty());
        settle(&mut document);
        document.frontend_raw([tile(0.)]).unwrap();
        document.frontend_raw(CLICK).unwrap();
        assert!(matches!(
            document.frontend_input([]).unwrap().0.as_slice(),
            [FrontendAction::Launch(entry)] if entry.application_id == 1
        ));
    }

    #[test]
    fn a_throw_settles_on_a_game_and_a_click_only_stops_it() {
        use crate::input::{Input, MouseButton};
        let entries = (0..20).map(entry).collect();
        let mut document = Document::new_frontend(assets(), Library::new(entries, vec![])).unwrap();
        document.frame([1280, 720]).unwrap();
        let throw = |document: &mut Document| {
            document
                .frontend_raw([tile(1.), Input::Button(MouseButton::Left, true)])
                .unwrap();
            for x in [860., 800., 740., 680.] {
                document.frontend_raw([Input::Pointer(x, 278.)]).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            document
                .frontend_raw([Input::Button(MouseButton::Left, false)])
                .unwrap();
            assert!(document.frontend_animating());
        };
        throw(&mut document);
        settle(&mut document);
        let landed = document.selected().unwrap();
        assert!(landed > 0);
        throw(&mut document);
        document.frontend_raw([tile(0.)]).unwrap();
        document.frontend_raw(CLICK).unwrap();
        settle(&mut document);
        assert!(document.selected().unwrap() >= landed);
        assert!(
            document.frontend_input([]).unwrap().0.is_empty(),
            "the click that stops the row plays nothing"
        );
        document.frontend_raw([Input::Wheel([0., 100.])]).unwrap();
        assert_eq!(document.selected(), Some(0), "the wheel stops at the end");
    }

    #[test]
    fn a_click_reaches_a_tile_from_the_focused_setup_banner() {
        let events = Arc::new(Port(
            Mutex::new(
                [Event::SystemFiles(
                    crate::frontend::services::SystemFilesStatus {
                        keys: false,
                        firmware: None,
                    },
                )]
                .into(),
            ),
            Mutex::new(Vec::new()),
        ));
        let mut document =
            Document::new_frontend(assets(), Library::new((0..3).map(entry).collect(), vec![]))
                .unwrap();
        document
            .frontend
            .connect(Some(events as crate::frontend::services::Services), None);
        document.frontend_poll().unwrap();
        document.frame([1280, 720]).unwrap();
        document.press(PadButton::Up);
        document.frontend_raw([tile(0.)]).unwrap();
        document.frontend_raw(CLICK).unwrap();
        assert!(matches!(document.frontend_input([]).unwrap().0.as_slice(),
            [FrontendAction::Launch(entry)] if entry.application_id == 0));
    }

    #[test]
    fn a_click_outside_a_panel_closes_it() {
        use crate::input::Input;
        use crate::ui::frontend::Layer;
        let mut document =
            Document::new_frontend(assets(), Library::new(vec![entry(1)], vec![])).unwrap();
        document.frontend.connect(
            Some(Arc::new(Port(Mutex::default(), Mutex::default()))),
            None,
        );
        for (button, inside, outside) in [
            (PadButton::Minus, 300., 900.),
            (PadButton::Plus, 1000., 300.),
        ] {
            document.press(button);
            settle(&mut document);
            // Under the last row of either panel.
            document
                .frontend_raw([Input::Pointer(inside, 700.)])
                .unwrap();
            document.frontend_raw(CLICK).unwrap();
            assert_eq!(document.frontend.layer(), Layer::Sheet, "{button:?}");
            document
                .frontend_raw([Input::Pointer(outside, 700.)])
                .unwrap();
            document.frontend_raw(CLICK).unwrap();
            assert_eq!(document.frontend.layer(), Layer::Library, "{button:?}");
            settle(&mut document);
        }
    }

    #[test]
    fn a_press_held_through_focus_loss_accepts_nothing() {
        use crate::{
            input::{MouseButton, Recipient},
            input_adapter::InputAdapter,
            platform::WindowEvent,
        };
        let entries = (0..2).map(entry).collect();
        let mut document = Document::new_frontend(assets(), Library::new(entries, vec![])).unwrap();
        document.frame([1280, 720]).unwrap();
        let overlay = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = overlay.clone();
        let mut adapter = InputAdapter::new(move |recipient, input| {
            if recipient == Recipient::Overlay {
                sink.borrow_mut().push(input);
            }
        });
        adapter.capture(true);
        let centre = [640., 360. + library::tiles::ROW_CENTRE];
        adapter.window_event(&WindowEvent::Button(MouseButton::Left, true, centre));
        adapter.window_event(&WindowEvent::Focus(false));
        document.frontend_raw(overlay.take()).unwrap();
        assert!(document.frontend_input([]).unwrap().0.is_empty());
    }

    #[test]
    fn resume_releases_input_at_once_while_the_panel_fades() {
        let mut document =
            Document::new_frontend(assets(), Library::new(vec![entry(0)], vec![])).unwrap();
        document
            .frontend_update(FrontendUpdate::Attached(entry(0)))
            .unwrap();
        document
            .frontend_update(FrontendUpdate::GuestFrameReady(None))
            .unwrap();
        document.frontend_update(FrontendUpdate::Menu).unwrap();
        document.frame([1280, 720]).unwrap();
        document.frontend_update(FrontendUpdate::Resumed).unwrap();
        // Capture ends with the menu, so a B press within the fade goes to the
        // guest; the panel keeps drawing until its fade has run.
        assert!(!document.frontend_visible());
        assert!(document.frontend_drawn());
    }
}
