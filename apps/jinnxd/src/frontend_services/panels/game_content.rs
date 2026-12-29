//! Content mutations run on the services worker; the render owner holds views only.
use super::{Backend, Purpose};
use crate::frontend_services::{
    content::Content,
    game_mods::{CheatChange, GameMods},
    lease::base_title,
    store::Result,
    worker::Output,
};
use jinnxd_host::{frontend::services::*, ui::Entry};
use std::path::PathBuf;

pub(super) struct GamePage {
    pub(super) entry: Entry,
    token: u64,
    state: State,
}
enum State {
    Updates(Content),
    Mods(Box<GameMods>),
}
impl GamePage {
    fn view(&self) -> GameContentDocument {
        match &self.state {
            State::Updates(content) => GameContentDocument::Updates(content.view()),
            State::Mods(mods) => GameContentDocument::Mods(mods.view()),
        }
    }
}
impl Backend {
    pub(super) fn game_content_command(
        &mut self,
        request: u64,
        operation: GameContentOperation,
        output: &Output,
    ) -> Result<()> {
        if matches!(
            operation,
            GameContentOperation::AddFile | GameContentOperation::AddMod
        ) {
            let Some(page) = &self.game_content else {
                return self.answer_content(request, Err("Couldn't open page.".into()), output);
            };
            let mods = matches!(operation, GameContentOperation::AddMod);
            let valid = matches!(
                (&page.state, mods),
                (State::Mods(_), true) | (State::Updates(_), false)
            );
            if !valid {
                return self.answer_content(request, Err("Couldn't add file.".into()), output);
            }
            return self
                .browse(
                    Purpose::GameContent {
                        request,
                        token: page.token,
                        mods,
                    },
                    output,
                )
                .map(drop);
        }
        let changes = !matches!(
            operation,
            GameContentOperation::Open { .. }
                | GameContentOperation::Close
                | GameContentOperation::RefreshRepository
        );
        let result = self.change_content(request, operation);
        let changed = changes && result.is_ok();
        self.answer_content(request, result, output)?;
        // The page does not wait for the library, which reads every game.
        if changed {
            self.publish_entries(output);
        }
        Ok(())
    }
    fn answer_content(
        &self,
        request: u64,
        result: Result<GameContentDocument>,
        output: &Output,
    ) -> Result<()> {
        if let Err(error) = &result {
            log::warn!(target: "Application", "Game content request failed: {error}");
        }
        let (result, error) = match (result, self.game_content.as_ref()) {
            (Err(error), Some(page)) => (Ok(page.view()), Some(error)),
            (result, _) => (result, None),
        };
        output.deliver(Event::GameContent(GameContentEvent {
            request,
            result,
            error,
        }));
        Ok(())
    }
    fn change_content(
        &mut self,
        request: u64,
        operation: GameContentOperation,
    ) -> Result<GameContentDocument> {
        use GameContentOperation as Op;
        if let Op::Open { entry, page } = operation {
            self.game_content = None;
            let state = match page {
                GameContentPage::Updates => {
                    State::Updates(Content::load(&mut self.loader, &entry, self.options)?)
                }
                GameContentPage::Mods | GameContentPage::LiveCheats => {
                    let live = page == GameContentPage::LiveCheats;
                    if live
                        && self.resources.running_game().running_title()
                            != Some(base_title(entry.application_id))
                    {
                        return Err("The game is no longer running.".into());
                    }
                    let disabled = if live {
                        Some(
                            self.resources
                                .running_game()
                                .disabled_mod_paths(base_title(entry.application_id))?,
                        )
                    } else {
                        None
                    };
                    State::Mods(Box::new(GameMods::load(
                        &mut self.loader,
                        &entry,
                        self.options,
                        &self.store,
                        live,
                        disabled.as_ref(),
                        &mut self.repository_reads,
                    )?))
                }
            };
            self.game_content = Some(GamePage {
                entry,
                token: request,
                state,
            });
            return Ok(self.game_content.as_ref().expect("opened content").view());
        }
        if matches!(operation, Op::Close) {
            self.game_content = None;
            return Ok(GameContentDocument::Closed);
        }
        let page = self.game_content.as_mut().ok_or("Couldn't open page.")?;
        let entry = page.entry.clone();
        let running =
            self.resources.running_game().running_title() == Some(base_title(entry.application_id));
        match (&mut page.state, operation) {
            (State::Updates(content), Op::SelectUpdate(path)) => {
                content.select(&mut self.loader, path.as_deref(), self.options)?;
                *content = Content::load(&mut self.loader, &entry, self.options)?;
                self.precompile.invalidate();
                self.refresh_entry()?;
            }
            (State::Updates(content), Op::SetDlc { key, enabled }) => {
                content.set_dlc(&mut self.loader, Some(&key), enabled, self.options)?
            }
            (State::Updates(content), Op::AllDlc(enabled)) => {
                content.set_dlc(&mut self.loader, None, enabled, self.options)?
            }
            (State::Mods(mods), Op::SetMod { key, enabled }) => {
                mods.set_mod(&key, enabled)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::AllMods(enabled)) => {
                mods.all_mods(enabled)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::SetCheat { key, enabled }) => {
                let change = mods.prepare_cheat(&key, enabled)?;
                Self::apply_cheats(&self.resources, &entry, mods, change)?;
            }
            (State::Mods(mods), Op::AllCheats(enabled)) => {
                let change = mods.prepare_all_cheats(enabled)?;
                Self::apply_cheats(&self.resources, &entry, mods, change)?;
            }
            (State::Mods(mods), Op::DeleteMod(key)) => {
                mods.delete(&key)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::SelectMod { id, variant }) => {
                mods.select(&id, variant.as_deref(), running, &self.store)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::DeselectMod(id)) => {
                mods.deselect(&id)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::UpdateMod(id)) => {
                mods.install(&id, running)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::RemoveMod(id)) => {
                mods.remove(&id, running)?;
                self.precompile.invalidate();
            }
            (State::Mods(mods), Op::RefreshRepository) => {
                mods.reread(&mut self.repository_reads, &self.store.data)?
            }
            (State::Mods(mods), Op::AnswerModSettings(accept)) => {
                mods.answer_offer(accept, &self.store)?
            }
            _ => return Err("Couldn't save changes.".into()),
        }
        Ok(self.game_content.as_ref().expect("content page").view())
    }
    fn apply_cheats(
        resources: &super::Resources,
        entry: &Entry,
        mods: &mut GameMods,
        change: CheatChange,
    ) -> Result<()> {
        if mods.view().live {
            resources
                .running_game()
                .apply_cheats(base_title(entry.application_id), change.keys())?;
        }
        mods.save_cheats(change)
    }
    pub(super) fn game_content_picked(
        &mut self,
        request: u64,
        token: u64,
        mods_pick: bool,
        path: Option<PathBuf>,
        output: &Output,
    ) -> Result<()> {
        let added = path.is_some();
        let result = (|| {
            let page = self
                .game_content
                .as_mut()
                .filter(|page| page.token == token)
                .ok_or("Couldn't add file.")?;
            if let Some(path) = path {
                match (&mut page.state, mods_pick) {
                    (State::Updates(content), false) => {
                        self.file_folder = path.parent().map(|path| path.to_path_buf());
                        let found = content.add(&mut self.loader, &path, self.options)?;
                        *content = Content::load(&mut self.loader, &page.entry, self.options)?;
                        log::info!(target: "Application", "Added content file: {} updates, {} DLC.", found.updates, found.dlc);
                        self.precompile.invalidate();
                        self.refresh_entry()?;
                    }
                    (State::Mods(mods), true) => {
                        mods.add(&path)?;
                        self.precompile.invalidate();
                    }
                    _ => return Err("Couldn't add file.".into()),
                }
            }
            Ok(self.game_content.as_ref().expect("content page").view())
        })();
        let changed = added && result.is_ok();
        self.answer_content(request, result, output)?;
        if changed {
            self.publish_entries(output);
        }
        Ok(())
    }
}
