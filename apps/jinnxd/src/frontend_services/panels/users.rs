//! The Users screens' and the guest's user prompts' requests.
use super::Backend;
use crate::frontend_services::{
    store::Result,
    users::{self, AVATAR_ARCHIVE},
    worker::Output,
};
use jinnxd_catalog::{InstalledCatalog, StorageId};
use jinnxd_content::nca::NcaContentType;
use jinnxd_host::frontend::services::{Event, UsersEvent, UsersOperation};
use jinnxd_services::filesystem::ContentAccess;
use std::sync::{Arc, Mutex, RwLock};

impl Backend {
    /// Sends the users view when it changed: a user, who plays, or a game
    /// that started or stopped, which allows deleting or not.
    pub(in crate::frontend_services) fn publish_users(&mut self, output: &Output) {
        let look = self.users.view_look(&self.resources);
        if self.sent_users != Some(look) {
            output.deliver(Event::Users(UsersEvent::Users(
                self.users.view(&self.resources),
            )));
            self.sent_users = Some(look);
        }
    }
    /// A Users screen's or a user prompt's request. The users view goes
    /// first, so the answer finds a new user in it.
    pub(super) fn users_command(
        &mut self,
        request: u64,
        operation: UsersOperation,
        output: &Output,
    ) -> Result<()> {
        let open = matches!(operation, UsersOperation::Open);
        let catalog = || InstalledCatalog::new(&self.store.data).ok();
        let keys = self.loader.keys().clone();
        let options = self.options;
        let avatars = move || {
            let content = ContentAccess::new(
                Arc::new(Mutex::new(catalog()?)),
                Arc::new(RwLock::new(keys.clone())),
                options,
            );
            content
                .open_filesystem(AVATAR_ARCHIVE, StorageId::System, NcaContentType::Data)
                .map_err(|error| log::error!(target: "Application", "Couldn't open the firmware avatars: {error:?}"))
                .ok()
                .flatten()
        };
        let context = users::Context {
            resources: &self.resources,
            avatars: &avatars,
        };
        let result = self.users.operate(request, operation, &context);
        if open {
            self.sent_users = None;
        }
        self.publish_users(output);
        self.publish_playing_user(output);
        output.deliver(Event::Users(UsersEvent::Done { request, result }));
        Ok(())
    }
}
