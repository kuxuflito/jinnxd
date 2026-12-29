//! The user selection applet (`playerSelect`). The request is libnx's
//! `PselUiSettings`, the answer its `PselUiReturnArg`.
use super::super::{
    library::engine::{AppletIo, LibraryApplet},
    provider::{ProviderAnswer, UserSelectMode, UserSelectRequest, UserSelection},
};
use super::common::{CommonArguments, u32_at};
use crate::application::UserId;
use jinnxd_ipc::ServiceFault;

/// `PselUiSettingsV1`, which applet version 1 sends.
const V1_SETTINGS_SIZE: usize = 0x98;
/// `PselUiSettings`: the V1 settings, then the purpose and four reserved bytes.
const SETTINGS_SIZE: usize = 0xa0;
const V1_APPLET_VERSION: u32 = 1;
const INVALID_USERS_OFFSET: usize = 8;
const INVALID_USERS: usize = 8;
const IS_PERMITTED_OFFSET: usize = 0x93;
const SHOW_SKIP_BUTTON_OFFSET: usize = 0x94;
/// `PselUiReturnArg`: a result, four bytes of padding, the user.
const REPLY_SIZE: usize = 0x18;
/// `nn::account::ResultCancelledByUser`: module 124, description 1.
const CANCELLED_BY_USER: u32 = 124 | (1 << 9);

pub(crate) struct UserSelectApplet;
impl LibraryApplet for UserSelectApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        let common = CommonArguments::parse(&io.require_normal()?)?;
        let settings = io.pop_normal();
        match parse(settings.as_deref(), common.applet_version) {
            Ok(request) => io.context().provider.select_user(request, io.reply()),
            // A mode without a screen: success with the user the game started with.
            Err(reason) => {
                log::warn!(target: "ServiceAcc", "User selection applet: {reason}");
                let user = io.context().accounts.last_opened_user();
                io.reply()
                    .send(user.map_or(UserSelection::Cancelled, UserSelection::Selected));
            }
        }
        Ok(0)
    }
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        let ProviderAnswer::UserSelection(selection) = answer else {
            return Ok(());
        };
        io.push_normal(response(selection));
        io.complete();
        io.return_focus();
        Ok(())
    }
}

/// Why a request has no screen.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unsupported {
    Size(usize),
    Mode(u32),
}
impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Size(size) => write!(f, "settings of {size} bytes"),
            Self::Mode(mode) => write!(f, "unsupported mode {mode}"),
        }
    }
}

/// Reads the settings the applet version sends: the V1 layout for version 1,
/// the full layout otherwise. The invalid users end at the first zero user;
/// for the editors their first entry is the user to edit.
pub(crate) fn parse(
    settings: Option<&[u8]>,
    applet_version: u32,
) -> Result<UserSelectRequest, Unsupported> {
    let expected = if applet_version == V1_APPLET_VERSION {
        V1_SETTINGS_SIZE
    } else {
        SETTINGS_SIZE
    };
    let settings = settings.unwrap_or_default();
    if settings.len() != expected {
        return Err(Unsupported::Size(settings.len()));
    }
    let users: Vec<UserId> = settings[INVALID_USERS_OFFSET..][..INVALID_USERS * 16]
        .chunks_exact(16)
        .map(|bytes| UserId::from_bytes(bytes.try_into().unwrap()))
        .take_while(|user| !user.is_null())
        .collect();
    let target = users.first().copied().unwrap_or_default();
    let mode = match u32_at(settings, 0) {
        0 => UserSelectMode::Select,
        1 => UserSelectMode::Create,
        3 => UserSelectMode::IconEditor(target),
        4 => UserSelectMode::NicknameEditor(target),
        mode => return Err(Unsupported::Mode(mode)),
    };
    Ok(UserSelectRequest {
        mode,
        invalid_users: if mode == UserSelectMode::Select {
            users
        } else {
            Vec::new()
        },
        permit_creation: settings[IS_PERMITTED_OFFSET] != 0,
        show_skip: settings[SHOW_SKIP_BUTTON_OFFSET] != 0,
    })
}

/// The `PselUiReturnArg` for `selection`: result 0 with the user, result 0
/// with a zero user for Skip, `ResultCancelledByUser` with a zero user.
pub(crate) fn response(selection: UserSelection) -> Vec<u8> {
    let (result, user) = match selection {
        UserSelection::Selected(user) => (0, user),
        UserSelection::Skipped => (0, UserId::default()),
        UserSelection::Cancelled => (CANCELLED_BY_USER, UserId::default()),
    };
    let mut reply = Vec::with_capacity(REPLY_SIZE);
    reply.extend(u64::from(result).to_le_bytes());
    reply.extend(user.to_bytes());
    reply
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(size: usize, mode: u32, users: &[UserId]) -> Vec<u8> {
        let mut data = vec![0; size];
        data[..4].copy_from_slice(&mode.to_le_bytes());
        for (index, user) in users.iter().enumerate() {
            let offset = INVALID_USERS_OFFSET + index * 16;
            data[offset..offset + 16].copy_from_slice(&user.to_bytes());
        }
        data
    }

    #[test]
    fn user_settings_follow_version_and_editors_take_first_user() {
        let first = UserId([1, 2]);
        let mut full = settings(SETTINGS_SIZE, 0, &[first, UserId([3, 4])]);
        full[IS_PERMITTED_OFFSET] = 1;
        let request = parse(Some(&full), 0x10000).unwrap();
        assert_eq!(request.invalid_users.len(), 2);
        assert!(request.permit_creation && !request.show_skip);
        assert_eq!(
            parse(Some(&full), V1_APPLET_VERSION),
            Err(Unsupported::Size(SETTINGS_SIZE))
        );
        let editor = settings(V1_SETTINGS_SIZE, 3, &[first]);
        let request = parse(Some(&editor), V1_APPLET_VERSION).unwrap();
        assert_eq!(request.mode, UserSelectMode::IconEditor(first));
        assert!(request.invalid_users.is_empty());
        let network = settings(SETTINGS_SIZE, 2, &[]);
        assert_eq!(parse(Some(&network), 0x20000), Err(Unsupported::Mode(2)));
    }

    #[test]
    fn answers_are_return_args_with_the_cancel_result() {
        let user = UserId([5, 6]);
        let selected = response(UserSelection::Selected(user));
        assert_eq!(selected.len(), REPLY_SIZE);
        assert_eq!(&selected[..8], &[0; 8]);
        assert_eq!(&selected[8..], &user.to_bytes());
        assert_eq!(response(UserSelection::Skipped), vec![0; REPLY_SIZE]);
        let cancelled = response(UserSelection::Cancelled);
        assert_eq!(&cancelled[..2], &[0x7c, 0x02]);
        assert!(cancelled[2..].iter().all(|&byte| byte == 0));
    }
}
