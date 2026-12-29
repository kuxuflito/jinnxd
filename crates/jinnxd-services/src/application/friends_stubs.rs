//! Friend service stub events. Account IDs print in hexadecimal; packed
//! structures without a value formatter print their protocol type names.
use jinnxd_ipc::RequestContext;
use jinnxd_kernel::service_host::ReceivingWritableRegion;

pub(super) fn log_stub(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion]) {
    if !log::log_enabled!(target: "Stub::ServiceFriend", log::Level::Warn) {
        return;
    }
    match c.command_id {
        1 => crate::stub!(class "ServiceFriend", "Cancel"),
        10100 => crate::stub!(
            class "ServiceFriend",
            "GetFriendListIds",
            "userId" = uid(c, 8),
            "offset" = int_at(c, 0),
            "filter" = filter(c, 24),
            "pidPlaceholder" = ulong_at(c, 40),
            "pid" = pid(c),
        ),
        10101 => crate::stub!(
            class "ServiceFriend",
            "GetFriendList",
            "userId" = uid(c, 8),
            "offset" = int_at(c, 0),
            "filter" = filter(c, 24),
            "pidPlaceholder" = ulong_at(c, 40),
            "pid" = pid(c),
        ),
        10102 => crate::stub!(
            class "ServiceFriend",
            "UpdateFriendInfo",
            "userId" = uid(c, 0),
            "friendIdList" = nsa_list(c, regions, 1),
            "pidPlaceholder" = ulong_at(c, 16),
            "pid" = pid(c),
        ),
        10110 => crate::stub!(
            class "ServiceFriend",
            "GetFriendProfileImage",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        10120 => crate::stub!(
            class "ServiceFriend",
            "CheckFriendListAvailability",
            "userId" = uid(c, 0),
        ),
        10121 => crate::stub!(
            class "ServiceFriend",
            "EnsureFriendListAvailable",
            "userId" = uid(c, 0),
        ),
        10200 => crate::stub!(
            class "ServiceFriend",
            "SendFriendRequestForApplication",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
            "arg2" = screen(c, regions, 0),
            "arg3" = screen(c, regions, 1),
            "pidPlaceholder" = ulong_at(c, 24),
            "pid" = pid(c),
        ),
        10211 => crate::stub!(
            class "ServiceFriend",
            "AddFacedFriendRequestForApplication",
            "userId" = uid(c, 104),
            "key" = "FacedFriendRequestRegistrationKey".to_owned(),
            "nickname" = nickname(c, 64),
            "arg4" = screen(c, regions, 1),
            "arg5" = screen(c, regions, 2),
            "pidPlaceholder" = ulong_at(c, 120),
            "pid" = pid(c),
        ),
        10400 => crate::stub!(
            class "ServiceFriend",
            "GetBlockedUserListIds",
            "userId" = uid(c, 8),
            "offset" = int_at(c, 0),
        ),
        10420 => crate::stub!(
            class "ServiceFriend",
            "CheckBlockedUserListAvailability",
            "userId" = uid(c, 0),
        ),
        10421 => crate::stub!(
            class "ServiceFriend",
            "EnsureBlockedUserListAvailable",
            "userId" = uid(c, 0),
        ),
        10500 => crate::stub!(
            class "ServiceFriend",
            "GetProfileList",
            "userId" = uid(c, 0),
            "friendIdList" = nsa_list(c, regions, 1),
        ),
        10600 => crate::stub!(
            class "ServiceFriend",
            "DeclareOpenOnlinePlaySession",
            "userId" = uid(c, 0),
        ),
        10601 => crate::stub!(
            class "ServiceFriend",
            "DeclareCloseOnlinePlaySession",
            "userId" = uid(c, 0),
        ),
        10610 => crate::stub!(
            class "ServiceFriend",
            "UpdateUserPresence",
            "userId" = uid(c, 0),
            "userPresence" = presence(c, regions, 0),
            "pidPlaceholder" = ulong_at(c, 16),
            "pid" = pid(c),
        ),
        10701 => crate::stub!(
            class "ServiceFriend",
            "GetPlayHistoryRegistrationKeyWithNetworkServiceAccountId",
            "friendId" = nsa(c, 8),
            "arg2" = bool_at(c, 0),
        ),
        10702 => crate::stub!(
            class "ServiceFriend",
            "AddPlayHistory",
            "userId" = uid(c, 0),
            "registrationKey" = "PlayHistoryRegistrationKey".to_owned(),
            "arg2" = screen(c, regions, 1),
            "arg3" = screen(c, regions, 2),
            "pidPlaceholder" = ulong_at(c, 16),
            "pid" = pid(c),
        ),
        11000 => crate::stub!(
            class "ServiceFriend",
            "GetProfileImageUrl",
            "url" = url(c, 0),
            "arg2" = int_at(c, 160),
        ),
        20100 => crate::stub!(
            class "ServiceFriend",
            "GetFriendCount",
            "userId" = uid(c, 0),
            "filter" = filter(c, 16),
            "pidPlaceholder" = ulong_at(c, 32),
            "pid" = pid(c),
        ),
        20101 => crate::stub!(
            class "ServiceFriend",
            "GetNewlyFriendCount",
            "userId" = uid(c, 0),
        ),
        20102 => crate::stub!(
            class "ServiceFriend",
            "GetFriendDetailedInfo",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        20103 => crate::stub!(
            class "ServiceFriend",
            "SyncFriendList",
            "userId" = uid(c, 0),
        ),
        20104 => crate::stub!(
            class "ServiceFriend",
            "RequestSyncFriendList",
            "userId" = uid(c, 0),
        ),
        20110 => crate::stub!(
            class "ServiceFriend",
            "LoadFriendSetting",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        20200 => crate::stub!(
            class "ServiceFriend",
            "GetReceivedFriendRequestCount",
            "userId" = uid(c, 0),
        ),
        20201 => crate::stub!(
            class "ServiceFriend",
            "GetFriendRequestList",
            "userId" = uid(c, 8),
            "arg3" = int_at(c, 0),
            "arg4" = int_at(c, 4),
        ),
        20300 => crate::stub!(
            class "ServiceFriend",
            "GetFriendCandidateList",
            "userId" = uid(c, 8),
            "arg3" = int_at(c, 0),
        ),
        20301 => crate::stub!(
            class "ServiceFriend",
            "GetNintendoNetworkIdInfo",
            "userId" = uid(c, 8),
            "arg4" = int_at(c, 0),
        ),
        20302 => crate::stub!(
            class "ServiceFriend",
            "GetSnsAccountLinkage",
            "userId" = uid(c, 0),
        ),
        20303 => crate::stub!(
            class "ServiceFriend",
            "GetSnsAccountProfile",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg3" = int_at(c, 0),
        ),
        20304 => crate::stub!(
            class "ServiceFriend",
            "GetSnsAccountFriendList",
            "userId" = uid(c, 8),
            "arg3" = int_at(c, 0),
        ),
        20400 => crate::stub!(
            class "ServiceFriend",
            "GetBlockedUserList",
            "userId" = uid(c, 8),
            "arg3" = int_at(c, 0),
        ),
        20401 => crate::stub!(
            class "ServiceFriend",
            "SyncBlockedUserList",
            "userId" = uid(c, 0),
        ),
        20500 => crate::stub!(
            class "ServiceFriend",
            "GetProfileExtraList",
            "userId" = uid(c, 0),
            "friendIdList" = nsa_list(c, regions, 1),
        ),
        20501 => crate::stub!(
            class "ServiceFriend",
            "GetRelationship",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        20600 => crate::stub!(
            class "ServiceFriend",
            "GetUserPresenceView",
            "userId" = uid(c, 0),
        ),
        20700 => crate::stub!(
            class "ServiceFriend",
            "GetPlayHistoryList",
            "userId" = uid(c, 8),
            "arg3" = int_at(c, 0),
        ),
        20701 => crate::stub!(
            class "ServiceFriend",
            "GetPlayHistoryStatistics",
            "userId" = uid(c, 0),
        ),
        20800 => crate::stub!(
            class "ServiceFriend",
            "LoadUserSetting",
            "userId" = uid(c, 0),
        ),
        20801 => crate::stub!(
            class "ServiceFriend",
            "SyncUserSetting",
            "userId" = uid(c, 0),
        ),
        20900 => crate::stub!(class "ServiceFriend", "RequestListSummaryOverlayNotification"),
        21000 => crate::stub!(
            class "ServiceFriend",
            "GetExternalApplicationCatalog",
            "catalogId" = "ExternalApplicationCatalogId".to_owned(),
            "language" = "LanguageCode".to_owned(),
        ),
        22000 => crate::stub!(
            class "ServiceFriend",
            "GetReceivedFriendInvitationList",
            "userId" = uid(c, 0),
        ),
        22001 => crate::stub!(
            class "ServiceFriend",
            "GetReceivedFriendInvitationDetailedInfo",
            "userId" = uid(c, 0),
            "groupId" = "FriendInvitationGroupId".to_owned(),
        ),
        22010 => crate::stub!(
            class "ServiceFriend",
            "GetReceivedFriendInvitationCountCache",
            "userId" = uid(c, 0),
        ),
        30100 => crate::stub!(
            class "ServiceFriend",
            "DropFriendNewlyFlags",
            "userId" = uid(c, 0),
        ),
        30101 => crate::stub!(
            class "ServiceFriend",
            "DeleteFriend",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30110 => crate::stub!(
            class "ServiceFriend",
            "DropFriendNewlyFlag",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30120 => crate::stub!(
            class "ServiceFriend",
            "ChangeFriendFavoriteFlag",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "favoriteFlag" = bool_at(c, 0),
        ),
        30121 => crate::stub!(
            class "ServiceFriend",
            "ChangeFriendOnlineNotificationFlag",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "onlineNotificationFlag" = bool_at(c, 0),
        ),
        30200 => crate::stub!(
            class "ServiceFriend",
            "SendFriendRequest",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg2" = int_at(c, 0),
        ),
        30201 => crate::stub!(
            class "ServiceFriend",
            "SendFriendRequestWithApplicationInfo",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg2" = int_at(c, 0),
            "applicationInfo" = "ApplicationInfo".to_owned(),
            "arg4" = screen(c, regions, 0),
            "arg5" = screen(c, regions, 1),
        ),
        30202 => crate::stub!(
            class "ServiceFriend",
            "CancelFriendRequest",
            "userId" = uid(c, 0),
            "requestId" = "RequestId".to_owned(),
        ),
        30203 => crate::stub!(
            class "ServiceFriend",
            "AcceptFriendRequest",
            "userId" = uid(c, 0),
            "requestId" = "RequestId".to_owned(),
        ),
        30204 => crate::stub!(
            class "ServiceFriend",
            "RejectFriendRequest",
            "userId" = uid(c, 0),
            "requestId" = "RequestId".to_owned(),
        ),
        30205 => crate::stub!(
            class "ServiceFriend",
            "ReadFriendRequest",
            "userId" = uid(c, 0),
            "requestId" = "RequestId".to_owned(),
        ),
        30210 => crate::stub!(
            class "ServiceFriend",
            "GetFacedFriendRequestRegistrationKey",
            "userId" = uid(c, 0),
        ),
        30211 => crate::stub!(
            class "ServiceFriend",
            "AddFacedFriendRequest",
            "userId" = uid(c, 104),
            "registrationKey" = "FacedFriendRequestRegistrationKey".to_owned(),
            "nickname" = nickname(c, 64),
        ),
        30212 => crate::stub!(
            class "ServiceFriend",
            "CancelFacedFriendRequest",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30213 => crate::stub!(
            class "ServiceFriend",
            "GetFacedFriendRequestProfileImage",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30214 => crate::stub!(
            class "ServiceFriend",
            "GetFacedFriendRequestProfileImageFromPath",
            "pathString" = utf8(c, regions, 0),
        ),
        30215 => crate::stub!(
            class "ServiceFriend",
            "SendFriendRequestWithExternalApplicationCatalogId",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg2" = int_at(c, 0),
            "catalogId" = "ExternalApplicationCatalogId".to_owned(),
            "arg4" = screen(c, regions, 0),
            "arg5" = screen(c, regions, 1),
        ),
        30216 => crate::stub!(
            class "ServiceFriend",
            "ResendFacedFriendRequest",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30217 => crate::stub!(
            class "ServiceFriend",
            "SendFriendRequestWithNintendoNetworkIdInfo",
            "userId" = uid(c, 104),
            "friendId" = nsa(c, 120),
            "arg2" = int_at(c, 96),
            "arg3" = "MiiName".to_owned(),
            "arg4" = "MiiImageUrlParam".to_owned(),
            "arg5" = "MiiName".to_owned(),
            "arg6" = "MiiImageUrlParam".to_owned(),
        ),
        30300 => crate::stub!(
            class "ServiceFriend",
            "GetSnsAccountLinkPageUrl",
            "userId" = uid(c, 8),
            "arg2" = int_at(c, 0),
        ),
        30301 => crate::stub!(
            class "ServiceFriend",
            "UnlinkSnsAccount",
            "userId" = uid(c, 8),
            "arg1" = int_at(c, 0),
        ),
        30400 => crate::stub!(
            class "ServiceFriend",
            "BlockUser",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg2" = int_at(c, 0),
        ),
        30401 => crate::stub!(
            class "ServiceFriend",
            "BlockUserWithApplicationInfo",
            "userId" = uid(c, 8),
            "friendId" = nsa(c, 24),
            "arg2" = int_at(c, 0),
            "applicationInfo" = "ApplicationInfo".to_owned(),
            "arg4" = screen(c, regions, 0),
        ),
        30402 => crate::stub!(
            class "ServiceFriend",
            "UnblockUser",
            "userId" = uid(c, 0),
            "friendId" = nsa(c, 16),
        ),
        30500 => crate::stub!(
            class "ServiceFriend",
            "GetProfileExtraFromFriendCode",
            "userId" = uid(c, 32),
            "friendCode" = "FriendCode".to_owned(),
        ),
        30700 => crate::stub!(
            class "ServiceFriend",
            "DeletePlayHistory",
            "userId" = uid(c, 0),
        ),
        30810 => crate::stub!(
            class "ServiceFriend",
            "ChangePresencePermission",
            "userId" = uid(c, 8),
            "permission" = int_at(c, 0),
        ),
        30811 => crate::stub!(
            class "ServiceFriend",
            "ChangeFriendRequestReception",
            "userId" = uid(c, 8),
            "reception" = bool_at(c, 0),
        ),
        30812 => crate::stub!(
            class "ServiceFriend",
            "ChangePlayLogPermission",
            "userId" = uid(c, 8),
            "permission" = int_at(c, 0),
        ),
        30820 => crate::stub!(
            class "ServiceFriend",
            "IssueFriendCode",
            "userId" = uid(c, 0),
        ),
        30830 => crate::stub!(
            class "ServiceFriend",
            "ClearPlayLog",
            "userId" = uid(c, 0),
        ),
        30900 => crate::stub!(
            class "ServiceFriend",
            "SendFriendInvitation",
            "userId" = uid(c, 8),
            "friendIdList" = nsa_list(c, regions, 0),
            "description" = "FriendInvitationGameModeDescription".to_owned(),
            "applicationInfo" = "ApplicationInfo".to_owned(),
            "arg5" = bool_at(c, 0),
        ),
        30910 => crate::stub!(
            class "ServiceFriend",
            "ReadFriendInvitation",
            "userId" = uid(c, 0),
            "invitationIdList" = invitation_list(c, regions, 0),
        ),
        30911 => crate::stub!(
            class "ServiceFriend",
            "ReadAllFriendInvitations",
            "userId" = uid(c, 0),
        ),
        40100 => crate::stub!(
            class "ServiceFriend",
            "DeleteFriendListCache",
            "userId" = uid(c, 0),
        ),
        40400 => crate::stub!(
            class "ServiceFriend",
            "DeleteBlockedUserListCache",
            "userId" = uid(c, 0),
        ),
        49900 => crate::stub!(
            class "ServiceFriend",
            "DeleteNetworkServiceAccountCache",
            "userId" = uid(c, 0),
        ),
        _ => {}
    }
}

fn raw<const N: usize>(c: &RequestContext<'_>, offset: usize) -> [u8; N] {
    c.data
        .get(offset..offset + N)
        .and_then(|bytes| bytes.try_into().ok())
        .unwrap_or([0; N])
}
fn uid_text(bytes: &[u8]) -> String {
    // High word first, then low word, each with 16 hexadecimal digits.
    format!(
        "{:016x}{:016x}",
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap())
    )
}
fn uid(c: &RequestContext<'_>, offset: usize) -> String {
    uid_text(&raw::<16>(c, offset))
}
fn nsa(c: &RequestContext<'_>, offset: usize) -> String {
    format!("{:016x}", u64::from_le_bytes(raw(c, offset)))
}
fn int_at(c: &RequestContext<'_>, offset: usize) -> i32 {
    i32::from_le_bytes(raw(c, offset))
}
fn ulong_at(c: &RequestContext<'_>, offset: usize) -> u64 {
    u64::from_le_bytes(raw(c, offset))
}
fn bool_at(c: &RequestContext<'_>, offset: usize) -> &'static str {
    crate::log_bool(raw::<1>(c, offset)[0] != 0)
}
fn pid(c: &RequestContext<'_>) -> u64 {
    c.message.pid().unwrap_or(0)
}
/// UTF-8 up to the first NUL, else `limit` bytes.
fn c_string(bytes: &[u8], limit: usize) -> String {
    let length = bytes.iter().position(|b| *b == 0).unwrap_or(limit);
    String::from_utf8_lossy(&bytes[..length]).into_owned()
}
fn nickname(c: &RequestContext<'_>, offset: usize) -> String {
    c_string(&raw::<0x21>(c, offset), 0x21)
}
/// URL formatting stops at 33 bytes when there is no NUL.
fn url(c: &RequestContext<'_>, offset: usize) -> String {
    c_string(&raw::<0xa0>(c, offset), 33)
}
fn filter(c: &RequestContext<'_>, offset: usize) -> String {
    let bytes = raw::<16>(c, offset);
    let status = match u32::from_le_bytes(bytes[..4].try_into().unwrap()) {
        0 => "None".to_owned(),
        1 => "Online".to_owned(),
        2 => "OnlinePlay".to_owned(),
        3 => "OnlineOrOnlinePlay".to_owned(),
        other => other.to_string(),
    };
    let flag = |index: usize| crate::log_bool(bytes[index] != 0);
    format!(
        "{{ PresenceStatus: {status}, IsFavoriteOnly: {}, IsSameAppPresenceOnly: {}, IsSameAppPlayedOnly: {}, IsArbitraryAppPlayedOnly: {}, PresenceGroupId: {} }}",
        flag(4),
        flag(5),
        flag(6),
        flag(7),
        u64::from_le_bytes(bytes[8..].try_into().unwrap())
    )
}
fn buffer(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion], index: usize) -> Vec<u8> {
    let size = c.buffers.get(index).map_or(0, |range| range.size as usize);
    let mut bytes = vec![0; size];
    if let Some(region) = regions.get(index) {
        let _ = region.read(0, &mut bytes);
    }
    bytes
}
fn screen(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion], index: usize) -> String {
    let bytes = buffer(c, regions, index);
    c_string(&bytes[..bytes.len().min(64)], 64)
}
fn presence(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion], index: usize) -> String {
    let mut bytes = buffer(c, regions, index);
    bytes.resize(bytes.len().max(28), 0);
    let status = match u32::from_le_bytes(bytes[24..28].try_into().unwrap()) {
        0 => "Offline".to_owned(),
        1 => "Online".to_owned(),
        2 => "OnlinePlay".to_owned(),
        other => other.to_string(),
    };
    format!(
        "{{ UserId: {}, LastTimeOnlineTimestamp: {}, Status: {status} }}",
        uid_text(&bytes[..16]),
        i64::from_le_bytes(bytes[16..24].try_into().unwrap())
    )
}
fn nsa_list(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion], index: usize) -> String {
    buffer(c, regions, index)
        .chunks_exact(8)
        .map(|id| format!("{:016x}", u64::from_le_bytes(id.try_into().unwrap())))
        .collect::<Vec<_>>()
        .join(", ")
}
/// Invitation IDs occupy one byte per element and log as a protocol type name.
fn invitation_list(
    c: &RequestContext<'_>,
    _regions: &[ReceivingWritableRegion],
    index: usize,
) -> String {
    let count = c.buffers.get(index).map_or(0, |range| range.size as usize);
    vec!["FriendInvitationId"; count].join(", ")
}
fn utf8(c: &RequestContext<'_>, regions: &[ReceivingWritableRegion], index: usize) -> String {
    String::from_utf8_lossy(&buffer(c, regions, index)).into_owned()
}
