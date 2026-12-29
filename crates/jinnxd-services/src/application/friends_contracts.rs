// CMIF argument layouts for friend service commands.
use jinnxd_ipc::{BufferArgument, BufferTransport, CommandSpec};
pub(super) struct Contract {
    pub input: usize,
    pub output: usize,
    pub pid: bool,
    pub buffers: Vec<BufferArgument>,
    pub fixed: Vec<(usize, usize)>,
}
impl Contract {
    pub fn spec(&self) -> CommandSpec {
        CommandSpec {
            input_size: Some(self.input),
            send_pid: self.pid,
            buffers: self.buffers.clone(),
            ..CommandSpec::default()
        }
    }
}
pub(super) fn contract(id: u32) -> Option<Contract> {
    Some(match id {
        0 => Contract {
            input: 0,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetCompletionEvent
        1 => Contract {
            input: 0,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // Cancel
        10100 => Contract {
            input: 48,
            output: 4,
            pid: true,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer { fixed_size: None },
            }],
            fixed: vec![],
        }, // GetFriendListIds
        10101 => Contract {
            input: 48,
            output: 4,
            pid: true,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetFriendList
        10102 => Contract {
            input: 24,
            output: 0,
            pid: true,
            buffers: vec![
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![],
        }, // UpdateFriendInfo
        10110 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetFriendProfileImage
        10120 => Contract {
            input: 16,
            output: 1,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // CheckFriendListAvailability
        10121 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // EnsureFriendListAvailable
        10200 => Contract {
            input: 32,
            output: 0,
            pid: true,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![(0, 72), (1, 72)],
        }, // SendFriendRequestForApplication
        10211 => Contract {
            input: 128,
            output: 0,
            pid: true,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![(1, 72), (2, 72)],
        }, // AddFacedFriendRequestForApplication
        10400 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer { fixed_size: None },
            }],
            fixed: vec![],
        }, // GetBlockedUserListIds
        10420 => Contract {
            input: 16,
            output: 1,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // CheckBlockedUserListAvailability
        10421 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // EnsureBlockedUserListAvailable
        10500 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![],
        }, // GetProfileList
        10600 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeclareOpenOnlinePlaySession
        10601 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeclareCloseOnlinePlaySession
        10610 => Contract {
            input: 24,
            output: 0,
            pid: true,
            buffers: vec![BufferArgument {
                input: true,
                transport: BufferTransport::Pointer { fixed_size: None },
            }],
            fixed: vec![(0, 224)],
        }, // UpdateUserPresence
        10700 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(64),
                },
            }],
            fixed: vec![(0, 64)],
        }, // GetPlayHistoryRegistrationKey
        10701 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(64),
                },
            }],
            fixed: vec![(0, 64)],
        }, // GetPlayHistoryRegistrationKeyWithNetworkServiceAccountId
        10702 => Contract {
            input: 24,
            output: 0,
            pid: true,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![(0, 64), (1, 72), (2, 72)],
        }, // AddPlayHistory
        11000 => Contract {
            input: 164,
            output: 160,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetProfileImageUrl
        20100 => Contract {
            input: 40,
            output: 4,
            pid: true,
            buffers: vec![],
            fixed: vec![],
        }, // GetFriendCount
        20101 => Contract {
            input: 16,
            output: 4,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetNewlyFriendCount
        20102 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(2048),
                },
            }],
            fixed: vec![(0, 2048)],
        }, // GetFriendDetailedInfo
        20103 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // SyncFriendList
        20104 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // RequestSyncFriendList
        20110 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(64),
                },
            }],
            fixed: vec![(0, 64)],
        }, // LoadFriendSetting
        20200 => Contract {
            input: 16,
            output: 8,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetReceivedFriendRequestCount
        20201 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetFriendRequestList
        20300 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetFriendCandidateList
        20301 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: false,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(56),
                    },
                },
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
            ],
            fixed: vec![(0, 56)],
        }, // GetNintendoNetworkIdInfo
        20302 => Contract {
            input: 16,
            output: 8,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetSnsAccountLinkage
        20303 => Contract {
            input: 32,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(896),
                },
            }],
            fixed: vec![(0, 896)],
        }, // GetSnsAccountProfile
        20304 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetSnsAccountFriendList
        20400 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetBlockedUserList
        20401 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // SyncBlockedUserList
        20500 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![],
        }, // GetProfileExtraList
        20501 => Contract {
            input: 24,
            output: 8,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetRelationship
        20600 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(224),
                },
            }],
            fixed: vec![(0, 224)],
        }, // GetUserPresenceView
        20700 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetPlayHistoryList
        20701 => Contract {
            input: 16,
            output: 16,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetPlayHistoryStatistics
        20800 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(2048),
                },
            }],
            fixed: vec![(0, 2048)],
        }, // LoadUserSetting
        20801 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // SyncUserSetting
        20900 => Contract {
            input: 0,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // RequestListSummaryOverlayNotification
        21000 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(1208),
                },
            }],
            fixed: vec![(0, 1208)],
        }, // GetExternalApplicationCatalog
        22000 => Contract {
            input: 16,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetReceivedFriendInvitationList
        22001 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![(0, 5120)],
        }, // GetReceivedFriendInvitationDetailedInfo
        22010 => Contract {
            input: 16,
            output: 4,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetReceivedFriendInvitationCountCache
        30100 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DropFriendNewlyFlags
        30101 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeleteFriend
        30110 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DropFriendNewlyFlag
        30120 => Contract {
            input: 32,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ChangeFriendFavoriteFlag
        30121 => Contract {
            input: 32,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ChangeFriendOnlineNotificationFlag
        30200 => Contract {
            input: 32,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // SendFriendRequest
        30201 => Contract {
            input: 48,
            output: 0,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![(0, 72), (1, 72)],
        }, // SendFriendRequestWithApplicationInfo
        30202 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // CancelFriendRequest
        30203 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // AcceptFriendRequest
        30204 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // RejectFriendRequest
        30205 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ReadFriendRequest
        30210 => Contract {
            input: 16,
            output: 64,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // GetFacedFriendRequestRegistrationKey
        30211 => Contract {
            input: 120,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: true,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // AddFacedFriendRequest
        30212 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // CancelFacedFriendRequest
        30213 => Contract {
            input: 24,
            output: 4,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![],
        }, // GetFacedFriendRequestProfileImage
        30214 => Contract {
            input: 0,
            output: 4,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
            ],
            fixed: vec![],
        }, // GetFacedFriendRequestProfileImageFromPath
        30215 => Contract {
            input: 48,
            output: 0,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
            ],
            fixed: vec![(0, 72), (1, 72)],
        }, // SendFriendRequestWithExternalApplicationCatalogId
        30216 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ResendFacedFriendRequest
        30217 => Contract {
            input: 128,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // SendFriendRequestWithNintendoNetworkIdInfo
        30300 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::MapAlias { mode: 0 },
            }],
            fixed: vec![(0, 4096)],
        }, // GetSnsAccountLinkPageUrl
        30301 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // UnlinkSnsAccount
        30400 => Contract {
            input: 32,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // BlockUser
        30401 => Contract {
            input: 48,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: true,
                transport: BufferTransport::Pointer { fixed_size: None },
            }],
            fixed: vec![(0, 72)],
        }, // BlockUserWithApplicationInfo
        30402 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // UnblockUser
        30500 => Contract {
            input: 48,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: false,
                transport: BufferTransport::Pointer {
                    fixed_size: Some(1024),
                },
            }],
            fixed: vec![(0, 1024)],
        }, // GetProfileExtraFromFriendCode
        30700 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeletePlayHistory
        30810 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ChangePresencePermission
        30811 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ChangeFriendRequestReception
        30812 => Contract {
            input: 24,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ChangePlayLogPermission
        30820 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // IssueFriendCode
        30830 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ClearPlayLog
        30900 => Contract {
            input: 40,
            output: 0,
            pid: false,
            buffers: vec![
                BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer { fixed_size: None },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::MapAlias { mode: 0 },
                },
            ],
            fixed: vec![(1, 3072)],
        }, // SendFriendInvitation
        30910 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![BufferArgument {
                input: true,
                transport: BufferTransport::Pointer { fixed_size: None },
            }],
            fixed: vec![],
        }, // ReadFriendInvitation
        30911 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // ReadAllFriendInvitations
        40100 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeleteFriendListCache
        40400 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeleteBlockedUserListCache
        49900 => Contract {
            input: 16,
            output: 0,
            pid: false,
            buffers: vec![],
            fixed: vec![],
        }, // DeleteNetworkServiceAccountCache
        _ => return None,
    })
}
