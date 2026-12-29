//! Build records: the nnSdk internals of one SDK build that games do not compile against,
//! keyed by the build's marker. Facts of the build's NVN driver are kept with its family
//! (`family::BuildFacts`).
use super::ApiVersion;

/// The facts of one build.
pub(super) struct Build {
    /// The text after the marker prefix: `SDK MW+Nintendo+NintendoSDK_NVN-<marker>`.
    pub(super) marker: &'static str,
    /// The API version the build's device-information table answers.
    pub(super) api: ApiVersion,
    pub(super) sdk: SdkFacts,
}

/// Who connects and disconnects the native window's buffer queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WindowConnection {
    /// The driver connects at window initialization and disconnects at finalization,
    /// read in 8.2.0.
    Driver,
    /// The SDK connects in `CreateLayer` and disconnects in `DestroyLayer`, read in 3.5.1.
    Sdk,
}

/// The native window interface supplied by this SDK.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SdkFacts {
    Binder(BinderWindow),
    DisplaySession {
        /// The vi2 interface pointer inside the vi native window.
        interface: u64,
        /// The ordered swap chain pointer inside the vi2 interface.
        swap_chain: u64,
        /// The display session layer token inside the ordered swap chain.
        layer: u64,
    },
}

/// A Binder window's connection owner and guest-memory layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BinderWindow {
    pub(crate) window_connection: WindowConnection,
    /// The native window's crop rectangle, as four `i32` values (left, top, right, bottom),
    /// relative to the native window handle, which points 0x10 into the vi Surface. VI and the
    /// native queue use this same field.
    pub(crate) native_window_crop: u64,
    /// The native window's transform, relative to its handle.
    pub(crate) native_window_transform: u64,
    /// The native surface's nonrecursive mutex, shared by its setters and queueing.
    pub(crate) native_window_mutex: u64,
    /// The SDK thread pointer in TLS and its kernel mutex tag within that thread.
    pub(crate) sdk_thread_pointer: u64,
    pub(crate) sdk_thread_mutex_tag: u64,
}

/// Window connection read in 8.2.0; offsets read in 7.3.2, 8.2.0 and 20.5.22.
const BINDER_WINDOW: BinderWindow = BinderWindow {
    window_connection: WindowConnection::Driver,
    native_window_crop: 0xee0,
    native_window_transform: 0xef4,
    native_window_mutex: 0xf28,
    sdk_thread_pointer: 0x1f8,
    sdk_thread_mutex_tag: 0x1b0,
};

/// The 8.2.0 nnSdk record, also read in 7.3.2.
pub(super) const BUILD_8_2_0: Build = Build {
    marker: "8_2_0-Release",
    api: ApiVersion {
        major: 53,
        minor: 312,
    },
    sdk: SdkFacts::Binder(BINDER_WINDOW),
};

/// The 20.5.22 nnSdk record.
pub(super) const BUILD_20_5_22: Build = Build {
    marker: "20_5_22-Release",
    api: ApiVersion {
        major: 55,
        minor: 15,
    },
    sdk: SdkFacts::Binder(BINDER_WINDOW),
};

/// The 55.12 builds share 20.5.22's nnSdk offsets. Who connects the buffer queue is inferred.
pub(super) const BUILD_13_3_9: Build = Build {
    marker: "13_3_9-Release",
    api: ApiVersion {
        major: 55,
        minor: 12,
    },
    sdk: SdkFacts::Binder(BINDER_WINDOW),
};
pub(super) const BUILD_13_3_5: Build = Build {
    marker: "13_3_5-Release",
    ..BUILD_13_3_9
};

/// The 55.8 build has the same native window and thread offsets as the 55.12 builds.
pub(super) const BUILD_12_3_1: Build = Build {
    marker: "12_3_1-Release",
    api: ApiVersion {
        major: 55,
        minor: 8,
    },
    ..BUILD_13_3_9
};

/// The 11.4.3 native window and thread offsets equal the 8.2.0 offsets.
pub(super) const BUILD_11_4_3: Build = Build {
    marker: "11_4_3-Release",
    api: ApiVersion {
        major: 53,
        minor: 314,
    },
    sdk: SdkFacts::Binder(BINDER_WINDOW),
};

/// The 0.12.14 and 1.6.0 Binder surface slots are 48 bytes each, shifting the crop,
/// transform and mutex 0x200 bytes earlier than 3.5.1.
const LAUNCH_BINDER_WINDOW: BinderWindow = BinderWindow {
    window_connection: WindowConnection::Sdk,
    native_window_crop: 0xce0,
    native_window_transform: 0xcf4,
    native_window_mutex: 0xd20,
    sdk_thread_pointer: 0x1f8,
    sdk_thread_mutex_tag: 0x1b8,
};

pub(super) const BUILD_0_12_14: Build = Build {
    marker: "0_12_14-Release",
    api: ApiVersion {
        major: 52,
        minor: 32,
    },
    sdk: SdkFacts::Binder(LAUNCH_BINDER_WINDOW),
};

pub(super) const BUILD_1_6_0: Build = Build {
    marker: "1_6_0-Release",
    api: ApiVersion {
        major: 53,
        minor: 5,
    },
    sdk: SdkFacts::Binder(LAUNCH_BINDER_WINDOW),
};

/// The 3.5.1 surface mutex and the thread's kernel mutex tag differ from 8.2.0.
const EARLY_BINDER_WINDOW: BinderWindow = BinderWindow {
    window_connection: WindowConnection::Sdk,
    native_window_mutex: 0xf20,
    sdk_thread_mutex_tag: 0x1b8,
    ..BINDER_WINDOW
};

pub(super) const BUILD_3_5_1: Build = Build {
    marker: "3_5_1-Release",
    api: ApiVersion {
        major: 53,
        minor: 13,
    },
    sdk: SdkFacts::Binder(EARLY_BINDER_WINDOW),
};

pub(super) const BUILD_4_5_0: Build = Build {
    marker: "4_5_0-Release",
    api: ApiVersion {
        major: 53,
        minor: 105,
    },
    ..BUILD_3_5_1
};
pub(super) const BUILD_4_4_1: Build = Build {
    marker: "4_4_1-Release",
    ..BUILD_4_5_0
};

/// The driver connects the window using the 3.5.1 Binder surface and thread layout.
pub(super) const BUILD_5_4_151: Build = Build {
    marker: "5_4_151-Release",
    api: ApiVersion {
        major: 53,
        minor: 209,
    },
    sdk: SdkFacts::Binder(BinderWindow {
        window_connection: WindowConnection::Driver,
        ..EARLY_BINDER_WINDOW
    }),
};
pub(super) const BUILD_5_4_150: Build = Build {
    marker: "5_4_150-Release",
    ..BUILD_5_4_151
};

/// The 19.3.3 window uses the graphics supervisor's display session.
pub(super) const BUILD_19_3_3: Build = Build {
    marker: "19_3_3-Release",
    api: ApiVersion {
        major: 231,
        minor: 16,
    },
    sdk: SdkFacts::DisplaySession {
        interface: 8,
        swap_chain: 0x10,
        layer: 0x10,
    },
};

/// The 20.5.15 through 21.4.4 windows share 19.3.3's display-session pointers.
pub(super) const BUILD_20_5_15: Build = Build {
    marker: "20_5_15-Release",
    api: ApiVersion {
        major: 231,
        minor: 30,
    },
    ..BUILD_19_3_3
};
pub(super) const BUILD_20_5_17: Build = Build {
    marker: "20_5_17-Release",
    ..BUILD_20_5_15
};
pub(super) const BUILD_20_5_19: Build = Build {
    marker: "20_5_19-Release",
    ..BUILD_20_5_15
};
pub(super) const BUILD_21_4_4: Build = Build {
    marker: "21_4_4-Release",
    api: ApiVersion {
        major: 231,
        minor: 39,
    },
    ..BUILD_19_3_3
};

/// This build uses the same display-session pointers as 19.3.3.
pub(super) const BUILD_22_2_8: Build = Build {
    marker: "22_2_8-Release",
    api: ApiVersion {
        major: 231,
        minor: 40,
    },
    ..BUILD_19_3_3
};

/// The builds whose nnSdk facts are recorded.
pub(super) const BUILDS: &[Build] = &[
    Build {
        marker: "7_3_2-Release",
        api: ApiVersion {
            major: 53,
            minor: 311,
        },
        sdk: SdkFacts::Binder(BINDER_WINDOW),
    },
    BUILD_19_3_3,
    BUILD_20_5_15,
    BUILD_20_5_17,
    BUILD_20_5_19,
    BUILD_21_4_4,
    BUILD_22_2_8,
    BUILD_0_12_14,
    BUILD_1_6_0,
    BUILD_3_5_1,
    BUILD_4_5_0,
    BUILD_4_4_1,
    BUILD_5_4_151,
    BUILD_5_4_150,
    BUILD_8_2_0,
    BUILD_20_5_22,
    BUILD_13_3_9,
    BUILD_13_3_5,
    BUILD_12_3_1,
    BUILD_11_4_3,
    Build {
        marker: "11_4_0-Release",
        ..BUILD_11_4_3
    },
    Build {
        marker: "10_4_1-Release",
        api: ApiVersion {
            major: 53,
            minor: 313,
        },
        ..BUILD_11_4_3
    },
];

/// Where an nnSdk build's `NvRmMem` keeps its handles: the module offset of the variable that
/// holds the root of the handle tree, and the fields of a handle record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct NvRmMem {
    /// The module offset of the `NvRmMemGetNativeImageHandle` export, which ties the record
    /// to the nnSdk link it was read from: the marker names the NVN driver's build, not the
    /// link of the module around it.
    pub(crate) native_image_handle: u64,
    pub(crate) tree_root: u64,
    pub(crate) handle: NvRmMemHandle,
}

/// The fields of an `NvRmMem` handle record, as offsets into the record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct NvRmMemHandle {
    /// The CPU address of memory the handle owns; zero for a native image.
    pub(crate) address: u64,
    pub(crate) size: u64,
    /// The graphics system's native image id of a native image handle.
    pub(crate) native_image: u64,
    /// The handle's kind (`NvRmMemKind`); without one, a handle with a native image id is a
    /// native image and any other names CPU memory.
    pub(crate) kind: Option<u64>,
}

/// Read in 19.3.2 through 21.4.4 (`NvRmMemHandleAllocNativeImage`, `NvRmMemMap`,
/// `NvRmMemQueryHandleParams`, `NvRmMemGetNativeImageHandle`).
const UNTAGGED_HANDLE: NvRmMemHandle = NvRmMemHandle {
    address: 0x50,
    size: 0x58,
    native_image: 0x84,
    kind: None,
};

/// Read in 22.2.0 (`NvRmMemHandleAllocAttr`, `NvRmMemHandleAllocNativeImage`, `NvRmMemMap`,
/// `NvRmMemQueryHandleParams`, `NvRmMemGetNativeImageHandle`): kind 1 is memory the SDK
/// allocates, 2 memory the caller supplies, 4 a native image, 5 protected memory, whose id
/// at the native image field is a VPR memory handle.
const TAGGED_HANDLE: NvRmMemHandle = NvRmMemHandle {
    address: 0x60,
    size: 0x68,
    native_image: 0x78,
    kind: Some(0x74),
};

/// The nnSdk builds whose `NvRmMem` layout is recorded, by marker. The tree root is the
/// variable `NvRmMemGetNativeImageHandle` loads before its tree search.
pub(super) const NVRM_MEM: &[(&str, NvRmMem)] = &[
    (
        "19_3_2-Release",
        NvRmMem {
            native_image_handle: 0x55_6510,
            tree_root: 0xed_8400,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "19_3_3-Release",
        NvRmMem {
            native_image_handle: 0x55_6510,
            tree_root: 0xed_8400,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "20_5_15-Release",
        NvRmMem {
            native_image_handle: 0x57_e5b0,
            tree_root: 0xfb_f760,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "20_5_17-Release",
        NvRmMem {
            native_image_handle: 0x57_e130,
            tree_root: 0xfb_f760,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "20_5_19-Release",
        NvRmMem {
            native_image_handle: 0x57_e1b0,
            tree_root: 0xfb_f760,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "21_4_4-Release",
        NvRmMem {
            native_image_handle: 0x5f_aa90,
            tree_root: 0x103_1100,
            handle: UNTAGGED_HANDLE,
        },
    ),
    (
        "22_2_0-Release",
        NvRmMem {
            native_image_handle: 0x60_1c00,
            tree_root: 0x103_f228,
            handle: TAGGED_HANDLE,
        },
    ),
];
