#![forbid(unsafe_code)]

mod cache;
mod cache_diagnostics;
mod client;
mod discovery;
mod jobs;
mod library;
mod object;
mod saves;
mod trust;

pub use cache::{CacheFile, CacheManifest, CacheTarget};
pub use cache_diagnostics::{
    CacheDiagnostics, CpuCacheDiagnostics, ShaderCacheDiagnostics, StaticShaderLookups,
};
pub use client::{CatalogRevision, Client, ClientError, PairingStatus};
pub use discovery::{Advertisement, Discovery, DiscoveryError, DiscoveryEvent, ServerLocation};
pub use jobs::{PreparationClaim, PreparationJob};
pub use library::{
    AddOn, AddOns, Library, Package, PackageFormat, Release, ReleaseContent, Update,
};
pub use object::{Object, ObjectError, ObjectId, ParseObjectId, StagedObject};
pub use saves::{SaveAccess, SaveHistory, SaveOwner, SaveRevision};
pub use trust::public_key_fingerprint;

/// Number of hexadecimal digits shown when comparing a pairing request.
pub const PAIRING_CODE_LENGTH: usize = 16;
