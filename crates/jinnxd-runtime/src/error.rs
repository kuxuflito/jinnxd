use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Operation,
    BlockingPauseFromEventCallback,
    EventCallbackPanicked,
    /// The content needs a key the installed keys lack: keys are missing or
    /// too old for the game.
    MissingKey,
    /// The game requested Mii model assets that are not installed.
    MissingMiiModel,
    /// Another session or save tool holds the game's saves.
    StopTheGameFirst,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub phase: &'static str,
    pub message: String,
    /// The host-driver call a guest thread could not complete, the error's source.
    host_driver: Option<jinnxd_gpu::HostDriverCallFailed>,
}
impl Error {
    pub fn new(phase: &'static str, error: impl fmt::Display) -> Self {
        Self {
            kind: ErrorKind::Operation,
            phase,
            message: error.to_string(),
            host_driver: None,
        }
    }
    pub(crate) fn save_access(error: jinnxd_filesystem::SaveAccessError) -> Self {
        let mut result = Self::new("save ownership", &error);
        if matches!(error, jinnxd_filesystem::SaveAccessError::StopTheGameFirst) {
            result.kind = ErrorKind::StopTheGameFirst;
        }
        result
    }
    /// A guest thread's failure in a host-driver call, `error` its cause.
    pub(crate) fn host_driver(error: impl fmt::Display) -> Self {
        let cause = error.to_string();
        Self {
            host_driver: Some(jinnxd_gpu::HostDriverCallFailed {
                cause: cause.clone(),
            }),
            ..Self::new("host driver", cause)
        }
    }
    /// A failure to open or prepare the content, typed as a missing key
    /// when that is its cause.
    pub(crate) fn content(error: &jinnxd_catalog::CatalogError) -> Self {
        Self {
            kind: if error.is_missing_key() {
                ErrorKind::MissingKey
            } else {
                ErrorKind::Operation
            },
            ..Self::new("content launch", error)
        }
    }
    pub(crate) fn service_callback(
        error: &jinnxd_kernel::service_host::HostedShutdownError,
    ) -> Self {
        use jinnxd_kernel::service_host::{HostedFault, HostedRunError, HostedShutdownError};
        if let HostedShutdownError::Callback { result, .. } = error
            && let Ok(Err(HostedRunError::Dispatch(HostedFault::Service(
                jinnxd_ipc::ServiceFault::Native(cause),
            )))) = result.as_ref()
            && let Some(missing) =
                cause.downcast_ref::<jinnxd_services::filesystem::MissingMiiModel>()
        {
            return Self {
                kind: ErrorKind::MissingMiiModel,
                ..Self::new("firmware", missing)
            };
        }
        Self::service("service callback", error)
    }
    pub(crate) fn service(phase: &'static str, error: impl fmt::Debug) -> Self {
        Self::new(phase, format!("{error:?}"))
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.kind == ErrorKind::StopTheGameFirst {
            return f.write_str(&self.message);
        }
        write!(f, "{}: {}", self.phase, self.message)
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Some(call) = &self.host_driver {
            return Some(call);
        }
        match self.kind {
            ErrorKind::MissingMiiModel => Some(&jinnxd_services::filesystem::MissingMiiModel),
            _ => None,
        }
    }
}
pub type Result<T> = std::result::Result<T, Error>;
