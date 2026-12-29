use std::{fmt, sync::Arc};

/// Returned BSD errno and native faults are separate outcomes.
#[derive(Clone, Debug)]
pub enum BsdError {
    Errno(i32),
    Disposed(&'static str),
    Unsupported(&'static str),
    Native(Arc<dyn std::error::Error + Send + Sync>),
}
impl PartialEq for BsdError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Errno(left), Self::Errno(right)) => left == right,
            (Self::Disposed(left), Self::Disposed(right))
            | (Self::Unsupported(left), Self::Unsupported(right)) => left == right,
            (Self::Native(left), Self::Native(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}
impl Eq for BsdError {}
impl From<i32> for BsdError {
    fn from(errno: i32) -> Self {
        Self::Errno(errno)
    }
}
impl fmt::Display for BsdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Errno(errno) => write!(formatter, "BSD errno {errno}"),
            Self::Disposed(name) => write!(formatter, "disposed {name}"),
            Self::Unsupported(name) => write!(formatter, "unsupported {name}"),
            Self::Native(error) => fmt::Display::fmt(error, formatter),
        }
    }
}
impl std::error::Error for BsdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}
pub type BsdResult<T> = Result<T, BsdError>;
/// The BSD errno name used in logs (11 prints as `EWOULDBLOCK`).
pub(crate) fn linux_error_name(errno: i32) -> String {
    const NAMES: [&str; 134] = [
        "SUCCESS",
        "EPERM",
        "ENOENT",
        "ESRCH",
        "EINTR",
        "EIO",
        "ENXIO",
        "E2BIG",
        "ENOEXEC",
        "EBADF",
        "ECHILD",
        "EWOULDBLOCK",
        "ENOMEM",
        "EACCES",
        "EFAULT",
        "ENOTBLK",
        "EBUSY",
        "EEXIST",
        "EXDEV",
        "ENODEV",
        "ENOTDIR",
        "EISDIR",
        "EINVAL",
        "ENFILE",
        "EMFILE",
        "ENOTTY",
        "ETXTBSY",
        "EFBIG",
        "ENOSPC",
        "ESPIPE",
        "EROFS",
        "EMLINK",
        "EPIPE",
        "EDOM",
        "ERANGE",
        "EDEADLK",
        "ENAMETOOLONG",
        "ENOLCK",
        "ENOSYS",
        "ENOTEMPTY",
        "ELOOP",
        "",
        "ENOMSG",
        "EIDRM",
        "ECHRNG",
        "EL2NSYNC",
        "EL3HLT",
        "EL3RST",
        "ELNRNG",
        "EUNATCH",
        "ENOCSI",
        "EL2HLT",
        "EBADE",
        "EBADR",
        "EXFULL",
        "ENOANO",
        "EBADRQC",
        "EBADSLT",
        "",
        "EBFONT",
        "ENOSTR",
        "ENODATA",
        "ETIME",
        "ENOSR",
        "ENONET",
        "ENOPKG",
        "EREMOTE",
        "ENOLINK",
        "EADV",
        "ESRMNT",
        "ECOMM",
        "EPROTO",
        "EMULTIHOP",
        "EDOTDOT",
        "EBADMSG",
        "EOVERFLOW",
        "ENOTUNIQ",
        "EBADFD",
        "EREMCHG",
        "ELIBACC",
        "ELIBBAD",
        "ELIBSCN",
        "ELIBMAX",
        "ELIBEXEC",
        "EILSEQ",
        "ERESTART",
        "ESTRPIPE",
        "EUSERS",
        "ENOTSOCK",
        "EDESTADDRREQ",
        "EMSGSIZE",
        "EPROTOTYPE",
        "ENOPROTOOPT",
        "EPROTONOSUPPORT",
        "ESOCKTNOSUPPORT",
        "EOPNOTSUPP",
        "EPFNOSUPPORT",
        "EAFNOSUPPORT",
        "EADDRINUSE",
        "EADDRNOTAVAIL",
        "ENETDOWN",
        "ENETUNREACH",
        "ENETRESET",
        "ECONNABORTED",
        "ECONNRESET",
        "ENOBUFS",
        "EISCONN",
        "ENOTCONN",
        "ESHUTDOWN",
        "ETOOMANYREFS",
        "ETIMEDOUT",
        "ECONNREFUSED",
        "EHOSTDOWN",
        "EHOSTUNREACH",
        "EALREADY",
        "EINPROGRESS",
        "ESTALE",
        "EUCLEAN",
        "ENOTNAM",
        "ENAVAIL",
        "EISNAM",
        "EREMOTEIO",
        "EDQUOT",
        "ENOMEDIUM",
        "EMEDIUMTYPE",
        "ECANCELED",
        "ENOKEY",
        "EKEYEXPIRED",
        "EKEYREVOKED",
        "EKEYREJECTED",
        "EOWNERDEAD",
        "ENOTRECOVERABLE",
        "ERFKILL",
        "EHWPOISON",
    ];
    usize::try_from(errno)
        .ok()
        .and_then(|index| NAMES.get(index))
        .filter(|name| !name.is_empty())
        .map_or_else(|| errno.to_string(), |name| (*name).to_owned())
}
/// Log socket operations that fail with an errno other than `EWOULDBLOCK`.
pub(crate) fn log_socket_exception<T>(caller: &str, result: &BsdResult<T>) {
    if let Err(error @ BsdError::Errno(errno)) = result
        && *errno != 11
    {
        log::warn!(target: "ServiceBsd", "{caller}: Socket Exception: {error}");
    }
}
