use crate::launch_history::ConfirmedGpuPaths;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ui) enum DriverBadge {
    Host,
    Emulated,
}

pub(super) fn drivers(paths: ConfirmedGpuPaths) -> impl Iterator<Item = DriverBadge> {
    [
        paths.host.then_some(DriverBadge::Host),
        paths.emulated.then_some(DriverBadge::Emulated),
    ]
    .into_iter()
    .flatten()
}

impl DriverBadge {
    fn label(self) -> &'static str {
        match self {
            Self::Host => "Host driver",
            Self::Emulated => "Emulated GPU",
        }
    }

    pub(super) fn write_icon(self, out: &mut String) {
        let name = match self {
            Self::Host => "host-driver",
            Self::Emulated => "emulated-gpu",
        };
        let label = self.label();
        write!(
            out,
            "<svg class=\"driver-badge\" src=\"icons/badges/{name}.svg\" title=\"{label}\" aria-label=\"{label}\" />"
        )
        .expect("String formatting");
    }

    /// Writes the icon with its name.
    pub(in crate::ui) fn write_named(self, out: &mut String) {
        self.write_icon(out);
        write!(out, "<span>{}</span>", self.label()).expect("String formatting");
    }
}
