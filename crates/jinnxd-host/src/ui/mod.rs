//! The RmlUi frontend: screens, their retained documents, input and the
//! native-to-Vulkan draw conversion. Everything here stays on the render owner.
/// A fieldless enum with `ALL`, its variants in declaration order, so code
/// that walks every variant needs no second list.
macro_rules! listed_enum {
    ($(#[$meta:meta])* $vis:vis enum $name:ident {
        $($(#[$variant_meta:meta])* $variant:ident,)*
    }) => {
        $(#[$meta])* $vis enum $name {
            $($(#[$variant_meta])* $variant,)*
        }
        impl $name {
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant,)*];
        }
    };
}

mod amiibo;
pub mod applets;
mod content;
mod controller_applet;
mod controllers;
mod dialog;
mod document;
mod focus;
mod frame;
pub(crate) mod frontend;
mod game_controls;
mod hints;
mod input;
mod keyboard;
mod library;
mod markup;
mod pointer;
mod prompts;
mod saves;
mod services;
mod settings;
mod setup;
mod sheets;
mod startup;
mod status_bar;
mod storage;
#[cfg(all(test, feature = "test-support"))]
mod tests;
mod users;
mod view;
pub(crate) use document::Document;
pub(crate) use frontend::{FrontendAction, FrontendModel, FrontendUpdate, WindowState};
pub(crate) use game_controls::{GameOperation, GameStatus};
pub(crate) use library::{Departure, LaunchTile, TilePlace};
pub use library::{
    Entry, Library, LibraryProblem, LibraryQuery, MotionEffects, ReleaseSync, TitleFacts, sort_name,
};
pub(crate) use status_bar::{SHARE as STATUS_BAR_SHARE, StatusBarView, StatusFigures, StatusLine};
pub(crate) use view::dp_ratio;

use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Preview {
    pub assets: PathBuf,
    pub library: Library,
}

/// The files packages carry; the `[runtime]` section lists those the
/// frontend needs to start.
const REQUIRED_FILES: &str = include_str!("../../../../assets/ui/required-files.txt");

fn runtime_files() -> impl Iterator<Item = &'static str> {
    REQUIRED_FILES
        .lines()
        .map(str::trim)
        .skip_while(|line| *line != "[runtime]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

/// The first file the frontend needs that is missing from `assets`.
pub fn missing_asset(assets: &std::path::Path) -> Option<PathBuf> {
    runtime_files()
        .map(|file| assets.join(file))
        .find(|path| !path.is_file())
}

#[cfg(test)]
mod runtime_files_tests {
    #[test]
    fn every_document_and_its_style_is_a_runtime_file() {
        let required: Vec<_> = super::runtime_files().collect();
        for document in super::view::Doc::ALL {
            let name = document.name();
            for file in [format!("{name}.rml"), format!("{name}.rcss")] {
                assert!(required.contains(&file.as_str()), "{file}");
            }
        }
    }
}
