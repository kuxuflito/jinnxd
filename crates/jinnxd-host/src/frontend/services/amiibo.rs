//! Catalogue work exchanged with the application worker.
use std::{path::PathBuf, sync::Arc};

#[derive(Clone, Debug)]
pub enum AmiiboCommand {
    Open { title: u64, show_all: bool },
    ShowAll(bool),
    RandomId(bool),
    LastFigure(String),
    Series(String),
    File,
    Update,
    Close,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmiiboStatus {
    Loading,
    Done,
    Failed,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AmiiboFigure {
    pub id: String,
    pub name: String,
    pub series: String,
    pub picture: Option<Arc<[u8]>>,
}
#[derive(Clone, Debug)]
pub struct AmiiboDocument {
    pub status: AmiiboStatus,
    pub series: Vec<String>,
    pub figures: Vec<AmiiboFigure>,
    pub last_figure: Option<String>,
    pub show_all: bool,
    pub random_id: bool,
    pub online: bool,
    pub catalogue_error: Option<String>,
    pub error: Option<String>,
}
impl Default for AmiiboDocument {
    fn default() -> Self {
        Self {
            status: AmiiboStatus::Loading,
            series: Vec::new(),
            figures: Vec::new(),
            last_figure: None,
            show_all: false,
            random_id: false,
            online: false,
            catalogue_error: None,
            error: None,
        }
    }
}
#[derive(Clone, Debug)]
pub enum AmiiboEvent {
    View {
        visit: u64,
        document: AmiiboDocument,
    },
    File {
        visit: u64,
        path: PathBuf,
    },
    Picture {
        visit: u64,
        figure: String,
        encoded: Arc<[u8]>,
    },
}
