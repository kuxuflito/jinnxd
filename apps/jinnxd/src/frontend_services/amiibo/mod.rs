//! Catalogue and picture work has its own worker so network waits do not hold
//! the application services queue or the render owner.
mod catalogue;
mod pictures;
#[cfg(test)]
mod tests;

use super::{
    store::{self, ConfigStore, Result},
    worker::Output,
};
use catalogue::{Catalogue, Refresh, figure_id};
use jinnxd_host::frontend::services::{
    AmiiboCommand, AmiiboDocument, AmiiboEvent, AmiiboStatus, Event,
};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

enum Work {
    Command {
        visit: u64,
        revision: u64,
        command: AmiiboCommand,
    },
    File {
        visit: u64,
        path: PathBuf,
    },
}
const MAX_PICTURES: usize = 200;
pub(super) struct Service {
    commands: Option<SyncSender<Work>>,
    revision: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}
impl Service {
    pub(super) fn new(store: ConfigStore, output: Output) -> Result<Self> {
        let (send, receive) = mpsc::sync_channel(32);
        let revision = Arc::new(AtomicU64::new(0));
        let active = revision.clone();
        let thread = thread::Builder::new()
            .name("amiibo-catalogue".into())
            .spawn(move || Worker::new(store, output, active).run(receive))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            commands: Some(send),
            revision,
            thread: Some(thread),
        })
    }
    pub(super) fn command(&self, visit: u64, command: AmiiboCommand) -> Result<()> {
        // The application worker is the sole producer. Publish only an enqueued
        // revision, so a full queue cannot cancel the active catalogue query.
        let invalidates = matches!(
            command,
            AmiiboCommand::Open { .. }
                | AmiiboCommand::ShowAll(_)
                | AmiiboCommand::Update
                | AmiiboCommand::Close
        );
        let revision = self.revision.load(Ordering::Acquire) + u64::from(invalidates);
        self.send(Work::Command {
            visit,
            revision,
            command,
        })?;
        if invalidates {
            self.revision.store(revision, Ordering::Release);
        }
        Ok(())
    }
    pub(super) fn file(&self, visit: u64, path: PathBuf) -> Result<()> {
        self.send(Work::File { visit, path })
    }
    fn send(&self, work: Work) -> Result<()> {
        self.commands
            .as_ref()
            .ok_or("Amiibo catalogue is closed.")?
            .try_send(work)
            .map_err(|error| {
                match error {
                    TrySendError::Full(_) => "Amiibo catalogue is busy.",
                    TrySendError::Disconnected(_) => "Amiibo catalogue is closed.",
                }
                .into()
            })
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        self.revision.fetch_add(1, Ordering::AcqRel);
        self.commands = None;
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::warn!(target: "Application", "Amiibo catalogue worker ended unexpectedly");
        }
    }
}
struct Worker {
    store: ConfigStore,
    output: Output,
    revision: Arc<AtomicU64>,
    catalogue: Catalogue,
    visit: Option<u64>,
    query_revision: u64,
    title: u64,
    document: AmiiboDocument,
    pictures: VecDeque<String>,
}
impl Worker {
    fn new(store: ConfigStore, output: Output, revision: Arc<AtomicU64>) -> Self {
        let catalogue = Catalogue::new(store.data.join("system/amiibo"));
        Self {
            store,
            output,
            revision,
            catalogue,
            visit: None,
            query_revision: 0,
            title: 0,
            document: AmiiboDocument::default(),
            pictures: VecDeque::new(),
        }
    }
    fn run(mut self, receive: Receiver<Work>) {
        loop {
            match receive.recv_timeout(if self.pictures.is_empty() {
                Duration::from_millis(100)
            } else {
                Duration::ZERO
            }) {
                Ok(Work::Command {
                    visit,
                    revision,
                    command,
                }) => self.command(visit, revision, command),
                Ok(Work::File { visit, path }) => self.file(visit, path),
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) if self.output.closed() => break,
                Err(mpsc::RecvTimeoutError::Timeout) => self.picture(),
            }
        }
    }
    fn command(&mut self, visit: u64, revision: u64, command: AmiiboCommand) {
        if let AmiiboCommand::Open { title, show_all } = command {
            self.visit = Some(visit);
            self.query_revision = revision;
            self.title = title;
            self.document = AmiiboDocument {
                show_all,
                ..Default::default()
            };
            self.read_settings();
            self.query(Refresh::Daily);
            return;
        }
        if self.visit != Some(visit) {
            return;
        }
        match command {
            AmiiboCommand::ShowAll(show_all) => {
                self.document.show_all = show_all;
                self.query_revision = revision;
                self.query(Refresh::Daily);
            }
            AmiiboCommand::Update => {
                self.query_revision = revision;
                self.query(Refresh::Forced);
            }
            AmiiboCommand::RandomId(random) => {
                self.document.random_id = random;
                self.save("amiibo.random_id", random.into());
                self.publish();
            }
            AmiiboCommand::LastFigure(id) if figure_id(&id) => {
                self.document.last_figure = Some(id.clone());
                self.save("amiibo.last_figure", id.into());
                self.publish();
            }
            AmiiboCommand::Series(series) => {
                self.queue_pictures(Some(&series));
            }
            AmiiboCommand::Close => {
                self.visit = None;
                self.pictures.clear();
            }
            _ => {}
        }
    }
    fn read_settings(&mut self) {
        match self.store.effective() {
            Ok(config) => {
                self.document.online = config.network.online_amiibo;
                self.document.random_id = config.amiibo.random_id;
                self.document.last_figure =
                    figure_id(&config.amiibo.last_figure).then_some(config.amiibo.last_figure);
            }
            Err(error) => {
                log::warn!(target: "Application", "Couldn't read Amiibo settings: {error}");
                self.document.online = false;
            }
        }
    }
    fn save(&mut self, path: &str, value: serde_json::Value) {
        let result = self.store.begin().and_then(|mut draft| {
            store::put(&mut draft.values, path, value.clone())?;
            draft.changes.insert(path.into(), value);
            self.store.commit(&draft).map(drop)
        });
        if let Err(error) = result {
            log::warn!(target: "Application", "Couldn't save Amiibo settings: {error}");
            self.document.error = Some("Couldn't save changes.".into());
        }
    }
    fn current(&self) -> bool {
        // A received command can precede its producer's revision publication.
        // Only a newer published revision invalidates this query.
        self.visit.is_some() && self.revision.load(Ordering::Acquire) <= self.query_revision
    }
    fn query(&mut self, refresh: Refresh) {
        if !self.current() {
            return;
        }
        self.document.status = AmiiboStatus::Loading;
        self.document.catalogue_error = None;
        self.document.error = None;
        self.pictures.clear();
        self.publish();
        self.document.online = self
            .store
            .effective()
            .map(|config| config.network.online_amiibo)
            .unwrap_or(false);
        let (figures, error) = self.catalogue.query(
            self.title,
            self.document.show_all,
            self.document.online,
            refresh,
        );
        if !self.current() {
            return;
        }
        self.document.series.clear();
        for figure in &figures {
            if !self.document.series.contains(&figure.series) {
                self.document.series.push(figure.series.clone());
            }
        }
        self.document.status = if figures.is_empty() && error.is_some() {
            AmiiboStatus::Failed
        } else {
            AmiiboStatus::Done
        };
        if self.document.status == AmiiboStatus::Failed {
            self.document.catalogue_error = error.map(str::to_owned);
        } else {
            self.document.error = error.map(str::to_owned);
        }
        self.document.figures = figures;
        let series = self
            .document
            .figures
            .iter()
            .find(|figure| Some(&figure.id) == self.document.last_figure.as_ref())
            .map(|figure| figure.series.clone());
        self.queue_pictures(series.as_deref());
        self.publish();
    }
    fn queue_pictures(&mut self, first: Option<&str>) {
        let figures = &self.document.figures;
        self.pictures = figures
            .iter()
            .filter(|figure| Some(figure.series.as_str()) == first)
            .chain(
                figures
                    .iter()
                    .filter(|figure| Some(figure.series.as_str()) != first),
            )
            .take(MAX_PICTURES)
            .map(|figure| figure.id.clone())
            .collect();
    }
    fn publish(&self) {
        if self.current() {
            self.output.deliver(Event::Amiibo(AmiiboEvent::View {
                visit: self.visit.expect("visit"),
                document: self.document.clone(),
            }));
        }
    }
    fn file(&mut self, visit: u64, path: PathBuf) {
        if self.visit != Some(visit) || !self.current() {
            return;
        }
        let valid = jinnxd_services::nfc::NfcState::validate_amiibo_file(
            &path,
            &self.store.data.join("system/key_retail.bin"),
        );
        match valid {
            Ok(()) => self
                .output
                .deliver(Event::Amiibo(AmiiboEvent::File { visit, path })),
            Err(error) => {
                log::warn!(target: "Application", "Couldn't read Amiibo file: {error}");
                self.document.error = Some("Couldn't read file.".into());
                self.publish();
            }
        }
    }
    fn picture(&mut self) {
        if !self.current() {
            self.pictures.clear();
            return;
        }
        let Some(id) = self.pictures.pop_front() else {
            return;
        };
        let Some(url) = self.catalogue.image(&id) else {
            return;
        };
        let online = self
            .store
            .effective()
            .map(|config| config.network.online_amiibo)
            .unwrap_or(false);
        if let Ok(encoded) =
            pictures::fetch(&self.store.data.join("system/amiibo/pictures"), url, online)
            && self.current()
        {
            self.output.deliver(Event::Amiibo(AmiiboEvent::Picture {
                visit: self.visit.expect("visit"),
                figure: id,
                encoded,
            }));
        }
    }
}
