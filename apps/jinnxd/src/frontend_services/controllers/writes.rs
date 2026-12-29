//! The controller settings the worker writes: setups by identity, the
//! player order and the setups converted at start. What can't be written
//! still plays for the session; it is kept and written again later.
//! Read-only settings are not tried at all.
use super::Port;
use crate::frontend_services::store::{ConfigStore, Result};
use jinnxd_host::{
    frontend::services::{ControllersEvent, Event, WriteProblem},
    native_input::{ControllerSave, SetupChange},
};
use serde_json::json;
use std::time::{Duration, Instant};

/// How long a failed write waits before it is tried again.
const RETRY: Duration = Duration::from_secs(5);

#[derive(Default)]
pub(super) struct Writes {
    /// Setup changes not written yet, by identity, oldest first.
    setups: Vec<(String, SetupChange)>,
    /// The order in use, not written yet.
    order: Option<Vec<String>>,
    /// Setups converted from the per-player profiles with their order,
    /// written only while no setups are saved.
    conversion: Option<ControllerSave>,
    /// Why nothing is written now; the frontend shows that changes last
    /// until the application quits.
    problem: WriteProblem,
    retry_at: Option<Instant>,
}
impl Writes {
    pub(super) fn setup(&mut self, identity: String, change: SetupChange) {
        self.setups.retain(|(queued, _)| *queued != identity);
        self.setups.push((identity, change));
    }
    pub(super) fn order(&mut self, order: Vec<String>) {
        self.order = Some(order);
    }
    /// What the input owner asks to save: a grown order, or the converted
    /// setups with their order.
    pub(super) fn controllers(&mut self, save: ControllerSave) {
        if save.setups.is_some() {
            self.conversion = Some(save);
        } else {
            self.order = Some(save.order);
        }
    }
    /// Reports read-only settings, as when the worker starts.
    pub(super) fn check(&mut self, store: &ConfigStore, output: &Port) {
        if store.read_only() {
            self.retry_at = None;
            self.set_problem(WriteProblem::ReadOnly, output);
        } else if self.problem == WriteProblem::ReadOnly {
            self.set_problem(WriteProblem::None, output);
            self.flush(store, output);
        }
    }
    /// Writes everything queued now; read-only settings keep it queued.
    pub(super) fn flush(&mut self, store: &ConfigStore, output: &Port) {
        if self.setups.is_empty() && self.order.is_none() && self.conversion.is_none() {
            return;
        }
        if store.read_only() {
            self.check(store, output);
            return;
        }
        match self.write(store) {
            Ok(()) => {
                self.setups.clear();
                self.order = None;
                self.conversion = None;
                self.retry_at = None;
                self.set_problem(WriteProblem::None, output);
            }
            Err(error) => {
                log::error!(target: "Configuration", "Couldn't save the controller settings: {error}");
                self.retry_at = Some(Instant::now() + RETRY);
                self.set_problem(WriteProblem::CannotWrite, output);
            }
        }
    }
    /// Writes again what a failed write left, once its wait is over.
    pub(super) fn retry(&mut self, store: &ConfigStore, output: &Port) {
        self.check(store, output);
        if self.retry_at.is_some_and(|due| Instant::now() >= due) {
            self.flush(store, output);
        }
    }
    /// Clears every setup and the order; nothing queued is written after.
    pub(super) fn reset(&mut self, store: &ConfigStore, output: &Port) -> Result<()> {
        let mut draft = store.begin()?;
        store.edit(&mut draft, "input.controller_setups", json!([]))?;
        store.edit(&mut draft, "input.controller_order", json!([]))?;
        store.commit(&draft)?;
        *self = Self {
            problem: self.problem,
            ..Self::default()
        };
        self.set_problem(WriteProblem::None, output);
        Ok(())
    }
    fn write(&self, store: &ConfigStore) -> Result<()> {
        let mut draft = store.begin()?;
        let input = &draft.values["input"];
        let mut setups = input["controller_setups"].as_array().cloned();
        let mut order = None;
        if let Some(conversion) = self.conversion.as_ref().filter(|_| setups.is_none()) {
            setups = conversion.setups.clone();
            order = Some(conversion.order.clone());
        }
        let converted = order.is_some();
        let mut setups = setups.unwrap_or_default();
        for (identity, change) in &self.setups {
            let saved = setups
                .iter()
                .position(|saved| saved["identity"] == json!(identity));
            match (change, saved) {
                (SetupChange::Saved(body), Some(at)) => {
                    setups[at] = json!({"identity": identity, "config": body})
                }
                (SetupChange::Saved(body), None) => {
                    setups.push(json!({"identity": identity, "config": body}))
                }
                (SetupChange::Removed, Some(at)) => {
                    setups.remove(at);
                }
                (SetupChange::Removed, None) => {}
            }
        }
        if converted || !self.setups.is_empty() {
            store.edit(&mut draft, "input.controller_setups", json!(setups))?;
        }
        if let Some(order) = self.order.as_ref().or(order.as_ref()) {
            store.edit(&mut draft, "input.controller_order", json!(order))?;
        }
        store.commit(&draft).map(drop)
    }
    fn set_problem(&mut self, problem: WriteProblem, output: &Port) {
        if self.problem != problem {
            self.problem = problem;
            output.emit(Event::Controllers(ControllersEvent::Problem(problem)));
        }
    }
}
