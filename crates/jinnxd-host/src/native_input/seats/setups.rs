//! Saved controller setups, one per identity, and the saved player order.
use super::identity;
use crate::native_input::{ControllerInfo, InputProfile};
use jinnxd_common::input::ControllerStyle;
use serde_json::Value;
use std::collections::HashSet;

/// The types a setup may have; Handheld only from old settings, as a place it
/// is played at rather than a type.
const STYLES: [ControllerStyle; 5] = [
    ControllerStyle::JoyPair,
    ControllerStyle::Pro,
    ControllerStyle::JoyLeft,
    ControllerStyle::JoyRight,
    ControllerStyle::Handheld,
];

/// The settings can't be read as a whole: the session plays with nothing
/// saved and writes nothing.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::native_input) struct Damaged;

/// A controller's mapping, tuning and type: a profile without a driver ID or
/// a player.
#[derive(Clone, Debug)]
pub(in crate::native_input) struct Setup {
    profile: InputProfile,
}
impl Setup {
    /// A saved setup body for `identity`: it must read as a profile of a
    /// known type whose backend matches the identity.
    pub(super) fn parse(identity: &str, body: &Value) -> Result<Self, Damaged> {
        let mut body = body.as_object().ok_or(Damaged)?.clone();
        body.insert("id".into(), "setup".into());
        body.insert("player_index".into(), 0.into());
        let profile = InputProfile::from_value(Value::Object(body)).map_err(|_| Damaged)?;
        if !STYLES.contains(&profile.style) || profile.keyboard != (identity == identity::KEYBOARD)
        {
            return Err(Damaged);
        }
        Ok(Self { profile })
    }
    /// The defaults of a controller with nothing saved, as a Joy-Con pair.
    pub(super) fn defaults(controller: &ControllerInfo) -> Self {
        Self {
            profile: controller.default_profile(0, ControllerStyle::JoyPair),
        }
    }
    /// A body as saved: the profile without `id` and `player_index`.
    pub(super) fn body(profile: &InputProfile) -> Value {
        let mut value = profile.to_value();
        if let Some(body) = value.as_object_mut() {
            body.remove("id");
            body.remove("player_index");
        }
        value
    }
    pub(super) fn style(&self) -> ControllerStyle {
        self.profile.style
    }
    pub(super) fn name(&self) -> &str {
        &self.profile.name
    }
    /// This setup under another name, or as another type.
    pub(super) fn renamed(&self, name: String) -> Self {
        let mut profile = self.profile.clone();
        profile.name = name;
        Self { profile }
    }
    pub(super) fn retyped(&self, style: ControllerStyle) -> Self {
        let mut profile = self.profile.clone();
        profile.style = style;
        Self { profile }
    }
    /// The body to save.
    pub(super) fn saved_body(&self) -> Value {
        Self::body(&self.profile)
    }
    /// This setup played by `driver_id` at the input player `player`, as
    /// `style` when given.
    pub(super) fn config(
        &self,
        driver_id: &str,
        player: u32,
        style: Option<ControllerStyle>,
    ) -> InputProfile {
        let mut profile = self.profile.clone();
        profile.id = driver_id.into();
        profile.player = player;
        if let Some(style) = style {
            profile.style = style;
        }
        profile
    }
}

/// The saved setups and order as read at one moment. The order lists
/// identities, Player 1 first; identical controllers without a serial number
/// share one identity, so it may repeat. The keyboard is never in it.
#[derive(Clone, Debug, Default)]
pub(in crate::native_input) struct Setups {
    saved: Vec<(String, Setup)>,
    pub order: Vec<String>,
}
impl Setups {
    /// The stored setups and order. An entry that doesn't read, or repeats an
    /// identity, is skipped (it stays in the settings as it is). Damaged: no
    /// entry reads while some exist, or the order doesn't read.
    pub(super) fn parse(setups: &[Value], order: &[String]) -> Result<Self, Damaged> {
        let mut saved: Vec<(String, Setup)> = Vec::new();
        let mut unreadable = 0;
        for entry in setups {
            let read = entry["identity"]
                .as_str()
                .filter(|identity| identity::is_valid(identity))
                .filter(|identity| saved.iter().all(|(saved, _)| saved != identity))
                .and_then(|identity| {
                    Setup::parse(identity, &entry["config"])
                        .ok()
                        .map(|setup| (identity.to_owned(), setup))
                });
            match read {
                Some(setup) => saved.push(setup),
                None => unreadable += 1,
            }
        }
        if saved.is_empty() && unreadable > 0 {
            return Err(Damaged);
        }
        if unreadable > 0 {
            log::warn!(target: "Configuration", "Controller settings: {unreadable} saved setups can't be read; their controllers play as if nothing were saved.");
        }
        if order
            .iter()
            .any(|identity| !identity::is_valid(identity) || identity == identity::KEYBOARD)
        {
            return Err(Damaged);
        }
        Ok(Self {
            saved,
            order: order.to_vec(),
        })
    }
    /// These setups with `order` in use.
    pub(super) fn with_order(self, order: Vec<String>) -> Self {
        Self { order, ..self }
    }
    fn find(&self, identity: &str) -> Option<&Setup> {
        self.saved
            .iter()
            .find(|(saved, _)| saved == identity)
            .map(|(_, setup)| setup)
    }
    /// The controller's setup: its own, else its model's, else the defaults.
    /// The keyboard has only its own.
    pub(super) fn lookup(&self, controller: &ControllerInfo) -> Setup {
        self.saved_for(controller)
            .cloned()
            .unwrap_or_else(|| Setup::defaults(controller))
    }
    /// The saved setup the controller plays, its own or its model's.
    pub(super) fn saved_for(&self, controller: &ControllerInfo) -> Option<&Setup> {
        if controller.keyboard() {
            self.find(identity::KEYBOARD)
        } else {
            (controller.identity != controller.model_identity)
                .then(|| self.find(&controller.identity))
                .flatten()
                .or_else(|| self.find(&controller.model_identity))
        }
    }
    /// Nothing is saved under `identity`.
    pub(super) fn remove(&mut self, identity: &str) {
        self.saved.retain(|(saved, _)| saved != identity);
    }
    /// `setup` becomes the one saved under `identity`.
    pub(super) fn save(&mut self, identity: &str, setup: Setup) {
        match self.saved.iter_mut().find(|(saved, _)| saved == identity) {
            Some((_, saved)) => *saved = setup,
            None => self.saved.push((identity.to_owned(), setup)),
        }
    }
}

/// The place of a controller the order doesn't list by its own identity: the
/// first entry of its model not in `claimed`, which the controller takes over.
/// Controllers whose identity is their model match their entries directly.
pub(super) fn find_model_place(
    order: &[String],
    controller: &ControllerInfo,
    claimed: &HashSet<usize>,
) -> Option<usize> {
    if controller.keyboard()
        || !identity::is_valid(&controller.identity)
        || controller.identity == controller.model_identity
        || order.contains(&controller.identity)
    {
        return None;
    }
    (0..order.len())
        .find(|&index| order[index] == controller.model_identity && !claimed.contains(&index))
}

/// The order with the model entry at `index` rewritten to `controller`'s own
/// identity, in the same place, so later identical controllers don't contest
/// it.
pub(super) fn claim_model_place(
    order: &[String],
    index: usize,
    controller: &ControllerInfo,
) -> Vec<String> {
    let mut next = order.to_vec();
    next[index] = controller.identity.clone();
    next
}
