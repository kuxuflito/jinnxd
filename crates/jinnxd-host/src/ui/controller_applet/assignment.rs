//! The L + R screen's slots: which controller plays which player, the one
//! being moved, and whether the game's minimum is met. No UI or IO.
use crate::native_input::ConnectedController;
use jinnxd_common::input::ControllerStyle;

/// The controller in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Holder {
    pub device: String,
    pub name: String,
    pub style: ControllerStyle,
    /// False while the controller is disconnected.
    pub connected: bool,
}

pub(super) struct Assignment {
    minimum: usize,
    /// The styles a join may pick, in the order it tries them.
    allowed: Vec<ControllerStyle>,
    slots: Vec<Option<Holder>>,
    moving: Option<usize>,
    /// Controllers playing at open, shown or not. One of them keeps its slot
    /// while disconnected; any other controller leaves it.
    seated: Vec<String>,
}
impl Assignment {
    /// `players` are the controllers playing now, in player order. Those
    /// within `maximum` whose style, or its Pro Controller ↔ Joy-Con pair
    /// remap, is allowed show in their slots; Handheld only when no other
    /// player plays.
    pub(super) fn new(
        minimum: usize,
        maximum: usize,
        allowed: Vec<ControllerStyle>,
        players: &[&ConnectedController],
    ) -> Self {
        let mut assignment = Self {
            minimum,
            allowed,
            slots: vec![None; maximum],
            moving: None,
            seated: players
                .iter()
                .filter(|controller| controller.playing.is_some())
                .map(|controller| controller.info.id.clone())
                .collect(),
        };
        let others = players.iter().any(|controller| {
            controller
                .playing
                .is_some_and(|playing| playing.style != ControllerStyle::Handheld)
        });
        for (slot, controller) in assignment.slots.iter_mut().zip(players) {
            let Some(playing) = controller.playing else {
                continue;
            };
            if playing.style == ControllerStyle::Handheld && others {
                continue;
            }
            if let Some(style) = remap_into(playing.style, &assignment.allowed) {
                *slot = Some(holder(controller, style));
            }
        }
        assignment
    }
    pub(super) fn slots(&self) -> &[Option<Holder>] {
        &self.slots
    }
    pub(super) fn moving(&self) -> Option<usize> {
        self.moving
    }
    pub(super) fn can_continue(&self) -> bool {
        let playing = self.slots.iter().flatten().filter(|h| h.connected).count();
        playing >= self.minimum
    }
    /// Seats `controller` in the lowest free slot, or with none free in the
    /// lowest disconnected player's slot. The settings refuse Handheld beside
    /// another player: a join next to a filled slot never picks it, and
    /// another slot's Handheld controller takes another style.
    pub(super) fn join(
        &mut self,
        controller: &ConnectedController,
        roster: &[ConnectedController],
    ) {
        let id = &controller.info.id;
        if self
            .slots
            .iter()
            .flatten()
            .any(|holder| holder.device == *id)
        {
            return;
        }
        let Some(target) = self.slots.iter().position(Option::is_none).or_else(|| {
            self.slots
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|h| !h.connected))
        }) else {
            return;
        };
        let others = self
            .slots
            .iter()
            .enumerate()
            .any(|(index, slot)| index != target && slot.is_some());
        let allowed: Vec<_> = self
            .allowed
            .iter()
            .copied()
            .filter(|&style| !others || style != ControllerStyle::Handheld)
            .collect();
        let Some(style) = join_style(controller, &allowed) else {
            return;
        };
        let handheld = self.slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|holder| holder.style == ControllerStyle::Handheld)
        });
        if let Some(index) = handheld.filter(|&index| index != target) {
            let holder = self.slots[index]
                .as_mut()
                .expect("a Handheld slot is filled");
            let restyled = roster
                .iter()
                .find(|known| known.info.id == holder.device)
                .and_then(|known| join_style(known, &allowed));
            match restyled {
                Some(style) => holder.style = style,
                None => return,
            }
        }
        self.slots[target] = Some(holder(controller, style));
    }
    pub(super) fn remove(&mut self, slot: usize) {
        if self.slots.get(slot).is_none_or(Option::is_none) {
            return;
        }
        self.slots[slot] = None;
        if self.moving == Some(slot) {
            self.moving = None;
        }
    }
    pub(super) fn reset(&mut self) {
        self.slots.fill(None);
        self.moving = None;
    }
    pub(super) fn pick_up(&mut self, slot: usize) {
        if self.slots.get(slot).is_some_and(Option::is_some) {
            self.moving = Some(slot);
        }
    }
    /// Swaps the moving controller with its neighbour in `direction` (-1 or 1).
    pub(super) fn step(&mut self, direction: isize) -> bool {
        let Some(current) = self.moving else {
            return false;
        };
        let Some(target) = current
            .checked_add_signed(direction)
            .filter(|&target| target < self.slots.len())
        else {
            return false;
        };
        self.slots.swap(current, target);
        self.moving = Some(target);
        true
    }
    pub(super) fn place(&mut self) {
        self.moving = None;
    }
    /// Reorder controllers follows the connected controllers: grows to `count`
    /// free slots at the end, or drops free slots from the end down to it;
    /// a filled slot and the slot being moved stay.
    pub(super) fn resize(&mut self, count: usize) {
        let count = count.max(1);
        while self.slots.len() < count {
            self.slots.push(None);
        }
        while self.slots.len() > count
            && self.slots.last().is_some_and(Option::is_none)
            && self.moving != Some(self.slots.len() - 1)
        {
            self.slots.pop();
        }
    }
    /// Follows a change of the connected controllers: a slot's controller
    /// that disconnected is marked so when it played at open, else it leaves.
    pub(super) fn connected(&mut self, roster: &[ConnectedController]) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let Some(holder) = slot else {
                continue;
            };
            let connected = roster.iter().any(|known| known.info.id == holder.device);
            if !connected && !self.seated.contains(&holder.device) {
                *slot = None;
                if self.moving == Some(index) {
                    self.moving = None;
                }
            } else {
                holder.connected = connected;
            }
        }
    }
}

fn holder(controller: &ConnectedController, style: ControllerStyle) -> Holder {
    Holder {
        device: controller.info.id.clone(),
        name: controller.info.name.clone(),
        style,
        connected: true,
    }
}

/// The style a join gives `controller`: the one it plays as now when allowed
/// (or its remap), otherwise Pro Controller when allowed, otherwise the first
/// allowed style.
fn join_style(
    controller: &ConnectedController,
    allowed: &[ControllerStyle],
) -> Option<ControllerStyle> {
    controller
        .playing
        .map(|playing| playing.style)
        .filter(|&style| style != ControllerStyle::Handheld)
        .and_then(|style| remap_into(style, allowed))
        .or_else(|| {
            allowed
                .contains(&ControllerStyle::Pro)
                .then_some(ControllerStyle::Pro)
                .or_else(|| allowed.first().copied())
        })
}

/// `style` when allowed, otherwise the Pro Controller ↔ Joy-Con pair remap HID
/// applies when that is allowed.
fn remap_into(style: ControllerStyle, allowed: &[ControllerStyle]) -> Option<ControllerStyle> {
    let remap = match style {
        ControllerStyle::Pro => Some(ControllerStyle::JoyPair),
        ControllerStyle::JoyPair => Some(ControllerStyle::Pro),
        _ => None,
    };
    std::iter::once(style)
        .chain(remap)
        .find(|style| allowed.contains(style))
}
