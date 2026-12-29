//! Seats connected controllers as players. Pure:
//! it reads and writes no settings. Rules:
//!
//! - Connected controllers take their entries in the saved order. Identical
//!   identities take them by occurrence, in connection order; a controller
//!   keeps the entry it took while it stays connected (its claim).
//! - A controller with a serial number the order doesn't list claims the
//!   first unclaimed entry of its model, rewritten to its serial; otherwise it
//!   is appended.
//! - Outside a game, players are the connected controllers in order: gaps
//!   close.
//! - During a game, a disconnect holds the player's spot; a reconnect with the
//!   same identity takes it back; any other controller takes the next spot
//!   after the last. Game stop closes gaps.
//! - At most eight players; the rest are benched.
//! - After a game's own L + R screen, the controllers that didn't join sit out
//!   that game until it stops.
//! - The keyboard is never in the order; it plays as Player 1 only when no
//!   controller is connected, or, when it joined a game's own L + R screen,
//!   where it joined for the rest of that game.
use super::{
    identity,
    setups::{claim_model_place, find_model_place},
};
use crate::native_input::ControllerInfo;
use std::collections::{HashMap, HashSet};

pub(super) const MAX_PLAYERS: u32 = 8;

/// A player's spot. The controller is `None` while the spot is held during a
/// game for the controller that disconnected from it. `place` is the spot's
/// entry in the order, `None` for a controller that reports no identity.
#[derive(Clone, Debug)]
pub(super) struct Seat {
    pub player: u32,
    pub identity: String,
    pub controller: Option<ControllerInfo>,
    pub place: Option<usize>,
}
impl Seat {
    pub(super) fn held(&self) -> bool {
        self.controller.is_none()
    }
    fn plays(&self, driver_id: &str) -> bool {
        self.controller.as_ref().is_some_and(|c| c.id == driver_id)
    }
    fn keyboard(&self) -> bool {
        self.controller
            .as_ref()
            .is_some_and(ControllerInfo::keyboard)
    }
}

type Claims = HashMap<String, (String, Option<usize>)>;

/// One seating of the connected controllers.
#[derive(Clone, Debug, Default)]
pub(super) struct SeatPlan {
    /// Each connected controller's identity and entry in `order`.
    claims: Claims,
    /// The order to save: the given one, extended or with a model entry claimed.
    pub order: Vec<String>,
    /// `order` differs from the one the plan was made from.
    pub order_changed: bool,
    pub in_game: bool,
    /// Player 1 first; during a game, held spots are included.
    pub seats: Vec<Seat>,
    /// The keyboard playing as Player 1 because no controller is connected.
    pub keyboard: Option<ControllerInfo>,
    /// Players whose controller disconnected during the game in this plan.
    pub disconnected: Vec<u32>,
    sitting_out: Vec<ControllerInfo>,
    /// Identities of controllers that sat out this game and are disconnected.
    sitting_out_away: Vec<String>,
}
impl SeatPlan {
    /// Seats `connected` (connection order, the keyboard included or not)
    /// against `order`, after this seating.
    pub(super) fn plan(
        &self,
        order: &[String],
        connected: &[ControllerInfo],
        in_game: bool,
    ) -> Self {
        build(self, order, connected, in_game, None)
    }
    /// The seating after an L + R screen: `joined` (in player order) come
    /// first and the order's other entries follow in their previous order.
    /// Gaps close, during a game too. With `bench` (a game's own screen) only
    /// the joined controllers play and the other connected ones sit out the
    /// game; a keyboard among `joined` plays where it joined, for that game
    /// only. Without it (Reorder controllers) everyone plays, and a keyboard
    /// that joined the game's screen keeps playing after the pads.
    pub(super) fn reorder(
        &self,
        order: &[String],
        joined: &[ControllerInfo],
        connected: &[ControllerInfo],
        in_game: bool,
        bench: bool,
    ) -> Self {
        let connected_pads = pads(connected);
        let mut reserved: Vec<(String, usize)> = Vec::new();
        for pad in &connected_pads {
            if let Some(place) = valid_claim(&self.claims, pad, order)
                && reserved.iter().all(|&(_, taken)| taken != place)
            {
                reserved.push((pad.id.clone(), place));
            }
        }
        let mut consumed = HashSet::new();
        let mut head: Vec<String> = Vec::new();
        let mut claims = Claims::new();
        let joined_pads = pads(joined);
        for pad in &joined_pads {
            if !identity::is_valid(&pad.identity) || claims.contains_key(&pad.id) {
                continue;
            }
            let own = reserved
                .iter()
                .find(|(id, place)| *id == pad.id && !consumed.contains(place))
                .map(|&(_, place)| place);
            let at = own.or_else(|| {
                let taken: HashSet<usize> = consumed
                    .iter()
                    .copied()
                    .chain(reserved.iter().map(|&(_, place)| place))
                    .collect();
                first_free(order, &pad.identity, &taken)
                    .or_else(|| find_model_place(order, pad, &taken))
            });
            if let Some(at) = at {
                consumed.insert(at);
            }
            claims.insert(pad.id.clone(), (pad.identity.clone(), Some(head.len())));
            head.push(pad.identity.clone());
        }
        let mut moved = HashMap::new();
        let mut next = head;
        for (index, entry) in order.iter().enumerate() {
            if !consumed.contains(&index) {
                moved.insert(index, next.len());
                next.push(entry.clone());
            }
        }
        for (id, place) in &reserved {
            if !claims.contains_key(id)
                && let Some(&to) = moved.get(place)
            {
                claims.insert(id.clone(), (order[*place].clone(), Some(to)));
            }
        }
        let sit_out: Option<HashSet<String>> = bench.then(|| {
            connected_pads
                .iter()
                .filter(|pad| joined_pads.iter().all(|joined| joined.id != pad.id))
                .map(|pad| pad.id.clone())
                .collect()
        });
        let keyboard = connected.iter().find(|c| c.keyboard());
        let keyboard_at = if bench {
            keyboard.and_then(|keyboard| {
                let index = joined
                    .iter()
                    .position(|c| c.keyboard() && c.id == keyboard.id)?;
                Some(
                    joined[..index]
                        .iter()
                        .filter(|c| {
                            !c.keyboard() && connected_pads.iter().any(|pad| pad.id == c.id)
                        })
                        .count(),
                )
            })
        } else {
            // Reorder controllers during a game: a keyboard that joined the
            // game's screen keeps playing, after the reordered pads.
            keyboard
                .filter(|keyboard| {
                    in_game
                        && self.in_game
                        && self.seats.iter().any(|seat| seat.plays(&keyboard.id))
                })
                .map(|_| usize::MAX)
        };
        build(
            self,
            &next,
            connected,
            in_game,
            Some(Reordering {
                claims,
                from: order,
                sit_out,
                keyboard_at,
            }),
        )
    }
}

/// One entry of the Controllers list, before the keyboard.
pub(super) enum Listed<'a> {
    /// A player's spot: its controller, or held for the one that left.
    Seat(&'a Seat),
    /// An entry of the order whose controller is not connected.
    Away(&'a str),
    /// A connected controller that doesn't play: it sits out the game, or
    /// it is past the eighth player.
    Idle {
        controller: &'a ControllerInfo,
        sitting_out: bool,
    },
}
impl SeatPlan {
    /// The players by number, then the order's entries whose controller is
    /// not connected, the controllers sitting out the game and those past
    /// eight.
    pub(super) fn listing<'a>(&'a self, connected: &'a [ControllerInfo]) -> Vec<Listed<'a>> {
        let sitting_out =
            |pad: &ControllerInfo| self.sitting_out.iter().any(|sat| sat.id == pad.id);
        let mut seen = HashSet::new();
        let benched: Vec<&ControllerInfo> = connected
            .iter()
            .filter(|c| !c.keyboard() && !c.id.is_empty() && seen.insert(c.id.as_str()))
            .filter(|pad| self.seats.iter().all(|seat| !seat.plays(&pad.id)) && !sitting_out(pad))
            .collect();
        let idle = self.sitting_out.iter().chain(benched.iter().copied());
        let places: HashSet<usize> = self
            .seats
            .iter()
            .filter_map(|seat| seat.place)
            .chain(idle.filter_map(|pad| self.claims.get(&pad.id).and_then(|(_, place)| *place)))
            .collect();
        let mut listing: Vec<Listed> = self.seats.iter().map(Listed::Seat).collect();
        listing.extend(
            self.order
                .iter()
                .enumerate()
                .filter(|(index, _)| !places.contains(index))
                .map(|(_, identity)| Listed::Away(identity)),
        );
        let idle = |controller, sitting_out| Listed::Idle {
            controller,
            sitting_out,
        };
        listing.extend(self.sitting_out.iter().map(|pad| idle(pad, true)));
        listing.extend(benched.into_iter().map(|pad| idle(pad, false)));
        listing
    }
}

/// What an L + R screen decided, for `build`.
struct Reordering<'a> {
    claims: Claims,
    /// The order the screen started from, for `order_changed`.
    from: &'a [String],
    /// Connected controllers (driver IDs) that sit out the game.
    sit_out: Option<HashSet<String>>,
    /// The keyboard's place among the seated pads, if it plays at a seat.
    keyboard_at: Option<usize>,
}

fn build(
    previous: &SeatPlan,
    order: &[String],
    connected: &[ControllerInfo],
    in_game: bool,
    reordering: Option<Reordering>,
) -> SeatPlan {
    let pads = pads(connected);
    // A reorder closes gaps, as does starting or stopping a game; otherwise
    // a running game keeps its players.
    let continuing = in_game && previous.in_game && reordering.is_none();
    let claims = reordering.as_ref().map_or(&previous.claims, |r| &r.claims);
    let mut place: HashMap<String, Option<usize>> = HashMap::new();
    let mut taken = HashSet::new();
    for pad in &pads {
        if let Some(at) = valid_claim(claims, pad, order)
            && taken.insert(at)
        {
            place.insert(pad.id.clone(), Some(at));
        }
    }
    let (from, sit_out, keyboard_at) = match reordering {
        Some(r) => (r.from, r.sit_out, r.keyboard_at),
        None => (order, None, None),
    };
    let mut seating = Seating {
        previous,
        next: order.to_vec(),
        keyboard: connected.iter().find(|c| c.keyboard()).cloned(),
        pads,
        continuing,
        place,
        taken,
        seats: Vec::new(),
        disconnected: Vec::new(),
        sitting_out: Vec::new(),
        sitting_out_away: Vec::new(),
    };
    if continuing {
        seating.keep_seats();
    }
    seating.place_pads();
    if continuing {
        seating.continue_game();
    } else {
        seating.seat_in_order(sit_out.as_ref(), keyboard_at);
    }
    seating.finish(in_game, from)
}

/// A seating being built from the previous one.
struct Seating<'a> {
    previous: &'a SeatPlan,
    next: Vec<String>,
    pads: Vec<ControllerInfo>,
    keyboard: Option<ControllerInfo>,
    continuing: bool,
    /// Each pad's entry in `next`.
    place: HashMap<String, Option<usize>>,
    taken: HashSet<usize>,
    seats: Vec<Seat>,
    disconnected: Vec<u32>,
    sitting_out: Vec<ControllerInfo>,
    sitting_out_away: Vec<String>,
}
impl Seating<'_> {
    /// A running game keeps its players; a seat whose controller left is held.
    fn keep_seats(&mut self) {
        for seat in &self.previous.seats {
            // A keyboard that joined the game's screen keeps playing while it
            // is there; it holds no spot.
            if seat.keyboard() {
                if let Some(keyboard) = &self.keyboard {
                    self.seats.push(Seat {
                        controller: Some(keyboard.clone()),
                        ..seat.clone()
                    });
                }
                continue;
            }
            let still = seat.controller.as_ref().and_then(|controller| {
                self.pads
                    .iter()
                    .find(|pad| pad.id == controller.id && pad.identity == seat.identity)
                    .cloned()
            });
            if still.is_none() && !seat.held() {
                self.disconnected.push(seat.player);
            }
            self.seats.push(Seat {
                controller: still,
                ..seat.clone()
            });
        }
        for seat in self.seats.iter().filter(|seat| seat.held()) {
            if let Some(at) = seat.place
                && self.next.get(at) == Some(&seat.identity)
            {
                self.taken.insert(at);
            }
        }
    }

    /// Gives every pad without a claim an entry in the order: its held spot,
    /// a free entry of its identity, a model entry it claims, or a new one.
    fn place_pads(&mut self) {
        for pad in &self.pads {
            if self.place.contains_key(&pad.id) {
                continue;
            }
            let retake = if self.continuing && self.seats.iter().all(|seat| !seat.plays(&pad.id)) {
                self.seats
                    .iter()
                    .position(|seat| seat.held() && seat.identity == pad.identity)
            } else {
                None
            };
            let mut at = retake
                .and_then(|retake| self.seats[retake].place)
                .filter(|&held| self.next.get(held) == Some(&pad.identity));
            if at.is_none() && identity::is_valid(&pad.identity) {
                at = first_free(&self.next, &pad.identity, &self.taken);
                if at.is_none()
                    && let Some(model) = find_model_place(&self.next, pad, &self.taken)
                {
                    self.next = claim_model_place(&self.next, model, pad);
                    at = Some(model);
                }
                if at.is_none() {
                    self.next.push(pad.identity.clone());
                    at = Some(self.next.len() - 1);
                }
            }
            if let Some(at) = at {
                self.taken.insert(at);
            }
            self.place.insert(pad.id.clone(), at);
            if let Some(retake) = retake {
                self.seats[retake].identity = pad.identity.clone();
                self.seats[retake].controller = Some(pad.clone());
                self.seats[retake].place = at;
            }
        }
    }

    /// During a game: who sat out keeps sitting out, newcomers take the next
    /// players.
    fn continue_game(&mut self) {
        let pads = &self.pads;
        self.sitting_out_away
            .extend(self.previous.sitting_out_away.iter().cloned());
        for sat in &self.previous.sitting_out {
            match pads
                .iter()
                .find(|pad| pad.id == sat.id && pad.identity == sat.identity)
            {
                Some(still) => self.sitting_out.push(still.clone()),
                None => self.sitting_out_away.push(sat.identity.clone()),
            }
        }
        for seat in &mut self.seats {
            if let Some(controller) = seat.controller.as_ref().filter(|c| !c.keyboard())
                && let Some(pad) = pads.iter().find(|pad| pad.id == controller.id)
            {
                seat.place = self.place[&pad.id];
                seat.controller = Some(pad.clone());
            }
        }
        let mut last = self.seats.iter().map(|seat| seat.player).max().unwrap_or(0);
        for pad in pads {
            if self.seats.iter().any(|seat| seat.plays(&pad.id))
                || self.sitting_out.iter().any(|sat| sat.id == pad.id)
            {
                continue;
            }
            // A controller that sat out and came back sits out again.
            if let Some(away) = self
                .sitting_out_away
                .iter()
                .position(|identity| *identity == pad.identity)
                .filter(|_| !pad.identity.is_empty())
            {
                self.sitting_out_away.remove(away);
                self.sitting_out.push(pad.clone());
            } else if last < MAX_PLAYERS {
                last += 1;
                self.seats.push(Seat {
                    player: last,
                    identity: pad.identity.clone(),
                    controller: Some(pad.clone()),
                    place: self.place[&pad.id],
                });
            }
        }
    }

    /// Outside a game, or after an L + R screen: players follow the order,
    /// without gaps.
    fn seat_in_order(&mut self, sit_out: Option<&HashSet<String>>, keyboard_at: Option<usize>) {
        let mut ordered: Vec<&ControllerInfo> = self.pads.iter().collect();
        // Stable: controllers without a place stay in connection order, after
        // every placed one.
        ordered.sort_by_key(|pad| self.place[&pad.id].unwrap_or(usize::MAX));
        let keyboard_seat = keyboard_at.is_some() && self.keyboard.is_some();
        for pad in ordered {
            if sit_out.is_some_and(|sit_out| sit_out.contains(&pad.id)) {
                self.sitting_out.push(pad.clone());
            } else if (self.seats.len() as u32) < MAX_PLAYERS - u32::from(keyboard_seat) {
                self.seats.push(Seat {
                    player: self.seats.len() as u32 + 1,
                    identity: pad.identity.clone(),
                    controller: Some(pad.clone()),
                    place: self.place[&pad.id],
                });
            }
        }
        if let (Some(at), Some(keyboard)) = (keyboard_at, &self.keyboard) {
            self.seats.insert(
                at.min(self.seats.len()),
                Seat {
                    player: 0,
                    identity: identity::KEYBOARD.into(),
                    controller: Some(keyboard.clone()),
                    place: None,
                },
            );
            for (index, seat) in self.seats.iter_mut().enumerate() {
                seat.player = index as u32 + 1;
            }
        }
    }

    fn finish(mut self, in_game: bool, from: &[String]) -> SeatPlan {
        let claims = self
            .pads
            .iter()
            .map(|pad| (pad.id.clone(), (pad.identity.clone(), self.place[&pad.id])))
            .collect();
        // The keyboard plays only when no controller is connected (held spots
        // don't count), unless it plays at a seat of its own.
        let pad_connected = !self.pads.is_empty() || self.seats.iter().any(Seat::keyboard);
        self.seats.sort_by_key(|seat| seat.player);
        SeatPlan {
            claims,
            order_changed: self.next != from,
            order: self.next,
            in_game,
            seats: self.seats,
            keyboard: if pad_connected { None } else { self.keyboard },
            disconnected: self.disconnected,
            sitting_out: self.sitting_out,
            sitting_out_away: self.sitting_out_away,
        }
    }
}

/// The connected controllers without the keyboard, each driver ID once, in
/// connection order.
fn pads(connected: &[ControllerInfo]) -> Vec<ControllerInfo> {
    let mut seen = HashSet::new();
    connected
        .iter()
        .filter(|c| !c.keyboard() && !c.id.is_empty() && seen.insert(c.id.clone()))
        .cloned()
        .collect()
}

fn valid_claim(claims: &Claims, pad: &ControllerInfo, order: &[String]) -> Option<usize> {
    let (identity, place) = claims.get(&pad.id)?;
    let place = (*identity == pad.identity).then_some(*place).flatten()?;
    (order.get(place) == Some(&pad.identity)).then_some(place)
}

fn first_free(order: &[String], identity: &str, taken: &HashSet<usize>) -> Option<usize> {
    (0..order.len()).find(|index| order[*index] == identity && !taken.contains(index))
}
