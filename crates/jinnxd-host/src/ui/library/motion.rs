//! Where the library's row of tiles is and how it moves: a position along each list, in games,
//! and a lift between the lists, in lists. A drag sets them; otherwise springs take them to rest.
use super::lists::{LISTS, List};
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

/// Tile sizes and distances, in dp.
pub(in crate::ui) const SELECTED_SIZE: f32 = 264.;
pub(in crate::ui) const TILE_SIZE: f32 = 184.;
const GAP: f32 = 28.;
/// From the centre of the selected tile to its neighbour's.
const FIRST_STEP: f32 = SELECTED_SIZE / 2. + GAP + TILE_SIZE / 2.;
/// Between the centres of the other tiles.
const STEP: f32 = TILE_SIZE + GAP;
/// Between the centre lines of two lists.
pub(in crate::ui) const LIST_DISTANCE: f32 = 300.;

/// How fast keys settle the row, in 1/s.
const KEY_RATE: f32 = 16.;
const LIFT_RATE: f32 = 11.;
/// A throw settles slower the further it goes.
const THROW_RATES: std::ops::RangeInclusive<f32> = 5.5..=9.;
const THROW_RATE_PER_GAME: f32 = 0.35;
/// How far a throw carries: its speed over this time.
const THROW_TIME: f32 = 0.28;
/// A throw faster than this, in games per second, moves at least one game once it has left the
/// first by `THROW_DISTANCE`.
const THROW_SPEED: f32 = 0.6;
const THROW_DISTANCE: f32 = 0.08;
/// A drag past either end of a list moves by this share of the pointer.
const END_RESISTANCE: f32 = 0.35;
/// The share of the distance between lists past which a drag switches the list.
const SWITCH_DISTANCE: f32 = 0.28;
/// A vertical flick faster than this, in dp per second, switches the list.
const SWITCH_SPEED: f32 = 450.;
/// The part of a drag its speed is measured over.
const SPEED_WINDOW: Duration = Duration::from_millis(90);
/// A pointer that rested this long before the release throws nothing.
const REST: Duration = Duration::from_millis(80);

/// The horizontal distance, in dp, of the tile `games` after the row's position.
pub(in crate::ui) fn tile_offset(games: f32) -> f32 {
    let distance = games.abs();
    games.signum() * (distance.min(1.) * FIRST_STEP + (distance - 1.).max(0.) * STEP)
}
/// The size, relative to the selected tile, of the tile `games` after the row's position.
pub(in crate::ui) fn tile_scale(games: f32) -> f32 {
    1. + (TILE_SIZE / SELECTED_SIZE - 1.) * games.abs().min(1.)
}
/// The tiles that fit whole beside the selected one on each side of a row `width` dp wide.
pub(super) fn whole_neighbours(width: f32) -> usize {
    let room = width / 2. - TILE_SIZE / 2. - FIRST_STEP;
    if room < 0. {
        0
    } else {
        (room / STEP) as usize + 1
    }
}
/// The tiles any part of which shows on each side of a row `width` dp wide while it moves.
pub(super) fn shown_neighbours(width: f32) -> usize {
    whole_neighbours(width) + 2
}

/// Whether the interface moves things that only decorate it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MotionEffects {
    #[default]
    Full,
    /// They are where they go at once, and what would keep moving is still.
    Reduced,
}

/// A critically damped spring.
#[derive(Clone, Copy, Debug)]
struct Spring {
    value: f32,
    speed: f32,
    target: f32,
    rate: f32,
}
impl Spring {
    const fn at(value: f32) -> Self {
        Self {
            value,
            speed: 0.,
            target: value,
            rate: KEY_RATE,
        }
    }
    fn moving(&self) -> bool {
        self.value != self.target || self.speed != 0.
    }
    fn stop(&mut self) {
        self.speed = 0.;
        self.target = self.value;
    }
    fn advance(&mut self, seconds: f32) {
        /// Closer and slower than this is at rest.
        const REST_DISTANCE: f32 = 0.002;
        const REST_SPEED: f32 = 0.03;
        let offset = self.value - self.target;
        let drift = self.speed + self.rate * offset;
        let decay = (-self.rate * seconds).exp();
        self.value = self.target + (offset + drift * seconds) * decay;
        self.speed = (self.speed - self.rate * drift * seconds) * decay;
        if (self.value - self.target).abs() < REST_DISTANCE && self.speed.abs() < REST_SPEED {
            *self = Self::at(self.target);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    /// Along the list.
    Along,
    /// Between the lists.
    Across,
}
#[derive(Clone, Debug)]
struct Drag {
    /// The press stopped a thrown row.
    caught: bool,
    /// The position along the list at the press.
    from: f32,
    /// The first movement decides it.
    axis: Option<Axis>,
    /// The pointer's movement since the axis was decided, in dp.
    moved: [f32; 2],
    trail: VecDeque<(Instant, [f32; 2])>,
}
impl Drag {
    /// The pointer's speed at a release at `now`, in dp per second.
    fn speed(&self, now: Instant) -> [f32; 2] {
        let (Some(&(start, from)), Some(&(end, to))) = (self.trail.front(), self.trail.back())
        else {
            return [0.; 2];
        };
        let seconds = end.duration_since(start).as_secs_f32();
        if now.saturating_duration_since(end) > REST || seconds < 0.008 {
            return [0.; 2];
        }
        [(to[0] - from[0]) / seconds, (to[1] - from[1]) / seconds]
    }
}

/// What a released drag does to the shown list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Released {
    Nothing,
    PreviousList,
    NextList,
}

#[derive(Clone, Debug)]
pub(super) struct Motion {
    along: [Spring; LISTS],
    /// How far the shown list is below its place, in lists.
    lift: Spring,
    drag: Option<Drag>,
    /// The row settles after a throw, and the selection is the game it passes.
    thrown: bool,
    /// The time the springs have advanced to, while they move.
    advanced: Option<Instant>,
    effects: MotionEffects,
}
impl Default for Motion {
    fn default() -> Self {
        Self {
            along: [Spring::at(0.); LISTS],
            lift: Spring::at(0.),
            drag: None,
            thrown: false,
            advanced: None,
            effects: MotionEffects::default(),
        }
    }
}
impl Motion {
    pub(super) fn set_effects(&mut self, effects: MotionEffects) {
        self.effects = effects;
    }
    pub(super) fn position(&self, list: List) -> f32 {
        self.along[list as usize].value
    }
    pub(super) fn lift(&self) -> f32 {
        self.lift.value
    }
    /// The selection is the game nearest the row's position.
    pub(super) fn leads_selection(&self) -> bool {
        self.thrown || matches!(&self.drag, Some(drag) if drag.axis == Some(Axis::Along))
    }
    pub(super) fn moving(&self) -> bool {
        self.lift.moving() || self.along.iter().any(Spring::moving)
    }

    /// Moves `list` to the game at `index`.
    pub(super) fn select(&mut self, list: List, index: usize, now: Instant) {
        self.advance(now);
        self.thrown = false;
        let spring = &mut self.along[list as usize];
        spring.target = index as f32;
        spring.rate = KEY_RATE;
    }
    /// The games before the selected one of `list` changed by `games`: the row moves with it.
    pub(super) fn shift(&mut self, list: List, games: isize) {
        let games = games as f32;
        let spring = &mut self.along[list as usize];
        spring.value += games;
        spring.target += games;
        if let Some(drag) = &mut self.drag {
            drag.from += games;
        }
    }
    /// Keeps the position of `list` within its `games`.
    pub(super) fn clamp(&mut self, list: List, games: usize) {
        let spring = &mut self.along[list as usize];
        let end = games.saturating_sub(1) as f32;
        if spring.target > end {
            *spring = Spring::at(end);
        }
    }
    /// Another list took the shown one's place: it comes from `lists` lists below.
    pub(super) fn switch_list(&mut self, lists: isize, now: Instant) {
        self.advance(now);
        self.thrown = false;
        self.lift.value += lists as f32;
        self.lift.target = 0.;
        self.lift.rate = LIFT_RATE;
    }

    /// Moves the springs to `now`.
    pub(super) fn advance(&mut self, now: Instant) {
        if self.moving()
            && let Some(advanced) = self.advanced
        {
            let seconds = now.saturating_duration_since(advanced).as_secs_f32();
            for spring in self.along.iter_mut().chain([&mut self.lift]) {
                match self.effects {
                    MotionEffects::Reduced => *spring = Spring::at(spring.target),
                    MotionEffects::Full if spring.moving() => spring.advance(seconds),
                    MotionEffects::Full => {}
                }
            }
        }
        self.advanced = Some(now);
        self.thrown &= self.along.iter().any(Spring::moving);
    }

    /// The pointer went down on the row of `list`, which stops it. Whether it was moving.
    pub(super) fn press(&mut self, list: List, now: Instant) -> bool {
        self.advance(now);
        let spring = &mut self.along[list as usize];
        let caught = self.thrown && spring.moving();
        if caught {
            spring.stop();
        }
        self.drag = Some(Drag {
            caught,
            from: spring.value,
            axis: None,
            moved: [0.; 2],
            trail: VecDeque::new(),
        });
        caught
    }
    /// The held pointer moved by `delta` dp over the row of `list`, which has `games` games.
    pub(super) fn drag(&mut self, list: List, games: usize, delta: [f32; 2], now: Instant) {
        let Some(drag) = &mut self.drag else {
            return;
        };
        let Some(axis) = drag.axis else {
            let along = delta[0].abs() >= delta[1].abs() && games > 0;
            drag.axis = Some(if along { Axis::Along } else { Axis::Across });
            drag.trail.push_back((now, [0.; 2]));
            return;
        };
        drag.moved[0] += delta[0];
        drag.moved[1] += delta[1];
        drag.trail.push_back((now, drag.moved));
        while drag.trail.len() > 2 && now.saturating_duration_since(drag.trail[0].0) > SPEED_WINDOW
        {
            drag.trail.pop_front();
        }
        match axis {
            Axis::Along => {
                let end = games.saturating_sub(1) as f32;
                let position = drag.from - drag.moved[0] / STEP;
                let inside = position.clamp(0., end);
                self.along[list as usize] =
                    Spring::at(inside + (position - inside) * END_RESISTANCE);
            }
            Axis::Across => {
                self.lift = Spring::at((drag.moved[1] / LIST_DISTANCE).clamp(-1., 1.));
            }
        }
    }
    /// The pointer went up, or the drag was cancelled: the row settles on a game, or on
    /// another list.
    pub(super) fn release(
        &mut self,
        list: List,
        games: usize,
        cancelled: bool,
        now: Instant,
    ) -> Released {
        let Some(drag) = self.drag.take() else {
            return Released::Nothing;
        };
        // A tap leaves a row that keys move on its way.
        if drag.axis.is_none() && !drag.caught {
            return Released::Nothing;
        }
        self.advanced = Some(now);
        let speed = if cancelled { [0.; 2] } else { drag.speed(now) };
        if drag.axis == Some(Axis::Across) {
            self.lift.target = 0.;
            self.lift.rate = LIFT_RATE;
            self.lift.speed = speed[1] / LIST_DISTANCE;
            let same_way = speed[1] * self.lift.value >= 0.;
            let switches = !cancelled
                && same_way
                && (self.lift.value.abs() > SWITCH_DISTANCE || speed[1].abs() > SWITCH_SPEED);
            return match (switches, self.lift.value > 0.) {
                (false, _) => Released::Nothing,
                (true, true) => Released::PreviousList,
                (true, false) => Released::NextList,
            };
        }
        let spring = &mut self.along[list as usize];
        let speed = -speed[0] / STEP;
        let mut target = (spring.value + speed * THROW_TIME).round();
        let moved = spring.value - drag.from;
        if target == drag.from.round()
            && speed.abs() > THROW_SPEED
            && moved * speed > 0.
            && moved.abs() > THROW_DISTANCE
        {
            target += speed.signum();
        }
        spring.speed = speed;
        spring.target = target.clamp(0., games.saturating_sub(1) as f32);
        spring.rate = (THROW_RATES.end()
            - (spring.target - spring.value).abs() * THROW_RATE_PER_GAME)
            .clamp(*THROW_RATES.start(), *THROW_RATES.end());
        self.thrown = spring.moving();
        Released::Nothing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throws_and_drags_past_the_end_settle_on_a_game() {
        let start = Instant::now();
        let at = |milliseconds| start + Duration::from_millis(milliseconds);
        let mut motion = Motion::default();
        motion.press(List::Recent, start);
        for frame in 1..=6 {
            motion.drag(List::Recent, 20, [-60., 2.], at(frame * 16));
        }
        assert_eq!(
            motion.release(List::Recent, 20, false, at(100)),
            Released::Nothing
        );
        assert!(motion.leads_selection());
        motion.advance(at(200));
        assert!(motion.moving(), "a throw carries on after the release");
        for step in 1..200 {
            motion.advance(at(200 + step * 16));
        }
        let landed = motion.position(List::Recent);
        assert!(!motion.moving());
        assert_eq!(landed, landed.round());
        assert!((3. ..=8.).contains(&landed), "{landed}");

        let mut motion = Motion::default();
        motion.press(List::Recent, at(9_000));
        motion.drag(List::Recent, 20, [20., 0.], at(9_010));
        motion.drag(List::Recent, 20, [212., 0.], at(9_020));
        assert_eq!(motion.position(List::Recent), -END_RESISTANCE);
        motion.release(List::Recent, 20, true, at(9_030));
        for step in 0..200 {
            motion.advance(at(9_030 + step * 16));
        }
        assert_eq!(motion.position(List::Recent), 0.);
    }

    #[test]
    fn a_tap_leaves_a_row_that_keys_move_on_its_way() {
        let start = Instant::now();
        let at = |milliseconds| start + Duration::from_millis(milliseconds);
        let mut motion = Motion::default();
        motion.advance(start);
        motion.select(List::Recent, 9, start);
        motion.press(List::Recent, at(60));
        motion.release(List::Recent, 20, false, at(100));
        assert!(!motion.leads_selection());
        for step in 0..200 {
            motion.advance(at(100 + step * 16));
        }
        assert_eq!(motion.position(List::Recent), 9.);
    }

    #[test]
    fn long_or_fast_vertical_drags_switch_the_list() {
        let start = Instant::now();
        let at = |milliseconds| start + Duration::from_millis(milliseconds);
        // The steps of the drag, in dp, a frame apart, and the wait before the release.
        let released = |steps: &[f32], wait| {
            let mut motion = Motion::default();
            motion.press(List::Recent, start);
            motion.drag(List::Recent, 3, [0., 12.], start);
            for (frame, step) in (1..).zip(steps) {
                motion.drag(List::Recent, 3, [0., *step], at(frame * 16));
            }
            motion.release(List::Recent, 3, false, at(steps.len() as u64 * 16 + wait))
        };
        assert_eq!(released(&[30.; 3], 200), Released::PreviousList);
        assert_eq!(released(&[-30.; 3], 200), Released::NextList);
        assert_eq!(released(&[10.; 3], 200), Released::Nothing);
        assert_eq!(released(&[-10.; 3], 0), Released::NextList, "a flick");
        assert_eq!(
            released(&[100., -10., -10., -10., -10., -10., -10.], 0),
            Released::Nothing,
            "a drag back"
        );
    }
}
