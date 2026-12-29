//! Tells physical pads that could stand behind the same virtual gamepad apart
//! by when they show new input.
//!
//! Steam's information about a virtual gamepad names a vendor and product for
//! the pad it stands for but not which pad, and Steam may remap, reshape or
//! mute what the virtual gamepad reports. What a physical pad and its virtual
//! gamepad share is when they show new input: Steam forwards a press within a
//! few milliseconds.
//!
//! An episode starts at the first new input of any candidate and lasts
//! `EPISODE`. It is evidence only when exactly one physical pad and exactly
//! one virtual gamepad showed new input in it. Two players pressing at once
//! gives none, and so does a press Steam does not forward while its menu is
//! open. A single episode can still mislead: a virtual gamepad's input whose
//! physical press fell just before the episode, together with another
//! player's press that Steam muted. A pairing therefore forms only when
//! `AGREEING_EPISODES` episodes name it, and an episode that names either
//! side with another device discards the evidence it contradicts.
use sdl3::joystick::JoystickId;
use std::time::{Duration, Instant};

/// How long after an episode's first new input other new input counts toward
/// it: longer than Steam takes to forward a press, shorter than the gap
/// between one player's presses.
const EPISODE: Duration = Duration::from_millis(100);
/// Separate episodes that must agree before a physical pad and a virtual
/// gamepad pair.
const AGREEING_EPISODES: u8 = 2;

/// Which side of a pairing showed new input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    PhysicalPad,
    VirtualGamepad,
}

/// The evidence about the candidates that could belong together.
#[derive(Default)]
pub(super) struct ActivityMatch {
    episode: Option<Episode>,
    evidence: Vec<Evidence>,
}
struct Episode {
    start: Instant,
    physical_pad: Seen,
    virtual_gamepad: Seen,
}
/// The devices of one side that showed new input in an episode.
#[derive(Clone, Copy)]
enum Seen {
    Nothing,
    One(JoystickId),
    Several,
}
/// Episodes that named this physical pad with this virtual gamepad.
struct Evidence {
    physical_pad: JoystickId,
    virtual_gamepad: JoystickId,
    episodes: u8,
}

impl ActivityMatch {
    /// Records that a candidate showed new input at `now`.
    pub(super) fn input(&mut self, now: Instant, side: Side, instance: JoystickId) {
        let episode = self.episode.get_or_insert(Episode {
            start: now,
            physical_pad: Seen::Nothing,
            virtual_gamepad: Seen::Nothing,
        });
        let seen = match side {
            Side::PhysicalPad => &mut episode.physical_pad,
            Side::VirtualGamepad => &mut episode.virtual_gamepad,
        };
        *seen = match *seen {
            Seen::Nothing => Seen::One(instance),
            Seen::One(earlier) if earlier == instance => Seen::One(earlier),
            Seen::One(_) | Seen::Several => Seen::Several,
        };
    }
    /// Ends the episode once it has lasted `EPISODE`. Returns the physical
    /// pad and virtual gamepad it identifies as one controller, if any.
    pub(super) fn close(&mut self, now: Instant) -> Option<(JoystickId, JoystickId)> {
        let episode = self
            .episode
            .take_if(|episode| now.duration_since(episode.start) >= EPISODE)?;
        let (Seen::One(physical_pad), Seen::One(virtual_gamepad)) =
            (episode.physical_pad, episode.virtual_gamepad)
        else {
            return None;
        };
        self.agree(physical_pad, virtual_gamepad)
    }
    /// Counts an episode naming the two, discarding the evidence that names
    /// either with another device.
    fn agree(
        &mut self,
        physical_pad: JoystickId,
        virtual_gamepad: JoystickId,
    ) -> Option<(JoystickId, JoystickId)> {
        self.evidence.retain(|evidence| {
            (evidence.physical_pad == physical_pad) == (evidence.virtual_gamepad == virtual_gamepad)
        });
        let Some(index) = self
            .evidence
            .iter()
            .position(|evidence| evidence.physical_pad == physical_pad)
        else {
            self.evidence.push(Evidence {
                physical_pad,
                virtual_gamepad,
                episodes: 1,
            });
            return None;
        };
        self.evidence[index].episodes += 1;
        if self.evidence[index].episodes < AGREEING_EPISODES {
            return None;
        }
        self.evidence.swap_remove(index);
        Some((physical_pad, virtual_gamepad))
    }
    /// Keeps only the evidence about devices that are still candidates, and
    /// drops the episode in progress.
    pub(super) fn retain(&mut self, candidate: impl Fn(JoystickId) -> bool) {
        self.episode = None;
        self.evidence.retain(|evidence| {
            candidate(evidence.physical_pad) && candidate(evidence.virtual_gamepad)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: JoystickId = JoystickId::new(1);
    const B: JoystickId = JoystickId::new(2);
    const VIRTUAL_A: JoystickId = JoystickId::new(3);
    const VIRTUAL_B: JoystickId = JoystickId::new(4);

    /// Feeds one episode's inputs, a few milliseconds apart, and closes it.
    fn episode(
        matching: &mut ActivityMatch,
        start: &mut Instant,
        inputs: &[(Side, JoystickId)],
    ) -> Option<(JoystickId, JoystickId)> {
        for (offset, &(side, instance)) in inputs.iter().enumerate() {
            matching.input(
                *start + Duration::from_millis(offset as u64 * 5),
                side,
                instance,
            );
        }
        *start += Duration::from_secs(1);
        matching.close(*start)
    }

    #[test]
    fn pairs_after_agreeing_episodes_and_ignores_unclear_ones() {
        use Side::*;
        let mut matching = ActivityMatch::default();
        let mut now = Instant::now();
        // Both players press at once.
        let both = [
            (PhysicalPad, A),
            (PhysicalPad, B),
            (VirtualGamepad, VIRTUAL_B),
            (VirtualGamepad, VIRTUAL_A),
        ];
        assert_eq!(episode(&mut matching, &mut now, &both), None);
        // Steam's menu mutes A's virtual gamepad.
        assert_eq!(episode(&mut matching, &mut now, &[(PhysicalPad, A)]), None);
        assert_eq!(
            episode(
                &mut matching,
                &mut now,
                &[(PhysicalPad, A), (VirtualGamepad, VIRTUAL_A)]
            ),
            None
        );
        assert_eq!(episode(&mut matching, &mut now, &both), None);
        assert_eq!(
            episode(
                &mut matching,
                &mut now,
                &[(VirtualGamepad, VIRTUAL_A), (PhysicalPad, A)]
            ),
            Some((A, VIRTUAL_A))
        );
    }

    #[test]
    fn a_contradicting_episode_discards_the_evidence() {
        use Side::*;
        let mut matching = ActivityMatch::default();
        let mut now = Instant::now();
        let crossed = [(PhysicalPad, A), (VirtualGamepad, VIRTUAL_B)];
        let straight = [(PhysicalPad, A), (VirtualGamepad, VIRTUAL_A)];
        assert_eq!(episode(&mut matching, &mut now, &crossed), None);
        assert_eq!(episode(&mut matching, &mut now, &straight), None);
        assert_eq!(episode(&mut matching, &mut now, &crossed), None);
        assert_eq!(episode(&mut matching, &mut now, &straight), None);
        assert_eq!(
            episode(&mut matching, &mut now, &straight),
            Some((A, VIRTUAL_A))
        );
    }
}
