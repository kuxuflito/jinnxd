//! The disconnect notice: players whose controller left the running game,
//! shown over it without pausing it.
use std::{
    fmt::Write,
    time::{Duration, Instant},
};

/// How long the notice stays after the last disconnect.
const SHOWN_FOR: Duration = Duration::from_millis(3000);

pub(in crate::ui) struct DisconnectNotice {
    /// Player numbers in the order they disconnected, each once.
    players: Vec<u32>,
    until: Instant,
}
impl DisconnectNotice {
    /// `player` disconnected at `now`; a notice still showing takes it in.
    pub(in crate::ui) fn disconnected(notice: &mut Option<Self>, player: u32, now: Instant) {
        let mut players = notice
            .take()
            .filter(|notice| notice.until > now)
            .map_or_else(Vec::new, |notice| notice.players);
        players.retain(|&shown| shown != player);
        players.push(player);
        *notice = Some(Self {
            players,
            until: now + SHOWN_FOR,
        });
    }
    pub(in crate::ui) fn expired(&self, now: Instant) -> bool {
        self.until <= now
    }
    /// A strip with no control, so it takes no focus and the game keeps its input.
    pub(in crate::ui) fn write(&self, out: &mut String) {
        out.push_str("<div class=\"controller-notice\">");
        match self.players.as_slice() {
            [player] => write!(out, "Player {player} disconnected."),
            [first @ .., last] => {
                out.push_str("Players ");
                for (index, player) in first.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    write!(out, "{player}").expect("String formatting");
                }
                write!(out, " and {last} disconnected.")
            }
            [] => Ok(()),
        }
        .expect("String formatting");
        out.push_str("</div>");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_later_disconnect_joins_the_notice_and_extends_it() {
        let start = Instant::now();
        let mut notice = None;
        DisconnectNotice::disconnected(&mut notice, 2, start);
        let second = start + Duration::from_secs(1);
        DisconnectNotice::disconnected(&mut notice, 3, second);
        let shown = notice.as_ref().unwrap();
        assert_eq!(shown.players, [2, 3]);
        assert!(!shown.expired(start + SHOWN_FOR));
        assert!(shown.expired(second + SHOWN_FOR));
        // After it has gone, a disconnect starts a notice of its own.
        DisconnectNotice::disconnected(&mut notice, 4, second + SHOWN_FOR);
        assert_eq!(notice.unwrap().players, [4]);
    }
}
