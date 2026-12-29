//! Date and time parts edited by the clock screen.
use crate::frontend::services::ClockParts;

/// The parts' row names, in row order.
pub(super) const PART_NAMES: [&str; 6] = ["Year", "Month", "Day", "Hour", "Minute", "Second"];
const YEAR: usize = 0;
const MONTH: usize = 1;
const DAY: usize = 2;
const HOUR: usize = 3;

pub(super) struct ClockEditor {
    parts: [u32; 6],
    /// The stored date and time, and whether it could be read.
    original: ClockParts,
    valid: bool,
}
impl ClockEditor {
    pub(super) fn new(original: ClockParts, valid: bool) -> Self {
        Self {
            parts: original.0,
            original,
            valid,
        }
    }
    pub(super) fn part(&self, part: usize) -> u32 {
        self.parts[part]
    }
    /// The smallest and largest value of `part`; the day's follow the month.
    pub(super) fn bounds(&self, part: usize) -> (u32, u32) {
        match part {
            YEAR => (1, 9999),
            MONTH => (1, 12),
            DAY => (1, days_in_month(self.parts[YEAR], self.parts[MONTH])),
            HOUR => (0, 23),
            _ => (0, 59),
        }
    }
    /// Steps `part` by `delta`, held within its bounds.
    pub(super) fn adjust(&mut self, part: usize, delta: i64) {
        let (minimum, maximum) = self.bounds(part);
        let value = (i64::from(self.parts[part]) + delta).clamp(minimum.into(), maximum.into());
        self.set(part, value as u32);
    }
    /// Sets `part`; a year or month change clamps the day to the month's length.
    pub(super) fn set(&mut self, part: usize, value: u32) {
        self.parts[part] = value;
        if part < DAY {
            let (_, last) = self.bounds(DAY);
            self.parts[DAY] = self.parts[DAY].min(last);
        }
    }
    /// The stored, readable date and time, unchanged.
    pub(super) fn unchanged(&self) -> bool {
        self.valid && self.parts == self.original.0
    }
    pub(super) fn parts(&self) -> ClockParts {
        ClockParts(self.parts)
    }
}

/// Days in `month` of `year` in the proleptic Gregorian calendar.
fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn month_and_year_changes_clamp_day_and_keep_parts_in_range() {
        let mut clock = ClockEditor::new(ClockParts([2024, 1, 31, 23, 59, 59]), true);
        clock.adjust(MONTH, 1);
        assert_eq!(clock.parts().0, [2024, 2, 29, 23, 59, 59]);
        clock.adjust(YEAR, 1);
        assert_eq!(clock.part(DAY), 28, "2025 is not a leap year");
        clock.adjust(HOUR, 1);
        clock.adjust(MONTH, -12);
        assert_eq!(clock.parts().0[..4], [2025, 1, 28, 23]);
        assert!(!clock.unchanged());
    }
}
