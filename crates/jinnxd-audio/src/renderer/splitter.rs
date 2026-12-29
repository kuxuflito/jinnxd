//! Splitters: guest-linked destination lists that route a voice or sub mix
//! into several mixes with their own volumes.
use super::biquad::BiquadFilter;
use super::command::{Command, FilterMix, MIX_BUFFER_MAX};
use super::mix::UNUSED_MIX;
use super::state::{Input, word};
use super::storage::allocate;
use super::{RenderFault, RendererConfiguration};

const HEADER_MAGIC: u32 = u32::from_le_bytes(*b"SNDH");
const STATE_MAGIC: u32 = u32::from_le_bytes(*b"SNDI");
const DESTINATION_MAGIC: u32 = u32::from_le_bytes(*b"SNDD");
/// The unused splitter id, compared with destination mix ids as a signed value.
const UNUSED_SPLITTER_MIX: i32 = -1;

/// One biquad filter of a REV12+ destination.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BiquadParameter {
    /// The guest byte as stored; any nonzero value enables the filter.
    pub enable: u8,
    pub filter: BiquadFilter,
}

#[derive(Clone, Debug)]
pub(super) struct Destination {
    pub mix_id: i32,
    pub volumes: [f32; MIX_BUFFER_MAX],
    pub previous: [f32; MIX_BUFFER_MAX],
    next: Option<u32>,
    used: bool,
    needs_update: bool,
    /// The two biquad filters of a REV12+ destination.
    filters: [BiquadParameter; 2],
    /// Enable bytes as of the last generated filter command; never reset by
    /// updates. Only the first decides whether a command clears its states.
    previous_filter_enabled: [u8; 2],
}
impl Default for Destination {
    fn default() -> Self {
        Self {
            mix_id: UNUSED_MIX,
            volumes: [0.0; MIX_BUFFER_MAX],
            previous: [0.0; MIX_BUFFER_MAX],
            next: None,
            used: false,
            needs_update: false,
            filters: [BiquadParameter::default(); 2],
            previous_filter_enabled: [0; 2],
        }
    }
}
impl Destination {
    fn configured(&self) -> bool {
        self.used && self.mix_id != UNUSED_MIX
    }

    /// The destination mix of a used destination, or `None` when it routes to
    /// no mix: an id of -1 or at or past the mix count.
    /// Negative ids other than -1 pass and fault at the mix lookup.
    pub fn routed_mix(&self, mix_count: usize) -> Option<i32> {
        (self.configured()
            && i64::from(self.mix_id) < mix_count as i64
            && self.mix_id != UNUSED_SPLITTER_MIX)
            .then_some(self.mix_id)
    }

    /// Whether either filter is enabled. Destinations before REV12 carry no
    /// filters, so theirs stay disabled.
    pub fn filter_enabled(&self) -> bool {
        self.filters[0].enable != 0 || self.filters[1].enable != 0
    }

    /// The filter-and-mix command of one buffer of a destination with an
    /// enabled filter, recording the enable history.
    ///
    /// Both filters run as one multi-tap command, otherwise the first enabled
    /// one runs alone. Every command clears its states when the first
    /// filter's recorded byte is zero, so a destination using only its second
    /// filter clears them on every command; the second filter runs on the
    /// first filter's states.
    pub fn filter_command(&mut self, mix: FilterMix) -> Command {
        let [first, second] = self.filters;
        let reset = self.previous_filter_enabled[0] == 0;
        if first.enable != 0 && second.enable != 0 {
            self.previous_filter_enabled = [first.enable, second.enable];
            Command::MultiTapBiquadFilterAndMix {
                mix,
                filters: [first.filter, second.filter],
                reset: [reset; 2],
            }
        } else if first.enable != 0 {
            self.previous_filter_enabled[0] = first.enable;
            Command::BiquadFilterAndMix {
                mix,
                filter: first.filter,
                reset,
            }
        } else {
            self.previous_filter_enabled[1] = second.enable;
            Command::BiquadFilterAndMix {
                mix,
                filter: second.filter,
                reset,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Splitter {
    /// Kept stale when an update supplies no destinations.
    destination_count: i32,
    new_connection: bool,
    head: Option<u32>,
}
impl Splitter {
    /// Set by this update's parameter for the splitter; mixes routed through
    /// it rebuild their connections.
    pub fn new_connection(&self) -> bool {
        self.new_connection
    }
}

/// Splitter states and the destination pool their lists link through. Lists
/// share pool entries, so updating one splitter can relink another's tail.
#[derive(Debug, Default)]
pub(super) struct Splitters {
    states: Vec<Splitter>,
    destinations: Vec<Destination>,
    /// REV12+: destinations carry biquad filters.
    filters: bool,
    /// REV15+: filter coefficients are floats instead of Q14.
    float_filters: bool,
    /// REV5+: the guest destination count is trusted.
    bug_fixed: bool,
    /// REV13+: previous volumes reset on request instead of on first use.
    previous_reset: bool,
}

impl Splitters {
    pub fn new(config: RendererConfiguration) -> Result<Self, RenderFault> {
        if !config.supports_revision(2)
            || config.splitter_count == 0
            || config.splitter_destination_count == 0
        {
            return Ok(Self::default());
        }
        Ok(Self {
            states: allocate(config.splitter_count as usize, Splitter::default())?,
            destinations: allocate(
                config.splitter_destination_count as usize,
                Destination::default(),
            )?,
            filters: config.supports_revision(12),
            float_filters: config.supports_revision(15),
            bug_fixed: config.supports_revision(5),
            previous_reset: config.supports_revision(13),
        })
    }

    /// Whether splitters are configured; otherwise their update section is skipped.
    pub fn used(&self) -> bool {
        !self.states.is_empty() && !self.destinations.is_empty()
    }

    pub fn state(&self, id: i32) -> Result<&Splitter, RenderFault> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.states.get(index))
            .ok_or(RenderFault::IndexRange("splitter"))
    }

    fn destination_index(&self, id: i32) -> Result<u32, RenderFault> {
        usize::try_from(id)
            .ok()
            .filter(|index| *index < self.destinations.len())
            .map(|index| index as u32)
            .ok_or(RenderFault::IndexRange("splitter destination"))
    }

    pub fn destination(&self, index: u32) -> &Destination {
        &self.destinations[index as usize]
    }

    pub fn destination_mut(&mut self, index: u32) -> &mut Destination {
        &mut self.destinations[index as usize]
    }

    /// Destinations whose filter states the DSP state holds: all of them
    /// from REV12, none before.
    pub fn filter_destinations(&self) -> usize {
        if self.filters {
            self.destinations.len()
        } else {
            0
        }
    }

    pub fn mark_for_update(&mut self, index: u32) {
        self.destinations[index as usize].needs_update = true;
    }

    /// Reads the splitter section. Returns false for an invalid header magic,
    /// which the Update reports as invalid. Parameters are read past the
    /// declared section size; the caller then seeks to its end.
    pub fn update(&mut self, input: &mut Input<'_>) -> Result<bool, RenderFault> {
        if !self.used() {
            return Ok(true);
        }
        let header = input.take::<32>()?;
        if word(&header, 0) != HEADER_MAGIC {
            return Ok(false);
        }
        for state in &mut self.states {
            state.new_connection = false;
        }
        for _ in 0..word(&header, 4) {
            let parameter = input.take::<16>()?;
            if word(&parameter, 0) != STATE_MAGIC {
                input.set_position(input.position - 16)?;
                break;
            }
            let id = word(&parameter, 4) as i32;
            if usize::try_from(id).is_ok_and(|index| index < self.states.len()) {
                self.update_state(id as usize, word(&parameter, 12) as i32, input)?;
            }
            // Twelve unused bytes follow the destination ids. An out-of-range
            // id skips only these, so its ids are read as the next parameter.
            input.advance(12)?;
        }
        let size = match (self.filters, self.float_filters) {
            (false, _) => 112,
            (true, false) => 144,
            (true, true) => 168,
        };
        for _ in 0..word(&header, 8) {
            let mut parameter = [0; 168];
            input.read(&mut parameter[..size])?;
            if word(&parameter, 0) != DESTINATION_MAGIC {
                input.set_position(input.position - size)?;
                break;
            }
            let id = word(&parameter, 4) as i32;
            if let Ok(index) = self.destination_index(id) {
                self.update_destination(index, &parameter[..size]);
            }
        }
        // The reader aligns to 16 bytes of the whole input before the caller
        // seeks; past the input end this faults.
        let aligned = input
            .position
            .checked_next_multiple_of(16)
            .ok_or(RenderFault::InputRange)?;
        input.set_position(aligned)?;
        Ok(true)
    }

    fn update_state(
        &mut self,
        index: usize,
        requested: i32,
        input: &mut Input<'_>,
    ) -> Result<(), RenderFault> {
        self.clear_links(index);
        let count = if self.bug_fixed {
            requested
        } else {
            // Before REV5 the count is capped at the pool's even share per splitter.
            ((self.destinations.len() / self.states.len()) as i32).min(requested)
        };
        if count > 0 {
            let mut previous = self.destination_index(word(&input.take::<4>()?, 0) as i32)?;
            self.states[index].head = Some(previous);
            self.states[index].destination_count = count;
            for _ in 1..count {
                let next = self.destination_index(word(&input.take::<4>()?, 0) as i32)?;
                self.destinations[previous as usize].next = Some(next);
                previous = next;
            }
        }
        if count < requested {
            // The skip size is a wrapping 32-bit product; a negative size faults.
            let skipped = requested.wrapping_sub(count).wrapping_mul(4);
            let skipped = usize::try_from(skipped).map_err(|_| RenderFault::InputRange)?;
            input.advance(skipped)?;
        }
        self.states[index].new_connection = true;
        Ok(())
    }

    /// Unlinks every destination reachable from the splitter. Each visited
    /// destination loses its link first, so a linked cycle ends the walk.
    fn clear_links(&mut self, index: usize) {
        let mut current = self.states[index].head.take();
        while let Some(destination) = current {
            current = self.destinations[destination as usize].next.take();
        }
    }

    fn update_destination(&mut self, index: u32, parameter: &[u8]) {
        let previous_reset = self.previous_reset;
        let filters = self.filters;
        let float_filters = self.float_filters;
        let destination = &mut self.destinations[index as usize];
        destination.mix_id = word(parameter, 104) as i32;
        destination.volumes = std::array::from_fn(|i| f32::from_bits(word(parameter, 8 + i * 4)));
        // The used and reset bytes follow the destination mix id and filters.
        let flags = match parameter.len() {
            112 => 108,
            size => size - 12,
        };
        if filters {
            destination.filters = std::array::from_fn(|i| {
                if float_filters {
                    // Enable byte, three padding bytes, then five floats.
                    let filter = &parameter[108 + i * 24..];
                    BiquadParameter {
                        enable: filter[0],
                        filter: BiquadFilter::from_float(&filter[4..24]),
                    }
                } else {
                    // Enable byte, one padding byte, then five Q14 shorts.
                    let filter = &parameter[108 + i * 12..];
                    BiquadParameter {
                        enable: filter[0],
                        filter: BiquadFilter::from_fixed(&filter[2..12]),
                    }
                }
            });
        }
        let used = parameter[flags] != 0;
        let reset = if previous_reset {
            parameter[flags + 1] != 0
        } else {
            !destination.used && used
        };
        if reset {
            destination.previous = destination.volumes;
            destination.needs_update = false;
        }
        destination.used = used;
    }

    /// Length of a splitter's list, bounded by the pool size; zero for an
    /// invalid id, which faults at generation.
    pub fn list_length(&self, splitter: i32) -> usize {
        let Ok(state) = self.state(splitter) else {
            return 0;
        };
        let mut current = state.head;
        let mut length = 0;
        while let Some(index) = current {
            if length == self.destinations.len() {
                break;
            }
            length += 1;
            current = self.destination(index).next;
        }
        length
    }

    /// Commands a voice routed through a splitter's list generates at most:
    /// every channel prepares depop over the whole list (at most six
    /// channels, so 6n for n elements), and each element belongs to one
    /// channel and adds up to six ramps or one grouped ramp, or one
    /// filter-and-mix command per buffer of its mix when it filters, at most
    /// 24 as a 25th buffer faults. Bounded by the pool size; zero for an
    /// invalid id, which faults at generation.
    pub fn voice_commands(&self, splitter: i32) -> usize {
        let Ok(state) = self.state(splitter) else {
            return 0;
        };
        let mut current = state.head;
        let mut commands = 0usize;
        for _ in 0..self.destinations.len() {
            let Some(index) = current else {
                break;
            };
            let destination = self.destination(index);
            commands += 6 + if destination.filter_enabled() {
                MIX_BUFFER_MAX
            } else {
                6
            };
            current = destination.next;
        }
        commands
    }

    /// Walks a splitter's list from element `start` in steps of `stride`.
    pub fn walk(&self, splitter: i32, start: usize, stride: usize) -> Result<Walk, RenderFault> {
        Ok(Walk {
            current: self.state(splitter)?.head,
            skip: start,
            stride,
            steps: 0,
        })
    }

    /// The destinations connected in the mix graph: up to the stored count,
    /// which stays stale when a later update supplies none.
    pub fn connected(&self, splitter: i32) -> Result<impl Iterator<Item = i32> + '_, RenderFault> {
        let state = self.state(splitter)?;
        let mut current = state.head;
        let count = usize::try_from(state.destination_count).unwrap_or(0);
        Ok((0..count).map_while(move |_| {
            let index = current?;
            let destination = self.destination(index);
            current = destination.next;
            Some(destination.mix_id)
        }))
    }

    /// Copies volumes into previous volumes for used destinations that routed
    /// this quantum. Runs after all voices and before the sub mixes.
    pub fn update_internal_state(&mut self) -> Result<(), RenderFault> {
        for splitter in 0..self.states.len() {
            let mut current = self.states[splitter].head;
            let mut steps = 0;
            while let Some(index) = current {
                steps += 1;
                if steps > self.destinations.len() {
                    return Err(RenderFault::DestinationCycle);
                }
                let destination = &mut self.destinations[index as usize];
                if destination.used && destination.needs_update {
                    destination.previous = destination.volumes;
                }
                destination.needs_update = false;
                current = destination.next;
            }
        }
        Ok(())
    }
}

/// Destination list traversal until a null link. A linked cycle faults, a
/// deliberate departure from walking it forever, which would stop the audio
/// thread.
pub(super) struct Walk {
    current: Option<u32>,
    skip: usize,
    stride: usize,
    steps: usize,
}
impl Walk {
    pub fn next(&mut self, splitters: &Splitters) -> Result<Option<u32>, RenderFault> {
        for _ in 0..std::mem::replace(&mut self.skip, self.stride - 1) {
            self.advance(splitters)?;
        }
        let current = self.current;
        self.advance(splitters)?;
        Ok(current)
    }

    fn advance(&mut self, splitters: &Splitters) -> Result<(), RenderFault> {
        let Some(index) = self.current else {
            return Ok(());
        };
        // An acyclic list has at most one link per pool entry.
        self.steps += 1;
        if self.steps > splitters.destinations.len() {
            return Err(RenderFault::DestinationCycle);
        }
        self.current = splitters.destination(index).next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitters(revision: u8) -> Splitters {
        let mut bytes = [0; RendererConfiguration::WIRE_SIZE];
        bytes[36] = 1;
        bytes[40] = 1;
        // The revision tag is "REV" followed by the revision added to b'0'.
        bytes[48..].copy_from_slice(&[b'R', b'E', b'V', b'0' + revision]);
        Splitters::new(RendererConfiguration::parse(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn destinations_keep_q14_and_float_filter_coefficients() {
        // REV12: two 12-byte filters of an enable byte, padding and Q14 shorts.
        let mut q14 = [0u8; 144];
        q14[108] = 1;
        for (k, value) in [8192i16, -16384, 4096, 16384, -8192].iter().enumerate() {
            q14[110 + k * 2..112 + k * 2].copy_from_slice(&value.to_le_bytes());
        }
        q14[120] = 2;
        let mut rev12 = splitters(12);
        rev12.update_destination(0, &q14);
        let [first, second] = rev12.destinations[0].filters;
        assert_eq!((first.enable, second.enable), (1, 2));
        assert_eq!(first.filter.numerator, [0.5, -1.0, 0.25]);
        assert_eq!(first.filter.denominator, [1.0, -0.5]);

        // REV15: two 24-byte filters of an enable byte, padding and floats.
        let mut float = [0u8; 168];
        float[132] = 1;
        for k in 0..5 {
            let value = 0.125f32 * (k + 1) as f32;
            float[136 + k * 4..140 + k * 4].copy_from_slice(&value.to_le_bytes());
        }
        let mut rev15 = splitters(15);
        rev15.update_destination(0, &float);
        let [first, second] = rev15.destinations[0].filters;
        assert_eq!((first.enable, second.enable), (0, 1));
        assert_eq!(second.filter.numerator, [0.125, 0.25, 0.375]);
        assert_eq!(second.filter.denominator, [0.5, 0.625]);
        assert_eq!(rev15.destinations[0].previous_filter_enabled, [0, 0]);
    }

    fn command_resets(command: Command) -> (&'static str, [bool; 2]) {
        match command {
            Command::BiquadFilterAndMix { reset, .. } => ("single", [reset, reset]),
            Command::MultiTapBiquadFilterAndMix { reset, .. } => ("multi-tap", reset),
            _ => unreachable!(),
        }
    }

    /// Only the first filter's recorded enable byte decides whether a command
    /// clears the states, so a destination using only its second filter
    /// clears them every time, and a filter enabled again keeps its states.
    #[test]
    fn enable_history_follows_the_first_filter() {
        let mix = FilterMix {
            input: 0,
            output: 1,
            destination: 0,
            from: 0.0,
            to: 1.0,
            last_sample: None,
            first: true,
        };
        let mut destination = Destination::default();
        destination.filters[1].enable = 1;
        for _ in 0..2 {
            assert_eq!(
                command_resets(destination.filter_command(mix)),
                ("single", [true; 2])
            );
        }
        destination.filters[0].enable = 1;
        assert_eq!(
            command_resets(destination.filter_command(mix)),
            ("multi-tap", [true; 2])
        );
        assert_eq!(
            command_resets(destination.filter_command(mix)),
            ("multi-tap", [false; 2])
        );
        destination.filters = [BiquadParameter::default(); 2];
        destination.filters[0].enable = 2;
        assert_eq!(
            command_resets(destination.filter_command(mix)),
            ("single", [false; 2])
        );
        assert_eq!(destination.previous_filter_enabled, [2, 1]);
    }
}
