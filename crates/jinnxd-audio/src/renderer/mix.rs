//! Sub mixes and the final mix: guest parameters, graph order and generated routing.
use super::command::{Command, FilterMix, MIX_BUFFER_MAX, depop_decay};
use super::command_buffer::CommandBuffer;
use super::effect::Effects;
use super::performance::{DetailType, EntryType};
use super::pool::MemoryPool;
use super::splitter::Splitters;
use super::state::word;
use super::storage::{allocate, reserve};
use super::{RenderFault, RendererConfiguration};

pub(super) const UNUSED_MIX: i32 = i32::MAX;
pub(super) const UNUSED_SPLITTER: u32 = u32::MAX;
pub(super) const PARAMETER_SIZE: usize = 2352;
const FINAL_MIX: i32 = 0;
const INVALID_DISTANCE: u32 = 0x8000_0000;
const VOLUME_COUNT: usize = MIX_BUFFER_MAX * MIX_BUFFER_MAX;

#[derive(Clone, Debug)]
pub(super) struct Mix {
    volume: f32,
    sample_rate: u32,
    pub buffer_count: u32,
    /// The guest byte, kept as stored: any change to it, even between two
    /// nonzero values, rebuilds the graph order.
    used: u8,
    id: i32,
    /// The guest node id of the mix's commands and performance entries.
    node: i32,
    pub buffer_offset: u32,
    distance: u32,
    destination: i32,
    destination_splitter: u32,
    volumes: [f32; VOLUME_COUNT],
}
impl Default for Mix {
    fn default() -> Self {
        Self {
            volume: 0.0,
            sample_rate: 0,
            buffer_count: 0,
            used: 0,
            id: UNUSED_MIX,
            node: 0,
            buffer_offset: 0,
            distance: INVALID_DISTANCE,
            destination: UNUSED_MIX,
            destination_splitter: UNUSED_SPLITTER,
            volumes: [0.0; VOLUME_COUNT],
        }
    }
}

impl Mix {
    fn has_destination(&self) -> bool {
        self.destination != UNUSED_MIX || self.destination_splitter != UNUSED_SPLITTER
    }

    fn update(
        &mut self,
        parameter: &[u8; PARAMETER_SIZE],
        edges: Option<&mut EdgeMatrix>,
        splitters: &Splitters,
    ) -> Result<bool, RenderFault> {
        self.volume = f32::from_bits(word(parameter, 0));
        self.sample_rate = word(parameter, 4);
        self.buffer_count = word(parameter, 8);
        self.used = parameter[12];
        self.id = word(parameter, 16) as i32;
        self.node = word(parameter, 24) as i32;
        for (i, volume) in self.volumes.iter_mut().enumerate() {
            *volume = f32::from_bits(word(parameter, 36 + i * 4));
        }
        let destination = word(parameter, 2340) as i32;
        let splitter = word(parameter, 2344);
        // Revisions with splitter support keep the connection matrix for graph sorting.
        let Some(edges) = edges else {
            let dirty = self.destination != destination;
            self.destination = destination;
            self.destination_splitter = UNUSED_SPLITTER;
            return Ok(dirty);
        };
        // A stored splitter id is looked up even when a destination mix
        // overrides it, so an invalid id faults on the following update.
        let new_connection = self.destination_splitter != UNUSED_SPLITTER
            && splitters
                .state(self.destination_splitter as i32)?
                .new_connection();
        if self.destination == destination
            && self.destination_splitter == splitter
            && !new_connection
        {
            return Ok(false);
        }
        edges.remove(self.id)?;
        if destination != UNUSED_MIX {
            edges.connect(self.id, destination)?;
        } else if splitter != UNUSED_SPLITTER {
            // Every linked destination connects, used or not.
            for mix in splitters.connected(splitter as i32)? {
                if mix != UNUSED_MIX {
                    edges.connect(self.id, mix)?;
                }
            }
        }
        self.destination = destination;
        self.destination_splitter = splitter;
        Ok(true)
    }
}

/// The bit matrix of mix connections, with signed index arithmetic.
#[derive(Debug)]
struct EdgeMatrix {
    bits: Vec<u8>,
    nodes: i32,
}
impl EdgeMatrix {
    fn set(&mut self, index: i32, value: bool) -> Result<(), RenderFault> {
        // Division truncates toward zero and the shift count is masked, so small
        // negative indices address byte 0 with an empty mask; this matches the
        // recorded runs.
        let byte = usize::try_from(index / 8).map_err(|_| RenderFault::IndexRange("edge"))?;
        let mask = 1i32.wrapping_shl((index % 8) as u32) as u8;
        let bits = self
            .bits
            .get_mut(byte)
            .ok_or(RenderFault::IndexRange("edge"))?;
        if value {
            *bits |= mask;
        } else {
            *bits &= !mask;
        }
        Ok(())
    }
    fn remove(&mut self, source: i32) -> Result<(), RenderFault> {
        for destination in 0..self.nodes {
            self.set(
                self.nodes.wrapping_mul(source).wrapping_add(destination),
                false,
            )?;
        }
        Ok(())
    }
    fn connect(&mut self, source: i32, destination: i32) -> Result<(), RenderFault> {
        self.set(
            self.nodes.wrapping_mul(source).wrapping_add(destination),
            true,
        )
    }
    fn connected(&self, source: usize, destination: usize) -> bool {
        let index = self.nodes as usize * source + destination;
        self.bits[index / 8] & (1 << (index % 8)) != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Visit {
    Unknown,
    Discovered,
    Finished,
}

/// Storage for the depth-first topological sort, reserved at configuration.
#[derive(Debug)]
struct ConnectionSort {
    visits: Vec<Visit>,
    /// A sort resets the visit states but not this stack, so entries left by a
    /// rejected sort are processed by the next sort and accumulate until a
    /// push past one entry per matrix bit faults; this matches the recorded
    /// runs.
    stack: Vec<usize>,
    stack_limit: usize,
    finished: Vec<usize>,
}

#[derive(Debug)]
pub(super) struct Mixes {
    mixes: Vec<Mix>,
    sorted: Vec<usize>,
    edges: Option<EdgeMatrix>,
    /// Per mix, effect indices by processing order, ended by -1. Each mix has
    /// one entry per configured effect.
    effect_order: Vec<i32>,
    effect_count: usize,
    connection_sort: Option<ConnectionSort>,
}
impl Mixes {
    pub fn new(config: RendererConfiguration, splitters: bool) -> Result<Self, RenderFault> {
        let count = config.sub_mix_count.wrapping_add(1) as usize;
        let mut mixes = allocate(count, Mix::default())?;
        mixes[0].id = FINAL_MIX;
        let mut sorted = allocate(count, 0)?;
        for (index, value) in sorted.iter_mut().enumerate() {
            *value = index;
        }
        let edges = if config.supports_revision(2) {
            let nodes = count as i32;
            let size = nodes.wrapping_mul(nodes).wrapping_add(63) & !63;
            Some(EdgeMatrix {
                bits: allocate(size as usize, 0)?,
                nodes,
            })
        } else {
            None
        };
        let effect_count = config.effect_count as usize;
        let connection_sort = if splitters {
            let stack = reserve(count.saturating_mul(count))?;
            let finished = reserve(count)?;
            Some(ConnectionSort {
                visits: allocate(count, Visit::Unknown)?,
                stack,
                stack_limit: count.saturating_mul(count),
                finished,
            })
        } else {
            None
        };
        Ok(Self {
            mixes,
            sorted,
            edges,
            effect_order: allocate(effect_count.saturating_mul(count), -1)?,
            effect_count,
            connection_sort,
        })
    }

    fn effect_order(&self, index: usize) -> &[i32] {
        &self.effect_order[index * self.effect_count..(index + 1) * self.effect_count]
    }

    /// Effect indices of every mix's effect order up to its first empty
    /// entry, for storage reservation. Generation reads no further. The final
    /// mix's order counts twice: generation skips sub mixes by their id field,
    /// so a final mix whose id field is not zero also runs as a sub mix.
    pub fn effect_entries(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(0)
            .chain(0..self.mixes.len())
            .flat_map(|index| {
                self.effect_order(index)
                    .iter()
                    .take_while(|&&effect| effect != -1)
                    .map(|&effect| effect as usize)
            })
    }

    /// Mix commands that used mixes routing into a destination mix generate
    /// beyond 576 each, for storage reservation.
    pub fn wide_routing(&self) -> usize {
        self.mixes
            .iter()
            .filter(|mix| mix.used != 0 && mix.destination != UNUSED_MIX)
            .filter_map(|mix| {
                let destination = self.get(mix.destination).ok()?;
                Some(
                    routing_commands(mix.buffer_count, destination.buffer_count)
                        .saturating_sub(VOLUME_COUNT),
                )
            })
            .fold(0, usize::saturating_add)
    }

    /// Splitters that used mixes route through, for storage reservation.
    pub fn splitter_routes(&self) -> impl Iterator<Item = i32> + '_ {
        self.mixes
            .iter()
            .filter(|mix| mix.used != 0 && mix.destination == UNUSED_MIX)
            .filter(|mix| mix.destination_splitter != UNUSED_SPLITTER)
            .map(|mix| mix.destination_splitter as i32)
    }

    pub fn len(&self) -> usize {
        self.mixes.len()
    }

    pub fn final_offset(&self) -> u32 {
        self.mixes[0].buffer_offset
    }

    pub fn get(&self, id: i32) -> Result<&Mix, RenderFault> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.mixes.get(index))
            .ok_or(RenderFault::IndexRange("mix"))
    }

    /// The look-ahead check of a mix parameter. A destination equal to the mix
    /// count passes it.
    pub fn parameter_valid(parameter: &[u8; PARAMETER_SIZE], mix_count: usize) -> bool {
        let destination = word(parameter, 2340) as i32;
        parameter[12] == 0
            || destination == UNUSED_MIX
            || i64::from(destination) <= mix_count as i64
            || word(parameter, 16) as i32 == FINAL_MIX
    }

    /// Applies one parameter and reports whether the graph order must be rebuilt.
    pub fn apply(
        &mut self,
        id: i32,
        parameter: &[u8; PARAMETER_SIZE],
        effects: &Effects,
        splitters: &Splitters,
    ) -> Result<bool, RenderFault> {
        let index = usize::try_from(id)
            .ok()
            .filter(|index| *index < self.mixes.len())
            .ok_or(RenderFault::IndexRange("mix"))?;
        let mix = &mut self.mixes[index];
        let mut dirty = false;
        if parameter[12] != mix.used {
            mix.used = parameter[12];
            dirty = true;
        }
        if mix.used != 0 {
            dirty |= mix.update(parameter, self.edges.as_mut(), splitters)?;
            self.order_effects(index, effects)?;
        }
        Ok(dirty)
    }

    /// Rebuilds a used mix's effect order from the effects' current mix ids
    /// and processing orders. Mixes that are not updated keep their effect order,
    /// even after their effects move to another mix.
    fn order_effects(&mut self, index: usize, effects: &Effects) -> Result<(), RenderFault> {
        let mix_id = self.mixes[index].id;
        let count = self.effect_count;
        let order = &mut self.effect_order[index * count..(index + 1) * count];
        order.fill(-1);
        for (effect, (effect_mix, processing_order)) in effects.targets().enumerate() {
            if effect_mix != mix_id {
                continue;
            }
            // Ordering stops at a processing order past the effect count; the
            // count itself indexes past the effect order and faults.
            if processing_order > count as u32 {
                break;
            }
            *order
                .get_mut(processing_order as usize)
                .ok_or(RenderFault::IndexRange("effect order"))? = effect as i32;
        }
        Ok(())
    }

    /// Orders mixes by decreasing distance from the final mix, then assigns
    /// buffer offsets in index order, including unused mixes.
    pub fn sort(&mut self) -> Result<(), RenderFault> {
        for mix in &mut self.mixes {
            mix.distance = INVALID_DISTANCE;
        }
        let count = self.mixes.len() as u32;
        for index in 0..self.mixes.len() {
            self.sorted[index] = index;
            if self.mixes[index].used == 0 {
                continue;
            }
            let mut id = self.mixes[index].id;
            let mut distance = INVALID_DISTANCE;
            if id != FINAL_MIX {
                // The walk starts from the mix's own id field, not its index. A
                // cycle ends with the mix count as its distance.
                distance = 0;
                while distance < count {
                    if id == UNUSED_MIX {
                        distance = INVALID_DISTANCE;
                        break;
                    }
                    let next = self.get(id)?;
                    if next.distance != INVALID_DISTANCE {
                        distance = next.distance.wrapping_add(1);
                        break;
                    }
                    id = next.destination;
                    if id == FINAL_MIX {
                        break;
                    }
                    distance += 1;
                }
                if distance > count {
                    distance = INVALID_DISTANCE;
                }
            }
            self.mixes[index].distance = distance;
        }
        let mixes = &self.mixes;
        super::index_sort::sort_indices(&mut self.sorted, |a, b| {
            mixes[b].distance.cmp(&mixes[a].distance)
        });
        let mut offset = 0u32;
        for mix in &mut self.mixes {
            mix.buffer_offset = offset;
            offset = offset.wrapping_add(mix.buffer_count);
        }
        Ok(())
    }

    /// The splitter-mode order: a depth-first topological sort of the
    /// connection matrix by index, reversed, followed by index-order buffer
    /// offsets. Returns false and keeps the previous order on a cycle.
    pub fn sort_connections(&mut self) -> Result<bool, RenderFault> {
        let (Some(edges), Some(sort)) = (&self.edges, &mut self.connection_sort) else {
            unreachable!("splitters are configured from REV2, which keeps the matrix");
        };
        let nodes = self.mixes.len();
        sort.visits.fill(Visit::Unknown);
        sort.finished.clear();
        for node in 0..nodes {
            if sort.visits[node] == Visit::Unknown {
                push_node(&mut sort.stack, sort.stack_limit, node)?;
            }
            while let Some(&top) = sort.stack.last() {
                match sort.visits[top] {
                    Visit::Discovered => {
                        sort.visits[top] = Visit::Finished;
                        sort.finished.push(top);
                        sort.stack.pop();
                    }
                    Visit::Finished => {
                        sort.stack.pop();
                    }
                    Visit::Unknown => {
                        sort.visits[top] = Visit::Discovered;
                        for next in 0..nodes {
                            if !edges.connected(top, next) {
                                continue;
                            }
                            match sort.visits[next] {
                                Visit::Unknown => {
                                    push_node(&mut sort.stack, sort.stack_limit, next)?
                                }
                                Visit::Discovered => return Ok(false),
                                Visit::Finished => {}
                            }
                        }
                    }
                }
            }
        }
        for (sorted, node) in self.sorted.iter_mut().zip(sort.finished.iter().rev()) {
            *sorted = *node;
        }
        let mut offset = 0u32;
        for mix in &mut self.mixes {
            mix.buffer_offset = offset;
            offset = offset.wrapping_add(mix.buffer_count);
        }
        Ok(true)
    }

    /// Generates used sub mixes in graph order, then the final mix at index zero.
    pub fn generate(
        &self,
        splitters: &mut Splitters,
        commands: &mut CommandBuffer,
        effects: &mut Effects,
        pools: &mut [MemoryPool],
    ) -> Result<(), RenderFault> {
        for &index in &self.sorted {
            let mix = &self.mixes[index];
            if mix.used == 0 || mix.id == FINAL_MIX {
                continue;
            }
            let entry = commands.start_entry(EntryType::SubMix, mix.node)?;
            commands.set_node(mix.node);
            commands.push(depop(mix))?;
            effects.generate(
                self.effect_order(index),
                mix.buffer_offset,
                (EntryType::SubMix, mix.node),
                commands,
                pools,
            )?;
            let detail =
                commands.start_target_detail(DetailType::Mix, EntryType::SubMix, mix.node)?;
            self.generate_routing(mix, splitters, commands)?;
            commands.end(detail, mix.node)?;
            commands.end(entry, mix.node)?;
        }
        self.generate_final(commands, effects, pools)
    }

    fn generate_final(
        &self,
        commands: &mut CommandBuffer,
        effects: &mut Effects,
        pools: &mut [MemoryPool],
    ) -> Result<(), RenderFault> {
        let last = &self.mixes[0];
        let node = last.node;
        let entry = commands.start_entry(EntryType::FinalMix, node)?;
        commands.set_node(node);
        commands.push(depop(last))?;
        // Effects take the final mix type by the mix id field, which guests
        // before REV7 can change.
        let effect_type = if last.id == FINAL_MIX {
            EntryType::FinalMix
        } else {
            EntryType::SubMix
        };
        effects.generate(
            self.effect_order(0),
            last.buffer_offset,
            (effect_type, node),
            commands,
            pools,
        )?;
        let detail = commands.start_target_detail(DetailType::Mix, EntryType::FinalMix, node)?;
        // The volume details share one entry, so the mix detail's end command
        // records into the last volume detail, or into no entry when the
        // frame's details ran out; this matches the recorded runs.
        let mut closing = detail;
        if last.volume != 1.0 {
            for buffer in 0..last.buffer_count {
                let volume = commands.start_target_detail(
                    DetailType::VolumeRamp,
                    EntryType::FinalMix,
                    node,
                )?;
                commands.push(Command::Volume {
                    buffer: last.buffer_offset.wrapping_add(buffer) as u16,
                    volume: last.volume,
                })?;
                commands.end(volume, node)?;
                closing = volume;
            }
        }
        if detail.is_some() {
            commands.push_end(closing, node)?;
        }
        commands.end(entry, node)
    }

    /// Mixes a sub mix into its destination mix or splitter destinations.
    fn generate_routing(
        &self,
        mix: &Mix,
        splitters: &mut Splitters,
        commands: &mut CommandBuffer,
    ) -> Result<(), RenderFault> {
        if !mix.has_destination() {
            return Ok(());
        }
        if mix.destination == UNUSED_MIX {
            return self.generate_splitter(mix, splitters, commands);
        }
        let destination = self.get(mix.destination)?;
        if destination.buffer_count == 0 {
            return Ok(());
        }
        for input in 0..mix.buffer_count {
            for output in 0..destination.buffer_count {
                let index = u64::from(input) * MIX_BUFFER_MAX as u64 + u64::from(output);
                let volume = mix.volume
                    * *usize::try_from(index)
                        .ok()
                        .and_then(|index| mix.volumes.get(index))
                        .ok_or(RenderFault::IndexRange("mix volume"))?;
                if volume != 0.0 {
                    commands.push(Command::Mix {
                        input: mix.buffer_offset.wrapping_add(input) as u16,
                        output: destination.buffer_offset.wrapping_add(output) as u16,
                        volume,
                    })?;
                }
            }
        }
        Ok(())
    }
}

impl Mixes {
    /// Mixes the buffer selected by each destination's list position into
    /// every buffer of its destination mix.
    fn generate_splitter(
        &self,
        mix: &Mix,
        splitters: &mut Splitters,
        commands: &mut CommandBuffer,
    ) -> Result<(), RenderFault> {
        let mut walk = splitters.walk(mix.destination_splitter as i32, 0, 1)?;
        let mut position = 0u32;
        while let Some(index) = walk.next(splitters)? {
            let destination = splitters.destination_mut(index);
            let list_index = position;
            position = position.wrapping_add(1);
            let Some(id) = destination.routed_mix(self.mixes.len()) else {
                continue;
            };
            let output_mix = self.get(id)?;
            let input = list_index
                .checked_rem(mix.buffer_count)
                .ok_or(RenderFault::DivideByZero("mix buffer"))?;
            let input = mix.buffer_offset.wrapping_add(input) as u16;
            let mut first = true;
            for output in 0..output_mix.buffer_count {
                let volume = mix.volume
                    * *destination
                        .volumes
                        .get(output as usize)
                        .ok_or(RenderFault::IndexRange("splitter volume"))?;
                if volume == 0.0 {
                    continue;
                }
                let output = output_mix.buffer_offset.wrapping_add(output) as u16;
                if destination.filter_enabled() {
                    // A fixed volume and no last sample, unlike voices.
                    commands.push(destination.filter_command(FilterMix {
                        input,
                        output,
                        destination: index,
                        from: 0.0,
                        to: volume,
                        last_sample: None,
                        first,
                    }))?;
                    first = false;
                } else {
                    commands.push(Command::Mix {
                        input,
                        output,
                        volume,
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Mix commands at most generated by routing `inputs` buffers into a mix of
/// `outputs` buffers. Each pair reads volume `input * 24 + output` and the
/// first index past the 576 volumes faults, so a destination wider than 24
/// buffers takes overlapping volumes: twelve inputs into 312 outputs make
/// 3744 commands. Pairs before a fault count too.
fn routing_commands(inputs: u32, outputs: u32) -> usize {
    let (inputs, outputs) = (inputs as usize, outputs as usize);
    if inputs == 0 || outputs == 0 {
        return 0;
    }
    if outputs > VOLUME_COUNT {
        return VOLUME_COUNT;
    }
    // Inputs whose last pair stays within the volumes, then the pairs of the
    // next input before its fault.
    let rows = ((VOLUME_COUNT - outputs) / MIX_BUFFER_MAX + 1).min(inputs);
    let partial = if inputs > rows {
        (VOLUME_COUNT.saturating_sub(rows * MIX_BUFFER_MAX)).min(outputs)
    } else {
        0
    };
    rows * outputs + partial
}

/// The stack has fixed storage; a push past it faults.
fn push_node(stack: &mut Vec<usize>, limit: usize, node: usize) -> Result<(), RenderFault> {
    if stack.len() == limit {
        return Err(RenderFault::IndexRange("mix sort stack"));
    }
    stack.push(node);
    Ok(())
}

fn depop(mix: &Mix) -> Command {
    Command::DepopForMixBuffers {
        offset: mix.buffer_offset,
        count: mix.buffer_count,
        decay: depop_decay(mix.sample_rate),
    }
}

#[cfg(test)]
mod tests {
    use super::{MIX_BUFFER_MAX, VOLUME_COUNT, routing_commands};

    /// The bound equals the pairs `generate_routing` visits with every
    /// volume set, up to its first fault.
    #[test]
    fn routing_bound_counts_pairs_up_to_the_first_fault() {
        for inputs in 0..=30u32 {
            for outputs in 0..=600u32 {
                let mut visited = 0;
                'pairs: for input in 0..inputs as usize {
                    for output in 0..outputs as usize {
                        if input * MIX_BUFFER_MAX + output >= VOLUME_COUNT {
                            break 'pairs;
                        }
                        visited += 1;
                    }
                }
                assert_eq!(
                    routing_commands(inputs, outputs),
                    visited,
                    "{inputs}x{outputs}"
                );
            }
        }
        assert_eq!(routing_commands(12, 312), 3744);
    }
}
