//! Effects: guest parameters, usage state, status replies, result states, the
//! commands each effect generates inside its mix and their processing.
//!
//! Each effect has one state slot whose variant follows the effect's type,
//! behind a shared handle. Generation captures the handles for its quantum: a
//! type change installs a new slot, and a quantum in flight runs on the slot
//! it was generated with. Preparing a slot locks it, which waits only for a
//! command executing on it. The DSP result states are memory that commands
//! write and updates initialize, so both lock them. State storage is allocated
//! only by an update, charged against the session's [`EFFECT_MEMORY_BUDGET`]:
//! an update that leaves an effect about to build its state prepares the
//! slot's storage, and a type change installs a new slot. A replaced slot that
//! the captured quantum holds stays charged until the next generation captures
//! the new slots; a replaced slot the quantum does not hold is freed and
//! uncharged at once. Generation copies each effect's parameter into a
//! per-quantum command record in the command buffer that commands refer to by
//! index, so a command runs with the parameter taken at generation.
//!
//! Auxiliary buffer and capture buffer effects keep no state slot storage:
//! their commands exchange samples with guest ring buffers (see
//! [`super::auxiliary`]).
use super::auxiliary::{self, RingCommand, RingEffect, Role};
use super::biquad::{BiquadFilter, BiquadState};
use super::command::{BiquadTarget, Buffers, CHANNEL_MAX, Command, MIX_BUFFER_MAX};
use super::command_buffer::CommandBuffer;
use super::effect_dsp::{
    CompressorParameter, CompressorState, CompressorStatistics, DelayParameter, DelayState,
    EffectBuffers, LimiterParameter, LimiterState, LimiterStatistics, Reverb3dParameter,
    Reverb3dState, ReverbParameter, ReverbState, is_channel_count_valid,
};
use super::estimate::EstimatedCommand;
use super::memory::AudioMemory;
use super::mix::UNUSED_MIX;
use super::performance::{DetailType, EntryType};
use super::pool::{Address, MemoryPool};
use super::state::{wide, word};
use super::storage::{allocate, allocate_with, reserve};
use super::voice::Errors;
use super::{EffectMemoryLimit, RenderFault, RendererConfiguration};
use std::sync::{Arc, Mutex, MutexGuard};

/// Input parameter size of both effect parameter versions.
pub(super) const PARAMETER_SIZE: usize = 0xC0;
/// Size of a result state, from REV9 part of each status reply.
const RESULT_STATE_SIZE: usize = 0x80;
/// Offset of the type-specific parameter.
const SPECIFIC: usize = 32;
/// Status bytes: enabled while the renderer runs unless last generated
/// disabled, and while stopped only for a new effect; disabled otherwise.
const STATUS_ENABLED: u8 = 3;
const STATUS_DISABLED: u8 = 4;
/// Parameter usage states: invalid builds the state when an enabled
/// command runs, new refreshes it before REV6 for a biquad effect, and every
/// generation leaves enabled.
const PARAMETER_INVALID: u8 = 0;
const PARAMETER_NEW: u8 = 1;
const PARAMETER_ENABLED: u8 = 2;

/// Host memory all effect states of one session may hold: 64 MiB.
///
/// On the console an effect's state lives in its guest work buffer, which the
/// SDK sizes; jinnxd keeps it in host memory sized from the guest's
/// parameter. The per-effect caps of the processing modules bound one effect
/// at about 4.6 MB (a six-channel delay with one-second lines at 192 kHz, or a
/// limiter with as much delay). At 48 kHz a six-channel delay with a
/// one-second maximum takes 1.2 MB and a reverb 0.16 MB. The budget admits 14
/// effects at the caps, or 58 one-second six-channel delays at 48 kHz, and
/// bounds the two renderer sessions to 128 MiB together. A guest whose effect
/// count is bounded only by its work buffer cannot make the host allocate
/// more.
pub(super) const EFFECT_MEMORY_BUDGET: usize = 64 << 20;
/// Fault of an update whose effect states would exceed the budget.
const BUDGET_FAULT: RenderFault = RenderFault::EffectMemory(EffectMemoryLimit::Budget);

/// An effect's usage state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Usage {
    Invalid,
    New,
    Enabled,
    Disabled,
}

#[derive(Clone, Copy, Debug)]
struct BufferMix {
    input: [u8; MIX_BUFFER_MAX],
    output: [u8; MIX_BUFFER_MAX],
    volumes: [f32; MIX_BUFFER_MAX],
    count: u32,
}

#[derive(Clone, Copy, Debug)]
struct BiquadEffect {
    input: [u8; CHANNEL_MAX],
    output: [u8; CHANNEL_MAX],
    filter: BiquadFilter,
    channel_count: u8,
    /// The guest's raw status byte, replaced by `PARAMETER_ENABLED` after generation.
    status: u8,
}

/// An effect's type with the parameter it keeps.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// The base effect of type 0, which ignores its parameter.
    Base,
    BufferMix(BufferMix),
    Biquad(BiquadEffect),
    Delay(DelayParameter),
    Reverb(ReverbParameter),
    Reverb3d(Reverb3dParameter),
    Limiter(LimiterParameter),
    Compressor(CompressorParameter),
    /// An auxiliary buffer or capture buffer effect.
    Ring(RingEffect),
}

impl Kind {
    fn type_id(&self) -> u8 {
        match self {
            Self::Base => 0,
            Self::BufferMix(_) => 1,
            Self::Delay(_) => 3,
            Self::Reverb(_) => 4,
            Self::Reverb3d(_) => 5,
            Self::Biquad(_) => 6,
            Self::Limiter(_) => 7,
            Self::Compressor(_) => 9,
            Self::Ring(ring) => match ring.role {
                Role::Auxiliary => 2,
                Role::Capture => 8,
            },
        }
    }

    /// A new effect of guest type `kind`. An unknown type faults before the
    /// effect is replaced.
    fn new(kind: u8) -> Result<Self, RenderFault> {
        Ok(match kind {
            0 => Self::Base,
            1 => Self::BufferMix(BufferMix {
                input: [0; MIX_BUFFER_MAX],
                output: [0; MIX_BUFFER_MAX],
                volumes: [0.0; MIX_BUFFER_MAX],
                count: 0,
            }),
            2 => Self::Ring(RingEffect::new(Role::Auxiliary)),
            3 => Self::Delay(DelayParameter::default()),
            4 => Self::Reverb(ReverbParameter::default()),
            5 => Self::Reverb3d(Reverb3dParameter::default()),
            6 => Self::Biquad(BiquadEffect {
                input: [0; CHANNEL_MAX],
                output: [0; CHANNEL_MAX],
                filter: BiquadFilter::default(),
                channel_count: 0,
                status: PARAMETER_INVALID,
            }),
            7 => Self::Limiter(LimiterParameter::default()),
            8 => Self::Ring(RingEffect::new(Role::Capture)),
            9 => Self::Compressor(CompressorParameter::default()),
            _ => return Err(RenderFault::Unsupported("effect type")),
        })
    }

    /// The performance detail recorded around the effect's commands.
    fn detail_type(&self) -> Result<DetailType, RenderFault> {
        Ok(match self {
            // The base type faults before it generates anything.
            Self::Base => return Err(RenderFault::Unsupported("effect type")),
            Self::BufferMix(_) => DetailType::Mix,
            Self::Biquad(_) => DetailType::BiquadFilter,
            Self::Delay(_) => DetailType::Delay,
            Self::Reverb(_) => DetailType::Reverb,
            Self::Reverb3d(_) => DetailType::Reverb3d,
            Self::Limiter(_) => DetailType::Limiter,
            Self::Compressor(_) => DetailType::Compressor,
            Self::Ring(ring) => match ring.role {
                Role::Auxiliary => DetailType::Aux,
                Role::Capture => DetailType::CaptureBuffer,
            },
        })
    }

    /// The empty state slot of a new effect of this type.
    fn state(&self) -> EffectState {
        match self {
            Self::Base | Self::BufferMix(_) | Self::Ring(_) => EffectState::None,
            Self::Biquad(_) => EffectState::Biquad([BiquadState::default(); CHANNEL_MAX]),
            Self::Delay(_) => EffectState::Delay(DelayState::default()),
            Self::Reverb(_) => EffectState::Reverb(ReverbState::default()),
            Self::Reverb3d(_) => EffectState::Reverb3d(Reverb3dState::default()),
            Self::Limiter(_) => EffectState::Limiter(LimiterState::default()),
            Self::Compressor(_) => EffectState::Compressor(CompressorState::default()),
        }
    }
}

/// The processing state of one effect. Each shared slot holds the state
/// inline, and captured quanta retain their slot across guest type changes.
#[expect(
    clippy::large_enum_variant,
    reason = "effect states already live in shared heap slots; boxing variants would add a second allocation"
)]
#[derive(Debug, Default)]
enum EffectState {
    #[default]
    None,
    Biquad([BiquadState; CHANNEL_MAX]),
    Delay(DelayState),
    Reverb(ReverbState),
    Reverb3d(Reverb3dState),
    Limiter(LimiterState),
    Compressor(CompressorState),
}

#[derive(Clone, Copy, Debug)]
struct Effect {
    kind: Kind,
    enabled: bool,
    usage: Usage,
    mix_id: i32,
    processing_order: u32,
    /// The work buffer did not attach, so
    /// generation skips the effect until an update attaches it.
    buffer_unmapped: bool,
    work_buffer: Address,
}
impl Effect {
    const BASE: Self = Self::new(Kind::Base);

    const fn new(kind: Kind) -> Self {
        Self {
            kind,
            enabled: false,
            usage: Usage::Invalid,
            mix_id: UNUSED_MIX,
            processing_order: u32::MAX,
            buffer_unmapped: false,
            work_buffer: Address::EMPTY,
        }
    }

    fn status(&self, active: bool) -> u8 {
        let enabled = if active {
            self.usage != Usage::Disabled
        } else {
            self.usage == Usage::New
        };
        if enabled {
            STATUS_ENABLED
        } else {
            STATUS_DISABLED
        }
    }

    fn update_base(&mut self, parameter: &[u8; PARAMETER_SIZE]) {
        self.mix_id = word(parameter, 4) as i32;
        self.processing_order = word(parameter, 24);
    }

    /// The new-effect path of the delay, reverb, 3D reverb and limiter:
    /// the effect becomes new, its state is rebuilt on the next enabled
    /// generation, and its work buffer attaches again.
    fn renew(&mut self, parameter: &[u8; PARAMETER_SIZE], context: &mut EffectUpdate<'_>) -> u8 {
        self.usage = Usage::New;
        self.buffer_unmapped = !self.work_buffer.attach(
            wide(parameter, 8),
            wide(parameter, 16),
            context.pools,
            context.force_mapping,
            context.errors,
        );
        PARAMETER_INVALID
    }
}

/// Behaviour gates that select parameter, status and command layouts.
#[derive(Clone, Copy, Debug)]
struct Gates {
    /// REV9: status replies carry a result state, the compressor updates and
    /// the limiter generates its version 2 command.
    version2: bool,
    /// REV15: biquad coefficients are floats instead of Q14 shorts.
    float_biquad: bool,
    /// REV6: a new biquad effect keeps its filter state.
    biquad_state_clear_fixed: bool,
    /// REV3: the reverb's pre-delay line holds 350 ms instead of 150 ms.
    long_pre_delay: bool,
    /// REV11: six-channel effects take channels in the channel resource order.
    new_channel_mapping: bool,
}

/// What an update needs besides the effect's parameter: the session's memory
/// pools for work buffers, the force-mapping behaviour flag, the error
/// record and whether the renderer runs.
pub(super) struct EffectUpdate<'a> {
    pub pools: &'a [MemoryPool],
    pub force_mapping: bool,
    pub errors: &'a mut Errors,
    pub active: bool,
}

/// The parameter an effect command carries, copied at generation.
#[derive(Clone, Copy, Debug)]
enum CommandParameter {
    Delay(DelayParameter),
    Reverb(ReverbParameter),
    Reverb3d(Reverb3dParameter),
    /// `version2` selects the version 2 command, from REV9; `statistics`
    /// selects its result state.
    Limiter {
        parameter: LimiterParameter,
        version2: bool,
        statistics: bool,
    },
    Compressor {
        parameter: CompressorParameter,
        statistics: bool,
    },
    /// One channel of an auxiliary buffer or capture buffer effect, with its
    /// own buffer indices and guest addresses.
    Ring(RingCommand),
}

/// One generated delay, reverb, 3D reverb, limiter, compressor, auxiliary
/// buffer or capture buffer command.
#[derive(Clone, Copy, Debug)]
pub(super) struct EffectCommand {
    effect: usize,
    enabled: bool,
    /// Buffer indices of the delay, reverb, 3D reverb, limiter and compressor.
    inputs: [u16; CHANNEL_MAX],
    outputs: [u16; CHANNEL_MAX],
    parameter: CommandParameter,
}

impl EffectCommand {
    /// The values the command contributes to its estimate. Only the limiters
    /// read the effect's enabled flag.
    pub fn estimated(&self) -> EstimatedCommand<'static> {
        use EstimatedCommand as E;
        match self.parameter {
            CommandParameter::Delay(p) => E::Delay {
                channel_count: p.channel_count,
            },
            CommandParameter::Reverb(p) => E::Reverb {
                channel_count: p.channel_count,
            },
            CommandParameter::Reverb3d(p) => E::Reverb3d {
                channel_count: p.channel_count,
            },
            CommandParameter::Limiter {
                parameter,
                version2: false,
                ..
            } => E::LimiterVersion1 {
                channel_count: parameter.channel_count,
                effect_enabled: self.enabled,
            },
            CommandParameter::Limiter {
                parameter,
                version2: true,
                ..
            } => E::LimiterVersion2 {
                channel_count: parameter.channel_count,
                effect_enabled: self.enabled,
                statistics_enabled: parameter.statistics_enabled,
            },
            CommandParameter::Compressor { parameter, .. } => E::Compressor {
                channel_count: parameter.channel_count,
                statistics_enabled: parameter.statistics_enabled,
            },
            CommandParameter::Ring(RingCommand::Auxiliary { .. }) => E::AuxiliaryBuffer,
            CommandParameter::Ring(RingCommand::Capture { .. }) => E::CaptureBuffer,
        }
    }

    /// The command's type name in command lists.
    #[cfg(feature = "test-support")]
    pub fn kind(&self) -> &'static str {
        match self.parameter {
            CommandParameter::Delay(_) => "Delay",
            CommandParameter::Reverb(_) => "Reverb",
            CommandParameter::Reverb3d(_) => "Reverb3d",
            CommandParameter::Limiter {
                version2: false, ..
            } => "LimiterVersion1",
            CommandParameter::Limiter { version2: true, .. } => "LimiterVersion2",
            CommandParameter::Compressor { .. } => "Compressor",
            CommandParameter::Ring(RingCommand::Auxiliary { .. }) => "AuxiliaryBuffer",
            CommandParameter::Ring(RingCommand::Capture { .. }) => "CaptureBuffer",
        }
    }
}

/// Sample offsets of buffer indices. An index past the mix and voice channel
/// buffers gets an offset that does not fit, so the command applies its
/// status and skips its samples, as mix commands skip such indices, instead
/// of addressing memory past the mix buffers.
fn starts(buffers: &Buffers<'_>, indices: &[u16; CHANNEL_MAX]) -> [usize; CHANNEL_MAX] {
    indices.map(|index| buffers.start(index.into()).unwrap_or(usize::MAX))
}

type ResultState = [u8; RESULT_STATE_SIZE];

#[derive(Debug)]
pub(super) struct Effects {
    effects: Vec<Effect>,
    /// Bytes each state slot holds, charged against the budget.
    state_bytes: Vec<usize>,
    /// Bytes of replaced slots that a captured quantum holds until the next
    /// capture, charged against the budget.
    replaced_bytes: usize,
    budget: usize,
    /// Result states from REV9 that the status replies read. Generation
    /// copies the DSP result states, which commands write, into them.
    cpu_results: Vec<ResultState>,
    /// The current slot of every effect and the DSP result states.
    slots: EffectStates,
    gates: Gates,
    /// Samples per quantum; ring commands advance their offsets by it.
    sample_count: u32,
}

/// One effect's processing state.
type EffectSlot = Arc<Mutex<EffectState>>;

/// The processing state slot of every effect and the DSP result states the
/// commands write. The effects hold the current slots; each quantum holds the
/// slots it was generated with.
#[derive(Debug)]
pub(super) struct EffectStates {
    states: Vec<EffectSlot>,
    /// The DSP result states, one per effect.
    results: Arc<Mutex<Vec<ResultState>>>,
    /// REV3: the reverb's pre-delay line holds 350 ms instead of 150 ms.
    long_pre_delay: bool,
}

impl EffectStates {
    pub fn new(config: RendererConfiguration) -> Result<Self, RenderFault> {
        let count = config.effect_count as usize;
        let results = if config.supports_revision(9) {
            count
        } else {
            0
        };
        Ok(Self {
            states: allocate_with(count, || Arc::new(Mutex::new(EffectState::None)))?,
            results: Arc::new(Mutex::new(allocate(results, [0; RESULT_STATE_SIZE])?)),
            long_pre_delay: config.supports_revision(3),
        })
    }

    /// The same slots and result states, for a quantum's own handles.
    pub(super) fn share(&self) -> Result<Self, RenderFault> {
        let mut states = reserve(self.states.len())?;
        states.extend(self.states.iter().cloned());
        Ok(Self {
            states,
            results: self.results.clone(),
            long_pre_delay: self.long_pre_delay,
        })
    }

    /// Takes the current slots for the quantum being generated, without
    /// allocating.
    fn capture(&mut self, current: &EffectStates) {
        self.states.clone_from_slice(&current.states);
    }

    fn state(&self, effect: usize) -> MutexGuard<'_, EffectState> {
        self.states[effect].lock().unwrap()
    }

    fn results(&self) -> MutexGuard<'_, Vec<ResultState>> {
        self.results.lock().unwrap()
    }
}

impl Effects {
    pub fn new(config: RendererConfiguration) -> Result<Self, RenderFault> {
        let count = config.effect_count as usize;
        let version2 = config.supports_revision(9);
        let results = if version2 { count } else { 0 };
        Ok(Self {
            effects: allocate(count, Effect::BASE)?,
            state_bytes: allocate(count, 0)?,
            replaced_bytes: 0,
            budget: EFFECT_MEMORY_BUDGET,
            cpu_results: allocate(results, [0; RESULT_STATE_SIZE])?,
            slots: EffectStates::new(config)?,
            gates: Gates {
                version2,
                float_biquad: config.supports_revision(15),
                biquad_state_clear_fixed: config.supports_revision(6),
                long_pre_delay: config.supports_revision(3),
                new_channel_mapping: config.supports_revision(11),
            },
            sample_count: config.sample_count,
        })
    }

    pub fn len(&self) -> usize {
        self.effects.len()
    }

    /// Hands the current slots to the quantum being generated. The slots a
    /// type change replaced are released from the quantum here, and from the
    /// budget with them.
    pub(super) fn capture(&mut self, quantum: &mut EffectStates) {
        quantum.capture(&self.slots);
        self.replaced_bytes = 0;
    }

    /// The current slot of every effect and the DSP result states.
    pub(super) fn slots(&self) -> &EffectStates {
        &self.slots
    }

    pub fn status_size(&self) -> usize {
        if self.gates.version2 {
            16 + RESULT_STATE_SIZE
        } else {
            16
        }
    }

    /// The mix id and processing order of every effect, in index order.
    pub fn targets(&self) -> impl Iterator<Item = (i32, u32)> + '_ {
        self.effects
            .iter()
            .map(|effect| (effect.mix_id, effect.processing_order))
    }

    /// Bytes of state storage all effects hold.
    #[cfg(test)]
    pub fn state_bytes(&self) -> usize {
        self.state_bytes.iter().sum::<usize>() + self.replaced_bytes
    }

    /// Mix commands and effect commands at most generated for one entry of a
    /// mix's effect order naming `index`, for storage reservation.
    pub fn generated_commands(&self, index: usize) -> (usize, usize) {
        match self.effects[index].kind {
            Kind::Base => (0, 0),
            Kind::BufferMix(_) => (MIX_BUFFER_MAX, 0),
            Kind::Biquad(_) => (CHANNEL_MAX, 0),
            Kind::Ring(ring) => (ring.command_count(), ring.command_count()),
            _ => (1, 1),
        }
    }

    /// Installs a new effect with default fields and an empty slot. When a
    /// captured quantum holds the old slot, it keeps it until the next
    /// capture; otherwise the old slot is freed here.
    fn change_type(&mut self, index: usize, kind: Kind) {
        self.effects[index] = Effect::new(kind);
        let replaced = std::mem::replace(
            &mut self.slots.states[index],
            Arc::new(Mutex::new(kind.state())),
        );
        let bytes = std::mem::take(&mut self.state_bytes[index]);
        // The quantum is the only other holder and changes only in `capture`,
        // so the count is exact here.
        if Arc::strong_count(&replaced) > 1 {
            self.replaced_bytes += bytes;
        }
    }

    /// Applies one guest parameter and writes the status, changing the
    /// effect's type first when the parameter names another.
    pub fn update(
        &mut self,
        index: usize,
        parameter: &[u8; PARAMETER_SIZE],
        context: &mut EffectUpdate<'_>,
        status: &mut [u8],
    ) -> Result<(), RenderFault> {
        if self.effects[index].kind.type_id() != parameter[0] {
            self.change_type(index, Kind::new(parameter[0])?);
        }
        let gates = self.gates;
        let effect = &mut self.effects[index];
        let specific = &parameter[SPECIFIC..];
        let enabled = parameter[2] != 0;
        let is_new = parameter[1] != 0;
        let mut kind = effect.kind;
        match &mut kind {
            // The base effect ignores its parameter, keeping the unused mix id.
            Kind::Base => {}
            Kind::BufferMix(mix) => {
                effect.update_base(parameter);
                effect.enabled = enabled;
                mix.input.copy_from_slice(&specific[..24]);
                mix.output.copy_from_slice(&specific[24..48]);
                mix.volumes = std::array::from_fn(|i| f32::from_bits(word(specific, 48 + i * 4)));
                mix.count = word(specific, 144);
            }
            Kind::Biquad(biquad) => {
                effect.update_base(parameter);
                effect.enabled = enabled;
                biquad.input.copy_from_slice(&specific[..6]);
                biquad.output.copy_from_slice(&specific[6..12]);
                // Before REV15 the coefficients are Q14 shorts and the layout is 16 bytes shorter.
                let tail = if gates.float_biquad {
                    biquad.filter = BiquadFilter::from_float(&specific[16..36]);
                    36
                } else {
                    biquad.filter = BiquadFilter::from_fixed(&specific[12..22]);
                    22
                };
                biquad.channel_count = specific[tail];
                biquad.status = specific[tail + 1];
            }
            Kind::Delay(stored) => update_line_effect(
                effect,
                parameter,
                context,
                stored,
                DelayParameter::decode(specific).unwrap(),
            ),
            Kind::Reverb(stored) => update_line_effect(
                effect,
                parameter,
                context,
                stored,
                ReverbParameter::decode(specific).unwrap(),
            ),
            Kind::Reverb3d(stored) => update_line_effect(
                effect,
                parameter,
                context,
                stored,
                Reverb3dParameter::decode(specific).unwrap(),
            ),
            Kind::Limiter(stored) => {
                effect.update_base(parameter);
                *stored = LimiterParameter::decode(specific).unwrap();
                effect.enabled = enabled;
                if effect.buffer_unmapped || is_new {
                    stored.status = effect.renew(parameter, context);
                }
            }
            // Before REV9 a compressor update changes nothing.
            Kind::Compressor(stored) => {
                if gates.version2 {
                    effect.update_base(parameter);
                    *stored = CompressorParameter::decode(specific).unwrap();
                    effect.enabled = enabled;
                }
            }
            // The usage state never becomes new: the status reports the
            // effect enabled while the renderer runs until it is generated.
            Kind::Ring(ring) => {
                effect.update_base(parameter);
                ring.parameter = auxiliary::Parameter::decode(specific);
                effect.enabled = enabled;
                if effect.buffer_unmapped || is_new {
                    effect.buffer_unmapped = ring.attach(
                        &mut effect.work_buffer,
                        context.pools,
                        context.force_mapping,
                        context.errors,
                    );
                }
            }
        }
        effect.kind = kind;
        self.prepare(index)?;
        let effect = &self.effects[index];
        status[0] = effect.status(context.active);
        if !gates.version2 {
            return Ok(());
        }
        let kind = effect.kind;
        if is_new {
            // A new effect resets the result states its type keeps.
            initialize_result_state(&kind, &mut self.slots.results()[index])?;
            initialize_result_state(&kind, &mut self.cpu_results[index])?;
        }
        if matches!(kind, Kind::Limiter(_) | Kind::Compressor(_)) {
            status[16..16 + RESULT_STATE_SIZE].copy_from_slice(&self.cpu_results[index]);
        }
        Ok(())
    }

    /// Reserves the storage a state built from the stored parameter needs,
    /// when the next generation of the effect would build it: the effect is
    /// enabled, its parameter status is invalid and its channel count makes
    /// generation emit a command. A state too large for the session's budget
    /// faults the update. Other updates leave the states untouched.
    fn prepare(&mut self, index: usize) -> Result<(), RenderFault> {
        let effect = &self.effects[index];
        let long_pre_delay = self.gates.long_pre_delay;
        let builds =
            |status: u8, valid: bool| effect.enabled && status == PARAMETER_INVALID && valid;
        let builds_state = match &effect.kind {
            Kind::Delay(p) => builds(p.status, p.is_channel_count_valid()),
            Kind::Reverb(p) => builds(p.status, p.is_channel_count_valid()),
            Kind::Reverb3d(p) => builds(p.status, p.is_channel_count_valid()),
            Kind::Limiter(p) => builds(p.status, p.is_channel_count_valid()),
            _ => false,
        };
        if !builds_state {
            return Ok(());
        }
        let mut state = self.slots.state(index);
        let state = &mut *state;
        let bytes = match (&effect.kind, &*state) {
            (Kind::Delay(p), EffectState::Delay(s))
                if builds(p.status, p.is_channel_count_valid()) =>
            {
                s.storage_bytes(Some(p))?
            }
            (Kind::Reverb(p), EffectState::Reverb(s))
                if builds(p.status, p.is_channel_count_valid()) =>
            {
                s.storage_bytes(Some(p), long_pre_delay)?
            }
            (Kind::Reverb3d(p), EffectState::Reverb3d(s))
                if builds(p.status, p.is_channel_count_valid()) =>
            {
                s.storage_bytes(Some(p))?
            }
            (Kind::Limiter(p), EffectState::Limiter(s))
                if builds(p.status, p.is_channel_count_valid()) =>
            {
                s.storage_bytes(Some(p))?
            }
            _ => return Ok(()),
        };
        let others =
            self.state_bytes.iter().sum::<usize>() - self.state_bytes[index] + self.replaced_bytes;
        if others.saturating_add(bytes) > self.budget {
            return Err(BUDGET_FAULT);
        }
        // A failed reservation can leave part of the storage reserved; the
        // slot is charged for what it holds either way.
        let (prepared, held) = match (&effect.kind, state) {
            (Kind::Delay(p), EffectState::Delay(s)) => (s.prepare(p), s.storage_bytes(None)),
            (Kind::Reverb(p), EffectState::Reverb(s)) => (
                s.prepare(p, long_pre_delay),
                s.storage_bytes(None, long_pre_delay),
            ),
            (Kind::Reverb3d(p), EffectState::Reverb3d(s)) => (s.prepare(p), s.storage_bytes(None)),
            (Kind::Limiter(p), EffectState::Limiter(s)) => (s.prepare(p), s.storage_bytes(None)),
            _ => unreachable!("matched above"),
        };
        self.state_bytes[index] = held?;
        prepared
    }

    /// After generating a quantum, the compressor's and limiter's CPU result states take the
    /// statistics their commands wrote.
    pub(super) fn copy_result_states(&mut self) {
        let results = self.slots.results();
        for (index, cpu) in self.cpu_results.iter_mut().enumerate() {
            if matches!(
                self.effects[index].kind,
                Kind::Limiter(_) | Kind::Compressor(_)
            ) {
                *cpu = results[index];
            }
        }
    }

    /// Generates the effects of one mix in its effect order, each inside a
    /// performance detail of the mix's entry type and node. Effects whose
    /// work buffer is unmapped are skipped, without a detail, and keep their
    /// usage state.
    pub fn generate(
        &mut self,
        order: &[i32],
        buffer_offset: u32,
        (entry_type, node): (EntryType, i32),
        commands: &mut CommandBuffer,
        pools: &mut [MemoryPool],
    ) -> Result<(), RenderFault> {
        for &index in order {
            if index == -1 {
                break;
            }
            // Effect orders hold indices this context wrote, so they are in range.
            let index = index as usize;
            if self.effects[index].buffer_unmapped {
                continue;
            }
            let entry = if commands.records_performance() {
                let detail = self.effects[index].kind.detail_type()?;
                commands.start_detail(detail, entry_type, node)?
            } else {
                None
            };
            self.generate_effect(index, buffer_offset, commands, pools)?;
            commands.end(entry, node)?;
        }
        Ok(())
    }

    fn generate_effect(
        &mut self,
        index: usize,
        offset: u32,
        commands: &mut CommandBuffer,
        pools: &mut [MemoryPool],
    ) -> Result<(), RenderFault> {
        let gates = self.gates;
        let sample_count = self.sample_count;
        let effect = &mut self.effects[index];
        let enabled = effect.enabled;
        // An enabled delay, reverb, 3D reverb or limiter marks its work buffer's
        // pool used.
        if enabled
            && matches!(
                effect.kind,
                Kind::Delay(_) | Kind::Reverb(_) | Kind::Reverb3d(_) | Kind::Limiter(_)
            )
        {
            effect.work_buffer.reference(pools);
        }
        let record = |commands: &mut CommandBuffer, parameter, (inputs, outputs)| {
            commands.push_effect(EffectCommand {
                effect: index,
                enabled,
                inputs,
                outputs,
                parameter,
            })
        };
        let mut kind = effect.kind;
        match &mut kind {
            // A stale effect order can still name an effect replaced by the base type.
            Kind::Base => return Err(RenderFault::Unsupported("effect type")),
            Kind::BufferMix(mix) => {
                if enabled {
                    for i in 0..mix.count as usize {
                        let volume = *mix
                            .volumes
                            .get(i)
                            .ok_or(RenderFault::IndexRange("buffer mix"))?;
                        if volume != 0.0 {
                            commands.push(Command::Mix {
                                input: offset.wrapping_add(mix.input[i].into()) as u16,
                                output: offset.wrapping_add(mix.output[i].into()) as u16,
                                volume,
                            })?;
                        }
                    }
                }
            }
            Kind::Biquad(biquad) => {
                for channel in 0..usize::from(biquad.channel_count) {
                    if channel >= CHANNEL_MAX {
                        return Err(RenderFault::IndexRange("biquad effect channel"));
                    }
                    let input = biquad.input[channel];
                    let output = biquad.output[channel];
                    if enabled {
                        let reset = biquad.status == PARAMETER_INVALID
                            || (biquad.status == PARAMETER_NEW && !gates.biquad_state_clear_fixed);
                        // Filter commands take signed buffer indices.
                        commands.push(Command::BiquadFilter {
                            input: (offset as i32).wrapping_add(input.into()),
                            output: (offset as i32).wrapping_add(output.into()),
                            filter: biquad.filter,
                            state: BiquadTarget::Effect {
                                effect: index,
                                channel,
                            },
                            reset,
                        })?;
                    } else {
                        // A disabled filter passes its input through when it moves channels.
                        let input = offset.wrapping_add(input.into());
                        let output = offset.wrapping_add(output.into());
                        if input != output {
                            commands.push(Command::CopyMixBuffer {
                                input: input as u16,
                                output: output as u16,
                            })?;
                        }
                    }
                }
                biquad.status = PARAMETER_ENABLED;
            }
            Kind::Delay(parameter) => {
                if parameter.is_channel_count_valid() {
                    let indices = parameter.buffer_indices(offset, gates.new_channel_mapping);
                    record(commands, CommandParameter::Delay(*parameter), indices)?;
                }
                parameter.status = PARAMETER_ENABLED;
            }
            Kind::Reverb(parameter) => {
                if parameter.is_channel_count_valid() {
                    let indices = parameter.buffer_indices(offset, gates.new_channel_mapping);
                    record(commands, CommandParameter::Reverb(*parameter), indices)?;
                }
                parameter.status = PARAMETER_ENABLED;
            }
            Kind::Reverb3d(parameter) => {
                if parameter.is_channel_count_valid() {
                    let indices = parameter.buffer_indices(offset, gates.new_channel_mapping);
                    record(commands, CommandParameter::Reverb3d(*parameter), indices)?;
                }
                parameter.status = PARAMETER_ENABLED;
            }
            Kind::Limiter(parameter) => {
                if parameter.is_channel_count_valid() {
                    // Version 1 commands, before REV9, have no statistics.
                    let statistics = gates.version2 && parameter.statistics_enabled;
                    record(
                        commands,
                        CommandParameter::Limiter {
                            parameter: *parameter,
                            version2: gates.version2,
                            statistics,
                        },
                        parameter.buffer_indices(offset),
                    )?;
                }
                parameter.status = PARAMETER_ENABLED;
                parameter.statistics_reset = false;
            }
            Kind::Compressor(parameter) => {
                if parameter.is_channel_count_valid() {
                    // Only a REV9 update stores a compressor parameter, so
                    // statistics always have a result state.
                    record(
                        commands,
                        CommandParameter::Compressor {
                            parameter: *parameter,
                            statistics: parameter.statistics_enabled,
                        },
                        parameter.buffer_indices(offset),
                    )?;
                }
                parameter.status = PARAMETER_ENABLED;
                parameter.statistics_reset = false;
            }
            Kind::Ring(ring) => {
                if enabled {
                    // A capture buffer's return buffer is empty and marks nothing.
                    effect.work_buffer.reference(pools);
                    ring.return_buffer.reference(pools);
                }
                ring.generate(offset, sample_count, |command| {
                    commands.push_effect(EffectCommand {
                        effect: index,
                        enabled,
                        inputs: [0; CHANNEL_MAX],
                        outputs: [0; CHANNEL_MAX],
                        parameter: CommandParameter::Ring(command),
                    })
                })?;
            }
        }
        effect.kind = kind;
        effect.usage = if enabled {
            Usage::Enabled
        } else {
            Usage::Disabled
        };
        Ok(())
    }
}

impl EffectStates {
    /// Filter states of a biquad effect, one per channel.
    pub(super) fn biquad_states(&self, index: usize) -> Option<[BiquadState; CHANNEL_MAX]> {
        match &*self.states.get(index)?.lock().unwrap() {
            EffectState::Biquad(states) => Some(*states),
            _ => None,
        }
    }

    /// Runs `filter` on the state of one channel of a biquad filter effect.
    pub(super) fn with_biquad_state<T>(
        &self,
        effect: usize,
        channel: usize,
        filter: impl FnOnce(&mut BiquadState) -> T,
    ) -> T {
        match &mut *self.state(effect) {
            EffectState::Biquad(states) => filter(&mut states[channel]),
            // Commands of a quantum name effects of the type that generated them.
            _ => unreachable!("biquad command for another effect type"),
        }
    }

    /// Runs one generated effect command.
    pub fn process(
        &self,
        command: &EffectCommand,
        buffers: &mut Buffers<'_>,
        memory: &dyn AudioMemory,
    ) -> Result<(), RenderFault> {
        if let CommandParameter::Ring(ring) = &command.parameter {
            return ring.process(command.enabled, buffers, memory);
        }
        let mut effect_buffers = EffectBuffers {
            inputs: starts(buffers, &command.inputs),
            outputs: starts(buffers, &command.outputs),
            samples: buffers.samples,
            sample_count: buffers.sample_count,
        };
        let buffers = &mut effect_buffers;
        let enabled = command.enabled;
        let mut state = self.state(command.effect);
        match (&command.parameter, &mut *state) {
            (CommandParameter::Delay(p), EffectState::Delay(s)) => s.process(p, enabled, buffers),
            (CommandParameter::Reverb(p), EffectState::Reverb(s)) => {
                s.process(p, enabled, self.long_pre_delay, buffers)
            }
            (CommandParameter::Reverb3d(p), EffectState::Reverb3d(s)) => {
                s.process(p, enabled, buffers)
            }
            (
                CommandParameter::Limiter {
                    parameter,
                    statistics,
                    ..
                },
                EffectState::Limiter(s),
            ) => {
                if !statistics {
                    return s.process(parameter, enabled, None, buffers);
                }
                let mut results = self.results();
                let result = result_state(&mut results, command.effect)?;
                let mut values = LimiterStatistics::decode(result).unwrap();
                let processed = s.process(parameter, enabled, Some(&mut values), buffers);
                result[..LimiterStatistics::SIZE].copy_from_slice(&values.encode());
                processed
            }
            (
                CommandParameter::Compressor {
                    parameter,
                    statistics,
                },
                EffectState::Compressor(s),
            ) => {
                if !statistics {
                    return s.process(parameter, enabled, None, buffers);
                }
                let mut results = self.results();
                let result = result_state(&mut results, command.effect)?;
                let mut values = CompressorStatistics::decode(result).unwrap();
                let processed = s.process(parameter, enabled, Some(&mut values), buffers);
                result[..CompressorStatistics::SIZE].copy_from_slice(&values.encode());
                processed
            }
            _ => unreachable!("effect command for another effect type"),
        }
    }
}

/// An effect's DSP result state. The array is empty before REV9, so the
/// lookup faults.
fn result_state(
    results: &mut [ResultState],
    effect: usize,
) -> Result<&mut ResultState, RenderFault> {
    results
        .get_mut(effect)
        .ok_or(RenderFault::IndexRange("effect result state"))
}

/// Resets the result state of a new compressor or limiter. Other types keep
/// the result state of the effect they replaced.
fn initialize_result_state(kind: &Kind, state: &mut ResultState) -> Result<(), RenderFault> {
    match kind {
        Kind::Compressor(parameter) => {
            let mut statistics = CompressorStatistics::decode(state).unwrap();
            statistics.maximum_mean = 0.0;
            statistics.minimum_gain = 1.0;
            state[..CompressorStatistics::SIZE].copy_from_slice(&statistics.encode());
            // The last samples are cleared for the parameter's channel count;
            // a count above six faults after the gains were written.
            if usize::from(parameter.channel_count) > CHANNEL_MAX {
                return Err(RenderFault::IndexRange("compressor statistics channel"));
            }
            statistics.reset(parameter.channel_count);
            state[..CompressorStatistics::SIZE].copy_from_slice(&statistics.encode());
        }
        Kind::Limiter(_) => {
            let mut statistics = LimiterStatistics::decode(state).unwrap();
            statistics.reset();
            state[..LimiterStatistics::SIZE].copy_from_slice(&statistics.encode());
        }
        _ => {}
    }
    Ok(())
}

/// The parameter fields the shared delay, reverb and 3D reverb update reads.
trait LineParameter: Copy {
    fn channel_counts(&self) -> (u16, u16);
    fn status(&mut self) -> &mut u8;
}

impl LineParameter for DelayParameter {
    fn channel_counts(&self) -> (u16, u16) {
        (self.channel_count_max, self.channel_count)
    }
    fn status(&mut self) -> &mut u8 {
        &mut self.status
    }
}

impl LineParameter for ReverbParameter {
    fn channel_counts(&self) -> (u16, u16) {
        (self.channel_count_max, self.channel_count)
    }
    fn status(&mut self) -> &mut u8 {
        &mut self.status
    }
}

impl LineParameter for Reverb3dParameter {
    fn channel_counts(&self) -> (u16, u16) {
        (self.channel_count_max, self.channel_count)
    }
    fn status(&mut self) -> &mut u8 {
        &mut self.status
    }
}

/// Updates a delay, reverb or 3D reverb. A parameter with an
/// invalid maximum channel count is ignored. Otherwise it replaces the stored
/// one, guest status byte included; with a valid channel count the effect
/// then takes the enabled flag, restores a previous status other than
/// enabled and, when new or unmapped, renews.
fn update_line_effect<P: LineParameter>(
    effect: &mut Effect,
    parameter: &[u8; PARAMETER_SIZE],
    context: &mut EffectUpdate<'_>,
    stored: &mut P,
    new: P,
) {
    let (channel_count_max, channel_count) = new.channel_counts();
    if !is_channel_count_valid(channel_count_max) {
        return;
    }
    effect.update_base(parameter);
    let previous = *stored.status();
    *stored = new;
    if !is_channel_count_valid(channel_count) {
        return;
    }
    effect.enabled = parameter[2] != 0;
    if previous != PARAMETER_ENABLED {
        *stored.status() = previous;
    }
    if effect.buffer_unmapped || parameter[1] != 0 {
        *stored.status() = effect.renew(parameter, context);
    }
}

#[cfg(test)]
#[path = "effect_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ring_replay_tests.rs"]
mod ring_replay_tests;
