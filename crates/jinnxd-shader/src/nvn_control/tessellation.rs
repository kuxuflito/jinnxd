//! The patch type, spacing, point mode and winding a program's tessellation stages declare in
//! their control sections, merged into the word the console's driver writes to
//! `SET_TESSELLATION_PARAMETERS` when the program is bound.
use crate::Stage;

/// The OpenGL values of a control section that a register value is chosen by; any other value
/// selects quads, equal spacing or clockwise winding.
const TRIANGLES: u32 = 4;
const ISOLINES: u32 = 0x8e7a;
const EQUAL_SPACING: u32 = 0x202;
const FRACTIONAL_ODD: u32 = 0x8e7b;
const FRACTIONAL_EVEN: u32 = 0x8e7c;
const COUNTERCLOCKWISE: u32 = 0x901;

/// The offsets of a Maxwell control section's tessellation parameters, for each stage the
/// parameters and then whether the stage sets each, four words each.
const MAXWELL_EVALUATION: u64 = 0x738;
const MAXWELL_EVALUATION_SET: u64 = 0x868;
const MAXWELL_CONTROL: u64 = 0x848;
const MAXWELL_CONTROL_SET: u64 = 0x858;
/// The first minor version of a Maxwell control section that holds a control stage's
/// parameters, and that says of each parameter whether the shader sets it. An evaluation
/// stage of an earlier minor sets them all.
const FIRST_MINOR_WITH_SET_FLAGS: u32 = 16;

/// The parameters a tessellation control or evaluation stage declares, as the OpenGL values a
/// control section holds; none for a parameter the stage does not set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessellationFields {
    patch: Option<u32>,
    spacing: Option<u32>,
    point_mode: Option<u32>,
    winding: Option<u32>,
}

impl TessellationFields {
    /// The parameters in `values`, in a control section's order, of which the stage sets those
    /// whose word in `set` is nonzero.
    pub(super) fn new(values: [u32; 4], set: [u32; 4]) -> Self {
        let [patch, spacing, point_mode, winding] =
            std::array::from_fn(|i| (set[i] != 0).then_some(values[i]));
        Self {
            patch,
            spacing,
            point_mode,
            winding,
        }
    }

    /// The parameters `stage` declares in a Maxwell control section of version 1.`minor`, whose
    /// four words at an offset `words` reads; none for a stage that is no tessellation stage.
    ///
    /// # Errors
    /// Returns the first error of `words`.
    pub fn from_maxwell<E>(
        stage: Stage,
        minor: u32,
        words: impl Fn(u64) -> Result<[u32; 4], E>,
    ) -> Result<Option<Self>, E> {
        let flagged = minor >= FIRST_MINOR_WITH_SET_FLAGS;
        let (values, set) = match stage {
            Stage::TessellationControl if flagged => {
                (words(MAXWELL_CONTROL)?, words(MAXWELL_CONTROL_SET)?)
            }
            Stage::TessellationControl => ([0; 4], [0; 4]),
            Stage::TessellationEvaluation if flagged => {
                (words(MAXWELL_EVALUATION)?, words(MAXWELL_EVALUATION_SET)?)
            }
            Stage::TessellationEvaluation => (words(MAXWELL_EVALUATION)?, [1; 4]),
            _ => return Ok(None),
        };
        Ok(Some(Self::new(values, set)))
    }
}

/// The parameters each tessellation stage of a program declares; none for a stage the program
/// does not have.
#[derive(Clone, Copy, Default)]
pub struct DeclaredTessellation {
    control: Option<TessellationFields>,
    evaluation: Option<TessellationFields>,
}

impl DeclaredTessellation {
    /// Adds the parameters `stage` declares; a stage that is no tessellation stage has none.
    pub fn insert(&mut self, stage: Stage, fields: TessellationFields) {
        match stage {
            Stage::TessellationControl => self.control = Some(fields),
            Stage::TessellationEvaluation => self.evaluation = Some(fields),
            _ => {}
        }
    }

    /// The `SET_TESSELLATION_PARAMETERS` word a bind of the program writes. The evaluation
    /// stage's parameters come before the control stage's. A program with one tessellation
    /// stage writes the word only where that stage sets the patch type.
    #[must_use]
    pub fn register(self) -> Option<u32> {
        let only = match (self.control, self.evaluation) {
            (None, None) => return None,
            (Some(only), None) | (None, Some(only)) => Some(only),
            (Some(_), Some(_)) => None,
        };
        if only.is_some_and(|stage| stage.patch.is_none()) {
            return None;
        }
        let declared = |field: fn(TessellationFields) -> Option<u32>| {
            let of = |stage: Option<TessellationFields>| stage.and_then(field);
            of(self.evaluation).or_else(|| of(self.control))
        };
        let patch = declared(|stage| stage.patch).unwrap_or(TRIANGLES);
        let patch_bits = match patch {
            ISOLINES => 0,
            TRIANGLES => 1,
            _ => 2,
        };
        let spacing = match declared(|stage| stage.spacing).unwrap_or(EQUAL_SPACING) {
            FRACTIONAL_ODD => 1,
            FRACTIONAL_EVEN => 2,
            _ => 0,
        };
        // The shader names the winding seen with the origin at the lower left, the register the
        // one seen with it at the upper left.
        let output = if declared(|stage| stage.point_mode).unwrap_or(0) != 0 {
            0
        } else if patch == ISOLINES {
            1
        } else if declared(|stage| stage.winding).unwrap_or(COUNTERCLOCKWISE) == COUNTERCLOCKWISE {
            2
        } else {
            3
        };
        Some(patch_bits | spacing << 4 | output << 8)
    }
}
