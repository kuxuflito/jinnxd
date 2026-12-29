//! The power report of an AMD chip that holds a processor and a GPU: the
//! `gpu_metrics` table of the amdgpu kernel driver
//! (`struct gpu_metrics_v2_*` and `v3_0` in the kernel's
//! `kgd_pp_interface.h`).

/// What the parts of the chip draw, in watts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ChipPower {
    /// The processor: its supply, or the sum of its cores on chips that
    /// report no supply of its own.
    pub(super) processor: Option<f32>,
    pub(super) gpu: Option<f32>,
}

/// The table's layout revision, which its header names: 2 and 3 are chips
/// with a processor, 1 is a graphics card.
const REVISION: usize = 2;
/// The revision of the content within the layout.
const CONTENT_REVISION: usize = 3;

/// Version 2 from content revision 1 on; revision 0 places its fields
/// elsewhere.
mod v2 {
    pub(super) const PROCESSOR: usize = 42;
    pub(super) const SYSTEM: usize = 44;
    pub(super) const GPU: usize = 46;
    pub(super) const CORES: std::ops::Range<usize> = 48..64;
}
mod v3 {
    pub(super) const GPU: usize = 124;
    pub(super) const CORES: usize = 132;
}

/// The watts at which a 16-bit field of milliwatts starts again from zero.
const FIELD_RANGE: f32 = 65.536;

/// Reads `table`, none when it is not a chip's. `package` is what the whole
/// chip draws, where known: a processor's 16-bit field starts again from zero
/// under high load, and the package tells how often it did.
pub(super) fn parse(table: &[u8], package: Option<f32>) -> Option<ChipPower> {
    match (table.get(REVISION)?, table.get(CONTENT_REVISION)?) {
        (2, 1..) => Some(parse_v2(table, package)),
        (3, _) => Some(ChipPower {
            processor: milliwatts_u32(table, v3::CORES),
            gpu: milliwatts_u32(table, v3::GPU),
        }),
        _ => None,
    }
}

fn parse_v2(table: &[u8], package: Option<f32>) -> ChipPower {
    let gpu = milliwatts_u16(table, v2::GPU);
    if let Some(processor) = milliwatts_u16(table, v2::PROCESSOR) {
        let others = gpu.unwrap_or(0.) + milliwatts_u16(table, v2::SYSTEM).unwrap_or(0.);
        // The package and the parts are not sampled at the same moment, so
        // the difference only has to be nearer to one count than to the next.
        let wraps = package.map_or(0., |package| {
            ((package - others - processor) / FIELD_RANGE)
                .round()
                .max(0.)
        });
        return ChipPower {
            processor: Some(processor + wraps * FIELD_RANGE),
            gpu,
        };
    }
    // Chips without a processor figure feed the cores and the GPU from one
    // supply, whose power stands in the GPU's place. Above 65.5 W this field
    // starts again from zero as well and the GPU shows too little; the figure
    // for the whole chip has the same limit there, so nothing tells.
    let cores = v2::CORES
        .step_by(2)
        .filter_map(|at| milliwatts_u16(table, at))
        .reduce(|sum, core| sum + core);
    ChipPower {
        processor: cores,
        gpu: gpu
            .zip(cores)
            .map(|(supply, cores)| (supply - cores).max(0.)),
    }
}

/// The watts of a 16-bit milliwatt field, none where the chip leaves it out.
fn milliwatts_u16(table: &[u8], at: usize) -> Option<f32> {
    let value = u16::from_le_bytes(*table.get(at..)?.first_chunk()?);
    (value != u16::MAX).then_some(f32::from(value) / 1000.)
}

/// [`milliwatts_u16`] for a 32-bit field.
fn milliwatts_u32(table: &[u8], at: usize) -> Option<f32> {
    let value = u32::from_le_bytes(*table.get(at..)?.first_chunk()?);
    (value != u32::MAX).then_some(value as f32 / 1000.)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table with the header and the power fields, from byte 40 on, as the
    /// kernel reported them.
    fn captured(header: [u8; 4], power: [u8; 24]) -> Vec<u8> {
        let mut table = vec![0; 40];
        table[..4].copy_from_slice(&header);
        table.extend(power);
        table
    }

    fn assert_power(power: Option<ChipPower>, processor: f32, gpu: Option<f32>) {
        let power = power.unwrap();
        assert!(
            (power.processor.unwrap() - processor).abs() < 0.01,
            "{power:?}"
        );
        assert_eq!(power.gpu.is_some(), gpu.is_some(), "{power:?}");
        assert!(
            (power.gpu.unwrap_or(0.) - gpu.unwrap_or(0.)).abs() < 0.01,
            "{power:?}"
        );
    }

    #[test]
    fn a_shared_supply_is_split_into_cores_and_gpu() {
        // A Phoenix chip whose GPU is fully busy.
        let phoenix = captured(
            [120, 0, 2, 1],
            [
                150, 96, 255, 255, 59, 4, 118, 72, 236, 0, 243, 0, 164, 0, 8, 2, 144, 0, 168, 0, 5,
                1, 6, 16,
            ],
        );
        assert_power(parse(&phoenix, Some(24.405)), 5.838, Some(12.712));
        // A Van Gogh chip reports the processor and the GPU.
        let van_gogh = captured(
            [168, 0, 2, 4],
            [
                27, 19, 176, 6, 60, 2, 194, 1, 127, 0, 228, 3, 148, 0, 163, 0, 255, 255, 255, 255,
                255, 255, 255, 255,
            ],
        );
        assert_power(parse(&van_gogh, Some(4.468)), 1.712, Some(0.45));
    }

    #[test]
    fn a_processor_field_that_wrapped_is_restored() {
        // A Cezanne chip at 77 W, whose field shows 3.9 W.
        let mut power = [255; 24];
        power[..6].copy_from_slice(&[88, 0, 60, 15, 228, 12]);
        let cezanne = captured([128, 0, 2, 2], power);
        assert_power(parse(&cezanne, Some(77.)), 69.436, None);
    }
}
