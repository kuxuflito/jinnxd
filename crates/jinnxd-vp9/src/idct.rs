//! Reconstruction of one transform block: selects the inverse transform kernel
//! for the block's size, type and end of block (eob), and adds the residual to
//! the predicted pixels.
//!
//! `input` holds the dequantized coefficients in raster order, `size × size`
//! values. `dest` is the block's `size × size` pixels.
//! `eob` is the number of coefficients up to the last nonzero one in scan
//! order; coefficients that the eob excludes are not read.

use crate::dsp::Simd;
use crate::dsp::block::BlockMut;
use crate::dsp::inv_txfm::{
    Transform, add_columns, add_with_vectors, dc_only_add, iadst4, iadst8, iadst16, idct4, idct8,
    idct16, idct32, iwht4x4_1_add, iwht4x4_16_add, output_shift, transform_rows,
};
use crate::tx::{TxSize, TxType};

/// Adds the lossless (Walsh-Hadamard) 4×4 residual to 8-bit pixels.
pub(crate) fn iwht4x4_add(input: &[i32], dest: &mut BlockMut, eob: usize) {
    if eob > 1 {
        iwht4x4_16_add(input, dest);
    } else {
        iwht4x4_1_add(input, dest);
    }
}

/// Adds the inverse transform of a lossy block to 8-bit pixels. Inter blocks
/// use [`TxType::DctDct`]; 32×32 blocks are always DCT.
pub(crate) fn inverse_transform_add(
    simd: Simd,
    tx_type: TxType,
    tx_size: TxSize,
    input: &[i32],
    dest: &mut BlockMut,
    eob: usize,
) {
    match tx_size {
        TxSize::Tx4x4 => sized_add::<4>(simd, tx_type, input, dest, eob),
        TxSize::Tx8x8 => sized_add::<8>(simd, tx_type, input, dest, eob),
        TxSize::Tx16x16 => sized_add::<16>(simd, tx_type, input, dest, eob),
        TxSize::Tx32x32 => sized_add::<32>(simd, tx_type, input, dest, eob),
    }
}

/// A 1-D pass of the 8-bit kernels.
type Pass = fn(&[i32], &mut [i32]);

/// DCT passes for 4, 8, 16 and 32 points.
const DCT: [Pass; 4] = [idct4, idct8, idct16, idct32];
/// ADST passes for 4, 8 and 16 points.
const ADST: [Pass; 3] = [iadst4, iadst8, iadst16];

/// Number of leading coefficient rows the DCT kernel for `eob` transforms;
/// `None` selects the DC-only kernel.
fn dct_rows(n: usize, eob: usize) -> Option<usize> {
    match (n, eob) {
        (4, 0..=1) => None,
        (4, _) => Some(4),
        (_, 1) => None,
        (8, ..=12) => Some(4),
        (8, _) => Some(8),
        (16, ..=10) => Some(4),
        (16, ..=38) => Some(8),
        (16, _) => Some(16),
        (_, ..=34) => Some(8),
        (_, ..=135) => Some(16),
        (_, _) => Some(32),
    }
}

fn sized_add<const N: usize>(
    simd: Simd,
    tx_type: TxType,
    input: &[i32],
    dest: &mut BlockMut,
    eob: usize,
) {
    let index = N.trailing_zeros() as usize - 2;
    let dct = DCT[index];
    let shift = output_shift(N);

    if tx_type == TxType::DctDct || N == 32 {
        match dct_rows(N, eob) {
            None => dc_only_add::<N>(i64::from(input[0] as i16), dest),
            Some(count) => {
                if !add_with_vectors::<N>(simd, input, count, Transform::Dct, Transform::Dct, dest)
                {
                    let rows = transform_rows::<N>(input, count, dct);
                    add_columns(&rows, dest, shift, dct);
                }
            }
        }
        return;
    }

    let column_transform = match tx_type {
        TxType::AdstDct | TxType::AdstAdst => Transform::Adst,
        TxType::DctDct | TxType::DctAdst => Transform::Dct,
    };
    let row_transform = match tx_type {
        TxType::DctAdst | TxType::AdstAdst => Transform::Adst,
        TxType::DctDct | TxType::AdstDct => Transform::Dct,
    };
    if add_with_vectors::<N>(simd, input, N, row_transform, column_transform, dest) {
        return;
    }
    let adst = ADST[index];
    let pass = |transform| match transform {
        Transform::Adst => adst,
        Transform::Dct => dct,
    };
    let rows = transform_rows::<N>(input, N, pass(row_transform));
    add_columns(&rows, dest, shift, pass(column_transform));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::inv_txfm;
    use serde_json::Value;

    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/vp9-txfm.jsonl"
    );

    /// splitmix64, the generator that seeds the recording's inputs.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
    }

    fn field(case: &Value, key: &str) -> i64 {
        case[key].as_i64().unwrap()
    }

    /// Regenerates a case's coefficients and initial destination pixels.
    fn generate(case: &Value) -> (Vec<i32>, Vec<i64>) {
        let mut rng = SplitMix64(case["seed"].as_u64().unwrap());
        let n = field(case, "n") as usize;
        let pass = case["kind"] == "pass";
        let (rows, cols) = (field(case, "rows") as usize, field(case, "cols") as usize);
        let (lo, hi) = (field(case, "lo"), field(case, "hi"));
        let count = if pass { n } else { n * n };
        let mut input: Vec<i32> = (0..count)
            .map(|index| {
                if index / n < rows && index % n < cols {
                    rng.range(lo, hi) as i32
                } else {
                    0
                }
            })
            .collect();
        for special in case["specials"].as_array().unwrap() {
            input[special[0].as_u64().unwrap() as usize] = special[1].as_i64().unwrap() as i32;
        }
        let dest = if pass {
            Vec::new()
        } else {
            let pixel_max = field(case, "pixel_max");
            (0..n * field(case, "stride") as usize)
                .map(|_| rng.range(0, pixel_max))
                .collect()
        };
        (input, dest)
    }

    fn base64(text: &str) -> Vec<u8> {
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut bytes = Vec::new();
        let (mut bits, mut count) = (0u32, 0);
        for symbol in text.bytes().filter(|&b| b != b'=') {
            let value = ALPHABET.iter().position(|&a| a == symbol).unwrap() as u32;
            bits = (bits << 6) | value;
            count += 6;
            if count >= 8 {
                count -= 8;
                bytes.push((bits >> count) as u8);
            }
        }
        bytes
    }

    fn run_pass(case: &Value, input: &[i32]) -> Vec<i32> {
        let mut output = vec![0x5A5A_5A5A; input.len()];
        let pass: Pass = match case["pass"].as_str().unwrap() {
            "idct4" => inv_txfm::idct4,
            "idct8" => inv_txfm::idct8,
            "idct16" => inv_txfm::idct16,
            "idct32" => inv_txfm::idct32,
            "iadst4" => inv_txfm::iadst4,
            "iadst8" => inv_txfm::iadst8,
            "iadst16" => inv_txfm::iadst16,
            name => panic!("unknown pass {name}"),
        };
        pass(input, &mut output);
        output
    }

    /// Runs a block case through the public entry points and returns the
    /// destination block as little-endian bytes, as the fixture stores it.
    fn run_block(simd: Simd, case: &Value, input: &[i32], dest: &[i64]) -> Vec<u8> {
        let n = field(case, "n") as usize;
        let stride = field(case, "stride") as usize;
        let eob = field(case, "eob") as usize;
        let tx_size = TxSize::ALL[n.trailing_zeros() as usize - 2];
        let tx_type = [
            TxType::DctDct,
            TxType::AdstDct,
            TxType::DctAdst,
            TxType::AdstAdst,
        ][field(case, "tx_type") as usize];
        let wht = case["kind"] == "wht";
        let block = (0..n * n).map(|i| i / n * stride + i % n);
        let mut dest: Vec<u8> = dest.iter().map(|&p| p as u8).collect();
        let mut pixels = BlockMut::new(&mut dest, 0, stride, n, n);
        if wht {
            iwht4x4_add(input, &mut pixels, eob);
        } else {
            inverse_transform_add(simd, tx_type, tx_size, input, &mut pixels, eob);
        }
        block.map(|i| dest[i]).collect()
    }

    /// Every 8-bit kernel selection and coefficient class matches the recorded
    /// output, including wrapped and saturated results, at the host's vector
    /// level and without vectors.
    #[test]
    fn transforms_match_the_recording() {
        let fixture = std::fs::read_to_string(FIXTURE).unwrap();
        let mut mismatches = Vec::new();
        let mut cases = 0;
        for line in fixture.lines() {
            let case: Value = serde_json::from_str(line).unwrap();
            if case["highbd"].as_bool().unwrap() {
                continue;
            }
            let (input, dest) = generate(&case);
            let matches = if case["kind"] == "pass" {
                let expected: Vec<i32> = case["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect();
                run_pass(&case, &input) == expected
            } else {
                let expected = base64(case["output"].as_str().unwrap());
                [Simd::Portable, Simd::detect()]
                    .into_iter()
                    .all(|simd| run_block(simd, &case, &input, &dest) == expected)
            };
            if !matches {
                mismatches.push(case["id"].as_str().unwrap().to_owned());
            }
            cases += 1;
        }
        assert!(cases > 90, "fixture has {cases} 8-bit cases");
        assert!(mismatches.is_empty(), "mismatched cases: {mismatches:?}");
    }
}
