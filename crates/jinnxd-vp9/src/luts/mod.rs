//! Lookup tables: block geometry, scans, trees, probabilities, filter kernels
//! and quantizer steps.
//!
//! The values live in the generated [`data`] module; this module adds the
//! derived scan orders and the band translation lookup.

mod data;
#[cfg(test)]
mod flattened;

pub(crate) use data::*;

/// Coefficient scan of one transform size and type: position per scan index,
/// and the two previously decoded neighbors per index that form the token
/// context.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanOrder {
    pub scan: &'static [i16],
    pub(crate) neighbors: &'static [i16],
}

const fn order(scan: &'static [i16], neighbors: &'static [i16]) -> ScanOrder {
    ScanOrder { scan, neighbors }
}

/// Default scan per transform size.
pub(crate) static DEFAULT_SCAN_ORDERS: [ScanOrder; 4] = [
    order(&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NEIGHBORS),
    order(&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NEIGHBORS),
    order(&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NEIGHBORS),
    order(&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32_NEIGHBORS),
];

/// Scan per transform size and transform type (`TxType` order: DCT_DCT,
/// ADST_DCT, DCT_ADST, ADST_ADST); 32x32 always uses the default scan.
pub(crate) static SCAN_ORDERS: [[ScanOrder; 4]; 4] = [
    [
        order(&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NEIGHBORS),
        order(&ROW_SCAN_4X4, &ROW_SCAN_4X4_NEIGHBORS),
        order(&COL_SCAN_4X4, &COL_SCAN_4X4_NEIGHBORS),
        order(&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NEIGHBORS),
    ],
    [
        order(&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NEIGHBORS),
        order(&ROW_SCAN_8X8, &ROW_SCAN_8X8_NEIGHBORS),
        order(&COL_SCAN_8X8, &COL_SCAN_8X8_NEIGHBORS),
        order(&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NEIGHBORS),
    ],
    [
        order(&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NEIGHBORS),
        order(&ROW_SCAN_16X16, &ROW_SCAN_16X16_NEIGHBORS),
        order(&COL_SCAN_16X16, &COL_SCAN_16X16_NEIGHBORS),
        order(&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NEIGHBORS),
    ],
    [DEFAULT_SCAN_ORDERS[3]; 4],
];

/// Coefficient band per scan index for transform size index `tx_size`
/// (`TxSize`; 0 is 4x4).
pub(crate) fn band_translate(tx_size: u8) -> &'static [u8] {
    if tx_size == 0 {
        &COEFBAND_TRANS_4X4
    } else {
        &COEFBAND_TRANS_8X8_PLUS
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_fixture::records;
    use crate::types::{BlockSize, MotionVectorContext, PartitionContextPair, Position};

    /// Appends table elements in the recording's flattening order.
    pub(crate) trait Flatten {
        fn flatten(&self, values: &mut Vec<i64>);
    }

    macro_rules! scalar {
        ($($t:ty),*) => {$(
            impl Flatten for $t {
                fn flatten(&self, values: &mut Vec<i64>) {
                    values.push(*self as i64);
                }
            }
        )*};
    }

    scalar!(u8, i8, i16, i32, BlockSize, MotionVectorContext);

    impl Flatten for Position {
        fn flatten(&self, values: &mut Vec<i64>) {
            values.extend([self.row as i64, self.col as i64]);
        }
    }

    impl Flatten for PartitionContextPair {
        fn flatten(&self, values: &mut Vec<i64>) {
            values.extend([self.above as i64, self.left as i64]);
        }
    }

    impl<T: Flatten, const N: usize> Flatten for [T; N] {
        fn flatten(&self, values: &mut Vec<i64>) {
            self.iter().for_each(|x| x.flatten(values));
        }
    }

    #[test]
    fn tables_match_the_recording() {
        let mut compared = 0;
        for record in records("table") {
            let name = record["name"].as_str().unwrap();
            let expected: Vec<i64> = record["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            // Tables the decoder does not read are not generated.
            let Some(actual) = flattened::flattened(name) else {
                continue;
            };
            assert_eq!(actual, expected, "{name}");
            compared += 1;
        }
        assert_eq!(compared, 52);
    }

    #[test]
    fn scan_orders_pair_scans_with_their_neighbors() {
        for (size, orders) in SCAN_ORDERS.iter().enumerate() {
            for order in orders {
                assert_eq!(order.scan.len(), 16 << (2 * size));
                assert_eq!(order.neighbors.len(), 2 * (order.scan.len() + 1));
            }
        }
        assert_eq!(band_translate(0).len(), 16);
        assert_eq!(band_translate(3)[21..].iter().copied().max(), Some(5));
    }
}
