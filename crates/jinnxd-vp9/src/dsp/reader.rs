//! Boolean (arithmetic) decoder for the compressed tile data.

use crate::luts::NORM;

/// Bits in the `value` window.
const BD_VALUE_SIZE: i32 = u64::BITS as i32;

/// Added to `count` once the input is exhausted, so reads past the end shift in
/// zeros without refilling; `has_error` detects that state.
const LOTS_OF_BITS: i32 = 0x4000_0000;

/// Decoder state over one partition of compressed data.
///
/// `value`, `count` and `range` are public because the token reader keeps them
/// in locals across a block and stores them back.
#[derive(Clone, Debug)]
pub(crate) struct Reader<'a> {
    pub value: u64,
    pub range: u32,
    /// Buffered bits beyond the top byte of `value`, minus 8.
    pub count: i32,
    data: &'a [u8],
    /// Next unread byte of `data`.
    position: usize,
}

impl<'a> Reader<'a> {
    /// Starts decoding `data` and reads the marker bit. A set marker bit is an
    /// invalid partition, which the tile setup reports as a failed bool decoder
    /// initialization.
    pub(crate) fn new(data: &'a [u8]) -> (Self, bool) {
        let mut reader = Self {
            value: 0,
            range: 255,
            count: -8,
            data,
            position: 0,
        };
        reader.fill();
        let marker = reader.read_bit() != 0;
        (reader, marker)
    }

    fn fill(&mut self) {
        let buffer = &self.data[self.position..];
        let mut value = self.value;
        let mut count = self.count;
        let bits_left = buffer.len() as u64 * 8;
        let mut shift = BD_VALUE_SIZE - 8 - (count + 8);
        let mut consumed = 0;

        if bits_left > BD_VALUE_SIZE as u64 {
            let bits = (shift & !7) + 8;
            let big_endian = u64::from_be_bytes(buffer[..8].try_into().unwrap());
            let nv = big_endian >> (BD_VALUE_SIZE - bits);
            count += bits;
            consumed = (bits >> 3) as usize;
            value = self.value | (nv << (shift & 7));
        } else {
            let bits_over = shift + 8 - bits_left as i32;
            let mut loop_end = 0;
            if bits_over >= 0 {
                count += LOTS_OF_BITS;
                loop_end = bits_over;
            }

            if bits_over < 0 || bits_left != 0 {
                while shift >= loop_end {
                    count += 8;
                    value |= (buffer[consumed] as u64) << shift;
                    consumed += 1;
                    shift -= 8;
                }
            }
        }

        self.position += consumed;
        self.value = value;
        self.count = count;
    }

    /// True once bits past the end of the data have been decoded.
    pub(crate) fn has_error(&self) -> bool {
        self.count > BD_VALUE_SIZE && self.count < LOTS_OF_BITS
    }

    /// Decodes one bool whose probability of being 0 is `prob / 256`.
    pub(crate) fn read(&mut self, prob: u8) -> i32 {
        let prob = prob as u32;
        let split = (self.range * prob + (256 - prob)) >> 8;

        if self.count < 0 {
            self.fill();
        }

        let mut value = self.value;
        let mut range = split;
        let mut bit = 0;
        let big_split = (split as u64) << (BD_VALUE_SIZE - 8);
        if value >= big_split {
            range = self.range - split;
            value -= big_split;
            bit = 1;
        }

        let shift = NORM[range as usize] as u32;
        self.range = range << shift;
        self.value = value << shift;
        self.count -= shift as i32;
        bit
    }

    fn read_bit(&mut self) -> i32 {
        self.read(128)
    }

    /// Walks `tree` from the root: positive entries are node indices, others are
    /// negated leaf symbols. `probs[node / 2]` is each node's probability.
    pub(crate) fn read_tree(&mut self, tree: &[i8], probs: &[u8]) -> i32 {
        let mut node = 0i8;
        loop {
            let index = node as usize;
            node = tree[index + self.read(probs[index >> 1]) as usize];
            if node <= 0 {
                return -(node as i32);
            }
        }
    }

    /// `read` on caller-held `value`, `count` and `range`. Refills go through the
    /// reader, which synchronizes `value` and `count` but leaves `self.range`
    /// stale until the caller stores its locals back.
    pub(crate) fn read_bool(
        &mut self,
        prob: u8,
        value: &mut u64,
        count: &mut i32,
        range: &mut u32,
    ) -> i32 {
        let prob = prob as u32;
        let split = (*range * prob + (256 - prob)) >> 8;
        let big_split = (split as u64) << (BD_VALUE_SIZE - 8);

        if *count < 0 {
            self.value = *value;
            self.count = *count;
            self.fill();
            *value = self.value;
            *count = self.count;
        }

        let bit = if *value >= big_split {
            *range -= split;
            *value -= big_split;
            1
        } else {
            *range = split;
            0
        };
        let shift = NORM[*range as usize] as u32;
        *range <<= shift;
        *value <<= shift;
        *count -= shift as i32;
        bit
    }

    /// Reads `n` bits with per-bit probabilities `probs`, most significant first.
    pub(crate) fn read_coeff(
        &mut self,
        probs: &[u8],
        n: usize,
        value: &mut u64,
        count: &mut i32,
        range: &mut u32,
    ) -> i32 {
        let mut val = 0;
        for &prob in &probs[..n] {
            val = (val << 1) | self.read_bool(prob, value, count, range);
        }
        val
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::luts::{
        INTER_MODE_TREE, INTRA_MODE_TREE, MV_CLASS_TREE, MV_FP_TREE, MV_JOINT_TREE, PARTITION_TREE,
        SEGMENT_TREE, SWITCHABLE_INTERP_TREE,
    };
    use crate::test_fixture::{ints, records};
    use serde_json::Value;

    fn bytes(value: &Value) -> Vec<u8> {
        ints(value).into_iter().map(|v| v as u8).collect()
    }

    fn tree(name: &str) -> &'static [i8] {
        match name {
            "intra_mode" => &INTRA_MODE_TREE,
            "inter_mode" => &INTER_MODE_TREE,
            "partition" => &PARTITION_TREE,
            "switchable_interp" => &SWITCHABLE_INTERP_TREE,
            "segment" => &SEGMENT_TREE,
            "mv_joint" => &MV_JOINT_TREE,
            "mv_class" => &MV_CLASS_TREE,
            "mv_fp" => &MV_FP_TREE,
            _ => panic!("unknown tree {name}"),
        }
    }

    #[test]
    fn decodes_streams_like_the_recording() {
        let mut cases = 0;
        for record in records("reader") {
            let id = record["id"].as_str().unwrap();
            let data = bytes(&record["data"]);
            let (mut r, marker) = Reader::new(&data);
            assert_eq!(marker, record["marker"].as_bool().unwrap(), "{id}");

            let mut results = Vec::new();
            for op in record["ops"].as_array().unwrap() {
                let name = op[0].as_str().unwrap();
                let result = match name {
                    "read" => r.read(op[1].as_u64().unwrap() as u8),
                    "bit" => r.read_bit(),
                    "literal" => (0..op[1].as_i64().unwrap() as i32)
                        .rev()
                        .fold(0, |literal, bit| literal | r.read_bit() << bit),
                    "tree" => r.read_tree(tree(op[1].as_str().unwrap()), &bytes(&op[2])),
                    "bool" | "coeff" => {
                        let (mut value, mut count, mut range) = (r.value, r.count, r.range);
                        let bit = if name == "bool" {
                            r.read_bool(
                                op[1].as_u64().unwrap() as u8,
                                &mut value,
                                &mut count,
                                &mut range,
                            )
                        } else {
                            let n = op[2].as_u64().unwrap() as usize;
                            r.read_coeff(&bytes(&op[1]), n, &mut value, &mut count, &mut range)
                        };
                        (r.value, r.count, r.range) = (value, count, range);
                        bit
                    }
                    "error" => r.has_error() as i32,
                    _ => panic!("unknown op {name}"),
                };
                results.push(result as i64);
            }

            assert_eq!(results, ints(&record["results"]), "{id}");
            assert_eq!(r.value, record["value"].as_u64().unwrap(), "{id}");
            assert_eq!(r.count as i64, record["count"].as_i64().unwrap(), "{id}");
            assert_eq!(r.range as u64, record["range"].as_u64().unwrap(), "{id}");
            cases += 1;
        }
        assert!(cases > 20);
    }
}
