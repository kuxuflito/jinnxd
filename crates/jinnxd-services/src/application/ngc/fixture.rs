//! Synthetic SDK dictionaries. No firmware word lists are included.
use flate2::{Compression, write::GzEncoder};
use std::io::Write;
fn u32_(out: &mut Vec<u8>, n: u32) {
    out.extend(n.to_le_bytes());
}
fn u64_(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}
fn array(out: &mut Vec<u8>, values: &[u32]) {
    u32_(out, values.len() as u32);
    for &v in values {
        u32_(out, v);
    }
}
fn bits(out: &mut Vec<u8>, length: usize, ones: &[usize]) {
    u32_(out, length as u32);
    let mut words = vec![0u32; length.div_ceil(32)];
    for &bit in ones {
        words[bit / 32] |= 1 << (bit % 32);
    }
    for word in words {
        u32_(out, word);
    }
}
fn rank(out: &mut Vec<u8>, length: usize, ones: &[usize]) {
    if length == 0 {
        return;
    }
    let mut total = 0u32;
    let mut base = 0u32;
    let mut rank0 = vec![0u32; length / 256 + 1];
    let mut rank1 = vec![0u8; length / 32 + 1];
    for word in 0..length.div_ceil(32) {
        if word % 8 == 0 {
            base = total;
            rank0[word / 8] = total;
        }
        rank1[word] = (total - base) as u8;
        total += ones.iter().filter(|&&i| i / 32 == word).count() as u32;
    }
    for value in rank0 {
        u32_(out, value);
    }
    out.extend(rank1);
}
fn select(out: &mut Vec<u8>, length: usize, ones: &[usize]) {
    let nonempty: Vec<_> = (0..length.div_ceil(32))
        .filter(|&word| ones.iter().any(|&i| i / 32 == word))
        .collect();
    let mut array_ = vec![0u32; nonempty.len()];
    let mut first = Vec::new();
    let mut second = Vec::new();
    let mut bit = 0;
    let mut runs = 0;
    let mut skipped = 0;
    for (i, &word) in nonempty.iter().enumerate() {
        if i == 0 || word != nonempty[i - 1] + 1 {
            first.push(i);
            array_[runs] = (word - i) as u32;
            runs += 1;
        }
        second.push(bit);
        bit += ones.iter().filter(|&&index| index / 32 == word).count();
        skipped += 1;
    }
    array(out, &array_);
    bits(out, skipped, &first);
    bits(out, bit, &second);
    rank(out, skipped, &first);
    rank(out, bit, &second);
}
fn sparse(out: &mut Vec<u8>, keys: &[u64]) {
    u64_(out, keys.len() as u64);
    u64_(out, keys.first().copied().unwrap_or(0));
    u64_(out, keys.last().copied().unwrap_or(0));
    u32_(out, keys.len() as u32);
    u32_(out, 8);
    let mut lows = vec![0; keys.len().div_ceil(4)];
    for (i, &key) in keys.iter().enumerate() {
        lows[i / 4] |= ((key & 255) as u32) << ((i % 4) * 8);
    }
    array(out, &lows);
    let ones: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| ((k >> 8) as usize) + i)
        .collect();
    let length = ones.last().map_or(0, |last| last + 1);
    bits(out, length, &ones);
    rank(out, length, &ones);
    select(out, length, &ones);
}
fn compressed(out: &mut Vec<u8>, values: &[u32]) {
    array(out, &[]);
    array(out, &[]);
    out.push(values.len() as u8);
    for &v in values {
        u32_(out, v);
    }
}
pub(super) fn empty() -> Vec<u8> {
    let mut out = Vec::new();
    compressed(&mut out, &[]);
    sparse(&mut out, &[]);
    compressed(&mut out, &[]);
    sparse(&mut out, &[]);
    u32_(&mut out, 1);
    sparse(&mut out, &[]);
    bits(&mut out, 2, &[0]);
    rank(&mut out, 2, &[0]);
    out.push(0);
    select(&mut out, 2, &[0]);
    out
}
pub(super) fn word(word: &[u8]) -> Vec<u8> {
    let stride = word.len() + 1;
    let mut nodes: Vec<_> = (1..=word.len())
        .map(|length| word[..length].to_vec())
        .collect();
    nodes.sort_by(|a, b| a.iter().rev().cmp(b.iter().rev()));
    let id = |prefix: &[u8]| {
        nodes
            .iter()
            .position(|node| node == prefix)
            .map_or(0, |index| index + 1)
    };
    let transitions: Vec<_> = nodes
        .iter()
        .map(|node| {
            u64::from(*node.last().unwrap()) * stride as u64 + id(&node[..node.len() - 1]) as u64
        })
        .collect();
    let mut out = Vec::new();
    compressed(&mut out, &[word.len() as u32]);
    sparse(&mut out, &[id(word) as u64]);
    compressed(&mut out, &[]);
    sparse(&mut out, &[]);
    u32_(&mut out, stride as u32);
    sparse(&mut out, &transitions);
    let ones: Vec<_> = std::iter::once(0)
        .chain((0..word.len()).map(|i| 2 * i + 1))
        .collect();
    let length = 2 * stride;
    bits(&mut out, length, &ones);
    rank(&mut out, length, &ones);
    out.push(0);
    select(&mut out, length, &ones);
    out
}
pub(super) fn bad() -> Vec<u8> {
    word(b"bad")
}
pub(super) fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}
