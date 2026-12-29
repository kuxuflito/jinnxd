use super::Sha1Function;

fn words(bytes: [u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}
fn bytes(words: [u32; 4]) -> [u8; 16] {
    let mut result = [0; 16];
    for (chunk, word) in result.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    result
}
fn choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}
fn majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

pub(crate) fn sha1(d: [u8; 16], n: [u8; 16], m: [u8; 16], function: Sha1Function) -> [u8; 16] {
    let mut d = words(d);
    let mut e = words(n)[0];
    for w in words(m) {
        let f = match function {
            Sha1Function::Choose => choose(d[1], d[2], d[3]),
            Sha1Function::Majority => majority(d[1], d[2], d[3]),
            Sha1Function::Parity => d[1] ^ d[2] ^ d[3],
        };
        let a = e
            .wrapping_add(d[0].rotate_left(5))
            .wrapping_add(f)
            .wrapping_add(w);
        e = d[3];
        d = [a, d[0], d[1].rotate_left(30), d[2]];
    }
    bytes(d)
}
pub(crate) fn sha1_schedule0(d: [u8; 16], n: [u8; 16], m: [u8; 16]) -> [u8; 16] {
    let d = words(d);
    let n = words(n);
    let m = words(m);
    let shifted = [d[2], d[3], n[0], n[1]];
    bytes(std::array::from_fn(|i| shifted[i] ^ d[i] ^ m[i]))
}
pub(crate) fn sha1_schedule1(d: [u8; 16], n: [u8; 16]) -> [u8; 16] {
    let d = words(d);
    let n = words(n);
    let t = [d[0] ^ n[1], d[1] ^ n[2], d[2] ^ n[3], d[3]];
    bytes([
        t[0].rotate_left(1),
        t[1].rotate_left(1),
        t[2].rotate_left(1),
        t[3].rotate_left(1) ^ t[0].rotate_left(2),
    ])
}
pub(crate) fn sha256(d: [u8; 16], n: [u8; 16], m: [u8; 16], part2: bool) -> [u8; 16] {
    let (mut x, mut y) = if part2 {
        (words(n), words(d))
    } else {
        (words(d), words(n))
    };
    for w in words(m) {
        let sigma1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
        let sigma0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
        let t1 = y[3]
            .wrapping_add(sigma1)
            .wrapping_add(choose(y[0], y[1], y[2]))
            .wrapping_add(w);
        let a = t1
            .wrapping_add(sigma0)
            .wrapping_add(majority(x[0], x[1], x[2]));
        let e = t1.wrapping_add(x[3]);
        x = [a, x[0], x[1], x[2]];
        y = [e, y[0], y[1], y[2]];
    }
    bytes(if part2 { y } else { x })
}
fn small_sigma0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}
fn small_sigma1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}
pub(crate) fn sha256_schedule0(d: [u8; 16], n: [u8; 16]) -> [u8; 16] {
    let d = words(d);
    let n = words(n);
    bytes(std::array::from_fn(|i| {
        d[i].wrapping_add(small_sigma0(if i < 3 { d[i + 1] } else { n[0] }))
    }))
}
pub(crate) fn sha256_schedule1(d: [u8; 16], n: [u8; 16], m: [u8; 16]) -> [u8; 16] {
    let d = words(d);
    let n = words(n);
    let m = words(m);
    let mut result = [0; 4];
    for i in 0..4 {
        let sigma = small_sigma1(if i < 2 { m[i + 2] } else { result[i - 2] });
        let next = if i < 3 { n[i + 1] } else { m[0] };
        result[i] = d[i].wrapping_add(next).wrapping_add(sigma);
    }
    bytes(result)
}
