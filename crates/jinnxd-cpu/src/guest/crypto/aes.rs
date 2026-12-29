//! AES byte transforms with compile-time substitution tables.
const fn multiply(mut a: u8, mut b: u8) -> u8 {
    let mut result = 0;
    let mut bit = 0;
    while bit < 8 {
        if b & 1 != 0 {
            result ^= a;
        }
        a = (a << 1) ^ if a & 128 != 0 { 0x1b } else { 0 };
        b >>= 1;
        bit += 1;
    }
    result
}
const fn tables() -> ([u8; 256], [u8; 256]) {
    let mut forward = [0; 256];
    let mut inverse = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut reciprocal = 0;
        if index != 0 {
            let mut power = index as u8;
            let mut exponent = 254;
            reciprocal = 1;
            while exponent != 0 {
                if exponent & 1 != 0 {
                    reciprocal = multiply(reciprocal, power);
                }
                power = multiply(power, power);
                exponent >>= 1;
            }
        }
        let value = reciprocal
            ^ reciprocal.rotate_left(1)
            ^ reciprocal.rotate_left(2)
            ^ reciprocal.rotate_left(3)
            ^ reciprocal.rotate_left(4)
            ^ 0x63;
        forward[index] = value;
        inverse[value as usize] = index as u8;
        index += 1;
    }
    (forward, inverse)
}
const TABLES: ([u8; 256], [u8; 256]) = tables();

pub(crate) fn round(d: [u8; 16], n: [u8; 16], decrypt: bool) -> [u8; 16] {
    let mut result = [0; 16];
    let table = if decrypt { &TABLES.1 } else { &TABLES.0 };
    for column in 0..4 {
        for row in 0..4 {
            let source_column = if decrypt {
                (column + 4 - row) % 4
            } else {
                (column + row) % 4
            };
            let source = source_column * 4 + row;
            result[column * 4 + row] = table[usize::from(d[source] ^ n[source])];
        }
    }
    result
}

const fn multiples(factor: u8) -> [u8; 256] {
    let mut values = [0; 256];
    let mut i = 0;
    while i < 256 {
        values[i] = multiply(i as u8, factor);
        i += 1;
    }
    values
}
const MUL2: [u8; 256] = multiples(2);
const MUL3: [u8; 256] = multiples(3);
const MUL9: [u8; 256] = multiples(9);
const MUL11: [u8; 256] = multiples(11);
const MUL13: [u8; 256] = multiples(13);
const MUL14: [u8; 256] = multiples(14);

pub(crate) fn mix_columns(n: [u8; 16], inverse: bool) -> [u8; 16] {
    let mut result = [0; 16];
    for column in 0..4 {
        let start = column * 4;
        let [a, b, c, d] = std::array::from_fn(|i| usize::from(n[start + i]));
        let output = if inverse {
            [
                MUL14[a] ^ MUL11[b] ^ MUL13[c] ^ MUL9[d],
                MUL9[a] ^ MUL14[b] ^ MUL11[c] ^ MUL13[d],
                MUL13[a] ^ MUL9[b] ^ MUL14[c] ^ MUL11[d],
                MUL11[a] ^ MUL13[b] ^ MUL9[c] ^ MUL14[d],
            ]
        } else {
            [
                MUL2[a] ^ MUL3[b] ^ c as u8 ^ d as u8,
                a as u8 ^ MUL2[b] ^ MUL3[c] ^ d as u8,
                a as u8 ^ b as u8 ^ MUL2[c] ^ MUL3[d],
                MUL3[a] ^ b as u8 ^ c as u8 ^ MUL2[d],
            ]
        };
        result[start..start + 4].copy_from_slice(&output);
    }
    result
}
