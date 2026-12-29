//! A seeded subtractive pseudo-random ordering that selects the dictionary
//! training samples, so the same live set always trains on the same samples.

pub(super) fn order(count: usize) -> Vec<usize> {
    const MODULUS: i32 = i32::MAX;
    const SEED: i32 = 12345;
    const GOLDEN_RATIO: i32 = 161803398;
    let mut state = [0i32; 56];
    let mut previous = GOLDEN_RATIO - SEED;
    state[55] = previous;
    let mut current = 1;
    let mut position = 0;
    for _ in 1..55 {
        position = (position + 21) % 55;
        state[position] = current;
        current = previous - current;
        if current < 0 {
            current += MODULUS;
        }
        previous = state[position];
    }
    for _ in 0..4 {
        for index in 1..56 {
            state[index] -= state[1 + (index + 30) % 55];
            if state[index] < 0 {
                state[index] += MODULUS;
            }
        }
    }
    let mut next = 0;
    let mut next_pair = 21;
    let mut keyed: Vec<_> = (0..count)
        .map(|index| {
            next = next % 55 + 1;
            next_pair = next_pair % 55 + 1;
            let mut value = state[next] - state[next_pair];
            if value == MODULUS {
                value -= 1;
            }
            if value < 0 {
                value += MODULUS;
            }
            state[next] = value;
            (value, index)
        })
        .collect();
    keyed.sort_by_key(|&(value, _)| value);
    keyed.into_iter().map(|(_, index)| index).collect()
}
