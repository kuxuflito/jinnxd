/// The process-local MT19937 stream that address placement draws from.
#[derive(Clone)]
pub(crate) struct AddressRandom(rand_mt::Mt);
impl AddressRandom {
    pub(crate) fn new(seed: u32) -> Self {
        Self(rand_mt::Mt::new(seed))
    }
    pub(crate) fn inclusive(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let bits = 64 - max.leading_zeros();
        let parts = if bits > 32 { 2 } else { 1 };
        let bits_per_part = bits / parts;
        let full_parts = parts - (bits - parts * bits_per_part);
        loop {
            let mut value = 0;
            for part in 0..parts {
                let count = bits_per_part + u32::from(part >= full_parts);
                let mask = u32::MAX >> (32 - count);
                value = (value << count) | u64::from(self.0.next_u32() & mask);
            }
            if value <= max {
                return value;
            }
        }
    }
}

/// The kernel random value, always zero.
pub(crate) fn generate_random() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_seed_matches_mt19937_and_zero_bound_draws_nothing() {
        let mut random = AddressRandom::new(0);
        assert_eq!(random.inclusive(0), 0);
        assert_eq!(
            (0..5)
                .map(|_| random.inclusive(u32::MAX as u64))
                .collect::<Vec<_>>(),
            [2357136044, 2546248239, 3071714933, 3626093760, 2588848963]
        );
    }
}
