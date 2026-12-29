use super::HostCapabilities;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FixedFunctionAttributes {
    input: [Option<u8>; 16],
    output: [Option<u8>; 16],
    output_used: u32,
    next_uses_fixed: bool,
    first: usize,
}

impl FixedFunctionAttributes {
    pub(crate) fn new(
        input: u32,
        output: u32,
        next_uses_fixed: bool,
        host: &HostCapabilities,
    ) -> Self {
        fn locations(mut used: u32) -> [Option<u8>; 16] {
            std::array::from_fn(|_| {
                let location = (!used).trailing_zeros();
                if location == 32 {
                    return None;
                }
                used |= 1 << location;
                Some(location as u8)
            })
        }
        Self {
            input: locations(input),
            output: locations(output),
            output_used: output,
            next_uses_fixed,
            first: usize::from(!host.layer_vertex_tessellation),
        }
    }

    pub(crate) fn map(&self, offset: u16, output: bool) -> Option<u16> {
        let index = match offset {
            0x2e8 => self.first,
            0x280..=0x2bf => self.first + 1 + usize::from((offset - 0x280) / 16),
            0x300..=0x39f => self.first + 5 + usize::from((offset - 0x300) / 16),
            _ => return Some(offset),
        };
        let locations = if output { &self.output } else { &self.input };
        locations[index]
            .filter(|&location| location < 16)
            .map(|location| 0x80 + u16::from(location) * 16 + (offset & 15))
    }

    pub(crate) fn output_used(&self, offset: u16) -> bool {
        !self.next_uses_fixed
            || !(0x80..0x280).contains(&offset)
            || self.output_used & (1 << ((offset - 0x80) / 16)) != 0
    }

    pub(crate) fn layer_location(&self, output: bool) -> Option<u8> {
        (if output {
            self.output[0]
        } else {
            self.input[0]
        })
        .filter(|&location| location < 16)
    }

    /// The output locations of every fixed-function attribute.
    pub(crate) fn output_locations(&self) -> u32 {
        self.output
            .iter()
            .flatten()
            .filter(|&&location| location < 16)
            .fold(0, |mask, &location| mask | 1 << location)
    }

    pub(crate) fn initialized_outputs(&self) -> impl Iterator<Item = u8> + '_ {
        self.output[self.first..self.first + 15]
            .iter()
            .copied()
            .map_while(|location| location)
    }
}

pub(crate) fn ipa_fixed(offset: u16) -> bool {
    offset == 0x2e8 || (0x280..0x2c0).contains(&offset) || (0x300..0x3a0).contains(&offset)
}

pub(crate) fn ipa_default(offset: u16) -> Option<u32> {
    (0x2a0..0x2c0)
        .contains(&offset)
        .then_some(if (offset >> 2) & 3 == 3 {
            1f32.to_bits()
        } else {
            0
        })
}
