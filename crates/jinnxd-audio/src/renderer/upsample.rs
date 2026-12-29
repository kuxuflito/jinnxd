//! Polyphase upsampling of 32 kHz quanta to the 48 kHz device rate.
use super::RenderFault;

const HISTORY: usize = 20;
const CENTER: usize = 9;

/// Windowed-sinc filter banks for phase offsets of 1/6 to 5/6:
/// `sinc(9 - i + offset) * blackman((9 - i + offset) / 20 + 0.5)` with a
/// Blackman window alpha of 0.18. Stored as the recorded single-precision
/// results so the host's `sin` and `cos` cannot change them.
const BANKS: [[u32; HISTORY]; 5] = [
    [
        0xb8b54e84, 0x3a0b5241, 0xbadf0c52, 0x3b8aa3a8, 0xbc148b61, 0x3c9065fd, 0xbd04edb1,
        0x3d75e6e0, 0xbe03d2fa, 0x3f742c88, 0x3e3de12c, 0xbd99f4c6, 0x3d226d05, 0xbcb1a53a,
        0x3c3b062e, 0xbbb52c74, 0x3b1a477a, 0xba55c93a, 0x393eae7b, 0xb650c5f9,
    ],
    [
        0xb8c2d250, 0x3a3eaa93, 0xbb22a90d, 0x3bd0d190, 0xbc64652f, 0x3ce0fe08, 0xbd5052af,
        0x3dbf6198, 0xbe444118, 0x3f52b6cb, 0x3ecfbff7, 0xbe1666b3, 0x3d9ba3f4, 0xbd2a564f,
        0x3cb51807, 0xbc326504, 0x3b9bd1a0, 0xbae170ab, 0x39e04762, 0xb7b8c121,
    ],
    [
        0xb87610a8, 0x3a2ac980, 0xbb1d009c, 0x3bd0c645, 0xbc697068, 0x3ce94e35, 0xbd599541,
        0x3dc71a8e, 0xbe456551, 0x3f2140e7, 0x3f2140e7, 0xbe456551, 0x3dc71a91, 0xbd599545,
        0x3ce94e40, 0xbc69706a, 0x3bd0c64c, 0xbb1d00a6, 0x3a2ac993, 0xb8761063,
    ],
    [
        0xb7b8c20a, 0x39e0475a, 0xbae1709e, 0x3b9bd1a0, 0xbc326508, 0x3cb51803, 0xbd2a564f,
        0x3d9ba3f2, 0xbe1666ae, 0x3ecfbff1, 0x3f52b6cd, 0xbe444118, 0x3dbf619a, 0xbd5052ab,
        0x3ce0fe0f, 0xbc64652a, 0x3bd0d193, 0xbb22a913, 0x3a3eaa8f, 0xb8c2d213,
    ],
    [
        0xb650c80b, 0x393eae4d, 0xba55c931, 0x3b1a4768, 0xbbb52c6d, 0x3c3b062a, 0xbcb1a536,
        0x3d226d03, 0xbd99f4cf, 0x3e3de12a, 0x3f742c88, 0xbe03d301, 0x3d75e6e2, 0xbd04edb1,
        0x3c906601, 0xbc148b65, 0x3b8aa3ae, 0xbadf0c68, 0x3a0b523a, 0xb8b54ea7,
    ],
];

/// Filter history of one upsampled channel, kept across quanta.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UpsamplerState {
    pub scale: f32,
    pub history: [f32; HISTORY],
    pub initialized: bool,
    pub phase: i32,
}

fn bank(index: usize) -> [f32; HISTORY] {
    BANKS[index - 1].map(f32::from_bits)
}

fn filter(bank: usize, history: &[f32; HISTORY]) -> f32 {
    super::arithmetic::dot20(&self::bank(bank), history)
}

impl UpsamplerState {
    fn next(&mut self, input: &mut std::slice::Iter<'_, f32>) -> Result<(), RenderFault> {
        let sample = *input
            .next()
            .ok_or(RenderFault::IndexRange("upsampler input"))?;
        self.history.copy_within(1.., 0);
        self.history[HISTORY - 1] = sample;
        Ok(())
    }

    /// Fills `output` from `input`. The input length selects the ratio when the
    /// state is first used: 40, 80 and 160 samples per quantum.
    pub(super) fn upsample(
        &mut self,
        output: &mut [f32],
        input: &[f32],
    ) -> Result<(), RenderFault> {
        if !self.initialized {
            self.scale = match input.len() {
                40 => 6.0,
                80 => 3.0,
                160 => 1.5,
                _ => return Err(RenderFault::IndexRange("upsampler sample count")),
            };
            self.initialized = true;
        }
        let mut input = input.iter();
        let (period, banks): (i32, &[usize]) = if self.scale == 6.0 {
            (6, &[0, 1, 2, 3, 4, 5])
        } else if self.scale == 3.0 {
            (3, &[0, 2, 4])
        } else {
            // Upsample by three, then decimate by two.
            (3, &[0, 4, 2])
        };
        for sample in output {
            let phase = self.phase as usize;
            *sample = if phase == 0 {
                self.next(&mut input)?;
                self.history[CENTER]
            } else {
                if self.scale == 1.5 && phase == 2 {
                    self.next(&mut input)?;
                }
                filter(banks[phase], &self.history)
            };
            self.phase = (self.phase + 1) % period;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::UpsamplerState;

    /// A 440 Hz sine upsampled from 32 kHz in 160-sample blocks follows the
    /// 48 kHz sine, delayed by 15 samples.
    #[test]
    fn upsampled_sine_follows_the_target_rate() {
        let sine = |rate: f32, sample: f32| {
            (440.0 / rate * sample * std::f32::consts::PI * 2.0).sin() * 0.5
        };
        let input: Vec<f32> = (0..32_100).map(|i| sine(32_000.0, i as f32)).collect();
        let mut output = vec![0.0; 48_100];
        let mut state = UpsamplerState::default();
        let mut consumed = 0;
        while consumed + 160 < 32_000 {
            let produced = consumed / 160 * 240;
            state
                .upsample(
                    &mut output[produced..produced + 240],
                    &input[consumed..consumed + 160],
                )
                .unwrap();
            consumed += 160;
        }
        let difference: f32 = (0..48_000)
            .map(|i| (sine(48_000.0, i as f32 - 15.0) - output[i]).abs())
            .sum::<f32>()
            / 48_000.0;
        assert!(difference < 0.02, "{difference}");
    }
}
