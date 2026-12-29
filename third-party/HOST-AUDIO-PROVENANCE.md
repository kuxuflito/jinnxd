# Host intro audio provenance

The intro synthesizer uses equations from Chromium's Blink audio implementation:

| Local code | Chromium file and responsibility |
| --- | --- |
| `crates/jinnxd-host/src/intro/synth.rs`, `Biquad::update` | [`biquad.cc`](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/third_party/blink/renderer/platform/audio/biquad.cc), lowpass and bandpass coefficient equations |
| `crates/jinnxd-host/src/intro/synth.rs`, `Compressor` | [`dynamics_compressor.cc`](https://github.com/chromium/chromium/blob/main/third_party/blink/renderer/platform/audio/dynamics_compressor.cc), soft-knee curve, knee-slope search, constant-ratio segment and makeup gain |
| `crates/jinnxd-host/src/intro/reverb.rs`, `Reverb::new` | [`reverb.cc`](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/third_party/blink/renderer/platform/audio/reverb.cc), RMS normalization, minimum power and sample-rate calibration |

These links identify the equations and the notices verified on 2026-10-29;
they do not identify the revision first consulted when the Rust code was written.
The Rust compressor uses its own simplified attack/release envelope. The reverb
uses a gain calibration of `0.00125`; Chromium expresses its calibration as
`10^(-58/20)`. The FFT convolution, generated impulse response, score and
oscillator implementation are outside this attribution.

The file headers credit Google Inc. in 2010 (`biquad.cc`, `reverb.cc`) and
2011 (`dynamics_compressor.cc`) under three-clause redistribution terms.
[CHROMIUM-LICENSE.txt](host-audio/CHROMIUM-LICENSE.txt) reproduces each header's
copyright notice, conditions and disclaimer.
