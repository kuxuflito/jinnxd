//! The intro's score, synthesized on its own thread and played through the
//! host's audio output. Every voice
//! feeds a dry bus and a send into a long reverb, and both pass through a
//! soft compressor. A missing output device leaves the intro silent.
use super::{
    reverb::{self, BLOCK, Reverb},
    synth::{Biquad, Compressor, Event, Noise, Oscillator, Param, Response, SAMPLE_RATE, Wave},
};
use jinnxd_audio::{
    device::{DirectOutput, PlaybackControl},
    native::NativePlayback,
};
use std::{
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread,
    time::{Duration, Instant},
};

const BUS_GAIN: f64 = 0.9;
const WET_GAIN: f64 = 0.55;
/// Frames rendered ahead of playback.
const LEAD: u64 = 3 * BLOCK as u64;
const QUEUE: usize = 4 * BLOCK;
const POLL: Duration = Duration::from_millis(5);
/// How long a filtered voice rings after its source stops.
const RING: f64 = 0.1;
/// The drone a hold sustains: the score's D2, quieter and darker.
const HOLD_FREQUENCY: f64 = 73.4;
const HOLD_GAIN: f64 = 0.02;
const HOLD_CUTOFF: f64 = 260.0;
const HOLD_ATTACK: f64 = 1.5;
/// How long the sound takes to fade out once a held intro hands over.
const FADE: f64 = 1.5;

enum Source {
    Oscillators {
        oscillators: Vec<Oscillator>,
        frequency: Param,
    },
    /// A noise buffer played once.
    Noise { noise: Noise },
}

struct Voice {
    start: f64,
    /// When the source stops; the filter and gain still run for `RING`.
    stop: f64,
    source: Source,
    filter: Option<(Biquad, Param)>,
    gain: Param,
    dry: f64,
    send: f64,
}

impl Voice {
    fn next(&mut self, time: f64) -> f64 {
        let raw = if time < self.stop {
            match &mut self.source {
                Source::Oscillators {
                    oscillators,
                    frequency,
                } => {
                    let frequency = frequency.at(time);
                    oscillators.iter_mut().map(|o| o.next(frequency)).sum()
                }
                Source::Noise { noise } => noise.next(),
            }
        } else {
            0.0
        };
        let filtered = match &mut self.filter {
            Some((biquad, frequency)) => biquad.next(raw, frequency.at(time)),
            None => raw,
        };
        filtered * self.gain.at(time)
    }
}

/// An exponential attack, a hold and an exponential release.
fn envelope(start: f64, peak: f64, attack: f64, hold: f64, release: f64) -> Param {
    Param::new(
        1.0,
        vec![
            Event::Set {
                time: start,
                value: 0.0001,
            },
            Event::Exponential {
                time: start + attack,
                value: peak,
            },
            Event::Set {
                time: start + attack + hold,
                value: peak,
            },
            Event::Exponential {
                time: start + attack + hold + release,
                value: 0.0001,
            },
        ],
    )
}

fn set_then_exponential(start: f64, from: f64, end: f64, to: f64) -> Vec<Event> {
    vec![
        Event::Set {
            time: start,
            value: from,
        },
        Event::Exponential {
            time: end,
            value: to,
        },
    ]
}

/// Every voice scheduled so far, mixed into blocks of output.
struct Score {
    voices: Vec<Voice>,
    /// Frames rendered.
    rendered: u64,
    noise_seeds: u64,
    reverb: Reverb,
    compressor: Compressor,
    /// When the last voice and the reverb's tail fall silent.
    end: f64,
    /// When the fade-out of everything began.
    fade: Option<f64>,
}

impl Score {
    /// Schedules the opening score from the start of the intro.
    fn new() -> Self {
        let mut score = Self {
            voices: Vec::new(),
            rendered: 0,
            noise_seeds: 0,
            reverb: Reverb::new(),
            compressor: Compressor::new(),
            end: 0.0,
            fade: None,
        };
        score.sub(36.7, 0.2, 8.0, 0.22); // D1 pressure
        score.drone(73.4, 0.6, 7.5, 0.05, 380.0); // D2
        score.drone(110.0, 1.6, 6.5, 0.03, 300.0); // A2: the fifth
        score.drone(103.8, 3.0, 4.0, 0.018, 260.0); // G#2 against it: the tritone
        score.swell(1.0, 3.2, 0.07, 180.0, 1400.0); // smoke rising into the reveal
        score.gong(55.0, 4.2, 0.16); // low strike on the light sweep
        score.thud(5.15, 0.16); // the jinx
        score
    }

    fn time(&self) -> f64 {
        self.rendered as f64 / SAMPLE_RATE
    }

    /// Schedules the exit score from the next output block.
    fn exit(&mut self) {
        let now = self.time();
        self.swell(now, 1.4, 0.06, 2000.0, 200.0); // falling exhale
        self.sub(29.1, now, 2.6, 0.25); // deep settle
        self.gong(41.2, now + 0.25, 0.07);
    }

    /// From the next block on: the low drone rises to a quiet level and
    /// holds until the fade.
    fn sustain(&mut self) {
        let start = self.time();
        self.add(Voice {
            start,
            stop: f64::INFINITY,
            source: Source::Oscillators {
                oscillators: [-7.0, 0.0, 6.0]
                    .map(|cents| Oscillator::new(Wave::Sawtooth, cents))
                    .into(),
                frequency: Param::constant(HOLD_FREQUENCY),
            },
            filter: Some((
                Biquad::new(Response::Lowpass { resonance: 1.0 }),
                Param::constant(HOLD_CUTOFF),
            )),
            gain: Param::new(
                1.0,
                set_then_exponential(start, 0.0001, start + HOLD_ATTACK, HOLD_GAIN),
            ),
            dry: 0.7,
            send: 0.5,
        });
    }

    /// Fades everything out over `FADE` from the next block on; the score
    /// then ends.
    fn fade(&mut self) {
        let now = self.time();
        self.fade = Some(now);
        self.end = now + FADE;
    }

    /// The fade's gain at `time`.
    fn faded(&self, time: f64) -> f64 {
        self.fade.map_or(1.0, |fade| {
            let left = (1.0 - (time - fade) / FADE).clamp(0.0, 1.0);
            left * left
        })
    }

    fn add(&mut self, voice: Voice) {
        self.end = self.end.max(voice.stop + RING + reverb::LENGTH);
        self.voices.push(voice);
    }

    fn noise(&mut self) -> Noise {
        self.noise_seeds += 1;
        Noise::new(self.noise_seeds)
    }

    /// Detuned sawtooths through an opening lowpass: slow beating.
    fn drone(&mut self, frequency: f64, start: f64, length: f64, gain: f64, cutoff: f64) {
        self.add(Voice {
            start,
            stop: start + length + 0.2,
            source: Source::Oscillators {
                oscillators: [-7.0, 0.0, 6.0]
                    .map(|cents| Oscillator::new(Wave::Sawtooth, cents))
                    .into(),
                frequency: Param::constant(frequency),
            },
            filter: Some((
                Biquad::new(Response::Lowpass { resonance: 1.0 }),
                Param::new(
                    cutoff,
                    vec![
                        Event::Set {
                            time: start,
                            value: cutoff * 0.4,
                        },
                        Event::Linear {
                            time: start + length * 0.6,
                            value: cutoff,
                        },
                    ],
                ),
            )),
            gain: envelope(start, gain, length * 0.35, length * 0.35, length * 0.3),
            dry: 0.7,
            send: 0.5,
        });
    }

    fn sub(&mut self, frequency: f64, start: f64, length: f64, gain: f64) {
        self.add(Voice {
            start,
            stop: start + length + 0.1,
            source: Source::Oscillators {
                oscillators: vec![Oscillator::new(Wave::Sine, 0.0)],
                frequency: Param::new(
                    frequency,
                    set_then_exponential(start, frequency * 1.03, start + length * 0.5, frequency),
                ),
            },
            filter: None,
            gain: envelope(start, gain, length * 0.3, length * 0.4, length * 0.3),
            dry: 0.9,
            send: 0.2,
        });
    }

    /// Band-passed noise sweeping between two frequencies: rising air.
    fn swell(&mut self, start: f64, length: f64, gain: f64, from: f64, to: f64) {
        let noise = self.noise();
        let mut events = set_then_exponential(start, 0.0001, start + length * 0.95, gain);
        events.push(Event::Exponential {
            time: start + length,
            value: 0.0001,
        });
        self.add(Voice {
            start,
            stop: start + (SAMPLE_RATE * length).floor() / SAMPLE_RATE,
            source: Source::Noise { noise },
            filter: Some((
                Biquad::new(Response::Bandpass { q: 1.4 }),
                Param::new(from, set_then_exponential(start, from, start + length, to)),
            )),
            gain: Param::new(1.0, events),
            dry: 0.5,
            send: 0.9,
        });
    }

    /// An inharmonic metallic strike.
    fn gong(&mut self, frequency: f64, start: f64, gain: f64) {
        let partials = [
            (1.0, 1.0),
            (2.76, 0.5),
            (5.40, 0.28),
            (8.93, 0.14),
            (1.51, 0.35),
        ];
        for (index, (ratio, amplitude)) in partials.into_iter().enumerate() {
            let index = index as f64;
            let mut events = set_then_exponential(start, 0.0001, start + 0.01, gain * amplitude);
            events.push(Event::Exponential {
                time: start + 5.5 / (1.0 + index * 0.6),
                value: 0.0001,
            });
            self.add(Voice {
                start,
                stop: start + 6.0,
                source: Source::Oscillators {
                    oscillators: vec![Oscillator::new(Wave::Sine, index * 3.0)],
                    frequency: Param::constant(frequency * ratio),
                },
                filter: None,
                gain: Param::new(1.0, events),
                dry: 0.5,
                send: 1.0,
            });
        }
    }

    /// The jinx: a soft falling pulse under four muffled noise chops.
    fn thud(&mut self, start: f64, gain: f64) {
        let mut pulse = set_then_exponential(start, 0.0001, start + 0.03, gain);
        pulse.push(Event::Exponential {
            time: start + 0.5,
            value: 0.0001,
        });
        self.add(Voice {
            start,
            stop: start + 0.6,
            source: Source::Oscillators {
                oscillators: vec![Oscillator::new(Wave::Sine, 0.0)],
                frequency: Param::new(
                    140.0,
                    set_then_exponential(start, 140.0, start + 0.35, 70.0),
                ),
            },
            filter: None,
            gain: Param::new(1.0, pulse),
            dry: 0.6,
            send: 0.5,
        });
        let mut chops = vec![Event::Set {
            time: start,
            value: 0.0001,
        }];
        for (index, offset) in [0.0, 0.05, 0.09, 0.15].into_iter().enumerate() {
            let peak = gain * 0.9 * (1.0 - index as f64 * 0.2);
            chops.push(Event::Target {
                time: start + offset,
                target: peak,
                constant: 0.006,
            });
            chops.push(Event::Target {
                time: start + offset + 0.025,
                target: 0.0001,
                constant: 0.01,
            });
        }
        let noise = self.noise();
        self.add(Voice {
            start,
            stop: start + (SAMPLE_RATE * 0.24).floor() / SAMPLE_RATE,
            source: Source::Noise { noise },
            filter: Some((
                Biquad::new(Response::Bandpass { q: 1.2 }),
                Param::constant(700.0),
            )),
            gain: Param::new(1.0, chops),
            dry: 0.6,
            send: 0.5,
        });
    }

    fn finished(&self) -> bool {
        self.time() >= self.end
    }

    /// The next block, as interleaved stereo PCM16.
    fn render(&mut self) -> Vec<i16> {
        let mut dry = [0.0f64; BLOCK];
        let mut send = [0.0f32; BLOCK];
        for (index, (dry, send)) in dry.iter_mut().zip(&mut send).enumerate() {
            let time = (self.rendered + index as u64) as f64 / SAMPLE_RATE;
            let (mut bus, mut wet) = (0.0, 0.0);
            for voice in &mut self.voices {
                if time >= voice.start && time < voice.stop + RING {
                    let output = voice.next(time);
                    bus += output * voice.dry;
                    wet += output * voice.send;
                }
            }
            *dry = bus * BUS_GAIN;
            *send = (wet * WET_GAIN) as f32;
        }
        let mut reverberated = [[0.0f32; 2]; BLOCK];
        self.reverb.process(&send, &mut reverberated);
        self.rendered += BLOCK as u64;
        let now = self.time();
        self.voices.retain(|voice| voice.stop + RING > now);
        let mut pcm = Vec::with_capacity(2 * BLOCK);
        let first = self.rendered - BLOCK as u64;
        for (index, (&dry, wet)) in dry.iter().zip(reverberated).enumerate() {
            let gain = self.faded((first + index as u64) as f64 / SAMPLE_RATE);
            let mixed = self.compressor.next([
                (dry + f64::from(wet[0])) * gain,
                (dry + f64::from(wet[1])) * gain,
            ]);
            pcm.extend(mixed.map(|v| (v.clamp(-1.0, 1.0) * f64::from(i16::MAX)).round() as i16));
        }
        pcm
    }
}

enum Cue {
    /// The intro's first frame, at this instant.
    Begin(Instant),
    Exit,
    /// The intro holds while a game loads: the drone sustains.
    Hold,
    /// The held intro hands over: everything fades out.
    Fade,
    /// Another game starts: the sound ends at once.
    Stop,
}

/// The intro's sound thread. It plays the score from the first frame, adds
/// the exit's voices when the exit begins, or sustains a drone through a
/// hold and fades out when the hold ends. It ends by itself once the exit's
/// reverb tail or the fade has played out, or once the score has played out
/// and the intro has gone without an exit; a sustained drone fades out when
/// the intro goes without handing over. `stop` ends it at once.
pub(crate) struct Sound {
    cues: Sender<Cue>,
}

impl Sound {
    pub(super) fn start() -> Option<Self> {
        let (cues, received) = mpsc::channel();
        match thread::Builder::new()
            .name("intro-sound".into())
            .spawn(move || play(received))
        {
            Ok(_) => Some(Self { cues }),
            Err(error) => {
                log::warn!(target: "Audio", "Intro sound unavailable: {error}");
                None
            }
        }
    }

    pub(super) fn begin(&self, at: Instant) {
        self.cue(Cue::Begin(at));
    }

    pub(super) fn exit(&self) {
        self.cue(Cue::Exit);
    }

    pub(super) fn hold(&self) {
        self.cue(Cue::Hold);
    }

    pub(super) fn fade(&self) {
        self.cue(Cue::Fade);
    }

    pub(crate) fn stop(self) {
        self.cue(Cue::Stop);
    }

    fn cue(&self, cue: Cue) {
        // The thread ends early only when it cannot open an output.
        if self.cues.send(cue).is_err() {
            log::debug!(target: "Audio", "Intro sound already ended");
        }
    }
}

fn play(cues: Receiver<Cue>) {
    let playback = match NativePlayback::open(2, QUEUE) {
        Ok(playback) => playback,
        Err(error) => {
            log::warn!(target: "Audio", "Intro sound unavailable: {error}");
            return;
        }
    };
    if let Err(error) = playback.start() {
        log::warn!(target: "Audio", "Intro sound unavailable: {error}");
        return;
    }
    // The intro ended before its first frame: nothing to play.
    let Ok(Cue::Begin(began)) = cues.recv() else {
        return;
    };
    let mut score = Score::new();
    // The output opened after the first frame: catch up with the picture.
    let behind = began.elapsed().as_secs_f64();
    while score.time() + BLOCK as f64 / SAMPLE_RATE <= behind {
        score.render();
    }
    let mut queued = 0u64;
    let mut exited = false;
    let mut held = false;
    loop {
        let cue = if score.finished() && playback.consumed_frames() >= queued {
            if exited {
                return;
            }
            // Played out before the picture reached its exit (a slow
            // renderer): the exit's voices start from silence when it does.
            match cues.recv() {
                Ok(cue) => Some(cue),
                Err(_) => return,
            }
        } else {
            match cues.try_recv() {
                Ok(cue) => Some(cue),
                // The intro went while the drone sustains: it fades out.
                Err(TryRecvError::Disconnected) if held && !exited => Some(Cue::Fade),
                Err(_) => None,
            }
        };
        match cue {
            Some(Cue::Exit) => {
                score.exit();
                exited = true;
            }
            Some(Cue::Hold) => {
                score.sustain();
                held = true;
            }
            Some(Cue::Fade) => {
                score.fade();
                exited = true;
            }
            Some(Cue::Stop) => return,
            Some(Cue::Begin(_)) | None => {}
        }
        while !score.finished() && queued - playback.consumed_frames().min(queued) < LEAD {
            if playback.append_pcm16(&score.render(), 2).is_err() {
                return;
            }
            queued += BLOCK as u64;
        }
        thread::sleep(POLL);
    }
}
