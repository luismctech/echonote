//! Acoustic echo cancellation for Mixed capture.
//!
//! With speakers instead of headphones the microphone also picks up the
//! remote voices the system plays. The system-audio stream is the exact
//! signal that went to the speakers, so it is the far-end reference: the
//! canceller removes its echo from the microphone before the two are mixed.

use sonora::config::EchoCanceller as Aec3;
use sonora::{AudioProcessing, Config, StreamConfig};
use tracing::warn;

/// WebRTC AEC3 (through `sonora`) on 16 kHz mono, 10 ms frames.
///
/// Only the echo canceller runs, with the high-pass filter it enforces;
/// noise suppression and gain control stay off because they reshape the
/// voice Whisper transcribes. A processing error leaves the frame as it
/// was: the session keeps its microphone even if cancellation fails.
pub struct EchoCanceller {
    apm: AudioProcessing,
    out: Vec<f32>,
}

impl EchoCanceller {
    /// Sample rate of both streams.
    pub const RATE_HZ: u32 = 16_000;
    /// Samples per frame: 10 ms at [`Self::RATE_HZ`].
    pub const FRAME: usize = Self::RATE_HZ as usize / 100;

    /// `delay_hint_ms` is how far the echo in the capture trails the same
    /// audio in the render stream; AEC3 refines it with its own estimator.
    #[must_use]
    pub fn new(delay_hint_ms: i32) -> Self {
        let stream = StreamConfig::new(Self::RATE_HZ, 1);
        let mut apm = AudioProcessing::builder()
            .config(Config {
                echo_canceller: Some(Aec3::default()),
                ..Config::default()
            })
            .capture_config(stream)
            .render_config(stream)
            .build();
        if let Err(e) = apm.set_stream_delay_ms(delay_hint_ms) {
            warn!(delay_hint_ms, error = ?e, "echo canceller delay hint out of range; clamped");
        }
        Self {
            apm,
            out: vec![0.0; Self::FRAME],
        }
    }

    /// Feeds one frame of the far end (`render`) and replaces `capture`
    /// with its echo-cancelled version. Both must be [`Self::FRAME`]
    /// samples; other sizes are left untouched.
    pub fn process(&mut self, render: &[f32], capture: &mut [f32]) {
        if render.len() != Self::FRAME || capture.len() != Self::FRAME {
            return;
        }
        if let Err(e) = self
            .apm
            .process_render_f32(&[render], &mut [&mut self.out[..]])
        {
            warn!(error = ?e, "echo canceller rejected a render frame");
            return;
        }
        match self
            .apm
            .process_capture_f32(&[&*capture], &mut [&mut self.out[..]])
        {
            Ok(()) => capture.copy_from_slice(&self.out),
            Err(e) => warn!(error = ?e, "echo canceller rejected a capture frame"),
        }
    }

    /// Echo return loss enhancement (dB removed), once AEC3 reports it.
    #[must_use]
    pub fn erle_db(&self) -> Option<f64> {
        self.apm.statistics().echo_return_loss_enhancement
    }

    /// Echo delay AEC3 currently uses, once it has found one.
    #[must_use]
    pub fn delay_ms(&self) -> Option<i32> {
        self.apm.statistics().delay_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: usize = EchoCanceller::FRAME;
    const RATE: usize = EchoCanceller::RATE_HZ as usize;

    /// Deterministic white noise in [-amp, amp].
    fn noise(seed: u32, len: usize, amp: f32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn tone(hz: f32, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * hz * std::f32::consts::TAU / RATE as f32).sin() * amp)
            .collect()
    }

    /// `x` delayed by `ms` and scaled by `gain` (a speaker-to-mic path).
    fn echo_of(x: &[f32], ms: usize, gain: f32) -> Vec<f32> {
        let lag = RATE * ms / 1000;
        (0..x.len())
            .map(|i| if i >= lag { x[i - lag] * gain } else { 0.0 })
            .collect()
    }

    fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    /// Runs the canceller frame by frame; returns the cleaned capture.
    fn run(aec: &mut EchoCanceller, render: &[f32], capture: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(capture.len());
        for (r, c) in render
            .as_chunks::<FRAME>()
            .0
            .iter()
            .zip(capture.as_chunks::<FRAME>().0)
        {
            let mut frame = c.to_vec();
            aec.process(r, &mut frame);
            out.extend_from_slice(&frame);
        }
        out
    }

    fn energy_db(x: &[f32]) -> f64 {
        let e = x.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / x.len() as f64;
        10.0 * (e + 1e-12).log10()
    }

    /// Amplitude of the `hz` component of `x` (Goertzel), phase-blind:
    /// the enforced high-pass filter shifts phase without changing level.
    fn amplitude_at(x: &[f32], hz: f32) -> f64 {
        let w = f64::from(hz) * std::f64::consts::TAU / RATE as f64;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for v in x {
            let s0 = f64::from(*v) + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - coeff * s1 * s2).sqrt() * 2.0 / x.len() as f64
    }

    /// Energy of the last `secs` seconds of `x`.
    fn tail_db(x: &[f32], secs: usize) -> f64 {
        energy_db(&x[x.len() - secs * RATE..])
    }

    #[test]
    fn a_pure_echo_is_removed() {
        let far = noise(1, 10 * RATE, 0.3);
        let mic = echo_of(&far, 100, 0.5);
        let mut aec = EchoCanceller::new(100);
        let out = run(&mut aec, &far, &mic);
        let reduction = tail_db(&mic, 3) - tail_db(&out, 3);
        assert!(reduction >= 20.0, "echo reduced by {reduction:.1} dB");
    }

    #[test]
    fn the_microphone_passes_when_nothing_plays() {
        let far = vec![0.0; 10 * RATE];
        let mic = add(&tone(440.0, 10 * RATE, 0.1), &noise(2, 10 * RATE, 0.02));
        let mut aec = EchoCanceller::new(100);
        let out = run(&mut aec, &far, &mic);
        let loss = tail_db(&mic, 3) - tail_db(&out, 3);
        assert!(loss.abs() <= 3.0, "near-end changed by {loss:.1} dB");
    }

    #[test]
    fn a_new_echo_delay_is_found_again() {
        // A handover to another system-audio source changes the reference
        // path; the canceller must re-converge without a reset.
        let far = noise(3, 20 * RATE, 0.3);
        let first = echo_of(&far[..10 * RATE], 100, 0.5);
        let second = echo_of(&far, 300, 0.5)[10 * RATE..].to_vec();
        let mic = [first, second].concat();
        let mut aec = EchoCanceller::new(100);
        let out = run(&mut aec, &far, &mic);
        let reduction = tail_db(&mic, 3) - tail_db(&out, 3);
        assert!(
            reduction >= 20.0,
            "echo reduced by {reduction:.1} dB after the delay changed"
        );
    }

    #[test]
    fn the_local_voice_survives_double_talk() {
        let far = noise(4, 10 * RATE, 0.3);
        let local = tone(300.0, 10 * RATE, 0.1);
        let mic = add(&echo_of(&far, 100, 0.5), &local);
        let mut aec = EchoCanceller::new(100);
        let out = run(&mut aec, &far, &mic);
        let tail = 3 * RATE;
        let kept = amplitude_at(&out[out.len() - tail..], 300.0)
            / amplitude_at(&local[local.len() - tail..], 300.0);
        assert!(
            kept >= 0.5,
            "local voice kept at {:.0}% amplitude",
            kept * 100.0
        );
    }

    #[test]
    fn frames_of_the_wrong_size_pass_through() {
        let mut aec = EchoCanceller::new(100);
        let mut frame = vec![0.25; FRAME - 1];
        aec.process(&vec![0.5; FRAME - 1], &mut frame);
        assert_eq!(frame, vec![0.25; FRAME - 1]);
    }
}
