# ADR 0003: Acoustic echo cancellation in Mixed capture

- **Status:** Accepted
- **Date:** 2026-11-28
- **Feature:** `mixed-echo-cancellation` (capture-audit point 4)
- **Deciders:** project owner

## Context

Mixed mode records the microphone and the system audio and averages them into one 16 kHz stream
(`crates/echo-audio/src/capture/mixed.rs`). With headphones that is enough. With speakers the
microphone also hears the remote side the system plays, so the mix carries the remote voices twice:
clean from the system stream and, about 100 ms later, through the room from the microphone. The
capture audit listed it as point 4: "El modo Mixed no tiene cancelación de eco (AEC) ni ducking."

EchoNote already has what an echo canceller needs most: the exact far-end signal, because the
system stream is what went to the speakers.

A spike measured the delay between the two in the mixer's buffers (macOS 27.2, built-in speakers and
microphone, Core Audio tap as the system source): constant within a session (±0.1 ms over six noise
bursts) and 95–121 ms across three sessions. Echo cancellers need a stable delay, and AEC3 accepts up
to 500 ms.

## Decision

1. **WebRTC AEC3 through `sonora` 0.3**, a pure-Rust port of WebRTC's audio processing module
   (BSD-3-Clause), wrapped as `EchoCanceller` (`crates/echo-audio/src/preprocess/echo_cancel.rs`).
   Only the echo canceller is enabled, with the high-pass filter it enforces. Noise suppression and
   gain control stay off because they reshape the voice Whisper transcribes.
2. **In the mixer, before mixing.** For every emitted 10 ms frame (160 samples at 16 kHz),
   `run_mixer` feeds the system chunk as the far-end (render) and replaces the microphone chunk with
   the cancelled one. It runs whatever the mix controls say: the echo is in the room even when system
   audio is muted in the mix. A stalled source feeds silence. A target rate other than 16 kHz turns
   cancellation off.
3. **Delay hint 100 ms**, from the spike. AEC3 refines it with its own estimator.
4. **No reset on the tap-to-ScreenCaptureKit handover** (ADR 0002). The mixer cannot see the
   handover, and a test shows AEC3 re-converges by itself when the echo delay jumps from 100 to
   300 ms (at least 20 dB of cancellation again within 10 s).
5. **A failure never costs the microphone.** If sonora rejects a frame, the frame passes unchanged.

## Consequences

- **Measured on a real device** (macOS 27.2, built-in speakers and microphone, Core Audio tap):
  the five `fixtures/audio` clips played twice through the speakers (176 s, nobody talking locally),
  both streams recorded and cancelled offline in the mixer's order.
  - The canceller removed 30–35 dB of echo in every 10 s window, from the first to the last; no
    sign of drift over three minutes.
  - Whisper (large-v3-turbo) on the microphone alone transcribed the remote speech through the echo
    (5.6 % WER against the fixture texts). After cancellation nothing of it was left (only Whisper's
    "Thank you." on silence). This is what makes muting system audio in the mix effective: without
    cancellation the remote side still reached the transcript through the microphone.
  - With both sources in the mix, WER was 5.2 % without and 6.0 % with cancellation, a difference
    of four words that comes from Whisper merging one sentence differently. With built-in speakers
    the echo sits about 20 dB below the clean system copy, so it did not hurt transcription. No
    gain was measured there either.

- One new dependency family (`sonora`, `sonora-aec3`, `sonora-agc2`, `sonora-common-audio`,
  `sonora-fft`, `sonora-ns`, `sonora-simd`), all BSD-3-Clause and pure Rust: no C++ toolchain on any
  platform. BSD-3 requires reproducing its notice when the app lists third-party licences.
- sonora is young (first release February 2026). Its parity with C++ AEC3 rests on the project's
  own test suite; the measurements above are EchoNote's own evidence.
- Cost: measured 75–230 µs per 10 ms frame (at most 2.3 % of one core) and about 1 ms to build, on
  this Mac. sonora's own README reports about 4 µs on Apple M4 Max. It runs inside the mixer task.
- With headphones there is no echo; AEC3 then passes the microphone through (a unit test checks the
  level stays within 3 dB when nothing plays).
- The mixer logs ERLE and AEC3's current delay every ~10 s at debug level (sonora fills `delay_ms`
  but not `delay_median_ms`).
- Not covered yet: Windows and Linux devices, Bluetooth output, louder external speakers, and real
  double talk (two people talking at once). The double-talk case is covered by a synthetic test only: a local tone keeps at
  least 50 % of its amplitude (92–100 % measured) under an echo up to 2 dB louder than it.

## Alternatives

| Option | Why not (now) |
|---|---|
| Ducking (lower the microphone while the system plays) | Cuts the local speaker whenever both talk at once. |
| `webrtc-audio-processing` (tonarino, wraps the C++ module) | C++/meson build; the bundled Windows MSVC build is still an open PR, and a panic on macOS 27 is open. |
| Speex echo canceller (`aec-rs`, `speexdsp`) | Older algorithm, no delay estimation, needs the reference pre-aligned. |
| macOS VoiceProcessingIO / Windows AEC APO | One implementation per OS; not verified to cancel other apps' audio (Zoom, Teams); none on Linux. |
| Transcribe the two sources separately | Bigger pipeline change; the echo would still show up as duplicated text on the microphone side. |
