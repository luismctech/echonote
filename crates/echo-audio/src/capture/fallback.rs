//! [`AudioCapture`] composite that tries a preferred adapter first.
//!
//! On macOS the Core Audio process tap is preferred for system audio and
//! ScreenCaptureKit takes over when the tap cannot list or start (macOS
//! older than 14.2, no output device, a Core Audio error), or when the
//! tap's stream ends mid-session (its device went away and the tap could
//! not be rebuilt).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tracing::{info, warn};

use echo_domain::{
    AudioCapture, AudioFormat, AudioFrame, AudioSource, AudioStream, CaptureSpec, DeviceInfo,
    DomainError,
};

/// Longest silent frame sent at once while filling a handover gap (same
/// bound as the Core Audio tap's own silence).
const MAX_SILENT_FRAME: Duration = Duration::from_millis(100);

/// Uses `primary`, and `fallback` whenever `primary` fails to list or
/// start, or its stream ends before `stop`.
pub struct FallbackAudioCapture {
    primary: Arc<dyn AudioCapture>,
    fallback: Arc<dyn AudioCapture>,
}

impl FallbackAudioCapture {
    #[must_use]
    pub fn new(primary: Arc<dyn AudioCapture>, fallback: Arc<dyn AudioCapture>) -> Self {
        Self { primary, fallback }
    }
}

#[async_trait]
impl AudioCapture for FallbackAudioCapture {
    async fn list_devices(&self, source: AudioSource) -> Result<Vec<DeviceInfo>, DomainError> {
        match self.primary.list_devices(source).await {
            Ok(devices) => Ok(devices),
            Err(e) => {
                warn!(error = %e, "preferred capture cannot list devices; using the fallback");
                self.fallback.list_devices(source).await
            }
        }
    }

    async fn start(&self, spec: CaptureSpec) -> Result<Box<dyn AudioStream>, DomainError> {
        match self.primary.start(spec.clone()).await {
            Ok(stream) => {
                let live = Instant::now();
                Ok(Box::new(HandoverStream::new(
                    stream,
                    Arc::clone(&self.fallback),
                    spec,
                    Box::new(move || live.elapsed()),
                )))
            }
            Err(e) => {
                warn!(error = %e, "preferred capture failed to start; using the fallback");
                self.fallback.start(spec).await
            }
        }
    }
}

/// Time since the stream went live.
type Clock = Box<dyn Fn() -> Duration + Send>;

type StartFuture = Pin<Box<dyn Future<Output = Result<Box<dyn AudioStream>, DomainError>> + Send>>;

enum Stage {
    Primary(Box<dyn AudioStream>),
    /// The fallback is starting. Kept here, not inside `next_frame`, so a
    /// cancelled `next_frame` (the mixer drops it in `select!`) resumes
    /// the same start instead of launching another one.
    Starting(StartFuture),
    Fallback(Box<dyn AudioStream>),
    Ended,
}

/// The primary's stream; when it ends before `stop`, a stream from the
/// fallback adapter continues it on the same timeline.
///
/// `captured_at_ns` stays monotonic and gap-free: the time between the
/// primary's last frame and the fallback going live is filled with
/// silence in the primary's last format, and the fallback's timestamps
/// are offset to follow it. Each frame keeps its own format.
struct HandoverStream {
    stage: Stage,
    /// Taken by the handover or `stop`: there is at most one handover.
    fallback: Option<(Arc<dyn AudioCapture>, CaptureSpec)>,
    format: AudioFormat,
    elapsed: Clock,
    /// Added to the current source's timestamps.
    offset_ns: u64,
    /// End of the last frame handed out, on this stream's timeline.
    end_ns: u64,
    last_format: AudioFormat,
    /// Silent frames (at `last_format`) still owed before the fallback's.
    silence_left: u64,
}

impl HandoverStream {
    fn new(
        primary: Box<dyn AudioStream>,
        fallback: Arc<dyn AudioCapture>,
        spec: CaptureSpec,
        elapsed: Clock,
    ) -> Self {
        let format = primary.format();
        Self {
            stage: Stage::Primary(primary),
            fallback: Some((fallback, spec)),
            format,
            elapsed,
            offset_ns: 0,
            end_ns: 0,
            last_format: format,
            silence_left: 0,
        }
    }

    /// Moves `frame` onto this stream's timeline.
    fn place(&mut self, mut frame: AudioFrame) -> AudioFrame {
        frame.captured_at_ns = frame.captured_at_ns.saturating_add(self.offset_ns);
        let end = frame
            .captured_at_ns
            .saturating_add(span_ns(frame.frames_per_channel() as u64, frame.format));
        self.end_ns = self.end_ns.max(end);
        self.last_format = frame.format;
        frame
    }

    /// Next chunk of the silence owed before the fallback's frames.
    fn silence(&mut self) -> AudioFrame {
        let format = self.last_format;
        let max = frames_in(MAX_SILENT_FRAME, format.sample_rate_hz).max(1);
        let frames = self.silence_left.min(max);
        self.silence_left -= frames;
        let frame = AudioFrame {
            samples: vec![0.0; frames as usize * usize::from(format.channels)],
            format,
            captured_at_ns: self.end_ns,
        };
        self.end_ns = self.end_ns.saturating_add(span_ns(frames, format));
        frame
    }

    /// The fallback went live now: owe the silence up to now and start
    /// its timeline after it.
    fn went_live(&mut self) {
        let now = u64::try_from((self.elapsed)().as_nanos()).unwrap_or(u64::MAX);
        let gap = Duration::from_nanos(now.saturating_sub(self.end_ns));
        self.silence_left = frames_in(gap, self.last_format.sample_rate_hz);
        self.offset_ns = self
            .end_ns
            .saturating_add(span_ns(self.silence_left, self.last_format));
    }
}

#[async_trait]
impl AudioStream for HandoverStream {
    fn format(&self) -> AudioFormat {
        self.format
    }

    async fn next_frame(&mut self) -> Option<AudioFrame> {
        loop {
            if self.silence_left > 0 {
                return Some(self.silence());
            }
            match &mut self.stage {
                Stage::Primary(stream) => {
                    if let Some(frame) = stream.next_frame().await {
                        return Some(self.place(frame));
                    }
                    let Some((fallback, spec)) = self.fallback.take() else {
                        self.stage = Stage::Ended;
                        return None;
                    };
                    warn!("preferred capture ended mid-session; handing over to the fallback");
                    self.stage =
                        Stage::Starting(Box::pin(async move { fallback.start(spec).await }));
                }
                Stage::Starting(start) => match start.await {
                    Ok(stream) => {
                        self.went_live();
                        info!(
                            gap_frames = self.silence_left,
                            "fallback capture live; continuing the stream"
                        );
                        self.stage = Stage::Fallback(stream);
                    }
                    Err(e) => {
                        warn!(error = %e, "fallback capture failed to start; ending the stream");
                        self.stage = Stage::Ended;
                        return None;
                    }
                },
                Stage::Fallback(stream) => {
                    if let Some(frame) = stream.next_frame().await {
                        return Some(self.place(frame));
                    }
                    self.stage = Stage::Ended;
                    return None;
                }
                Stage::Ended => return None,
            }
        }
    }

    async fn stop(&mut self) -> Result<(), DomainError> {
        self.fallback = None;
        self.silence_left = 0;
        match std::mem::replace(&mut self.stage, Stage::Ended) {
            Stage::Primary(mut stream) | Stage::Fallback(mut stream) => stream.stop().await,
            // Dropping the pending start cancels it; a stream it already
            // produced is released by its own `Drop`.
            Stage::Starting(_) | Stage::Ended => Ok(()),
        }
    }
}

/// Whole frames in `span` at `rate_hz`.
fn frames_in(span: Duration, rate_hz: u32) -> u64 {
    u64::try_from(span.as_nanos() * u128::from(rate_hz) / 1_000_000_000).unwrap_or(u64::MAX)
}

/// Duration of `frames` in `format`, in nanoseconds.
fn span_ns(frames: u64, format: AudioFormat) -> u64 {
    let ns = u128::from(frames) * 1_000_000_000 / u128::from(format.sample_rate_hz.max(1));
    u64::try_from(ns).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Adapter that either works (yielding a stream in `format`) or
    /// fails, counting calls.
    struct Fake {
        format: Option<AudioFormat>,
        starts: AtomicUsize,
        lists: AtomicUsize,
    }

    impl Fake {
        fn working(rate: u32) -> Arc<Self> {
            Arc::new(Self {
                format: Some(AudioFormat {
                    sample_rate_hz: rate,
                    channels: 2,
                }),
                starts: AtomicUsize::new(0),
                lists: AtomicUsize::new(0),
            })
        }
        fn broken() -> Arc<Self> {
            Arc::new(Self {
                format: None,
                starts: AtomicUsize::new(0),
                lists: AtomicUsize::new(0),
            })
        }
        fn err() -> DomainError {
            DomainError::AudioDeviceUnavailable("broken".into())
        }
    }

    struct Stream(AudioFormat);

    #[async_trait]
    impl AudioStream for Stream {
        fn format(&self) -> AudioFormat {
            self.0
        }
        async fn next_frame(&mut self) -> Option<AudioFrame> {
            None
        }
        async fn stop(&mut self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    #[async_trait]
    impl AudioCapture for Fake {
        async fn list_devices(&self, _source: AudioSource) -> Result<Vec<DeviceInfo>, DomainError> {
            self.lists.fetch_add(1, Ordering::SeqCst);
            let format = self.format.ok_or_else(Self::err)?;
            Ok(vec![DeviceInfo {
                id: format.sample_rate_hz.to_string(),
                name: "fake".into(),
                is_default: true,
            }])
        }
        async fn start(&self, _spec: CaptureSpec) -> Result<Box<dyn AudioStream>, DomainError> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(Stream(self.format.ok_or_else(Self::err)?)))
        }
    }

    fn system() -> CaptureSpec {
        CaptureSpec {
            source: AudioSource::SystemOutput,
            device_id: None,
            preferred_format: AudioFormat::WHISPER,
        }
    }

    #[tokio::test]
    async fn a_working_primary_is_used_alone() {
        let (primary, fallback) = (Fake::working(48_000), Fake::working(44_100));
        let capture = FallbackAudioCapture::new(primary.clone(), fallback.clone());
        let stream = capture.start(system()).await.unwrap();
        assert_eq!(stream.format().sample_rate_hz, 48_000);
        let devices = capture
            .list_devices(AudioSource::SystemOutput)
            .await
            .unwrap();
        assert_eq!(devices[0].id, "48000");
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 0);
        assert_eq!(fallback.lists.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_failing_primary_hands_over_to_the_fallback() {
        let (primary, fallback) = (Fake::broken(), Fake::working(44_100));
        let capture = FallbackAudioCapture::new(primary.clone(), fallback.clone());
        let stream = capture.start(system()).await.unwrap();
        assert_eq!(stream.format().sample_rate_hz, 44_100);
        let devices = capture
            .list_devices(AudioSource::SystemOutput)
            .await
            .unwrap();
        assert_eq!(devices[0].id, "44100");
        assert_eq!(primary.starts.load(Ordering::SeqCst), 1);
    }

    // --- Mid-session handover -------------------------------------------

    const STEREO_48K: AudioFormat = AudioFormat {
        sample_rate_hz: 48_000,
        channels: 2,
    };
    const MONO_44K: AudioFormat = AudioFormat {
        sample_rate_hz: 44_100,
        channels: 1,
    };
    const MS: u64 = 1_000_000;

    /// `ms` of a constant `level` in `format`, starting at `at_ms`.
    fn tone(format: AudioFormat, at_ms: u64, ms: u64, level: f32) -> AudioFrame {
        let frames = u64::from(format.sample_rate_hz) * ms / 1_000;
        AudioFrame {
            samples: vec![level; frames as usize * usize::from(format.channels)],
            format,
            captured_at_ns: at_ms * MS,
        }
    }

    /// Stream that yields its frames, then ends; records `stop`.
    struct Scripted {
        format: AudioFormat,
        frames: std::collections::VecDeque<AudioFrame>,
        stopped: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl AudioStream for Scripted {
        fn format(&self) -> AudioFormat {
            self.format
        }
        async fn next_frame(&mut self) -> Option<AudioFrame> {
            self.frames.pop_front()
        }
        async fn stop(&mut self) -> Result<(), DomainError> {
            self.stopped.fetch_add(1, Ordering::SeqCst);
            self.frames.clear();
            Ok(())
        }
    }

    fn scripted(
        format: AudioFormat,
        frames: Vec<AudioFrame>,
    ) -> (Box<dyn AudioStream>, Arc<AtomicUsize>) {
        let stopped = Arc::new(AtomicUsize::new(0));
        let stream = Scripted {
            format,
            frames: frames.into(),
            stopped: Arc::clone(&stopped),
        };
        (Box::new(stream), stopped)
    }

    /// Adapter whose `start` waits for `gate` (when set), then yields a
    /// scripted stream, or fails when it has no frames to give.
    struct Handover {
        frames: Option<Vec<AudioFrame>>,
        gate: Option<Arc<tokio::sync::Notify>>,
        starts: AtomicUsize,
    }

    impl Handover {
        fn new(
            frames: Option<Vec<AudioFrame>>,
            gate: Option<Arc<tokio::sync::Notify>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                frames,
                gate,
                starts: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait]
    impl AudioCapture for Handover {
        async fn list_devices(&self, _source: AudioSource) -> Result<Vec<DeviceInfo>, DomainError> {
            Ok(Vec::new())
        }
        async fn start(&self, _spec: CaptureSpec) -> Result<Box<dyn AudioStream>, DomainError> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if let Some(gate) = &self.gate {
                gate.notified().await;
            }
            let frames = self.frames.clone().ok_or_else(Fake::err)?;
            Ok(scripted(MONO_44K, frames).0)
        }
    }

    /// A clock the test moves by hand.
    fn clock(at: &Arc<std::sync::atomic::AtomicU64>) -> Clock {
        let at = Arc::clone(at);
        Box::new(move || std::time::Duration::from_nanos(at.load(Ordering::SeqCst)))
    }

    fn summary(frame: &AudioFrame) -> (u64, u32, usize, bool) {
        (
            frame.captured_at_ns / MS,
            frame.format.sample_rate_hz,
            frame.frames_per_channel(),
            frame.samples.iter().all(|s| *s == 0.0),
        )
    }

    #[tokio::test]
    async fn an_ended_primary_hands_over_and_the_timeline_continues() {
        let (primary, _) = scripted(
            STEREO_48K,
            vec![tone(STEREO_48K, 0, 10, 0.5), tone(STEREO_48K, 10, 10, 0.5)],
        );
        let fallback = Handover::new(
            Some(vec![
                tone(MONO_44K, 0, 10, 0.25),
                tone(MONO_44K, 10, 10, 0.25),
            ]),
            None,
        );
        // The fallback goes live 270 ms into the session: 250 ms of silence
        // separate the primary's last frame (ends at 20 ms) from it.
        let now = Arc::new(std::sync::atomic::AtomicU64::new(270 * MS));
        let mut stream = HandoverStream::new(primary, fallback.clone(), system(), clock(&now));

        let mut got = Vec::new();
        while let Some(frame) = stream.next_frame().await {
            got.push(summary(&frame));
        }
        assert_eq!(
            got,
            vec![
                (0, 48_000, 480, false),
                (10, 48_000, 480, false),
                // Silence in the primary's format, at most 100 ms per frame.
                (20, 48_000, 4_800, true),
                (120, 48_000, 4_800, true),
                (220, 48_000, 2_400, true),
                // Fallback frames keep their format, offset onto the timeline.
                (270, 44_100, 441, false),
                (280, 44_100, 441, false),
            ]
        );
        assert_eq!(stream.format(), STEREO_48K);
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
        // The fallback ending ends the stream; there is no second handover.
        assert!(stream.next_frame().await.is_none());
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_fallback_live_before_the_primary_caught_up_adds_no_silence() {
        let (primary, _) = scripted(STEREO_48K, vec![tone(STEREO_48K, 0, 10, 0.5)]);
        let fallback = Handover::new(Some(vec![tone(MONO_44K, 0, 10, 0.25)]), None);
        let now = Arc::new(std::sync::atomic::AtomicU64::new(5 * MS));
        let mut stream = HandoverStream::new(primary, fallback, system(), clock(&now));

        let mut got = Vec::new();
        while let Some(frame) = stream.next_frame().await {
            got.push(summary(&frame));
        }
        assert_eq!(got, vec![(0, 48_000, 480, false), (10, 44_100, 441, false)]);
    }

    #[tokio::test]
    async fn stop_ends_the_stream_without_starting_the_fallback() {
        let (primary, stopped) = scripted(STEREO_48K, vec![tone(STEREO_48K, 0, 10, 0.5)]);
        let fallback = Handover::new(Some(vec![tone(MONO_44K, 0, 10, 0.25)]), None);
        let now = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut stream = HandoverStream::new(primary, fallback.clone(), system(), clock(&now));

        stream.stop().await.unwrap();
        assert!(stream.next_frame().await.is_none());
        assert_eq!(stopped.load(Ordering::SeqCst), 1);
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 0);
        // Idempotent.
        stream.stop().await.unwrap();
        assert_eq!(stopped.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stop_while_silence_is_owed_stops_the_fallback_and_ends_the_stream() {
        struct Live(Arc<AtomicUsize>);
        #[async_trait]
        impl AudioCapture for Live {
            async fn list_devices(&self, _: AudioSource) -> Result<Vec<DeviceInfo>, DomainError> {
                Ok(Vec::new())
            }
            async fn start(&self, _: CaptureSpec) -> Result<Box<dyn AudioStream>, DomainError> {
                Ok(Box::new(Scripted {
                    format: MONO_44K,
                    frames: vec![tone(MONO_44K, 0, 10, 0.25)].into(),
                    stopped: Arc::clone(&self.0),
                }))
            }
        }
        let (primary, _) = scripted(STEREO_48K, vec![tone(STEREO_48K, 0, 10, 0.5)]);
        let fallback_stopped = Arc::new(AtomicUsize::new(0));
        let now = Arc::new(std::sync::atomic::AtomicU64::new(500 * MS));
        let mut stream = HandoverStream::new(
            primary,
            Arc::new(Live(Arc::clone(&fallback_stopped))),
            system(),
            clock(&now),
        );

        assert!(stream.next_frame().await.is_some(), "primary frame");
        let silence = stream.next_frame().await.expect("first silent chunk");
        assert_eq!(summary(&silence), (10, 48_000, 4_800, true));

        stream.stop().await.unwrap();
        assert!(stream.next_frame().await.is_none());
        assert_eq!(fallback_stopped.load(Ordering::SeqCst), 1);
        stream.stop().await.unwrap();
        assert_eq!(fallback_stopped.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_cancelled_next_frame_keeps_the_pending_start() {
        // The mixer drops `next_frame` inside `select!` whenever the mic
        // wins; the handover must survive that and start the fallback once.
        let gate = Arc::new(tokio::sync::Notify::new());
        let (primary, _) = scripted(STEREO_48K, Vec::new());
        let fallback = Handover::new(
            Some(vec![tone(MONO_44K, 0, 10, 0.25)]),
            Some(Arc::clone(&gate)),
        );
        let now = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut stream = HandoverStream::new(primary, fallback.clone(), system(), clock(&now));

        for _ in 0..5 {
            let polled =
                tokio::time::timeout(std::time::Duration::from_millis(5), stream.next_frame())
                    .await;
            assert!(polled.is_err(), "the fallback is still starting");
        }
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);

        gate.notify_one();
        let frame = stream.next_frame().await.expect("fallback frame");
        assert_eq!(summary(&frame), (0, 44_100, 441, false));
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stop_during_the_handover_drops_the_pending_start() {
        let gate = Arc::new(tokio::sync::Notify::new());
        let (primary, _) = scripted(STEREO_48K, Vec::new());
        let fallback = Handover::new(
            Some(vec![tone(MONO_44K, 0, 10, 0.25)]),
            Some(Arc::clone(&gate)),
        );
        let now = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut stream = HandoverStream::new(primary, fallback.clone(), system(), clock(&now));

        let polled =
            tokio::time::timeout(std::time::Duration::from_millis(5), stream.next_frame()).await;
        assert!(polled.is_err());
        stream.stop().await.unwrap();
        gate.notify_one();
        assert!(stream.next_frame().await.is_none());
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_fallback_that_cannot_start_ends_the_stream() {
        let (primary, _) = scripted(STEREO_48K, vec![tone(STEREO_48K, 0, 10, 0.5)]);
        let fallback = Handover::new(None, None);
        let now = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut stream = HandoverStream::new(primary, fallback.clone(), system(), clock(&now));

        assert!(stream.next_frame().await.is_some());
        assert!(stream.next_frame().await.is_none());
        assert!(stream.next_frame().await.is_none());
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_started_primary_hands_over_through_the_capture() {
        let primary = Handover::new(Some(vec![tone(MONO_44K, 0, 10, 0.5)]), None);
        let fallback = Handover::new(Some(vec![tone(MONO_44K, 0, 10, 0.25)]), None);
        let capture = FallbackAudioCapture::new(primary, fallback.clone());
        let mut stream = capture.start(system()).await.unwrap();

        assert!(stream.next_frame().await.is_some());
        let handed_over = stream.next_frame().await;
        assert!(handed_over.is_some());
        assert_eq!(fallback.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn when_both_fail_the_fallback_error_is_returned() {
        let capture = FallbackAudioCapture::new(Fake::broken(), Fake::broken());
        let outcome = capture.start(system()).await;
        assert!(matches!(
            outcome,
            Err(DomainError::AudioDeviceUnavailable(_))
        ));
    }
}
