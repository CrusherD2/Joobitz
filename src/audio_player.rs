//! Plays decoded sounds on the default output device.

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Decoded audio ready to play.
#[derive(Clone)]
pub struct Clip {
    /// Interleaved samples.
    pub samples: Arc<Vec<f32>>,
    pub channels: u16,
    pub sample_rate: u32,
    /// Loop region in frames.
    pub looping: Option<(usize, usize)>,
}

impl Clip {
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    pub fn seconds(&self) -> f32 {
        self.frames() as f32 / self.sample_rate.max(1) as f32
    }
}

const NO_SEEK: usize = usize::MAX;

/// Shared with the audio thread.
struct Shared {
    playing: AtomicBool,
    repeat: AtomicBool,
    frame: AtomicUsize,
    seek: AtomicUsize,
    volume: AtomicU32,
    error: Mutex<Option<String>>,
}

pub struct AudioPlayer {
    stream: Option<cpal::Stream>,
    shared: Arc<Shared>,
    frames: usize,
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self {
            stream: None,
            shared: Arc::new(Shared {
                playing: AtomicBool::new(false),
                repeat: AtomicBool::new(false),
                frame: AtomicUsize::new(0),
                seek: AtomicUsize::new(NO_SEEK),
                volume: AtomicU32::new(0.85f32.to_bits()),
                error: Mutex::new(None),
            }),
            frames: 0,
        }
    }
}

/// Reads a clip at the device's rate, following its loop.
struct Reader {
    clip: Clip,
    position: f64,
    step: f64,
}

impl Reader {
    /// The next stereo frame, or `None` once the clip has ended.
    fn next(&mut self, repeat: bool) -> Option<[f32; 2]> {
        let frames = self.clip.frames();
        let (start, end) = self.clip.looping.unwrap_or((0, frames));
        let looping = (repeat || self.clip.looping.is_some()) && start < end;
        let end = if looping { end.min(frames) } else { frames };
        if self.position >= end as f64 {
            if !looping {
                return None;
            }
            self.position = start as f64 + (self.position - end as f64) % (end - start) as f64;
        }
        let i = self.position as usize;
        let next = if i + 1 < end {
            i + 1
        } else if looping {
            start
        } else {
            i
        };
        let t = self.position.fract() as f32;
        let channels = self.clip.channels as usize;
        let sample = |c: usize| {
            let c = c.min(channels - 1);
            let (a, b) = (self.clip.samples[i * channels + c], self.clip.samples[next * channels + c]);
            a + (b - a) * t
        };
        let out = [sample(0), sample(1)];
        self.position += self.step;
        Some(out)
    }
}

impl AudioPlayer {
    /// Plays `clip` from the start. `repeat` loops all of a clip that has no loop of its own.
    pub fn play(&mut self, clip: &Clip, repeat: bool) -> Result<()> {
        self.stop();
        if clip.frames() == 0 || clip.sample_rate == 0 {
            bail!("this sound has no audio in it");
        }
        let device = cpal::default_host()
            .default_output_device()
            .context("Windows reports no audio output device")?;
        let config = device
            .default_output_config()
            .context("the audio output device can't be read")?;
        let reader = Reader {
            clip: clip.clone(),
            position: 0.0,
            step: clip.sample_rate as f64 / config.sample_rate() as f64,
        };
        self.shared.repeat.store(repeat, Relaxed);
        let stream_config = config.config();
        let stream = match config.sample_format() {
            SampleFormat::F32 => self.open::<f32>(&device, stream_config, reader),
            SampleFormat::F64 => self.open::<f64>(&device, stream_config, reader),
            SampleFormat::I16 => self.open::<i16>(&device, stream_config, reader),
            SampleFormat::U16 => self.open::<u16>(&device, stream_config, reader),
            SampleFormat::I32 => self.open::<i32>(&device, stream_config, reader),
            SampleFormat::U8 => self.open::<u8>(&device, stream_config, reader),
            other => bail!("the audio output device uses an unsupported format ({other})"),
        }?;
        self.frames = clip.frames();
        self.shared.playing.store(true, Relaxed);
        if let Err(e) = stream.play() {
            self.shared.playing.store(false, Relaxed);
            return Err(e).context("the audio output device can't start");
        }
        self.stream = Some(stream);
        Ok(())
    }

    fn open<T: SizedSample + FromSample<f32>>(
        &self,
        device: &cpal::Device,
        config: cpal::StreamConfig,
        mut reader: Reader,
    ) -> Result<cpal::Stream> {
        let channels = config.channels.max(1) as usize;
        let shared = self.shared.clone();
        let errors = self.shared.clone();
        device
            .build_output_stream(
                &config,
                move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                    let volume = f32::from_bits(shared.volume.load(Relaxed));
                    let repeat = shared.repeat.load(Relaxed);
                    let seek = shared.seek.swap(NO_SEEK, Relaxed);
                    if seek != NO_SEEK {
                        reader.position = seek as f64;
                    }
                    let mut playing = shared.playing.load(Relaxed);
                    for frame in data.chunks_mut(channels) {
                        let next = if playing { reader.next(repeat) } else { None };
                        if next.is_none() && playing {
                            playing = false;
                            shared.playing.store(false, Relaxed);
                        }
                        let [l, r] = next.unwrap_or_default();
                        for (c, out) in frame.iter_mut().enumerate() {
                            let value = match c {
                                _ if channels == 1 => (l + r) * 0.5,
                                0 => l,
                                1 => r,
                                _ => 0.0,
                            };
                            *out = T::from_sample((value * volume).clamp(-1.0, 1.0));
                        }
                    }
                    shared.frame.store(reader.position as usize, Relaxed);
                },
                move |e| {
                    errors.playing.store(false, Relaxed);
                    *errors.error.lock().unwrap() = Some(e.to_string());
                },
                None,
            )
            .context("the audio output device can't be opened")
    }

    pub fn stop(&mut self) {
        // Dropping the stream ends its thread, so nothing writes to `shared` afterwards.
        self.stream = None;
        self.shared.playing.store(false, Relaxed);
        self.shared.frame.store(0, Relaxed);
        self.shared.seek.store(NO_SEEK, Relaxed);
    }

    pub fn is_playing(&self) -> bool {
        self.shared.playing.load(Relaxed)
    }

    pub fn set_repeat(&self, repeat: bool) {
        self.shared.repeat.store(repeat, Relaxed);
    }

    pub fn set_volume(&self, volume: f32) {
        self.shared.volume.store(volume.to_bits(), Relaxed);
    }

    /// Jumps to a fraction of the clip.
    pub fn seek(&self, fraction: f32) {
        let frame = fraction.clamp(0.0, 1.0) as f64 * self.frames as f64;
        self.shared.seek.store(frame as usize, Relaxed);
    }

    /// How far into the clip playback is, from 0 to 1.
    pub fn progress(&self) -> f32 {
        (self.shared.frame.load(Relaxed) as f32 / self.frames.max(1) as f32).min(1.0)
    }

    /// An error the device reported while playing, once.
    pub fn take_error(&self) -> Option<String> {
        self.shared.error.lock().unwrap().take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn clip(frames: usize, looping: Option<(usize, usize)>) -> Clip {
        let samples = (0..frames).map(|i| i as f32).collect();
        Clip { samples: Arc::new(samples), channels: 1, sample_rate: 100, looping }
    }

    fn read(clip: Clip, step: f64, repeat: bool, count: usize) -> Vec<f32> {
        let mut reader = Reader { clip, position: 0.0, step };
        std::iter::from_fn(|| reader.next(repeat)).map(|f| f[0]).take(count).collect()
    }

    #[test]
    fn reader_ends_repeats_and_follows_loops() {
        assert_eq!(read(clip(3, None), 1.0, false, 9), [0.0, 1.0, 2.0]);
        assert_eq!(read(clip(3, None), 1.0, true, 5), [0.0, 1.0, 2.0, 0.0, 1.0]);
        assert_eq!(read(clip(9, Some((1, 3))), 1.0, false, 6), [0.0, 1.0, 2.0, 1.0, 2.0, 1.0]);
        assert_eq!(read(clip(2, None), 0.5, false, 9), [0.0, 0.5, 1.0, 1.0]);
    }

    /// Needs an audio device: `cargo test --bin joobitz -- --ignored`.
    #[test]
    #[ignore]
    fn plays_on_the_real_device() {
        let clip = Clip {
            samples: Arc::new((0..48000).map(|i| (i as f32 * 0.06).sin() * 0.05).collect()),
            channels: 2,
            sample_rate: 32000,
            looping: None,
        };
        let mut player = AudioPlayer::default();
        player.play(&clip, false).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        assert!(player.is_playing());
        let progress = player.progress();
        assert!((0.2..0.9).contains(&progress), "{progress}");
        std::thread::sleep(Duration::from_millis(900));
        assert!(!player.is_playing(), "a 0.75 s clip should have ended");
        assert_eq!(player.take_error(), None);
    }
}
