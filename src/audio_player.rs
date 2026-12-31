//! Instant low-latency native audio player powered by `cpal` for Joobitz Sound Studio.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub struct AudioPlayer {
    _stream: Option<cpal::Stream>,
    samples: Arc<Vec<f32>>,
    channels: u16,
    sample_rate: u32,
    cursor_frames: Arc<AtomicUsize>,
    playing: Arc<AtomicBool>,
    looping: Arc<AtomicBool>,
    volume_x1000: Arc<AtomicUsize>,
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self {
            _stream: None,
            samples: Arc::new(Vec::new()),
            channels: 1,
            sample_rate: 32000,
            cursor_frames: Arc::new(AtomicUsize::new(0)),
            playing: Arc::new(AtomicBool::new(false)),
            looping: Arc::new(AtomicBool::new(false)),
            volume_x1000: Arc::new(AtomicUsize::new(850)),
        }
    }
}

impl AudioPlayer {
    pub fn play_pcm(&mut self, interleaved: Vec<f32>, channels: u16, sample_rate: u32, looping: bool) {
        self.stop();
        if interleaved.is_empty() || sample_rate == 0 {
            return;
        }
        self.samples = Arc::new(interleaved);
        self.channels = channels.max(1);
        self.sample_rate = sample_rate;
        self.cursor_frames.store(0, Ordering::Relaxed);
        self.looping.store(looping, Ordering::Relaxed);
        self.playing.store(true, Ordering::Relaxed);

        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return;
        };
        let Ok(default_cfg) = device.default_output_config() else {
            return;
        };
        let out_channels = default_cfg.channels() as usize;
        let out_rate = default_cfg.sample_rate();

        let src = Arc::clone(&self.samples);
        let src_ch = self.channels as usize;
        let src_frames = src.len() / src_ch;
        let rate_ratio = sample_rate as f64 / out_rate as f64;
        let cursor = Arc::clone(&self.cursor_frames);
        let playing = Arc::clone(&self.playing);
        let loop_flag = Arc::clone(&self.looping);
        let vol = Arc::clone(&self.volume_x1000);

        let mut frac_pos = 0.0f64;

        let stream = device.build_output_stream(
            &default_cfg.into(),
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let is_playing = playing.load(Ordering::Relaxed);
                let gain = vol.load(Ordering::Relaxed) as f32 / 1000.0;
                for frame in data.chunks_mut(out_channels) {
                    if !is_playing || src_frames == 0 {
                        for s in frame.iter_mut() {
                            *s = 0.0;
                        }
                        continue;
                    }
                    let fi = frac_pos as usize;
                    if fi >= src_frames {
                        if loop_flag.load(Ordering::Relaxed) {
                            frac_pos = 0.0;
                        } else {
                            playing.store(false, Ordering::Relaxed);
                            for s in frame.iter_mut() {
                                *s = 0.0;
                            }
                            continue;
                        }
                    }
                    let idx = (frac_pos as usize).min(src_frames.saturating_sub(1));
                    let left = src[idx * src_ch];
                    let right = if src_ch > 1 { src[idx * src_ch + 1] } else { left };
                    for (c, s) in frame.iter_mut().enumerate() {
                        *s = (if c % 2 == 0 { left } else { right }) * gain;
                    }
                    frac_pos += rate_ratio;
                    cursor.store(idx, Ordering::Relaxed);
                }
            },
            |_err| {},
            None,
        );

        if let Ok(s) = stream {
            let _ = s.play();
            self._stream = Some(s);
        }
    }

    pub fn stop(&mut self) {
        self.playing.store(false, Ordering::Relaxed);
        self._stream = None;
        self.cursor_frames.store(0, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub fn toggle_pause(&self) {
        let cur = self.playing.load(Ordering::Relaxed);
        self.playing.store(!cur, Ordering::Relaxed);
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub fn set_looping(&self, v: bool) {
        self.looping.store(v, Ordering::Relaxed);
    }

    pub fn set_volume(&self, v: f32) {
        self.volume_x1000
            .store((v.clamp(0.0, 1.5) * 1000.0) as usize, Ordering::Relaxed);
    }

    pub fn progress(&self) -> f32 {
        let total = self.samples.len() / (self.channels.max(1) as usize);
        if total == 0 {
            return 0.0;
        }
        (self.cursor_frames.load(Ordering::Relaxed) as f32 / total as f32).clamp(0.0, 1.0)
    }
}
