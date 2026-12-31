//! Nintendo Switch BFWAV (`FWAV`) reader, writer, DSP-ADPCM codec (decode & encode), and WAV I/O.

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveEncoding {
    Pcm8 = 0,
    Pcm16 = 1,
    DspAdpcm = 2,
    ImaAdpcm = 3,
}

#[derive(Debug, Clone)]
pub struct DspAdpcmChannelInfo {
    pub coeffs: [i16; 16],
    pub pred_scale: u16,
    pub hist1: i16,
    pub hist2: i16,
    pub loop_pred_scale: u16,
    pub loop_hist1: i16,
    pub loop_hist2: i16,
}

#[derive(Debug, Clone)]
pub struct BfwavFile {
    pub encoding: WaveEncoding,
    pub looping: bool,
    pub sample_rate: u32,
    pub loop_start: u32,
    pub sample_count: u32,
    pub channels: Vec<Vec<i16>>,
    pub raw_bytes: Vec<u8>,
}

impl BfwavFile {
    pub fn is_bfwav(data: &[u8]) -> bool {
        data.len() >= 0x40 && &data[0..4] == b"FWAV"
    }

    pub fn duration_seconds(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.sample_count as f32 / self.sample_rate as f32
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if !Self::is_bfwav(data) {
            bail!("not a BFWAV file");
        }
        let be = match &data[4..6] {
            [0xFE, 0xFF] => true,
            [0xFF, 0xFE] => false,
            _ => bail!("invalid BFWAV BOM"),
        };
        let r16 = |o: usize| -> Result<u16> {
            let b: [u8; 2] = data.get(o..o + 2).context("BFWAV EOF")?.try_into().unwrap();
            Ok(if be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
        };
        let r32 = |o: usize| -> Result<u32> {
            let b: [u8; 4] = data.get(o..o + 4).context("BFWAV EOF")?.try_into().unwrap();
            Ok(if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
        };

        let sec_count = r16(0x10)? as usize;
        let mut info_off = 0usize;
        let mut data_off = 0usize;
        for i in 0..sec_count {
            let o = 0x14 + i * 12;
            let tid = r16(o)?;
            let off = r32(o + 4)? as usize;
            match tid {
                0x7000 => info_off = off,
                0x7001 => data_off = off,
                _ => {}
            }
        }
        if info_off == 0 || data_off == 0 {
            bail!("BFWAV missing INFO or DATA section");
        }

        let ib = info_off + 8;
        let enc_raw = *data.get(ib).context("BFWAV INFO EOF")?;
        let encoding = match enc_raw {
            0 => WaveEncoding::Pcm8,
            1 => WaveEncoding::Pcm16,
            2 => WaveEncoding::DspAdpcm,
            3 => WaveEncoding::ImaAdpcm,
            _ => bail!("unknown BFWAV encoding {enc_raw}"),
        };
        let looping = data[ib + 1] != 0;
        let sample_rate = r32(ib + 4)?;
        let loop_start = r32(ib + 8)?;
        let sample_count = r32(ib + 12)?;
        let ch_count = r32(ib + 20)? as usize;

        let data_body = data_off + 8;
        let mut channels = Vec::with_capacity(ch_count);

        for c in 0..ch_count {
            let ch_ref_off = r32(ib + 24 + c * 8 + 4)? as usize;
            let ch_abs = ib + 20 + ch_ref_off;
            let samples_rel = r32(ch_abs + 4)? as usize;
            let adpcm_ref_type = r16(ch_abs + 8)?;
            let adpcm_rel = r32(ch_abs + 12)? as usize;
            let sample_start = data_body + samples_rel;

            let pcm = match encoding {
                WaveEncoding::Pcm8 => {
                    let slice = data.get(sample_start..sample_start + sample_count as usize).unwrap_or(&[]);
                    slice.iter().map(|&b| ((b as i8) as i16) << 8).collect()
                }
                WaveEncoding::Pcm16 => {
                    let mut out = Vec::with_capacity(sample_count as usize);
                    for s in 0..sample_count as usize {
                        let o = sample_start + s * 2;
                        if o + 2 <= data.len() {
                            out.push(r16(o)? as i16);
                        }
                    }
                    out
                }
                WaveEncoding::DspAdpcm => {
                    let mut coeffs = [0i16; 16];
                    let mut hist1 = 0i16;
                    let mut hist2 = 0i16;
                    if adpcm_ref_type != 0 && adpcm_rel != u32::MAX as usize {
                        let ao = ch_abs + adpcm_rel;
                        for k in 0..16 {
                            coeffs[k] = r16(ao + k * 2)? as i16;
                        }
                        // +32: pred_scale(u16), +34: hist1(i16), +36: hist2(i16)
                        hist1 = r16(ao + 34)? as i16;
                        hist2 = r16(ao + 36)? as i16;
                    }
                    let slice = data.get(sample_start..).unwrap_or(&[]);
                    decode_dsp_adpcm(slice, sample_count as usize, &coeffs, hist1, hist2)
                }
                WaveEncoding::ImaAdpcm => vec![0i16; sample_count as usize],
            };
            channels.push(pcm);
        }

        Ok(Self {
            encoding,
            looping,
            sample_rate,
            loop_start,
            sample_count,
            channels,
            raw_bytes: data.to_vec(),
        })
    }

    /// The decoded audio as a WAV file, with its loop point.
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        let channels = self.channels.len().max(1);
        let mut samples = Vec::with_capacity(self.sample_count as usize * channels);
        for f in 0..self.sample_count as usize {
            samples.extend((0..channels).map(|c| self.channels.get(c).and_then(|v| v.get(f)).copied().unwrap_or(0)));
        }
        let looping = self.looping.then_some((self.loop_start, self.sample_count));
        write_wav(&samples, channels as u16, self.sample_rate, looping)
    }

    /// Encodes a PCM or float `.wav` as a Switch DSP-ADPCM BFWAV. When it replaces an existing wave,
    /// it takes over that wave's channel count and whether it loops.
    pub fn from_wav_bytes(wav: &[u8], replaces: Option<&Self>) -> Result<Self> {
        if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
            bail!("not a valid RIFF WAVE file");
        }
        let mut pos = 12usize;
        let mut audio_fmt = 1u16;
        let mut num_ch = 1u16;
        let mut sample_rate = 32000u32;
        let mut bits_per_sample = 16u16;
        let mut pcm_data: Option<&[u8]> = None;
        let mut wav_loop: Option<(u32, u32)> = None;

        while pos + 8 <= wav.len() {
            let cid = &wav[pos..pos + 4];
            let csz = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = wav.get(pos + 8..(pos + 8 + csz).min(wav.len())).unwrap_or(&[]);
            match cid {
                b"fmt " if body.len() >= 16 => {
                    audio_fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
                    num_ch = u16::from_le_bytes(body[2..4].try_into().unwrap()).max(1);
                    sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                    bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
                    if audio_fmt == 0xFFFE && body.len() >= 26 {
                        audio_fmt = u16::from_le_bytes(body[24..26].try_into().unwrap());
                    }
                }
                b"data" => {
                    pcm_data = Some(body);
                }
                b"smpl" if body.len() >= 60 => {
                    let loop_cnt = u32::from_le_bytes(body[28..32].try_into().unwrap());
                    if loop_cnt > 0 {
                        let field = |o: usize| u32::from_le_bytes(body[o..o + 4].try_into().unwrap());
                        wav_loop = Some((field(44), field(48).saturating_add(1)));
                    }
                }
                _ => {}
            }
            pos += 8 + csz + (csz & 1);
        }

        let raw = pcm_data.context("WAV file missing data chunk")?;
        let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
        let frame_stride = bytes_per_sample * (num_ch as usize);
        let sample_count = raw.len() / frame_stride;
        let mut channels = vec![Vec::with_capacity(sample_count); num_ch as usize];

        for f in 0..sample_count {
            for c in 0..num_ch as usize {
                let o = f * frame_stride + c * bytes_per_sample;
                let s: i16 = match (audio_fmt, bits_per_sample) {
                    (1, 8) => ((raw[o] as i16) - 128) << 8,
                    (1, 16) => i16::from_le_bytes(raw[o..o + 2].try_into().unwrap()),
                    (1, 24) => {
                        let v = (raw[o] as i32)
                            | ((raw[o + 1] as i32) << 8)
                            | (((raw[o + 2] as i8) as i32) << 16);
                        (v >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16
                    }
                    (1, 32) => i16::from_le_bytes(raw[o + 2..o + 4].try_into().unwrap()),
                    (3, 32) => {
                        let fl = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
                        (fl.clamp(-1.0, 1.0) * 32767.0) as i16
                    }
                    _ => bail!("unsupported WAV format={audio_fmt} bits={bits_per_sample}"),
                };
                channels[c].push(s);
            }
        }

        if sample_count == 0 {
            bail!("the WAV file has no audio in it");
        }

        if let Some(old) = replaces {
            let wanted = old.channels.len().max(1);
            if wanted < channels.len() {
                let n = channels.len() as i32;
                let mixed: Vec<i16> = (0..sample_count)
                    .map(|f| (channels.iter().map(|c| c[f] as i32).sum::<i32>() / n) as i16)
                    .collect();
                channels = vec![mixed; wanted];
            }
            while channels.len() < wanted {
                channels.push(channels[0].clone());
            }
        }

        // Without loop points of its own, a WAV as long as the old wave keeps the old loop point,
        // and any other one repeats from the start.
        let looping = replaces.map_or(wav_loop.is_some(), |old| old.looping);
        let mut loop_start = 0usize;
        if looping {
            loop_start = match (wav_loop, replaces) {
                (Some((start, end)), _) if start < end && (start as usize) < sample_count => {
                    channels.iter_mut().for_each(|c| c.truncate(end as usize));
                    start as usize
                }
                (_, Some(old)) if old.sample_count as usize == sample_count => old.loop_start as usize,
                _ => 0,
            };
            // The game's loops start on an ADPCM frame. Move the start up and repeat that much at
            // the end, which plays the same.
            let shift = loop_start.next_multiple_of(14) - loop_start;
            for c in &mut channels {
                for k in 0..shift {
                    c.push(c[loop_start + k]);
                }
            }
            loop_start += shift;
        }
        let sample_count = channels[0].len();
        let loop_start = loop_start as u32;

        let mut bfwav = Self {
            encoding: WaveEncoding::DspAdpcm,
            looping,
            sample_rate,
            loop_start,
            sample_count: sample_count as u32,
            channels,
            raw_bytes: Vec::new(),
        };
        bfwav.raw_bytes = bfwav.to_bfwav_bytes();
        Ok(bfwav)
    }

    /// Encodes this audio into a Switch little-endian DSP-ADPCM BFWAV binary!
    pub fn to_bfwav_bytes(&self) -> Vec<u8> {
        let ch_count = self.channels.len().max(1);
        let mut encoded_ch: Vec<(Vec<u8>, DspAdpcmChannelInfo)> = Vec::with_capacity(ch_count);
        for c in 0..ch_count {
            let pcm = self.channels.get(c).map(|v| v.as_slice()).unwrap_or(&[]);
            encoded_ch.push(encode_dsp_adpcm(pcm, self.loop_start as usize));
        }

        // Build INFO block
        let mut info = Vec::new();
        info.extend_from_slice(b"INFO");
        info.extend_from_slice(&0u32.to_le_bytes()); // size filled below
        info.push(WaveEncoding::DspAdpcm as u8);
        info.push(if self.looping { 1 } else { 0 });
        info.extend_from_slice(&0u16.to_le_bytes());
        info.extend_from_slice(&self.sample_rate.to_le_bytes());
        info.extend_from_slice(&self.loop_start.to_le_bytes());
        info.extend_from_slice(&self.sample_count.to_le_bytes());
        info.extend_from_slice(&self.loop_start.to_le_bytes()); // original loop start
        let ch_table_start = info.len(); // ib + 20
        info.extend_from_slice(&(ch_count as u32).to_le_bytes());
        let ch_refs_pos = info.len();
        for _ in 0..ch_count {
            info.extend_from_slice(&0x7100u16.to_le_bytes());
            info.extend_from_slice(&0u16.to_le_bytes());
            info.extend_from_slice(&0u32.to_le_bytes());
        }

        // Channel info entries + ADPCM infos
        let mut ch_data_offsets = Vec::with_capacity(ch_count);
        let mut cur_data_off = 0x18usize; // puts the samples at a multiple of 0x20 in the file
        for (bytes, _) in &encoded_ch {
            ch_data_offsets.push(cur_data_off);
            cur_data_off += bytes.len().next_multiple_of(0x20);
        }

        for c in 0..ch_count {
            let ch_pos = info.len();
            let rel_ch = (ch_pos - ch_table_start) as u32;
            info[ch_refs_pos + c * 8 + 4..ch_refs_pos + c * 8 + 8]
                .copy_from_slice(&rel_ch.to_le_bytes());

            // ChannelInfo (20 bytes):
            // sample ref (type 0x1F00, pad, offset in DATA)
            info.extend_from_slice(&0x1F00u16.to_le_bytes());
            info.extend_from_slice(&0u16.to_le_bytes());
            info.extend_from_slice(&(ch_data_offsets[c] as u32).to_le_bytes());
            // ADPCM info ref (type 0x0300, pad, offset relative to this entry)
            info.extend_from_slice(&0x0300u16.to_le_bytes());
            info.extend_from_slice(&0u16.to_le_bytes());
            info.extend_from_slice(&((20 * (ch_count - c) + 46 * c) as u32).to_le_bytes());
            info.extend_from_slice(&0u32.to_le_bytes()); // reserved
        }
        // DspAdpcmInfo of every channel (46 bytes each)
        for (_, adpcm) in &encoded_ch {
            for &coeff in &adpcm.coeffs {
                info.extend_from_slice(&coeff.to_le_bytes());
            }
            info.extend_from_slice(&adpcm.pred_scale.to_le_bytes());
            info.extend_from_slice(&adpcm.hist1.to_le_bytes());
            info.extend_from_slice(&adpcm.hist2.to_le_bytes());
            info.extend_from_slice(&adpcm.loop_pred_scale.to_le_bytes());
            info.extend_from_slice(&adpcm.loop_hist1.to_le_bytes());
            info.extend_from_slice(&adpcm.loop_hist2.to_le_bytes());
            info.extend_from_slice(&0u16.to_le_bytes());
        }
        while info.len() % 32 != 0 {
            info.push(0);
        }
        let info_size = info.len() as u32;
        info[4..8].copy_from_slice(&info_size.to_le_bytes());

        // Build DATA block
        let mut data_blk = Vec::new();
        data_blk.extend_from_slice(b"DATA");
        data_blk.extend_from_slice(&0u32.to_le_bytes());
        for (c, (bytes, _)) in encoded_ch.iter().enumerate() {
            let target = 8 + ch_data_offsets[c];
            data_blk.resize(target, 0);
            data_blk.extend_from_slice(bytes);
        }
        while data_blk.len() % 32 != 0 {
            data_blk.push(0);
        }
        let data_size = data_blk.len() as u32;
        data_blk[4..8].copy_from_slice(&data_size.to_le_bytes());

        // File header (0x40 bytes)
        let info_off = 0x40u32;
        let data_off = info_off + info_size;
        let total_size = data_off + data_size;

        let mut out = Vec::with_capacity(total_size as usize);
        out.extend_from_slice(b"FWAV");
        out.extend_from_slice(&0xFEFFu16.to_le_bytes());
        out.extend_from_slice(&0x0040u16.to_le_bytes());
        out.extend_from_slice(&0x0001_0200u32.to_le_bytes()); // v1.2.0
        out.extend_from_slice(&total_size.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes()); // 2 sections
        out.extend_from_slice(&0u16.to_le_bytes());
        // INFO ref
        out.extend_from_slice(&0x7000u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&info_off.to_le_bytes());
        out.extend_from_slice(&info_size.to_le_bytes());
        // DATA ref
        out.extend_from_slice(&0x7001u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&data_off.to_le_bytes());
        out.extend_from_slice(&data_size.to_le_bytes());
        out.resize(0x40, 0);
        out.extend_from_slice(&info);
        out.extend_from_slice(&data_blk);
        out
    }

    /// Interleaved mono or stereo samples for playback.
    pub fn to_interleaved_f32(&self) -> (Vec<f32>, u16, u32) {
        let ch = self.channels.len().clamp(1, 2);
        let mut out = Vec::with_capacity(self.sample_count as usize * ch);
        for f in 0..self.sample_count as usize {
            for c in 0..ch {
                let s = self.channels.get(c).and_then(|v| v.get(f)).copied().unwrap_or(0);
                out.push(s as f32 / 32768.0);
            }
        }
        (out, ch as u16, self.sample_rate)
    }
}

/// A 16-bit WAV file from interleaved samples, with `looping` (start and end frame) as a loop point.
pub fn write_wav(samples: &[i16], channels: u16, rate: u32, looping: Option<(u32, u32)>) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut out = Vec::with_capacity(data_len + 112);
    let u32s = |out: &mut Vec<u8>, values: &[u32]| {
        values.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    };
    let riff = 4 + 24 + 8 + data_len + if looping.is_some() { 68 } else { 0 };
    out.extend_from_slice(b"RIFF");
    u32s(&mut out, &[riff as u32]);
    out.extend_from_slice(b"WAVEfmt ");
    let align = channels as u32 * 2;
    u32s(&mut out, &[16, 1 | (channels as u32) << 16, rate, rate * align, align | 16 << 16]);
    out.extend_from_slice(b"data");
    u32s(&mut out, &[data_len as u32]);
    samples.iter().for_each(|s| out.extend_from_slice(&s.to_le_bytes()));
    if let Some((start, end)) = looping {
        out.extend_from_slice(b"smpl");
        u32s(&mut out, &[60, 0, 0, 1_000_000_000 / rate.max(1), 60, 0, 0, 0, 1, 0]);
        u32s(&mut out, &[0, 0, start, end.saturating_sub(1), 0, 0]);
    }
    out
}

/// Decodes Nintendo GameCube/Wii/Switch 4-bit DSP-ADPCM (14 samples per 8-byte frame).
pub fn decode_dsp_adpcm(
    data: &[u8],
    sample_count: usize,
    coeffs: &[i16; 16],
    mut hist1: i16,
    mut hist2: i16,
) -> Vec<i16> {
    let mut out = Vec::with_capacity(sample_count);
    let mut pos = 0usize;
    while out.len() < sample_count && pos < data.len() {
        let header = data[pos];
        pos += 1;
        let scale = 1i32 << (header & 0x0F);
        let pred = ((header >> 4) & 0x07) as usize;
        let c1 = coeffs[pred * 2] as i32;
        let c2 = coeffs[pred * 2 + 1] as i32;

        for nib_idx in 0..14 {
            if out.len() >= sample_count {
                break;
            }
            let byte_idx = pos + (nib_idx / 2);
            if byte_idx >= data.len() {
                break;
            }
            let byte = data[byte_idx];
            let nib_u = if nib_idx % 2 == 0 {
                (byte >> 4) & 0x0F
            } else {
                byte & 0x0F
            };
            let nib = if nib_u >= 8 { nib_u as i32 - 16 } else { nib_u as i32 };
            let sample =
                (((nib * scale) << 11) + 1024 + (c1 * (hist1 as i32) + c2 * (hist2 as i32))) >> 11;
            let clamped = sample.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            hist2 = hist1;
            hist1 = clamped;
            out.push(clamped);
        }
        pos += 7;
    }
    out
}

/// Picks the 8 predictors for a sound: the best one for each frame by least squares, grouped into 8.
fn compute_coeffs(pcm: &[i16]) -> [i16; 16] {
    let at = |i: isize| if i < 0 { 0.0 } else { pcm.get(i as usize).copied().unwrap_or(0) as f64 };
    let frames: Vec<([f64; 2], f64)> = (0..pcm.len().div_ceil(14))
        .map(|f| {
            let (mut aa, mut bb, mut ab, mut ya, mut yb, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
            for i in (f * 14) as isize..(f * 14 + 14) as isize {
                let (y, a, b) = (at(i), at(i - 1), at(i - 2));
                aa += a * a;
                bb += b * b;
                ab += a * b;
                ya += y * a;
                yb += y * b;
                yy += y * y;
            }
            let det = aa * bb - ab * ab;
            let (mut c1, mut c2) = (0.0, 0.0);
            if det.abs() > 1e-6 {
                c1 = (ya * bb - yb * ab) / det;
                c2 = (yb * aa - ya * ab) / det;
            }
            c2 = c2.clamp(-0.999, 0.999);
            let limit = (1.0 - c2) * 0.999;
            ([c1.clamp(-limit, limit), c2], (1.0 + yy).ln())
        })
        .collect();
    if frames.is_empty() {
        return [0; 16];
    }

    // Start from the mean and split it three times, settling the groups after each split.
    let mut centers = vec![[0.0f64; 2]];
    for round in 0..=3 {
        if round > 0 {
            centers = centers.iter().flat_map(|c| [1.01, 0.99].map(|k| c.map(|v| v * k))).collect();
        }
        for _ in 0..12 {
            let mut sums = vec![([0.0f64; 2], 0.0f64); centers.len()];
            for (p, w) in &frames {
                let distance = |c: &[f64; 2]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                let nearest = (0..centers.len())
                    .min_by(|&a, &b| distance(&centers[a]).total_cmp(&distance(&centers[b])))
                    .unwrap();
                sums[nearest].0[0] += p[0] * w;
                sums[nearest].0[1] += p[1] * w;
                sums[nearest].1 += w;
            }
            for (c, (sum, w)) in centers.iter_mut().zip(sums) {
                if w > 0.0 {
                    *c = sum.map(|v| v / w);
                }
            }
        }
    }
    let mut out = [0i16; 16];
    for (o, v) in out.iter_mut().zip(centers.iter().flatten()) {
        *o = (v * 2048.0).round() as i16;
    }
    out
}

/// Encodes PCM16 mono channel into Switch DSP-ADPCM frames by searching optimal predictor & scale per 14-sample block.
pub fn encode_dsp_adpcm(pcm: &[i16], loop_start: usize) -> (Vec<u8>, DspAdpcmChannelInfo) {
    let coeffs = compute_coeffs(pcm);
    let frame_count = (pcm.len() + 13) / 14;
    let mut out = Vec::with_capacity(frame_count * 8);
    let mut hist1 = 0i32;
    let mut hist2 = 0i32;
    let mut first_ps = 0u16;
    let mut loop_ps = 0u16;
    let mut loop_h1 = 0i16;
    let mut loop_h2 = 0i16;
    let loop_frame = loop_start / 14;

    for f in 0..frame_count {
        let start = f * 14;
        let len = (pcm.len() - start).min(14);
        let mut block = [0i16; 14];
        block[..len].copy_from_slice(&pcm[start..start + len]);

        let mut best_err = f64::INFINITY;
        let mut best_hdr = 0u8;
        let mut best_nibs = [0u8; 14];
        let mut best_h1 = hist1;
        let mut best_h2 = hist2;

        for pred in 0..8usize {
            let c1 = coeffs[pred * 2] as i32;
            let c2 = coeffs[pred * 2 + 1] as i32;

            // Estimate max residual to choose initial scale
            let mut max_res = 0i32;
            let mut th1 = hist1;
            let mut th2 = hist2;
            for &s in &block[..len] {
                let p = (c1 * th1 + c2 * th2 + 1024) >> 11;
                let res = (s as i32 - p).abs();
                if res > max_res {
                    max_res = res;
                }
                th2 = th1;
                th1 = s as i32;
            }
            let mut scale_exp = 0u32;
            while scale_exp < 12 && (7 << scale_exp) < max_res {
                scale_exp += 1;
            }

            // Try scale_exp and scale_exp+1 to avoid clipping overshoot
            for &se in &[scale_exp, (scale_exp + 1).min(12)] {
                let scale = 1i32 << se;
                let mut h1 = hist1;
                let mut h2 = hist2;
                let mut err = 0.0f64;
                let mut nibs = [0u8; 14];
                for i in 0..len {
                    let target = block[i] as i32;
                    let predicted = (c1 * h1 + c2 * h2 + 1024) >> 11;
                    let diff = target - predicted;
                    let q = ((diff as f32 / scale as f32).round() as i32).clamp(-8, 7);
                    nibs[i] = (q & 0x0F) as u8;
                    let recon = ((((q * scale) << 11) + 1024 + c1 * h1 + c2 * h2) >> 11)
                        .clamp(i16::MIN as i32, i16::MAX as i32);
                    let d = (target - recon) as f64;
                    err += d * d;
                    h2 = h1;
                    h1 = recon;
                }
                if err < best_err {
                    best_err = err;
                    best_hdr = ((pred as u8) << 4) | (se as u8);
                    best_nibs = nibs;
                    best_h1 = h1;
                    best_h2 = h2;
                }
            }
        }

        if f == 0 {
            first_ps = best_hdr as u16;
        }
        if f == loop_frame {
            loop_ps = best_hdr as u16;
            loop_h1 = hist1 as i16;
            loop_h2 = hist2 as i16;
        }

        out.push(best_hdr);
        for i in 0..7 {
            out.push((best_nibs[i * 2] << 4) | (best_nibs[i * 2 + 1] & 0x0F));
        }
        hist1 = best_h1;
        hist2 = best_h2;
    }

    let info = DspAdpcmChannelInfo {
        coeffs,
        pred_scale: first_ps,
        hist1: 0,
        hist2: 0,
        loop_pred_scale: loop_ps,
        loop_hist1: loop_h1,
        loop_hist2: loop_h2,
    };
    (out, info)
}
