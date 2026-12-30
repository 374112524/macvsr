//! Video I/O (ffmpeg/ffprobe), PIL-compatible video preprocessing, chunk planning, and the
//! end-to-end streamed video restore pipeline.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Instant;

use crate::color;
use crate::dump;
use crate::engine::Engine;
use crate::metadata;
use crate::image::{resize_and_soften, resize_bicubic, Rgb8, Resolution};
use crate::ops::{half_from_f32, half_to_f32};
use crate::metal::Buf;

pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub frame_count: usize,
    pub has_audio: bool,
}

fn ffmpeg() -> String {
    ffmpeg_embed::find_tool("ffmpeg", &["SV_FFMPEG", "FFMPEG"])
}

fn ffprobe() -> String {
    ffmpeg_embed::find_tool("ffprobe", &["SV_FFPROBE", "FFPROBE"])
}

fn parse_rate(s: &str) -> Option<f64> {
    if let Some((a, b)) = s.split_once('/') {
        let a: f64 = a.parse().ok()?;
        let b: f64 = b.parse().ok()?;
        if b > 0.0 && a > 0.0 {
            return Some(a / b);
        }
        return None;
    }
    let v: f64 = s.parse().ok()?;
    if v > 0.0 { Some(v) } else { None }
}

pub fn probe(path: &str) -> Result<VideoInfo, String> {
    let out = Command::new(ffprobe())
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            path,
        ])
        .output()
        .map_err(|e| format!("ffprobe spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe json: {e}"))?;
    let streams = v["streams"]
        .as_array()
        .ok_or_else(|| "ffprobe: no streams".to_string())?;
    let mut video: Option<&serde_json::Value> = None;
    let mut has_audio = false;
    for s in streams {
        match s["codec_type"].as_str().unwrap_or("") {
            "video" if video.is_none() => video = Some(s),
            "audio" => has_audio = true,
            _ => {}
        }
    }
    let v = video.ok_or_else(|| format!("no video stream in {path}"))?;
    let width = v["width"].as_u64().ok_or("missing video width")? as usize;
    let height = v["height"].as_u64().ok_or("missing video height")? as usize;
    let fps = v["avg_frame_rate"]
        .as_str()
        .and_then(parse_rate)
        .or_else(|| v["r_frame_rate"].as_str().and_then(parse_rate))
        .ok_or("could not determine fps")?;
    if !(fps > 0.0 && fps.is_finite() && fps < 1000.0) {
        return Err(format!("invalid video fps {fps} in {path}"));
    }
    let frame_count = match v["nb_frames"].as_str().and_then(|s| s.parse::<usize>().ok()) {
        Some(n) if n > 0 => n,
        _ => {
            let dur = v["duration"]
                .as_str()
                .and_then(|s| s.parse::<f64>().ok())
                .ok_or("could not determine frame count")?;
            (dur * fps).round().max(1.0) as usize
        }
    };
    Ok(VideoInfo {
        width,
        height,
        fps,
        frame_count,
        has_audio,
    })
}

pub struct FrameStream {
    child: Child,
    stdout: Option<std::process::ChildStdout>,
    frame_bytes: usize,
    w: usize,
    h: usize,
    produced: usize,
    limit: usize,
    buf_start: usize,
    buf: Vec<Rgb8>,
    reaped: bool,
}

impl FrameStream {
    pub fn new(path: &str, info: &VideoInfo, start_seconds: f64, limit: usize) -> Result<Self, String> {
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-v", "error"]);
        if start_seconds > 0.0 {
            cmd.args(["-ss", &format!("{start_seconds:.9}")]);
        }
        cmd.args(["-i", path, "-frames:v", &limit.to_string()]);
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg decode spawn failed: {e}"))?;
        let stdout = child.stdout.take().ok_or("ffmpeg stdout missing")?;
        Ok(Self {
            child,
            stdout: Some(stdout),
            frame_bytes: info.width * info.height * 3,
            w: info.width,
            h: info.height,
            produced: 0,
            limit,
            buf_start: 0,
            buf: Vec::new(),
            reaped: false,
        })
    }

    pub fn window(&mut self, start: usize, end: usize) -> Result<&[Rgb8], String> {
        if start < self.buf_start {
            return Err(format!("internal frame window underflow: {start} < {}", self.buf_start));
        }
        let evict = (start - self.buf_start).min(self.buf.len());
        if evict > 0 {
            self.buf.drain(0..evict);
            self.buf_start += evict;
        }
        let target_end = end.min(self.limit);
        while self.buf_start + self.buf.len() < target_end {
            let mut data = vec![0u8; self.frame_bytes];
            let stdout = self.stdout.as_mut().unwrap();
            match stdout.read_exact(&mut data) {
                Ok(()) => {
                    self.buf.push(Rgb8 { w: self.w, h: self.h, data });
                    self.produced += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Err(format!(
                        "decoded {} frames, expected {}",
                        self.buf_start + self.buf.len(),
                        self.limit
                    ));
                }
                Err(e) => return Err(format!("read frames: {e}")),
            }
        }
        let a = start - self.buf_start;
        let b = target_end - self.buf_start;
        Ok(&self.buf[a..b])
    }

    pub fn finish(mut self) -> Result<(), String> {
        self.buf.clear();
        drop(self.stdout.take());
        let status = self.child.wait().map_err(|e| format!("ffmpeg decode wait: {e}"))?;
        self.reaped = true;
        if !status.success() {
            return Err(format!("ffmpeg decode failed (status {status})"));
        }
        Ok(())
    }
}

impl Drop for FrameStream {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn center_crop_to_multiple(img: &Rgb8, factor: usize) -> Rgb8 {
    let cw = img.w - (img.w % factor);
    let ch = img.h - (img.h % factor);
    let left = (img.w - cw) / 2;
    let top = (img.h - ch) / 2;
    let mut data = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        let s = ((top + y) * img.w + left) * 3;
        let d = y * cw * 3;
        data[d..d + cw * 3].copy_from_slice(&img.data[s..s + cw * 3]);
    }
    Rgb8 { w: cw, h: ch, data }
}

fn video_preprocess_frame(
    frame: &Rgb8,
    res: &Resolution,
    softness: f32,
    tw: usize,
    th: usize,
) -> Rgb8 {
    let (resized, _, _) = resize_and_soften(frame, res, softness);
    let cropped = center_crop_to_multiple(&resized, 16);
    if cropped.w != tw || cropped.h != th {
        resize_bicubic(&cropped, tw, th)
    } else {
        cropped
    }
}

pub fn video_dims(first: &Rgb8, res: &Resolution, softness: f32) -> (usize, usize) {
    let (resized, _, _) = resize_and_soften(first, res, softness);
    let cropped = center_crop_to_multiple(&resized, 16);
    (cropped.h, cropped.w)
}

fn frame_to_norm_f32(img: &Rgb8) -> Vec<f32> {
    let mut out = vec![0f32; img.w * img.h * 3];
    for (i, &p) in img.data.iter().enumerate() {
        let v = (p as f32 / 255.0f32).clamp(0.0, 1.0);
        out[i] = v * 2.0f32 - 1.0f32;
    }
    out
}

fn video_f16_to_rgb8(tokens: &[u16], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * 3];
    for i in 0..n * 3 {
        let v = half_to_f32(tokens[i]);
        let t = (v * 0.5f32 + 0.5f32).clamp(0.0, 1.0);
        let r = (t * 255.0f32).round_ties_even().clamp(0.0, 255.0);
        out[i] = r as u8;
    }
    out
}

pub fn padded_frame_count(frame_count: usize) -> usize {
    if frame_count == 1 || (frame_count - 1) % 4 == 0 {
        frame_count
    } else {
        frame_count + (4 - ((frame_count - 1) % 4))
    }
}

pub fn latent_frame_count(frame_count: usize) -> usize {
    if frame_count == 1 {
        1
    } else {
        ((frame_count - 1) / 4) + 1
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub input_start: usize,
    pub input_end: usize,
    pub trim_leading: usize,
    pub output_count: usize,
    pub target_input_frames: usize,
}

pub fn plan_chunks(
    frame_count: usize,
    chunk_size: usize,
    overlap: usize,
    adaptive_tail: bool,
) -> Result<Vec<Chunk>, String> {
    if frame_count == 0 {
        return Err("frame_count must be > 0".into());
    }
    if chunk_size == 0 || chunk_size > 1 && (chunk_size - 1) % 4 != 0 {
        return Err("temporal chunk size must satisfy 4n+1 (or 1)".into());
    }
    if overlap % 4 != 0 {
        return Err("temporal chunk overlap must be a multiple of 4".into());
    }
    if overlap >= chunk_size {
        return Err("temporal chunk overlap must be smaller than chunk size".into());
    }
    let mut chunks = Vec::new();
    let input_frame_count = chunk_size.min(frame_count);
    let output_stride = if input_frame_count >= frame_count {
        input_frame_count
    } else {
        input_frame_count - overlap - 1
    };
    if output_stride == 0 {
        return Err("overlap leaves zero output frames per chunk".into());
    }
    let mut output_start = 0usize;
    while output_start < frame_count {
        let remaining = frame_count - output_start;
        let mut input_start = output_start.saturating_sub(overlap);
        let input_end = frame_count.min(input_start + input_frame_count);
        if input_end - input_start < input_frame_count {
            if adaptive_tail {
                let minimum = 5usize;
                if input_end - input_start < minimum {
                    let v = (input_end as isize - minimum as isize).div_euclid(4) * 4;
                    input_start = v.max(0) as usize;
                } else {
                    input_start = (input_start / 4) * 4;
                }
            } else {
                let v = (input_end as isize - input_frame_count as isize).div_euclid(4) * 4;
                input_start = v.max(0) as usize;
            }
        }
        let output_count = if input_end >= frame_count {
            remaining
        } else {
            output_stride.min(remaining)
        };
        let trim_leading = output_start - input_start;
        let target_input_frames = padded_frame_count(input_end - input_start);
        chunks.push(Chunk {
            input_start,
            input_end,
            trim_leading,
            output_count,
            target_input_frames,
        });
        output_start += output_count;
    }
    Ok(chunks)
}

struct VideoWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    temp_path: String,
    final_path: String,
}

impl VideoWriter {
    fn spawn(
        out_path: &str,
        width: usize,
        height: usize,
        fps: f64,
        source_path: &str,
        copy_audio: bool,
        audio_start_secs: f64,
        duration_secs: f64,
    ) -> Result<VideoWriter, String> {
        let p = std::path::Path::new(out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let parent = p.parent().map(|x| x.to_path_buf()).unwrap_or_default();
        let temp_path = parent
            .join(format!(".{stem}.seedvr2tmp-{}.{ext}", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-y", "-v", "error"]);
        cmd.args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &format!("{fps:.6}"),
            "-i",
            "pipe:0",
        ]);
        if copy_audio {
            if audio_start_secs > 0.0 {
                cmd.args(["-ss", &format!("{audio_start_secs:.9}")]);
            }
            cmd.args(["-i", source_path]);
        } else {
            cmd.arg("-an");
        }
        cmd.args([
            "-vf",
            "scale=out_color_matrix=bt601,setparams=color_primaries=bt709:color_trc=bt709:colorspace=smpte170m",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ]);
        if copy_audio {
            cmd.args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "copy",
                "-t",
                &format!("{duration_secs:.6}"),
            ]);
        }
        cmd.arg(&temp_path);
        cmd.stdin(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg encode spawn failed: {e}"))?;
        let stdin = child.stdin.take();
        Ok(VideoWriter {
            child,
            stdin,
            temp_path,
            final_path: out_path.to_string(),
        })
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        let s = self.stdin.as_mut().ok_or("ffmpeg stdin closed")?;
        s.write_all(rgb).map_err(|e| format!("ffmpeg write: {e}"))
    }

    fn close(mut self) -> Result<(), String> {
        drop(self.stdin.take());
        let status = self.child.wait().map_err(|e| format!("ffmpeg wait: {e}"))?;
        let mut err = String::new();
        if let Some(mut s) = self.child.stderr.take() {
            let _ = s.read_to_string(&mut err);
        }
        if !status.success() {
            let _ = std::fs::remove_file(&self.temp_path);
            return Err(format!("ffmpeg encode failed: {}", err.trim()));
        }
        std::fs::rename(&self.temp_path, &self.final_path)
            .map_err(|e| format!("rename output: {e}"))?;
        Ok(())
    }

    fn abort(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.temp_path);
    }
}

#[derive(Clone)]
pub struct VideoOpts {
    pub input: String,
    pub output: String,
    pub model_dir: String,
    pub resolution: String,
    pub softness: f32,
    pub seed: u64,
    pub steps: usize,
    pub color_correction: String,
    pub temporal_chunk_size: usize,
    pub temporal_chunk_overlap: usize,
    pub chunk_size_explicit: bool,
    pub chunk_overlap_explicit: bool,
    pub adaptive_tail: bool,
    pub start_seconds: f64,
    pub max_frames: Option<usize>,
    pub drop_audio: bool,
    pub vae_encode_tile: Option<(usize, usize, usize)>,
    pub vae_decode_tile: Option<(usize, usize, usize)>,
    pub force_unsafe_memory_profile: bool,
    pub validate_health: bool,
    pub metadata: bool,
    pub overwrite: bool,
    pub profile: bool,
    pub dump_dir: Option<String>,
    pub model_label: String,
    pub model_arg: Option<String>,
    pub variant: String,
    pub source_layout: String,
    pub quantize_bits: u32,
    pub fp16_flag: bool,
    pub fast_cc: bool,
    pub low_ram_requested: bool,
    pub low_ram_effective: bool,
    pub cache_limit_gb: f64,
    pub json_events: bool,
    pub progress: bool,
    pub vae_tiling_requested: bool,
    pub auto_shrink_tile: bool,
    /// True when the tile came from an explicit CLI flag (not the built-in default).
    pub enc_tile_explicit: bool,
    pub dec_tile_explicit: bool,
}

pub struct VideoRunError {
    pub msg: String,
    pub is_usage: bool,
    pub diagnostics_path: Option<String>,
    pub step: usize,
    pub total_steps: usize,
    pub progress: f64,
    pub event_emitted: bool,
    pub error_type: String,
}

impl From<String> for VideoRunError {
    fn from(msg: String) -> Self {
        Self {
            msg,
            is_usage: false,
            diagnostics_path: None,
            step: 0,
            total_steps: 0,
            progress: 0.0,
            event_emitted: false,
            error_type: "RuntimeError".into(),
        }
    }
}

impl From<&str> for VideoRunError {
    fn from(msg: &str) -> Self {
        Self::from(msg.to_string())
    }
}

fn vusage(msg: impl Into<String>) -> VideoRunError {
    VideoRunError {
        msg: msg.into(),
        is_usage: true,
        diagnostics_path: None,
        step: 0,
        total_steps: 0,
        progress: 0.0,
        event_emitted: false,
        error_type: "CliArgumentError".into(),
    }
}

fn vhealth(msg: String) -> VideoRunError {
    VideoRunError { error_type: "VideoHealthError".into(), ..VideoRunError::from(msg) }
}

fn round_n(x: f64, n: u32) -> f64 {
    let p = 10f64.powi(n as i32);
    (x * p).round() / p
}

fn dump_latents_nchw(dir: &str, name: &str, buf: &Buf, tl: usize, hl: usize, wl: usize) -> Result<(), String> {
    let s = buf.as_f16_slice();
    let mut out = vec![0f32; 16 * tl * hl * wl];
    for ti in 0..tl {
        for y in 0..hl {
            for x in 0..wl {
                let row = (ti * hl + y) * wl + x;
                for c in 0..16 {
                    out[(c * tl + ti) * hl * wl + y * wl + x] = half_to_f32(s[row * 16 + c]);
                }
            }
        }
    }
    dump::write_f32_dump(dir, name, &[16, tl, hl, wl], &out)
}

/// Peak GPU working set for one video chunk (bytes).
///
/// Calibrated `phys_footprint` peak model (GiB, Activity Monitor / TASK_VM_INFO
/// ledger), fitted against stage-reset measurements on 48 GiB Apple Silicon:
///   DiT:  5.118 + 0.000110811 * l            (l = tl * (hl/2) * (wl/2), tl=(t-1)/4+1)
///         4 points (1x/2x × 24/121f), residuals <0.5%.
///   ENC:  6.0 + 17.4 * enc_tile_MP * (enc_bytes/2)
///   DEC:  6.7 + 20.9 * dec_tile_MP * dec_bytes
///   VAE encoder-retention penalty (uncommitted command buffer) depends on
///   SV_VAE_SUBMIT_EVERY: 0=+8.59, 1-2=+3.0, 3-8=0, 9-16=+1.90 GiB.
/// ENC/DEC/DIT run sequentially, so the overall peak is max(), not sum().
/// Intercepts include resident weights (~4.4 GiB) and pool baseline.
fn estimate_working_set_bytes(
    padded_frames: usize,
    height: usize,
    width: usize,
    enc_area_mp: f64,
    dec_area_mp: f64,
    enc_bytes: u64,
    dec_bytes: u64,
) -> u64 {
    let tl = (padded_frames.saturating_sub(1)) / 4 + 1;
    let l = (tl as f64) * (height / 16).max(1) as f64 * (width / 16).max(1) as f64;
    let dit_gib = 5.118 + 0.000110811 * l;
    // Short clips (<6 VAE slices) accumulate less encoder-retained working set
    // than the 24f/6-slice calibration points; 1080p 5f measured 18.67 GiB enc
    // vs 24.50 GiB from the 6-slice fit.
    let slices = tl.min(6) as f64;
    let enc_gib = 6.0 + 17.4 * enc_area_mp * (enc_bytes as f64 / 2.0) - (6.0 - slices) * 0.96;
    let dec_gib = 6.7 + 20.9 * dec_area_mp * (dec_bytes as f64) - (6.0 - slices) * 0.32;
    let retention_gib = match crate::vae_video::vae_submit_every() {
        0 => 8.59,
        1..=2 => 3.0,
        3..=8 => 0.0,
        9..=16 => 1.90,
        _ => 2.0,
    };
    let vae_gib = enc_gib.max(dec_gib) + retention_gib;
    (dit_gib.max(vae_gib) * (1u64 << 30) as f64) as u64
}

/// Largest spatial tile area (megapixels) actually produced by the encode/decode
/// strip planners, mirroring engine.rs + tile.rs. Used by the calibrated estimator.
fn enc_tile_area_mp(h: usize, w: usize, tile: Option<(usize, usize, usize)>) -> f64 {
    let Some((short_cap, _, ov)) = tile else {
        return h as f64 * w as f64 / 1e6;
    };
    let (h_lat, w_lat) = (h / 8, w / 8);
    let t = (short_cap.max(1) / 8).max(1);
    let o = (ov / 8).min(t.saturating_sub(1));
    let (ys, xs) = if w_lat <= h_lat {
        (crate::tile::short_side_strip_ranges(h_lat, t, o), vec![(0, w_lat)])
    } else {
        (vec![(0, h_lat)], crate::tile::short_side_strip_ranges(w_lat, t, o))
    };
    let mut max_area = 0usize;
    for (y0, y1) in &ys {
        for (x0, x1) in &xs {
            max_area = max_area.max((y1 - y0) * (x1 - x0) * 64);
        }
    }
    max_area as f64 / 1e6
}

fn dec_tile_area_mp(h: usize, w: usize, tile: Option<(usize, usize, usize)>) -> f64 {
    let Some((short_cap, long_cap, ov)) = tile else {
        return h as f64 * w as f64 / 1e6;
    };
    let (hl, wl) = (h / 8, w / 8);
    let (h_cap, v_cap) = if hl <= wl {
        (short_cap.max(1), long_cap.max(1))
    } else {
        (long_cap.max(1), short_cap.max(1))
    };
    let (th, tw) = ((h_cap / 8).max(1), (v_cap / 8).max(1));
    if hl <= th && wl <= tw {
        return h as f64 * w as f64 / 1e6;
    }
    let ovh = (ov / 8).min(th.saturating_sub(1));
    let ovw = (ov / 8).min(tw.saturating_sub(1));
    let ys = crate::tile::short_side_strip_ranges(hl, th, ovh);
    let xs = crate::tile::short_side_strip_ranges(wl, tw, ovw);
    let mut max_area = 0usize;
    for (y0, y1) in &ys {
        for (x0, x1) in &xs {
            max_area = max_area.max((y1 - y0) * (x1 - x0) * 64);
        }
    }
    max_area as f64 / 1e6
}

/// Activation element width for the video VAE encoder/decoder. Mirrors Engine::load
/// (SV_W8_VAE=0|1|enc|dec, default dec). 1 byte = int8 W8A8, 2 bytes = fp16.
fn vae_activation_bytes() -> (u64, u64) {
    let raw = std::env::var("SV_W8_VAE").unwrap_or_else(|_| {
        if std::env::var("SV_W8").map(|v| v != "0").unwrap_or(false) {
            "1".to_string()
        } else {
            "dec".to_string()
        }
    });
    let (enc_w8, dec_w8) = match raw.as_str() {
        "0" | "off" | "false" => (false, false),
        "1" | "all" | "true" => (true, true),
        "enc" => (true, false),
        "dec" => (false, true),
        _ => (false, true),
    };
    (
        if enc_w8 { 1 } else { 2 },
        if dec_w8 { 1 } else { 2 },
    )
}

/// Empirical GPU-side working-set ceiling. On Apple Silicon the Metal command
/// buffer starts failing with kIOGPUCommandBufferCallbackErrorOutOfMemory well
/// before host memory is exhausted (host budget reports ~12 GB while allocation
/// dies at 6-9 GB of activations). Measured on M5 Pro:
///   1280x960@5f no-tile ~5.6 GB -> OK
///   4K@1f        no-tile ~7.5 GB -> OOM
///   1080p@5f     no-tile ~9.4 GB -> OOM
/// Keep a conservative 6 GB cap for the *no-tiling* case; with VAE tiling on,
/// the pixel-space term is bounded by the tile edge and this cap is not reached.
/// Overridable with --force-unsafe-video-memory.
const GPU_WORKING_SAFE_BYTES: u64 = 6_000_000_000;

/// With periodic VAE pool flushing (no-tiling path), the working set is bounded by
/// the flush interval rather than by all frames at once. Measured peak for 1080p 5f
/// with SV_FLUSH_EVERY=2 was ~21 GB (alloc high-water), and it completed without OOM;
/// the OOM threshold before flushing was ~13.7 GB. Keep headroom above the observed
/// peak but well below the device's 40 GB recommended working set.
const FLUSH_MODE_SAFE_BYTES: u64 = 24_000_000_000;

/// Available memory budget for the current process, calibrated against the
/// system phys_footprint safe ceiling (~30 GiB on a 48 GiB M5 Pro).
/// Uses hw.memsize + reclaimable vm_stat pages (incl. compressor-occupied and
/// purgeable) + swap pressure; does NOT subtract resident weights (already
/// wired/active, absent from free/inactive/speculative) and does NOT halve.
fn host_safe_budget_bytes(_resident_weights: u64) -> u64 {
    let total = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .unwrap_or(32_000_000_000);
    let mut page = 16384u64;
    let mut pages = 0u64;
    if let Ok(vm) = Command::new("vm_stat").output() {
        let txt = String::from_utf8_lossy(&vm.stdout);
        for (i, line) in txt.lines().enumerate() {
            if i == 0 {
                if let Some(p) = line.split("page size of").nth(1) {
                    if let Some(n) = p.split("bytes").next() {
                        page = n.trim().trim_end_matches(')').trim().parse().unwrap_or(16384);
                    }
                }
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                if matches!(key,
                    "Pages free" | "Pages inactive" | "Pages speculative"
                    | "Pages purgeable" | "Pages occupied by compressor")
                {
                    let digits: String = v.trim().chars().filter(|c| c.is_ascii_digit()).collect();
                    if let Ok(n) = digits.parse::<u64>() { pages += n; }
                }
            }
        }
    }
    let reclaimable = (pages * page) as f64;
    let mut budget = (total as f64 * 0.68).min(reclaimable * 0.85);
    // Swap pressure guard: when swap is nearly full, back off further.
    if let Ok(sw) = Command::new("sysctl").arg("vm.swapusage").output() {
        let txt = String::from_utf8_lossy(&sw.stdout);
        let gb = |k: &str| -> Option<f64> {
            let tok = txt.split(k).nth(1)?.split_whitespace().next()?;
            let (num, mult) = match tok.chars().last()? {
                'K' => (&tok[..tok.len() - 1], 1.0 / (1024.0 * 1024.0)),
                'M' => (&tok[..tok.len() - 1], 1.0 / 1024.0),
                'G' => (&tok[..tok.len() - 1], 1.0),
                'T' => (&tok[..tok.len() - 1], 1024.0),
                _ => (tok, 1.0),
            };
            Some(num.parse::<f64>().ok()? * mult)
        };
        if let (Some(used), Some(swap_total)) = (gb("used ="), gb("total =")) {
            if swap_total > 0.0 && used / swap_total > 0.80 {
                budget *= 0.80;
            }
        }
    }
    (budget.round() as u64).clamp(8_000_000_000, 32_000_000_000)
}

fn py_float_str(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        v.to_string()
    }
}

fn file_luma_health(path: &str, tw: usize, th: usize, expected_frames: usize, expected_fps: f64) -> Result<serde_json::Value, String> {
    let meta = std::fs::metadata(path).map_err(|_| format!("Video health check failed: {path} does not exist."))?;
    if meta.len() == 0 {
        return Err(format!("Video health check failed: {path} is empty."));
    }
    let out_probe = probe(path)?;
    if out_probe.width != tw {
        return Err(format!("Video health check failed: expected width {tw}, got {}.", out_probe.width));
    }
    if out_probe.height != th {
        return Err(format!("Video health check failed: expected height {th}, got {}.", out_probe.height));
    }
    let dec = Command::new(ffmpeg())
        .args(["-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .map_err(|e| format!("Video health check failed: could not decode frames safely in a child process for {path}: {e}"))?;
    if !dec.status.success() {
        return Err(format!(
            "Video health check failed: could not decode frames safely in a child process for {path}."
        ));
    }
    let flen = tw * th * 3;
    let n_frames = dec.stdout.len() / flen;
    if n_frames == 0 {
        return Err(format!("Video health check failed: {path} contains no decodable frames."));
    }
    if n_frames != expected_frames {
        return Err(format!(
            "Video health check failed: expected {expected_frames} frames, decoded {n_frames}."
        ));
    }
    if (out_probe.fps - expected_fps).abs() > 0.1 {
        return Err(format!(
            "Video health check failed: expected fps {expected_fps}, got {}.",
            out_probe.fps
        ));
    }
    let px_count = tw * th;
    let mut luma_min = f64::INFINITY;
    let mut luma_max = f64::NEG_INFINITY;
    let mut luma_mean_sum = 0.0f64;
    let mut delta_sum = 0.0f64;
    let mut prev: Option<Vec<f32>> = None;
    for f in 0..n_frames {
        let buf = &dec.stdout[f * flen..(f + 1) * flen];
        let mut luma = vec![0f32; px_count];
        let mut fsum = 0.0f64;
        let mut fmin = f32::INFINITY;
        let mut fmax = f32::NEG_INFINITY;
        for i in 0..px_count {
            let r = buf[i * 3] as f32;
            let g = buf[i * 3 + 1] as f32;
            let b = buf[i * 3 + 2] as f32;
            let l = 0.2126f32 * r + 0.7152f32 * g + 0.0722f32 * b;
            luma[i] = l;
            if l < fmin { fmin = l; }
            if l > fmax { fmax = l; }
            fsum += l as f64;
        }
        luma_min = luma_min.min(fmin as f64);
        luma_max = luma_max.max(fmax as f64);
        luma_mean_sum += fsum / px_count as f64;
        if let Some(pv) = &prev {
            let mut dsum = 0.0f64;
            for i in 0..px_count {
                dsum += (luma[i] - pv[i]).abs() as f64;
            }
            delta_sum += dsum / px_count as f64;
        }
        prev = Some(luma);
    }
    if luma_max <= 2.0 {
        return Err(format!(
            "Video health check failed: every decoded frame is effectively black (luma_range={luma_min:.4}..{luma_max:.4})."
        ));
    }
    if luma_min >= 253.0 {
        return Err(format!(
            "Video health check failed: every decoded frame is effectively white (luma_range={luma_min:.4}..{luma_max:.4})."
        ));
    }
    Ok(serde_json::json!({
        "source": path,
        "frame_count": n_frames,
        "width": tw,
        "height": th,
        "fps": out_probe.fps,
        "luma_min": luma_min,
        "luma_max": luma_max,
        "luma_mean": luma_mean_sum / n_frames as f64,
        "mean_temporal_delta": if n_frames > 1 { serde_json::json!(delta_sum / (n_frames - 1) as f64) } else { serde_json::Value::Null }
    }))
}

pub struct VideoPlan {
    pub res: Resolution,
    pub info: VideoInfo,
    pub stream: FrameStream,
    pub th: usize,
    pub tw: usize,
    pub hl: usize,
    pub wl: usize,
    pub total_tl: usize,
    pub copy_audio: bool,
    pub eff_chunk_size: usize,
    pub eff_chunk_overlap: usize,
    pub restore_plan_json: serde_json::Value,
    pub budget: u64,
    pub est_chunk: u64,
    pub chunks: Vec<Chunk>,
    pub actual_clip_start_seconds: f64,
    pub duration: f64,
    pub total_chunks: usize,
    pub risk_level: String,
    pub requested: usize,
    pub tiling_active: bool,
    pub default_res: String,
    pub route_reason: String,
    pub clip_start_frame: usize,
    pub chunk_pixel_volume: usize,
    pub enc_tile: Option<(usize, usize, usize)>,
    pub dec_tile: Option<(usize, usize, usize)>,
}

pub fn preflight_plan(opts: &VideoOpts) -> Result<(), VideoRunError> {
    compute_video_plan(opts).map(|_| ())
}

/// Low-RAM helper: try progressively smaller (encode square, decode rectangular)
/// tile tiers until the calibrated phys_footprint estimate fits the safe budget.
/// Explicit --vae-encode-tile-size / --vae-decode-tile-size overrides are respected.
fn auto_shrink_tiles(
    h: usize,
    w: usize,
    padded: usize,
    budget: u64,
    enc_bytes: u64,
    dec_bytes: u64,
    explicit_enc: Option<(usize, usize, usize)>,
    explicit_dec: Option<(usize, usize, usize)>,
) -> (
    Option<(usize, usize, usize)>,
    Option<(usize, usize, usize)>,
    f64,
    f64,
    String,
) {
    // Five tile sizes: encode square E×E; decode short cap E, long cap 0.75·E
    // (E=1024 reproduces the current default enc 1024×1024 / dec 1024×768).
    const ENC_SIZES: &[usize] = &[1024, 768, 512, 384, 256];
    let mut last = None;
    for (tier, &e) in ENC_SIZES.iter().enumerate() {
        let enc = (e, e, 64usize);
        let dec_long = (e * 3 / 4 / 64) * 64;
        let dec = (e, dec_long.max(64), 64usize);
        let et = explicit_enc.or(Some(enc));
        let dt = explicit_dec.or(Some(dec));
        let ea = enc_tile_area_mp(h, w, et);
        let da = dec_tile_area_mp(h, w, dt);
        let est = estimate_working_set_bytes(padded, h, w, ea, da, enc_bytes, dec_bytes);
        let note = format!(
            "auto-shrink-tile: tier {} enc={}x{} dec={}x{} estimated peak {:.2} GB / budget {:.2} GB",
            tier + 1,
            et.map(|v| v.0).unwrap_or(0),
            et.map(|v| v.0).unwrap_or(0),
            dt.map(|v| v.0).unwrap_or(0),
            dt.map(|v| v.1).unwrap_or(0),
            est as f64 / 1e9,
            budget as f64 / 1e9,
        );
        last = Some((et, dt, ea, da, note));
        if est <= budget {
            return last.unwrap();
        }
    }
    let (et, dt, ea, da, note) = last.unwrap();
    (et, dt, ea, da, format!("{} (still over budget; use --force-unsafe-video-memory)", note))
}

fn compute_video_plan(opts: &VideoOpts) -> Result<VideoPlan, VideoRunError> {
    let mut opts = opts.clone();
    if opts.start_seconds < 0.0 {
        return Err(vusage("--start-seconds must be greater than or equal to zero."));
    }
    let default_res = if opts.resolution.trim().eq_ignore_ascii_case("auto") {
        "1x".to_string()
    } else {
        opts.resolution.clone()
    };
    let res = Resolution::parse(&default_res)?;
    let info = probe(&opts.input)?;
    let clip_start_frame = if opts.start_seconds > 0.0 {
        (opts.start_seconds * info.fps).round() as usize
    } else {
        0
    };
    let available = info.frame_count.saturating_sub(clip_start_frame);
    if available == 0 {
        return Err(vusage("No video frames available for the requested --start-seconds window."));
    }
    let requested = match opts.max_frames {
        Some(m) => m.min(available).max(1),
        None => available,
    };
    let mut stream = FrameStream::new(&opts.input, &info, opts.start_seconds, requested)?;
    let (th, tw) = {
        let f0 = stream.window(0, 1)?;
        if f0.is_empty() {
            return Err("could not decode any frames".to_string().into());
        }
        video_dims(&f0[0], &res, opts.softness)
    };
    if th < 16 || tw < 16 {
        return Err(vusage(format!("Processed video size {tw}x{th} is too small.")));
    }
    let hl = th / 8;
    let wl = tw / 8;
    let total_tl = latent_frame_count(padded_frame_count(requested));
    let copy_audio = info.has_audio && !opts.drop_audio;

    let resident = crate::model_hub::weight_bytes_on_disk(&opts.model_dir);
    let host_budget = host_safe_budget_bytes(resident);
    let tiling_active = opts.vae_encode_tile.is_some() || opts.vae_decode_tile.is_some();
    let flush_mode = !tiling_active;
    crate::vae_video::set_vae_flush_every(if flush_mode { 2 } else { 0 });
    let budget = if tiling_active { host_budget } else { host_budget.min(FLUSH_MODE_SAFE_BYTES) };
    let (enc_bytes, dec_bytes) = vae_activation_bytes();
    let (mut enc_area_mp, mut dec_area_mp, mut shrink_note) = if opts.auto_shrink_tile && opts.vae_tiling_requested {
        let (et, dt, ea, da, note) = auto_shrink_tiles(
            th, tw, padded_frame_count(requested), budget, enc_bytes, dec_bytes,
            if opts.enc_tile_explicit { opts.vae_encode_tile } else { None },
            if opts.dec_tile_explicit { opts.vae_decode_tile } else { None },
        );
        opts.vae_encode_tile = et;
        opts.vae_decode_tile = dt;
        (ea, da, Some(note))
    } else {
        (
            enc_tile_area_mp(th, tw, opts.vae_encode_tile),
            dec_tile_area_mp(th, tw, opts.vae_decode_tile),
            None,
        )
    };

    if flush_mode && !opts.force_unsafe_memory_profile {
        let est_no_tile = estimate_working_set_bytes(5.min(requested), th, tw, th as f64 * tw as f64 / 1e6, th as f64 * tw as f64 / 1e6, enc_bytes, dec_bytes);
        if est_no_tile > FLUSH_MODE_SAFE_BYTES {
            return Err(vusage(format!(
                "SeedVR2 safe video mode cannot restore {}x{} without VAE tiling (estimated GPU working set {:.2} GB exceeds cap {:.2} GB). Use --vae-tiling, reduce resolution, or pass --force-unsafe-video-memory.",
                tw, th, est_no_tile as f64 / 1e9, FLUSH_MODE_SAFE_BYTES as f64 / 1e9
            )));
        }
    }
    let mut safe_chunk_limit = 0usize;
    for cand in 1..=requested {
        let est = estimate_working_set_bytes(padded_frame_count(cand), th, tw, enc_area_mp, dec_area_mp, enc_bytes, dec_bytes);
        if est <= budget {
            safe_chunk_limit = cand;
        } else {
            break;
        }
    }
    // Memory budget fluctuates with other apps; if even the minimum 5-frame
    // chunk does not fit, shrink VAE tiles automatically instead of failing.
    if safe_chunk_limit < 5 && tiling_active && !opts.auto_shrink_tile && !opts.force_unsafe_memory_profile {
        let (et, dt, ea, da, note) = auto_shrink_tiles(
            th, tw, padded_frame_count(requested), budget, enc_bytes, dec_bytes,
            if opts.enc_tile_explicit { opts.vae_encode_tile } else { None },
            if opts.dec_tile_explicit { opts.vae_decode_tile } else { None },
        );
        opts.vae_encode_tile = et;
        opts.vae_decode_tile = dt;
        enc_area_mp = ea;
        dec_area_mp = da;
        let mut new_limit = 0usize;
        for cand in 1..=requested {
            let est = estimate_working_set_bytes(padded_frame_count(cand), th, tw, enc_area_mp, dec_area_mp, enc_bytes, dec_bytes);
            if est <= budget {
                new_limit = cand;
            } else {
                break;
            }
        }
        if new_limit > safe_chunk_limit {
            safe_chunk_limit = new_limit;
            shrink_note = Some(format!("auto-shrink-tile fallback: {note}"));
            eprintln!("[t] auto-shrink-tile fallback: {note}");
        }
    }

    let scale = match &res {
        Resolution::Scale(s) => *s,
        Resolution::Pixels(p) => *p / (info.width.min(info.height) as f64),
    };
    let route_reason = if opts.force_unsafe_memory_profile { "unsafe_override" } else { "safe_streaming" };

    if opts.chunk_size_explicit {
        if opts.temporal_chunk_size == 0 {
            return Err(vusage(format!("--temporal-chunk-size must satisfy 4n+1 for SeedVR2 video restore. Got {}; use an explicit aligned value such as {}.", opts.temporal_chunk_size, padded_frame_count(opts.temporal_chunk_size.min(requested)))));
        }
        if opts.temporal_chunk_size > 1 && (opts.temporal_chunk_size - 1) % 4 != 0 {
            return Err(vusage(format!(
                "--temporal-chunk-size must satisfy 4n+1 for SeedVR2 video restore. Got {}; use an explicit aligned value such as {}.",
                opts.temporal_chunk_size,
                padded_frame_count(opts.temporal_chunk_size.min(requested))
            )));
        }
    }
    let eff_chunk_size = if opts.chunk_size_explicit {
        if opts.temporal_chunk_size >= requested {
            padded_frame_count(requested)
        } else {
            opts.temporal_chunk_size
        }
    } else if opts.force_unsafe_memory_profile || safe_chunk_limit >= requested {
        padded_frame_count(requested)
    } else {
        // Pick the smallest 4n+1 chunk yielding the same chunk count as the
        // 49-frame cap: with chunk count fixed, a smaller chunk recomputes
        // fewer overlap/context frames across seams. Chunk count must mirror
        // plan_chunks exactly, including the tail-chunk-eats-remaining branch
        // (a ceil(stride) formula overcounts when the tail covers the rest).
        let ov = 4usize;
        let n_chunks = |chunk: usize| -> usize {
            let ic = chunk.min(requested);
            let stride = if ic >= requested { ic } else { ic.saturating_sub(ov + 1) };
            if stride == 0 { return usize::MAX; }
            let mut os = 0usize;
            let mut n = 0usize;
            while os < requested {
                let input_start = os.saturating_sub(ov);
                let input_end = (input_start + ic).min(requested);
                let oc = if input_end >= requested {
                    requested - os
                } else {
                    stride.min(requested - os)
                };
                n += 1;
                os += oc;
            }
            n
        };
        let max_chunk = 49.min(safe_chunk_limit).max(5);
        let target = n_chunks(max_chunk);
        let mut c = 5usize;
        while c <= max_chunk && n_chunks(c) != target {
            c += 4;
        }
        if c > max_chunk {
            c = max_chunk;
        }
        c.max(5)
    };
    let eff_chunk_overlap = if eff_chunk_size >= requested {
        0
    } else if opts.chunk_overlap_explicit {
        if opts.temporal_chunk_overlap % 4 != 0 {
            return Err(vusage("--temporal-chunk-overlap must be a multiple of 4 for SeedVR2 video restore."));
        }
        if opts.temporal_chunk_overlap >= eff_chunk_size {
            return Err(vusage("--temporal-chunk-overlap must be smaller than the effective temporal chunk size."));
        }
        opts.temporal_chunk_overlap
    } else {
        let cap = 4usize.min(eff_chunk_size / 3);
        let ov = opts.temporal_chunk_overlap.min(cap);
        ov - (ov % 4)
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut safe_warnings: Vec<String> = Vec::new();
    if !opts.force_unsafe_memory_profile && safe_chunk_limit < requested && eff_chunk_size > safe_chunk_limit {
        safe_warnings.push("This SeedVR2 video chunk request exceeds the supported safe memory profile. Use --force-unsafe-video-memory to run it explicitly, or reduce source size, resolution, or clip length.".to_string());
    }
    let tq_err = if eff_chunk_size < requested && eff_chunk_size < 5 {
        Some("SeedVR2 video restore refuses temporal chunks smaller than 5 frames because short independent chunks can distort object continuity. Use whole-shot restore, reduce the clip/resolution, or use a larger --temporal-chunk-size.".to_string())
    } else {
        None
    };
    if opts.force_unsafe_memory_profile {
        if let Some(e) = &tq_err {
            return Err(vusage(e.clone()));
        }
    } else {
        safe_warnings.extend(tq_err);
        if !safe_warnings.is_empty() {
            return Err(vusage(safe_warnings[0].clone()));
        }
    }
    warnings.extend(safe_warnings);
    warnings.extend(shrink_note);

    let est_chunk = estimate_working_set_bytes(
        padded_frame_count(eff_chunk_size.min(requested)),
        th,
        tw,
        enc_area_mp,
        dec_area_mp,
        enc_bytes,
        dec_bytes,
    );
    if !opts.force_unsafe_memory_profile && est_chunk > budget {
        let hint = if !tiling_active {
            "enable VAE tiling, use a smaller resolution, or pass --force-unsafe-video-memory"
        } else {
            "use a smaller chunk/resolution or --force-unsafe-video-memory"
        };
        return Err(vusage(format!(
            "video chunk estimate {:.2} GB exceeds safe budget {:.2} GB; {hint}",
            est_chunk as f64 / 1e9,
            budget as f64 / 1e9
        )));
    }
    let chunks = plan_chunks(requested, eff_chunk_size, eff_chunk_overlap, opts.adaptive_tail)?;
    let actual_clip_start_seconds = clip_start_frame as f64 / info.fps;
    let duration = requested as f64 / info.fps;
    let total_chunks = chunks.len();
    let mut risk_level = "low".to_string();
    if scale > 1.0 || opts.variant == "7b" || opts.variant == "7b-sharp" || opts.force_unsafe_memory_profile {
        risk_level = "medium".to_string();
    }
    if !warnings.is_empty() {
        risk_level = "high".to_string();
    }
    let chunk_pixel_volume = eff_chunk_size * th * tw;
    let restore_plan_json = serde_json::json!({
        "variant": opts.variant,
        "requested_frames": requested,
        "target_height": th,
        "target_width": tw,
        "restore_mode": "streaming",
        "route_reason": route_reason,
        "effective_chunk_size": eff_chunk_size,
        "effective_chunk_overlap": eff_chunk_overlap,
        "adaptive_tail": opts.adaptive_tail,
        "chunk_frame_limit": safe_chunk_limit,
        "chunk_pixel_volume": chunk_pixel_volume,
        "low_ram_required": true,
        "low_ram_effective": opts.low_ram_effective,
        "cache_limit_gb": opts.cache_limit_gb,
        "risk_level": risk_level,
        "warnings": warnings,
    });

    Ok(VideoPlan {
        res, info, stream, th, tw, hl, wl, total_tl, copy_audio,
        eff_chunk_size, eff_chunk_overlap, restore_plan_json, budget, est_chunk,
        chunks, actual_clip_start_seconds, duration, total_chunks, risk_level,
        requested, tiling_active,
        enc_tile: opts.vae_encode_tile, dec_tile: opts.vae_decode_tile,
        default_res, route_reason: route_reason.to_string(), clip_start_frame, chunk_pixel_volume,
    })
}

pub fn restore_video(eng: &Engine, opts: &VideoOpts) -> Result<(), VideoRunError> {
    let t_all = Instant::now();
    let VideoPlan {
        res, info, mut stream, th, tw, hl, wl, total_tl, copy_audio,
        eff_chunk_size, eff_chunk_overlap, restore_plan_json, budget, est_chunk,
        chunks, actual_clip_start_seconds, duration, total_chunks, risk_level,
        requested, tiling_active, default_res, route_reason, clip_start_frame, chunk_pixel_volume,
        enc_tile, dec_tile,
    } = compute_video_plan(opts)?;
    let warnings: Vec<String> = restore_plan_json["warnings"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
    let safe_chunk_limit = restore_plan_json["chunk_frame_limit"].as_u64().unwrap_or(0) as usize;
    let fname = std::path::Path::new(&opts.input)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| opts.input.clone());
    metadata::cli_print(
        &format!(
            "SeedVR2 video preflight: model={} source={}x{} target={}x{} frames={} mode=streaming reason={} low_ram={} cache_limit_gb={} video={}",
            opts.variant, info.width, info.height, tw, th, requested, route_reason,
            if opts.low_ram_effective { "True" } else { "False" },
            py_float_str(opts.cache_limit_gb), fname
        ),
        opts.json_events,
        false,
    );
    metadata::cli_print(
        &format!(
            "SeedVR2 streaming plan: chunk_size={} chunk_overlap={} safe_chunk_frame_limit={} chunk_pixel_volume={}",
            eff_chunk_size, eff_chunk_overlap, safe_chunk_limit, chunk_pixel_volume
        ),
        opts.json_events,
        false,
    );
    for w in &warnings {
        metadata::cli_print(&format!("SeedVR2 warning: {w}"), opts.json_events, false);
    }
    if info.has_audio {
        if opts.drop_audio {
            metadata::cli_print(
                "SeedVR2 note: source audio detected; --drop-audio was requested, so the restored MP4 will stay silent.",
                opts.json_events,
                false,
            );
        } else {
            metadata::cli_print(
                "SeedVR2 note: source audio detected; the CLI will preserve the matching source audio segment. If that cannot be proven safe, the run fails. Pass --drop-audio to allow a silent output intentionally.",
                opts.json_events,
                false,
            );
        }
    }

    if opts.profile {
        eprintln!(
            "[t] video plan chunk={} overlap={} safe_limit={} budget={:.2}GB est={:.2}GB chunks={}",
            eff_chunk_size, eff_chunk_overlap, safe_chunk_limit, budget as f64 / 1e9, est_chunk as f64 / 1e9, total_chunks
        );
    }    let mut t_pre = 0f64;
    let mut t_enc = 0f64;
    let mut t_noise = 0f64;
    let mut t_dit = 0f64;
    let mut t_dec = 0f64;
    let mut t_cc = 0f64;
    let mut t_write = 0f64;
    let mut frames_written = 0usize;
    let mut last_step = 0usize;
    let mut last_progress = 0.0f64;
    let mut writer_opt: Option<VideoWriter> = None;

    let run_result: Result<(), VideoRunError> = (|| {
        writer_opt = Some(VideoWriter::spawn(
            &opts.output,
            tw,
            th,
            info.fps,
            &opts.input,
            copy_audio,
            actual_clip_start_seconds,
            duration,
        )?);
        metadata::emit_run_event(
            opts.json_events, &opts.model_label, opts.seed, "start", "video-to-video", 0, total_chunks, None, None,
        );
        {
            let writer = writer_opt.as_mut().unwrap();
            for (ci, ch) in chunks.iter().enumerate() {
                let span = ch.input_end - ch.input_start;
                let target = ch.target_input_frames;
                let tp = Instant::now();
                let frames = stream.window(ch.input_start, ch.input_end)?;
                let frame_tokens = th * tw * 3;
                let mut xtok = vec![0u16; target * frame_tokens];
                for fi in 0..target {
                    let raw_idx = fi.min(span - 1);
                    let img = video_preprocess_frame(&frames[raw_idx], &res, opts.softness, tw, th);
                    let dst = &mut xtok[fi * frame_tokens..(fi + 1) * frame_tokens];
                    for (i, &p) in img.data.iter().enumerate() {
                        let v = (p as f32 / 255.0f32).clamp(0.0, 1.0);
                        dst[i] = half_from_f32(v * 2.0f32 - 1.0f32);
                    }
                }
                t_pre += tp.elapsed().as_secs_f64();
                let xb = eng.ops.ctx.from_bytes(unsafe {
                    std::slice::from_raw_parts(xtok.as_ptr() as *const u8, xtok.len() * 2)
                });
                drop(xtok);

                let te = Instant::now();
                let trace_mem = crate::metal::mem_trace_on();
                if trace_mem { eng.ops.ctx.mem_fp_reset(); }
                let (lat, tl, lh, lw) =
                    eng.encode_video_tokens_tiled(&xb, target, th, tw, enc_tile)?;
                drop(xb);
                if trace_mem { eng.ops.ctx.mem_report("ENC"); }
                t_enc += te.elapsed().as_secs_f64();
                if (lh, lw) != (hl, wl) {
                    return Err(format!("latent spatial mismatch {lh}x{lw} vs {hl}x{wl}").into());
                }
                if let Some(dir) = &opts.dump_dir {
                    eng.ops.submit()?;
                    dump_latents_nchw(dir, "encoded_latent", &lat, tl, lh, lw)?;
                }
                let latent_start = ch.input_start / 4;
                if ch.input_start % 4 != 0 {
                    return Err(format!("unaligned chunk start {}", ch.input_start).into());
                }
                let tn = Instant::now();
                let noise = eng.noise_tokens_video_chunk(opts.seed, total_tl, hl, wl, latent_start, tl);
                t_noise += tn.elapsed().as_secs_f64();
                if let Some(dir) = &opts.dump_dir {
                    dump_latents_nchw(dir, "noise_latents", &noise, tl, hl, wl)?;
                }

                let td = Instant::now();
                if trace_mem { eng.ops.ctx.mem_fp_reset(); }
                let lat1 = eng.denoise_video(&lat, &noise, tl, hl, wl, opts.steps, opts.dump_dir.as_deref())?;
                if trace_mem { eng.ops.ctx.mem_report("DIT"); }
                t_dit += td.elapsed().as_secs_f64();
                if let Some(dir) = &opts.dump_dir {
                    eng.ops.submit()?;
                    dump_latents_nchw(dir, "latents_step1", &lat1, tl, hl, wl)?;
                }
                let tdec = Instant::now();
                if trace_mem { eng.ops.ctx.mem_fp_reset(); }
                let (decoded, t_out, oh, ow) =
                    eng.decode_video_tokens_tiled(&lat1, tl, hl, wl, dec_tile)?;
                if trace_mem { eng.ops.ctx.mem_report("DEC"); }
                t_dec += tdec.elapsed().as_secs_f64();
                if oh != th || ow != tw {
                    return Err(format!("decoded spatial mismatch {ow}x{oh} vs {tw}x{th}").into());
                }
                if t_out < ch.trim_leading + ch.output_count {
                    return Err(format!(
                        "decoded {t_out} frames < required {} (trim {} + out {})",
                        ch.trim_leading + ch.output_count,
                        ch.trim_leading,
                        ch.output_count
                    ).into());
                }
                if let Some(dir) = &opts.dump_dir {
                    let ds = decoded.as_f16_slice();
                    let mut out = vec![0f32; 3 * t_out * th * tw];
                    for t in 0..t_out {
                        for y in 0..th {
                            for x in 0..tw {
                                let tok = (t * th + y) * tw + x;
                                for c in 0..3 {
                                    out[(c * t_out + t) * th * tw + y * tw + x] = half_to_f32(ds[tok * 3 + c]);
                                }
                            }
                        }
                    }
                    dump::write_f32_dump(dir, "decoded", &[3, t_out, th, tw], &out)?;
                }
                let n = th * tw;
                let frame_halves = frame_tokens;
                let mut final_dump: Option<Vec<f32>> = if opts.dump_dir.is_some() {
                    Some(vec![0f32; 3 * t_out * th * tw])
                } else {
                    None
                };
                for j in 0..ch.output_count {
                    let f_src = ch.trim_leading + j;
                    let global_out = ch.input_start + f_src;
                    let off_halves = f_src * frame_halves;
                    let t_cc0 = Instant::now();
                    let rgb: Vec<u8>;
                    if opts.color_correction != "off" {
                        let style_img = video_preprocess_frame(&frames[global_out - ch.input_start], &res, opts.softness, tw, th);
                        let style = frame_to_norm_f32(&style_img);
                        let ds = decoded.as_f16_slice();
                        let cframe = &ds[off_halves..off_halves + frame_halves];
                        if opts.color_correction == "lab" {
                            let out = color::lab_cc_f16(cframe, &style, th, tw);
                            rgb = video_f16_to_rgb8(&out, n);
                            if let Some(fd) = final_dump.as_mut() {
                                for y in 0..th {
                                    for x in 0..tw {
                                        let tok = y * tw + x;
                                        for c in 0..3 {
                                            fd[(c * t_out + f_src) * th * tw + y * tw + x] =
                                                half_to_f32(out[tok * 3 + c]);
                                        }
                                    }
                                }
                            }
                        } else if opts.color_correction == "wavelet" {
                            let cv = unsafe { decoded.view(off_halves * 2, frame_halves * 2) };
                            let style_b = eng.ops.ctx.from_bytes(unsafe {
                                std::slice::from_raw_parts(style.as_ptr() as *const u8, style.len() * 4)
                            });
                            let out = color::wavelet_cc(&eng.ops, &cv, &style_b, n, th, tw)?;
                            eng.ops.submit()?;
                            let os = out.as_f16_slice();
                            rgb = video_f16_to_rgb8(&os[..frame_halves], n);
                            if let Some(fd) = final_dump.as_mut() {
                                for y in 0..th {
                                    for x in 0..tw {
                                        let tok = y * tw + x;
                                        for c in 0..3 {
                                            fd[(c * t_out + f_src) * th * tw + y * tw + x] =
                                                half_to_f32(os[tok * 3 + c]);
                                        }
                                    }
                                }
                            }
                        } else {
                            return Err(format!("unsupported color correction mode {}", opts.color_correction).into());
                        }
                    } else {
                        let ds = decoded.as_f16_slice();
                        rgb = video_f16_to_rgb8(&ds[off_halves..off_halves + frame_halves], n);
                    }
                    t_cc += t_cc0.elapsed().as_secs_f64();
                    let twr = Instant::now();
                    writer.write_frame(&rgb)?;
                    t_write += twr.elapsed().as_secs_f64();
                    frames_written += 1;
                }
                if let (Some(dir), Some(fd)) = (&opts.dump_dir, &final_dump) {
                    dump::write_f32_dump(dir, "final_wavelet", &[3, t_out, th, tw], fd)?;
                }
                drop(decoded);
                drop(lat1);
                drop(noise);
                drop(lat);
                eng.ops.ctx.flush_pool();
                last_step = ci + 1;
                last_progress = (ci + 1) as f64 / total_chunks.max(1) as f64;
                metadata::emit_run_event(
                    opts.json_events,
                    &opts.model_label,
                    opts.seed,
                    "denoise",
                    "video-to-video",
                    last_step,
                    total_chunks,
                    Some(ci),
                    None,
                );
                if opts.progress {
                    eprintln!("\rSeedVR2 chunk {}/{} ({:.0}%)", last_step, total_chunks, last_progress * 100.0);
                    if last_step == total_chunks {
                        eprintln!();
                    }
                }
                if opts.profile {
                    eprintln!(
                        "[t] chunk {}: frames {}+{} -> out {} (target {})",
                        ci + 1, ch.input_start, span, ch.output_count, target
                    );
                }
            }
        }
        stream.finish()?;
        writer_opt.take().unwrap().close()?;

        let mut video_health_file: Option<serde_json::Value> = None;
        if opts.validate_health {
            match file_luma_health(&opts.output, tw, th, requested, info.fps) {
                Ok(v) => video_health_file = Some(v),
                Err(e) => return Err(vhealth(e)),
            }
        }

        let generation_time = (t_all.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        let chunk_meta: Vec<serde_json::Value> = chunks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "input_start_frame": c.input_start,
                    "input_end_frame": c.input_end,
                    "input_frame_count": c.input_end - c.input_start,
                    "target_input_frame_count": c.target_input_frames,
                    "trim_leading_context_frames": c.trim_leading,
                    "output_frame_count": c.output_count
                })
            })
            .collect();
        let tiling_for_meta = opts.vae_tiling_requested || tiling_active;
        let processed_total: usize = chunks.iter().map(|c| c.target_input_frames).sum();
        let (audio_copy_mode, audio_copy_reason): (serde_json::Value, serde_json::Value) = if !info.has_audio {
            (serde_json::Value::Null, serde_json::json!("no_source_audio"))
        } else if opts.drop_audio {
            (serde_json::Value::Null, serde_json::json!("drop_audio_requested"))
        } else {
            (serde_json::json!("ffmpeg_copy_video_aac_audio"), serde_json::Value::Null)
        };
        let mut meta = serde_json::json!({
            "metadata_schema_version": 2,
            "mflux_version": metadata::MFLUX_VERSION,
            "model": opts.model_label,
            "base_model": "None",
            "task": "video-to-video",
            "seed": opts.seed,
            "steps": 1,
            "guidance": 1.0,
            "guidance_2": serde_json::Value::Null,
            "flow_shift": serde_json::Value::Null,
            "solver": serde_json::Value::Null,
            "height": th,
            "width": tw,
            "requested_height": serde_json::Value::Null,
            "requested_width": serde_json::Value::Null,
            "canvas_policy": serde_json::Value::Null,
            "resize_mode": serde_json::Value::Null,
            "source_image_height": serde_json::Value::Null,
            "source_image_width": serde_json::Value::Null,
            "frames": requested,
            "fps": info.fps,
            "duration_seconds": round_n(requested as f64 / info.fps, 3),
            "precision": if opts.fp16_flag { "mlx.core.float16" } else { "mlx.core.bfloat16" },
            "quantize": if opts.quantize_bits > 0 { serde_json::json!(opts.quantize_bits) } else { serde_json::Value::Null },
            "generation_time_seconds": generation_time,
            "created_at": metadata::created_at_now(),
            "image_path": serde_json::Value::Null,
            "video_path": opts.input,
            "prompt": "",
            "negative_prompt": serde_json::Value::Null,
            "lora_paths": serde_json::Value::Null,
            "lora_scales": serde_json::Value::Null,
            "runtime_memory": metadata::runtime_memory_snapshot("video-metadata"),
            "resolution": default_res,
            "softness": round_n(opts.softness as f64, 3),
            "seedvr2_checkpoint_variant": opts.variant,
            "seedvr2_source_layout": opts.source_layout,
            "vae_tiling": tiling_for_meta,
            "vae_encode_tiled": enc_tile.is_some() || tiling_for_meta,
            "vae_encode_tile_size": enc_tile.map(|v| v.0).unwrap_or(384),
            "vae_encode_tile_overlap": 64,
            "vae_decode_tiles_per_dim": if dec_tile.is_some() || tiling_for_meta { 8 } else { 0 },
            "vae_decode_tile_size": dec_tile.map(|v| v.0).unwrap_or(256),
            "vae_decode_tile_overlap": 8,
            "seedvr2_noise_mode": "global",
            "seedvr2_noise_version": "clip-global",
            "seedvr2_noise_estimated_global_bytes": 16u64 * total_tl as u64 * hl as u64 * wl as u64 * 4,
            "seedvr2_noise_max_global_bytes": serde_json::Value::Null,
            "seedvr2_noise_total_latent_frames": total_tl,
            "restore_mode": "streaming",
            "restore_mode_reason": route_reason,
            "low_ram_requested": opts.low_ram_requested,
            "low_ram_effective": opts.low_ram_effective,
            "mlx_cache_limit_gb": opts.cache_limit_gb,
            "requested_temporal_chunk_size": opts.temporal_chunk_size,
            "requested_temporal_chunk_overlap": opts.temporal_chunk_overlap,
            "effective_temporal_chunk_size": eff_chunk_size,
            "effective_temporal_chunk_overlap": eff_chunk_overlap,
            "adaptive_tail": opts.adaptive_tail,
            "fast_color_correction": opts.fast_cc,
            "fp16": opts.fp16_flag,
            "seedvr2_risk_level": risk_level,
            "seedvr2_target_height": th,
            "seedvr2_target_width": tw,
            "drop_audio_requested": opts.drop_audio,
            "source_video_width": info.width,
            "source_video_height": info.height,
            "source_video_fps": round_n(info.fps, 6),
            "source_video_frames": info.frame_count,
            "source_video_duration_seconds": round_n(info.frame_count as f64 / info.fps, 3),
            "source_clip_start_frame": clip_start_frame,
            "source_clip_start_seconds": round_n(opts.start_seconds, 3),
            "source_clip_actual_start_seconds": round_n(actual_clip_start_seconds, 6),
            "source_clip_frames": requested,
            "padded_input_frames": padded_frame_count(requested),
            "processed_chunk_input_frames_total": processed_total,
            "audio_present": info.has_audio,
            "audio_copied": copy_audio,
            "audio_copy_mode": audio_copy_mode,
            "audio_copy_reason": audio_copy_reason,
            "temporal_chunk_size": eff_chunk_size,
            "temporal_chunk_overlap": eff_chunk_overlap,
            "temporal_chunk_count": total_chunks,
            "temporal_chunk_plan": chunk_meta,
            "color_correction_mode": opts.color_correction
        });
        if let Some(hv) = video_health_file {
            meta["video_health"] = serde_json::json!({"file": hv});
        } else {
            meta["health_check"] = serde_json::json!("skipped");
        }
        if opts.metadata {
            let meta_path = std::path::Path::new(&opts.output).with_extension("metadata.json");
            metadata::write_sidecar_json(&meta_path, &meta)?;
        }
        Ok(())
    })();

    match run_result {
        Ok(()) => {
            if opts.profile {
                eprintln!(
                    "[t] video frames={} {:.3}s pre {:.3} enc {:.3} noise {:.4} dit {:.3} dec {:.3} cc {:.3} write {:.3} total {:.3}",
                    frames_written, t_all.elapsed().as_secs_f64(), t_pre, t_enc, t_noise, t_dit, t_dec, t_cc, t_write, t_all.elapsed().as_secs_f64()
                );
            }
            metadata::emit_run_event(
                opts.json_events,
                &opts.model_label,
                opts.seed,
                "complete",
                "video-to-video",
                total_chunks,
                total_chunks,
                None,
                Some(&opts.output),
            );
            metadata::cli_print(&format!("Video saved successfully at: {}", opts.output), opts.json_events, false);
            Ok(())
        }
        Err(mut err) => {
            if let Some(mut w) = writer_opt.take() {
                w.abort();
            }
            let _ = std::fs::remove_file(&opts.output);
            if let Some(parent) = std::path::Path::new(&opts.output).parent() {
                let stem = std::path::Path::new(&opts.output)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let prefix = format!(".{stem}.seedvr2tmp-");
                if let Ok(rd) = std::fs::read_dir(parent) {
                    for entry in rd.flatten() {
                        let name = entry.file_name().to_string_lossy().into_owned();
                        if name.starts_with(&prefix) {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
            let failure_path = std::path::Path::new(&opts.output).with_extension("failure.json");
            let manifest = serde_json::json!({
                "created_at": metadata::created_at_now(),
                "status": "failed",
                "error_type": err.error_type,
                "error": err.msg,
                "traceback": format!("seedvr2-mac: {}\n", err.msg),
                "run": {
                    "model": opts.model_arg,
                    "task": "video-to-video",
                    "seed": opts.seed,
                    "video_path": opts.input,
                    "resolution": default_res,
                    "softness": round_n(opts.softness as f64, 3),
                    "color_correction_mode": opts.color_correction,
                    "drop_audio": opts.drop_audio,
                    "start_seconds": round_n(opts.start_seconds, 3),
                    "max_frames": opts.max_frames,
                    "restore_plan": restore_plan_json,
                    "output": opts.output,
                },
                "runtime_diagnostics": metadata::runtime_memory_snapshot("seedvr2-failure"),
            });
            let mut content = metadata::py_json_dumps(&manifest, Some(2), true);
            content.push('\n');
            if let Some(parent) = failure_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            std::fs::write(&failure_path, content).map_err(|e| VideoRunError::from(format!("write failure manifest: {e}")))?;
            let fp_str = failure_path.to_string_lossy().into_owned();
            metadata::emit_failed_event(
                opts.json_events,
                Some(&opts.model_label),
                Some(opts.seed),
                Some("video-to-video"),
                last_step,
                total_chunks,
                last_progress,
                Some(&opts.output),
                &err.msg,
                &err.error_type,
                None,
                Some(&fp_str),
            );
            metadata::cli_print(&format!("SeedVR2 failure manifest saved at: {fp_str}"), opts.json_events, false);
            err.diagnostics_path = Some(fp_str);
            err.step = last_step;
            err.total_steps = total_chunks;
            err.progress = last_progress;
            err.event_emitted = true;
            Err(err)
        }
    }
}
