//! Video container I/O for RelayVSR: ffmpeg/ffprobe frame extraction, raw/PNG
//! handoff to the engine, HEVC encoding and audio remux. This replaces the old
//! `relayvsr-cli` zsh wrapper so the Rust binary is the single end-to-end CLI.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct VideoRequest {
    pub input: PathBuf,
    pub output: Option<PathBuf>,
    pub gen_label: &'static str,
    pub window: usize,
    pub scale: u32,
    pub upmode: String,
    pub limit: usize,
    pub crf: u32,
    pub png_io: bool,
    pub keep: bool,
}

struct WorkDir {
    path: PathBuf,
    keep: bool,
}

impl WorkDir {
    fn new(keep: bool) -> Result<Self, String> {
        let base = std::env::temp_dir();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = base.join(format!("relayvsr-cli.{}.{}", std::process::id(), nanos));
        fs::create_dir_all(&path)
            .map_err(|e| format!("cannot create temp dir {}: {e}", path.display()))?;
        Ok(Self { path, keep })
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub fn find_tool(name: &str, env_key: &str) -> String {
    let sv = format!("SV_{env_key}");
    ffmpeg_embed::find_tool(name, &[env_key, sv.as_str()])
}

struct ProbeInfo {
    fps: String,
    width: usize,
    height: usize,
    audio: bool,
}

/// Single ffprobe invocation for fps / dimensions / audio presence (was four
/// separate spawns, ~0.1 s of startup on every run).
fn probe_video_info(probe: &str, input: &Path) -> Result<ProbeInfo, String> {
    let out = Command::new(probe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("cannot run {probe}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{probe} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut audio = false;
    let mut video: Option<(String, usize, usize)> = None;
    // (codec_type, width, height, fps) of the stream currently being parsed.
    let mut cur: Option<(String, Option<usize>, Option<usize>, String)> = None;
    let commit = |c: (String, Option<usize>, Option<usize>, String),
                      video: &mut Option<(String, usize, usize)>,
                      audio: &mut bool| {
        if c.0 == "video" && video.is_none() {
            if let (Some(w), Some(h)) = (c.1, c.2) {
                *video = Some((c.3, w, h));
            }
        } else if c.0 == "audio" {
            *audio = true;
        }
    };
    for line in text.lines().map(str::trim) {
        if let Some(v) = line.strip_prefix("codec_type=") {
            if let Some(c) = cur.take() {
                commit(c, &mut video, &mut audio);
            }
            cur = Some((v.to_string(), None, None, String::new()));
        } else if let Some(v) = line.strip_prefix("width=") {
            if let Some(c) = cur.as_mut() {
                c.1 = v.parse().ok();
            }
        } else if let Some(v) = line.strip_prefix("height=") {
            if let Some(c) = cur.as_mut() {
                c.2 = v.parse().ok();
            }
        } else if let Some(v) = line.strip_prefix("r_frame_rate=") {
            if let Some(c) = cur.as_mut() {
                c.3 = v.to_string();
            }
        }
    }
    if let Some(c) = cur.take() {
        commit(c, &mut video, &mut audio);
    }
    let Some((fps, width, height)) = video else {
        return Err(format!("no video stream in {}", input.display()));
    };
    Ok(ProbeInfo {
        fps,
        width,
        height,
        audio,
    })
}

fn run_checked(cmd: &mut Command, what: &str) -> Result<(), String> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    let status = cmd
        .status()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    if !status.success() {
        return Err(format!(
            "{what} failed (exit {})",
            status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string())
        ));
    }
    Ok(())
}

fn resolve_output(req: &VideoRequest) -> PathBuf {
    if let Some(p) = &req.output {
        return p.clone();
    }
    let input = &req.input;
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let ext = input.extension().and_then(|s| s.to_str());
    let name = match ext {
        Some(e) if !e.is_empty() => format!("{stem}_x{}_r.{e}", req.scale),
        _ => format!("{stem}_x{}_r", req.scale),
    };
    input.with_file_name(name)
}

fn list_pngs(dir: &Path) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.to_lowercase().ends_with(".png"))
        .collect();
    names.sort();
    Ok(names)
}

pub fn run_video<F>(req: &VideoRequest, run_engine: F) -> Result<(), String>
where
    F: Fn(&Path, &Path, Option<&Path>) -> Result<(), String>,
{
    let ff = find_tool("ffmpeg", "FFMPEG");
    let probe = find_tool("ffprobe", "FFPROBE");
    let info = probe_video_info(&probe, &req.input)?;
    let fps = info.fps;
    if fps.is_empty() {
        return Err(format!("no video stream in {}", req.input.display()));
    }
    let width = info.width;
    let height = info.height;
    let audio = info.audio;

    let work = WorkDir::new(req.keep)?;
    let lr = work.path.join("lr");
    let sr = work.path.join("sr");
    fs::create_dir_all(&lr).map_err(|e| format!("cannot create {}: {e}", lr.display()))?;
    fs::create_dir_all(&sr).map_err(|e| format!("cannot create {}: {e}", sr.display()))?;

    // upmode decides how --scale 2 is served:
    //   native      -> true 2x via the x2_lightx2v model (default, no downscale)
    //   4x-down     -> x4 generator then downscale to 2x (legacy behaviour)
    //   down-4x     -> decode half-size then x4 generator (== --fast)
    let is_2x = req.scale == 2;
    let fast2 = is_2x && req.upmode == "down-4x";
    let downscale_4x_to_2x = is_2x && req.upmode == "4x-down";
    let t_prof = std::time::Instant::now();
    let prof = std::env::var_os("RVS_PROF").is_some();
    eprintln!("[relayvsr] decode frames -> {} (scale={} upmode={})", lr.display(), req.scale, req.upmode);
    if fast2 {
        eprintln!("[relayvsr] down-4x: decode frames at half resolution");
    }
    {
        let mut cmd = Command::new(&ff);
        cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&req.input);
        if fast2 {
            cmd.args(["-vf", "scale=iw/2:ih/2:flags=bicubic"]);
        }
        if req.limit > 0 {
            cmd.args(["-frames:v", &req.limit.to_string()]);
        }
        cmd.args(["-fps_mode", "passthrough"])
            .arg(lr.join("f_%05d.png"));
        run_checked(&mut cmd, "ffmpeg decode")?;
    }
    let nframes = list_pngs(&lr)?.len();
    if nframes == 0 {
        return Err(format!("no frames decoded from {}", req.input.display()));
    }
    if prof { eprintln!("[relayvsr] prof decode {:.2}s", t_prof.elapsed().as_secs_f64()); }
    eprintln!(
        "[relayvsr] run (gen={} window={} scale={}, {} frames)",
        req.gen_label, req.window, req.scale, nframes
    );

    let out = resolve_output(req);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output dir {}: {e}", parent.display()))?;
        }
    }
    let crf = req.crf.to_string();

    if !req.png_io {
        // Streaming raw path: the engine writes RGB24 into a FIFO that the ffmpeg
        // encoder reads concurrently, so x265 encoding overlaps GPU inference
        // (hides the whole encode pass from wall-clock, ~0.45 s on 480p 24f).
        let (out_w, out_h) = if is_2x && req.upmode == "native" {
            (width * 2, height * 2) // true 2x via the x2 model
        } else if fast2 {
            (width * 2, height * 2) // down-4x: half-res lr, x4 engine -> full res
        } else {
            (width * 4, height * 4) // x4
        };
        let raw = work.path.join("sr.raw");
        let _ = fs::remove_file(&raw);
        let mk = Command::new("mkfifo")
            .arg(&raw)
            .status()
            .map_err(|e| format!("mkfifo: {e}"))?;
        if !mk.success() {
            return Err("mkfifo failed".into());
        }
        eprintln!("[relayvsr] encode -> {} (crf {})", out.display(), req.crf);
        let mut cmd = Command::new(&ff);
        cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
        let size = format!("{out_w}x{out_h}");
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-framerate", &fps, "-i"])
            .arg(&raw);
        if audio {
            cmd.arg("-i")
                .arg(&req.input)
                .args(["-map", "0:v", "-map", "1:a", "-c:a", "copy", "-shortest"]);
        }
        if downscale_4x_to_2x {
            cmd.args(["-vf", "scale=iw/2:ih/2"]);
        }
        // Low-latency x265 settings: with streaming input the encoder must not
        // buffer ~20 lookahead frames, otherwise the whole encode flushes at
        // EOF (0.35 s tail on 480p 24f). rc-lookahead=4:bframes=2 keeps the
        // encode overlapped (tail ~0.05 s) at ~+1% bitrate for the same CRF.
        let x265_params = std::env::var("RVS_X265_PARAMS")
            .unwrap_or_else(|_| "rc-lookahead=4:bframes=2".to_string());
        if !x265_params.is_empty() {
            cmd.args(["-x265-params", &x265_params]);
        }
        cmd.args([
            "-c:v",
            "libx265",
            "-crf",
            &crf,
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ])
        .arg(&out);
        let mut child = cmd.spawn().map_err(|e| format!("spawn ffmpeg encode: {e}"))?;
        let t_eng = std::time::Instant::now();
        let eng_res = run_engine(&lr, &sr, Some(&raw));
        if let Err(e) = eng_res {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        let eng_s = t_eng.elapsed().as_secs_f64();
        let t_enc = std::time::Instant::now();
        let status = child.wait().map_err(|e| format!("wait ffmpeg encode: {e}"))?;
        if prof { eprintln!("[relayvsr] prof engine {:.2}s, encode tail {:.2}s", eng_s, t_enc.elapsed().as_secs_f64()); }
        if !status.success() {
            return Err(format!("ffmpeg encode failed ({status})"));
        }
    } else {
        run_engine(&lr, &sr, None)?;
        let mut srcdir = sr.clone();
        if downscale_4x_to_2x {
            let sr2 = work.path.join("sr2");
            fs::create_dir_all(&sr2).map_err(|e| format!("cannot create {}: {e}", sr2.display()))?;
            for name in list_pngs(&sr)? {
                let mut cmd = Command::new(&ff);
                cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
                    .arg(sr.join(&name))
                    .args(["-vf", "scale=iw/2:ih/2"])
                    .arg(sr2.join(&name));
                run_checked(&mut cmd, "ffmpeg downscale")?;
            }
            srcdir = sr2;
        }
        eprintln!("[relayvsr] encode -> {} (crf {})", out.display(), req.crf);
        let mut cmd = Command::new(&ff);
        cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
        cmd.args(["-framerate", &fps, "-i"])
            .arg(srcdir.join("f_%05d.png"));
        if audio {
            cmd.arg("-i")
                .arg(&req.input)
                .args(["-map", "0:v", "-map", "1:a", "-c:a", "copy", "-shortest"]);
        }
        let x265_params = std::env::var("RVS_X265_PARAMS")
            .unwrap_or_else(|_| "rc-lookahead=4:bframes=2".to_string());
        if !x265_params.is_empty() {
            cmd.args(["-x265-params", &x265_params]);
        }
        cmd.args([
            "-c:v",
            "libx265",
            "-crf",
            &crf,
            "-tag:v",
            "hvc1",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ])
        .arg(&out);
        run_checked(&mut cmd, "ffmpeg encode")?;
    }
    eprintln!("[relayvsr] done: {}", out.display());
    if req.keep {
        eprintln!("[relayvsr] frames kept in {}", work.path.display());
    }
    Ok(())
}
