//! Video container I/O for RelayVSR: ffmpeg/ffprobe frame extraction, raw/PNG
//! handoff to the engine, HEVC encoding and audio remux. This replaces the old
//! `relayvsr-cli` zsh wrapper so the Rust binary is the single end-to-end CLI.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::vt;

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
    pub native: bool,
    pub hq4: bool,
    pub interp: usize,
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

fn probe_line(probe: &str, input: &Path, select: &str, entry: &str) -> Result<String, String> {
    let out = Command::new(probe)
        .args([
            "-v",
            "error",
            "-select_streams",
            select,
            "-show_entries",
            entry,
            "-of",
            "csv=p=0",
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
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string())
}

fn has_audio(probe: &str, input: &Path) -> bool {
    Command::new(probe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(input)
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim().is_empty() == false)
        .unwrap_or(false)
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

fn parse_fps(s: &str) -> Result<f64, String> {
    let t = s.trim();
    if let Some((a, b)) = t.split_once('/') {
        let num: f64 = a.parse().map_err(|_| format!("bad fps: {s}"))?;
        let den: f64 = b.parse().map_err(|_| format!("bad fps: {s}"))?;
        if num <= 0.0 || den <= 0.0 {
            return Err(format!("bad fps: {s}"));
        }
        Ok(num / den)
    } else {
        let v: f64 = t.parse().map_err(|_| format!("bad fps: {s}"))?;
        if v <= 0.0 {
            return Err(format!("bad fps: {s}"));
        }
        Ok(v)
    }
}

fn multiply_fps(s: &str, factor: usize) -> String {
    let t = s.trim();
    if let Some((a, b)) = t.split_once('/') {
        if let (Ok(num), Ok(den)) = (a.parse::<i64>(), b.parse::<i64>()) {
            if num > 0 && den > 0 {
                return format!("{}/{}", num * factor as i64, den);
            }
        }
    }
    match t.parse::<f64>() {
        Ok(v) if v > 0.0 => format!("{}", v * factor as f64),
        _ => t.to_string(),
    }
}

fn read_full<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut off = 0usize;
    while off < buf.len() {
        match reader.read(&mut buf[off..])? {
            0 => {
                if off == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("short frame: {off}/{} bytes", buf.len()),
                ));
            }
            n => off += n,
        }
    }
    Ok(true)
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
    if req.native {
        let mut tags = vec!["native".to_string()];
        if req.hq4 {
            tags.push("hq4x".to_string());
        }
        if req.interp > 1 {
            tags.push(format!("{}x", req.interp));
        }
        return input.with_file_name(format!("{stem}_{}.mp4", tags.join("_")));
    }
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
    let fps = probe_line(&probe, &req.input, "v:0", "stream=r_frame_rate")?;
    if fps.is_empty() {
        return Err(format!("no video stream in {}", req.input.display()));
    }
    let width: usize = probe_line(&probe, &req.input, "v:0", "stream=width")?
        .parse()
        .map_err(|_| format!("cannot read video width from {}", req.input.display()))?;
    let height: usize = probe_line(&probe, &req.input, "v:0", "stream=height")?
        .parse()
        .map_err(|_| format!("cannot read video height from {}", req.input.display()))?;
    let audio = has_audio(&probe, &req.input);
    if req.native {
        return run_native_video(req, &ff, &fps, width, height, audio);
    }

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
    eprintln!(
        "[relayvsr] run (gen={} window={} scale={}, {} frames)",
        req.gen_label, req.window, req.scale, nframes
    );

    let mut srcdir = sr.clone();
    let mut encode_from_raw: Option<PathBuf> = None;
    let (out_w, out_h);
    if !req.png_io {
        let raw = work.path.join("sr.raw");
        run_engine(&lr, &sr, Some(&raw))?;
        let (w, h) = if is_2x && req.upmode == "native" {
            (width * 2, height * 2) // true 2x via the x2 model
        } else if fast2 {
            (width * 2, height * 2) // down-4x: half-res lr, x4 engine -> full res
        } else {
            (width * 4, height * 4) // x4
        };
        out_w = w;
        out_h = h;
        encode_from_raw = Some(raw);
    } else {
        run_engine(&lr, &sr, None)?;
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
        out_w = 0;
        out_h = 0;
    }

    let out = resolve_output(req);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output dir {}: {e}", parent.display()))?;
        }
    }

    eprintln!("[relayvsr] encode -> {} (crf {})", out.display(), req.crf);
    let crf = req.crf.to_string();
    let mut cmd = Command::new(&ff);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    if let Some(raw) = &encode_from_raw {
        let size = format!("{out_w}x{out_h}");
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-framerate", &fps, "-i"])
            .arg(raw);
    } else {
        cmd.args(["-framerate", &fps, "-i"])
            .arg(srcdir.join("f_%05d.png"));
    }
    if audio {
        cmd.arg("-i")
            .arg(&req.input)
            .args(["-map", "0:v", "-map", "1:a", "-c:a", "copy", "-shortest"]);
    }
    if !req.png_io && downscale_4x_to_2x {
        cmd.args(["-vf", "scale=iw/2:ih/2"]);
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
    eprintln!("[relayvsr] done: {}", out.display());
    if req.keep {
        eprintln!("[relayvsr] frames kept in {}", work.path.display());
    }
    Ok(())
}

fn run_native_video(
    req: &VideoRequest,
    ff: &str,
    fps: &str,
    width: usize,
    height: usize,
    audio: bool,
) -> Result<(), String> {
    let interp = req.interp.max(1);
    let phases: Vec<f64> = if interp > 1 {
        (1..interp).map(|k| k as f64 / interp as f64).collect()
    } else {
        Vec::new()
    };
    if req.hq4 {
        vt::hq4_preflight(width, height)?;
    }
    if interp > 1 && !vt::frc_available() {
        return Err(
            "frame interpolation needs macOS 15.4+ with VTFrameProcessor support".to_string(),
        );
    }
    let fps_value = parse_fps(fps)?;
    let (out_w, out_h) = if req.hq4 {
        (width * 4, height * 4)
    } else {
        (width, height)
    };
    let mut hq4 = if req.hq4 {
        Some(vt::Hq4::new(width, height)?)
    } else {
        None
    };
    let mut frc = if interp > 1 {
        Some(vt::Frc::new(out_w, out_h, &phases, fps_value)?)
    } else {
        None
    };
    let out_fps = multiply_fps(fps, interp);
    let out = resolve_output(req);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output dir {}: {e}", parent.display()))?;
        }
    }

    eprintln!(
        "[relayvsr] native decode -> raw rgb24 ({}x{})",
        width, height
    );
    let mut dec_cmd = Command::new(ff);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&req.input);
    if req.limit > 0 {
        dec_cmd.args(["-frames:v", &req.limit.to_string()]);
    }
    dec_cmd
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut dec = dec_cmd
        .spawn()
        .map_err(|e| format!("cannot run {ff}: {e}"))?;

    let crf = req.crf.to_string();
    let out_size = format!("{out_w}x{out_h}");
    eprintln!(
        "[relayvsr] native encode -> {} (crf {}, {}x{}, fps {})",
        out.display(),
        req.crf,
        out_w,
        out_h,
        out_fps
    );
    let mut enc_cmd = Command::new(ff);
    enc_cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    enc_cmd
        .args([
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &out_size, "-framerate", &out_fps, "-i",
            "-",
        ]);
    if audio {
        enc_cmd
            .arg("-i")
            .arg(&req.input)
            .args(["-map", "0:v", "-map", "1:a", "-c:a", "copy", "-shortest"]);
    }
    enc_cmd
        .args([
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
        .arg(&out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    let mut enc = match enc_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = dec.kill();
            let _ = dec.wait();
            return Err(format!("cannot run {ff}: {e}"));
        }
    };

    let mut dec_out = dec.stdout.take().ok_or("decoder stdout unavailable")?;
    let mut enc_in = enc.stdin.take().ok_or("encoder stdin unavailable")?;
    let in_bytes = width * height * 3;
    let out_bytes = out_w * out_h * 3;
    let mut in_buf = vec![0u8; in_bytes];
    let mut hq_buf = if req.hq4 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let mut prev = if interp > 1 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let mut cur = if interp > 1 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let nph = phases.len();
    let mut mids = if interp > 1 {
        vec![0u8; nph * out_bytes]
    } else {
        Vec::new()
    };

    let mut in_count = 0usize;
    let mut out_count = 0usize;
    let mut prev_index = 0i64;
    let mut result: Result<(), String> = Ok(());
    loop {
        match read_full(&mut dec_out, &mut in_buf) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => {
                result = Err(format!("decode stream: {e}"));
                break;
            }
        }
        in_count += 1;
        let frame: &[u8] = if let Some(h) = hq4.as_mut() {
            if let Err(e) = h.process(&in_buf, &mut hq_buf) {
                result = Err(format!("HQ 4x frame {in_count}: {e}"));
                break;
            }
            &hq_buf
        } else {
            &in_buf
        };
        if interp > 1 {
            if in_count == 1 {
                if let Err(e) = enc_in.write_all(frame) {
                    result = Err(format!("encode stream: {e}"));
                    break;
                }
                prev.copy_from_slice(frame);
                out_count += 1;
            } else {
                cur.copy_from_slice(frame);
                if let Some(f) = frc.as_mut() {
                    if let Err(e) = f.pair(&prev, &cur, prev_index, &mut mids) {
                        result = Err(format!("interpolation pair {}: {e}", in_count - 1));
                        break;
                    }
                }
                for k in 0..nph {
                    if let Err(e) =
                        enc_in.write_all(&mids[k * out_bytes..(k + 1) * out_bytes])
                    {
                        result = Err(format!("encode stream: {e}"));
                        break;
                    }
                    out_count += 1;
                }
                if result.is_err() {
                    break;
                }
                if let Err(e) = enc_in.write_all(&cur) {
                    result = Err(format!("encode stream: {e}"));
                    break;
                }
                out_count += 1;
                prev.copy_from_slice(&cur);
                prev_index += 1;
            }
        } else {
            if let Err(e) = enc_in.write_all(frame) {
                result = Err(format!("encode stream: {e}"));
                break;
            }
            out_count += 1;
        }
    }
    drop(enc_in);
    if result.is_err() {
        let _ = dec.kill();
        let _ = enc.kill();
    }
    let dec_status = dec.wait();
    let enc_status = enc.wait();
    result?;
    match dec_status {
        Ok(st) if st.success() => {}
        Ok(st) => return Err(format!("ffmpeg decode failed (exit {:?})", st.code())),
        Err(e) => return Err(format!("ffmpeg decode wait failed: {e}")),
    }
    match enc_status {
        Ok(st) if st.success() => {}
        Ok(st) => return Err(format!("ffmpeg encode failed (exit {:?})", st.code())),
        Err(e) => return Err(format!("ffmpeg encode wait failed: {e}")),
    }
    if out_count == 0 {
        return Err(format!("no frames decoded from {}", req.input.display()));
    }
    eprintln!(
        "[relayvsr] native done: {} input frames -> {} output frames -> {}",
        in_count,
        out_count,
        out.display()
    );
    Ok(())
}
