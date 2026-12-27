//! hq4-mac — standalone Apple VideoToolbox HQ 4x super-resolution and frame
//! interpolation CLI (migrated from ~/h3.c). Video streams stay in raw RGB24
//! between ffmpeg and the VTFrameProcessor bridge.

mod vt;

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Clone)]
struct Opts {
    input: PathBuf,
    output: Option<PathBuf>,
    hq4: bool,
    interp: usize,
    crf: u32,
    limit: usize,
}

fn print_usage() {
    println!(
        "usage:\n  hq4-mac <in.mp4> [out.mp4] [options]\noptions:\n  --hq4                     HQ 4x super resolution (default on)\n  --no-hq4                  disable HQ 4x (use with --interp for interpolation only)\n  --interp N                interpolate N x frames (N=1..16, default 1 = off)\n  --crf N                   libx265 CRF for output video (default 10)\n  --limit N                 only process first N frames\n  --output, -o PATH         output path (default: <stem>_hq4x[_Nx].mp4)\n  -h, --help                print this help"
    );
}

fn parse_args() -> Result<Opts, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("usage: hq4-mac <in.mp4> [out.mp4] [options] (use --help for details)".into());
    }
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut hq4 = true;
    let mut interp = 1usize;
    let mut crf = 10u32;
    let mut limit = 0usize;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, what: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("{what} needs a value"))
        };
        match a {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--hq4" => hq4 = true,
            "--no-hq4" => hq4 = false,
            "--interp" => {
                interp = next(&mut i, "--interp")?.parse().map_err(|_| "bad --interp")?;
                if !(1..=16).contains(&interp) {
                    return Err("--interp must be between 1 and 16".into());
                }
            }
            "--crf" => crf = next(&mut i, "--crf")?.parse().map_err(|_| "bad --crf")?,
            "--limit" => limit = next(&mut i, "--limit")?.parse().map_err(|_| "bad --limit")?,
            "--output" | "-o" => output = Some(next(&mut i, "--output")?.into()),
            other if other.starts_with('-') => return Err(format!("unknown arg: {other}")),
            other => {
                if input.is_none() {
                    input = Some(PathBuf::from(other));
                } else if output.is_none() {
                    output = Some(PathBuf::from(other));
                } else {
                    return Err(format!("extra arg: {other}"));
                }
            }
        }
        i += 1;
    }
    let input = input.ok_or("missing input path")?;
    if !input.exists() {
        return Err(format!("input not found: {}", input.display()));
    }
    if input.is_dir() {
        return Err("input must be a video file".into());
    }
    if !hq4 && interp < 2 {
        return Err("nothing to do: enable HQ4 or use --interp N (N>=2)".into());
    }
    Ok(Opts {
        input,
        output,
        hq4,
        interp,
        crf,
        limit,
    })
}

fn find_tool(name: &str, env_key: &str) -> String {
    let hq = format!("HQ4_{env_key}");
    let sv = format!("SV_{env_key}");
    ffmpeg_embed::find_tool(name, &[hq.as_str(), env_key, sv.as_str()])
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
        .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false)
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

fn default_output(o: &Opts) -> PathBuf {
    if let Some(p) = &o.output {
        return p.clone();
    }
    let stem = o
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let name = if o.hq4 {
        if o.interp > 1 {
            format!("{stem}_hq4x_{}x.mp4", o.interp)
        } else {
            format!("{stem}_hq4x.mp4")
        }
    } else {
        format!("{stem}_interp{}x.mp4", o.interp)
    };
    o.input.with_file_name(name)
}

fn run() -> Result<(), String> {
    let o = parse_args()?;
    let ff = find_tool("ffmpeg", "FFMPEG");
    let probe = find_tool("ffprobe", "FFPROBE");
    let fps = probe_line(&probe, &o.input, "v:0", "stream=r_frame_rate")?;
    if fps.is_empty() {
        return Err(format!("no video stream in {}", o.input.display()));
    }
    let width: usize = probe_line(&probe, &o.input, "v:0", "stream=width")?
        .parse()
        .map_err(|_| format!("cannot read video width from {}", o.input.display()))?;
    let height: usize = probe_line(&probe, &o.input, "v:0", "stream=height")?
        .parse()
        .map_err(|_| format!("cannot read video height from {}", o.input.display()))?;
    let audio = has_audio(&probe, &o.input);

    if o.hq4 {
        vt::hq4_preflight(width, height)?;
    }
    if o.interp > 1 && !vt::frc_available() {
        return Err("frame interpolation needs macOS 15.4+ with VTFrameProcessor support".into());
    }
    let fps_value = parse_fps(&fps)?;
    let (out_w, out_h) = if o.hq4 {
        (width * 4, height * 4)
    } else {
        (width, height)
    };
    let phases: Vec<f64> = if o.interp > 1 {
        (1..o.interp).map(|k| k as f64 / o.interp as f64).collect()
    } else {
        Vec::new()
    };
    let mut hq4 = if o.hq4 {
        Some(vt::Hq4::new(width, height)?)
    } else {
        None
    };
    let mut frc = if o.interp > 1 {
        Some(vt::Frc::new(out_w, out_h, &phases, fps_value)?)
    } else {
        None
    };
    let out_fps = multiply_fps(&fps, o.interp);
    let out = default_output(&o);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output dir {}: {e}", parent.display()))?;
        }
    }

    eprintln!(
        "[hq4] {}x{} -> {}x{} | HQ4 {} | interp {}x | fps {} -> {}",
        width,
        height,
        out_w,
        out_h,
        if o.hq4 { "on" } else { "off" },
        o.interp,
        fps,
        out_fps
    );
    eprintln!("[hq4] encode -> {} (crf {})", out.display(), o.crf);

    let mut dec_cmd = Command::new(&ff);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&o.input);
    if o.limit > 0 {
        dec_cmd.args(["-frames:v", &o.limit.to_string()]);
    }
    dec_cmd
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut dec = dec_cmd
        .spawn()
        .map_err(|e| format!("cannot run {ff}: {e}"))?;

    let out_size = format!("{out_w}x{out_h}");
    let crf = o.crf.to_string();
    let mut enc_cmd = Command::new(&ff);
    enc_cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    enc_cmd
        .args([
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &out_size, "-framerate", &out_fps, "-i",
            "-",
        ]);
    if audio {
        enc_cmd
            .arg("-i")
            .arg(&o.input)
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
    let mut hq_buf = if o.hq4 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let mut prev = if o.interp > 1 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let mut cur = if o.interp > 1 {
        vec![0u8; out_bytes]
    } else {
        Vec::new()
    };
    let nph = phases.len();
    let mut mids = if o.interp > 1 {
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
        if o.interp > 1 {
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
                    if let Err(e) = enc_in.write_all(&mids[k * out_bytes..(k + 1) * out_bytes]) {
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
        return Err(format!("no frames decoded from {}", o.input.display()));
    }
    eprintln!(
        "[hq4] done: {} input frames -> {} output frames -> {}",
        in_count,
        out_count,
        out.display()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("hq4-mac: {e}");
        std::process::exit(1);
    }
}
