#![recursion_limit = "512"]
mod color;
mod dump;
mod engine;
mod image;
mod metal;
mod metadata;
mod model;
mod model_hub;
mod ops;
mod pth;
mod prof;
mod rng;
mod residue;
mod tile;
mod util;
mod vae;
mod vae_video;
mod video;

use dump::*;
use engine::Engine;
use image::Resolution;
use model::{make_plan_heads, Dit};
use ops::*;
use std::time::Instant;
use vae::Vae;

const DEFAULT_INPUT: &str = "/tmp/sv_test_in.png";

struct CliError {
    msg: String,
    usage: bool,
    error_type: String,
    model: Option<String>,
    seed: Option<u64>,
    task: Option<String>,
    step: usize,
    total_steps: usize,
    progress: f64,
    output_path: Option<String>,
    diagnostics_path: Option<String>,
    emit_failed: bool,
}

impl CliError {
    fn usage(msg: impl Into<String>) -> Self {
        Self {
            msg: msg.into(),
            usage: true,
            error_type: "CliArgumentError".into(),
            model: None,
            seed: None,
            task: None,
            step: 0,
            total_steps: 0,
            progress: 0.0,
            output_path: None,
            diagnostics_path: None,
            emit_failed: false,
        }
    }

    fn plain_runtime(msg: impl Into<String>) -> Self {
        Self {
            msg: msg.into(),
            usage: false,
            error_type: "RuntimeError".into(),
            model: None,
            seed: None,
            task: None,
            step: 0,
            total_steps: 0,
            progress: 0.0,
            output_path: None,
            diagnostics_path: None,
            emit_failed: false,
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "dit" => {
                validate_dit(args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/sv_ref"));
                return;
            }
            "vae" => {
                validate_vae(args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/sv_ref"));
                return;
            }
            "vaevid" => {
                validate_vae_video(args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/sv_vid_ref"));
                return;
            }
            "vidref" => {
                validate_video_ref(args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/sv_vid_ref"));
                return;
            }
            "validate" => {
                let refdir = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/sv_ref");
                let input = args.get(3).map(|s| s.as_str()).unwrap_or(DEFAULT_INPUT);
                if let Err(e) = validate_pipeline(refdir, input) {
                    eprintln!("validate failed: {e}");
                    std::process::exit(1);
                }
                return;
            }
            "help" | "-h" | "--help" => {
                usage();
                return;
            }
            _ => {}
        }
    }
    if let Err(e) = run_cli(&args[1..]) {
        let json_events = args[1..].iter().any(|a| a == "--json-events");
        if e.usage {
            if json_events {
                metadata::emit_cli_argument_failure(&args[1..], &e.msg);
            }
            eprintln!("{}", metadata::mflux_usage_text());
            eprintln!("mflux-upscale-seedvr2: error: {}", e.msg);
            std::process::exit(2);
        }
        if e.emit_failed {
            metadata::emit_failed_event(
                json_events,
                e.model.as_deref(),
                e.seed,
                e.task.as_deref(),
                e.step,
                e.total_steps,
                e.progress,
                e.output_path.as_deref(),
                &e.msg,
                &e.error_type,
                None,
                e.diagnostics_path.as_deref(),
            );
        }
        eprintln!("error: {}", e.msg);
        std::process::exit(1);
    }
}

fn usage() {
    eprintln!(
        "usage:\n  seedvr2-mac --image-path IN.png [--output OUT.png] [options]\n  seedvr2-mac --video-path IN.mp4 [--output OUT.mp4] [options]\n  seedvr2-mac validate [refdir] [input.png]\n  seedvr2-mac dit|vae|vaevid|vidref [refdir]\noptions:\n  --download-model       download the selected model into $VSR_MODELS_DIR/SeedVR2 (default ~/VSRStudio/models/SeedVR2) and exit\n  --model/-m HANDLE      model dir, alias (seedvr2, seedvr2-3b, seedvr2-7b, seedvr2-7b-sharp), or HF repo\n  --quantize/-q BITS     quantize bits (3, 4, 5, 6, or 8); on-the-fly quant for F16 checkpoints\n  --image-path/-i PATH [...]   input image(s) or directory (repeatable)\n  --video-path PATH [...]      input video(s) or directory (repeatable)\n  --output/-o PATH       output path or template (default image.png / video.mp4)\n  --resolution/-r VAL    scale (2x), shortest-edge px, or auto (image default 384, video 1x)\n  --softness F           pre-softening 0..1 (default 0.0)\n  --seed/-s N [...]      noise seed(s) (default: time-based)\n  --auto-seeds N         generate N random seeds\n  --steps N              image steps >=1 (default auto: 1, refine 4 on residue)\n  --color-correction M   wavelet|lab|off (default wavelet)\n  --fast-color-correction  accepted\n  --fp16                 metadata precision label float16\n  --vae-tiling / --no-vae-tiling    spatial VAE tiling (video default on)
  --auto-shrink-tile        automatically shrink encode/decode tiles to fit the safe memory budget (low-RAM machines)\n  --vae-encode-tile-size N  square NxN video encode tile px override (default 1024x1024, short side unsplit)\n  --vae-decode-tile-size N  square NxN video decode tile px override (default width 1024 x height 768)\n  --start-seconds F      video clip start time\n  --max-frames N         video frame limit\n  --temporal-chunk-size N     video chunk size (default 49)\n  --temporal-chunk-overlap N  video chunk context overlap (default min(4, chunk/3); 0 = no context, fastest)\n  --adaptive-tail        adaptive tail chunking\n  --drop-audio           do not copy source audio\n  --low-ram              flush cached activation buffers between items (video auto-enables)\n  --mlx-cache-limit-gb GB  Metal buffer pool cache cap (video default 8, clamped to 8 in safe mode)\n  --force-unsafe-video-memory   bypass host-safe memory budget checks\n  --no-validate-health   skip post-save video health check\n  --metadata             write .metadata.json sidecar\n  --embed-metadata       embed EXIF/XMP/IPTC metadata in output image\n  --json-events          emit JSONL runtime events on stdout\n  --progress / --no-progress   human progress output (default on)\n  --replace / --no-replace   overwrite or pick suffixed output name\n  --text-embedding PATH  pos_emb.safetensors / pos_emb.pt override\n  --profile              print stage timings\n  --dump-dir DIR         dump stage tensors"
    );
}

fn nchw_to_tokens_f16(data: &[f32], c: usize, l: usize) -> Vec<u16> {
    let mp = align128(l);
    let mut out = vec![0u16; mp * c];
    for i in 0..l {
        for k in 0..c {
            out[i * c + k] = half_from_f32(data[k * l + i]);
        }
    }
    out
}

fn tok_to_nchw(tok: &[u16], c: usize, l: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * l];
    for i in 0..l {
        for k in 0..c {
            out[k * l + i] = half_to_f32(tok[i * c + k]);
        }
    }
    out
}

fn nhwc_f32_to_nchw(data: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0f32; c * l];
    for y in 0..h {
        for x in 0..w {
            for k in 0..c {
                out[k * l + y * w + x] = data[(y * w + x) * c + k];
            }
        }
    }
    out
}

fn is_video_suffix(p: &str) -> bool {
    let l = p.to_lowercase();
    [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".ts"]
        .iter()
        .any(|e| l.ends_with(e))
}
fn is_image_suffix(p: &str) -> bool {
    let l = p.to_lowercase();
    [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"]
        .iter()
        .any(|e| l.ends_with(e))
}

fn expand_inputs(raw: &[String], video_hint: bool) -> Result<(Vec<String>, bool), String> {
    let mut files = Vec::new();
    for p in raw {
        let path = std::path::Path::new(p);
        if path.is_dir() {
            let mut entries: Vec<_> = std::fs::read_dir(path)
                .map_err(|e| format!("read dir {p}: {e}"))?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|q| {
                    let s = q.to_string_lossy();
                    if video_hint {
                        is_video_suffix(&s)
                    } else {
                        is_image_suffix(&s) || is_video_suffix(&s)
                    }
                })
                .collect();
            entries.sort_by_key(|q| q.to_string_lossy().to_lowercase());
            for e in entries {
                files.push(e.to_string_lossy().into_owned());
            }
        } else {
            files.push(p.clone());
        }
    }
    if files.is_empty() {
        return Ok((Vec::new(), video_hint));
    }
    let mut any_video = video_hint;
    let mut any_image = false;
    for f in &files {
        if is_video_suffix(f) {
            any_video = true;
        } else if is_image_suffix(f) {
            any_image = true;
        } else if video_hint {
            any_video = true;
        } else {
            any_image = true;
        }
    }
    if any_video && any_image && !video_hint {
        return Err("cannot mix image and video inputs in one invocation".into());
    }
    Ok((files, any_video || video_hint))
}

fn ensure_output_token(pattern: &str, token: &str, suffix: &str) -> String {
    if pattern.contains(token) {
        return pattern.to_string();
    }
    let p = std::path::Path::new(pattern);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let ext = p.extension().and_then(|s| s.to_str());
    let name = format!("{stem}{suffix}");
    match ext {
        Some(e) => p.with_file_name(format!("{name}.{e}")).to_string_lossy().into_owned(),
        None => p.with_file_name(name).to_string_lossy().into_owned(),
    }
}

fn resolve_output_path(pattern: &str, overwrite: bool, seed: u64, input_name: &str) -> String {
    let mut out = pattern
        .replace("{seed}", &seed.to_string())
        .replace("{input_name}", input_name)
        .replace("{image_name}", input_name);
    if !overwrite {
        let p = std::path::Path::new(&out).to_path_buf();
        if p.exists() {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out").to_string();
            let ext = p.extension().and_then(|s| s.to_str()).map(|e| format!(".{e}")).unwrap_or_default();
            let parent = p.parent().map(|q| q.to_path_buf()).unwrap_or_default();
            let mut counter = 1usize;
            loop {
                let cand = parent.join(format!("{stem}_{counter}{ext}"));
                if !cand.exists() {
                    out = cand.to_string_lossy().into_owned();
                    break;
                }
                counter += 1;
            }
        }
    }
    out
}

fn image_residue_pcts(decoded: &metal::Buf, ow: usize, proc: &image::Preprocessed) -> (f32, f32) {
    let th = proc.true_h;
    let tw = proc.true_w;
    if th < 256 || tw < 256 {
        return (f32::NAN, f32::NAN);
    }
    let pw = proc.true_w + proc.pad_w;
    let ds = decoded.as_f16_slice();
    let mut dl = vec![0f32; th * tw];
    let mut rl = vec![0f32; th * tw];
    for y in 0..th {
        for x in 0..tw {
            let row = y * ow + x;
            let mut acc = 0f32;
            for c in 0..3 {
                acc += ops::half_to_f32(ds[row * 3 + c]);
            }
            dl[y * tw + x] = acc / 3.0;
            let srow = (y * pw + x) * 3;
            let mut racc = 0f32;
            for c in 0..3 {
                let v = ops::half_to_f32(ops::half_from_f32(proc.data[srow + c]));
                racc += v;
            }
            rl[y * tw + x] = racc / 3.0;
        }
    }
    (
        residue::max_tile_lattice_pct(&dl, th, tw),
        residue::max_tile_lattice_pct(&rl, th, tw),
    )
}

fn acquire_video_lock() -> Result<std::fs::File, String> {
    use std::io::Write as _;
    use std::os::unix::io::AsRawFd;
    let base = std::env::var("MFLUX_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join("Library/Caches/mflux"));
    let dir = base.join("locks");
    std::fs::create_dir_all(&dir).map_err(|e| format!("create lock dir {}: {e}", dir.display()))?;
    let path = dir.join("seedvr2-video.lock");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .map_err(|e| format!("open lock {}: {e}", path.display()))?;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        return Err("Another video restore is already running in mlx-gen. Wait for it to finish or override with --force-unsafe-video-memory.".into());
    }
    let line = format!("{} pid-lock\n", metadata::created_at_now());
    let _ = file.write_all(line.as_bytes());
    Ok(file)
}

fn round_n_f64(x: f64, n: u32) -> f64 {
    let p = 10f64.powi(n as i32);
    (x * p).round() / p
}

fn parse_bool_flag(v: &str) -> Option<bool> {
    match v.to_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

fn normalize_resolution_str(s: &str) -> Result<String, ()> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok("1x".to_string());
    }
    if let Ok(n) = t.parse::<i64>() {
        return Ok(n.to_string());
    }
    if let Some(num) = t.strip_suffix('x').or_else(|| t.strip_suffix('X')) {
        if !num.is_empty() {
            if let Ok(v) = num.parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    return Ok(if v.fract() == 0.0 { format!("{v:.0}x") } else { format!("{v}x") });
                }
            }
        }
    }
    Err(())
}

fn compute_variant_layout(model_dir: &str, model_arg: Option<&str>, sharp_hint: bool) -> (String, String) {
    let root = std::path::Path::new(model_dir);
    let low_dir = model_dir.to_lowercase();
    let lm = model_arg.map(|m| m.to_lowercase());
    let is_sharp = sharp_hint
        || low_dir.contains("7b-sharp")
        || low_dir.contains("7b_sharp")
        || matches!(lm.as_deref(), Some("seedvr2-7b-sharp") | Some("seedvr2-7b-sharp-fp16"));
    if root.join("transformer/model.safetensors.index.json").exists() {
        if is_sharp {
            return ("7b-sharp".into(), "prepared".into());
        }
        let v7 = lm.as_deref() == Some("seedvr2-7b") || low_dir.contains("seedvr2-7b") || low_dir.contains("seedvr2_7b");
        return (if v7 { "7b".into() } else { "3b".into() }, "prepared".into());
    }
    let p3 = root.join("seedvr2_ema_3b.pth").exists();
    let p7 = root.join("seedvr2_ema_7b.pth").exists();
    let p7s = root.join("seedvr2_ema_7b_sharp.pth").exists();
    if p3 || p7 || p7s {
        if p7s && (is_sharp || !p7) {
            return ("7b-sharp".into(), "official".into());
        }
        if p7 {
            return ("7b".into(), "official".into());
        }
        return ("3b".into(), "official".into());
    }
    if is_sharp || low_dir.contains("seedvr2_ema_7b_sharp") {
        return ("7b-sharp".into(), "mlx-native".into());
    }
    if lm.as_deref() == Some("seedvr2-7b") || low_dir.contains("seedvr2-7b") || low_dir.contains("seedvr2_7b") {
        return ("7b".into(), "mlx-native".into());
    }
    ("3b".into(), "mlx-native".into())
}

#[allow(clippy::too_many_arguments)]
fn build_image_metadata(
    model_label: &str,
    variant: &str,
    source_layout: &str,
    seed: u64,
    steps_used: usize,
    steps_mode: &str,
    residue_pct: f32,
    auto_steps: bool,
    height: usize,
    width: usize,
    quant_bits: u32,
    fp16_flag: bool,
    generation_secs: f64,
    input: &str,
    requested_w: usize,
    requested_h: usize,
    src_w: usize,
    src_h: usize,
    res_str: &str,
    softness: f32,
    cc: &str,
    fast_cc: bool,
) -> serde_json::Value {
    let mut m = serde_json::json!({
        "metadata_schema_version": 2,
        "mflux_version": metadata::MFLUX_VERSION,
        "model": model_label,
        "base_model": "None",
        "seed": seed,
        "steps": steps_used,
        "guidance": 1.0,
        "height": height,
        "width": width,
        "precision": if fp16_flag { "mlx.core.float16" } else { "mlx.core.bfloat16" },
        "quantize": if quant_bits > 0 { serde_json::json!(quant_bits) } else { serde_json::Value::Null },
        "generation_time_seconds": (generation_secs * 100.0).round() / 100.0,
        "created_at": metadata::created_at_now(),
        "lora_paths": serde_json::Value::Null,
        "lora_scales": serde_json::Value::Null,
        "image_path": input,
        "image_paths": serde_json::Value::Null,
        "image_strength": serde_json::Value::Null,
        "canvas_policy": "exact-resize",
        "resize_mode": "resize",
        "requested_width": requested_w,
        "requested_height": requested_h,
        "source_image_width": src_w,
        "source_image_height": src_h,
        "controlnet_image_path": serde_json::Value::Null,
        "controlnet_strength": serde_json::Value::Null,
        "masked_image_path": serde_json::Value::Null,
        "depth_image_path": serde_json::Value::Null,
        "redux_image_paths": serde_json::Value::Null,
        "redux_image_strengths": serde_json::Value::Null,
        "prompt": "",
        "negative_prompt": serde_json::Value::Null,
        "runtime_memory": metadata::runtime_memory_snapshot("image-metadata"),
        "resolution": res_str,
        "softness": round_n_f64(softness as f64, 3),
        "color_correction_mode": cc,
        "fast_color_correction": fast_cc,
        "steps_mode": steps_mode,
        "seedvr2_checkpoint_variant": variant,
        "seedvr2_source_layout": source_layout
    });
    if auto_steps && residue_pct.is_finite() {
        m["one_step_residue_pct"] = serde_json::json!(round_n_f64(residue_pct as f64, 2));
    }
    m
}

fn run_cli(args: &[String]) -> Result<(), CliError> {
    // Download-only mode: resolve/download the selected model and exit without
    // requiring inputs or loading the network.
    if args.iter().any(|a| a == "--download-model") {
        let mut model_arg: Option<String> = None;
        let mut quantize: Option<u32> = None;
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--model" | "-m" => {
                    i += 1;
                    model_arg = args.get(i).cloned();
                }
                "--quantize" | "-q" => {
                    i += 1;
                    quantize = args.get(i).and_then(|v| v.parse().ok());
                }
                _ => {}
            }
            i += 1;
        }
        let m = model_arg.unwrap_or_else(|| "seedvr2".to_string());
        let default_model = model_hub::default_model_dir();
        let (dir, _) = model_hub::resolve_model(&m, quantize, &default_model)
            .map_err(CliError::plain_runtime)?;
        eprintln!("[model] ready: {dir}");
        println!("{dir}");
        return Ok(());
    }
    let mut model_arg: Option<String> = None;
    let mut quantize: Option<u32> = None;
    let mut cache_limit_gb: Option<f64> = None;
    let mut raw_inputs: Vec<String> = Vec::new();
    let mut group_flag: Option<String> = None;
    let mut output = "image.png".to_string();
    let mut resolution: Option<String> = None;
    let mut softness = 0.0f32;
    let mut seeds: Vec<u64> = Vec::new();
    let mut auto_seeds: i64 = -1;
    let mut steps: Option<usize> = None;
    let mut cc = "wavelet".to_string();
    let mut fast_cc = false;
    let mut fp16_flag = false;
    let mut txt: Option<String> = None;
    let mut profile = false;
    let mut dump_dir: Option<String> = None;
    let mut force_video = false;
    let mut video_hint = false;
    let mut temporal_chunk_size: i64 = 49;
    let mut temporal_chunk_overlap: i64 = 16;
    let mut chunk_size_explicit = false;
    let mut chunk_overlap_explicit = false;
    let mut adaptive_tail = false;
    let mut start_seconds = 0.0f64;
    let mut max_frames: Option<usize> = None;
    let mut drop_audio = false;
    let mut low_ram = false;
    let mut force_unsafe = false;
    let mut validate_health = true;
    let mut metadata_flag = false;
    let mut embed_metadata = false;
    let mut overwrite = true;
    let mut vae_tiling: Option<bool> = None;
    let mut auto_shrink_tile = false;
    let mut vae_encode_tile_size: Option<usize> = None;
    let mut vae_decode_tile_size: Option<usize> = None;
    let mut json_events = false;
    let mut progress_flag = true;
    let mut i = 0usize;
    while i < args.len() {
        let raw_a = args[i].clone();
        let (a_name, inline_val): (String, Option<String>) = if raw_a.starts_with("--") {
            if let Some((k, v)) = raw_a.split_once('=') {
                (k.to_string(), Some(v.to_string()))
            } else {
                (raw_a.clone(), None)
            }
        } else {
            (raw_a.clone(), None)
        };
        let a = a_name.as_str();
        let next = |i: &mut usize| -> Result<String, CliError> {
            if let Some(v) = &inline_val {
                return Ok(v.clone());
            }
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| CliError::usage(format!("argument {a}: expected one argument")))
        };
        let collect = |i: &mut usize| -> Vec<String> {
            let mut v = Vec::new();
            if let Some(first) = &inline_val {
                v.push(first.clone());
            }
            while *i + 1 < args.len() && !args[*i + 1].starts_with('-') {
                *i += 1;
                v.push(args[*i].clone());
            }
            v
        };
        match a {
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            "--model" | "-m" | "--model-path" => {
                model_arg = Some(next(&mut i)?);
            }
            "--base-model" => {
                let _ = next(&mut i)?;
            }
            "--battery-percentage-stop-limit" | "-B" => {
                let v: i64 = next(&mut i)?.parse().map_err(|_| CliError::usage(format!("argument --battery-percentage-stop-limit: invalid int value")))?;
                let _ = v.clamp(1, 99);
            }
            "--quantize" | "-q" => {
                let v = next(&mut i)?;
                let n: i64 = v.parse().map_err(|_| CliError::usage(format!("argument --quantize/-q: invalid int value: '{v}'")))?;
                if !matches!(n, 3 | 4 | 5 | 6 | 8) {
                    return Err(CliError::usage(format!("argument --quantize/-q: invalid choice: {n} (choose from 3, 5, 4, 6, 8)")));
                }
                quantize = Some(n as u32);
            }
            "--input" | "--image-path" | "-i" | "--video-path" => {
                let is_vid = a == "--video-path";
                if a != "--input" {
                    if let Some(prev) = &group_flag {
                        if (prev == "--video-path") != is_vid {
                            return Err(CliError::usage(format!(
                                "argument {a}: not allowed with argument {prev}"
                            )));
                        }
                    } else {
                        group_flag = Some(a.to_string());
                    }
                }
                if is_vid {
                    video_hint = true;
                    force_video = true;
                }
                let vals = collect(&mut i);
                if vals.is_empty() {
                    let label = if is_vid { "--video-path" } else { "--image-path/-i" };
                    return Err(CliError::usage(format!("argument {label}: expected at least one argument")));
                }
                raw_inputs.extend(vals);
            }
            "--video" => force_video = true,
            "--output" | "-o" => output = next(&mut i)?,
            "--resolution" | "-r" => {
                let v = next(&mut i)?;
                if normalize_resolution_str(&v).is_err() {
                    return Err(CliError::usage(format!(
                        "argument --resolution/-r: '{v}' is not a valid integer or 'auto' or a scale factor like '2x' or '3.5x'"
                    )));
                }
                resolution = Some(v);
            }
            "--softness" => {
                softness = next(&mut i)?
                    .parse()
                    .map_err(|_| CliError::usage("argument --softness: invalid float value"))?;
            }
            "--seed" | "-s" => {
                let vals = collect(&mut i);
                if vals.is_empty() {
                    return Err(CliError::usage("argument --seed/-s: expected at least one argument"));
                }
                for v in vals {
                    let n: i64 = v.parse().map_err(|_| CliError::usage(format!("argument --seed/-s: invalid int value: '{v}'")))?;
                    seeds.push(n.max(0) as u64);
                }
            }
            "--auto-seeds" => {
                auto_seeds = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --auto-seeds: invalid int value"))?;
            }
            "--steps" => {
                let n: i64 = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --steps: invalid int value"))?;
                if n < 1 {
                    return Err(CliError::usage("--steps must be >= 1"));
                }
                steps = Some(n as usize);
            }
            "--color-correction" => {
                let v = next(&mut i)?;
                match v.as_str() {
                    "wavelet" | "lab" | "off" => cc = v,
                    _ => return Err(CliError::usage(format!("argument --color-correction: invalid choice: '{v}' (choose from 'wavelet', 'lab', 'off')"))),
                }
            }
            "--fast-color-correction" => fast_cc = true,
            "--fp16" => fp16_flag = true,
            "--vae-tiling" => vae_tiling = Some(true),
            "--no-vae-tiling" => vae_tiling = Some(false),
            "--auto-shrink-tile" => auto_shrink_tile = true,
            "--vae-encode-tile-size" => {
                vae_encode_tile_size = Some(next(&mut i)?.parse().map_err(|_| CliError::usage("argument --vae-encode-tile-size: invalid int value"))?);
            }
            "--vae-decode-tile-size" => {
                vae_decode_tile_size = Some(next(&mut i)?.parse().map_err(|_| CliError::usage("argument --vae-decode-tile-size: invalid int value"))?);
            }
            "--start-seconds" => {
                start_seconds = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --start-seconds: invalid float value"))?;
            }
            "--max-frames" => {
                let v: i64 = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --max-frames: invalid int value"))?;
                if v < 0 {
                    return Err(CliError::usage("--max-frames must be greater than zero."));
                }
                max_frames = Some(v as usize);
            }
            "--drop-audio" => drop_audio = true,
            "--temporal-chunk-size" => {
                temporal_chunk_size = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --temporal-chunk-size: invalid int value"))?;
                chunk_size_explicit = true;
            }
            "--temporal-chunk-overlap" => {
                temporal_chunk_overlap = next(&mut i)?.parse().map_err(|_| CliError::usage("argument --temporal-chunk-overlap: invalid int value"))?;
                chunk_overlap_explicit = true;
            }
            "--adaptive-tail" => adaptive_tail = true,
            "--low-ram" => low_ram = true,
            "--force-unsafe-video-memory" => force_unsafe = true,
            "--no-validate-health" => validate_health = false,
            "--metadata" => metadata_flag = true,
            "--embed-metadata" => embed_metadata = true,
            "--replace" => {
                let candidate = if let Some(v) = &inline_val {
                    Some(v.clone())
                } else if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    i += 1;
                    Some(args[i].clone())
                } else {
                    None
                };
                if let Some(cv) = candidate {
                    overwrite = parse_bool_flag(&cv).ok_or_else(|| CliError::usage(format!("argument --replace: '{cv}' is not a valid boolean value")))?;
                } else {
                    overwrite = true;
                }
            }
            "--no-replace" => overwrite = false,
            "--progress" => progress_flag = true,
            "--no-progress" => progress_flag = false,
            "--json-events" => json_events = true,
            "--debug" => {}
            "--stepwise-image-output-dir" => {
                let _ = next(&mut i)?;
            }
            "--preview-decoder" => {
                let v = next(&mut i)?;
                if !matches!(v.as_str(), "auto" | "tiny" | "full") {
                    return Err(CliError::usage(format!("argument --preview-decoder: invalid choice: '{v}' (choose from 'auto', 'tiny', 'full')")));
                }
            }
            "--mlx-cache-limit-gb" | "--cache-limit-gb" => {
                cache_limit_gb = Some(next(&mut i)?.parse().map_err(|_| CliError::usage("argument --mlx-cache-limit-gb: invalid float value"))?);
            }
            "--text-embedding" => txt = Some(next(&mut i)?),
            "--profile" => profile = true,
            "--dump-dir" => dump_dir = Some(next(&mut i)?),
            other => return Err(CliError::usage(format!("unrecognized arguments: {other}"))),
        }
        i += 1;
    }

    if auto_seeds != -1 && auto_seeds < 1 {
        return Err(CliError::usage("--auto-seeds must be greater than zero."));
    }
    if seeds.is_empty() {
        if auto_seeds > 0 {
            let mut state = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e3779b97f4a7c15)
                | 1;
            let mut pool: Vec<u64> = (0..=10_000_000u64).collect();
            for idx in 0..(auto_seeds as usize).min(pool.len()) {
                let rem = pool.len() - idx;
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let j = idx + (state as usize % rem);
                pool.swap(idx, j);
                seeds.push(pool[idx]);
            }
            while seeds.len() < auto_seeds as usize {
                state ^= state << 13;
                seeds.push((state % 10_000_001) as u64);
            }
        } else {
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(42);
            seeds.push(now_secs);
        }
    }
    {
        let mut uniq = std::collections::HashSet::new();
        for s in &seeds {
            if !uniq.insert(*s) {
                return Err(CliError::usage(
                    "--seed values must be unique within one invocation because repeated seeds would overwrite the same output path.",
                ));
            }
        }
    }

    let (inputs, video_mode) = expand_inputs(&raw_inputs, force_video || video_hint).map_err(CliError::usage)?;
    if inputs.is_empty() && group_flag.is_none() {
        return Err(CliError::usage("one of the arguments --image-path/-i --video-path is required"));
    }
    if inputs.is_empty() {
        metadata::cli_print("No images or videos to upscale.", json_events, false);
        return Ok(());
    }

    if !video_mode {
        if start_seconds != 0.0 || max_frames.is_some() {
            return Err(CliError::usage("--start-seconds and --max-frames are only supported with --video-path."));
        }
        if adaptive_tail {
            return Err(CliError::usage("--adaptive-tail is only supported with --video-path."));
        }
    }
    if temporal_chunk_size <= 0 {
        return Err(CliError::usage("--temporal-chunk-size must be greater than zero."));
    }
    if temporal_chunk_overlap < 0 {
        return Err(CliError::usage("--temporal-chunk-overlap must be greater than or equal to zero."));
    }
    if temporal_chunk_overlap >= temporal_chunk_size {
        return Err(CliError::usage("--temporal-chunk-overlap must be smaller than --temporal-chunk-size."));
    }

    let model_for_resolve = model_arg.clone().unwrap_or_else(|| "seedvr2".to_string());
    let default_model = model_hub::default_model_dir();
    let (model_dir, resolved_sharp_hint) = model_hub::resolve_model(&model_for_resolve, quantize, &default_model)
        .map_err(CliError::plain_runtime)?;
    let model_label = match model_arg.as_deref() {
        None => "ByteDance-Seed/SeedVR2-3B".to_string(),
        Some(m) => match m.to_lowercase().as_str() {
            "seedvr2" | "seedvr2-3b" => "ByteDance-Seed/SeedVR2-3B".to_string(),
            "seedvr2-7b" | "seedvr2-7b-sharp" | "seedvr2-7b-sharp-fp16" => "ByteDance-Seed/SeedVR2-7B".to_string(),
            _ => m.to_string(),
        },
    };
    let (variant, source_layout) = compute_variant_layout(&model_dir, model_arg.as_deref(), resolved_sharp_hint);
    let sharp_hint_eff = resolved_sharp_hint || variant == "7b-sharp";

    let multi_input = inputs.len() > 1;
    let multi_seed = seeds.len() > 1;
    let mut out_pattern = output.clone();
    if video_mode && out_pattern == "image.png" {
        out_pattern = "video.mp4".to_string();
    }
    if multi_seed {
        out_pattern = ensure_output_token(&out_pattern, "{seed}", "_seed_{seed}");
    }
    if multi_input {
        out_pattern = ensure_output_token(&out_pattern, "{input_name}", "_{input_name}");
    }

    if overwrite {
        let mut planned: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
        for src in &inputs {
            let stem = std::path::Path::new(src)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "input".to_string());
            let src_name = std::path::Path::new(src)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| src.clone());
            for &seed in &seeds {
                let rendered = out_pattern
                    .replace("{seed}", &seed.to_string())
                    .replace("{input_name}", &stem)
                    .replace("{image_name}", &stem);
                planned.entry(rendered).or_default().push(format!("{src_name} (seed {seed})"));
            }
        }
        let mut details: Vec<String> = Vec::new();
        for (path, sources) in &planned {
            if sources.len() > 1 {
                details.push(format!("{path} <- {}", sources.join(", ")));
            }
        }
        if !details.is_empty() {
            return Err(CliError::usage(format!(
                "SeedVR2 would write multiple results to the same output path with --replace true. Use distinct source basenames, choose a different --output template, or pass --replace false. Collisions: {}",
                details.join("; ")
            )));
        }
    }

    let temporal_chunk_size_u = temporal_chunk_size as usize;
    let temporal_chunk_overlap_u = temporal_chunk_overlap as usize;
    let t_all = Instant::now();

    if video_mode {
        let safe_video_mode = !force_unsafe;
        if !low_ram {
            metadata::cli_print("SeedVR2 video mode: enabling --low-ram automatically.", json_events, false);
            low_ram = true;
        }
        if vae_tiling.is_none() {
            metadata::cli_print("SeedVR2 video mode: enabling --vae-tiling by default.", json_events, false);
            vae_tiling = Some(true);
        }
        let cap_gb = match cache_limit_gb {
            None => 8.0,
            Some(v) if safe_video_mode && (v < 0.0 || v > 8.0) => {
                metadata::cli_print("SeedVR2 safe video mode: clamping --mlx-cache-limit-gb to 8.", json_events, false);
                8.0
            }
            Some(v) => v,
        };
        let res_str = match resolution {
            None => "1x".to_string(),
            Some(r) => normalize_resolution_str(&r).unwrap_or_else(|_| "1x".to_string()),
        };
        let tiling_on = vae_tiling.unwrap_or(true);
        // Encode and decode defaults are both square 1024×1024.
        let short_def = 1024usize;
        // Encode default: square 1024×1024 tile budget; encoder splits only the
        // long side (short side stays unsplit).
        let enc_tile = if tiling_on {
            match vae_encode_tile_size {
                // Explicit --vae-encode-tile-size N means square N×N encode tiles.
                Some(e) => Some((e, e, 64usize)),
                None => Some((short_def, short_def, 64usize)),
            }
        } else {
            None
        };
        // Decode default: 1024 (short/width) × 768 (long/height) pixel caps.
        let dec_tile = if tiling_on {
            match vae_decode_tile_size {
                Some(e) => Some((e, e, 64usize)),
                None => Some((short_def, 768usize, 64usize)),
            }
        } else {
            None
        };
        let mut vopts_list: Vec<(video::VideoOpts, String)> = Vec::new();
        for input in &inputs {
            let stem = std::path::Path::new(input)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("video")
                .to_string();
            for &seed in &seeds {
                let out = resolve_output_path(&out_pattern, overwrite, seed, &stem);
                let opts = video::VideoOpts {
                    input: input.clone(),
                    output: out.clone(),
                    model_dir: model_dir.clone(),
                    resolution: res_str.clone(),
                    softness,
                    seed,
                    steps: steps.unwrap_or(1),
                    color_correction: cc.clone(),
                    temporal_chunk_size: temporal_chunk_size_u,
                    temporal_chunk_overlap: temporal_chunk_overlap_u,
                    chunk_size_explicit,
                    chunk_overlap_explicit,
                    adaptive_tail,
                    start_seconds,
                    max_frames,
                    drop_audio,
                    vae_encode_tile: enc_tile,
                    vae_decode_tile: dec_tile,
                    force_unsafe_memory_profile: force_unsafe,
                    validate_health,
                    metadata: metadata_flag,
                    overwrite,
                    profile,
                    dump_dir: dump_dir.clone(),
                    model_label: model_label.clone(),
                    model_arg: model_arg.clone(),
                    variant: variant.clone(),
                    source_layout: source_layout.clone(),
                    quantize_bits: 0,
                    fp16_flag,
                    fast_cc,
                    low_ram_requested: low_ram,
                    low_ram_effective: true,
                    cache_limit_gb: cap_gb,
                    json_events,
                    progress: progress_flag,
                    vae_tiling_requested: tiling_on,
                    auto_shrink_tile,
                    enc_tile_explicit: vae_encode_tile_size.is_some(),
                    dec_tile_explicit: vae_decode_tile_size.is_some(),
                };
                vopts_list.push((opts, out));
            }
        }
        for (vo, _) in &vopts_list {
            if let Err(ve) = video::preflight_plan(vo) {
                return Err(if ve.is_usage { CliError::usage(ve.msg) } else { CliError::plain_runtime(ve.msg) });
            }
        }
        let _video_lock = acquire_video_lock().map_err(CliError::plain_runtime)?;
        let eng = Engine::load_mode_quant(&model_dir, txt.as_deref(), true, sharp_hint_eff, quantize)
            .map_err(CliError::plain_runtime)?;
        eng.ops.ctx.set_pool_cap_gb(cap_gb);
        if profile {
            eprintln!(
                "[t] load {:.3}s (ops {:.3}s dit {:.3}s vae {:.3}s)",
                t_all.elapsed().as_secs_f64(),
                eng.t_ops,
                eng.t_dit_load,
                eng.t_vae_load
            );
        }
        for (mut opts, out) in vopts_list {
            opts.quantize_bits = eng.quant_bits;
            let r = video::restore_video(&eng, &opts);
            if low_ram {
                eng.ops.ctx.flush_pool();
            }
            if let Err(ve) = r {
                if ve.is_usage {
                    return Err(CliError::usage(ve.msg));
                }
                return Err(CliError {
                    msg: ve.msg,
                    usage: false,
                    error_type: ve.error_type,
                    model: Some(model_label.clone()),
                    seed: Some(opts.seed),
                    task: Some("video-to-video".into()),
                    step: ve.step,
                    total_steps: ve.total_steps,
                    progress: ve.progress,
                    output_path: Some(out),
                    diagnostics_path: ve.diagnostics_path,
                    emit_failed: !ve.event_emitted,
                });
            }
        }
        return Ok(());
    }

    // Image mode
    let image_cc = cc.as_str();
    let res_str = match resolution {
        None => "384".to_string(),
        Some(r) => normalize_resolution_str(&r).unwrap_or_else(|_| "384".to_string()),
    };
    let eng = Engine::load_mode_quant(&model_dir, txt.as_deref(), false, sharp_hint_eff, quantize)
        .map_err(CliError::plain_runtime)?;
    if let Some(gb) = cache_limit_gb {
        eng.ops.ctx.set_pool_cap_gb(gb);
    }
    if profile {
        eprintln!(
            "[t] load {:.3}s (ops {:.3}s dit {:.3}s vae {:.3}s)",
            t_all.elapsed().as_secs_f64(),
            eng.t_ops,
            eng.t_dit_load,
            eng.t_vae_load
        );
    }
    let res_obj = Resolution::parse(&res_str).map_err(CliError::plain_runtime)?;
    for input in &inputs {
        let t_img = Instant::now();
        let src_img = image::load_rgb(input).map_err(CliError::plain_runtime)?;
        let (src_w, src_h) = (src_img.w, src_img.h);
        drop(src_img);
        let proc = image::preprocess(input, &res_obj, softness).map_err(CliError::plain_runtime)?;
        let enc_tile_cfg = if vae_tiling == Some(true) {
            Some((vae_encode_tile_size.unwrap_or(768), 128usize))
        } else {
            None
        };
        let auto_decode = proc.true_h * proc.true_w > 1_048_576;
        let dec_tile_cfg = if vae_tiling == Some(false) {
            None
        } else if auto_decode || vae_tiling == Some(true) {
            Some((vae_decode_tile_size.unwrap_or(512), 64usize))
        } else {
            None
        };
        let (cond, hl, wl) = eng
            .encode_preprocessed_tiled(&proc, enc_tile_cfg)
            .map_err(CliError::plain_runtime)?;
        let stem = std::path::Path::new(input)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string();
        for &seed in &seeds {
            let out = resolve_output_path(&out_pattern, overwrite, seed, &stem);
            let t0 = Instant::now();
            let img_err = |msg: String, step: usize, total: usize| -> CliError {
                CliError {
                    msg,
                    usage: false,
                    error_type: "RuntimeError".into(),
                    model: Some(model_label.clone()),
                    seed: Some(seed),
                    task: Some("image-to-image".into()),
                    step,
                    total_steps: total,
                    progress: if total > 0 { (step as f64 / total as f64).min(1.0) } else { 0.0 },
                    output_path: Some(out.clone()),
                    diagnostics_path: None,
                    emit_failed: true,
                }
            };
            let noise = eng.noise_tokens(seed, hl, wl);
            let first_steps = steps.unwrap_or(1);
            metadata::emit_run_event(json_events, &model_label, seed, "start", "image-to-image", 0, first_steps, None, None);
            let mut last_step = 0usize;
            let mut last_total = first_steps;
            let cb_first = |s: usize| {
                metadata::emit_run_event(json_events, &model_label, seed, "denoise", "image-to-image", s, first_steps, Some(s - 1), None);
                if progress_flag {
                    eprintln!("\rDenoising {s}/{first_steps} ({:.0}%)", (s as f64 / first_steps.max(1) as f64) * 100.0);
                    if s == first_steps {
                        eprintln!();
                    }
                }
            };
            let mut latents = eng
                .denoise_cb(&cond, &noise, hl, wl, first_steps, dump_dir.as_deref(), Some(&cb_first))
                .map_err(|e| img_err(e, last_step, last_total))?;
            last_step = first_steps;
            let (mut decoded, mut oh, mut ow) = eng
                .decode_tokens_tiled(&latents, hl, wl, dec_tile_cfg)
                .map_err(|e| img_err(e, last_step, last_total))?;
            let mut steps_used = first_steps;
            let mut steps_mode = if steps.is_some() { "manual" } else { "auto" };
            let mut residue_pct = f32::NAN;
            if steps.is_none() {
                let (dpct, rpct) = image_residue_pcts(&decoded, ow, &proc);
                residue_pct = dpct;
                if residue::one_step_residue_detected(dpct, rpct) {
                    if profile {
                        eprintln!(
                            "[t] one-step residue {:.2}% detected (source {:.2}%), refining with 4 steps",
                            dpct, rpct
                        );
                    }
                    steps_mode = "auto-refined";
                    steps_used = 4;
                    last_total = 4;
                    last_step = 0;
                    let cb_refine = |s: usize| {
                        metadata::emit_run_event(json_events, &model_label, seed, "denoise", "image-to-image", s, 4, Some(s - 1), None);
                        if progress_flag {
                            eprintln!("\rRefining {s}/4 ({:.0}%)", (s as f64 / 4.0) * 100.0);
                            if s == 4 {
                                eprintln!();
                            }
                        }
                    };
                    latents = eng
                        .denoise_cb(&cond, &noise, hl, wl, 4, dump_dir.as_deref(), Some(&cb_refine))
                        .map_err(|e| img_err(e, last_step, last_total))?;
                    let (d2, o2, w2) = eng
                        .decode_tokens_tiled(&latents, hl, wl, dec_tile_cfg)
                        .map_err(|e| img_err(e, last_step, last_total))?;
                    decoded = d2;
                    oh = o2;
                    ow = w2;
                    last_step = 4;
                }
            }
            metadata::emit_run_event(json_events, &model_label, seed, "generated", "image-to-image", last_step, last_total, None, None);
            let rgb = eng
                .finalize(&decoded, oh, ow, &proc, proc.true_h, proc.true_w, image_cc, true)
                .map_err(|e| img_err(e, last_step, last_total))?;
            metadata::emit_run_event(json_events, &model_label, seed, "save", "image-to-image", last_step, last_total, None, Some(&out));
            image::save_png(&out, proc.true_w, proc.true_h, &rgb).map_err(|e| img_err(e, last_step, last_total))?;
            let mut meta = build_image_metadata(
                &model_label,
                &variant,
                &source_layout,
                seed,
                steps_used,
                steps_mode,
                residue_pct,
                steps.is_none(),
                proc.true_h,
                proc.true_w,
                eng.quant_bits,
                fp16_flag,
                t0.elapsed().as_secs_f64(),
                input,
                proc.true_w,
                proc.true_h,
                src_w,
                src_h,
                &res_str,
                softness,
                image_cc,
                fast_cc,
            );
            metadata::apply_inheritance(&mut meta, metadata::read_source_exif_json(input).as_ref());
            if metadata_flag {
                let mp = std::path::Path::new(&out).with_extension("metadata.json");
                metadata::write_sidecar_json(&mp, &meta).map_err(|e| img_err(e, last_step, last_total))?;
            }
            if embed_metadata {
                image::embed_image_metadata(&out, &meta).map_err(|e| img_err(e, last_step, last_total))?;
            }
            metadata::emit_run_event(json_events, &model_label, seed, "complete", "image-to-image", last_step, last_total, None, Some(&out));
            if profile {
                eprintln!(
                    "[t] image {} seed={} steps={} {}x{} total {:.3}s",
                    input, seed, steps_used, proc.true_w, proc.true_h, t_img.elapsed().as_secs_f64()
                );
            }
            if low_ram {
                eng.ops.ctx.flush_pool();
            }
        }
    }
    Ok(())
}
fn validate_pipeline(refdir: &str, input: &str) -> Result<(), String> {
    let eng = Engine::load(&model_hub::default_model_dir(), None)?;
    eprintln!(
        "[t] load {:.3}s (ops {:.3}s dit {:.3}s vae {:.3}s)",
        eng.t_ops + eng.t_dit_load + eng.t_vae_load,
        eng.t_ops,
        eng.t_dit_load,
        eng.t_vae_load
    );

    // 1) preprocess
    let t = Instant::now();
    let proc = image::preprocess(input, &Resolution::parse("2x")?, 0.0)?;
    let t_pre = t.elapsed().as_secs_f64();
    let ph = proc.true_h + proc.pad_h;
    let pw = proc.true_w + proc.pad_w;
    eprintln!("processed: {}x{} (true {}x{}) in {:.4}s", ph, pw, proc.true_h, proc.true_w, t_pre);
    let pre_ref = read_f32_dump(refdir, "processed")?;
    let pre_nchw = nhwc_f32_to_nchw(&proc.data, 3, ph, pw);
    let bits_match = pre_nchw
        .iter()
        .zip(pre_ref.data.iter())
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    eprintln!(
        "preprocess: {}  bit-exact {}/{}",
        fmt_metrics(&compare(&pre_nchw, &pre_ref.data)),
        bits_match,
        pre_nchw.len()
    );

    // 2) noise RNG
    let (hl, wl) = (48usize, 48usize);
    let l = hl * wl;
    let t = Instant::now();
    let nchw = rng::mlx_normal_f16_nchw(42, 16 * l);
    let t_noise = t.elapsed().as_secs_f64();
    let nf: Vec<f32> = nchw.iter().map(|&h| half_to_f32(h)).collect();
    let noise_ref = read_f32_dump(refdir, "noise_latents")?;
    let mut exact = 0usize;
    for i in 0..16 * l {
        if half_from_f32(noise_ref.data[i]) == nchw[i] {
            exact += 1;
        }
    }
    eprintln!(
        "noise: {}  f16-exact {}/{} in {:.4}s",
        fmt_metrics(&compare(&nf, &noise_ref.data)),
        exact,
        16 * l,
        t_noise
    );

    // 3) encode
    let t = Instant::now();
    let (cond, ehl, ewl) = eng.encode_preprocessed(&proc)?;
    let t_enc = t.elapsed().as_secs_f64();
    let cs = cond.as_f16_slice();
    let got = tok_to_nchw(&cs[..ehl * ewl * 16], 16, ehl * ewl);
    let enc_ref = read_f32_dump(refdir, "encoded_latent")?;
    eprintln!("encode: {} in {:.3}s", fmt_metrics(&compare(&got, &enc_ref.data)), t_enc);

    // 4) denoise (dit + euler) with our noise latents
    let t = Instant::now();
    let noise_b = eng.noise_tokens(42, ehl, ewl);
    let latents = eng.denoise(&cond, &noise_b, ehl, ewl, 1, None)?;
    let t_dit = t.elapsed().as_secs_f64();
    let ls = latents.as_f16_slice();
    let got = tok_to_nchw(&ls[..ehl * ewl * 16], 16, ehl * ewl);
    let lat_ref = read_f32_dump(refdir, "latents_step1")?;
    eprintln!("denoise(1): {} in {:.3}s", fmt_metrics(&compare(&got, &lat_ref.data)), t_dit);

    // 4b) same with exact reference cond + noise (isolates dit+euler from vae encode diff)
    let ref_cond = nchw_to_tokens_f16(&enc_ref.data, 16, ehl * ewl);
    let ref_cond_b = eng.ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(ref_cond.as_ptr() as *const u8, ref_cond.len() * 2)
    });
    let ref_noise_b = eng.noise_tokens_from_nchw(&noise_ref.data, ehl, ewl);
    let latents_refin = eng.denoise(&ref_cond_b, &ref_noise_b, ehl, ewl, 1, None)?;
    let ls = latents_refin.as_f16_slice();
    let got = tok_to_nchw(&ls[..ehl * ewl * 16], 16, ehl * ewl);
    eprintln!("denoise(1, ref cond+noise): {}", fmt_metrics(&compare(&got, &lat_ref.data)));

    // 5) decode
    let t = Instant::now();
    let (decoded, oh, ow) = eng.decode_tokens(&latents, ehl, ewl)?;
    let t_dec = t.elapsed().as_secs_f64();
    let ds = decoded.as_f16_slice();
    let got = tok_to_nchw(&ds[..oh * ow * 3], 3, oh * ow);
    let dec_ref = read_f32_dump(refdir, "decoded")?;
    eprintln!("decode: {} in {:.3}s", fmt_metrics(&compare(&got, &dec_ref.data)), t_dec);

    // 6) final image (color correction, production style f16)
    let t = Instant::now();
    let rgb = eng.finalize(&decoded, oh, ow, &proc, proc.true_h, proc.true_w, "wavelet", true)?;
    let t_cc = t.elapsed().as_secs_f64();
    image::save_png("/tmp/sv_rust_final.png", proc.true_w, proc.true_h, &rgb)?;

    // Expected u8 from reference final_wavelet.f32 using production save formula
    let fw_ref = read_f32_dump(refdir, "final_wavelet")?;
    let th = proc.true_h;
    let tw = proc.true_w;
    let mut ref_tok = vec![0u16; th * tw * 3];
    for y in 0..th {
        for x in 0..tw {
            for c in 0..3 {
                ref_tok[(y * tw + x) * 3 + c] = half_from_f32(fw_ref.data[c * th * tw + y * tw + x]);
            }
        }
    }
    let exp_rgb = image::f16_image_to_rgb8(&ref_tok, th * tw);
    let mut maxd = 0i32;
    let mut sumd = 0f64;
    let mut n_exact = 0usize;
    for i in 0..rgb.len() {
        let d = (rgb[i] as i32 - exp_rgb[i] as i32).abs();
        if d > maxd {
            maxd = d;
        }
        sumd += d as f64;
        if d == 0 {
            n_exact += 1;
        }
    }
    eprintln!(
        "final rgb vs ref: mad {:.4} max {maxd} exact {:.3}%  (finalize {:.4}s)",
        sumd / rgb.len() as f64,
        100.0 * n_exact as f64 / rgb.len() as f64,
        t_cc
    );

    // 7) isolated exact color-correction check using reference decoded/style tensors
    let content_tok = nchw_to_tokens_f16(&dec_ref.data, 3, th * tw);
    let content_b = eng.ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(content_tok.as_ptr() as *const u8, content_tok.len() * 2)
    });
    let style_nhwc = nhwc_from_nchw(&pre_ref.data, 3, th, tw);
    for (label, style_f16) in [("style f32", false), ("style f16", true)] {
        let style: Vec<f32> = if style_f16 {
            style_nhwc.iter().map(|&v| half_to_f32(half_from_f32(v))).collect()
        } else {
            style_nhwc.clone()
        };
        let style_b = eng.ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(style.as_ptr() as *const u8, style.len() * 4)
        });
        let t = Instant::now();
        let out = color::wavelet_cc(&eng.ops, &content_b, &style_b, th * tw, th, tw)?;
        eng.ops.submit()?;
        let dt = t.elapsed().as_secs_f64();
        let got = tok_to_nchw(out.as_f16_slice(), 3, th * tw);
        eprintln!(
            "cc [{}]: {} in {:.4}s",
            label,
            fmt_metrics(&compare(&got, &fw_ref.data)),
            dt
        );
    }
    Ok(())
}

fn nhwc_from_nchw(data: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0f32; l * c];
    for k in 0..c {
        for i in 0..l {
            out[i * c + k] = data[k * l + i];
        }
    }
    out
}

fn validate_vae(refdir: &str) {
    let t0 = std::time::Instant::now();
    let src = include_str!("../shaders/seedvr2.metal");
    let ops = match Ops::new(src) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ops init failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] ops init {:.3}s", t0.elapsed().as_secs_f64());
    let t1 = std::time::Instant::now();
    let mut shards = Shards::open(&[
        "/Users/qitmac001806/models/seedvr2-3b-8bit/vae/0.safetensors".to_string(),
    ])
    .unwrap();
    let vae = match Vae::load(&ops, &mut shards) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("vae load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] vae load {:.3}s", t1.elapsed().as_secs_f64());

    // encode: processed [1,3,384,384] NCHW -> tokens [L,3]
    let (h, w) = (384usize, 384usize);
    let l = h * w;
    let proc = read_f32_dump(refdir, "processed").unwrap();
    let img_tok = nchw_to_tokens_f16(&proc.data, 3, l);
    let img_b = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(img_tok.as_ptr() as *const u8, img_tok.len() * 2)
    });
    let t2 = std::time::Instant::now();
    let (lat, hl, wl) = vae.encode(&ops, &img_b, h, w).unwrap();
    ops.submit().unwrap();
    eprintln!("[t] vae encode {:.3}s ({hl}x{wl})", t2.elapsed().as_secs_f64());
    let ll = hl * wl;
    let got = lat.as_f16_slice();
    let mut gotf = vec![0f32; 16 * ll];
    for i in 0..ll {
        for c in 0..16 {
            gotf[c * ll + i] = half_to_f32(got[i * 16 + c]);
        }
    }
    let enc_ref = read_f32_dump(refdir, "encoded_latent").unwrap();
    let m = compare(&gotf, &enc_ref.data);
    eprintln!("encoded_latent: {}", fmt_metrics(&m));

    // decode: latents_step1 [1,16,1,48,48] -> tokens [L,16]
    let lat_ref = read_f32_dump(refdir, "latents_step1").unwrap();
    let z_tok = nchw_to_tokens_f16(&lat_ref.data, 16, ll);
    let z_b = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(z_tok.as_ptr() as *const u8, z_tok.len() * 2)
    });
    let t3 = std::time::Instant::now();
    let (out, oh, ow) = vae.decode(&ops, &z_b, hl, wl).unwrap();
    ops.submit().unwrap();
    eprintln!("[t] vae decode {:.3}s ({oh}x{ow})", t3.elapsed().as_secs_f64());
    let ol = oh * ow;
    let got = out.as_f16_slice();
    let mut gotf = vec![0f32; 3 * ol];
    for i in 0..ol {
        for c in 0..3 {
            gotf[c * ol + i] = half_to_f32(got[i * 3 + c]);
        }
    }
    let dec_ref = read_f32_dump(refdir, "decoded").unwrap();
    let m = compare(&gotf, &dec_ref.data);
    eprintln!("decoded: {}", fmt_metrics(&m));
}

fn validate_dit(refdir: &str) {
    let t0 = std::time::Instant::now();
    let src = include_str!("../shaders/seedvr2.metal");
    let ops = match Ops::new(src) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ops init failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] ops init {:.3}s", t0.elapsed().as_secs_f64());
    let t1 = std::time::Instant::now();
    let mut shards = Shards::open(&[
        "/Users/qitmac001806/models/seedvr2-3b-8bit/transformer/0.safetensors".to_string(),
        "/Users/qitmac001806/models/seedvr2-3b-8bit/transformer/1.safetensors".to_string(),
    ])
    .unwrap();
    let dit = match Dit::load(&ops, &mut shards) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("dit load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] dit load {:.3}s", t1.elapsed().as_secs_f64());

    let noise = read_f32_dump(refdir, "noise_latents").unwrap();
    let (hl, wl) = (48usize, 48usize);
    let l = hl * wl;
    let mut lat = vec![0u16; l * 16];
    for c in 0..16 {
        for i in 0..l {
            lat[i * 16 + c] = half_from_f32(noise.data[c * l + i]);
        }
    }
    let lat_b = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(lat.as_ptr() as *const u8, lat.len() * 2)
    });
    let enc = read_f32_dump(refdir, "encoded_latent").unwrap();
    let mut cond = vec![0u16; l * 16];
    for c in 0..16 {
        for i in 0..l {
            cond[i * 16 + c] = half_from_f32(enc.data[c * l + i]);
        }
    }
    let cond_b = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(cond.as_ptr() as *const u8, cond.len() * 2)
    });

    let txt = read_f32_dump(refdir, "txt_pos").unwrap();
    let (mt, td) = (58usize, 5120usize);
    let mpt = align128(mt);
    let mut tbuf = vec![0u16; mpt * td];
    for i in 0..mt * td {
        tbuf[i] = half_from_f32(txt.data[i]);
    }
    let txt_b = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(tbuf.as_ptr() as *const u8, tbuf.len() * 2)
    });

    let plan0 = make_plan_heads(hl, wl, 1, mt, false, dit.heads, dit.global_text).unwrap();
    let plan1 = make_plan_heads(hl, wl, 1, mt, true, dit.heads, dit.global_text).unwrap();
    let dump_blocks = [0usize, 1, 9, 10, 31];
    let t2 = std::time::Instant::now();
    let out = match dit.forward(&ops, &plan0, &plan1, &lat_b, &cond_b, &txt_b, 1000.0, &dump_blocks) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("forward failed: {e}");
            std::process::exit(1);
        }
    };
    ops.submit().unwrap();
    eprintln!("[t] forward {:.3}s", t2.elapsed().as_secs_f64());

    for (bi, v, t) in &out.dumps {
        let vg: Vec<f32> = v.iter().map(|&h| half_to_f32(h)).collect();
        let tg: Vec<f32> = t.iter().map(|&h| half_to_f32(h)).collect();
        let vref = read_f32_dump(refdir, &format!("block{bi}_vid")).unwrap();
        let tref = read_f32_dump(refdir, &format!("block{bi}_txt")).unwrap();
        let mv = compare(&vg, &vref.data);
        let mt_ = compare(&tg, &tref.data);
        eprintln!("block{bi} vid: {}", fmt_metrics(&mv));
        eprintln!("block{bi} txt: {}", fmt_metrics(&mt_));
    }
    ops.submit().unwrap();
    let got = out.tokens.as_f16_slice();
    let tref = read_f32_dump(refdir, "transformer_out").unwrap();
    let mut gotf = vec![0f32; l * 16];
    for tok in 0..l {
        for c in 0..16 {
            gotf[c * l + tok] = half_to_f32(got[tok * 16 + c]);
        }
    }
    let m = compare(&gotf, &tref.data);
    eprintln!("transformer_out: {}", fmt_metrics(&m));
}

fn validate_vae_video(refdir: &str) {
    let src = include_str!("../shaders/seedvr2.metal");
    let t0 = std::time::Instant::now();
    let ops = match Ops::new(src) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ops init failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] ops init {:.3}s", t0.elapsed().as_secs_f64());
    let t1 = std::time::Instant::now();
    let mut shards = Shards::open(&["/Users/qitmac001806/models/seedvr2-3b-8bit/vae/0.safetensors".to_string()]).unwrap();
    ops.set_w8(false);
    let vae = match crate::vae_video::VaeVideo::load(&ops, &mut shards, false, false) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("vae video load failed: {e}");
            std::process::exit(1);
        }
    };
    ops.submit().unwrap();
    eprintln!("[t] vae video load {:.3}s", t1.elapsed().as_secs_f64());

    let proc = read_f32_dump(refdir, "proc").unwrap();
    let (c, t, h, w) = (proc.shape[0], proc.shape[1], proc.shape[2], proc.shape[3]);
    assert_eq!(c, 3);
    let mut x = vec![0u16; t * h * w * c];
    for ti in 0..t {
        for y in 0..h {
            for xi in 0..w {
                let tok = (ti * h + y) * w + xi;
                for ci in 0..c {
                    x[tok * c + ci] = half_from_f32(proc.data[(ci * t + ti) * h * w + y * w + xi]);
                }
            }
        }
    }
    let xb = ops.ctx.from_bytes(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) });
    let t2 = std::time::Instant::now();
    let (lat, tl, hl, wl) = match vae.encode_video(&ops, &xb, t, h, w) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("encode_video failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] vae video encode {:.3}s ({tl}x{hl}x{wl})", t2.elapsed().as_secs_f64());
    let ls = lat.as_f16_slice();
    let nlat = 16 * tl * hl * wl;
    let mut gotf = vec![0f32; nlat];
    for ti in 0..tl {
        for y in 0..hl {
            for xi in 0..wl {
                let tok = (ti * hl + y) * wl + xi;
                for ci in 0..16 {
                    gotf[(ci * tl + ti) * hl * wl + y * wl + xi] = half_to_f32(ls[tok * 16 + ci]);
                }
            }
        }
    }
    let enc_ref = read_f32_dump(refdir, "encoded_latent").unwrap();
    let (rtl, rhl, rwl) = (enc_ref.shape[1], enc_ref.shape[2], enc_ref.shape[3]);
    if (tl, hl, wl) == (rtl, rhl, rwl) {
        let sp = hl * wl;
        for ti in 0..tl {
            let mut sum = 0f64; let mut mx = 0f32;
            for ci in 0..16 { for i in 0..sp {
                let g = gotf[(ci * tl + ti) * sp + i];
                let e = enc_ref.data[(ci * tl + ti) * sp + i];
                sum += (g - e).abs() as f64; mx = mx.max((g-e).abs());
            }}
            eprintln!("  enc frame {ti}: mad {:.4e} max {:.3e}", sum / (16*sp) as f64, mx);
        }
    }
    if (tl, hl, wl) != (rtl, rhl, rwl) {
        eprintln!("encoded_latent shape mismatch got {tl}x{hl}x{wl} want {rtl}x{rhl}x{rwl}");
    } else {
        eprintln!("encoded_latent: {}", fmt_metrics(&compare(&gotf, &enc_ref.data)));
    }
    // also bit exact count f16
    let mut exact = 0usize;
    for i in 0..nlat {
        if half_from_f32(enc_ref.data[i]) == half_from_f32(gotf[i]) {
            exact += 1;
        }
    }
    eprintln!("encoded_latent f16-exact {exact}/{nlat}");

    let lat_ref = read_f32_dump(refdir, "latents_step1").unwrap();
    let (dtl, dhl, dwl) = (lat_ref.shape[1], lat_ref.shape[2], lat_ref.shape[3]);
    let mut z = vec![0u16; dtl * dhl * dwl * 16];
    for ti in 0..dtl {
        for y in 0..dhl {
            for xi in 0..dwl {
                let tok = (ti * dhl + y) * dwl + xi;
                for ci in 0..16 {
                    z[tok * 16 + ci] = half_from_f32(lat_ref.data[(ci * dtl + ti) * dhl * dwl + y * dwl + xi]);
                }
            }
        }
    }
    let zb = ops.ctx.from_bytes(unsafe { std::slice::from_raw_parts(z.as_ptr() as *const u8, z.len() * 2) });
    let t3 = std::time::Instant::now();
    let (out, of, oh, ow) = match vae.decode_video(&ops, &zb, dtl, dhl, dwl) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("decode_video failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] vae video decode {:.3}s ({of}x{oh}x{ow})", t3.elapsed().as_secs_f64());
    let ds = out.as_f16_slice();
    let nfr = of;
    let mut gotd = vec![0f32; 3 * nfr * oh * ow];
    for ti in 0..nfr {
        for y in 0..oh {
            for xi in 0..ow {
                let tok = (ti * oh + y) * ow + xi;
                for ci in 0..3 {
                    gotd[(ci * nfr + ti) * oh * ow + y * ow + xi] = half_to_f32(ds[tok * 3 + ci]);
                }
            }
        }
    }
    let dec_ref = read_f32_dump(refdir, "decoded").unwrap();
    let (rf, rh, rw) = (dec_ref.shape[1], dec_ref.shape[2], dec_ref.shape[3]);
    if (of, oh, ow) == (rf, rh, rw) {
        let sp = oh * ow;
        for ti in 0..of {
            let mut sum = 0f64; let mut mx = 0f32;
            for ci in 0..3 { for i in 0..sp {
                let g = gotd[(ci * of + ti) * sp + i];
                let e = dec_ref.data[(ci * of + ti) * sp + i];
                sum += (g - e).abs() as f64; mx = mx.max((g-e).abs());
            }}
            eprintln!("  dec frame {ti}: mad {:.4e} max {:.3e}", sum / (3*sp) as f64, mx);
        }
    }
    if (of, oh, ow) != (rf, rh, rw) {
        eprintln!("decoded shape mismatch got {of}x{oh}x{ow} want {rf}x{rh}x{rw}");
    } else {
        eprintln!("decoded: {}", fmt_metrics(&compare(&gotd, &dec_ref.data)));
    }
}

fn validate_video_ref(refdir: &str) {
    let enc_ref = read_f32_dump(refdir, "encoded_latent").unwrap();
    let (tlc, hlc, wlc) = (enc_ref.shape[1], enc_ref.shape[2], enc_ref.shape[3]);
    let noise_ref = read_f32_dump(refdir, "noise_latents").unwrap();
    let (tl, hl, wl) = (noise_ref.shape[1], noise_ref.shape[2], noise_ref.shape[3]);
    assert_eq!((tlc, hlc, wlc), (tl, hl, wl));
    let lat_ref = read_f32_dump(refdir, "latents_step1").unwrap();
    let tr_ref = read_f32_dump(refdir, "transformer_out").unwrap();
    let eng = match Engine::load_video(&model_hub::default_model_dir(), None) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load video engine failed: {e}");
            std::process::exit(1);
        }
    };
    let sp = hl * wl;
    let frames = tl * sp;
    let n = frames * 16;
    // noise check
    let noise_b = eng.noise_tokens_video_chunk(42, tl, hl, wl, 0, tl);
    let ns = noise_b.as_f16_slice();
    let mut gotn = vec![0f32; n];
    for ti in 0..tl {
        for y in 0..hl {
            for xi in 0..wl {
                let row = (ti * hl + y) * wl + xi;
                for c in 0..16 {
                    gotn[(c * tl + ti) * hl * wl + y * wl + xi] = half_to_f32(ns[row * 16 + c]);
                }
            }
        }
    }
    eprintln!("noise: {}", fmt_metrics(&compare(&gotn, &noise_ref.data)));
    let mut exact = 0usize;
    for i in 0..n {
        if half_from_f32(noise_ref.data[i]) == half_from_f32(gotn[i]) {
            exact += 1;
        }
    }
    eprintln!("noise f16-exact {exact}/{n}");

    // cond tokens from reference encoded latent
    let mut cond = vec![0u16; n];
    for ti in 0..tl {
        for y in 0..hl {
            for xi in 0..wl {
                let row = (ti * hl + y) * wl + xi;
                for c in 0..16 {
                    cond[row * 16 + c] =
                        half_from_f32(enc_ref.data[(c * tl + ti) * hl * wl + y * wl + xi]);
                }
            }
        }
    }
    let cond_b = eng
        .ops
        .ctx
        .from_bytes(unsafe { std::slice::from_raw_parts(cond.as_ptr() as *const u8, cond.len() * 2) });
    let dump_dir = std::env::var("SV_VID_DUMP").ok();
    let t0 = std::time::Instant::now();
    let lat1 = match eng.denoise_video(&cond_b, &noise_b, tl, hl, wl, 1, dump_dir.as_deref()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("denoise_video failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[t] denoise_video {:.3}s", t0.elapsed().as_secs_f64());
    let ls = lat1.as_f16_slice();
    let mut gotl = vec![0f32; n];
    for ti in 0..tl {
        for y in 0..hl {
            for xi in 0..wl {
                let row = (ti * hl + y) * wl + xi;
                for c in 0..16 {
                    gotl[(c * tl + ti) * hl * wl + y * wl + xi] = half_to_f32(ls[row * 16 + c]);
                }
            }
        }
    }
    eprintln!("latents_step1: {}", fmt_metrics(&compare(&gotl, &lat_ref.data)));
    if let Some(dir) = &dump_dir {
        if let Ok(tr) = read_f32_dump(dir, "transformer_out_0") {
            eprintln!("transformer_out: {}", fmt_metrics(&compare(&tr.data, &tr_ref.data)));
        }
    }
}
