mod ffi;
mod decoder;
mod dec_model;
mod download;
mod generator;
mod gen_model;
mod image;
mod media;
mod metal;
mod ops;
mod util;

#[cfg(test)]
mod tests;

use ffi::*;
use decoder::Decoder;
use generator::Generator;
use std::collections::VecDeque;
use std::ffi::CString;
use std::io::{BufWriter, Write};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

const WIN_H: usize = 22;
const WIN_W: usize = 40;

#[derive(Clone)]
struct Options {
    input: PathBuf,
    output: PathBuf,
    output_given: bool,
    weights: PathBuf,
    w8: bool,
    window: usize,
    limit: usize,
    seed: u64,
    noise: Option<PathBuf>,
    shader: Option<PathBuf>,
    crf: u32,
    scale: u32,
    upmode: String,
    quality: String,
    convrot: bool,
    keep: bool,
    png_io: bool,
    native: bool,
    hq4: bool,
    interp: usize,
}

struct Frame {
    name: String,
    w: usize,
    h: usize,
    rgb: Vec<f32>,
}

struct Rng { state: u64, spare: Option<f64> }
impl Rng {
    fn new(seed: u64) -> Self { Self { state: if seed == 0 { 42 } else { seed }, spare: None } }
    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(2685821657736338717) >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() { return v; }
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        let rad = (-2.0 * u1.ln()).sqrt();
        let spare = rad * (2.0 * std::f64::consts::PI * u2).sin();
        self.spare = Some(spare);
        rad * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn round_up(v: usize, a: usize) -> usize { (v + a - 1) & !(a - 1) }
fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.as_os_str().as_encoded_bytes()).map_err(|_| format!("path contains NUL: {}", p.display()))
}
fn env_cstring(name: &str) -> Option<CString> {
    std::env::var_os(name).and_then(|v| CString::new(v.as_encoded_bytes()).ok())
}

fn random_seed() -> Result<u64, String> {
    use std::io::Read;
    let mut b = [0u8; 8];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(|_| "cannot read /dev/urandom for --seed random".to_string())?;
    Ok(u64::from_le_bytes(b) % 999_999_999 + 1)
}

fn print_usage() {
    println!(
        "usage:\n  relayvsr-mac <in.mp4|framesDir> [out.mp4|outDir] [options]\n  relayvsr-mac --download-weights [--weights DIR] [--scale 4|2] [--download-legacy-bf16]\n  relayvsr-mac --make-w8 DIR\noptions:\n  --gen w8a8|bf16           generator precision (default w8a8)\n  --window N                keyframe window >= 2 (default 16)\n  --quality high|balanced   high: bit-exact default (window 16); balanced: non-bit-exact\n                            window 24 (~-25% time on 480p 24f, ~40 dB PSNR vs high)\n  --weights DIR             weights directory (default: $VSR_MODELS_DIR/RelayVSR, else legacy ./weights or ~/Downloads/RelayVSR/weights)\n  --scale 4|2               output scale for video input (default 4)\n  --no-convrot              disable official ConvRot INT8 activation rotation (default: on)
  --fast                    with --scale 2: decode at half size, engine emits 2x directly\n  --crf N                   libx265 CRF for video output (default 18)\n  --seed S|random           noise seed (default 42)\n  --limit N                 only process first N frames\n  --noise FILE.f32          external generator noise stream\n  --shader PATH             override MSL shader (default: embedded)\n  --png-io                  use PNG frames between engine and ffmpeg (default: raw RGB24)\n  --keep                    keep temporary frame directory\n  --native                  Apple VideoToolbox pipeline (forwards to sibling hq4-mac)\n  --hq4                     with --native: VTFrameProcessor HQ 4x super resolution\n  --interp N                with --native: interpolate N x frames (N=2..16)\n  --download-weights        download official Comfy-Org RelayVSR INT8 ConvRot weights\n                            (x4 or x2 via --scale; ~5.3 GB, HF mirror/ModelScope/HF, SHA-256 verified) and exit\n  --download-no-w8          with --download-weights: legacy mode only, skip w8a8 conversion\n  --download-keep-bf16      with --download-weights: legacy mode only, keep generator_bf16.safetensors\n  --download-legacy-bf16    with --download-weights: use kopper/RelayVSR BF16 (~10 GB) + local W8A8\n                            conversion instead of Comfy-Org INT8 (~5.3 GB)\n  --make-w8 DIR             export generator_w8a8.safetensors and exit\n  -h, --help                print this help"
    );
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

fn models_root() -> PathBuf {
    if let Some(v) = std::env::var_os("VSR_MODELS_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    home_dir().join("VSRStudio/models")
}

fn file_at_least(path: &Path, min: u64) -> bool {
    fs::metadata(path).map(|m| m.len() >= min).unwrap_or(false)
}

fn has_weights(dir: &Path) -> bool {
    file_at_least(&gen_model::default_w8_path(dir), 4_000_000_000)
        || file_at_least(&dir.join("generator_bf16.safetensors"), 9_500_000_000)
}

/// Default weights directory for a given output scale.
///
/// scale == 4 -> the unified x4 model dir (existing behaviour).
/// scale == 2 -> the official x2_lightx2v model dir (true 2x), searched in:
///   $RELAYVSR_WEIGHTS_X2, <models_root>/RelayVSR_x2, <models_root>/RelayVSR/x2,
///   <repo>/downloads/official/weights_x2 (repo root inferred from the exe path).
/// If none is found, the x2 candidate dir is still returned so the caller can
/// surface a clear "weights missing" error instead of silently falling back
/// to x4+downscale.
fn default_weights_dir(scale: u32) -> PathBuf {
    // Infer the repository root from the executable path by walking up ancestors
    // until we find a dir that looks like the project root (contains the vendored
    // x2 weights, a weights dir, or the unified models dir).
    let repo = std::env::current_exe().ok().and_then(|exe| {
        let mut cur = exe.parent()?;
        for _ in 0..10 {
            if cur.join("downloads/official/weights_x2").is_dir()
                || cur.join("weights").is_dir()
                || cur.join("RelayVSR").is_dir()
            {
                return Some(cur.to_path_buf());
            }
            match cur.parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
        None
    });
    let x2_candidates: Vec<PathBuf> = [
        std::env::var_os("RELAYVSR_WEIGHTS_X2").filter(|v| !v.is_empty()).map(PathBuf::from),
        Some(models_root().join("RelayVSR_x2")),
        Some(models_root().join("RelayVSR").join("x2")),
        repo.as_ref().map(|r| r.join("downloads/official/weights_x2")),
    ]
    .into_iter()
    .flatten()
    .collect();
    if scale == 2 {
        for cand in &x2_candidates {
            if has_weights(cand) || cand.is_dir() {
                return cand.clone();
            }
        }
        // Last resort: return the env override if set, else the primary x2 dir.
        return x2_candidates.into_iter().next().unwrap_or_else(|| models_root().join("RelayVSR_x2"));
    }
    // scale == 4 (and any other): existing behaviour.
    if let Some(v) = std::env::var_os("RELAYVSR_WEIGHTS") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let unified = models_root().join("RelayVSR");
    if has_weights(&unified) || unified.is_dir() {
        return unified;
    }
    // Legacy fallbacks for existing installs.
    if let Ok(exe) = std::env::current_exe() {
        let exe_str = exe.to_string_lossy();
        if exe_str.contains(".app/Contents/MacOS/") {
            let legacy = home_dir().join("Downloads/RelayVSR/weights");
            if has_weights(&legacy) {
                return legacy;
            }
        } else if let Some(repo) = repo {
            let cand = repo.join("weights");
            if has_weights(&cand) {
                return cand;
            }
        }
    }
    let cwd_weights = PathBuf::from("weights");
    if has_weights(&cwd_weights) {
        return cwd_weights;
    }
    unified
}

fn parse_args() -> Result<Options, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("usage: relayvsr-mac <in.mp4|framesDir> [out.mp4|outDir] [options] (use --help for details)".into());
    }
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut extra_pos: Option<String> = None;
    let mut weights_arg: Option<PathBuf> = None;
    let mut w8 = true;
    let mut window = 16usize;
    let mut window_given = false;
    let mut quality = String::from("high");
    let mut limit = 0usize;
    let mut seed = 42u64;
    let mut noise: Option<PathBuf> = None;
    let mut shader: Option<PathBuf> = None;
    let mut crf = 18u32;
    let mut scale = 4u32;
    let mut upmode = String::from("native");
    let mut convrot = true;
    let mut keep = false;
    let mut png_io = false;
    let mut native = false;
    let mut hq4 = false;
    let mut interp = 1usize;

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
            "--gen" => {
                let v = next(&mut i, "--gen")?;
                w8 = match v.as_str() {
                    "w8a8" => true,
                    "bf16" => false,
                    other => return Err(format!("bad --gen: {other} (expected w8a8 or bf16)")),
                };
            }
            "--window" => {
                window = next(&mut i, "--window")?.parse().map_err(|_| "bad --window")?;
                window_given = true;
            }
            "--quality" => {
                let v = next(&mut i, "--quality")?;
                quality = match v.as_str() {
                    "high" | "balanced" => v,
                    other => {
                        return Err(format!(
                            "bad --quality: {other} (expected high or balanced)"
                        ))
                    }
                };
            }
            "--download-keep-bf16" => {}
            "--limit" => {
                limit = next(&mut i, "--limit")?.parse().map_err(|_| "bad --limit")?;
            }
            "--seed" => {
                let v = next(&mut i, "--seed")?;
                seed = match v.as_str() {
                    "random" | "rand" | "auto" => {
                        let s = random_seed()?;
                        eprintln!("[relayvsr] random seed: {s}");
                        s
                    }
                    _ => v.parse().map_err(|_| "bad --seed")?,
                };
            }
            "--noise" => noise = Some(next(&mut i, "--noise")?.into()),
            "--shader" => shader = Some(next(&mut i, "--shader")?.into()),
            "--weights" => weights_arg = Some(next(&mut i, "--weights")?.into()),
            "--crf" => crf = next(&mut i, "--crf")?.parse().map_err(|_| "bad --crf")?,
            "--scale" => {
                let v = next(&mut i, "--scale")?;
                scale = match v.as_str() {
                    "4" => 4,
                    "2" => 2,
                    other => return Err(format!("bad --scale: {other} (expected 4 or 2)")),
                };
            }
            "--upmode" => {
                let v = next(&mut i, "--upmode")?;
                upmode = match v.as_str() {
                    "native" | "4x-down" | "down-4x" => v,
                    other => {
                        return Err(format!(
                            "bad --upmode: {other} (expected native, 4x-down or down-4x)"
                        ))
                    }
                };
            }
            "--no-convrot" => convrot = false,
            "--fast" => {
                upmode = String::from("down-4x");
            }
            "--keep" => keep = true,
            "--png-io" => png_io = true,
            "--native" => native = true,
            "--hq4" => hq4 = true,
            "--interp" => {
                interp = next(&mut i, "--interp")?.parse().map_err(|_| "bad --interp")?;
                if !(1..=16).contains(&interp) {
                    return Err("--interp must be between 1 and 16".into());
                }
            }
            other if other.starts_with('-') => return Err(format!("unknown arg: {other}")),
            other => {
                if input.is_none() {
                    input = Some(PathBuf::from(other));
                } else if output.is_none() {
                    output = Some(PathBuf::from(other));
                } else if extra_pos.is_none() {
                    extra_pos = Some(other.to_string());
                } else {
                    return Err(format!("extra arg: {other}"));
                }
            }
        }
        i += 1;
    }
    let input = input.ok_or("missing input path")?;
    if quality == "balanced" && !window_given {
        window = 24;
    }
    if window < 2 {
        return Err("window must be >= 2".into());
    }
    if !input.exists() {
        return Err(format!("input not found: {}", input.display()));
    }
    let input_is_dir = input.is_dir();
    if let Some(extra) = &extra_pos {
        if input_is_dir && weights_arg.is_none() {
            weights_arg = Some(PathBuf::from(extra));
        } else {
            return Err(format!("extra arg: {extra}"));
        }
    }
    if input_is_dir && output.is_none() {
        return Err("output directory required for frame-directory input".into());
    }
    if native {
        if input_is_dir {
            return Err("--native requires a video file input".into());
        }
        if !hq4 && interp < 2 {
            return Err("--native needs --hq4 and/or --interp N (N>=2)".into());
        }
    } else if hq4 || interp > 1 {
        return Err("--hq4 / --interp require --native".into());
    }
    // Pick the weights directory. upmode == "native" uses the model matching
    // --scale (x2 for --scale 2 -> true 2x; x4 for --scale 4). 4x-down and
    // down-4x both drive the x4 generator internally.
    let weights = if upmode == "native" {
        weights_arg.unwrap_or_else(|| default_weights_dir(scale))
    } else {
        // 4x-down / down-4x both drive the x4 generator internally.
        weights_arg.unwrap_or_else(|| default_weights_dir(4))
    };
    if !native {
        let have_w8 = file_at_least(&gen_model::default_w8_path(&weights), 4_000_000_000);
        let have_bf16 = file_at_least(&weights.join("generator_bf16.safetensors"), 9_500_000_000);
        if w8 {
            if !have_w8 && !have_bf16 {
                return Err(format!(
                    "weights missing or truncated in {} (need generator_w8a8.safetensors / generator_*convrot*.safetensors or generator_bf16.safetensors)",
                    weights.display()
                ));
            }
        } else if !have_bf16 {
            return Err(format!(
                "weights missing or truncated in {} (generator_bf16.safetensors required for --gen bf16; re-run --download-weights --download-keep-bf16 if it was cleaned up)",
                weights.display()
            ));
        }
    }
    let output_given = output.is_some();
    Ok(Options {
        input,
        output: output.unwrap_or_default(),
        output_given,
        weights,
        w8,
        window,
        limit,
        seed,
        noise,
        shader,
        crf,
        scale,
        upmode,
        quality,
        convrot,
        keep,
        png_io,
        native,
        hq4,
        interp,
    })
}

fn load_frames(dir: &Path, limit: usize) -> Result<Vec<Frame>, String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".png") || n.ends_with(".jpg"))
        .collect();
    names.sort();
    if names.is_empty() { return Err(format!("no frames in {}", dir.display())); }
    if limit > 0 { names.truncate(limit); }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(8);
    let chunk = names.len().div_ceil(threads);
    let chunks: Vec<Vec<String>> = names.chunks(chunk.max(1)).map(|c| c.to_vec()).collect();
    let mut loaded = thread::scope(|scope| {
        let handles: Vec<_> = chunks.into_iter().map(|part| scope.spawn(move || {
            part.into_iter().map(|name| {
                let path = dir.join(&name);
                let (w, h, rgb) = image::load_image(&path)?;
                Ok(Frame { name, w, h, rgb })
            }).collect::<Result<Vec<_>, String>>()
        })).collect();
        handles.into_iter().map(|h| h.join().map_err(|_| "frame loader panicked".to_string())?).collect::<Result<Vec<_>, _>>()
    })?;
    let mut frames = Vec::new();
    for part in loaded.drain(..) { frames.extend(part); }
    let (w, h) = (frames[0].w, frames[0].h);
    if frames.iter().any(|f| f.w != w || f.h != h) { return Err("frame sizes differ".into()); }
    Ok(frames)
}

fn fill_lr_native(dst: &mut [f32], frame: &Frame, hp: usize, wp: usize) {
    let h = frame.h; let w = frame.w;
    for y in 0..hp {
        let sy = y.min(h - 1);
        let src_row = &frame.rgb[sy * w * 3..(sy + 1) * w * 3];
        let dst_row = &mut dst[y * wp * 3..(y + 1) * wp * 3];
        // Division (not reciprocal multiplication) preserves C's exact f32 results.
        for (d, s) in dst_row[..w * 3].iter_mut().zip(src_row) {
            *d = *s / 127.5f32 - 1.0;
        }
        let last = [
            src_row[(w - 1) * 3] / 127.5f32 - 1.0,
            src_row[(w - 1) * 3 + 1] / 127.5f32 - 1.0,
            src_row[(w - 1) * 3 + 2] / 127.5f32 - 1.0,
        ];
        for x in w..wp {
            dst_row[x * 3..x * 3 + 3].copy_from_slice(&last);
        }
    }
}

struct Engine {
    ctx: *mut RvsCtx,
    gw: *mut GenWeights,
    dw: *mut DecWeights,
    gs: *mut GenState,
    ds: *mut DecState,
    noise_floats: usize,
    decoder: Decoder,
    generator: Generator,
}
fn buf_ptr_f32(b: rvs_buf) -> *mut f32 {
    (b.cpu as *mut u8).wrapping_add(b.offset) as *mut f32
}
impl Engine {
    fn new(o: &Options, hp: usize, wp: usize) -> Result<Self, String> {
        let mut err = ErrorBuf::new();
        let shader = shader_arg(o)?;
    let prof = std::env::var_os("RVS_PROF").is_some();
    let t0 = Instant::now();
    let ctx = unsafe { rvs_ctx_new(shader.as_ptr(), err.as_ptr(), ERR_CAP) };
    if ctx.is_null() { return Err(format!("ctx: {}", err.text())); }
    // Select the generator scale the engine runs at. upmode == "native" uses
    // the model matching --scale (x2 for --scale 2 -> true 2x); 4x-down and
    // down-4x both drive the x4 generator internally (RVS_SCALE=4).
    let gs: String = if o.upmode == "native" {
        o.scale.to_string()
    } else {
        "4".to_string()
    };
    unsafe { std::env::set_var("RVS_SCALE", &gs); }
    // ConvRot: auto-enabled for pre-rotated weights (gen_model::load sets
    // RVS_CONVROT=1 when the w8 file name carries "convrot"). CLI --no-convrot
    // forces it off via RVS_NO_CONVROT=1; leave RVS_NO_CONVROT untouched
    // otherwise so an explicit user env var is respected.
    if !o.convrot {
        unsafe { std::env::set_var("RVS_NO_CONVROT", "1"); }
    }
        let t_ctx = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let gw = Box::into_raw(Box::new(GenWeights::default()));
        if let Err(e) = unsafe { gen_model::load(ctx, gw, &o.weights, o.w8) } {
            unsafe { gen_model::free(ctx, gw); rvs_ctx_free(ctx); }
            return Err(format!("gen load: {e}"));
        }
        let t_gen = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let dw = Box::into_raw(Box::new(DecWeights::default()));
        if let Err(e) = unsafe { dec_model::load(ctx, dw, &o.weights) } {
            unsafe { gen_model::free(ctx, gw); dec_model::free(ctx, dw); rvs_ctx_free(ctx); }
            return Err(format!("dec load: {e}"));
        }
        let t_dec = t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        let gs = match unsafe { gen_model::state_new(ctx, gw, hp as i32, wp as i32) } {
            Ok(p) => p,
            Err(e) => {
                unsafe { gen_model::free(ctx, gw); dec_model::free(ctx, dw); rvs_ctx_free(ctx); }
                return Err(format!("gen state: {e}"));
            }
        };
        let ds = match unsafe { dec_model::state_new(ctx, dw, hp as i32, wp as i32) } {
            Ok(p) => p,
            Err(e) => {
                unsafe { gen_model::state_free(ctx, gw, gs); gen_model::free(ctx, gw); dec_model::free(ctx, dw); rvs_ctx_free(ctx); }
                return Err(format!("dec state: {e}"));
            }
        };
        let t_states = t3.elapsed().as_secs_f64();
        if prof {
            eprintln!("[rvs] ctx {t_ctx:.2}s gen {t_gen:.2}s dec {t_dec:.2}s states {t_states:.2}s");
        }
        let noise_floats = unsafe { gen_model::noise_floats(gs) };
        let generator = Generator::new(ctx, gw, gs);
        let decoder = Decoder::new(ctx, dw, ds);
        Ok(Self { ctx, gw, dw, gs, ds, noise_floats, decoder, generator })
    }
    fn fill_lr(&mut self, frame: &Frame, hp: usize, wp: usize) {
        let p = unsafe { gen_model::lr_ptr(self.gs) };
        let dst = unsafe { std::slice::from_raw_parts_mut(p, hp * wp * 3) };
        fill_lr_native(dst, frame, hp, wp);
    }
    fn fill_noise(&mut self, rng: &mut Rng, file: Option<&[f32]>, off: &mut usize) -> Result<(), String> {
        let p = unsafe { gen_model::noise_ptr(self.gs) };
        let dst = unsafe { std::slice::from_raw_parts_mut(p, self.noise_floats) };
        if let Some(data) = file {
            if *off + self.noise_floats > data.len() { return Err("noise file too short".into()); }
            dst.copy_from_slice(&data[*off..*off + self.noise_floats]);
            *off += self.noise_floats;
        } else {
            for v in dst.iter_mut() { *v = rng.normal() as f32; }
        }
        Ok(())
    }
    fn run_gen(&mut self) -> Result<(), String> {
        self.generator.run()
    }
    fn condition(&mut self, slot: i32) -> Result<(), String> {
        let z = unsafe { (*self.gs).z };
        self.decoder.prepare_condition(slot, z)
    }
    fn begin(&mut self, start: i32, end: i32) -> Result<(), String> {
        self.decoder.begin_stream(start, end)
    }
    fn dec(&mut self, h: usize, w: usize) -> Result<(), String> {
        let lr = unsafe { (*self.gs).lr_native };
        let out = unsafe { dec_model::state_out(self.ds) };
        self.decoder.step(h, w, lr, out)
    }
    fn dec_warmup(&mut self, h: usize, w: usize) -> Result<(), String> {
        let lr = unsafe { (*self.gs).lr_native };
        let out = unsafe { dec_model::state_out(self.ds) };
        self.decoder.warmup(h, w, lr, out)
    }
    fn reuse_warmup_kv(&mut self) {
        unsafe { (*self.ds).frame = 1; (*self.ds).has_prev = 1; }
    }
    fn out_ptr(&mut self) -> *mut f32 {
        buf_ptr_f32(unsafe { dec_model::state_out(self.ds) })
    }
    fn commit(&mut self) -> *mut f32 {
        buf_ptr_f32(unsafe { dec_model::state_commit_out(self.ds) })
    }
    fn out_depth(&self) -> usize { unsafe { dec_model::state_out_depth(self.ds) as usize } }
    fn out_slot(&self) -> usize { unsafe { (*self.ds).out_slot as usize } }
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            dec_model::state_free(self.ctx, self.ds);
            gen_model::state_free(self.ctx, self.gw, self.gs);
            gen_model::free(self.ctx, self.gw);
            dec_model::free(self.ctx, self.dw);
            rvs_ctx_free(self.ctx);
        }
    }
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
struct Job { ptr: SendPtr, slot: usize, name: String, w: usize, h: usize }
struct EmitInner {
    queue: VecDeque<Job>,
    inflight: Vec<bool>,
    closed: bool,
    failed: usize,
}
struct Emitter {
    inner: Arc<(Mutex<EmitInner>, Condvar)>,
    workers: Vec<thread::JoinHandle<()>>,
    raw_file: Arc<Mutex<Option<BufWriter<fs::File>>>>,
}
impl Emitter {
    fn new(dir: PathBuf, depth: usize, raw_path: Option<PathBuf>) -> Result<Self, String> {
        let raw_file = match &raw_path {
            Some(p) => Some(BufWriter::new(fs::File::create(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?)),
            None => None,
        };
        let raw_file = Arc::new(Mutex::new(raw_file));
        let n = if raw_path.is_some() { 1 } else { depth.clamp(1, 4) };
        let inner = Arc::new((Mutex::new(EmitInner {
            queue: VecDeque::new(), inflight: vec![false; depth],
            closed: false, failed: 0,
        }), Condvar::new()));
        let mut workers = Vec::new();
        for _ in 0..n {
            let it = inner.clone();
            let out = dir.clone();
            let raw_file = raw_file.clone();
            let is_raw = raw_path.is_some();
            workers.push(thread::spawn(move || {
                let (mu, cv) = &*it;
                loop {
                    let job = {
                        let mut g = mu.lock().unwrap();
                        loop {
                            if let Some(j) = g.queue.pop_front() { break Some(j); }
                            if g.closed { break None; }
                            g = cv.wait(g).unwrap();
                        }
                    };
                    let Some(job) = job else { break };
                    let ok = if is_raw {
                        let n = job.w * job.h * 3;
                        let rgb = unsafe { std::slice::from_raw_parts(job.ptr.0, n) };
                        let mut bytes = Vec::with_capacity(n);
                        for &v in rgb {
                            let q = ((v + 1.0) * 127.5 + 0.5) as i32;
                            bytes.push(q.clamp(0, 255) as u8);
                        }
                        let mut guard = raw_file.lock().unwrap();
                        guard.as_mut().unwrap().write_all(&bytes).is_ok()
                    } else {
                        let path = out.join(&job.name);
                        let len = job.w * job.h * 3;
                        let rgb = unsafe { std::slice::from_raw_parts(job.ptr.0, len) };
                        image::save_png(&path, rgb, job.w, job.h)
                    };
                    let (mu, cv) = &*it;
                    let mut g = mu.lock().unwrap();
                    if !ok { g.failed += 1; }
                    g.inflight[job.slot] = false;
                    cv.notify_all();
                }
            }));
        }
        Ok(Self { inner, workers, raw_file })
    }
    fn wait_slot(&self, slot: usize) {
        let (mu, cv) = &*self.inner;
        let mut g = mu.lock().unwrap();
        while g.inflight[slot] { g = cv.wait(g).unwrap(); }
    }
    fn push(&self, ptr: *mut f32, slot: usize, name: String, w: usize, h: usize) {
        let (mu, cv) = &*self.inner;
        let mut g = mu.lock().unwrap();
        g.inflight[slot] = true;
        g.queue.push_back(Job { ptr: SendPtr(ptr), slot, name, w, h });
        cv.notify_one();
    }
    fn finish(mut self) -> Result<(), String> {
        {
            let (mu, cv) = &*self.inner;
            let mut g = mu.lock().unwrap();
            g.closed = true;
            cv.notify_all();
        }
        for w in self.workers.drain(..) { w.join().map_err(|_| "output worker panicked")?; }
        if let Some(mut f) = self.raw_file.lock().unwrap().take() {
            f.flush().map_err(|e| format!("flush raw output: {e}"))?;
        }
        let failed = self.inner.0.lock().unwrap().failed;
        if failed != 0 { return Err(format!("emit failed for {failed} frame(s)")); }
        Ok(())
    }
}
fn shader_arg(o: &Options) -> Result<CString, String> {
    match &o.shader {
        Some(p) => cpath(p),
        None => Ok(env_cstring("RVS_SHADER")
            .unwrap_or_else(|| CString::new("@embedded@").unwrap())),
    }
}

fn run_frames(
    o: &Options,
    frames_dir: &Path,
    output_dir: &Path,
    raw_override: Option<&Path>,
) -> Result<(), String> {
    let t_main = Instant::now();
    let t_load = Instant::now();
    let frames = load_frames(frames_dir, o.limit)?;
    eprintln!("[rvs] frames loaded ({:.2}s)", t_load.elapsed().as_secs_f64());
    let (w, h) = (frames[0].w, frames[0].h);
    let hp = round_up(h, 8); let wp = round_up(w, 8);
    // Engine::new sets RVS_SCALE from these same options; compute the output
    // size from options here (reading RVS_SCALE before Engine::new would miss
    // --scale 2 / --upmode and fall back to 4x).
    let rscale = if o.upmode == "native" { o.scale as usize } else { 4 };
    let out_h = h * rscale; let out_w = w * rscale;
    if !image::ensure_dir(output_dir) {
        return Err(format!("cannot create {}", output_dir.display()));
    }
    eprintln!("[rvs] {} frames {}x{} -> {}x{} (window {}, gen {}, quality {})",
              frames.len(), w, h, out_w, out_h, o.window, if o.w8 { "w8a8" } else { "bf16" }, o.quality);
    let t_weights = Instant::now();
    let mut eng = Engine::new(o, hp, wp)?;
    eprintln!("[rvs] weights+states {:.1}s", t_weights.elapsed().as_secs_f64());
    let depth = eng.out_depth();
    let raw_path = raw_override
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("RVS_RAW_OUT").map(PathBuf::from));
    let emitter = Emitter::new(output_dir.to_path_buf(), depth, raw_path)?;

    let noise_data = match &o.noise {
        Some(p) => {
            let bytes = fs::read(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
            if bytes.len() % 4 != 0 { return Err("noise file size is not a multiple of 4".into()); }
            Some(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>())
        }
        None => None,
    };
    let mut noise_off = 0usize;
    let mut rng = Rng::new(o.seed);
    let mut gen_time = 0.0; let mut cond_time = 0.0; let mut dec_time = 0.0;
    let mut emit_block = 0.0; let mut keyframes = 0; let mut emitted = 0;
    let mut start_slot = -1; let mut first_window = true;
    let mut window = Vec::<usize>::with_capacity(o.window + 1);

    let mut generate_keyframe = |fi: usize, slot: i32, eng: &mut Engine| -> Result<(), String> {
        eng.fill_lr(&frames[fi], hp, wp);
        eng.fill_noise(&mut rng, noise_data.as_deref(), &mut noise_off)?;
        let t = Instant::now();
        eng.run_gen()?;
        gen_time += t.elapsed().as_secs_f64();
        keyframes += 1;
        let t = Instant::now();
        eng.condition(slot)?;
        cond_time += t.elapsed().as_secs_f64();
        Ok(())
    };

    let reuse_warmup_kv = std::env::var("RVS_DEC_REUSE_WARMUP_KV").ok().as_deref() == Some("1");
    for fi in 0..frames.len() {
        if start_slot < 0 {
            generate_keyframe(fi, 0, &mut eng)?;
            start_slot = 0;
            window.clear(); window.push(fi);
            continue;
        }
        window.push(fi);
        let full = window.len() == o.window;
        let last = fi + 1 == frames.len();
        if full || last {
            let end_slot = 1 - start_slot;
            if window.len() > 1 { generate_keyframe(window[window.len() - 1], end_slot, &mut eng)?; }
            eng.begin(start_slot, end_slot)?;
            for (wi, &idx) in window.iter().enumerate() {
                let emit_frame = first_window || wi > 0;
                let slot = if emit_frame {
                    let t = Instant::now();
                    let slot = eng.out_slot();
                    emitter.wait_slot(slot);
                    emit_block += t.elapsed().as_secs_f64();
                    slot
                } else { 0 };
                let t = Instant::now();
                eng.fill_lr(&frames[idx], hp, wp);
                if emit_frame {
                    eng.dec(h, w)?;
                } else if reuse_warmup_kv {
                    eng.reuse_warmup_kv();
                } else {
                    eng.dec_warmup(h, w)?;
                }
                dec_time += t.elapsed().as_secs_f64();
                if emit_frame {
                    let ptr = eng.out_ptr();
                    let committed = eng.commit();
                    debug_assert_eq!(ptr, committed);
                    emitter.push(ptr, slot, frames[idx].name.clone(), out_w, out_h);
                    emitted += 1;
                    eprintln!("[rvs] progress {emitted}/{}", frames.len());
                }
            }
            first_window = false;
            let last_idx = *window.last().unwrap();
            window.clear(); window.push(last_idx);
            start_slot = end_slot;
        }
    }
    if start_slot >= 0 && (first_window || window.len() != 1) {
        let end_slot = if window.len() > 1 { 1 - start_slot } else { start_slot };
        eng.begin(start_slot, end_slot)?;
        for (wi, &idx) in window.iter().enumerate() {
            let emit_frame = first_window || wi > 0;
            let slot = if emit_frame {
                let slot = eng.out_slot();
                emitter.wait_slot(slot);
                slot
            } else { 0 };
            let t = Instant::now();
            eng.fill_lr(&frames[idx], hp, wp);
            if emit_frame {
                eng.dec(h, w)?;
            } else if reuse_warmup_kv {
                eng.reuse_warmup_kv();
            } else {
                eng.dec_warmup(h, w)?;
            }
            dec_time += t.elapsed().as_secs_f64();
            if emit_frame {
                let ptr = eng.out_ptr();
                eng.commit();
                emitter.push(ptr, slot, frames[idx].name.clone(), out_w, out_h);
                emitted += 1;
                eprintln!("[rvs] progress {emitted}/{}", frames.len());
            }
        }
    }
    emitter.finish()?;
    eprintln!("[rvs] gen {:.2}s ({} kf) cond {:.2}s dec {:.2}s, emitted {} frames",
              gen_time, keyframes, cond_time, dec_time, emitted);
    eprintln!("[rvs] emit blocked {:.2}s | main total {:.2}s", emit_block, t_main.elapsed().as_secs_f64());
    eprintln!("[rvs] rust scheduling: window local {}x{}", WIN_H, WIN_W);
    Ok(())
}

/// `--native/--hq4/--interp` used to duplicate hq4-mac inside this binary.
/// Forward to the sibling hq4-mac so there is a single Apple VideoToolbox
/// implementation while keeping the old relayvsr-mac invocation working.
fn forward_hq4(o: &Options) -> Result<(), String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("cannot locate current executable: {e}"))?;
    let dir = exe
        .parent()
        .ok_or("cannot locate executable directory")?;
    let hq4 = dir.join("hq4-mac");
    if !hq4.is_file() {
        return Err(format!(
            "--native forwards to hq4-mac, but {} was not found; build/install hq4-mac or run hq4-mac directly",
            hq4.display()
        ));
    }
    let mut args: Vec<String> = Vec::new();
    args.push(o.input.to_string_lossy().into_owned());
    if o.output_given {
        args.push(o.output.to_string_lossy().into_owned());
    }
    args.push(if o.hq4 { "--hq4".into() } else { "--no-hq4".into() });
    if o.interp > 1 {
        args.push("--interp".into());
        args.push(o.interp.to_string());
    }
    args.push("--crf".into());
    args.push(o.crf.to_string());
    if o.limit > 0 {
        args.push("--limit".into());
        args.push(o.limit.to_string());
    }
    eprintln!(
        "[relayvsr] --native forwarding to {} {}",
        hq4.display(),
        args.join(" ")
    );
    let status = Command::new(&hq4)
        .args(&args)
        .status()
        .map_err(|e| format!("cannot run {}: {e}", hq4.display()))?;
    if !status.success() {
        return Err(format!(
            "hq4-mac failed (exit {})",
            status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string())
        ));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.iter().any(|a| a == "--download-weights") {
        let mut dir: Option<PathBuf> = None;
        let mut scale = 4u32;
        let mut convert_w8 = true;
        let mut keep_bf16 = false;
        let mut legacy_bf16 = false;
        let mut i = 1usize;
        while i < argv.len() {
            match argv[i].as_str() {
                "--weights" => {
                    i += 1;
                    dir = Some(PathBuf::from(
                        argv.get(i)
                            .ok_or("--weights needs a directory")?,
                    ));
                }
                "--scale" => {
                    i += 1;
                    let v = argv.get(i).ok_or("--scale needs 4 or 2")?;
                    scale = match v.as_str() {
                        "4" => 4,
                        "2" => 2,
                        _ => return Err("--scale must be 4 or 2".into()),
                    };
                }
                "--download-no-w8" => convert_w8 = false,
                "--download-keep-bf16" => keep_bf16 = true,
                "--download-legacy-bf16" => legacy_bf16 = true,
                _ => {}
            }
            i += 1;
        }
        let dir = dir.unwrap_or_else(|| default_weights_dir(scale));
        return download::download_relay_weights(&dir, scale, legacy_bf16, convert_w8, keep_bf16);
    }
    if argv.len() >= 3 && argv[1] == "--make-w8" {
        let wdir = PathBuf::from(&argv[2]);
        let shader = env_cstring("RVS_SHADER")
            .unwrap_or_else(|| CString::new("@embedded@").unwrap());
        let mut err = ErrorBuf::new();
        let ctx = unsafe { rvs_ctx_new(shader.as_ptr(), err.as_ptr(), ERR_CAP) };
        if ctx.is_null() { return Err(format!("ctx: {}", err.text())); }
        unsafe { std::env::set_var("RVS_WRITE_W8", "1"); }
        let gw = Box::into_raw(Box::new(GenWeights::default()));
        let res = unsafe { gen_model::load(ctx, gw, &wdir, true) };
        unsafe {
            gen_model::free(ctx, gw);
            rvs_ctx_free(ctx);
        }
        res?;
        eprintln!("[rvs] int8-only generator weights ready");
        return Ok(());
    }
    let o = parse_args()?;
    if o.native {
        return forward_hq4(&o);
    }
    if o.input.is_dir() {
        if !o.output_given {
            return Err("output directory required for frame-directory input".into());
        }
        return run_frames(&o, &o.input, &o.output, None);
    }
    let req = media::VideoRequest {
        input: o.input.clone(),
        output: if o.output_given { Some(o.output.clone()) } else { None },
        gen_label: if o.w8 { "w8a8" } else { "bf16" },
        window: o.window,
        scale: o.scale,
        upmode: o.upmode.clone(),
        limit: o.limit,
        crf: o.crf,
        png_io: o.png_io,
        keep: o.keep,
    };
    media::run_video(&req, |lr, sr, raw| run_frames(&o, lr, sr, raw))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("relayvsr-mac: {e}");
        std::process::exit(1);
    }
}
