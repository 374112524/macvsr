mod ffi;
mod decoder;
mod dec_model;
mod generator;
mod gen_model;
mod image;
mod metal;
mod ops;
mod util;

use ffi::*;
use decoder::Decoder;
use generator::Generator;
use std::collections::VecDeque;
use std::ffi::CString;
use std::io::{BufWriter, Write};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

const WIN_H: usize = 22;
const WIN_W: usize = 40;

#[derive(Clone)]
struct Options {
    input: PathBuf,
    output: PathBuf,
    weights: PathBuf,
    w8: bool,
    window: usize,
    limit: usize,
    seed: u64,
    noise: Option<PathBuf>,
    shader: Option<PathBuf>,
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

fn parse_args() -> Result<Options, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: relayvsr-rust <lrFramesDir> <outDir> <weightsDir> [--gen w8a8|bf16] [--window W] [--limit N] [--seed S] [--noise file] [--shader path]".into());
    }
    let mut o = Options {
        input: args[1].clone().into(), output: args[2].clone().into(), weights: args[3].clone().into(),
        w8: true, window: 16, limit: 0, seed: 42, noise: None, shader: None,
    };
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--gen" => {
                i += 1;
                let v = args.get(i).ok_or("--gen needs a value")?;
                o.w8 = v != "bf16";
            }
            "--window" => { i += 1; o.window = args.get(i).ok_or("--window needs a value")?.parse().map_err(|_| "bad --window")?; }
            "--limit" => { i += 1; o.limit = args.get(i).ok_or("--limit needs a value")?.parse().map_err(|_| "bad --limit")?; }
            "--seed" => { i += 1; o.seed = args.get(i).ok_or("--seed needs a value")?.parse().map_err(|_| "bad --seed")?; }
            "--noise" => { i += 1; o.noise = Some(args.get(i).ok_or("--noise needs a path")?.into()); }
            "--shader" => { i += 1; o.shader = Some(args.get(i).ok_or("--shader needs a path")?.into()); }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }
    if o.window < 2 { return Err("window must be >= 2".into()); }
    Ok(o)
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
        let shader = match &o.shader {
            Some(p) => cpath(p)?,
            None => env_cstring("RVS_SHADER").unwrap_or_else(|| CString::new(env!("RVS_COMPILED_SHADER")).unwrap()),
        };
        let prof = std::env::var_os("RVS_PROF").is_some();
        let t0 = Instant::now();
        let ctx = unsafe { rvs_ctx_new(shader.as_ptr(), err.as_ptr(), ERR_CAP) };
        if ctx.is_null() { return Err(format!("ctx: {}", err.text())); }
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
fn run() -> Result<(), String> {
    let t_main = Instant::now();
    let o = parse_args()?;
    let t_load = Instant::now();
    let frames = load_frames(&o.input, o.limit)?;
    eprintln!("[rvs] frames loaded ({:.2}s)", t_load.elapsed().as_secs_f64());
    let (w, h) = (frames[0].w, frames[0].h);
    let hp = round_up(h, 8); let wp = round_up(w, 8);
    let out_h = h * 4; let out_w = w * 4;
    if !image::ensure_dir(&o.output) {
        return Err(format!("cannot create {}", o.output.display()));
    }
    eprintln!("[rvs] {} frames {}x{} -> {}x{} (window {}, gen {})",
              frames.len(), w, h, out_w, out_h, o.window, if o.w8 { "w8a8" } else { "bf16" });
    let t_weights = Instant::now();
    let mut eng = Engine::new(&o, hp, wp)?;
    eprintln!("[rvs] weights+states {:.1}s", t_weights.elapsed().as_secs_f64());
    let depth = eng.out_depth();
    let raw_path = std::env::var_os("RVS_RAW_OUT").map(PathBuf::from);
    let emitter = Emitter::new(o.output.clone(), depth, raw_path)?;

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
                let t = Instant::now();
                let slot = eng.out_slot();
                emitter.wait_slot(slot);
                emit_block += t.elapsed().as_secs_f64();
                let t = Instant::now();
                eng.fill_lr(&frames[idx], hp, wp);
                eng.dec(h, w)?;
                dec_time += t.elapsed().as_secs_f64();
                if first_window || wi > 0 {
                    let ptr = eng.out_ptr();
                    let committed = eng.commit();
                    debug_assert_eq!(ptr, committed);
                    emitter.push(ptr, slot, frames[idx].name.clone(), out_w, out_h);
                    emitted += 1;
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
            let slot = eng.out_slot();
            emitter.wait_slot(slot);
            let t = Instant::now();
            eng.fill_lr(&frames[idx], hp, wp);
            eng.dec(h, w)?;
            dec_time += t.elapsed().as_secs_f64();
            if first_window || wi > 0 {
                let ptr = eng.out_ptr();
                eng.commit();
                emitter.push(ptr, slot, frames[idx].name.clone(), out_w, out_h);
                emitted += 1;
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

fn main() {
    if let Err(e) = run() {
        eprintln!("relayvsr-rust: {e}");
        std::process::exit(1);
    }
}
