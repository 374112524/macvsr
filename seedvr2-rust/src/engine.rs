//! End-to-end SeedVR2 image upscale engine.

use crate::color;
use crate::image::{self, Preprocessed};
use crate::metal::Buf;
use crate::model::{make_plan_heads, Dit};
use crate::ops::{align128, half_from_f32, half_to_f32, Ops, Shards};
use crate::rng;
use crate::tile::{axis_weights, cos_ramp, latent_tile_ranges, short_side_strip_ranges};
use crate::vae::Vae;
use crate::vae_video::VaeVideo;
use std::time::Instant;

const TXT_LEN: usize = 58;
const TXT_DIM: usize = 5120;
const EMBEDDED_POS_EMB: &[u8] = include_bytes!("../assets/pos_emb.safetensors");

pub enum VaeModel {
    Image(Vae),
    Video(VaeVideo),
}

fn discover_shards(dir: &str) -> Result<Vec<String>, String> {
    let d = std::path::Path::new(dir);
    let idx = d.join("model.safetensors.index.json");
    if idx.exists() {
        let txt = std::fs::read_to_string(&idx).map_err(|e| format!("read {}: {e}", idx.display()))?;
        let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", idx.display()))?;
        let map = v["weight_map"].as_object().ok_or_else(|| format!("{}: missing weight_map", idx.display()))?;
        let mut names: Vec<String> = map
            .values()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect();
        names.sort();
        names.dedup();
        if !names.is_empty() {
            return Ok(names.into_iter().map(|n| d.join(n).to_string_lossy().into_owned()).collect());
        }
    }
    let single = d.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single.to_string_lossy().into_owned()]);
    }
    let mut files: Vec<String> = std::fs::read_dir(d)
        .map_err(|e| format!("read dir {}: {e}", d.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    files.sort_by(|a, b| {
        let na = std::path::Path::new(a).file_name().and_then(|s| s.to_str()).unwrap_or("");
        let nb = std::path::Path::new(b).file_name().and_then(|s| s.to_str()).unwrap_or("");
        na.cmp(nb)
    });
    if files.is_empty() {
        return Err(format!("no safetensors shards in {}", d.display()));
    }
    Ok(files)
}

struct WeightFiles {
    st: Vec<String>,
    pth: Vec<String>,
}

impl WeightFiles {
    fn into_shards(self) -> Result<Shards, String> {
        Shards::open_raw_files(&self.st, &self.pth)
    }
}

fn list_root_files(model_dir: &str, ext: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(model_dir)
        .into_iter()
        .flat_map(|rd| rd.filter_map(|e| e.ok()))
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some(ext))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn find_dit_files(model_dir: &str, sharp_hint: bool) -> Result<WeightFiles, String> {
    let sub = format!("{model_dir}/transformer");
    if let Ok(st) = discover_shards(&sub) {
        return Ok(WeightFiles { st, pth: Vec::new() });
    }
    if std::path::Path::new(&format!("{model_dir}/transformer.safetensors")).exists() {
        return Ok(WeightFiles { st: vec![format!("{model_dir}/transformer.safetensors")], pth: Vec::new() });
    }
    let pths = list_root_files(model_dir, "pth");
    let has = |name: &str| pths.iter().any(|p| p.ends_with(&format!("/{name}")));
    let dit_named = if sharp_hint && has("seedvr2_ema_7b_sharp.pth") {
        Some("seedvr2_ema_7b_sharp.pth")
    } else if has("seedvr2_ema_7b_sharp.pth") && !has("seedvr2_ema_7b.pth") && !has("seedvr2_ema_3b.pth") {
        Some("seedvr2_ema_7b_sharp.pth")
    } else if has("seedvr2_ema_7b.pth") {
        Some("seedvr2_ema_7b.pth")
    } else if has("seedvr2_ema_3b.pth") {
        Some("seedvr2_ema_3b.pth")
    } else if has("seedvr2_ema_7b_sharp.pth") {
        Some("seedvr2_ema_7b_sharp.pth")
    } else {
        None
    };
    if let Some(n) = dit_named {
        return Ok(WeightFiles { st: Vec::new(), pth: vec![format!("{model_dir}/{n}")] });
    }
    let other_pth: Vec<String> = pths
        .into_iter()
        .filter(|p| {
            let f = std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            !f.contains("vae") && !f.contains("pos_emb")
        })
        .collect();
    if !other_pth.is_empty() {
        return Ok(WeightFiles { st: Vec::new(), pth: other_pth });
    }
    let sts = list_root_files(model_dir, "safetensors");
    let pick_st = if sharp_hint || model_dir.to_lowercase().contains("7b") {
        sts.iter().find(|p| p.ends_with("seedvr2_ema_7b_fp16.safetensors")).or_else(|| {
            sts.iter().find(|p| {
                let f = std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
                !f.contains("vae") && !f.contains("pos_emb")
            })
        })
    } else {
        sts.iter().find(|p| p.ends_with("seedvr2_ema_3b_fp16.safetensors")).or_else(|| {
            sts.iter().find(|p| {
                let f = std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
                !f.contains("vae") && !f.contains("pos_emb")
            })
        })
    };
    if let Some(p) = pick_st {
        return Ok(WeightFiles { st: vec![p.clone()], pth: Vec::new() });
    }
    Err(format!("no transformer weights found in {model_dir}"))
}

fn find_vae_files(model_dir: &str) -> Result<WeightFiles, String> {
    if let Ok(st) = discover_shards(&format!("{model_dir}/vae")) {
        if std::path::Path::new(&format!("{model_dir}/vae")).is_dir() {
            return Ok(WeightFiles { st, pth: Vec::new() });
        }
    }
    if std::path::Path::new(&format!("{model_dir}/vae.safetensors")).exists() {
        return Ok(WeightFiles { st: vec![format!("{model_dir}/vae.safetensors")], pth: Vec::new() });
    }
    let pths = list_root_files(model_dir, "pth");
    if let Some(p) = pths.iter().find(|p| p.ends_with("/ema_vae.pth")).or_else(|| pths.iter().find(|p| {
        std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase().contains("vae")
    })) {
        return Ok(WeightFiles { st: Vec::new(), pth: vec![p.clone()] });
    }
    let sts = list_root_files(model_dir, "safetensors");
    if let Some(p) = sts.iter().find(|p| p.ends_with("/ema_vae_fp16.safetensors")).or_else(|| sts.iter().find(|p| {
        std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase().contains("vae")
    })) {
        return Ok(WeightFiles { st: vec![p.clone()], pth: Vec::new() });
    }
    Err(format!("no VAE weights found in {model_dir}"))
}

pub struct Engine {
    pub dit: Dit,
    pub vae: VaeModel,
    txt_b: Buf,
    // Must drop after every Buf that references ctx (Buf::drop touches MetalCtx).
    pub ops: Ops,
    pub quant_bits: u32,
    pub t_ops: f64,
    pub t_dit_load: f64,
    pub t_vae_load: f64,
}

pub fn resolve_quant_bits(stored: Option<u32>, requested: Option<u32>) -> (Option<u32>, Option<String>) {
    match (stored, requested) {
        (None, None) => (None, None),
        (None, req) => (req, None),
        (Some(s), None) => (Some(s), None),
        (Some(s), Some(r)) => (
            Some(s),
            if s != r {
                Some(format!("Model is pre-quantized at {s}-bit. Ignoring -q {r} flag."))
            } else {
                None
            },
        ),
    }
}

fn parse_pos_emb<'a>(bytes: &'a [u8], label: &str) -> Result<&'a [u8], String> {
    if bytes.len() < 16 {
        return Err(format!("{label}: file too small"));
    }
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if 8 + hlen > bytes.len() {
        return Err(format!("{label}: bad header length"));
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hlen])
        .map_err(|e| format!("{label}: bad header json: {e}"))?;
    let e = header
        .get("embedding")
        .ok_or_else(|| format!("{label}: missing 'embedding' tensor"))?;
    let dtype = e["dtype"].as_str().unwrap_or("");
    if dtype != "F16" {
        return Err(format!("{label}: embedding dtype {dtype}, expected F16"));
    }
    let shape: Vec<usize> = e["shape"]
        .as_array()
        .ok_or_else(|| format!("{label}: badge shape"))?
        .iter()
        .map(|x| x.as_u64().unwrap_or(0) as usize)
        .collect();
    if shape != vec![TXT_LEN, TXT_DIM] {
        return Err(format!("{label}: embedding shape {shape:?}, expected [{TXT_LEN}, {TXT_DIM}]"));
    }
    let offs = e["data_offsets"]
        .as_array()
        .ok_or_else(|| format!("{label}: bad offsets"))?;
    let start = 8 + hlen + offs[0].as_u64().unwrap_or(0) as usize;
    let end = 8 + hlen + offs[1].as_u64().unwrap_or(0) as usize;
    if end > bytes.len() || end - start != TXT_LEN * TXT_DIM * 2 {
        return Err(format!("{label}: bad embedding byte range"));
    }
    Ok(&bytes[start..end])
}

impl Engine {
    pub fn load(model_dir: &str, txt_path: Option<&str>) -> Result<Engine, String> {
        Self::load_mode(model_dir, txt_path, false)
    }

    pub fn load_video(model_dir: &str, txt_path: Option<&str>) -> Result<Engine, String> {
        Self::load_mode(model_dir, txt_path, true)
    }

    pub fn load_mode(model_dir: &str, txt_path: Option<&str>, video: bool) -> Result<Engine, String> {
        let sharp_hint = model_dir.contains("7b-sharp") || model_dir.contains("7b_sharp");
        Self::load_mode_hint(model_dir, txt_path, video, sharp_hint)
    }

    pub fn load_mode_hint(model_dir: &str, txt_path: Option<&str>, video: bool, sharp_hint: bool) -> Result<Engine, String> {
        Self::load_mode_quant(model_dir, txt_path, video, sharp_hint, None)
    }

    pub fn load_mode_quant(
        model_dir: &str,
        txt_path: Option<&str>,
        video: bool,
        sharp_hint: bool,
        quant: Option<u32>,
    ) -> Result<Engine, String> {
        let quant = quant.or_else(|| std::env::var("SV_QUANT_REQ").ok().and_then(|v| v.parse::<u32>().ok()));
        let t0 = Instant::now();
        let ops = Ops::new(include_str!("../shaders/seedvr2.metal"))?;
        let t_ops = t0.elapsed().as_secs_f64();
        let env_on = |k: &str| std::env::var(k).map(|v| v != "0").ok();
        let w8_all = env_on("SV_W8");
        let w8_dit = env_on("SV_W8_DIT").unwrap_or(w8_all.unwrap_or(true));
        // Image VAE: opt-in only (SV_W8_VAE=1 / SV_W8=1).
        let w8_vae_img = match std::env::var("SV_W8_VAE").ok().as_deref() {
            Some("1") | Some("all") | Some("true") => true,
            Some(_) => false,
            None => w8_all.unwrap_or(false),
        };

        let t1 = Instant::now();
        let mut shards = find_dit_files(model_dir, sharp_hint)?.into_shards()?;
        let mut vsh = find_vae_files(model_dir)?.into_shards()?;
        let stored_dit = shards.stored_bits();
        let stored_vae = vsh.stored_bits();
        let stored_global = stored_dit.or(stored_vae);
        let (bits_global, warn_global) = resolve_quant_bits(stored_global, quant);
        if let Some(w) = &warn_global {
            println!("⚠️  {w}");
        }
        let (dit_bits, vae_bits) = (bits_global, bits_global);
        ops.set_quant_req(if stored_dit.is_none() { dit_bits.unwrap_or(0) } else { 0 });
        ops.set_w8(w8_dit);
        let mut dit = Dit::load(&ops, &mut shards)?;
        dit.quant_bits = dit_bits.unwrap_or(0);
        ops.set_quant_req(0);
        drop(shards);
        let t_dit_load = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        ops.set_quant_req(if stored_vae.is_none() { vae_bits.unwrap_or(0) } else { 0 });
        let vae = if video {
            // Video VAE: decoder W8A8 by default (near-lossless, ~1.5x decode), encoder fp16
            // (quantizing the encoder costs ~10 dB on the final image). Override: SV_W8_VAE=0|1|enc|dec.
            let raw = std::env::var("SV_W8_VAE").unwrap_or_else(|_| {
                if w8_all.unwrap_or(false) { "all".to_string() } else { "dec".to_string() }
            });
            let (w8_enc, w8_dec) = match raw.as_str() {
                "0" | "off" | "false" => (false, false),
                "1" | "all" | "true" => (true, true),
                "enc" => (true, false),
                "dec" => (false, true),
                other => return Err(format!("bad SV_W8_VAE={other} (use 0|1|enc|dec)")),
            };
            ops.set_w8(w8_enc || w8_dec);
            VaeModel::Video(VaeVideo::load(&ops, &mut vsh, w8_enc, w8_dec)?)
        } else {
            ops.set_w8(w8_vae_img);
            VaeModel::Image(Vae::load(&ops, &mut vsh)?)
        };
        drop(vsh);
        ops.set_quant_req(0);
        ops.set_w8(false);
        let t_vae_load = t2.elapsed().as_secs_f64();

        // positive text embedding: explicit path > pos_emb.safetensors > pos_emb.pt > embedded
        let ext = txt_path.map(|s| s.to_string()).or_else(|| {
            let st = format!("{model_dir}/pos_emb.safetensors");
            if std::path::Path::new(&st).exists() {
                return Some(st);
            }
            let pt = format!("{model_dir}/pos_emb.pt");
            if std::path::Path::new(&pt).exists() {
                Some(pt)
            } else {
                None
            }
        });
        let owned;
        let pt_f16;
        let (emb, _label): (std::borrow::Cow<'_, [u8]>, &str) = if let Some(p) = &ext {
            if p.ends_with(".pt") {
                let (bytes, shape) = crate::pth::load_pt_f16(p, "embedding")?;
                if shape.iter().product::<usize>() != TXT_LEN * TXT_DIM || bytes.len() != TXT_LEN * TXT_DIM * 2 {
                    return Err(format!("{p}: bad pos_emb shape {shape:?}"));
                }
                pt_f16 = bytes;
                (std::borrow::Cow::Borrowed(&pt_f16), p.as_str())
            } else {
                owned = std::fs::read(p).map_err(|e| format!("read {p}: {e}"))?;
                (std::borrow::Cow::Borrowed(parse_pos_emb(&owned, p)?), p.as_str())
            }
        } else {
            (std::borrow::Cow::Borrowed(parse_pos_emb(EMBEDDED_POS_EMB, "embedded pos_emb")?), "embedded pos_emb")
        };
        let mpt = align128(TXT_LEN);
        let mut tbuf = vec![0u16; mpt * TXT_DIM];
        for i in 0..TXT_LEN * TXT_DIM {
            tbuf[i] = u16::from_le_bytes([emb[2 * i], emb[2 * i + 1]]);
        }
        let txt_b = ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(tbuf.as_ptr() as *const u8, tbuf.len() * 2) });
        ops.ctx.flush_pool();

        Ok(Engine {
            ops,
            dit,
            vae,
            txt_b,
            quant_bits: dit_bits.or(vae_bits).unwrap_or(0),
            t_ops,
            t_dit_load,
            t_vae_load,
        })
    }

    /// MLX-compatible noise tokens [align128(hl*wl),16] f16 from seed.
    pub fn noise_tokens(&self, seed: u64, hl: usize, wl: usize) -> Buf {
        let l = hl * wl;
        let nchw = rng::mlx_normal_f16_nchw(seed, 16 * l);
        let mp = align128(l);
        let mut tok = vec![0u16; mp * 16];
        for c in 0..16 {
            for i in 0..l {
                tok[i * 16 + c] = nchw[c * l + i];
            }
        }
        self.ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2) })
    }

    /// Noise tokens from a reference f32 NCHW dump [16,hl,wl].
    pub fn noise_tokens_from_nchw(&self, data: &[f32], hl: usize, wl: usize) -> Buf {
        let l = hl * wl;
        let mp = align128(l);
        let mut tok = vec![0u16; mp * 16];
        for c in 0..16 {
            for i in 0..l {
                tok[i * 16 + c] = half_from_f32(data[c * l + i]);
            }
        }
        self.ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2) })
    }

    pub fn encode_tokens(&self, tok: &[u16], h: usize, w: usize) -> Result<(Buf, usize, usize), String> {
        let b = self
            .ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2) });
        let vae = match &self.vae {
            VaeModel::Image(v) => v,
            VaeModel::Video(_) => return Err("image encode called on video engine".into()),
        };
        let (lat, hl, wl) = vae.encode(&self.ops, &b, h, w)?;
        self.ops.submit()?;
        Ok((lat, hl, wl))
    }

    pub fn encode_preprocessed(&self, proc: &Preprocessed) -> Result<(Buf, usize, usize), String> {
        let ph = proc.true_h + proc.pad_h;
        let pw = proc.true_w + proc.pad_w;
        let tok = image::nhwc_to_tokens_f16(&proc.data, 3, ph * pw);
        self.encode_tokens(&tok, ph, pw)
    }

    /// latents_in: [align128(l),16] f16 tokens; returns updated latents buffer.
    pub fn denoise(
        &self,
        cond: &Buf,
        latents_in: &Buf,
        hl: usize,
        wl: usize,
        steps: usize,
        dump_dir: Option<&str>,
    ) -> Result<Buf, String> {
        self.denoise_cb(cond, latents_in, hl, wl, steps, dump_dir, None)
    }

    pub fn denoise_cb(
        &self,
        cond: &Buf,
        latents_in: &Buf,
        hl: usize,
        wl: usize,
        steps: usize,
        dump_dir: Option<&str>,
        on_step: Option<&dyn Fn(usize)>,
    ) -> Result<Buf, String> {
        if steps < 1 {
            return Err("steps must be >= 1".into());
        }
        let plan0 = make_plan_heads(hl, wl, 1, TXT_LEN, false, self.dit.heads, self.dit.global_text)?;
        let plan1 = make_plan_heads(hl, wl, 1, TXT_LEN, true, self.dit.heads, self.dit.global_text)?;
        let l = hl * wl;
        let n = l * 16;
        // copy input latents into a compact buffer we can swap
        let mut latents = self.ops.ctx.alloc_cpu(n * 2, false);
        let src = &latents_in.as_f16_slice()[..n];
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), latents.cpu_ptr() as *mut u16, n);
        }
        let mut t_list = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let v = 1000.0 - (i as f64) * (1000.0 / steps as f64);
            t_list.push(v as f32);
        }
        for i in 0..steps {
            let t = t_list[i];
            let s = t_list[i + 1];
            let out = self.dit.forward(
                &self.ops,
                &plan0,
                &plan1,
                &latents,
                cond,
                &self.txt_b,
                t,
                &[],
            )?;
            if let Some(dir) = dump_dir {
                self.ops.submit()?;
                let g = out.tokens.as_f16_slice();
                let mut gf = vec![0f32; l * 16];
                for tok in 0..l {
                    for c in 0..16 {
                        gf[c * l + tok] = half_to_f32(g[tok * 16 + c]);
                    }
                }
                crate::dump::write_f32_dump(dir, &format!("transformer_out_{i}"), &[1, 16, 1, hl, wl], &gf)?;
            }
            let nxt = self.ops.ctx.alloc(n * 2, false);
            self.ops
                .euler_step(&latents, &out.tokens, &nxt, n, t / 1000.0, s / 1000.0)?;
            latents = nxt;
            self.ops.submit()?;
            if let Some(cb) = on_step {
                cb(i + 1);
            }
        }
        Ok(latents)
    }

    pub fn decode_tokens(&self, z: &Buf, hl: usize, wl: usize) -> Result<(Buf, usize, usize), String> {
        let vae = match &self.vae {
            VaeModel::Image(v) => v,
            VaeModel::Video(_) => return Err("image decode called on video engine".into()),
        };
        let (y, oh, ow) = vae.decode(&self.ops, z, hl, wl)?;
        self.ops.submit()?;
        Ok((y, oh, ow))
    }

    pub fn encode_video_tokens(
        &self,
        x: &Buf,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let vae = match &self.vae {
            VaeModel::Video(v) => v,
            VaeModel::Image(_) => return Err("video encode called on image engine".into()),
        };
        vae.encode_video(&self.ops, x, t, h, w)
    }

    /// Tiled image encode: tiling = Some((tile_px, overlap_px)).
    pub fn encode_preprocessed_tiled(
        &self,
        proc: &Preprocessed,
        tiling: Option<(usize, usize)>,
    ) -> Result<(Buf, usize, usize), String> {
        let ph = proc.true_h + proc.pad_h;
        let pw = proc.true_w + proc.pad_w;
        let Some((tile_px, overlap_px)) = tiling else {
            return self.encode_preprocessed(proc);
        };
        if ph <= tile_px && pw <= tile_px {
            return self.encode_preprocessed(proc);
        }
        let vae = match &self.vae {
            VaeModel::Image(v) => v,
            VaeModel::Video(_) => return Err("image encode called on video engine".into()),
        };
        let (h_lat, w_lat) = ((ph + 7) / 8, (pw + 7) / 8);
        let tile_lat = (tile_px / 8).max(1);
        let ov_lat = (overlap_px / 8).min(tile_lat.saturating_sub(1));
        let ramp = cos_ramp(ov_lat);
        let ys_ranges = latent_tile_ranges(h_lat, tile_lat, ov_lat);
        let xs_ranges = latent_tile_ranges(w_lat, tile_lat, ov_lat);
        let mut out = vec![0f32; h_lat * w_lat * 16];
        let mut count = vec![0f32; h_lat * w_lat];
        for &(ys, ye) in &ys_ranges {
            for &(xs, xe) in &xs_ranges {
                let y0 = ys * 8;
                let x0 = xs * 8;
                let y1 = (ye * 8).min(ph);
                let x1 = (xe * 8).min(pw);
                let th = y1 - y0;
                let tw = x1 - x0;
                let mp = align128(th * tw);
                let mut tok = vec![0u16; mp * 3];
                for y in 0..th {
                    for x in 0..tw {
                        let s = ((y0 + y) * pw + x0 + x) * 3;
                        let d = (y * tw + x) * 3;
                        tok[d] = half_from_f32(proc.data[s]);
                        tok[d + 1] = half_from_f32(proc.data[s + 1]);
                        tok[d + 2] = half_from_f32(proc.data[s + 2]);
                    }
                }
                let tb = self.ops.ctx.from_bytes(unsafe {
                    std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
                });
                drop(tok);
                let (lat, hl_t, wl_t) = vae.encode(&self.ops, &tb, th, tw)?;
                self.ops.submit()?;
                let ls = lat.as_f16_slice();
                let eff_h = (ye - ys).min(hl_t).min(h_lat - ys);
                let eff_w = (xe - xs).min(wl_t).min(w_lat - xs);
                let wy = axis_weights(eff_h, ys, ye, h_lat, ov_lat, &ramp);
                let wx = axis_weights(eff_w, xs, xe, w_lat, ov_lat, &ramp);
                for y in 0..eff_h {
                    for x in 0..eff_w {
                        let wgt = wy[y] * wx[x];
                        let src = (y * wl_t + x) * 16;
                        let dst = ((ys + y) * w_lat + xs + x) * 16;
                        for c in 0..16 {
                            out[dst + c] += half_to_f32(ls[src + c]) * wgt;
                        }
                        count[(ys + y) * w_lat + xs + x] += wgt;
                    }
                }
                drop(lat);
                drop(tb);
                self.ops.ctx.flush_pool();
            }
        }
        let l = h_lat * w_lat;
        let mut tok = vec![0u16; l * 16];
        for i in 0..l {
            let inv = 1.0 / count[i].clamp(1e-6, f32::MAX);
            for c in 0..16 {
                tok[i * 16 + c] = half_from_f32(out[i * 16 + c] * inv);
            }
        }
        let b = self.ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
        });
        Ok((b, h_lat, w_lat))
    }

    /// Tiled image decode: tiling = Some((tile_px, overlap_px)) in output pixels.
    pub fn decode_tokens_tiled(
        &self,
        z: &Buf,
        hl: usize,
        wl: usize,
        tiling: Option<(usize, usize)>,
    ) -> Result<(Buf, usize, usize), String> {
        let Some((tile_px, overlap_px)) = tiling else {
            return self.decode_tokens(z, hl, wl);
        };
        let tile_lat = (tile_px / 8).max(1);
        if hl <= tile_lat && wl <= tile_lat {
            return self.decode_tokens(z, hl, wl);
        }
        let vae = match &self.vae {
            VaeModel::Image(v) => v,
            VaeModel::Video(_) => return Err("image decode called on video engine".into()),
        };
        let h_out = hl * 8;
        let w_out = wl * 8;
        let ov_lat = (overlap_px / 8).min(tile_lat.saturating_sub(1));
        let ramp = cos_ramp(overlap_px);
        let ys_ranges = latent_tile_ranges(hl, tile_lat, ov_lat);
        let xs_ranges = latent_tile_ranges(wl, tile_lat, ov_lat);
        let zs = z.as_f16_slice();
        let mut out = vec![0f32; h_out * w_out * 3];
        let mut count = vec![0f32; h_out * w_out];
        for &(ys, ye) in &ys_ranges {
            for &(xs, xe) in &xs_ranges {
                let thl = ye - ys;
                let twl = xe - xs;
                let mut tok = vec![0u16; thl * twl * 16];
                for y in 0..thl {
                    for x in 0..twl {
                        let s = ((ys + y) * wl + xs + x) * 16;
                        let d = (y * twl + x) * 16;
                        tok[d..d + 16].copy_from_slice(&zs[s..s + 16]);
                    }
                }
                let tb = self.ops.ctx.from_bytes(unsafe {
                    std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
                });
                drop(tok);
                let (y, oh_t, ow_t) = vae.decode(&self.ops, &tb, thl, twl)?;
                self.ops.submit()?;
                let ys_out = ys * 8;
                let xs_out = xs * 8;
                let eff_h = oh_t.min(h_out - ys_out);
                let eff_w = ow_t.min(w_out - xs_out);
                let wy = axis_weights(eff_h, ys, ye, hl, overlap_px, &ramp);
                let wx = axis_weights(eff_w, xs, xe, wl, overlap_px, &ramp);
                let ds = y.as_f16_slice();
                for fy in 0..eff_h {
                    for fx in 0..eff_w {
                        let wgt = wy[fy] * wx[fx];
                        let src = (fy * ow_t + fx) * 3;
                        let dst = ((ys_out + fy) * w_out + xs_out + fx) * 3;
                        for c in 0..3 {
                            out[dst + c] += half_to_f32(ds[src + c]) * wgt;
                        }
                        count[(ys_out + fy) * w_out + xs_out + fx] += wgt;
                    }
                }
                drop(y);
                drop(tb);
                self.ops.ctx.flush_pool();
            }
        }
        let mut rgb = vec![0u16; h_out * w_out * 3];
        for i in 0..h_out * w_out {
            let inv = 1.0 / count[i].clamp(1e-6, f32::MAX);
            for c in 0..3 {
                rgb[i * 3 + c] = half_from_f32(out[i * 3 + c] * inv);
            }
        }
        let b = self.ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(rgb.as_ptr() as *const u8, rgb.len() * 2)
        });
        Ok((b, h_out, w_out))
    }

    /// Tiled video encode: tiling = Some((short_cap_px, long_cap_px, overlap_px)) in source pixels.
    pub fn encode_video_tokens_tiled(
        &self,
        x: &Buf,
        t: usize,
        h: usize,
        w: usize,
        tiling: Option<(usize, usize, usize)>,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let Some((short_cap, long_cap, overlap_px)) = tiling else {
            return self.encode_video_tokens(x, t, h, w);
        };
        let vae = match &self.vae {
            VaeModel::Video(v) => v,
            VaeModel::Image(_) => return Err("video encode called on image engine".into()),
        };
        let (h_lat, w_lat) = (h / 8, w / 8);
        let tile_h = (short_cap.max(1) / 8).max(1);
        let tile_w = (long_cap.max(1) / 8).max(1);
        let ov_h = (overlap_px / 8).min(tile_h.saturating_sub(1));
        let ov_w = (overlap_px / 8).min(tile_w.saturating_sub(1));
        // Short-side-unsplit rule: keep the short spatial side whole and divide
        // only the long side into balanced strips.
        let (ys_ranges, xs_ranges) = if w_lat <= h_lat {
            (short_side_strip_ranges(h_lat, tile_h, ov_h), vec![(0, w_lat)])
        } else {
            (vec![(0, h_lat)], short_side_strip_ranges(w_lat, tile_w, ov_w))
        };
        if ys_ranges.len() == 1 && xs_ranges.len() == 1 {
            return self.encode_video_tokens(x, t, h, w);
        }
        let ramp_h = cos_ramp(ov_h);
        let ramp_w = cos_ramp(ov_w);
        let xs = x.as_f16_slice();
        let frame_in = h * w * 3;
        let mut out: Vec<f32> = Vec::new();
        let mut count = vec![0f32; h_lat * w_lat];
        let mut tl_out = 0usize;
        for &(ys, ye) in &ys_ranges {
            for &(xs_lat, xe) in &xs_ranges {
                let y0 = ys * 8;
                let x0 = xs_lat * 8;
                let y1 = (ye * 8).min(h);
                let x1 = (xe * 8).min(w);
                let th = y1 - y0;
                let tw = x1 - x0;
                let ftile = th * tw * 3;
                let mut tok = vec![0u16; t * ftile];
                for fi in 0..t {
                    let src_frame = fi * frame_in;
                    let dst_frame = fi * ftile;
                    for y in 0..th {
                        let srow = src_frame + ((y0 + y) * w + x0) * 3;
                        let drow = dst_frame + y * tw * 3;
                        tok[drow..drow + tw * 3].copy_from_slice(&xs[srow..srow + tw * 3]);
                    }
                }
                let tb = self.ops.ctx.from_bytes(unsafe {
                    std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
                });
                drop(tok);
                let (lat, tl, hl_t, wl_t) = vae.encode_video(&self.ops, &tb, t, th, tw)?;
                self.ops.submit()?;
                if out.is_empty() {
                    tl_out = tl;
                    out = vec![0f32; tl * h_lat * w_lat * 16];
                } else if tl != tl_out {
                    return Err("tiled video encode frame count mismatch".into());
                }
                let ls = lat.as_f16_slice();
                let eff_h = (ye - ys).min(hl_t).min(h_lat - ys);
                let eff_w = (xe - xs_lat).min(wl_t).min(w_lat - xs_lat);
                let wy = axis_weights(eff_h, ys, ye, h_lat, ov_h, &ramp_h);
                let wx = axis_weights(eff_w, xs_lat, xe, w_lat, ov_w, &ramp_w);
                for ti in 0..tl {
                    for y in 0..eff_h {
                        for xx in 0..eff_w {
                            let wgt = wy[y] * wx[xx];
                            let src = ((ti * hl_t + y) * wl_t + xx) * 16;
                            let dst = ((ti * h_lat + ys + y) * w_lat + xs_lat + xx) * 16;
                            for c in 0..16 {
                                out[dst + c] += half_to_f32(ls[src + c]) * wgt;
                            }
                            if ti == 0 {
                                count[(ys + y) * w_lat + xs_lat + xx] += wgt;
                            }
                        }
                    }
                }
                drop(lat);
                drop(tb);
                self.ops.ctx.flush_pool();
            }
        }
        let sp = h_lat * w_lat;
        let mut tok = vec![0u16; tl_out * sp * 16];
        for ti in 0..tl_out {
            for i in 0..sp {
                let inv = 1.0 / count[i].clamp(1e-6, f32::MAX);
                let base = (ti * sp + i) * 16;
                for c in 0..16 {
                    tok[base + c] = half_from_f32(out[base + c] * inv);
                }
            }
        }
        let b = self.ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
        });
        Ok((b, tl_out, h_lat, w_lat))
    }

    /// Tiled video decode: tiling = Some((short_cap_px, long_cap_px, overlap_px)) in output pixels.
    pub fn decode_video_tokens_tiled(
        &self,
        z: &Buf,
        tl: usize,
        hl: usize,
        wl: usize,
        tiling: Option<(usize, usize, usize)>,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let Some((short_cap, long_cap, overlap_px)) = tiling else {
            return self.decode_video_tokens(z, tl, hl, wl);
        };
        let (h_cap, v_cap) = if hl <= wl { (short_cap.max(1), long_cap.max(1)) } else { (long_cap.max(1), short_cap.max(1)) };
        let tile_h = (h_cap / 8).max(1);
        let tile_w = (v_cap / 8).max(1);
        if hl <= tile_h && wl <= tile_w {
            return self.decode_video_tokens(z, tl, hl, wl);
        }
        let vae = match &self.vae {
            VaeModel::Video(v) => v,
            VaeModel::Image(_) => return Err("video decode called on image engine".into()),
        };
        let h_out = hl * 8;
        let w_out = wl * 8;
        let ov_h = (overlap_px / 8).min(tile_h.saturating_sub(1));
        let ov_w = (overlap_px / 8).min(tile_w.saturating_sub(1));
        let ramp = cos_ramp(overlap_px);
        let ys_ranges = short_side_strip_ranges(hl, tile_h, ov_h);
        let xs_ranges = short_side_strip_ranges(wl, tile_w, ov_w);
        let zs = z.as_f16_slice();
        let mut out: Vec<f32> = Vec::new();
        let mut count = vec![0f32; h_out * w_out];
        let mut tout = 0usize;
        for &(ys, ye) in &ys_ranges {
            for &(xs_lat, xe) in &xs_ranges {
                let thl = ye - ys;
                let twl = xe - xs_lat;
                let mut tok = vec![0u16; tl * thl * twl * 16];
                for ti in 0..tl {
                    for y in 0..thl {
                        for xx in 0..twl {
                            let s = ((ti * hl + ys + y) * wl + xs_lat + xx) * 16;
                            let d = ((ti * thl + y) * twl + xx) * 16;
                            tok[d..d + 16].copy_from_slice(&zs[s..s + 16]);
                        }
                    }
                }
                let tb = self.ops.ctx.from_bytes(unsafe {
                    std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
                });
                drop(tok);
                let (y, to, oh_t, ow_t) = vae.decode_video(&self.ops, &tb, tl, thl, twl)?;
                self.ops.submit()?;
                if out.is_empty() {
                    tout = to;
                    out = vec![0f32; to * h_out * w_out * 3];
                } else if to != tout {
                    return Err("tiled video decode frame count mismatch".into());
                }
                let y_out = ys * 8;
                let x_out = xs_lat * 8;
                let eff_h = oh_t.min(h_out - y_out);
                let eff_w = ow_t.min(w_out - x_out);
                let wy = axis_weights(eff_h, ys, ye, hl, ov_h * 8, &ramp);
                let wx = axis_weights(eff_w, xs_lat, xe, wl, ov_w * 8, &ramp);
                let ds = y.as_f16_slice();
                for ti in 0..tout {
                    for fy in 0..eff_h {
                        for fx in 0..eff_w {
                            let wgt = wy[fy] * wx[fx];
                            let src = ((ti * oh_t + fy) * ow_t + fx) * 3;
                            let dst = ((ti * h_out + y_out + fy) * w_out + x_out + fx) * 3;
                            for c in 0..3 {
                                out[dst + c] += half_to_f32(ds[src + c]) * wgt;
                            }
                            if ti == 0 {
                                count[(y_out + fy) * w_out + x_out + fx] += wgt;
                            }
                        }
                    }
                }
                drop(y);
                drop(tb);
                self.ops.ctx.flush_pool();
            }
        }
        let mut tok = vec![0u16; tout * h_out * w_out * 3];
        for ti in 0..tout {
            for i in 0..h_out * w_out {
                let inv = 1.0 / count[i].clamp(1e-6, f32::MAX);
                let base = (ti * h_out * w_out + i) * 3;
                for c in 0..3 {
                    tok[base + c] = half_from_f32(out[base + c] * inv);
                }
            }
        }
        let b = self.ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2)
        });
        Ok((b, tout, h_out, w_out))
    }

    pub fn decode_video_tokens(
        &self,
        z: &Buf,
        tl: usize,
        hl: usize,
        wl: usize,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let vae = match &self.vae {
            VaeModel::Video(v) => v,
            VaeModel::Image(_) => return Err("video decode called on image engine".into()),
        };
        vae.decode_video(&self.ops, z, tl, hl, wl)
    }

    /// Streamed-video noise for one chunk, matching MLX global noise shape [1,16,total_tl,hl,wl].
    pub fn noise_tokens_video_chunk(
        &self,
        seed: u64,
        total_tl: usize,
        hl: usize,
        wl: usize,
        latent_start: usize,
        tl: usize,
    ) -> Buf {
        let sp = hl * wl;
        let total = 16 * total_tl * sp;
        let normals = rng::mlx_normal_f16_nchw(seed, total);
        let frames = tl * sp;
        let mut tok = vec![0u16; frames * 16];
        for ci in 0..16 {
            for t in 0..tl {
                let af = (latent_start + t).min(total_tl - 1);
                for i in 0..sp {
                    let src_i = ((ci * total_tl + af) * sp) + i;
                    tok[(t * sp + i) * 16 + ci] = normals[src_i];
                }
            }
        }
        self.ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(tok.as_ptr() as *const u8, tok.len() * 2) })
    }

    pub fn denoise_video(
        &self,
        cond: &Buf,
        latents_in: &Buf,
        tl: usize,
        hl: usize,
        wl: usize,
        steps: usize,
        dump_dir: Option<&str>,
    ) -> Result<Buf, String> {
        if steps < 1 {
            return Err("steps must be >= 1".into());
        }
        let plan0 = make_plan_heads(hl, wl, tl, TXT_LEN, false, self.dit.heads, self.dit.global_text)?;
        let plan1 = make_plan_heads(hl, wl, tl, TXT_LEN, true, self.dit.heads, self.dit.global_text)?;
        let frames = tl * hl * wl;
        let n = frames * 16;
        let mut latents = self.ops.ctx.alloc_cpu(n * 2, false);
        let src = &latents_in.as_f16_slice()[..n];
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), latents.cpu_ptr() as *mut u16, n);
        }
        let mut t_list = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let v = 1000.0 - (i as f64) * (1000.0 / steps as f64);
            t_list.push(v as f32);
        }
        for i in 0..steps {
            let t = t_list[i];
            let s = t_list[i + 1];
            let out = self.dit.forward(
                &self.ops,
                &plan0,
                &plan1,
                &latents,
                cond,
                &self.txt_b,
                t,
                &[],
            )?;
            if let Some(dir) = dump_dir {
                self.ops.submit()?;
                let g = out.tokens.as_f16_slice();
                let mut gf = vec![0f32; n];
                for ti in 0..tl {
                    for y in 0..hl {
                        for x in 0..wl {
                            let row = (ti * hl + y) * wl + x;
                            for c in 0..16 {
                                gf[(c * tl + ti) * hl * wl + y * wl + x] = half_to_f32(g[row * 16 + c]);
                            }
                        }
                    }
                }
                crate::dump::write_f32_dump(dir, &format!("transformer_out_{i}"), &[1, 16, tl, hl, wl], &gf)?;
            }
            let nxt = self.ops.ctx.alloc(n * 2, false);
            self.ops
                .euler_step(&latents, &out.tokens, &nxt, n, t / 1000.0, s / 1000.0)?;
            latents = nxt;
            self.ops.submit()?;
        }
        self.ops.ctx.flush_pool();
        Ok(latents)
    }

    /// Crop padded decoded tokens [oh,ow,3] to [th,tw,3] (top-left), color correction, then RGB8.
    pub fn finalize(
        &self,
        decoded: &Buf,
        _oh: usize,
        ow: usize,
        proc: &Preprocessed,
        th: usize,
        tw: usize,
        color_mode: &str,
        style_f16: bool,
    ) -> Result<Vec<u8>, String> {
        let pw = proc.true_w + proc.pad_w;
        let src = decoded.as_f16_slice();
        let mut crop = vec![0u16; th * tw * 3];
        for y in 0..th {
            for x in 0..tw {
                let si = (y * ow + x) * 3;
                let di = (y * tw + x) * 3;
                crop[di..di + 3].copy_from_slice(&src[si..si + 3]);
            }
        }
        if color_mode == "off" {
            return Ok(image::f16_image_to_rgb8(&crop, th * tw));
        }
        let mut style = vec![0f32; th * tw * 3];
        for y in 0..th {
            let si = y * pw * 3;
            for x in 0..tw * 3 {
                let v = proc.data[si + x];
                style[y * tw * 3 + x] = if style_f16 {
                    half_to_f32(half_from_f32(v))
                } else {
                    v
                };
            }
        }
        if color_mode == "lab" {
            let out = color::lab_cc_f16(&crop, &style, th, tw);
            return Ok(image::f16_image_to_rgb8(&out, th * tw));
        }
        if color_mode != "wavelet" {
            return Err(format!("unsupported color correction mode {color_mode}"));
        }
        let content_b = self
            .ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(crop.as_ptr() as *const u8, crop.len() * 2) });
        let style_b = self
            .ops
            .ctx
            .from_bytes(unsafe { std::slice::from_raw_parts(style.as_ptr() as *const u8, style.len() * 4) });
        let out = color::wavelet_cc(&self.ops, &content_b, &style_b, th * tw, th, tw)?;
        self.ops.submit()?;
        Ok(image::f16_image_to_rgb8(out.as_f16_slice(), th * tw))
    }
}
