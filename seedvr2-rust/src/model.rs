//! SeedVR2 DiT (transformer) weights, window plan, and forward pass.

use std::rc::Rc;

use crate::metal::Buf;
use crate::ops::*;

const HEADDIM: usize = 128;
const TXT_IN_DIM: usize = 5120;
const TXT_LEN: usize = 58;
const OUT_DIM: usize = 64;
const IN_DIM: usize = 132;

struct Q8Raw {
    wq: Buf,
    sc: Buf,
    bi: Buf,
    bias: Option<Buf>,
}

enum EmbProj {
    Q8(Q8Raw),
    F16(Linear),
}

fn load_emb_proj(ops: &Ops, shards: &Shards, name: &str, n: usize, k: usize, temps: &mut Vec<Buf>) -> Result<EmbProj, String> {
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype == "U32" {
        if let (Some(sc), Some(bi)) = (shards.opt(&format!("{name}.scales")), shards.opt(&format!("{name}.biases"))) {
            if sc.data.len() == n * (k / 64) * 2 && bi.data.len() == n * (k / 64) * 2 && k % 64 == 0 {
                let wbytes = k / 4 * 4;
                if wv.data.len() == n * wbytes {
                    let bias = match shards.opt(&format!("{name}.bias")) {
                        Some(bv) => Some(ops.ctx.from_bytes(&tensor_f16_bytes(&bv, n, name)?)),
                        None => None,
                    };
                    return Ok(EmbProj::Q8(Q8Raw {
                        wq: ops.ctx.from_bytes(wv.data),
                        sc: ops.ctx.from_bytes(sc.data),
                        bi: ops.ctx.from_bytes(bi.data),
                        bias,
                    }));
                }
            }
        }
    }
    Ok(EmbProj::F16(load_linear(ops, shards, name, n, k, temps)?))
}

pub struct BlockW {
    pub params: Buf,
    pub qkv_vid: Linear,
    pub qkv_txt: Linear,
    pub nq_vid: Rc<Buf>,
    pub nk_vid: Rc<Buf>,
    pub nq_txt: Rc<Buf>,
    pub nk_txt: Rc<Buf>,
    pub proj_out_vid: Linear,
    pub proj_out_txt: Linear,
    pub mlp_in_vid: Linear,
    pub mlp_gate_vid: Option<Linear>,
    pub mlp_out_vid: Linear,
    pub mlp_in_txt: Linear,
    pub mlp_gate_txt: Option<Linear>,
    pub mlp_out_txt: Linear,
    pub is_last: bool,
    pub shift: bool,
}

pub struct Dit {
    pub dim: usize,
    pub heads: usize,
    pub num_blocks: usize,
    pub mlp_dim: usize,
    pub swiglu: bool,
    pub pixel_rope: bool,
    pub rope_fdim: usize,
    pub global_text: bool,
    pub use_output_ada: bool,
    pub quant_bits: u32,
    vid_in: Linear,
    txt_in: Linear,
    emb_in: EmbProj,
    emb_hid: EmbProj,
    emb_out: EmbProj,
    blocks: Vec<BlockW>,
    out_norm: Option<Buf>,
    out_scale: Option<Buf>,
    out_shift: Option<Buf>,
    out_proj: Linear,
    freqs: Buf,
}

fn load_block_params(
    ops: &Ops,
    shards: &Shards,
    i: usize,
    shared: bool,
    dim: usize,
    is_last: bool,
) -> Result<Buf, String> {
    let modes = ["attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate"];
    let mut out = vec![0u8; 12 * dim * 2];
    for slot in 0..12usize {
        let (group, m) = if shared {
            ("all", slot % 6)
        } else if slot < 6 {
            ("vid", slot)
        } else {
            ("txt", slot - 6)
        };
        let mut name = format!("blocks.{i}.ada.params_{group}.{}", modes[m]);
        if shards.opt(&name).is_none() && !shared {
            let alt = format!("blocks.{i}.ada.params_all.{}", modes[m]);
            if shards.opt(&alt).is_some() {
                name = alt;
            }
        }
        if is_last && group == "txt" {
            if let Some(v) = shards.opt(&name) {
                let bytes = tensor_f16_bytes(&v, dim, &name)?;
                out[slot * dim * 2..(slot + 1) * dim * 2].copy_from_slice(&bytes);
            }
            continue;
        }
        let v = shards.get(&name)?;
        let bytes = tensor_f16_bytes(&v, dim, &name)?;
        out[slot * dim * 2..(slot + 1) * dim * 2].copy_from_slice(&bytes);
    }
    Ok(ops.ctx.from_bytes(&out))
}

impl Dit {
    pub fn load(ops: &Ops, shards: &mut Shards) -> Result<Dit, String> {
        shards.prepare_raw(ops)?;
        let mut temps: Vec<Buf> = Vec::new();
        let dim = shards.get("txt_in.weight")?.shape[0];
        let tw = shards.get("txt_in.weight")?;
        let txt_in_dim = if tw.dtype == "U32" {
            let nsc = shards.get("txt_in.scales")?.shape[1].max(1);
            let cands: Vec<usize> = [4usize, 8, 6, 3, 5]
                .into_iter()
                .map(|b| tw.shape[1] * 32 / b)
                .filter(|k| k % nsc == 0 && (k / nsc).is_power_of_two())
                .collect();
            cands
                .iter()
                .copied()
                .find(|k| k / nsc == 64)
                .or_else(|| cands.first().copied())
                .unwrap_or(tw.shape[1] * 4)
        } else {
            tw.shape[1]
        };
        let mut num_blocks = 0usize;
        while shards.has_key(&format!("blocks.{num_blocks}.attn.proj_qkv_vid.weight")) {
            num_blocks += 1;
        }
        if num_blocks == 0 {
            return Err("no transformer blocks found".into());
        }
        let mm_layers = (0..num_blocks).find(|&i| shards.has_key(&format!("blocks.{i}.mlp.all.proj_in.weight"))).unwrap_or(num_blocks);
        let last_mlp_txt = shards.has_key(&format!("blocks.{}.mlp.txt.proj_in.weight", num_blocks - 1));
        let last_layer_vid_only = !last_mlp_txt;
        let is_7b = num_blocks == 36 || dim == 3072;
        let swiglu = shards.has_key("blocks.0.mlp.vid.proj_in_gate.weight") || shards.has_key("blocks.0.mlp.all.proj_in_gate.weight");
        let first_mlp_grp = if mm_layers > 0 { "vid" } else { "all" };
        let mlp_dim = shards.get(&format!("blocks.0.mlp.{first_mlp_grp}.proj_in.weight"))?.shape[0];
        let pixel_rope = match shards.opt("blocks.0.attn.rope.freqs") {
            Some(v) => v.shape.last().copied().unwrap_or(0) == 10,
            None => is_7b,
        };
        let global_text = pixel_rope;
        let use_output_ada = !is_7b && shards.has_key("vid_out_norm.weight");
        let qkv_dim = 3 * dim;
        let heads = dim / HEADDIM;

        eprintln!(
            "[dit] arch dim={dim} blocks={num_blocks} mm_layers={mm_layers} heads={heads} mlp_dim={mlp_dim} swiglu={swiglu} pixel_rope={pixel_rope} out_ada={use_output_ada} txt_in_dim={txt_in_dim}"
        );

        let vid_in = load_linear(ops, shards, "vid_in.proj", dim, IN_DIM, &mut temps)?;
        let txt_in = load_linear(ops, shards, "txt_in", dim, txt_in_dim, &mut temps)?;
        let emb_in = load_emb_proj(ops, shards, "emb_in.proj_in", dim, 256, &mut temps)?;
        let emb_hid = load_emb_proj(ops, shards, "emb_in.proj_hid", dim, dim, &mut temps)?;
        let emb_out = load_emb_proj(ops, shards, "emb_in.proj_out", 6 * dim, dim, &mut temps)?;

        let mut freqs_f32: Vec<f32> = match shards.opt("blocks.0.attn.rope.freqs") {
            Some(v) if v.dtype == "F16" => f16_to_f32_le(v.data),
            _ if pixel_rope => (0..10).map(|i| (1.0 + i as f32 * (128.0 - 1.0) / 9.0) * std::f32::consts::PI).collect(),
            _ => (0..21).map(|i| 1.0f32 / 10000f32.powf((2 * i) as f32 / 42.0)).collect(),
        };
        if pixel_rope {
            // pixel freqs must match mx.linspace(1, 128, 10) * pi
            freqs_f32 = (0..10).map(|i| (1.0 + i as f32 * 127.0 / 9.0) * std::f32::consts::PI).collect();
        }
        let rope_fdim = freqs_f32.len();
        let freqs = ops.ctx.from_bytes(unsafe {
            std::slice::from_raw_parts(freqs_f32.as_ptr() as *const u8, freqs_f32.len() * 4)
        });

        let mut blocks = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let shared = i >= mm_layers;
            let is_last = last_layer_vid_only && i == num_blocks - 1;
            let p = format!("blocks.{i}");
            let params = load_block_params(ops, shards, i, shared, dim, is_last)?;
            let (qkv_vid, qkv_txt) = {
                let v = load_linear(ops, shards, &format!("{p}.attn.proj_qkv_vid"), qkv_dim, dim, &mut temps)?;
                let t = if shared || !shards.has_key(&format!("{p}.attn.proj_qkv_txt.weight")) {
                    v.clone()
                } else {
                    load_linear(ops, shards, &format!("{p}.attn.proj_qkv_txt"), qkv_dim, dim, &mut temps)?
                };
                (v, t)
            };
            let nq_vid = Rc::new(load_vec_f16(ops, shards, &format!("{p}.attn.norm_q_vid.weight"), HEADDIM)?);
            let nk_vid = Rc::new(load_vec_f16(ops, shards, &format!("{p}.attn.norm_k_vid.weight"), HEADDIM)?);
            let (nq_txt, nk_txt) = if shared || !shards.has_key(&format!("{p}.attn.norm_q_txt.weight")) {
                (nq_vid.clone(), nk_vid.clone())
            } else {
                (
                    Rc::new(load_vec_f16(ops, shards, &format!("{p}.attn.norm_q_txt.weight"), HEADDIM)?),
                    Rc::new(load_vec_f16(ops, shards, &format!("{p}.attn.norm_k_txt.weight"), HEADDIM)?),
                )
            };
            let (proj_out_vid, proj_out_txt) = {
                let v = load_linear(ops, shards, &format!("{p}.attn.proj_out_vid"), dim, dim, &mut temps)?;
                let t = if shared || !shards.has_key(&format!("{p}.attn.proj_out_txt.weight")) {
                    v.clone()
                } else {
                    load_linear(ops, shards, &format!("{p}.attn.proj_out_txt"), dim, dim, &mut temps)?
                };
                (v, t)
            };
            let mlp_grp = |suffix: &str| -> String {
                if shared || !shards.has_key(&format!("{p}.mlp.vid.{suffix}.weight")) {
                    format!("{p}.mlp.all.{suffix}")
                } else {
                    format!("{p}.mlp.vid.{suffix}")
                }
            };
            let vg_name = mlp_grp("proj_in");
            let (mlp_in_vid, mlp_gate_vid, mlp_out_vid) = (
                load_linear(ops, shards, &vg_name, mlp_dim, dim, &mut temps)?,
                if swiglu { Some(load_linear(ops, shards, &mlp_grp("proj_in_gate"), mlp_dim, dim, &mut temps)?) } else { None },
                load_linear(ops, shards, &mlp_grp("proj_out"), dim, mlp_dim, &mut temps)?,
            );
            let (mlp_in_txt, mlp_gate_txt, mlp_out_txt) = if is_last {
                (mlp_in_vid.clone(), mlp_gate_vid.clone(), mlp_out_vid.clone())
            } else {
                let tg_name = if shared || !shards.has_key(&format!("{p}.mlp.txt.proj_in.weight")) {
                    format!("{p}.mlp.all.proj_in")
                } else {
                    format!("{p}.mlp.txt.proj_in")
                };
                let g_name = tg_name.replace("proj_in", "proj_in_gate");
                let o_name = tg_name.replace("proj_in", "proj_out");
                let all_same = shared || (tg_name == vg_name);
                if all_same {
                    (mlp_in_vid.clone(), mlp_gate_vid.clone(), mlp_out_vid.clone())
                } else {
                    (
                        load_linear(ops, shards, &tg_name, mlp_dim, dim, &mut temps)?,
                        if swiglu { Some(load_linear(ops, shards, &g_name, mlp_dim, dim, &mut temps)?) } else { None },
                        load_linear(ops, shards, &o_name, dim, mlp_dim, &mut temps)?,
                    )
                }
            };
            blocks.push(BlockW {
                params,
                qkv_vid,
                qkv_txt,
                nq_vid,
                nk_vid,
                nq_txt,
                nk_txt,
                proj_out_vid,
                proj_out_txt,
                mlp_in_vid,
                mlp_gate_vid,
                mlp_out_vid,
                mlp_in_txt,
                mlp_gate_txt,
                mlp_out_txt,
                is_last,
                shift: i % 2 == 1,
            });
            if i % 2 == 1 {
                ops.submit()?;
                temps.clear();
            }
        }

        let (out_norm, out_scale, out_shift) = if use_output_ada {
            let on = Some(load_vec_f16(ops, shards, "vid_out_norm.weight", dim)?);
            let os = match shards.opt("out_scale") {
                Some(v) => ops.ctx.from_bytes(&tensor_f16_bytes(&v, dim, "out_scale")?),
                None => {
                    let mut v = vec![0u8; dim * 2];
                    for i in 0..dim {
                        v[2 * i..2 * i + 2].copy_from_slice(&half_from_f32(1.0).to_le_bytes());
                    }
                    ops.ctx.from_bytes(&v)
                }
            };
            let osh = match shards.opt("out_shift") {
                Some(v) => ops.ctx.from_bytes(&tensor_f16_bytes(&v, dim, "out_shift")?),
                None => ops.ctx.alloc(dim * 2, true),
            };
            (on, Some(os), Some(osh))
        } else {
            (None, None, None)
        };
        let out_proj = load_linear(ops, shards, "vid_out.proj", OUT_DIM, dim, &mut temps)?;

        let quant_bits: u32 = shards
            .list
            .iter()
            .find_map(|st| st.metadata.as_ref()?.get("quantization_level")?.as_str()?.parse::<u32>().ok())
            .unwrap_or_else(|| {
                shards.opt("blocks.0.attn.proj_qkv_vid.weight").map(|v| if v.dtype == "U32" { 8 } else { 0 }).unwrap_or(0)
            });
        ops.submit()?;
        shards.clear_raw(ops);
        drop(temps);
        Ok(Dit {
            dim,
            heads,
            num_blocks,
            mlp_dim,
            swiglu,
            pixel_rope,
            rope_fdim,
            global_text,
            use_output_ada,
            quant_bits,
            vid_in,
            txt_in,
            emb_in,
            emb_hid,
            emb_out,
            blocks,
            out_norm,
            out_scale,
            out_shift,
            out_proj,
            freqs,
        })
    }
}

#[derive(Clone)]
pub struct DitPlan {
    pub hl: usize,
    pub wl: usize,
    pub tl: usize,
    pub hp: usize,
    pub wp: usize,
    pub l: usize,
    pub mp: usize,
    pub txt_len: usize,
    pub tokens: Vec<TokenPlan>,
    pub global_tokens: Vec<TokenPlan>,
    pub wins: Vec<WinMeta>,
    pub batches: Vec<AttnBatch>,
    pub txt_batches: Vec<AttnBatch>,
    pub mp_txt: usize,
    pub max_mp: usize,
    pub total_q: usize,
    pub txt_q_len: usize,
    pub total_s: usize,
}

pub fn make_plan(hl: usize, wl: usize, tl: usize, txt_len: usize, shift: bool) -> Result<DitPlan, String> {
    make_plan_heads(hl, wl, tl, txt_len, shift, 20, false)
}

pub fn make_plan_heads(hl: usize, wl: usize, tl: usize, txt_len: usize, shift: bool, heads: usize, global_text: bool) -> Result<DitPlan, String> {
    if hl % 2 != 0 || wl % 2 != 0 {
        return Err("latent dims must be even".into());
    }
    if tl == 0 {
        return Err("temporal latent frames must be >= 1".into());
    }
    let (hp, wp) = (hl / 2, wl / 2);
    let (t, h, w) = (tl as f64, hp as f64, wp as f64);
    let scale = ((45.0 * 80.0) / (h * w)).sqrt();
    let resized_h = (h * scale).round_ties_even();
    let resized_w = (w * scale).round_ties_even();
    let wh = (resized_h / 3.0).ceil();
    let ww = (resized_w / 3.0).ceil();
    let wt = ((t.min(30.0)) / 4.0).ceil();
    let (st, sh, sw, nt, nh, nw);
    if shift {
        st = if wt < t { 0.5 } else { 0.0 };
        sh = if wh < h { 0.5 } else { 0.0 };
        sw = if ww < w { 0.5 } else { 0.0 };
        nt = if st > 0.0 { ((t - st) / wt).ceil() as usize + 1 } else { 1 };
        nh = if sh > 0.0 { ((h - sh) / wh).ceil() as usize + 1 } else { 1 };
        nw = if sw > 0.0 { ((w - sw) / ww).ceil() as usize + 1 } else { 1 };
    } else {
        st = 0.0;
        sh = 0.0;
        sw = 0.0;
        nt = ((t) / wt).ceil() as usize;
        nh = (h / wh).ceil() as usize;
        nw = (w / ww).ceil() as usize;
    }
    let mut tokens = Vec::new();
    let mut wins = Vec::new();
    let mut batches = Vec::new();
    let mut cur_q = 0usize;
    let mut max_mp = 0usize;
    for iw in 0..nw {
        let w_start = (((iw as f64 - sw) * ww) as i32).max(0) as usize;
        let w_end = ((((iw as f64 - sw + 1.0) * ww) as i32).min(wp as i32)).max(0) as usize;
        if w_end <= w_start {
            continue;
        }
        for ih in 0..nh {
            let h_start = (((ih as f64 - sh) * wh) as i32).max(0) as usize;
            let h_end = ((((ih as f64 - sh + 1.0) * wh) as i32).min(hp as i32)).max(0) as usize;
            if h_end <= h_start {
                continue;
            }
            for it in 0..nt {
                let t_start = (((it as f64 - st) * wt) as i32).max(0) as usize;
                let t_end = ((((it as f64 - st + 1.0) * wt) as i32).min(t as i32)).max(0) as usize;
                if t_end <= t_start {
                    continue;
                }
                let dt = t_end - t_start;
                let dh = h_end - h_start;
                let dw = w_end - w_start;
                let nvid = dt * dh * dw;
                let ntok = nvid + txt_len;
                let mp = align128(ntok);
                let tok_start = tokens.len();
                for z in 0..dt {
                    for y in 0..dh {
                        for x in 0..dw {
                            let src = ((t_start + z) * hp + (h_start + y)) * wp + (w_start + x);
                            tokens.push(TokenPlan {
                                src: src as u32,
                                pt: z as i32,
                                ph: y as i32,
                                pw: x as i32,
                                is_txt: 0,
                            });
                        }
                    }
                }
                for j in 0..txt_len {
                    tokens.push(TokenPlan { src: 0, pt: j as i32, ph: 0, pw: 0, is_txt: 1 });
                }
                wins.push(WinMeta {
                    tok_start: tok_start as u32,
                    nvid: nvid as u32,
                    ntok: ntok as u32,
                    mp: mp as u32,
                    dt: dt as u32,
                    dh: dh as u32,
                    dw: dw as u32,
                });
                for _ in 0..heads {
                    batches.push(AttnBatch { q_off: cur_q as u32, s_off: 0, mp: mp as u32, ntok: ntok as u32 });
                    cur_q += mp;
                }
                max_mp = max_mp.max(mp);
            }
        }
    }
    let l = tl * hp * wp;
    let mp = align128(l);
    let mut txt_batches = Vec::new();
    let mut mp_txt = 0usize;
    let mut txt_q_len = 0usize;
    let mut global_tokens = Vec::new();
    if global_text {
        mp_txt = align128(l + txt_len);
        for _ in 0..heads {
            txt_batches.push(AttnBatch { q_off: cur_q as u32, s_off: 0, mp: mp_txt as u32, ntok: (l + txt_len) as u32 });
            cur_q += mp_txt;
        }
        txt_q_len = heads * mp_txt;
        global_tokens.reserve(l);
        for idx in 0..l {
            global_tokens.push(TokenPlan {
                src: idx as u32,
                pt: (idx / (hp * wp)) as i32,
                ph: ((idx / wp) % hp) as i32,
                pw: (idx % wp) as i32,
                is_txt: 0,
            });
        }
    }
    Ok(DitPlan {
        hl,
        wl,
        tl,
        hp,
        wp,
        l,
        mp,
        txt_len,
        tokens,
        global_tokens,
        wins,
        batches,
        txt_batches,
        mp_txt,
        max_mp,
        total_q: cur_q - txt_q_len,
        txt_q_len,
        total_s: 0,
    })
}

fn make_sinusoid(timestep: f32) -> Vec<f32> {
    let half = 128usize;
    let scale = (-(10000f64).ln() / half as f64) as f32;
    let mut out = vec![0f32; 2 * half];
    for i in 0..half {
        let f = ((i as f32) * scale).exp();
        let a = timestep * f;
        out[i] = a.sin();
        out[half + i] = a.cos();
    }
    out
}

fn slot(mods: &Buf, s: usize, dim: usize) -> Buf {
    unsafe { mods.view(s * dim * 2, dim * 2) }
}

pub struct DitOutputs {
    pub tokens: Buf,
    pub dumps: Vec<(usize, Vec<u16>, Vec<u16>)>,
}

impl Dit {
    fn time_embed(&self, ops: &Ops, timestep: f32) -> Result<Buf, String> {
        let dim = self.dim;
        let sin = make_sinusoid(timestep);
        if let (EmbProj::Q8(e_in), EmbProj::Q8(e_hid), EmbProj::Q8(e_out)) = (&self.emb_in, &self.emb_hid, &self.emb_out) {
            let x = ops.ctx.from_bytes(unsafe {
                std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4)
            });
            let e1 = ops.ctx.alloc(dim * 4, false);
            let e2 = ops.ctx.alloc(dim * 4, false);
            let e3 = ops.ctx.alloc(6 * dim * 4, false);
            let emb = ops.ctx.alloc(6 * dim * 2, false);
            ops.matvec_q8_f32(&x, &e_in.wq, &e_in.sc, &e_in.bi, e_in.bias.as_ref(), &e1, dim, 256, 1)?;
            ops.matvec_q8_f32(&e1, &e_hid.wq, &e_hid.sc, &e_hid.bi, e_hid.bias.as_ref(), &e2, dim, dim, 1)?;
            ops.matvec_q8_f32(&e2, &e_out.wq, &e_out.sc, &e_out.bi, e_out.bias.as_ref(), &e3, 6 * dim, dim, 0)?;
            ops.cast_f32_f16(&e3, &emb, 6 * dim)?;
            return Ok(emb);
        }
        // F16/4-bit fallback: sinusoid padded to 128 rows for tensor-op matmuls
        let mut sin_f16 = vec![0u16; 128 * 256];
        for i in 0..256 {
            sin_f16[i] = half_from_f32(sin[i]);
        }
        let x16 = ops.ctx.from_bytes(unsafe { std::slice::from_raw_parts(sin_f16.as_ptr() as *const u8, sin_f16.len() * 2) });
        let e1 = ops.ctx.alloc(128 * dim * 2, false);
        let e2 = ops.ctx.alloc(128 * dim * 2, false);
        let e3 = ops.ctx.alloc(128 * 6 * dim * 2, false);
        let (lin_in, lin_hid, lin_out) = match (&self.emb_in, &self.emb_hid, &self.emb_out) {
            (EmbProj::F16(a), EmbProj::F16(b), EmbProj::F16(c)) => (a, b, c),
            _ => return Err("time_embed F16 path requires F16 emb linear weights".into()),
        };
        ops.linear(&x16, lin_in, 1, 128, &e1, 1)?;
        ops.linear(&e1, lin_hid, 1, 128, &e2, 1)?;
        ops.linear(&e2, lin_out, 1, 128, &e3, 0)?;
        ops.submit()?;
        let raw = e3.as_f16_slice();
        let mut padded = vec![0u16; 6 * dim];
        padded.copy_from_slice(&raw[..6 * dim]);
        let out = ops.ctx.from_bytes(unsafe { std::slice::from_raw_parts(padded.as_ptr() as *const u8, padded.len() * 2) });
        Ok(out)
    }

    /// lat_tok: [L,16] f16 tokens; cond_tok: [L,16]; txt_tok: [align128(txt),5120] f16 zero-padded.
    /// plan0 = unshifted windows, plan1 = shifted windows (chosen per block by blk.shift).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ops: &Ops,
        plan0: &DitPlan,
        plan1: &DitPlan,
        lat_tok: &Buf,
        cond_tok: &Buf,
        txt_tok: &Buf,
        timestep: f32,
        dump_blocks: &[usize],
    ) -> Result<DitOutputs, String> {
        let d = plan0;
        let dim = self.dim;
        let heads = self.heads;
        let qkv_dim = 3 * dim;
        let mlp_dim = self.mlp_dim;
        let l = d.l;
        let mp = d.mp;
        let mt = d.txt_len;
        let mpt = align128(mt);
        static DIT_SUBMIT_EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let dit_submit_every = *DIT_SUBMIT_EVERY.get_or_init(|| {
            std::env::var("SV_DIT_SUBMIT_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        });
        let trace = std::env::var_os("SV_TRACE").is_some();
        let yield_blk = trace
            || dit_submit_every > 0
            || std::env::var("SV_YIELD").map(|v| v != "0").unwrap_or(false);
        if trace {
            eprintln!(
                "[dit] l={l} mp={mp} tl={} max_q={} wins0={} wins1={} batches0={} batches1={}",
                d.tl,
                d.total_q.max(plan1.total_q),
                d.wins.len(),
                plan1.wins.len(),
                d.batches.len(),
                plan1.batches.len()
            );
        }

        let emb = self.time_embed(ops, timestep)?;
        let prof = std::env::var("SV_PROF")
            .or_else(|_| std::env::var("SV_VPROF"))
            .map(|v| v != "0")
            .unwrap_or(false);
        let mk = |ops: &Ops, l: &'static str| -> Result<(), String> {
            if prof {
                crate::prof::mark(ops, l)?;
            }
            Ok(())
        };
        if prof {
            crate::prof::begin()?;
            crate::prof::mark(ops, "embed")?;
        }

        // patchify + vid_in
        let patch = ops.ctx.alloc(mp * 144 * 2, false);
        ops.patchify(lat_tok, cond_tok, &patch, d.tl, d.hl, d.wl, d.hp, d.wp, 144)?;
        mk(ops, "patch")?;
        let (vid16, _) = alloc_tok(&ops.ctx, l, dim);
        ops.linear(&patch, &self.vid_in, l, mp, &vid16, 0)?;
        let (txt16, _) = alloc_tok(&ops.ctx, mt, dim);
        ops.linear(txt_tok, &self.txt_in, mt, mpt, &txt16, 0)?;
        let vid = ops.ctx.alloc(l * dim * 4, false);
        let txt = ops.ctx.alloc(mt * dim * 4, false);
        ops.cast_f16_to_f32(&vid16, &vid, l * dim)?;
        ops.cast_f16_to_f32(&txt16, &txt, mt * dim)?;
        mk(ops, "vid_in")?;

        let mk_bytes = |p: *const u8, n: usize| ops.ctx.from_bytes(unsafe { std::slice::from_raw_parts(p, n) });
        let mk_tok = |p: &DitPlan| mk_bytes(p.tokens.as_ptr() as *const u8, p.tokens.len() * std::mem::size_of::<TokenPlan>());
        let mk_win = |p: &DitPlan| mk_bytes(p.wins.as_ptr() as *const u8, p.wins.len() * std::mem::size_of::<WinMeta>());
        let mk_bat = |p: &DitPlan| mk_bytes(p.batches.as_ptr() as *const u8, p.batches.len() * std::mem::size_of::<AttnBatch>());
        let tokens_b0 = mk_tok(plan0);
        let wins_b0 = mk_win(plan0);
        let batches_b0 = mk_bat(plan0);
        let tokens_b1 = mk_tok(plan1);
        let wins_b1 = mk_win(plan1);
        let batches_b1 = mk_bat(plan1);
        let gtok_b0 = if self.global_text {
            mk_bytes(plan0.global_tokens.as_ptr() as *const u8, plan0.global_tokens.len() * std::mem::size_of::<TokenPlan>())
        } else {
            ops.ctx.alloc(16, true)
        };
        let max_win_q = plan0.total_q.max(plan1.total_q);
        let mp_txt_shared = plan0.mp_txt.max(plan1.mp_txt).max(1);
        let txt_batches_vec: Vec<AttnBatch> = (0..heads)
            .map(|h| AttnBatch {
                q_off: (max_win_q + h * mp_txt_shared) as u32,
                s_off: 0,
                mp: mp_txt_shared as u32,
                ntok: (l + mt) as u32,
            })
            .collect();
        let txt_batches_b0 = if self.global_text {
            mk_bytes(txt_batches_vec.as_ptr() as *const u8, txt_batches_vec.len() * std::mem::size_of::<AttnBatch>())
        } else {
            ops.ctx.alloc(16, true)
        };
        let max_q = (max_win_q + plan0.txt_q_len.max(plan1.txt_q_len)).max(1);
        let max_mp_all_usize = plan0.max_mp.max(plan1.max_mp).max(1);
        let max_mp_all = max_mp_all_usize as u32;
        let max_mp2 = max_mp_all_usize * max_mp_all_usize;
        let total_batches_max = d.batches.len().max(plan1.batches.len()).max(1);
        let max_sb = 512usize << 20;
        let win_chunk = (max_sb / (max_mp2.max(1) * 4)).max(1).min(total_batches_max);
        let txt_mp2 = mp_txt_shared * mp_txt_shared;
        let txt_chunk = (max_sb / (txt_mp2 * 4)).max(1).min(heads.max(1));
        let score_elems = (win_chunk * max_mp2).max(if self.global_text { txt_chunk * txt_mp2 } else { 0 }).max(1);

        // scratch buffers
        let (vid_n, _) = alloc_tok(&ops.ctx, l, dim);
        let (txt_n, _) = alloc_tok(&ops.ctx, mt, dim);
        let vid_n32 = ops.ctx.alloc(l * dim * 4, false);
        let txt_n32 = ops.ctx.alloc(mt * dim * 4, false);
        let (vid_m, _) = alloc_tok(&ops.ctx, l, dim);
        let (txt_m, _) = alloc_tok(&ops.ctx, mt, dim);
        let qkv_vid = ops.ctx.alloc(l * qkv_dim * 2, false);
        let qkv_txt = ops.ctx.alloc(mt * qkv_dim * 2, false);
        let q = ops.ctx.alloc(max_q * HEADDIM * 2, false);
        let k = ops.ctx.alloc(max_q * HEADDIM * 2, false);
        let vt = ops.ctx.alloc(max_q * HEADDIM * 2, false);
        let scores = ops.ctx.alloc(score_elems * 4, false);
        let p = ops.ctx.alloc(score_elems * 2, false);
        let attn_out = ops.ctx.alloc(max_q * HEADDIM * 2, false);
        let (vid_attn, _) = alloc_tok(&ops.ctx, l, dim);
        let (txt_attn, _) = alloc_tok(&ops.ctx, mt, dim);
        let vid_a = ops.ctx.alloc(l * dim * 2, false);
        let txt_a = ops.ctx.alloc(mt * dim * 2, false);
        let gv = ops.ctx.alloc(l * mlp_dim * 2, false);
        let (hv, _) = alloc_tok(&ops.ctx, l, mlp_dim);
        let vid_mlp = ops.ctx.alloc(l * dim * 2, false);
        let gt = ops.ctx.alloc(mt * mlp_dim * 2, false);
        let (ht, _) = alloc_tok(&ops.ctx, mt, mlp_dim);
        let txt_mlp = ops.ctx.alloc(mt * dim * 2, false);
        let mods = ops.ctx.alloc(12 * dim * 2, false);
        let out64 = ops.ctx.alloc(mp * OUT_DIM * 2, false);
        let out_lat = ops.ctx.alloc(d.tl * d.hl * d.wl * 16 * 2, false);
        let opscale = ops.ctx.alloc(dim * 2, false);
        let oshift = ops.ctx.alloc(dim * 2, false);

        let mut dumps = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            let plan = if blk.shift { plan1 } else { plan0 };
            let (tokens_b, wins_b, batches_b) = if blk.shift {
                (&tokens_b1, &wins_b1, &batches_b1)
            } else {
                (&tokens_b0, &wins_b0, &batches_b0)
            };
            let n_win = plan.wins.len() as u32;
            let n_batches = plan.batches.len() as u32;
            ops.build_mod_all(&emb, &blk.params, &mods, dim, 12)?;
            mk(ops, "mod")?;
            let m_vshift = slot(&mods, 0, dim);
            let m_vscale = slot(&mods, 1, dim);
            let m_vgate_a = slot(&mods, 2, dim);
            let m_vshift_m = slot(&mods, 3, dim);
            let m_vscale_m = slot(&mods, 4, dim);
            let m_vgate_m = slot(&mods, 5, dim);
            let m_tshift = slot(&mods, 6, dim);
            let m_tscale = slot(&mods, 7, dim);
            let m_tgate_a = slot(&mods, 8, dim);
            let m_tshift_m = slot(&mods, 9, dim);
            let m_tscale_m = slot(&mods, 10, dim);
            let m_tgate_m = slot(&mods, 11, dim);

            // ---- attention
            ops.rmsnorm_f32(&vid, None, &vid_n32, l, dim, 1e-5)?;
            ops.rmsnorm_f32(&txt, None, &txt_n32, mt, dim, 1e-5)?;
            ops.mod_in_f32(&vid_n32, &m_vscale, &m_vshift, &vid_m, l, dim)?;
            if !blk.is_last {
                ops.mod_in_f32(&txt_n32, &m_tscale, &m_tshift, &txt_m, mt, dim)?;
            } else {
                ops.cast_f32_to_f16(&txt_n32, &txt_n, mt * dim)?;
            }
            mk(ops, "prep")?;
            ops.linear(&vid_m, &blk.qkv_vid, l, mp, &qkv_vid, 0)?;
            let txt_q_in = if blk.is_last { &txt_n } else { &txt_m };
            ops.linear(txt_q_in, &blk.qkv_txt, mt, mpt, &qkv_txt, 0)?;
            mk(ops, "qkv")?;
            ops.attn_prep(
                &qkv_vid,
                &qkv_txt,
                &blk.nq_vid,
                &blk.nk_vid,
                &blk.nq_txt,
                &blk.nk_txt,
                &self.freqs,
                tokens_b,
                wins_b,
                batches_b,
                &q,
                &k,
                &vt,
                heads as u32,
                n_win,
                mt as u32,
                qkv_dim as u32,
                1e-5,
                self.rope_fdim as u32,
                if self.pixel_rope { 1 } else { 0 },
            )?;
            mk(ops, "attn_prep")?;
            let total_b = n_batches as usize;
            let mut b0 = 0usize;
            while b0 < total_b {
                let bn = (total_b - b0).min(win_chunk);
                ops.attn_qk(&q, &k, &scores, batches_b, bn as u32, max_mp_all, b0 as u32)?;
                ops.attn_softmax(&scores, &p, batches_b, bn as u32, max_mp_all, 1.0 / (HEADDIM as f32).sqrt(), b0 as u32)?;
                ops.attn_pv(&p, &vt, &attn_out, batches_b, bn as u32, max_mp_all, b0 as u32)?;
                b0 += bn;
            }
            if self.global_text {
                ops.attn_prep_txt_global(
                    &qkv_vid,
                    &qkv_txt,
                    &blk.nk_vid,
                    &blk.nq_txt,
                    &blk.nk_txt,
                    &gtok_b0,
                    &txt_batches_b0,
                    &q,
                    &k,
                    &vt,
                    heads as u32,
                    l,
                    mt,
                    qkv_dim as u32,
                    dim as u32,
                    1e-5,
                    plan.mp_txt as u32,
                )?;
                let mp_txt_u = mp_txt_shared;
                let mut t0 = 0usize;
                while t0 < heads {
                    let bn = (heads - t0).min(txt_chunk);
                    ops.attn_qk(&q, &k, &scores, &txt_batches_b0, bn as u32, mp_txt_u as u32, t0 as u32)?;
                    ops.attn_softmax(&scores, &p, &txt_batches_b0, bn as u32, mp_txt_u as u32, 1.0 / (HEADDIM as f32).sqrt(), t0 as u32)?;
                    ops.attn_pv(&p, &vt, &attn_out, &txt_batches_b0, bn as u32, mp_txt_u as u32, t0 as u32)?;
                    t0 += bn;
                }
                ops.attn_gather_txt_global(&attn_out, &txt_batches_b0, &txt_attn, heads as u32, mt as u32, dim as u32)?;
            }
            mk(ops, "attn_qk")?;
            mk(ops, "attn_sm")?;
            mk(ops, "attn_pv")?;
            ops.attn_gather_vid(&attn_out, tokens_b, wins_b, batches_b, &vid_attn, heads as u32, n_win)?;
            ops.linear(&vid_attn, &blk.proj_out_vid, l, mp, &vid_a, 0)?;
            ops.gate_add_f32(&vid_a, &m_vgate_a, &vid, &vid, l, dim)?;
            if !blk.is_last {
                if !self.global_text {
                    ops.attn_gather_txt(&attn_out, wins_b, batches_b, &txt_attn, heads as u32, n_win, mt as u32)?;
                }
                ops.linear(&txt_attn, &blk.proj_out_txt, mt, mpt, &txt_a, 0)?;
                ops.gate_add_f32(&txt_a, &m_tgate_a, &txt, &txt, mt, dim)?;
            }
            mk(ops, "proj")?;

            // ---- mlp vid
            ops.rmsnorm_f32(&vid, None, &vid_n32, l, dim, 1e-5)?;
            ops.mod_in_f32(&vid_n32, &m_vscale_m, &m_vshift_m, &vid_m, l, dim)?;
            if let Some(g) = &blk.mlp_gate_vid {
                ops.linear(&vid_m, g, l, mp, &gv, 1)?;
                ops.linear_mul(&vid_m, &blk.mlp_in_vid, l, mp, &hv, 0, &gv)?;
            } else {
                ops.linear(&vid_m, &blk.mlp_in_vid, l, mp, &hv, 2)?;
            }
            ops.linear(&hv, &blk.mlp_out_vid, l, mp, &vid_mlp, 0)?;
            ops.gate_add_f32(&vid_mlp, &m_vgate_m, &vid, &vid, l, dim)?;
            mk(ops, "mlp_v")?;

            // ---- mlp txt
            if !blk.is_last {
                ops.rmsnorm_f32(&txt, None, &txt_n32, mt, dim, 1e-5)?;
                ops.mod_in_f32(&txt_n32, &m_tscale_m, &m_tshift_m, &txt_m, mt, dim)?;
                if let Some(g) = &blk.mlp_gate_txt {
                    ops.linear(&txt_m, g, mt, mpt, &gt, 1)?;
                    ops.linear_mul(&txt_m, &blk.mlp_in_txt, mt, mpt, &ht, 0, &gt)?;
                } else {
                    ops.linear(&txt_m, &blk.mlp_in_txt, mt, mpt, &ht, 2)?;
                }
                ops.linear(&ht, &blk.mlp_out_txt, mt, mpt, &txt_mlp, 0)?;
                ops.gate_add_f32(&txt_mlp, &m_tgate_m, &txt, &txt, mt, dim)?;
            }
            mk(ops, "mlp_t")?;

            if dump_blocks.contains(&bi) {
                ops.submit()?;
                let v = &vid.as_f32_slice()[..l * dim];
                let t = &txt.as_f32_slice()[..mt * dim];
                dumps.push((bi, v.iter().map(|&f| half_from_f32(f)).collect(), t.iter().map(|&f| half_from_f32(f)).collect()));
            } else if yield_blk {
                if dit_submit_every == 0 || (bi + 1) % dit_submit_every == 0 {
                    let t0 = std::time::Instant::now();
                    ops.submit()?;
                    if trace {
                        eprintln!("[dit] block {bi} submit {:.3}s", t0.elapsed().as_secs_f64());
                    }
                }
            }
        }

        // ---- output ada / direct
        if self.use_output_ada {
            ops.rmsnorm_f32(&vid, self.out_norm.as_ref(), &vid_n32, l, dim, 1e-5)?;
            ops.build_mod(&emb, self.out_scale.as_ref().unwrap(), &opscale, dim, 0, 1)?;
            ops.build_mod(&emb, self.out_shift.as_ref().unwrap(), &oshift, dim, 0, 0)?;
            ops.mod_in_f32(&vid_n32, &opscale, &oshift, &vid_m, l, dim)?;
            ops.linear(&vid_m, &self.out_proj, l, mp, &out64, 0)?;
        } else {
            ops.cast_f32_to_f16(&vid, &vid16, l * dim)?;
            ops.linear(&vid16, &self.out_proj, l, mp, &out64, 0)?;
        }
        ops.unpatchify(&out64, &out_lat, d.tl, d.hp, d.wp)?;
        mk(ops, "out")?;
        if prof {
            crate::prof::end("dit");
        }

        Ok(DitOutputs { tokens: out_lat, dumps })
    }
}
