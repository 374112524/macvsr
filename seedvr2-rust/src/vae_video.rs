//! SeedVR2 video VAE (T>1, causal 3D conv, temporal slicing with memory state).

use crate::metal::Buf;
use crate::prof::{begin as vprof_begin, end as vprof_end, mark as vmark};
use std::sync::OnceLock;

fn prof_detail() -> bool {
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| std::env::var("SV_PROF_DETAIL").map(|v| v != "0").unwrap_or(false))
}
/// How often the VAE pass flushes its Metal buffer pool to bound the per-command-buffer
/// working set. 0 = disabled (tiling path already bounds it). Set by the video pipeline
/// when VAE tiling is off so full-resolution passes don't OOM; SV_FLUSH_EVERY overrides
/// for experiments. N=2 is the measured sweet spot (1080p no-tiling, ~15.8s, bit-exact).
static FLUSH_EVERY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FLUSH_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set the VAE pool-flush granularity (0 disables). Called once per video restore.
pub fn set_vae_flush_every(n: usize) {
    FLUSH_EVERY.store(n, std::sync::atomic::Ordering::Relaxed);
    FLUSH_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
}

fn flush_every() -> usize {
    static ENV: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(n) = *ENV.get_or_init(|| {
        std::env::var("SV_FLUSH_EVERY").ok().and_then(|v| v.parse().ok())
    }) {
        return n;
    }
    FLUSH_EVERY.load(std::sync::atomic::Ordering::Relaxed)
}

/// GroupNorm stats dispatch controlled by SV_GN_SLICE_FRAMES=N (default 1).
/// N=1: per-frame [frames][2*groups] (ComfyUI semantics, sliced == full-pass bit-exact).
/// 1<N<frames: one affine per N-frame window; N>=frames: legacy whole-slice affine.
/// Causal VAE slicing is always used, so this knob cannot bypass the memory budget.
fn gn_stats_for(
    ops: &Ops,
    x: &Buf,
    stats: &Buf,
    frames: usize,
    elems: usize,
    ch: usize,
    groups: u32,
    eps: f32,
) -> Result<(), String> {
    let window = gn_slice_frames();
    if window >= frames {
        ops.gn_stats(x, stats, frames * elems, ch, groups, eps)
    } else {
        ops.gn_video_stats(x, stats, frames, elems, ch, groups, window, eps)
    }
}

fn gn_stats_bytes(frames: usize) -> usize {
    let window = gn_slice_frames();
    ((frames + window - 1) / window) * 32 * 2 * 4
}

/// Submit the open Metal command buffer every N VAE ops without flushing the
/// buffer pool. Breaks encoder retention of already-dropped temporaries (the
/// ~12 GiB gap between phys_footprint and mem_live) while keeping the warm pool.
/// Default 8 (measured ~0% speed cost, -8.6 GiB real footprint, bit-exact).
/// Set SV_VAE_SUBMIT_EVERY=0 to disable for A/B.
pub fn vae_submit_every() -> usize {
    static ENV: OnceLock<usize> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("SV_VAE_SUBMIT_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    })
}
static SUBMIT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn vmark_d(ops: &Ops, label: &'static str) -> Result<(), String> {
    let n = flush_every();
    if n > 0 {
        let c = FLUSH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if c % n == 0 {
            ops.submit()?;
            ops.ctx.flush_pool();
        }
        return Ok(());
    }
    let se = vae_submit_every();
    if se > 0 {
        let c = SUBMIT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if c % se == 0 {
            ops.submit()?;
        }
    }
    if prof_detail() { vmark(ops, label) } else { Ok(()) }
}
use crate::ops::*;
use std::rc::Rc;

const SCALE_9152: f32 = 0.9152;

fn scale_9152_f16() -> f32 {
    half_to_f32(half_from_f32(SCALE_9152))
}

#[derive(Clone, Copy, PartialEq)]
enum MState {
    Disabled,
    Init,
    Active,
}

struct ResnetV {
    out_ch: usize,
    norm1_w: Buf,
    norm1_b: Buf,
    norm2_w: Buf,
    norm2_b: Buf,
    conv1: Conv3W,
    conv2: Conv3W,
    shortcut: Option<Linear>,
}

struct AttnV {
    gn_w: Buf,
    gn_b: Buf,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

struct DownBlockV {
    resnets: Vec<ResnetV>,
    down: Option<Conv3W>,
}

struct UpsampleV {
    upscale: Linear,
    conv: Conv3W,
    tf: usize,
}

struct UpBlockV {
    resnets: Vec<ResnetV>,
    up: Option<UpsampleV>,
}

struct EncoderV {
    conv_in: Conv3W,
    down: Vec<DownBlockV>,
    mid_res0: ResnetV,
    mid_attn: AttnV,
    mid_res1: ResnetV,
    norm_out_w: Buf,
    norm_out_b: Buf,
    conv_out: Conv3W,
}

struct DecoderV {
    conv_in: Conv3W,
    mid_res0: ResnetV,
    mid_attn: AttnV,
    mid_res1: ResnetV,
    up: Vec<UpBlockV>,
    norm_out_w: Buf,
    norm_out_b: Buf,
    conv_out: Conv3W,
}

pub struct VaeVideo {
    enc: EncoderV,
    dec: DecoderV,
}

fn load_conv3_any(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    cout: usize,
    cin: usize,
    kt: usize,
    temps: &mut Vec<Buf>,
) -> Result<Conv3W, String> {
    let im2col = std::env::var("SV_VAE_IM2COL").map(|v| v != "0").unwrap_or(false);
    if im2col {
        load_conv3_linear(ops, shards, name, cout, cin, kt, temps)
    } else {
        load_conv3_direct(ops, shards, name, cout, cin, kt, temps)
    }
}

fn load_resnet_v(
    ops: &Ops,
    shards: &Shards,
    prefix: &str,
    cin: usize,
    cout: usize,
    temps: &mut Vec<Buf>,
) -> Result<ResnetV, String> {
    let norm1_w = load_vec_f16(ops, shards, &format!("{prefix}.norm1.weight"), cin)?;
    let norm1_b = load_vec_f16(ops, shards, &format!("{prefix}.norm1.bias"), cin)?;
    let norm2_w = load_vec_f16(ops, shards, &format!("{prefix}.norm2.weight"), cout)?;
    let norm2_b = load_vec_f16(ops, shards, &format!("{prefix}.norm2.bias"), cout)?;
    let conv1 = load_conv3_any(ops, shards, &format!("{prefix}.conv1"), cout, cin, 3, temps)?;
    let conv2 = load_conv3_any(ops, shards, &format!("{prefix}.conv2"), cout, cout, 3, temps)?;
    let shortcut = if cin != cout {
        Some(load_dense_f16(
            ops,
            shards,
            &format!("{prefix}.conv_shortcut"),
            cout,
            cin,
            temps,
        )?)
    } else {
        None
    };
    Ok(ResnetV {
        out_ch: cout,
        norm1_w,
        norm1_b,
        norm2_w,
        norm2_b,
        conv1,
        conv2,
        shortcut,
    })
}

fn load_attn_v(
    ops: &Ops,
    shards: &Shards,
    prefix: &str,
    temps: &mut Vec<Buf>,
) -> Result<AttnV, String> {
    let ch = 512usize;
    Ok(AttnV {
        gn_w: load_vec_f16(ops, shards, &format!("{prefix}.group_norm.weight"), ch)?,
        gn_b: load_vec_f16(ops, shards, &format!("{prefix}.group_norm.bias"), ch)?,
        to_q: load_linear(ops, shards, &format!("{prefix}.to_q"), ch, ch, temps)?,
        to_k: load_linear(ops, shards, &format!("{prefix}.to_k"), ch, ch, temps)?,
        to_v: load_linear(ops, shards, &format!("{prefix}.to_v"), ch, ch, temps)?,
        to_out: load_linear(ops, shards, &format!("{prefix}.to_out.0"), ch, ch, temps)?,
    })
}

impl VaeVideo {
    pub fn load(ops: &Ops, shards: &mut Shards, w8_enc: bool, w8_dec: bool) -> Result<VaeVideo, String> {
        shards.prepare_raw(ops)?;
        let mut temps: Vec<Buf> = Vec::new();
        ops.set_w8(w8_enc);
        // encoder
        let enc_in = load_conv3_linear(ops, shards, "encoder.conv_in", 128, 3, 3, &mut temps)?;
        let enc_ch = [128usize, 256, 512, 512];
        let mut down = Vec::new();
        let mut cin = 128usize;
        for (bi, &cout) in enc_ch.iter().enumerate() {
            let mut resnets = Vec::new();
            for ri in 0..2 {
                let inc = if ri == 0 { cin } else { cout };
                resnets.push(load_resnet_v(
                    ops,
                    shards,
                    &format!("encoder.down_blocks.{bi}.resnets.{ri}"),
                    inc,
                    cout,
                    &mut temps,
                )?);
            }
            let down_conv = if bi < 3 {
                let kt = if bi == 0 { 1 } else { 3 };
                Some(load_conv3_linear(
                    ops,
                    shards,
                    &format!("encoder.down_blocks.{bi}.downsamplers.0.conv"),
                    cout,
                    cout,
                    kt,
                    &mut temps,
                )?)
            } else {
                None
            };
            down.push(DownBlockV { resnets, down: down_conv });
            cin = cout;
        }
        let enc_mid_res0 = load_resnet_v(ops, shards, "encoder.mid_block.resnets.0", 512, 512, &mut temps)?;
        let enc_mid_attn = load_attn_v(ops, shards, "encoder.mid_block.attentions.0", &mut temps)?;
        let enc_mid_res1 = load_resnet_v(ops, shards, "encoder.mid_block.resnets.1", 512, 512, &mut temps)?;
        let enc_norm_w = load_vec_f16(ops, shards, "encoder.conv_norm_out.weight", 512)?;
        let enc_norm_b = load_vec_f16(ops, shards, "encoder.conv_norm_out.bias", 512)?;
        let enc_out = load_conv3_any(ops, shards, "encoder.conv_out", 32, 512, 3, &mut temps)?;

        // decoder
        ops.set_w8(w8_dec);
        let dec_in = load_conv3_any(ops, shards, "decoder.conv_in", 512, 16, 3, &mut temps)?;
        let dec_mid_res0 = load_resnet_v(ops, shards, "decoder.mid_block.resnets.0", 512, 512, &mut temps)?;
        let dec_mid_attn = load_attn_v(ops, shards, "decoder.mid_block.attentions.0", &mut temps)?;
        let dec_mid_res1 = load_resnet_v(ops, shards, "decoder.mid_block.resnets.1", 512, 512, &mut temps)?;
        let dec_ch = [512usize, 512, 256, 128];
        let mut up = Vec::new();
        let mut cin = 512usize;
        for (bi, &cout) in dec_ch.iter().enumerate() {
            let mut resnets = Vec::new();
            for ri in 0..3 {
                let inc = if ri == 0 { cin } else { cout };
                resnets.push(load_resnet_v(
                    ops,
                    shards,
                    &format!("decoder.up_blocks.{bi}.resnets.{ri}"),
                    inc,
                    cout,
                    &mut temps,
                )?);
            }
            let upblock = if bi < 3 {
                let tf = if bi < 2 { 2 } else { 1 };
                let upscale = load_dense_f16(
                    ops,
                    shards,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv"),
                    4 * tf * cout,
                    cout,
                    &mut temps,
                )?;
                let conv = load_conv3_any(
                    ops,
                    shards,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                    cout,
                    cout,
                    3,
                    &mut temps,
                )?;
                Some(UpsampleV { upscale, conv, tf })
            } else {
                None
            };
            up.push(UpBlockV { resnets, up: upblock });
            cin = cout;
        }
        let dec_norm_w = load_vec_f16(ops, shards, "decoder.conv_norm_out.weight", 128)?;
        let dec_norm_b = load_vec_f16(ops, shards, "decoder.conv_norm_out.bias", 128)?;
        let dec_out = load_conv3_any(ops, shards, "decoder.conv_out", 3, 128, 3, &mut temps)?;

        ops.set_w8(false);
        ops.submit()?;
        shards.clear_raw(ops);
        drop(temps);
        Ok(VaeVideo {
            enc: EncoderV {
                conv_in: enc_in,
                down,
                mid_res0: enc_mid_res0,
                mid_attn: enc_mid_attn,
                mid_res1: enc_mid_res1,
                norm_out_w: enc_norm_w,
                norm_out_b: enc_norm_b,
                conv_out: enc_out,
            },
            dec: DecoderV {
                conv_in: dec_in,
                mid_res0: dec_mid_res0,
                mid_attn: dec_mid_attn,
                mid_res1: dec_mid_res1,
                up,
                norm_out_w: dec_norm_w,
                norm_out_b: dec_norm_b,
                conv_out: dec_out,
            },
        })
    }

    fn reset_memories(&self) {
        fn rst(r: &ResnetV) {
            *r.conv1.memory.borrow_mut() = None;
            *r.conv2.memory.borrow_mut() = None;
        }
        fn rst_enc(e: &EncoderV) {
            *e.conv_in.memory.borrow_mut() = None;
            for b in &e.down {
                for r in &b.resnets {
                    rst(r);
                }
                if let Some(d) = &b.down {
                    *d.memory.borrow_mut() = None;
                }
            }
            rst(&e.mid_res0);
            rst(&e.mid_res1);
            *e.conv_out.memory.borrow_mut() = None;
        }
        fn rst_dec(d: &DecoderV) {
            *d.conv_in.memory.borrow_mut() = None;
            rst(&d.mid_res0);
            rst(&d.mid_res1);
            for b in &d.up {
                for r in &b.resnets {
                    rst(r);
                }
                if let Some(u) = &b.up {
                    *u.conv.memory.borrow_mut() = None;
                }
            }
            *d.conv_out.memory.borrow_mut() = None;
        }
        rst_enc(&self.enc);
        rst_dec(&self.dec);
    }

    fn attention_frame(&self, ops: &Ops, x: &Buf, aw: &AttnV, ntok: usize) -> Result<Buf, String> {
        let ch = 512usize;
        let mp = align128(ntok);
        let (norm, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.groupnorm(x, &aw.gn_w, &aw.gn_b, &norm, ntok, ch, 32, 1e-6)?;
        let (q, _) = alloc_tok(&ops.ctx, ntok, ch);
        let (k, _) = alloc_tok(&ops.ctx, ntok, ch);
        let (v, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.linear(&norm, &aw.to_q, ntok, mp, &q, 0)?;
        ops.linear(&norm, &aw.to_k, ntok, mp, &k, 0)?;
        ops.linear(&norm, &aw.to_v, ntok, mp, &v, 0)?;
        let vt = ops.ctx.alloc(512 * mp * 2, true);
        ops.transpose_vt(&v, &vt, ntok, 512, mp)?;
        let scale = 1.0f32 / 22.627416997969522;
        // scores/p are O(mp^2) in the key dimension. Process the query rows in
        // bounded chunks so the quadratic buffers stay small (a 2x pass without
        // tiling has ntok~26k, which would otherwise need ~2.7 GB at once). Each
        // query row's softmax and PV output are independent of the others, so the
        // chunked result is identical to the single-shot one.
        const CHUNK: usize = 4096;
        let (o, _) = alloc_tok(&ops.ctx, ntok, ch);
        let mut r0 = 0usize;
        while r0 < mp {
            let rows = (mp - r0).min(CHUNK);
            let scores = ops.ctx.alloc(rows * mp * 4, false);
            let qv = unsafe { q.view(r0 * ch * 2, rows * ch * 2) };
            ops.vae_qk(&qv, &k, &scores, rows, mp)?;
            let p = ops.ctx.alloc(rows * mp * 2, false);
            ops.vae_softmax(&scores, &p, rows, mp, ntok, scale)?;
            let ov = unsafe { o.view(r0 * ch * 2, rows * ch * 2) };
            ops.vae_pv(&p, &vt, &ov, rows, mp, ntok)?;
            r0 += rows;
        }
        let (proj, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.linear(&o, &aw.to_out, ntok, mp, &proj, 0)?;
        let (out, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.add(&proj, x, &out, ntok * ch)?;
        Ok(out)
    }

    fn attention_v(
        &self,
        ops: &Ops,
        x: &Buf,
        aw: &AttnV,
        h: usize,
        w: usize,
        t: usize,
    ) -> Result<Buf, String> {
        let ntok = h * w;
        let (out, _) = alloc_tok(&ops.ctx, t * ntok, 512);
        for f in 0..t {
            let xf = unsafe { x.view(f * ntok * 512 * 2, ntok * 512 * 2) };
            let of = self.attention_frame(ops, &xf, aw, ntok)?;
            let n = ntok * 512;
            let dst = unsafe { out.view(f * n * 2, n * 2) };
            ops.copy_f16(&of, &dst, n)?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3_direct_inter_fwd(
        &self,
        ops: &Ops,
        conv: &Conv3W,
        x: &Buf,
        norm: Option<(&Buf, &Buf, &Buf)>,
        h: usize,
        w: usize,
        t: usize,
        state: MState,
        resid: Option<&Buf>,
    ) -> Result<Buf, String> {
        let cin = conv.cin;
        let cout = conv.cout;
        let kt = conv.kt;
        let mp = align128(w);
        let frame_halves = (h + 2) * (mp + 2) * cin;
        let m_mem = if kt > 1 { kt - 1 } else { 0 };
        let mut mref = conv.memory.borrow_mut();
        if m_mem > 0 && state != MState::Disabled {
            let need = m_mem * frame_halves * 2;
            let ok = matches!(&*mref, Some(ms) if ms.m >= m_mem && ms.frame_halves >= frame_halves
                && ms.cur.as_ref().map_or(false, |b| b.bytes() >= need));
            if !ok {
                let b = ops.ctx.alloc(need, false);
                *mref = Some(MemState { cur: Some(b), alt: None, m: m_mem, frame_halves, swap: false });
            }
        }
        let mem_frames = if state == MState::Active && m_mem > 0 { m_mem } else { 0 };
        let ttot = mem_frames + t;
        let pad_bytes = ttot * frame_halves * 2;
        let pad = ops.ctx.alloc(pad_bytes, false);
        {
            let mem_buf: Option<&Buf> = if mem_frames > 0 {
                mref.as_ref().and_then(|ms| ms.cur.as_ref())
            } else {
                None
            };
            let (nw, nb, nst) = match norm {
                Some((gw, gb, st)) => (Some(gw), Some(gb), Some(st)),
                None => (None, None, None),
            };
            ops.pad_video_inter(x, nw, nb, nst, mem_buf, &pad, h, w, cin, mp, t, ttot, mem_frames, 32)?;
        }
        let m = t * h * w;
        let (out, _) = alloc_tok(&ops.ctx, m, cout);
        {
            let wt = conv.wtaps.as_deref().ok_or("conv3_inter missing wtaps")?;
            ops.conv3d_direct_inter(
                &pad,
                None,
                wt,
                conv.bias.as_deref(),
                &out,
                resid,
                h,
                w,
                cin,
                cout,
                conv.npad,
                mp,
                t,
                t,
                mem_frames,
                false,
                0,
                kt,
            )?;
        }
        let plabel = match (cin, cout) {
            (512, 512) => "cv_512_512",
            (512, 256) => "cv_512_256",
            (256, 256) => "cv_256_256",
            (256, 128) => "cv_256_128",
            (128, 128) => "cv_128_128",
            (128, 3) => "cv_128_3",
            _ => "cv_other",
        };
        vmark_d(ops, plabel)?;
        if m_mem > 0 && state != MState::Disabled {
            let ms = mref.as_mut().unwrap();
            let mem = ms.cur.as_ref().ok_or("conv3_inter memory missing")?;
            ops.conv3d_inter_mem(&pad, mem, h, w, cin, mp, ttot, m_mem)?;
            ms.swap = false;
        }
        Ok(out)
    }

    /// W8A8 direct conv3d: per-token int8 activations + per-output-channel int8 weights.
    #[allow(clippy::too_many_arguments)]
    fn conv3_direct_w8_fwd(
        &self,
        ops: &Ops,
        conv: &Conv3W,
        x: &Buf,
        norm: Option<(&Buf, &Buf, &Buf)>,
        h: usize,
        w: usize,
        t: usize,
        state: MState,
        resid: Option<&Buf>,
    ) -> Result<Buf, String> {
        let cin = conv.cin;
        let cout = conv.cout;
        let kt = conv.kt;
        let mp = align128(w);
        let row_tokens = mp + 2;
        let frame_bytes = (h + 2) * row_tokens * cin;
        let frame_s = (h + 2) * row_tokens;
        let padq = ops.ctx.alloc(t * frame_bytes, false);
        let psa = ops.ctx.alloc(t * frame_s * 4, false);
        if let Some((gw, gb, st)) = norm {
            ops.pad_video_q8(x, Some(gw), Some(gb), Some(st), &padq, &psa, h, w, cin, mp, t, 32, true)?;
        } else {
            ops.pad_video_q8(x, None, None, None, &padq, &psa, h, w, cin, mp, t, 32, false)?;
        }
        vmark_d(ops, "pad")?;
        let m = t * h * w;
        let (out, _) = alloc_tok(&ops.ctx, m, cout);
        let m_mem = if kt > 1 { kt - 1 } else { 0 };
        let mut mref = conv.memory.borrow_mut();
        let frame_halves = frame_bytes;
        if m_mem > 0 && state != MState::Disabled {
            let need = m_mem * (frame_bytes + frame_s * 4);
            let ok = matches!(&*mref, Some(ms) if ms.m >= m_mem && ms.frame_halves >= frame_halves
                && ms.cur.as_ref().map_or(false, |b| b.bytes() >= need));
            if !ok {
                let b = ops.ctx.alloc(need, false);
                *mref = Some(MemState { cur: Some(b), alt: None, m: m_mem, frame_halves, swap: false });
            }
        }
        let mem_frames = if state == MState::Active && m_mem > 0 { m_mem } else { 0 };
        let causal_pad = if mem_frames > 0 { 0 } else { kt.saturating_sub(1) };
        let swap = mref.as_ref().map(|ms| ms.swap).unwrap_or(false);
        {
            let memq_v;
            let msa_v;
            let (memq, msa): (Option<&Buf>, Option<&Buf>) = if mem_frames > 0 {
                let ms = mref.as_ref().ok_or("conv3_w8 memory missing")?;
                let mb = ms.cur.as_ref().ok_or("conv3_w8 memory missing")?;
                memq_v = unsafe { mb.view(0, m_mem * frame_bytes) };
                msa_v = unsafe { mb.view(m_mem * frame_bytes, m_mem * frame_s * 4) };
                (Some(&memq_v), Some(&msa_v))
            } else {
                (None, None)
            };
            let wt = conv.wtaps.as_deref().ok_or("conv3_w8 missing wtaps")?;
            let wsc = conv.wsc.as_deref().ok_or("conv3_w8 missing wsc")?;
            ops.conv3d_direct_w8(
                &padq,
                &psa,
                memq,
                msa,
                wt,
                wsc,
                conv.bias.as_deref(),
                &out,
                resid,
                h,
                w,
                cin,
                cout,
                conv.npad,
                mp,
                t,
                t,
                mem_frames,
                swap,
                causal_pad,
                kt,
            )?;
        }
        let clabel: &'static str = match (cin, cout, kt) {
            (512, 512, 3) => "w8_512_512",
            (512, 256, 3) => "w8_512_256",
            (256, 256, 3) => "w8_256_256",
            (256, 128, 3) => "w8_256_128",
            (128, 128, 3) => "w8_128_128",
            _ => "w8_conv",
        };
        vmark_d(ops, clabel)?;
        if m_mem > 0 && state != MState::Disabled {
            let ms = mref.as_mut().unwrap();
            let mem = ms.cur.as_ref().ok_or("conv3_w8 memory missing")?;
            let copy_frame = |src_frame: usize, dst_slot: usize| -> Result<(), String> {
                let sv = unsafe { padq.view(src_frame * frame_bytes, frame_bytes) };
                let dv = unsafe { mem.view(dst_slot * frame_bytes, frame_bytes) };
                ops.copy_f16(&sv, &dv, frame_bytes / 2)?;
                let ssv = unsafe { psa.view(src_frame * frame_s * 4, frame_s * 4) };
                let dsv = unsafe { mem.view(m_mem * frame_bytes + dst_slot * frame_s * 4, frame_s * 4) };
                ops.copy_f16(&ssv, &dsv, frame_s * 2)?;
                Ok(())
            };
            if m_mem == 1 {
                copy_frame(t - 1, 0)?;
                ms.swap = false;
            } else if m_mem == 2 {
                if t >= 2 {
                    copy_frame(t - 2, 0)?;
                    copy_frame(t - 1, 1)?;
                    ms.swap = false;
                } else if state == MState::Active {
                    let target = if ms.swap { 1usize } else { 0usize };
                    copy_frame(0, target)?;
                    ms.swap = !ms.swap;
                } else {
                    copy_frame(0, 0)?;
                    copy_frame(0, 1)?;
                    ms.swap = false;
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3_direct_fwd(
        &self,
        ops: &Ops,
        conv: &Conv3W,
        x: &Buf,
        norm: Option<(&Buf, &Buf, &Buf)>,
        h: usize,
        w: usize,
        t: usize,
        state: MState,
        resid: Option<&Buf>,
    ) -> Result<Buf, String> {
        if conv.w8 {
            return self.conv3_direct_w8_fwd(ops, conv, x, norm, h, w, t, state, resid);
        }
        let cin = conv.cin;
        let cout = conv.cout;
        let kt = conv.kt;
        let mp = align128(w);
        let frame_halves = (h + 2) * (mp + 2) * cin;
        let pad_bytes = t * frame_halves * 2;
        let pad = ops.ctx.alloc(pad_bytes, false);
        if let Some((gw, gb, st)) = norm {
            ops.pad_video_gn(x, gw, gb, st, &pad, h, w, cin, mp, t, 32)?;
        } else {
            ops.pad_video(x, &pad, h, w, cin, mp, t)?;
        }
        vmark_d(ops, "pad")?;
        let m = t * h * w;
        let (out, _) = alloc_tok(&ops.ctx, m, cout);
        let m_mem = if kt > 1 { kt - 1 } else { 0 };
        let mut mref = conv.memory.borrow_mut();
        if m_mem > 0 && state != MState::Disabled {
            let need = m_mem * frame_halves * 2;
            let ok = matches!(&*mref, Some(ms) if ms.m >= m_mem && ms.frame_halves >= frame_halves
                && ms.cur.as_ref().map_or(false, |b| b.bytes() >= need));
            if !ok {
                let b = ops.ctx.alloc(need, false);
                *mref = Some(MemState { cur: Some(b), alt: None, m: m_mem, frame_halves, swap: false });
            }
        }
        let mem_frames = if state == MState::Active && m_mem > 0 { m_mem } else { 0 };
        let causal_pad = if mem_frames > 0 { 0 } else { kt.saturating_sub(1) };
        let swap = mref.as_ref().map(|ms| ms.swap).unwrap_or(false);
        {
            let mem_buf: Option<&Buf> = if mem_frames > 0 {
                mref.as_ref().and_then(|ms| ms.cur.as_ref())
            } else {
                None
            };
            let wt = conv.wtaps.as_deref().ok_or("conv3_direct missing wtaps")?;
            ops.conv3d_direct(
                &pad,
                mem_buf,
                wt,
                conv.bias.as_deref(),
                &out,
                resid,
                h,
                w,
                cin,
                cout,
                conv.npad,
                mp,
                t,
                t,
                mem_frames,
                swap,
                causal_pad,
                kt,
            )?;
        }
        let clabel: &'static str = match (cin, cout, kt) {
            (16, 512, _) => "cv16_512",
            (512, 512, 3) => "cv512_512",
            (512, 256, 3) => "cv512_256",
            (256, 256, 3) => "cv256_256",
            (256, 128, 3) => "cv256_128",
            (128, 128, 3) => "cv128_128",
            (128, 3, _) => "cv128_3",
            _ => "conv",
        };
        vmark_d(ops, clabel)?;
        if m_mem > 0 && state != MState::Disabled {
            let ms = mref.as_mut().unwrap();
            let mem = ms.cur.as_ref().ok_or("conv3_direct memory missing")?;
            if m_mem == 1 {
                let sv = unsafe { pad.view((t - 1) * frame_halves * 2, frame_halves * 2) };
                let dv = unsafe { mem.view(0, frame_halves * 2) };
                ops.copy_f16(&sv, &dv, frame_halves)?;
                ms.swap = false;
            } else if m_mem == 2 {
                if t >= 2 {
                    let sv0 = unsafe { pad.view((t - 2) * frame_halves * 2, frame_halves * 2) };
                    let dv0 = unsafe { mem.view(0, frame_halves * 2) };
                    ops.copy_f16(&sv0, &dv0, frame_halves)?;
                    let sv1 = unsafe { pad.view((t - 1) * frame_halves * 2, frame_halves * 2) };
                    let dv1 = unsafe { mem.view(frame_halves * 2, frame_halves * 2) };
                    ops.copy_f16(&sv1, &dv1, frame_halves)?;
                    ms.swap = false;
                } else if state == MState::Active {
                    let target = if ms.swap { 1usize } else { 0usize };
                    let sv = unsafe { pad.view(0, frame_halves * 2) };
                    let dv = unsafe { mem.view(target * frame_halves * 2, frame_halves * 2) };
                    ops.copy_f16(&sv, &dv, frame_halves)?;
                    ms.swap = !ms.swap;
                } else {
                    let sv = unsafe { pad.view(0, frame_halves * 2) };
                    let dv0 = unsafe { mem.view(0, frame_halves * 2) };
                    ops.copy_f16(&sv, &dv0, frame_halves)?;
                    let dv1 = unsafe { mem.view(frame_halves * 2, frame_halves * 2) };
                    ops.copy_f16(&sv, &dv1, frame_halves)?;
                    ms.swap = false;
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3_im2col_fwd(
        &self,
        ops: &Ops,
        conv: &Conv3W,
        x: &Buf,
        h: usize,
        w: usize,
        tin: usize,
        sh: usize,
        sw: usize,
        ph: i32,
        pw: i32,
        st_t: usize,
        state: MState,
        tout: usize,
        hout: usize,
        wout: usize,
    ) -> Result<Buf, String> {
        let cin = conv.cin;
        let kt = conv.kt;
        let cout = conv.cout;
        let lin = conv.lin.as_ref().ok_or("conv3_im2col missing linear")?;
        let kpad = lin.kp as usize;
        let m_mem = if kt > st_t { kt - st_t } else { 0 };
        let frame_halves = h * w * cin;
        let mut mref = conv.memory.borrow_mut();
        if m_mem > 0 && state != MState::Disabled {
            let need = m_mem * frame_halves * 2;
            let ok = matches!(&*mref, Some(ms) if ms.m >= m_mem && ms.frame_halves >= frame_halves
                && ms.cur.as_ref().map_or(false, |b| b.bytes() >= need));
            if !ok {
                let b = ops.ctx.alloc(need, false);
                *mref = Some(MemState { cur: Some(b), alt: None, m: m_mem, frame_halves, swap: false });
            }
        }
        let mem_frames = if state == MState::Active && m_mem > 0 { m_mem } else { 0 };
        let causal_pad = if mem_frames > 0 { 0 } else { kt.saturating_sub(1) };
        let m = tout * hout * wout;
        let (out, _) = alloc_tok(&ops.ctx, m, cout);
        const CHUNK_BYTES: usize = 256 << 20;
        let row_bytes = kpad * 2;
        let max_tokens = ((CHUNK_BYTES / row_bytes) / 128 * 128).max(128).min(16384);
        let first_cm = m.min(max_tokens);
        let cmp_max = align128(first_cm);
        let scratch = ops.ctx.alloc(cmp_max * kpad * 2, false);
        let mem_buf = if mem_frames > 0 {
            mref.as_ref().and_then(|ms| ms.cur.as_ref())
        } else {
            None
        };
        let swap = mref.as_ref().map(|ms| ms.swap).unwrap_or(false);
        let mut t0 = 0usize;
        while t0 < m {
            let cm = (m - t0).min(max_tokens);
            let cmp = align128(cm);
            let p = Im2col3dArgsP {
                h,
                w,
                cin,
                kt,
                kpad,
                hout,
                wout,
                sh,
                sw,
                ph,
                pw,
                st_t,
                tin,
                tout,
                mem_frames,
                mem_swap: swap,
                causal_pad,
                mp: cmp,
                tok0: t0,
            };
            ops.im2col3d(x, mem_buf, &scratch, p)?;
            vmark_d(ops, "im2col")?;
            ops.linear_row0_any(&scratch, lin, cm, cmp, &out, 0, t0)?;
            vmark_d(ops, "im2col_lin")?;
            t0 += cm;
        }
        if m_mem > 0 && state != MState::Disabled {
            let ms = mref.as_mut().unwrap();
            let mem = ms.cur.as_ref().ok_or("conv3_im2col memory missing")?;
            if m_mem == 1 {
                let sv = unsafe { x.view((tin - 1) * frame_halves * 2, frame_halves * 2) };
                let dv = unsafe { mem.view(0, frame_halves * 2) };
                ops.copy_f16(&sv, &dv, frame_halves)?;
                ms.swap = false;
            } else if tin >= 2 {
                let sv0 = unsafe { x.view((tin - 2) * frame_halves * 2, frame_halves * 2) };
                let dv0 = unsafe { mem.view(0, frame_halves * 2) };
                ops.copy_f16(&sv0, &dv0, frame_halves)?;
                let sv1 = unsafe { x.view((tin - 1) * frame_halves * 2, frame_halves * 2) };
                let dv1 = unsafe { mem.view(frame_halves * 2, frame_halves * 2) };
                ops.copy_f16(&sv1, &dv1, frame_halves)?;
                ms.swap = false;
            } else if state == MState::Active {
                let target = if ms.swap { 1usize } else { 0usize };
                let sv = unsafe { x.view(0, frame_halves * 2) };
                let dv = unsafe { mem.view(target * frame_halves * 2, frame_halves * 2) };
                ops.copy_f16(&sv, &dv, frame_halves)?;
                ms.swap = !ms.swap;
            } else {
                let sv = unsafe { x.view(0, frame_halves * 2) };
                let dv0 = unsafe { mem.view(0, frame_halves * 2) };
                ops.copy_f16(&sv, &dv0, frame_halves)?;
                let dv1 = unsafe { mem.view(frame_halves * 2, frame_halves * 2) };
                ops.copy_f16(&sv, &dv1, frame_halves)?;
                ms.swap = false;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3_fwd(
        &self,
        ops: &Ops,
        conv: &Conv3W,
        x: &Buf,
        norm: Option<(&Buf, &Buf, &Buf)>,
        h: usize,
        w: usize,
        t: usize,
        state: MState,
        resid: Option<&Buf>,
    ) -> Result<Buf, String> {
        if conv.lin.is_some() {
            let cin = conv.cin;
            let norm_buf;
            let xin = if let Some((gw, gb, st)) = norm {
                let (b, _) = alloc_tok(&ops.ctx, t * h * w, cin);
                ops.gn_apply(x, gw, gb, st, &b, t * h * w, cin, 32, 1)?;
                norm_buf = b;
                &norm_buf
            } else {
                x
            };
            let out = self.conv3_im2col_fwd(ops, conv, xin, h, w, t, 1, 1, 1, 1, 1, state, t, h, w)?;
            if let Some(r) = resid {
                let (o2, _) = alloc_tok(&ops.ctx, t * h * w, conv.cout);
                ops.add(&out, r, &o2, t * h * w * conv.cout)?;
                Ok(o2)
            } else {
                Ok(out)
            }
        } else if conv.interleaved {
            self.conv3_direct_inter_fwd(ops, conv, x, norm, h, w, t, state, resid)
        } else {
            self.conv3_direct_fwd(ops, conv, x, norm, h, w, t, state, resid)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resnet_v_fwd(
        &self,
        ops: &Ops,
        x: &Buf,
        rw: &ResnetV,
        h: usize,
        w: usize,
        t: usize,
        state: MState,
    ) -> Result<Buf, String> {
        let cin = rw.conv1.cin;
        let cout = rw.out_ch;
        let elems = h * w;
        let st1 = ops.ctx.alloc(gn_stats_bytes(t), false);
        gn_stats_for(ops, x, &st1, t, elems, cin, 32, 1e-6)?;
        vmark_d(ops, "gn_stats")?;
        let y1 = self.conv3_fwd(
            ops,
            &rw.conv1,
            x,
            Some((&rw.norm1_w, &rw.norm1_b, &st1)),
            h,
            w,
            t,
            state,
            None,
        )?;
        let st2 = ops.ctx.alloc(gn_stats_bytes(t), false);
        gn_stats_for(ops, &y1, &st2, t, elems, cout, 32, 1e-6)?;
        vmark_d(ops, "gn_stats")?;
        match &rw.shortcut {
            None => self.conv3_fwd(
                ops,
                &rw.conv2,
                &y1,
                Some((&rw.norm2_w, &rw.norm2_b, &st2)),
                h,
                w,
                t,
                state,
                Some(x),
            ),
            Some(sh) => {
                let y2 = self.conv3_fwd(
                    ops,
                    &rw.conv2,
                    &y1,
                    Some((&rw.norm2_w, &rw.norm2_b, &st2)),
                    h,
                    w,
                    t,
                    state,
                    None,
                )?;
                let m = t * elems;
                let (rs, _) = alloc_tok(&ops.ctx, m, cout);
                ops.linear(x, sh, m, align128(m), &rs, 0)?;
                let (out, _) = alloc_tok(&ops.ctx, m, cout);
                ops.add(&y2, &rs, &out, m * cout)?;
                Ok(out)
            }
        }
    }

    fn encode_pass(
        &self,
        ops: &Ops,
        x: &Buf,
        t: usize,
        h: usize,
        w: usize,
        state: MState,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let enc = &self.enc;
        let mut tcur = t;
        let mut hcur = h;
        let mut wcur = w;
        // conv_in: kt=3, stride1, spatial pad 1
        let mut xbuf = self.conv3_im2col_fwd(
            ops, &enc.conv_in, x, hcur, wcur, tcur, 1, 1, 1, 1, 1, state, tcur, hcur, wcur,
        )?;
        vmark_d(ops, "enc_in")?;
        for block in &enc.down {
            for rw in &block.resnets {
                xbuf = self.resnet_v_fwd(ops, &xbuf, rw, hcur, wcur, tcur, state)?;
                vmark_d(ops, "enc_res")?;
            }
            if let Some(ds) = &block.down {
                let spatial_only = ds.kt == 1;
                let st_t = if spatial_only { 1 } else { 2 };
                let m_mem = if ds.kt > st_t { ds.kt - st_t } else { 0 };
                let tin_eff = if state == MState::Active && m_mem > 0 {
                    m_mem + tcur
                } else {
                    tcur + (ds.kt - 1)
                };
                let tout = (tin_eff - ds.kt) / st_t + 1;
                let hout = (hcur + 1 - 3) / 2 + 1;
                let wout = (wcur + 1 - 3) / 2 + 1;
                xbuf = self.conv3_im2col_fwd(
                    ops, ds, &xbuf, hcur, wcur, tcur, 2, 2, 0, 0, st_t, state, tout, hout, wout,
                )?;
                vmark_d(ops, "enc_ds")?;
                tcur = tout;
                hcur = hout;
                wcur = wout;
            }
        }
        xbuf = self.resnet_v_fwd(ops, &xbuf, &enc.mid_res0, hcur, wcur, tcur, state)?;
        vmark_d(ops, "enc_midres")?;
        xbuf = self.attention_v(ops, &xbuf, &enc.mid_attn, hcur, wcur, tcur)?;
        vmark_d(ops, "attn")?;
        xbuf = self.resnet_v_fwd(ops, &xbuf, &enc.mid_res1, hcur, wcur, tcur, state)?;
        let st = ops.ctx.alloc(gn_stats_bytes(tcur), false);
        gn_stats_for(ops, &xbuf, &st, tcur, hcur * wcur, 512, 32, 1e-6)?;
        let y = self.conv3_fwd(
            ops,
            &enc.conv_out,
            &xbuf,
            Some((&enc.norm_out_w, &enc.norm_out_b, &st)),
            hcur,
            wcur,
            tcur,
            state,
            None,
        )?;
        vmark_d(ops, "conv_out")?;
        Ok((y, tcur, hcur, wcur))
    }

    fn decode_pass(
        &self,
        ops: &Ops,
        z: &Buf,
        tl: usize,
        hl: usize,
        wl: usize,
        state: MState,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let dec = &self.dec;
        let n = tl * hl * wl * 16;
        let zbuf = ops.ctx.alloc(n * 2, false);
        ops.scale(z, &zbuf, n, scale_9152_f16(), true)?;
        let mut tcur = tl;
        let mut hcur = hl;
        let mut wcur = wl;
        let mut xbuf = self.conv3_fwd(ops, &dec.conv_in, &zbuf, None, hcur, wcur, tcur, state, None)?;
        vmark_d(ops, "dec_in")?;
        xbuf = self.resnet_v_fwd(ops, &xbuf, &dec.mid_res0, hcur, wcur, tcur, state)?;
        vmark_d(ops, "dec_midres")?;
        xbuf = self.attention_v(ops, &xbuf, &dec.mid_attn, hcur, wcur, tcur)?;
        vmark_d(ops, "attn")?;
        xbuf = self.resnet_v_fwd(ops, &xbuf, &dec.mid_res1, hcur, wcur, tcur, state)?;
        for block in &dec.up {
            for rw in &block.resnets {
                xbuf = self.resnet_v_fwd(ops, &xbuf, rw, hcur, wcur, tcur, state)?;
                vmark_d(ops, "dec_res")?;
            }
            if let Some(up) = &block.up {
                let c = up.conv.cin;
                let tf = up.tf;
                let m = tcur * hcur * wcur;
                let mp = align128(m);
                let drop = tf > 1 && state != MState::Active;
                let tout_up = if tf > 1 {
                    if drop {
                        if tcur == 1 {
                            1
                        } else {
                            tcur * tf - 1
                        }
                    } else {
                        tcur * tf
                    }
                } else {
                    tcur
                };
                let h2 = hcur * 2;
                let w2 = wcur * 2;
                let (shuf, _) = alloc_tok(&ops.ctx, tout_up * h2 * w2, c);
                ops.upscale_shuffle_linear(&xbuf, &up.upscale, m, mp, tcur, hcur, wcur, c, tf, drop, &shuf)?;
                vmark_d(ops, "upsample")?;
                xbuf = self.conv3_fwd(ops, &up.conv, &shuf, None, h2, w2, tout_up, state, None)?;
                vmark_d(ops, "dec_upconv")?;
                tcur = tout_up;
                hcur = h2;
                wcur = w2;
            }
        }
        let st = ops.ctx.alloc(gn_stats_bytes(tcur), false);
        gn_stats_for(ops, &xbuf, &st, tcur, hcur * wcur, 128, 32, 1e-6)?;
        let y = self.conv3_fwd(
            ops,
            &dec.conv_out,
            &xbuf,
            Some((&dec.norm_out_w, &dec.norm_out_b, &st)),
            hcur,
            wcur,
            tcur,
            state,
            None,
        )?;
        vmark_d(ops, "conv_out")?;
        Ok((y, tcur, hcur, wcur))
    }

    fn slice_frames(buf: &Buf, start: usize, nframes: usize, frame_halves: usize) -> Buf {
        unsafe { buf.view(start * frame_halves * 2, nframes * frame_halves * 2) }
    }

    /// Encode normalized video tokens [t, h, w, 3] f16 -> latent tokens [tl*hl*wl, 16] f16 (scaled).
    pub fn encode_video(
        &self,
        ops: &Ops,
        x: &Buf,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let hl = h / 8;
        let wl = w / 8;
        let tl = if t <= 1 { 1 } else { (t - 1) / 4 + 1 };
        let lat_tokens = tl * hl * wl;
        let (lat, _) = alloc_tok(&ops.ctx, lat_tokens, 16);
        vprof_begin()?;
        let first_t = 5.min(t);
        let xv0 = Self::slice_frames(x, 0, first_t, h * w * 3);
        let (y, tl0, _, _) = self.encode_pass(ops, &xv0, first_t, h, w, MState::Init)?;
        vmark(ops, "enc_pass")?;
        let n0 = tl0 * hl * wl * 16;
        let dst0 = unsafe { lat.view(0, n0 * 2) };
        ops.take16(&y, &dst0, n0, scale_9152_f16())?;
        ops.submit()?;
        drop(y);
        if flush_every() > 0 {
            ops.ctx.flush_pool();
        }
        let mut frame_out = tl0;
        let mut start = first_t;
        while start < t {
            let ts = (t - start).min(4);
            let xv = Self::slice_frames(x, start, ts, h * w * 3);
            let (y, tls, _, _) = self.encode_pass(ops, &xv, ts, h, w, MState::Active)?;
            vmark(ops, "enc_pass")?;
            let ns = tls * hl * wl * 16;
            let off = frame_out * hl * wl * 16 * 2;
            let dst = unsafe { lat.view(off, ns * 2) };
            ops.take16(&y, &dst, ns, scale_9152_f16())?;
            ops.submit()?;
            drop(y);
            if flush_every() > 0 {
                ops.ctx.flush_pool();
            }
            frame_out += tls;
            start += ts;
        }
        if frame_out != tl {
            return Err(format!("encode sliced frames mismatch: got {frame_out}, want {tl}"));
        }
        ops.submit()?;
        self.reset_memories();
        ops.ctx.flush_pool();
        vprof_end("enc_v");
        Ok((lat, tl, hl, wl))
    }

    /// Decode latent tokens [tl*hl*wl, 16] f16 (scaled) -> video tokens [tout*H*W, 3] f16.
    pub fn decode_video(
        &self,
        ops: &Ops,
        z: &Buf,
        tl: usize,
        hl: usize,
        wl: usize,
    ) -> Result<(Buf, usize, usize, usize), String> {
        let h = hl * 8;
        let w = wl * 8;
        let tout_total = 4 * tl - 3;
        let frame_halves = hl * wl * 16;
        vprof_begin()?;
        let full = ops.ctx.alloc(tout_total * h * w * 3 * 2, false);
        let z0 = Self::slice_frames(z, 0, 2, frame_halves);
        let (y, to, _, _) = self.decode_pass(ops, &z0, 2, hl, wl, MState::Init)?;
        vmark(ops, "dec_pass")?;
        let mut out_frame = to;
        let n0 = to * h * w * 3;
        {
            let dst = unsafe { full.view(0, n0 * 2) };
            ops.copy_f16(&y, &dst, n0)?;
        }
        ops.submit()?;
        drop(y);
        if flush_every() > 0 {
            ops.ctx.flush_pool();
        }
        for i in 2..tl {
            let zv = Self::slice_frames(z, i, 1, frame_halves);
            let (y, ts, _, _) = self.decode_pass(ops, &zv, 1, hl, wl, MState::Active)?;
            vmark(ops, "dec_pass")?;
            let n = ts * h * w * 3;
            let off = out_frame * h * w * 3 * 2;
            let dst = unsafe { full.view(off, n * 2) };
            ops.copy_f16(&y, &dst, n)?;
            ops.submit()?;
            drop(y);
            if flush_every() > 0 {
                ops.ctx.flush_pool();
            }
            out_frame += ts;
        }
        if out_frame != tout_total {
            return Err(format!(
                "decode sliced frames mismatch: got {out_frame}, want {tout_total}"
            ));
        }
        ops.submit()?;
        self.reset_memories();
        ops.ctx.flush_pool();
        vprof_end("dec_v");
        Ok((full, tout_total, h, w))
    }
}

// keep Rc import used in type signatures of ops::Conv3W? not needed directly
#[allow(dead_code)]
fn _unused(_: Rc<Buf>) {}
