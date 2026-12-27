//! SeedVR2 VAE encoder/decoder (T=1 image mode).

use crate::metal::Buf;
use crate::ops::*;
use crate::prof::{begin as vprof_begin, end as vprof_end, mark as vmark};

const SCALE_9152: f32 = 0.9152;

fn scale_9152_f16() -> f32 {
    half_to_f32(half_from_f32(SCALE_9152))
}

struct ResnetW {
    out_ch: usize,
    norm1_w: Buf,
    norm1_b: Buf,
    norm2_w: Buf,
    norm2_b: Buf,
    conv1: ConvW,
    conv2: ConvW,
    shortcut: Option<Linear>,
}

struct AttnW {
    gn_w: Buf,
    gn_b: Buf,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

struct DownBlockW {
    resnets: Vec<ResnetW>,
    down: Option<ConvW>,
}

struct UpsampleW {
    upscale: Linear,
    conv: ConvW,
}

struct UpBlockW {
    resnets: Vec<ResnetW>,
    up: Option<UpsampleW>,
}

struct EncoderW {
    conv_in: ConvW,
    down: Vec<DownBlockW>,
    mid_res0: ResnetW,
    mid_attn: AttnW,
    mid_res1: ResnetW,
    norm_out_w: Buf,
    norm_out_b: Buf,
    conv_out: ConvW,
}

struct DecoderW {
    conv_in: ConvW,
    mid_res0: ResnetW,
    mid_attn: AttnW,
    mid_res1: ResnetW,
    up: Vec<UpBlockW>,
    norm_out_w: Buf,
    norm_out_b: Buf,
    conv_out: ConvW,
}

pub struct Vae {
    enc: EncoderW,
    dec: DecoderW,
}

fn load_resnet(
    ops: &Ops,
    shards: &Shards,
    prefix: &str,
    cin: usize,
    cout: usize,
    temps: &mut Vec<Buf>,
) -> Result<ResnetW, String> {
    let norm1_w = load_vec_f16(ops, shards, &format!("{prefix}.norm1.weight"), cin)?;
    let norm1_b = load_vec_f16(ops, shards, &format!("{prefix}.norm1.bias"), cin)?;
    let norm2_w = load_vec_f16(ops, shards, &format!("{prefix}.norm2.weight"), cout)?;
    let norm2_b = load_vec_f16(ops, shards, &format!("{prefix}.norm2.bias"), cout)?;
    let conv1 = load_conv(ops, shards, &format!("{prefix}.conv1"), cout, cin, 3, temps)?;
    let conv2 = load_conv(ops, shards, &format!("{prefix}.conv2"), cout, cout, 3, temps)?;
    let shortcut = if cin != cout {
        Some(load_conv_1x1(ops, shards, &format!("{prefix}.conv_shortcut"), cout, cin, temps)?)
    } else {
        None
    };
    Ok(ResnetW {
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

fn load_attn(
    ops: &Ops,
    shards: &Shards,
    prefix: &str,
    temps: &mut Vec<Buf>,
) -> Result<AttnW, String> {
    let ch = 512usize;
    Ok(AttnW {
        gn_w: load_vec_f16(ops, shards, &format!("{prefix}.group_norm.weight"), ch)?,
        gn_b: load_vec_f16(ops, shards, &format!("{prefix}.group_norm.bias"), ch)?,
        to_q: load_linear(ops, shards, &format!("{prefix}.to_q"), ch, ch, temps)?,
        to_k: load_linear(ops, shards, &format!("{prefix}.to_k"), ch, ch, temps)?,
        to_v: load_linear(ops, shards, &format!("{prefix}.to_v"), ch, ch, temps)?,
        to_out: load_linear(ops, shards, &format!("{prefix}.to_out.0"), ch, ch, temps)?,
    })
}

impl Vae {
    pub fn load(ops: &Ops, shards: &mut Shards) -> Result<Vae, String> {
        shards.prepare_raw(ops)?;
        let mut temps: Vec<Buf> = Vec::new();
        let enc_in = load_conv(ops, shards, "encoder.conv_in", 128, 3, 3, &mut temps)?;
        let enc_ch = [128usize, 256, 512, 512];
        let mut down = Vec::new();
        let mut cin = 128usize;
        for (bi, &cout) in enc_ch.iter().enumerate() {
            let mut resnets = Vec::new();
            for ri in 0..2 {
                let inc = if ri == 0 { cin } else { cout };
                resnets.push(load_resnet(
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
                Some(load_conv(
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
            down.push(DownBlockW { resnets, down: down_conv });
            cin = cout;
        }
        let enc_mid_res0 = load_resnet(ops, shards, "encoder.mid_block.resnets.0", 512, 512, &mut temps)?;
        let enc_mid_attn = load_attn(ops, shards, "encoder.mid_block.attentions.0", &mut temps)?;
        let enc_mid_res1 = load_resnet(ops, shards, "encoder.mid_block.resnets.1", 512, 512, &mut temps)?;
        let enc_norm_w = load_vec_f16(ops, shards, "encoder.conv_norm_out.weight", 512)?;
        let enc_norm_b = load_vec_f16(ops, shards, "encoder.conv_norm_out.bias", 512)?;
        let enc_out = load_conv(ops, shards, "encoder.conv_out", 32, 512, 3, &mut temps)?;

        let dec_in = load_conv(ops, shards, "decoder.conv_in", 512, 16, 3, &mut temps)?;
        let dec_mid_res0 = load_resnet(ops, shards, "decoder.mid_block.resnets.0", 512, 512, &mut temps)?;
        let dec_mid_attn = load_attn(ops, shards, "decoder.mid_block.attentions.0", &mut temps)?;
        let dec_mid_res1 = load_resnet(ops, shards, "decoder.mid_block.resnets.1", 512, 512, &mut temps)?;
        let dec_ch = [512usize, 512, 256, 128];
        let mut up = Vec::new();
        let mut cin = 512usize;
        for (bi, &cout) in dec_ch.iter().enumerate() {
            let mut resnets = Vec::new();
            for ri in 0..3 {
                let inc = if ri == 0 { cin } else { cout };
                resnets.push(load_resnet(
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
                let upscale = load_upscale(
                    ops,
                    shards,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv"),
                    cout,
                    tf,
                    &mut temps,
                )?;
                let conv = load_conv(
                    ops,
                    shards,
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv"),
                    cout,
                    cout,
                    3,
                    &mut temps,
                )?;
                Some(UpsampleW { upscale, conv })
            } else {
                None
            };
            up.push(UpBlockW { resnets, up: upblock });
            cin = cout;
        }
        let dec_norm_w = load_vec_f16(ops, shards, "decoder.conv_norm_out.weight", 128)?;
        let dec_norm_b = load_vec_f16(ops, shards, "decoder.conv_norm_out.bias", 128)?;
        let dec_out = load_conv(ops, shards, "decoder.conv_out", 3, 128, 3, &mut temps)?;

        ops.submit()?;
        shards.clear_raw(ops);
        drop(temps);
        Ok(Vae {
            enc: EncoderW {
                conv_in: enc_in,
                down,
                mid_res0: enc_mid_res0,
                mid_attn: enc_mid_attn,
                mid_res1: enc_mid_res1,
                norm_out_w: enc_norm_w,
                norm_out_b: enc_norm_b,
                conv_out: enc_out,
            },
            dec: DecoderW {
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

    fn resnet(
        &self,
        ops: &Ops,
        x: &Buf,
        rw: &ResnetW,
        h: usize,
        w: usize,
        cin: usize,
        sc: &mut Scratch,
    ) -> Result<Buf, String> {
        let ntok = h * w;
        let cout = rw.out_ch;
        let st1 = ops.ctx.alloc(32 * 2 * 4, false);
        ops.gn_stats(x, &st1, ntok, cin, 32, 1e-6)?;
        vmark(ops, "gn")?;
        let (y1, _, _) = conv3x3_gn(ops, x, &st1, &rw.norm1_w, &rw.norm1_b, &rw.conv1, h, w, cin, 1, None, sc)?;
        vmark(ops, "conv")?;
        let st2 = ops.ctx.alloc(32 * 2 * 4, false);
        ops.gn_stats(&y1, &st2, ntok, cout, 32, 1e-6)?;
        vmark(ops, "gn")?;
        match &rw.shortcut {
            None => {
                let (out, _, _) = conv3x3_gn(
                    ops, &y1, &st2, &rw.norm2_w, &rw.norm2_b, &rw.conv2, h, w, cout, 1, Some(x), sc,
                )?;
                vmark(ops, "conv")?;
                Ok(out)
            }
            Some(sh) => {
                let (y2, _, _) =
                    conv3x3_gn(ops, &y1, &st2, &rw.norm2_w, &rw.norm2_b, &rw.conv2, h, w, cout, 1, None, sc)?;
                vmark(ops, "conv")?;
                let (out, _) = alloc_tok(&ops.ctx, ntok, cout);
                let (rs, mp) = alloc_tok(&ops.ctx, ntok, cout);
                ops.linear(x, sh, ntok, mp, &rs, 0)?;
                ops.add(&y2, &rs, &out, ntok * cout)?;
                vmark(ops, "add")?;
                Ok(out)
            }
        }
    }

    fn attention(&self, ops: &Ops, x: &Buf, aw: &AttnW, ntok: usize) -> Result<Buf, String> {
        let ch = 512usize;
        let mp = align128(ntok);
        let (norm, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.groupnorm(x, &aw.gn_w, &aw.gn_b, &norm, ntok, ch, 32, 1e-6)?;
        vmark(ops, "attn_gn")?;
        let (q, _) = alloc_tok(&ops.ctx, ntok, ch);
        let (k, _) = alloc_tok(&ops.ctx, ntok, ch);
        let (v, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.linear(&norm, &aw.to_q, ntok, mp, &q, 0)?;
        ops.linear(&norm, &aw.to_k, ntok, mp, &k, 0)?;
        ops.linear(&norm, &aw.to_v, ntok, mp, &v, 0)?;
        vmark(ops, "attn_qkv")?;
        let vt = ops.ctx.alloc(512 * mp * 2, true);
        ops.transpose_vt(&v, &vt, ntok, 512, mp)?;
        let scale = 1.0f32 / 22.627416997969522; // 512^-0.5
        // scores/p are O(mp^2) in the key dimension; chunk query rows to bound them.
        const CHUNK: usize = 4096;
        let (o, _) = alloc_tok(&ops.ctx, ntok, ch);
        let mut r0 = 0usize;
        while r0 < mp {
            let rows = (mp - r0).min(CHUNK);
            let scores = ops.ctx.alloc(rows * mp * 4, false);
            let qv = unsafe { q.view(r0 * ch * 2, rows * ch * 2) };
            ops.vae_qk(&qv, &k, &scores, rows, mp)?;
            vmark(ops, "attn_qk")?;
            let p = ops.ctx.alloc(rows * mp * 2, false);
            ops.vae_softmax(&scores, &p, rows, mp, ntok, scale)?;
            vmark(ops, "attn_sm")?;
            let ov = unsafe { o.view(r0 * ch * 2, rows * ch * 2) };
            ops.vae_pv(&p, &vt, &ov, rows, mp, ntok)?;
            vmark(ops, "attn_pv")?;
            r0 += rows;
        }
        let (proj, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.linear(&o, &aw.to_out, ntok, mp, &proj, 0)?;
        let (out, _) = alloc_tok(&ops.ctx, ntok, ch);
        ops.add(&proj, x, &out, ntok * ch)?;
        vmark(ops, "attn_out")?;
        Ok(out)
    }

    pub fn encode(&self, ops: &Ops, img: &Buf, h: usize, w: usize) -> Result<(Buf, usize, usize), String> {
        vprof_begin()?;
        let mut sc = Scratch::new(ops);
        let (mut x, mut hh, mut ww) =
            conv3x3(ops, img, &self.enc.conv_in, h, w, 3, 1, &mut sc)?;
        vmark(ops, "conv_io")?;
        let mut cin = 128usize;
        for block in &self.enc.down {
            let cout = block.resnets[0].out_ch;
            for rw in &block.resnets {
                x = self.resnet(ops, &x, rw, hh, ww, cin, &mut sc)?;
                cin = rw.out_ch;
            }
            if let Some(ds) = &block.down {
                let (y, h2, w2) = conv3x3(ops, &x, ds, hh, ww, cin, 2, &mut sc)?;
                vmark(ops, "down")?;
                x = y;
                hh = h2;
                ww = w2;
            }
            let _ = cout;
        }
        x = self.resnet(ops, &x, &self.enc.mid_res0, hh, ww, 512, &mut sc)?;
        x = self.attention(ops, &x, &self.enc.mid_attn, hh * ww)?;
        x = self.resnet(ops, &x, &self.enc.mid_res1, hh, ww, 512, &mut sc)?;
        let ntok = hh * ww;
        let st = ops.ctx.alloc(32 * 2 * 4, false);
        ops.gn_stats(&x, &st, ntok, 512, 32, 1e-6)?;
        vmark(ops, "gn")?;
        let (y, _, _) =
            conv3x3_gn(ops, &x, &st, &self.enc.norm_out_w, &self.enc.norm_out_b, &self.enc.conv_out, hh, ww, 512, 1, None, &mut sc)?;
        vmark(ops, "conv_io")?;
        let (lat, _) = alloc_tok(&ops.ctx, ntok, 16);
        ops.take16(&y, &lat, ntok * 16, scale_9152_f16())?;
        vmark(ops, "conv_io")?;
        vprof_end("enc");
        Ok((lat, hh, ww))
    }

    pub fn decode(&self, ops: &Ops, z_tok: &Buf, hl: usize, wl: usize) -> Result<(Buf, usize, usize), String> {
        vprof_begin()?;
        let mut sc = Scratch::new(ops);
        let m = hl * wl;
        let (z, _) = alloc_tok(&ops.ctx, m, 16);
        ops.scale(z_tok, &z, m * 16, scale_9152_f16(), true)?;
        vmark(ops, "conv_io")?;
        let (mut x, mut hh, mut ww) =
            conv3x3(ops, &z, &self.dec.conv_in, hl, wl, 16, 1, &mut sc)?;
        vmark(ops, "conv_io")?;
        let mut cin = 512usize;
        x = self.resnet(ops, &x, &self.dec.mid_res0, hh, ww, cin, &mut sc)?;
        x = self.attention(ops, &x, &self.dec.mid_attn, hh * ww)?;
        x = self.resnet(ops, &x, &self.dec.mid_res1, hh, ww, cin, &mut sc)?;
        for block in &self.dec.up {
            for rw in &block.resnets {
                x = self.resnet(ops, &x, rw, hh, ww, cin, &mut sc)?;
                cin = rw.out_ch;
            }
            if let Some(up) = &block.up {
                let ntok = hh * ww;
                let mp = align128(ntok);
                let (ub, _) = alloc_tok(&ops.ctx, ntok, 4 * cin);
                ops.linear(&x, &up.upscale, ntok, mp, &ub, 0)?;
                vmark(ops, "up_lin")?;
                let (shuf, _) = alloc_tok(&ops.ctx, ntok * 4, cin);
                ops.upsample_shuffle(&ub, &shuf, hh, ww, cin)?;
                vmark(ops, "up_shuf")?;
                let (y, h2, w2) =
                    conv3x3(ops, &shuf, &up.conv, hh * 2, ww * 2, cin, 1, &mut sc)?;
                vmark(ops, "up_conv")?;
                x = y;
                hh = h2;
                ww = w2;
            }
        }
        let ntok = hh * ww;
        let st = ops.ctx.alloc(32 * 2 * 4, false);
        ops.gn_stats(&x, &st, ntok, 128, 32, 1e-6)?;
        vmark(ops, "gn")?;
        let (y, _, _) =
            conv3x3_gn(ops, &x, &st, &self.dec.norm_out_w, &self.dec.norm_out_b, &self.dec.conv_out, hh, ww, 128, 1, None, &mut sc)?;
        vmark(ops, "conv_io")?;
        vprof_end("dec");
        Ok((y, hh, ww))
    }
}
