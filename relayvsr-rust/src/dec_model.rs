use crate::ffi::*;
use crate::util;
use std::path::Path;
use std::ptr;

const LR_LAYERS: [i32; 4] = [0, 2, 4, 6];
const LR_W: [usize; 4] = [
    64 * 3 * 3 * 3,
    128 * 3 * 3 * 64,
    128 * 3 * 3 * 128,
    512 * 128,
];
const LR_B: [usize; 4] = [64, 128, 128, 512];

/* 2D query tile shape for the TC128 decoder attention kernel (qh*qw = 128). */
const DEC_QH: i32 = 8;
const DEC_QW: i32 = 16;
const COND_QH: i32 = 8;
const COND_QW: i32 = 16;

/// C `atoi` semantics: leading whitespace, optional sign, decimal digits, 0 otherwise.
fn atoi(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] == b' ' || (b'\t'..=b'\r').contains(&b[i])) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v * 10 + (b[i] - b'0') as i64;
        if v > i32::MAX as i64 + 1 {
            v = i32::MAX as i64 + 1;
        }
        i += 1;
    }
    if neg {
        v = -v;
    }
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn dec_tc128_enabled() -> bool {
    match std::env::var_os("RVS_ATTN") {
        Some(v) => match v.to_str() {
            Some("lane2" | "direct" | "lane2h" | "lane2s") => false,
            _ => true,
        },
        None => true,
    }
}

unsafe fn lf16(
    ctx: *mut rvs_ctx,
    st: &util::StFile,
    name: &str,
    elems: usize,
    out: *mut rvs_buf,
) -> Result<(), String> {
    unsafe {
        let Some(e) = st.find(name) else {
            return Err(format!("missing fp32 tensor {name}"));
        };
        if e.dtype != util::DT_F32 as i32 {
            return Err(format!("missing fp32 tensor {name}"));
        }
        if e.nbytes < elems * 4 {
            return Err(format!(
                "tensor {name} short ({} < {})",
                e.nbytes,
                elems * 4
            ));
        }
        let b = rvs_buf_new(ctx, elems * 2, 1);
        if b.mtl.is_null() {
            return Err(format!("alloc {name} failed"));
        }
        let src = st.data(e) as *const f32;
        let dst = rvs_buf_ptr(b) as *mut u16;
        util::convert_f32_to_f16(src, dst, elems);
        *out = b;
        Ok(())
    }
}

/// Convert an official OIHW conv weight to the engine's OHWI layout in f16.
unsafe fn lf16_conv_remote(
    ctx: *mut rvs_ctx,
    st: &util::StFile,
    name: &str,
    out_ch: usize,
    in_ch: usize,
    k: usize,
    out: *mut rvs_buf,
) -> Result<(), String> {
    unsafe {
        let Some(e) = st.find(name) else {
            return Err(format!("missing fp32 tensor {name}"));
        };
        let elems = out_ch * in_ch * k * k;
        if e.dtype != util::DT_F32 as i32 || e.nbytes < elems * 4 {
            return Err(format!("missing fp32 tensor {name}"));
        }
        let b = rvs_buf_new(ctx, elems * 2, 1);
        if b.mtl.is_null() {
            return Err(format!("alloc {name} failed"));
        }
        let src = st.data(e) as *const f32;
        let mut tmp = vec![0f32; elems];
        for o in 0..out_ch {
            for ci in 0..in_ch {
                for kh in 0..k {
                    for kw in 0..k {
                        let r = ((o * in_ch + ci) * k + kh) * k + kw;
                        let l = ((o * k + kh) * k + kw) * in_ch + ci;
                        tmp[l] = *src.add(r);
                    }
                }
            }
        }
        util::convert_f32_to_f16(tmp.as_ptr(), rvs_buf_ptr(b) as *mut u16, elems);
        *out = b;
        Ok(())
    }
}

unsafe fn lf16_pair(
    ctx: *mut rvs_ctx,
    st: &util::StFile,
    base: &str,
    suffix: &str,
    n: usize,
    k: usize,
    w: *mut rvs_buf,
    b: *mut rvs_buf,
) -> Result<(), String> {
    unsafe {
        let wn = format!("{base}{suffix}.weight");
        lf16(ctx, st, &wn, n * k, w)?;
        let bn = format!("{base}{suffix}.bias");
        lf16(ctx, st, &bn, n, b)
    }
}

pub unsafe fn load(
    ctx: *mut rvs_ctx,
    dw: *mut rvs_dec_weights,
    weights_dir: &Path,
) -> Result<(), String> {
    unsafe {
        *dw = rvs_dec_weights::default();
        let path = weights_dir.join("decoder_fp32.safetensors");
        let st = util::StFile::open(&path)
            .map_err(|e| format!("open {}: {}", path.display(), e))?;
        let t0 = rvs_seconds();
        let remote_layout = st.has_metadata();

        for i in 0..4 {
            let wn = format!("lr_encoder.layers.{}.weight", LR_LAYERS[i]);
            if remote_layout && i < 3 {
                let (out_ch, in_ch, k) = match i {
                    0 => (64usize, 3usize, 3usize),
                    1 => (128, 64, 3),
                    _ => (128, 128, 3),
                };
                lf16_conv_remote(ctx, &st, &wn, out_ch, in_ch, k, ptr::addr_of_mut!((*dw).lr_w[i]))?;
            } else {
                lf16(ctx, &st, &wn, LR_W[i], ptr::addr_of_mut!((*dw).lr_w[i]))?;
            }
            let bn = format!("lr_encoder.layers.{}.bias", LR_LAYERS[i]);
            lf16(ctx, &st, &bn, LR_B[i], ptr::addr_of_mut!((*dw).lr_b[i]))?;
        }
        lf16(
            ctx,
            &st,
            "lr_encoder.norm.weight",
            512,
            ptr::addr_of_mut!((*dw).lr_norm),
        )?;
        {
            let name = "condition_encoder.projection.weight";
            let e = st
                .find(name)
                .filter(|e| e.dtype == util::DT_F32 as i32 && e.nbytes >= 512usize * 48 * 4)
                .ok_or_else(|| format!("{name} missing"))?;
            let b = rvs_buf_new(ctx, 512usize * 64 * 2, 1);
            if b.mtl.is_null() {
                return Err("alloc cond_proj_w failed".to_string());
            }
            (*dw).cond_proj_w = b;
            let src = st.data(e) as *const f32;
            let dst = rvs_buf_ptr(b) as *mut u16;
            for o in 0..512usize {
                util::convert_f32_to_f16(src.add(o * 48), dst.add(o * 64), 48);
            }
        }
        lf16(
            ctx,
            &st,
            "condition_encoder.projection.bias",
            512,
            ptr::addr_of_mut!((*dw).cond_proj_b),
        )?;
        lf16(
            ctx,
            &st,
            "condition_encoder.norm.weight",
            512,
            ptr::addr_of_mut!((*dw).cond_norm),
        )?;
        lf16(
            ctx,
            &st,
            "condition_type_embedding",
            512,
            ptr::addr_of_mut!((*dw).cond_type_emb),
        )?;
        lf16(
            ctx,
            &st,
            "video_type_embedding",
            512,
            ptr::addr_of_mut!((*dw).video_type_emb),
        )?;

        for i in 0..RVS_DEC_LAYERS as usize {
            let base = format!("backbone.blocks.{i}.attention.");
            lf16_pair(
                ctx,
                &st,
                &base,
                "query",
                512,
                512,
                ptr::addr_of_mut!((*dw).blk[i].q_w),
                ptr::addr_of_mut!((*dw).blk[i].q_b),
            )?;
            lf16_pair(
                ctx,
                &st,
                &base,
                "key",
                128,
                512,
                ptr::addr_of_mut!((*dw).blk[i].k_w),
                ptr::addr_of_mut!((*dw).blk[i].k_b),
            )?;
            lf16_pair(
                ctx,
                &st,
                &base,
                "value",
                128,
                512,
                ptr::addr_of_mut!((*dw).blk[i].v_w),
                ptr::addr_of_mut!((*dw).blk[i].v_b),
            )?;
            lf16_pair(
                ctx,
                &st,
                &base,
                "condition_key",
                128,
                512,
                ptr::addr_of_mut!((*dw).blk[i].ck_w),
                ptr::addr_of_mut!((*dw).blk[i].ck_b),
            )?;
            lf16_pair(
                ctx,
                &st,
                &base,
                "condition_value",
                128,
                512,
                ptr::addr_of_mut!((*dw).blk[i].cv_w),
                ptr::addr_of_mut!((*dw).blk[i].cv_b),
            )?;
            lf16_pair(
                ctx,
                &st,
                &base,
                "output",
                512,
                512,
                ptr::addr_of_mut!((*dw).blk[i].out_w),
                ptr::addr_of_mut!((*dw).blk[i].out_b),
            )?;
            let kn = format!("{base}key_norm.weight");
            lf16(
                ctx,
                &st,
                &kn,
                64,
                ptr::addr_of_mut!((*dw).blk[i].knorm),
            )?;
            let vn = format!("{base}value_norm.weight");
            lf16(
                ctx,
                &st,
                &vn,
                64,
                ptr::addr_of_mut!((*dw).blk[i].vnorm),
            )?;
            let an = format!("backbone.blocks.{i}.attention_norm.weight");
            lf16(
                ctx,
                &st,
                &an,
                512,
                ptr::addr_of_mut!((*dw).blk[i].anorm),
            )?;
            let ffn = format!("backbone.blocks.{i}.feed_forward_norm.weight");
            lf16(
                ctx,
                &st,
                &ffn,
                512,
                ptr::addr_of_mut!((*dw).blk[i].ff_norm),
            )?;
            let gun = format!("backbone.blocks.{i}.feed_forward.gate_up_proj.weight");
            {
                /* Interleave gate/up 64-row blocks: row 128*t+j = gate[t*64+j],
                   row 128*t+64+j = up[1408+t*64+j] for the fused SwiGLU linear. */
                let ge = st
                    .find(&gun)
                    .filter(|e| {
                        e.dtype == util::DT_F32 as i32 && e.nbytes >= 2816usize * 512 * 4
                    })
                    .ok_or_else(|| format!("tensor {gun} missing"))?;
                let b = rvs_buf_new(ctx, 2816usize * 512 * 2, 1);
                if b.mtl.is_null() {
                    return Err(format!("alloc dw->blk[{i}].gu_w failed"));
                }
                (*dw).blk[i].gu_w = b;
                let src = st.data(ge) as *const f32;
                let dst = rvs_buf_ptr(b) as *mut u16;
                for t in 0..22usize {
                    for j in 0..64usize {
                        let g = src.add((t * 64 + j) * 512);
                        let u = src.add((1408 + t * 64 + j) * 512);
                        let dg = dst.add((t * 128 + j) * 512);
                        let du = dst.add((t * 128 + 64 + j) * 512);
                        util::convert_f32_to_f16(g, dg, 512);
                        util::convert_f32_to_f16(u, du, 512);
                    }
                }
            }
            let dn = format!("backbone.blocks.{i}.feed_forward.down.weight");
            lf16(
                ctx,
                &st,
                &dn,
                512usize * 1408,
                ptr::addr_of_mut!((*dw).blk[i].down_w),
            )?;
        }

        lf16(
            ctx,
            &st,
            "spatial_head.0.weight",
            1024usize * 512,
            ptr::addr_of_mut!((*dw).sh_w),
        )?;
        lf16(
            ctx,
            &st,
            "spatial_head.0.bias",
            1024,
            ptr::addr_of_mut!((*dw).sh_b),
        )?;
        lf16(
            ctx,
            &st,
            "residual_projection.weight",
            768usize * 1024,
            ptr::addr_of_mut!((*dw).res_w),
        )?;
        lf16(
            ctx,
            &st,
            "residual_projection.bias",
            768,
            ptr::addr_of_mut!((*dw).res_b),
        )?;
        {
            let b = rvs_buf_new(ctx, 32 * 4, 1);
            if b.mtl.is_null() {
                return Err("alloc rope_inv failed".to_string());
            }
            (*dw).rope_inv = b;
            let inv = rvs_buf_ptr(b) as *mut f32;
            for pp in 0..32usize {
                let (q, dim): (i32, i32) = if pp < 8 {
                    (pp as i32, 16)
                } else if pp < 20 {
                    ((pp - 8) as i32, 24)
                } else {
                    ((pp - 20) as i32, 24)
                };
                let val = 10000.0f64.powf(-2.0 * q as f64 / dim as f64) as f32;
                ptr::write(inv.add(pp), val);
            }
        }
        eprintln!("[dec] weights loaded ({:.1}s)", rvs_seconds() - t0);
        Ok(())
    }
}

pub unsafe fn free(ctx: *mut rvs_ctx, dw: *mut rvs_dec_weights) {
    unsafe {
        {
            let w = &*dw;
            for i in 0..4 {
                rvs_buf_free(ctx, w.lr_w[i]);
                rvs_buf_free(ctx, w.lr_b[i]);
            }
            rvs_buf_free(ctx, w.lr_norm);
            rvs_buf_free(ctx, w.cond_proj_w);
            rvs_buf_free(ctx, w.cond_proj_b);
            rvs_buf_free(ctx, w.cond_norm);
            rvs_buf_free(ctx, w.cond_type_emb);
            rvs_buf_free(ctx, w.video_type_emb);
            for i in 0..RVS_DEC_LAYERS as usize {
                let b = &w.blk[i];
                rvs_buf_free(ctx, b.q_w);
                rvs_buf_free(ctx, b.q_b);
                rvs_buf_free(ctx, b.k_w);
                rvs_buf_free(ctx, b.k_b);
                rvs_buf_free(ctx, b.v_w);
                rvs_buf_free(ctx, b.v_b);
                rvs_buf_free(ctx, b.ck_w);
                rvs_buf_free(ctx, b.ck_b);
                rvs_buf_free(ctx, b.cv_w);
                rvs_buf_free(ctx, b.cv_b);
                rvs_buf_free(ctx, b.out_w);
                rvs_buf_free(ctx, b.out_b);
                rvs_buf_free(ctx, b.knorm);
                rvs_buf_free(ctx, b.vnorm);
                rvs_buf_free(ctx, b.anorm);
                rvs_buf_free(ctx, b.ff_norm);
                rvs_buf_free(ctx, b.gu_w);
                rvs_buf_free(ctx, b.down_w);
            }
            rvs_buf_free(ctx, w.sh_w);
            rvs_buf_free(ctx, w.sh_b);
            rvs_buf_free(ctx, w.res_w);
            rvs_buf_free(ctx, w.res_b);
            rvs_buf_free(ctx, w.rope_inv);
        }
        drop(Box::from_raw(dw));
    }
}

pub unsafe fn state_new(
    ctx: *mut rvs_ctx,
    dw: *mut rvs_dec_weights,
    hp: i32,
    wp: i32,
) -> Result<*mut rvs_dec_state, String> {
    let _ = dw;
    unsafe {
        let ds = Box::into_raw(Box::new(rvs_dec_state::default()));
        (*ds).Hp = hp;
        (*ds).Wp = wp;
        let gscale = crate::gen_model::rvs_scale() as i32;
        let ldiv = if gscale == 2 { 8 } else { 4 };
        let th = hp / ldiv;
        let tw = wp / ldiv;
        let n_i = th * tw;
        let round_up = |x: i32, a: i32| (x + a - 1) & !(a - 1);
        let np_i = round_up(n_i, 256);
        let nkc_i = round_up(n_i, 128);
        let nkp_i = round_up(4 * n_i, 128);
        let nb_i = (n_i + 63) / 64;
        let ntx = (tw + DEC_QW - 1) / DEC_QW;
        let nty = (th + DEC_QH - 1) / DEC_QH;
        let qtiles = ntx * nty;
        let ntx8 = (tw + 7) / 8;
        let nty8 = (th + 7) / 8;
        let tiles8 = ntx8 * nty8;
        (*ds).th = th;
        (*ds).tw = tw;
        (*ds).n = n_i;
        (*ds).np = np_i;
        (*ds).nkc = nkc_i;
        (*ds).nkp = nkp_i;
        (*ds).nb = nb_i;
        (*ds).ntx = ntx;
        (*ds).nty = nty;
        (*ds).qtiles = qtiles;
        (*ds).ntx8 = ntx8;
        (*ds).nty8 = nty8;
        (*ds).tiles8 = tiles8;
        rvs_make_upsample_args(&mut (*ds).upa, hp, wp);

        let n = n_i as usize;
        let np = np_i as usize;
        let nkc = nkc_i as usize;
        let nkp = nkp_i as usize;
        let qslots = {
            let mut qs = qtiles as usize * 128;
            let cond_qt =
                ((tw + COND_QW - 1) / COND_QW) as usize * ((th + COND_QH - 1) / COND_QH) as usize;
            if cond_qt * 128 > qs {
                qs = cond_qt * 128;
            }
            if tiles8 as usize * 64 > qs {
                qs = tiles8 as usize * 64;
            }
            let tiles4 = ((tw + 7) / 8) as usize * ((th + 3) / 4) as usize;
            if tiles4 * 32 > qs {
                qs = tiles4 * 32;
            }
            if qs < np {
                qs = np;
            }
            qs
        };

        macro_rules! alloc {
            ($field:ident, $bytes:expr) => {{
                let b = rvs_buf_new(ctx, $bytes, 1);
                if b.mtl.is_null() {
                    return Err(format!(
                        "alloc dec state {} failed",
                        stringify!($field)
                    ));
                }
                (*ds).$field = b;
            }};
        }

        alloc!(lr_f16, hp as usize * wp as usize * 3 * 2);
        let up_size = ((gscale * hp) as usize) * ((gscale * wp) as usize) * 3;
        alloc!(bic, up_size * 2);
        alloc!(c0, (hp / 2) as usize * (wp / 2) as usize * 64 * 2);
        let n_l2 = (hp / 4) as usize * (wp / 4) as usize;
        let im_rows = np.max(round_up(n_l2 as i32, 256) as usize);
        alloc!(c1, im_rows * 128 * 2);
        alloc!(c2, np * 128 * 2);
        alloc!(im2col, im_rows * 1152 * 2);
        alloc!(c3, n * 512 * 2);
        alloc!(x, np * 512 * 2);
        alloc!(hn, np * 512 * 2);
        alloc!(qraw, np * 512 * 2);
        alloc!(q_rot, 8 * qslots * 64 * 2);
        alloc!(kraw, np * 128 * 2);
        alloc!(ck_n, np * 128 * 2);
        alloc!(cv_n, np * 128 * 2);
        alloc!(ao, np * 512 * 2);
        alloc!(ao2, np * 512 * 2);
        alloc!(gu, np * 2816 * 2);
        alloc!(act, np * 1408 * 2);
        alloc!(ff, np * 512 * 2);
        alloc!(sh1, np * 1024 * 2);
        alloc!(sh2, np * 1024 * 2);
        alloc!(px, np * 768 * 2);
        alloc!(cond_in, np * 64 * 2);

        {
            let obytes = up_size * 4;
            let budget: u64 = 800u64 << 20;
            let mut depth = (budget / if obytes != 0 { obytes as u64 } else { 1 }) as i32;
            if depth < 2 {
                depth = 2;
            }
            if depth > RVS_DEC_OUT_RING_MAX as i32 {
                depth = RVS_DEC_OUT_RING_MAX as i32;
            }
            if let Some(de) = std::env::var_os("RVS_OUT_RING") {
                let v = atoi(de.to_string_lossy().as_ref());
                if (1..=RVS_DEC_OUT_RING_MAX as i32).contains(&v) {
                    depth = v;
                }
            }
            (*ds).out_depth = depth;
            for i in 0..depth as usize {
                let b = rvs_buf_new(ctx, obytes, 1);
                if b.mtl.is_null() {
                    return Err(format!("alloc dec out ring {i} failed"));
                }
                (*ds).out_ring[i] = b;
            }
        }
        {
            let qt = qtiles as usize;
            let tc_s = rvs_buf_new(ctx, qt * 8 * 128 * 64 * 2, 1);
            let tc_meta = rvs_buf_new(ctx, qt * 8 * 256 * 4, 1);
            (*ds).tc_s = tc_s;
            (*ds).tc_meta = tc_meta;
            if tc_s.mtl.is_null() || tc_meta.mtl.is_null() {
                return Err("alloc dec tc scratch failed".to_string());
            }
        }
        let tc128 = dec_tc128_enabled();
        for b in 0..RVS_DEC_LAYERS as usize {
            let k_all = rvs_buf_new(ctx, 2 * (nkp + 128) * 64 * 2, 1);
            let v_t = rvs_buf_new(ctx, 2 * (nkp + 128) * 64 * 2, 1);
            /* vblk is only used by the SIMT fallback path; the TC128 path reads
               token-major V directly. */
            let vblk = if tc128 {
                rvs_buf::default()
            } else {
                rvs_buf_new(ctx, 2 * 4 * nb_i as usize * 64 * 64 * 2, 1)
            };
            (*ds).k_all[b] = k_all;
            (*ds).v_t[b] = v_t;
            (*ds).vblk[b] = vblk;
            if k_all.mtl.is_null() || v_t.mtl.is_null() || (!tc128 && vblk.mtl.is_null()) {
                return Err(format!("alloc dec block {b} buffers failed"));
            }
            let pk = rvs_buf_new(ctx, n * 128 * 2, 1);
            let pv = rvs_buf_new(ctx, n * 128 * 2, 1);
            (*ds).prevK[b] = pk;
            (*ds).prevV[b] = pv;
            if pk.mtl.is_null() || pv.mtl.is_null() {
                return Err(format!("alloc dec block {b} buffers failed"));
            }
        }
        for s in 0..2usize {
            /* +128 tokens tail slack: TC128 reads a 64-key block starting at the
               bbox left edge, which can run up to 63 tokens past the last plane of
               the last layer. */
            let cbytes = RVS_DEC_LAYERS as usize * 2 * nkc * 64 * 2 + 128 * 64 * 2;
            let keys = rvs_buf_new(ctx, cbytes, 1);
            let vals = rvs_buf_new(ctx, cbytes, 1);
            (*ds).cond[s].keys = keys;
            (*ds).cond[s].vals = vals;
            if keys.mtl.is_null() || vals.mtl.is_null() {
                return Err(format!("alloc dec cond {s} buffers failed"));
            }
        }
        Ok(ds)
    }
}

pub unsafe fn state_free(ctx: *mut rvs_ctx, ds: *mut rvs_dec_state) {
    unsafe {
        {
            let s = &*ds;
            for b in [
                s.lr_f16,
                s.bic,
                s.c0,
                s.c1,
                s.c2,
                s.c3,
                s.im2col,
                s.x,
                s.hn,
                s.qraw,
                s.q_rot,
                s.kraw,
                s.ck_n,
                s.cv_n,
                s.ao,
                s.ao2,
                s.gu,
                s.act,
                s.ff,
                s.sh1,
                s.sh2,
                s.px,
                s.cond_in,
                s.tc_s,
                s.tc_meta,
            ] {
                rvs_buf_free(ctx, b);
            }
            let depth = s
                .out_depth
                .clamp(0, RVS_DEC_OUT_RING_MAX as i32) as usize;
            for i in 0..depth {
                rvs_buf_free(ctx, s.out_ring[i]);
            }
            for i in 0..RVS_DEC_LAYERS as usize {
                if !s.vblk[i].mtl.is_null() {
                    rvs_buf_free(ctx, s.vblk[i]);
                }
                rvs_buf_free(ctx, s.k_all[i]);
                rvs_buf_free(ctx, s.v_t[i]);
                rvs_buf_free(ctx, s.prevK[i]);
                rvs_buf_free(ctx, s.prevV[i]);
            }
            for i in 0..2usize {
                rvs_buf_free(ctx, s.cond[i].keys);
                rvs_buf_free(ctx, s.cond[i].vals);
            }
        }
        drop(Box::from_raw(ds));
    }
}

pub unsafe fn state_out(ds: *mut rvs_dec_state) -> rvs_buf {
    unsafe { (*ds).out_ring[(*ds).out_slot as usize] }
}

pub unsafe fn state_commit_out(ds: *mut rvs_dec_state) -> rvs_buf {
    unsafe {
        let b = (*ds).out_ring[(*ds).out_slot as usize];
        (*ds).out_slot = ((*ds).out_slot + 1) % (*ds).out_depth;
        b
    }
}

pub unsafe fn state_out_depth(ds: *mut rvs_dec_state) -> i32 {
    unsafe { (*ds).out_depth }
}
