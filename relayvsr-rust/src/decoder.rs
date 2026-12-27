use crate::ffi::*;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::time::Instant;

pub const LAYERS: usize = 10;
pub const QH: u32 = 4;
pub const QW: u32 = 8;
pub const COND_QH: u32 = 4;
pub const COND_QW: u32 = 8;

pub struct Decoder {
    ctx: *mut rvs_ctx,
    weights: *mut rvs_dec_weights,
    state: *mut rvs_dec_state,
}

impl Decoder {
    pub fn new(ctx: *mut rvs_ctx, weights: *mut rvs_dec_weights, state: *mut rvs_dec_state) -> Self {
        Self { ctx, weights, state }
    }
    #[inline]
    #[allow(clippy::mut_from_ref)] // Metal state is mutated through the engine's unique owner.
    pub fn s(&self) -> &mut rvs_dec_state { unsafe { &mut *self.state } }
    #[inline] pub fn w(&self) -> &rvs_dec_weights { unsafe { &*self.weights } }

    pub fn begin(&self) -> Result<(), String> { check(unsafe { rvs_begin(self.ctx) }, self.ctx, "begin") }
    pub fn submit(&self) -> Result<(), String> { check(unsafe { rvs_submit(self.ctx) }, self.ctx, "submit") }

    fn prof_mark(&self, on: bool, slot: usize, acc: &mut [f64; 8], last: &mut Instant) -> Result<(), String> {
        if on {
            self.submit()?;
            let now = Instant::now();
            acc[slot] += now.duration_since(*last).as_secs_f64();
            *last = now;
        }
        Ok(())
    }

    fn dsnap(&self, b: rvs_buf, name: &str, elems: usize, is_f32: bool) -> Result<(), String> {
        let Some(pre) = std::env::var_os("RVS_DEC_DUMP") else { return Ok(()); };
        self.submit()?;
        let path = format!("{}{name}.bin", pre.to_string_lossy());
        let data: Vec<u8> = unsafe {
            let base = rvs_buf_ptr(b);
            if is_f32 {
                std::slice::from_raw_parts(base as *const u8, elems * 4).to_vec()
            } else {
                let p = base as *const u16;
                let mut v = Vec::with_capacity(elems * 4);
                for i in 0..elems {
                    v.extend_from_slice(&f16_to_f32(*p.add(i)).to_ne_bytes());
                }
                v
            }
        };
        std::fs::write(&path, data).map_err(|e| format!("write {path}: {e}"))
    }

    fn dsnap_tok(&self, b: rvs_buf, name: &str) -> Result<(), String> {
        let n = self.s().n as usize;
        self.dsnap(b, name, n * 512, false)
    }

    pub fn dispatch(&self, name: &str, groups: [u32; 3], threads: [u32; 3], bufs: &[rvs_buf], p: &impl Copy) -> Result<(), String> {
        let k = CString::new(name).unwrap();
        let ok = unsafe {
            rvs_dispatch(self.ctx, k.as_ptr(), groups[0], groups[1], groups[2],
                         threads[0], threads[1], threads[2], bufs.as_ptr(), bufs.len() as i32,
                         p as *const _ as *const c_void, std::mem::size_of_val(p))
        };
        if ok == 0 {
            return Err(format!("{name}: {}", ctx_error(self.ctx)));
        }
        Ok(())
    }

    pub fn linear(&self, w: rvs_buf, b: rvs_buf, bias: bool, n: u32, k: u32,
                  x: rvs_buf, out: rvs_buf, m: u32, mp: u32, gelu: bool) -> Result<(), String> {
        let bb = if bias { b } else { x };
        let ok = unsafe { rvs_f16_linear(self.ctx, w, bb, bias as i32, n, n, k, x, out, m, mp, gelu as i32) };
        check(ok, self.ctx, "f16 linear")
    }
    pub fn rms(&self, x: rvs_buf, w: rvs_buf, out: rvs_buf, rows: u32, dim: u32) -> Result<(), String> {
        let p = rvs_norm_args { eps: 1e-5, dim, rows };
        self.dispatch("rvs_rmsnorm_f16", [rows.div_ceil(8), 1, 1], [256, 1, 1], &[x, w, out], &p)
    }
    pub fn add(&self, a: rvs_buf, b: rvs_buf, out: rvs_buf, count: u32) -> Result<(), String> {
        self.dispatch("rvs_add_f16", [count.div_ceil(2048), 1, 1], [256, 1, 1], &[a, b, out], &count)
    }
    pub fn silu(&self, x: rvs_buf, out: rvs_buf, count: u32) -> Result<(), String> {
        self.dispatch("rvs_silu_f16", [count.div_ceil(2048), 1, 1], [256, 1, 1], &[x, out], &count)
    }
    pub fn swiglu(&self, x: rvs_buf, w: rvs_buf, out: rvs_buf, n: u32, np: u32) -> Result<(), String> {
        let p = rvs_linear_args { M: n, K: 512, N: 1408, Mp: np, Npad: 2816, has_bias: 0, gelu: 0 };
        self.dispatch("rvs_linear_swiglu_f16", [n.div_ceil(128), 22, 1], [256, 1, 1], &[x, w, x, out], &p)
    }
    pub fn add_norm(&self, a: rvs_buf, b: rvs_buf, w: rvs_buf, out: rvs_buf, hn: rvs_buf, n: u32) -> Result<(), String> {
        let p = rvs_addnorm_args { rows: n, dim: 512, eps: 1e-5 };
        self.dispatch("rvs_add_rmsnorm_f16", [n.div_ceil(8), 1, 1], [256, 1, 1], &[a, b, w, out, hn], &p)
    }

    pub fn prepare_condition(&self, slot: i32, latent: rvs_buf) -> Result<(), String> {
        let n = self.s().n as u32; let np = self.s().np as u32; let nkc = self.s().nkc as u32;
        let tw = self.s().tw as u32; let th = self.s().th as u32;
        let nty4 = (th + 3) / 4;
        let tiles4 = ((tw + 7) / 8) * nty4;
        let ck = self.s().cond[slot as usize].keys;
        let cv = self.s().cond[slot as usize].vals;
        let kstride = (2 * nkc * 64 * 2) as usize;
        let vstride = (2 * 64 * nkc * 2) as usize;
        self.begin()?;
        let pad = rvs_pad48_args { n, np };
        self.dispatch("rvs_pad48_f16", [n, 1, 1], [64, 1, 1], &[latent, self.s().cond_in], &pad)?;
        self.linear(self.w().cond_proj_w, self.w().cond_proj_b, true, 512, 64, self.s().cond_in, self.s().x, n, np, false)?;
        self.rms(self.s().x, self.w().cond_norm, self.s().hn, n, 512)?;
        let ba = rvs_binary_args { rows: n, dim: 512 };
        self.dispatch("rvs_add_vec_f16", [2, n, 1], [256, 1, 1], &[self.s().hn, self.w().cond_type_emb, self.s().x], &ba)?;
        self.dsnap_tok(self.s().x, "cond_tokens")?;
        for i in 0..LAYERS {
            let bw = self.w().blk[i];
            let ki = unsafe { rvs_buf_view(ck, kstride * i, kstride) };
            let vi = unsafe { rvs_buf_view(cv, vstride * i, vstride) };
            self.rms(self.s().x, bw.anorm, self.s().hn, n, 512)?;
            self.linear(bw.q_w, bw.q_b, true, 512, 512, self.s().hn, self.s().qraw, n, np, false)?;
            let rq = rvs_dec_rope_q_args {
                n, np, pw: tw, t: 0, tiled: 2, qh: COND_QH, qw: COND_QW,
                ntx: self.s().ntx8 as u32,
                nty: nty4,
                slots: (tiles4 * 128) as u32,
            };
            self.dispatch("rvs_dec_rope_q_f16", [n.div_ceil(8), 1, 1], [256, 1, 1], &[self.s().qraw, self.w().rope_inv, self.s().q_rot], &rq)?;
            self.linear(bw.ck_w, bw.ck_b, true, 128, 512, self.s().hn, self.s().kraw, n, np, false)?;
            self.rms(self.s().kraw, bw.knorm, self.s().ck_n, 2 * n, 64)?;
            if i == 0 { self.dsnap(self.s().ck_n, "cond_b0_ck", n as usize * 128, false)?; }
            if i == 9 { self.dsnap(self.s().ck_n, "cond_b9_ck", n as usize * 128, false)?; }
            let rk = rvs_dec_rope_kc_args { n, nkpad: nkc, pw: tw, t: 0 };
            self.dispatch("rvs_dec_rope_k_cond_f16", [n, 2, 1], [32, 1, 1], &[self.s().ck_n, self.w().rope_inv, ki], &rk)?;
            self.linear(bw.cv_w, bw.cv_b, true, 128, 512, self.s().hn, self.s().kraw, n, np, false)?;
            self.rms(self.s().kraw, bw.vnorm, self.s().cv_n, 2 * n, 64)?;
            if i == 0 { self.dsnap(self.s().cv_n, "cond_b0_cv", n as usize * 128, false)?; }
            if i == 9 { self.dsnap(self.s().cv_n, "cond_b9_cv", n as usize * 128, false)?; }
            let tg = rvs_dec_tok_to_g_args { n, nkc };
            self.dispatch("rvs_dec_tok_to_g_f16", [((2 * n * 64) as u32).div_ceil(256), 1, 1], [256, 1, 1], &[self.s().cv_n, vi], &tg)?;
            let mut ta: rvs_dec_tc128_args = unsafe { std::mem::zeroed() };
            ta.n = n; ta.np = np; ta.nkp = nkc; ta.tw = tw; ta.th = th;
            ta.nplanes = 1; ta.active_mask = 1;
            ta.win0[0] = 48; ta.win1[0] = 48;
            ta.k_group_stride = nkc * 64; ta.v_group_stride = nkc * 64; ta.out_stride = 512;
            ta.qtiles = tiles4; ta.qh = QH; ta.qw = QW;
            ta.ntx = self.s().ntx8 as u32; ta.nty = nty4;
            self.dispatch("rvs_dec_tc128_attn_v2_f16", [ta.qtiles, 2, 1], [256, 1, 1],
                          &[self.s().q_rot, ki, vi, self.s().ao, self.s().tc_s, self.s().tc_meta], &ta)?;
            self.linear(bw.out_w, bw.out_b, true, 512, 512, self.s().ao, self.s().ao2, n, np, false)?;
            self.add(self.s().x, self.s().ao2, self.s().x, n * 512)?;
            self.rms(self.s().x, bw.ff_norm, self.s().hn, n, 512)?;
            self.swiglu(self.s().hn, bw.gu_w, self.s().act, n, np)?;
            self.linear(bw.down_w, self.s().hn, false, 512, 1408, self.s().act, self.s().ff, n, np, false)?;
            self.add(self.s().x, self.s().ff, self.s().x, n * 512)?;
        }
        self.dsnap_tok(self.s().x, "cond_hidden")?;
        self.submit()
    }

    pub fn begin_stream(&self, start: i32, end: i32) -> Result<(), String> {
        let n = self.s().n as u32; let nkc = self.s().nkc as u32; let nkp = self.s().nkp as u32;
        self.s().cur_start = start; self.s().cur_end = end;
        self.s().same_cond = (start == end) as i32;
        self.s().frame = 0; self.s().has_prev = 0;
        let kstride = (2 * nkc * 64 * 2) as usize;
        let vstride = (2 * 64 * nkc * 2) as usize;
        self.begin()?;
        for b in 0..LAYERS {
            let sk = unsafe { rvs_buf_view(self.s().cond[start as usize].keys, kstride * b, kstride) };
            let ek = unsafe { rvs_buf_view(self.s().cond[end as usize].keys, kstride * b, kstride) };
            let sv = unsafe { rvs_buf_view(self.s().cond[start as usize].vals, vstride * b, vstride) };
            let ev = unsafe { rvs_buf_view(self.s().cond[end as usize].vals, vstride * b, vstride) };
            for plane in 0..if self.s().same_cond != 0 { 1 } else { 2 } {
                let ca = rvs_dec_copy_args { n, nkc, nkp, plane };
                let src_k = if plane == 0 { sk } else { ek };
                let src_v = if plane == 0 { sv } else { ev };
                let groups = [((2 * n * 8) as u32).div_ceil(256), 1, 1];
                self.dispatch("rvs_dec_copy_cond_keys_f16", groups, [256, 1, 1], &[src_k, self.s().k_all[b]], &ca)?;
                self.dispatch("rvs_dec_copy_cond_keys_f16", groups, [256, 1, 1], &[src_v, self.s().v_t[b]], &ca)?;
            }
        }
        self.submit()
    }

    pub fn step(&self, h: usize, w: usize, lr: rvs_buf, out: rvs_buf) -> Result<(), String> {
        self.step_impl(h, w, lr, out, false)
    }

    pub fn warmup(&self, h: usize, w: usize, lr: rvs_buf, out: rvs_buf) -> Result<(), String> {
        self.step_impl(h, w, lr, out, true)
    }

    fn step_impl(&self, h: usize, w: usize, lr: rvs_buf, out: rvs_buf, warmup: bool) -> Result<(), String> {
        let trim_warmup = warmup && std::env::var_os("RVS_DEC_DUMP").is_none();
        let hp = self.s().Hp as usize; let wp = self.s().Wp as usize;
        let n = self.s().n as u32; let np = self.s().np as u32; let nkp = self.s().nkp as u32;
        let tw = self.s().tw as u32; let th = self.s().th as u32;
        let nty4 = (th + 3) / 4;
        let tiles4 = ((tw + 7) / 8) * nty4;
        let has_prev = self.s().frame > 0;
        self.s().has_prev = has_prev as i32;
        let prof_on = std::env::var_os("RVS_PROF").is_some();
        let mut prof_acc = [0.0f64; 8];
        let mut prof_last = Instant::now();
        self.begin()?;
        let cnt = (hp * wp * 3) as u32;
        self.dispatch("rvs_cast_f32_f16", [cnt.div_ceil(256), 1, 1], [256, 1, 1], &[lr, self.s().lr_f16], &cnt)?;
        if !trim_warmup {
            if crate::gen_model::rvs_scale() == 2 {
                let upc = (2 * hp * 2 * wp * 3) as u32;
                self.dispatch("rvs_bicubic_x2_f32_f16", [upc.div_ceil(256), 1, 1], [256, 1, 1], &[lr, self.s().bic], &self.s().upa)?;
            } else {
                let upc = (4 * hp * 4 * wp * 3) as u32;
                self.dispatch("rvs_bicubic_x4_f32_f16", [upc.div_ceil(256), 1, 1], [256, 1, 1], &[lr, self.s().bic], &self.s().upa)?;
            }
        }
        let ca = rvs_conv2d_args { H: hp as u32, W: wp as u32, Cin: 3, Cout: 64, KH: 3, KW: 3, stride: 2, pad: 1 };
        let total = ((hp / 2) * (wp / 2) * 64) as u32;
        self.dispatch("rvs_conv2d_f16", [total.div_ceil(256), 1, 1], [256, 1, 1],
                      &[self.s().lr_f16, self.w().lr_w[0], self.w().lr_b[0], self.s().c0], &ca)?;
        self.silu(self.s().c0, self.s().c0, total)?;
        // x2 Flash encoder uses last_stride=2 for layers.4 (so latent grid = hp/8);
        // x4 uses last_stride=1 (latent grid = hp/4). layers.2 (stride 2) always maps
        // the hp/2 feature map to hp/4 positions.
        let is_x2 = crate::gen_model::rvs_scale() == 2;
        let n2 = ((hp / 4) * (wp / 4)) as u32;
        let np2 = (n2 + 255) & !255;
        let cb = rvs_im2col_f16_args { H: (hp / 2) as u32, W: (wp / 2) as u32, Cin: 64, KH: 3, KW: 3, stride: 2, pad: 1 };
        self.dispatch("rvs_im2col_f16", [n2, 1, 1], [256, 1, 1], &[self.s().c0, self.s().im2col], &cb)?;
        self.linear(self.w().lr_w[1], self.w().lr_b[1], true, 128, 576, self.s().im2col, self.s().c1, n2, np2, false)?;
        self.silu(self.s().c1, self.s().c1, n2 * 128)?;
        let cc = if is_x2 {
            rvs_im2col_f16_args { H: th * 2, W: tw * 2, Cin: 128, KH: 3, KW: 3, stride: 2, pad: 1 }
        } else {
            rvs_im2col_f16_args { H: th, W: tw, Cin: 128, KH: 3, KW: 3, stride: 1, pad: 1 }
        };
        self.dispatch("rvs_im2col_f16", [n, 1, 1], [256, 1, 1], &[self.s().c1, self.s().im2col], &cc)?;
        self.linear(self.w().lr_w[2], self.w().lr_b[2], true, 128, 1152, self.s().im2col, self.s().c2, n, np, false)?;
        self.silu(self.s().c2, self.s().c2, n * 128)?;
        self.linear(self.w().lr_w[3], self.w().lr_b[3], true, 512, 128, self.s().c2, self.s().c3, n, np, false)?;
        self.rms(self.s().c3, self.w().lr_norm, self.s().x, n, 512)?;
        let ba = rvs_binary_args { rows: n, dim: 512 };
        self.dispatch("rvs_add_vec_f16", [2, n, 1], [256, 1, 1], &[self.s().x, self.w().video_type_emb, self.s().x], &ba)?;
        self.dsnap_tok(self.s().x, "dec_tokens")?;
        self.prof_mark(prof_on, 0, &mut prof_acc, &mut prof_last)?;
        let active = if has_prev { 0xF } else if self.s().same_cond != 0 { 0x9 } else { 0xB };
        for b in 0..LAYERS {
            let bw = self.w().blk[b];
            if b == 0 { self.rms(self.s().x, bw.anorm, self.s().hn, n, 512)?; }
            let kv_only = trim_warmup && b + 1 == LAYERS;
            if !kv_only {
                self.linear(bw.q_w, bw.q_b, true, 512, 512, self.s().hn, self.s().qraw, n, np, false)?;
                if b == 0 || b == 9 {
                    self.dsnap_tok(self.s().qraw, if b == 0 { "dec_b0_q" } else { "dec_b9_q" })?;
                }
                let rq = rvs_dec_rope_q_args {
                    n, np, pw: tw, t: 0, tiled: 2, qh: QH, qw: QW,
                    ntx: self.s().ntx8 as u32, nty: nty4, slots: (tiles4 * 128) as u32,
                };
                self.dispatch("rvs_dec_rope_q_f16", [n.div_ceil(8), 1, 1], [256, 1, 1], &[self.s().qraw, self.w().rope_inv, self.s().q_rot], &rq)?;
            }
            self.linear(bw.k_w, bw.k_b, true, 128, 512, self.s().hn, self.s().kraw, n, np, false)?;
            let kp = rvs_dec_kp_args { n, nkpad: nkp, pw: tw, has_prev: has_prev as u32 };
            self.dispatch("rvs_dec_k_norm_rope_planes_f16", [n.div_ceil(4), 1, 1], [256, 1, 1],
                          &[self.s().kraw, bw.knorm, self.s().prevK[b], self.w().rope_inv, self.s().k_all[b]], &kp)?;
            self.linear(bw.v_w, bw.v_b, true, 128, 512, self.s().hn, self.s().kraw, n, np, false)?;
            let vp = rvs_dec_vplanes_args { n, nkp, has_prev: has_prev as u32 };
            self.dispatch("rvs_dec_v_norm_planes_f16", [n.div_ceil(4), 1, 1], [256, 1, 1],
                          &[self.s().kraw, bw.vnorm, self.s().prevV[b], self.s().v_t[b]], &vp)?;
            self.prof_mark(prof_on, 1, &mut prof_acc, &mut prof_last)?;
            if !kv_only {
                let mut ta: rvs_dec_tc128_args = unsafe { std::mem::zeroed() };
                ta.n = n; ta.np = np; ta.nkp = nkp; ta.nb = self.s().nb as u32;
                ta.tw = tw; ta.th = th; ta.nplanes = 4; ta.active_mask = active;
                for p in 0..4 { ta.win0[p] = [48, 48, 24, 24][p]; ta.win1[p] = [48, 48, 24, 24][p]; }
                ta.k_group_stride = nkp * 64; ta.v_group_stride = nkp * 64; ta.out_stride = 512;
                ta.qtiles = tiles4; ta.qh = QH; ta.qw = QW;
                ta.ntx = self.s().ntx8 as u32; ta.nty = nty4;
                self.dispatch("rvs_dec_tc128_attn_v2_f16", [ta.qtiles, 2, 1], [256, 1, 1],
                              &[self.s().q_rot, self.s().k_all[b], self.s().v_t[b], self.s().ao, self.s().tc_s, self.s().tc_meta], &ta)?;
                self.prof_mark(prof_on, 2, &mut prof_acc, &mut prof_last)?;
                self.linear(bw.out_w, bw.out_b, true, 512, 512, self.s().ao, self.s().ao2, n, np, false)?;
                self.add_norm(self.s().x, self.s().ao2, bw.ff_norm, self.s().x, self.s().hn, n)?;
                self.swiglu(self.s().hn, bw.gu_w, self.s().act, n, np)?;
                self.linear(bw.down_w, self.s().hn, false, 512, 1408, self.s().act, self.s().ff, n, np, false)?;
                if b + 1 < LAYERS {
                    let next = self.w().blk[b + 1];
                    self.add_norm(self.s().x, self.s().ff, next.anorm, self.s().x, self.s().hn, n)?;
                } else {
                    self.add(self.s().x, self.s().ff, self.s().x, n * 512)?;
                }
                if b == 0 || b == 9 {
                    self.dsnap_tok(self.s().x, if b == 0 { "dec_b0_out" } else { "dec_b9_out" })?;
                }
                self.prof_mark(prof_on, 3, &mut prof_acc, &mut prof_last)?;
            }
        }
        if !trim_warmup {
            self.linear(self.w().sh_w, self.w().sh_b, true, 1024, 512, self.s().x, self.s().sh1, n, np, false)?;
            self.silu(self.s().sh1, self.s().sh2, n * 1024)?;
            self.linear(self.w().res_w, self.w().res_b, true, 768, 1024, self.s().sh2, self.s().px, n, np, false)?;
            let (ks, sc, sh, sw): (&str, u32, usize, usize) = if is_x2 {
                ("rvs_dec_out_f32_x2", 2, h * 2, w * 2)
            } else {
                ("rvs_dec_out_f32", 4, h * 4, w * 4)
            };
            let oa = rvs_dec_out_args { H: h as u32, W: w as u32, Wp: wp as u32, th, tw, S: sc };
            let total = (sh * sw * 3) as u32;
            self.dispatch(ks, [total.div_ceil(256), 1, 1], [256, 1, 1], &[self.s().px, self.s().bic, out], &oa)?;
            self.dsnap(self.s().bic, "dec_bicubic", sh * sw * 3, false)?;
            self.dsnap(self.s().px, "dec_px", n as usize * 768, false)?;
            self.dsnap(out, "dec_out", sh * sw * 3, true)?;
        }
        self.submit()?;
        if prof_on {
            prof_acc[4] += prof_last.elapsed().as_secs_f64();
            eprintln!(
                "[prof] embed {:.3} prep {:.3} attn {:.3} post {:.3} head {:.3}",
                prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3], prof_acc[4]
            );
        }
        self.s().frame += 1;
        Ok(())
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) & 1;
    let mut exp = ((h >> 10) as u32) & 0x1f;
    let mut mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            exp = 127 - 15 + 1;
            while mant & 0x400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ff;
            (sign << 31) | (exp << 23) | (mant << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn ctx_error(ctx: *mut rvs_ctx) -> String {
    unsafe {
        let p = rvs_ctx_error(ctx);
        if p.is_null() { return "unknown Metal error".into(); }
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}
fn check(v: i32, ctx: *mut rvs_ctx, what: &str) -> Result<(), String> {
    if v != 0 { Ok(()) } else { Err(format!("{what}: {}", ctx_error(ctx))) }
}

#[allow(dead_code)]
fn _assert_ptr<T>(p: *const T) -> *const c_char { p as *const c_char }
#[allow(dead_code)]
fn _null() -> *mut c_void { ptr::null_mut() }
