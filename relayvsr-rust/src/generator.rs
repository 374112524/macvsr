use crate::ffi::*;
use std::ffi::{CStr, CString, c_void};
use std::time::Instant;

pub const LAYERS: usize = RVS_GEN_LAYERS as usize;
pub const DIM: u32 = RVS_GEN_DIM;
pub const WIN_H: u32 = RVS_GEN_WIN_H;
pub const WIN_W: u32 = RVS_GEN_WIN_W;

/// Native Rust scheduler for `rvs_gen_step`.
///
/// The context, weights and state retain ownership; this value only borrows
/// them through raw pointers. Weight loading and state allocation stay in C.
pub struct Generator {
    ctx: *mut rvs_ctx,
    weights: *mut rvs_gen_weights,
    state: *mut rvs_gen_state,
}

impl Generator {
    pub fn new(
        ctx: *mut rvs_ctx,
        weights: *mut rvs_gen_weights,
        state: *mut rvs_gen_state,
    ) -> Self {
        Self {
            ctx,
            weights,
            state,
        }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)] // Metal state is mutated through the engine's unique owner.
    pub fn s(&self) -> &mut rvs_gen_state {
        unsafe { &mut *self.state }
    }

    #[inline]
    pub fn w(&self) -> &rvs_gen_weights {
        unsafe { &*self.weights }
    }

    pub fn begin(&self) -> Result<(), String> {
        check(unsafe { rvs_begin(self.ctx) }, self.ctx, "begin")
    }

    pub fn submit(&self) -> Result<(), String> {
        check(unsafe { rvs_submit(self.ctx) }, self.ctx, "submit")
    }

    fn prof_mark(&self, on: bool, slot: usize, acc: &mut [f64; 8], last: &mut Instant) -> Result<(), String> {
        if on {
            self.submit()?;
            let now = Instant::now();
            acc[slot] += now.duration_since(*last).as_secs_f64();
            *last = now;
        }
        Ok(())
    }

    fn snap_bf16(&self, b: rvs_buf, name: &str, elems: usize) -> Result<(), String> {
        if self.s().dbg == 0 {
            return Ok(());
        }
        self.submit()?;
        let pre = std::env::var("RVS_DUMP").unwrap_or_default();
        let path = format!("{pre}{name}.bin");
        let p = unsafe { rvs_buf_ptr(b) } as *const u16;
        let mut out = Vec::with_capacity(elems * 4);
        for i in 0..elems {
            let f = f32::from_bits((unsafe { *p.add(i) } as u32) << 16);
            out.extend_from_slice(&f.to_ne_bytes());
        }
        std::fs::write(&path, out).map_err(|e| format!("write {path}: {e}"))
    }

    fn snap_tok(&self, b: rvs_buf, name: &str) -> Result<(), String> {
        let n = self.s().n as usize;
        self.snap_bf16(b, name, n * 3072)
    }

    pub fn dispatch(
        &self,
        name: &str,
        groups: [u32; 3],
        threads: [u32; 3],
        bufs: &[rvs_buf],
        params: &impl Copy,
    ) -> Result<(), String> {
        let kernel = CString::new(name).unwrap();
        let ok = unsafe {
            rvs_dispatch(
                self.ctx,
                kernel.as_ptr(),
                groups[0],
                groups[1],
                groups[2],
                threads[0],
                threads[1],
                threads[2],
                bufs.as_ptr(),
                bufs.len() as i32,
                params as *const _ as *const c_void,
                std::mem::size_of_val(params),
            )
        };
        if ok == 0 {
            return Err(format!("{name}: {}", ctx_error(self.ctx)));
        }
        Ok(())
    }

    /// Equivalent to C's `rvs_buf_view`, without relying on bindgen emitting
    /// the inline function. `cpu` deliberately remains the parent base pointer.
    #[inline]
    fn view(parent: rvs_buf, offset: usize, bytes: usize) -> rvs_buf {
        rvs_buf {
            bytes,
            offset: parent.offset + offset,
            own: 0,
            ..parent
        }
    }

    #[inline]
    fn mod_row(&self, b: rvs_buf, row: usize) -> rvs_buf {
        Self::view(b, row * DIM as usize * 4, DIM as usize * 4)
    }

    pub fn linear(
        &self,
        w: &rvs_wlin,
        x: rvs_buf,
        out: rvs_buf,
        m: u32,
        mp: u32,
        gelu: bool,
    ) -> Result<(), String> {
        self.linear_q(w, x, out, m, mp, gelu, true)
    }

    fn linear_q(
        &self,
        w: &rvs_wlin,
        x: rvs_buf,
        out: rvs_buf,
        m: u32,
        mp: u32,
        gelu: bool,
        quantize: bool,
    ) -> Result<(), String> {
        let (qx, xs) = {
            let s = self.s();
            (s.qx, s.xs)
        };
        let w8 = self.w().w8;
        let ok = if w8 != 0 {
            unsafe {
                rvs_w8_linear_ex(
                    self.ctx,
                    &w.q,
                    &w.scales,
                    &w.bias,
                    w.has_bias,
                    w.N,
                    w.Npad,
                    w.K,
                    x,
                    qx,
                    xs,
                    out,
                    m,
                    mp,
                    gelu as i32,
                    if quantize { 0 } else { 1 },
                    w.convrot,
                )
            }
        } else {
            unsafe {
                rvs_bf16_linear(
                    self.ctx,
                    w.wbf,
                    w.bias,
                    w.has_bias,
                    w.N,
                    w.Npad,
                    w.K,
                    x,
                    out,
                    m,
                    mp,
                    gelu as i32,
                )
            }
        };
        check(ok, self.ctx, "generator linear")
    }

    fn bf16_linear(
        &self,
        w: rvs_buf,
        bias: rvs_buf,
        n: u32,
        np: u32,
        k: u32,
        x: rvs_buf,
        out: rvs_buf,
        m: u32,
        mp: u32,
    ) -> Result<(), String> {
        let ok = unsafe { rvs_bf16_linear(self.ctx, w, bias, 1, n, np, k, x, out, m, mp, 0) };
        check(ok, self.ctx, "generator bf16 linear")
    }

    /// Execute one generator frame using `s.noise` and `s.z`, matching the
    /// stable C ABI wrapper used by `rvs_rust_gen_step`.
    pub fn step(&self) -> Result<(), String> {
        let (noise_f32, z_out) = {
            let s = self.s();
            (s.noise, s.z)
        };
        self.step_buffers(noise_f32, z_out)
    }

    /// Compatibility entry point for the existing engine integration.
    #[inline]
    pub fn run(&self) -> Result<(), String> {
        self.step()
    }

    /// Port of `rvs_gen_step`. As in C, `noise_f32` is unused: patch unfolding
    /// and final subtraction read `s.noise`; only `z_out` selects the output.
    pub fn step_buffers(&self, noise_f32: rvs_buf, z_out: rvs_buf) -> Result<(), String> {
        let _ = noise_f32;

        let frame = self.s().frame;
        let hp = self.s().Hp as u32;
        let wp = self.s().Wp as u32;
        let h = self.s().h as u32;
        let w = self.s().w as u32;
        let ph = self.s().ph as u32;
        let pw = self.s().pw as u32;
        let n = self.s().n as u32;
        let np = self.s().np as u32;
        let nkpad = self.s().nkpad as u32;
        let l1 = self.s().L1 as u32;
        let mp1 = self.s().Mp1 as u32;
        let gscale = crate::gen_model::rvs_scale();
        let total_up = (4 * hp) * (4 * wp) * 3;

        let prof_on = std::env::var_os("RVS_PROF").is_some();
        let mut prof_acc = [0.0f64; 8];
        let mut prof_last = Instant::now();
        self.begin()?;

        // 1. LR native f32 -> bf16 (x4: bilinear x4; x2: direct native cast, no interpolation).
        let (upa, lr_native, up) = {
            let s = self.s();
            (s.upa, s.lr_native, s.up)
        };
        if gscale == 2 {
            let cnt = hp * wp * 3;
            self.dispatch(
                "rvs_cast_f32_bf16",
                [cnt.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[lr_native, up],
                &cnt,
            )?;
        } else {
            self.dispatch(
                "rvs_bilinear_x4_f32_bf16",
                [total_up.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[lr_native, up],
                &upa,
            )?;
        }

        // 2. Patch unfold + patch linear.
        let total = n * 192;
        let pa = rvs_patch_args {
            h: 2 * ph,
            w: 2 * pw,
        };
        let (noise, patch_x, patch_o) = {
            let s = self.s();
            (s.noise, s.patch_x, s.patch_o)
        };
        self.dispatch(
            "rvs_patch_unfold_bf16",
            [total.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[noise, patch_x],
            &pa,
        )?;
        self.bf16_linear(
            self.w().patch_w,
            self.w().patch_b,
            3072,
            3072,
            192,
            patch_x,
            patch_o,
            n,
            np,
        )?;

        // 3. LQ projection chain.
        let unshuf_total = (mp1 as usize * if gscale == 2 { 192 } else { 768 } + 255) as u32;
        let unshuf_groups = unshuf_total / 256;
        let lua = rvs_lq_unshuffle_args { h, w, factor: 16, ch: 768 };
        let (lq_unshuf, lq_c1, lq_c1n, lq_im2col, lq_c2, lq_c2n, lqt, x) = {
            let s = self.s();
            (
                s.lq_unshuf,
                s.lq_c1,
                s.lq_c1n,
                s.lq_im2col,
                s.lq_c2,
                s.lq_c2n,
                s.lqt,
                s.x,
            )
        };
        self.dispatch(
            if gscale == 2 { "rvs_lq_unshuffle_bf16_x2" } else { "rvs_lq_unshuffle_bf16" },
            [unshuf_groups, 1, 1],
            [256, 1, 1],
            &[up, lq_unshuf],
            &lua,
        )?;
        let lq_conv1 = self.w().lq_conv1;
        self.linear(&lq_conv1, lq_unshuf, lq_c1, l1, mp1, false)?;
        let na1 = rvs_norm_args {
            eps: 1e-6,
            dim: 768,
            rows: l1,
        };
        let lq_norm1 = self.w().lq_norm1;
        self.dispatch(
            "rvs_rmsnorm_silu_bf16",
            [l1.div_ceil(8), 1, 1],
            [256, 1, 1],
            &[lq_c1, lq_norm1, lq_c1n],
            &na1,
        )?;
        let ia = rvs_im2col_args {
            h,
            w,
            ph,
            pw,
            cin: 768,
        };
        self.dispatch(
            "rvs_im2col3x3_bf16",
            [n, 1, 1],
            [256, 1, 1],
            &[lq_c1n, lq_im2col],
            &ia,
        )?;
        let lq_conv2 = self.w().lq_conv2;
        self.linear(&lq_conv2, lq_im2col, lq_c2, n, np, false)?;
        let na2 = rvs_norm_args {
            eps: 1e-6,
            dim: 3072,
            rows: n,
        };
        let lq_norm2 = self.w().lq_norm2;
        self.dispatch(
            "rvs_rmsnorm_silu_bf16",
            [n.div_ceil(8), 1, 1],
            [256, 1, 1],
            &[lq_c2, lq_norm2, lq_c2n],
            &na2,
        )?;
        let lq_out = self.w().lq_out;
        self.linear(&lq_out, lq_c2n, lqt, n, np, false)?;
        let total = np * 3072;
        self.dispatch(
            "rvs_add_bf16",
            [total.div_ceil(2048), 1, 1],
            [256, 1, 1],
            &[patch_o, lqt, x],
            &total,
        )?;
        self.snap_tok(lqt, "lq")?;
        self.snap_tok(x, "x0")?;
        self.snap_tok(patch_o, "patch_o")?;
        self.prof_mark(prof_on, 0, &mut prof_acc, &mut prof_last)?;

        // Frame positions and self-attention window parameters.
        let valid_i32 = if frame + 1 < 4 { frame + 1 } else { 4 };
        let valid = valid_i32 as u32;
        let origin = if frame - 7 > 0 { frame - 7 } else { 0 };
        let t_q = frame - origin;
        let mut t_slots = [0i32; 4];
        for sl in 0..valid_i32 {
            let d = ((frame - sl) % 4 + 4) % 4;
            let fid = frame - d;
            t_slots[sl as usize] = fid - origin;
        }
        let nk_valid = valid * n;
        let nk_eff = if valid == 4 {
            nkpad
        } else {
            (valid * n + 63) & !63
        };
        let has_mask = (WIN_H < ph || WIN_W < pw) as u32;
        let wh = WIN_H.min(ph);
        let ww = WIN_W.min(pw);
        let attn_scale = 1.0f32 / 128.0f32.sqrt();
        let ntx = self.s().ntx as u32;
        let nty = self.s().nty as u32;
        let qtiles = self.s().qtiles as u32;

        for i in 0..LAYERS {
            let bw = &self.w().blk[i];

            // --- self attention ---
            let ba = rvs_binary_args { rows: n, dim: 3072 };
            let (buf_a, buf_b, qn, kt, sa, ffb, q_rot, k_rot, scores, p_buf) = {
                let s = self.s();
                (
                    s.buf_a, s.buf_b, s.qn, s.kt, s.sa, s.ffb, s.q_rot, s.k_rot, s.scores, s.P,
                )
            };
            self.dispatch(
                "rvs_layernorm_mod_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[
                    x,
                    self.mod_row(bw.mod_f32, 1),
                    self.mod_row(bw.mod_f32, 0),
                    buf_a,
                ],
                &ba,
            )?;
            if i == 0 { self.snap_tok(buf_a, "b0_nh")?; }

            self.linear(&bw.a1q, buf_a, buf_b, n, np, false)?;
            let na = rvs_norm_args {
                eps: 1e-6,
                dim: 3072,
                rows: n,
            };
            self.dispatch(
                "rvs_rmsnorm_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[buf_b, bw.a1_nq, qn],
                &na,
            )?;
            if i == 0 { self.snap_tok(qn, "b0_q")?; }
            if self.s().tc_attn != 0 {
                let rq = rvs_dec_rope_q_args {
                    n,
                    np,
                    pw,
                    t: t_q,
                    tiled: 1,
                    qh: 8,
                    qw: 16,
                    ntx,
                    nty,
                    slots: qtiles * 128,
                };
                self.dispatch(
                    "rvs_gen_rope_q_tile_bf16",
                    [n, 24, 1],
                    [64, 1, 1],
                    &[qn, self.w().rope_inv, q_rot],
                    &rq,
                )?;
            } else {
                let rqa = rvs_rope_q_args { n, np, pw, t: t_q };
                self.dispatch(
                    "rvs_gen_rope_q_bf16",
                    [n, 24, 1],
                    [64, 1, 1],
                    &[qn, self.w().rope_inv, q_rot],
                    &rqa,
                )?;
            }
            if i == 0 {
                self.snap_bf16(Self::view(q_rot, 0, qtiles as usize * 128 * 2), "qrot0", qtiles as usize * 128)?;
            }

            /* a1k/a1v share buf_a with a1q (unchanged since), so qx/xs already hold its quantization. */
            self.linear_q(&bw.a1k, buf_a, buf_b, n, np, false, false)?;
            let slot = (frame % 4) as u32;
            // bf16 path norms directly into the ring slot (no kt -> ring copy);
            // i8 path quantizes from kt.
            let kdst = if self.s().kv_i8 != 0 {
                kt
            } else {
                Self::view(
                    bw.k_ring,
                    slot as usize * n as usize * 3072 * 2,
                    n as usize * 3072 * 2,
                )
            };
            self.dispatch(
                "rvs_rmsnorm_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[buf_b, bw.a1_nk, kdst],
                &na,
            )?;
            if i == 0 { self.snap_tok(kdst, "b0_k")?; }
            if self.s().kv_i8 != 0 {
                let kqa = rvs_kq_args { n, slot };
                self.dispatch(
                    "rvs_quant_k_ring_i8",
                    [n, 1, 1],
                    [256, 1, 1],
                    &[kt, bw.k_ring, bw.k_scale],
                    &kqa,
                )?;
            }

            self.linear_q(&bw.a1v, buf_a, buf_b, n, np, false, false)?;
            if i == 0 { self.snap_tok(buf_b, "b0_v")?; }
            let va = rvs_vring_args { n, nkpad, slot };
            if self.s().tc_attn != 0 && self.s().kv_i8 != 0 {
                self.dispatch(
                    "rvs_gen_v_to_tok_i8",
                    [n, 24, 1],
                    [128, 1, 1],
                    &[buf_b, bw.v_ring, bw.v_scale],
                    &va,
                )?;
            } else if self.s().tc_attn != 0 {
                self.dispatch(
                    "rvs_gen_v_to_tok_bf16",
                    [(n + 7) / 8, 24, 1],
                    [128, 1, 1],
                    &[buf_b, bw.v_ring],
                    &va,
                )?;
            } else {
                self.dispatch(
                    "rvs_gen_v_to_ring_bf16",
                    [(n + 31) / 32, 96, 1],
                    [32, 8, 1],
                    &[buf_b, bw.v_ring],
                    &va,
                )?;
            }

            let rka = rvs_rope_k_args {
                n,
                nkpad,
                pw,
                t: t_slots,
            };
            if self.s().kv_i8 != 0 {
                self.dispatch(
                    "rvs_gen_rope_k_i8",
                    [valid * n, 24, 1],
                    [64, 1, 1],
                    &[bw.k_ring, bw.k_scale, self.w().rope_inv, k_rot],
                    &rka,
                )?;
            } else {
                self.dispatch(
                    "rvs_gen_rope_k_bf16",
                    [valid * n, 24, 1],
                    [64, 1, 1],
                    &[bw.k_ring, self.w().rope_inv, k_rot],
                    &rka,
                )?;
            }
            if i == 0 {
                self.snap_bf16(Self::view(k_rot, 0, nkpad as usize * 128 * 2), "krot0", nkpad as usize * 128)?;
                if self.s().tc_attn != 0 {
                    self.snap_bf16(Self::view(bw.v_ring, 0, 2 * nkpad as usize * 64 * 2), "vtok0", 2 * nkpad as usize * 64)?;
                }
            }

            let mut v_src = bw.v_ring;
            if self.s().tc_attn != 0 && self.s().kv_i8 != 0 {
                let nkp32 = nkpad;
                let dtot = 24usize * 2 * nkpad as usize * 64;
                let v_tmp = self.s().v_tmp;
                self.dispatch(
                    "rvs_gen_v_dequant_i8",
                    [((dtot + 255) / 256) as u32, 1, 1],
                    [256, 1, 1],
                    &[bw.v_ring, bw.v_scale, v_tmp],
                    &nkp32,
                )?;
                v_src = v_tmp;
            }
            if self.s().tc_attn == 0 && nk_eff < nkpad {
                let ca = rvs_compact_vt_args {
                    nk_eff,
                    nk_max: nkpad,
                };
                let ctot = 24u32 * 128 * nk_eff;
                let vt_compact = self.s().vt_compact;
                self.dispatch(
                    "rvs_compact_vt_bf16",
                    [ctot.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &[bw.v_ring, vt_compact],
                    &ca,
                )?;
                v_src = vt_compact;
            }

            self.prof_mark(prof_on, 1, &mut prof_acc, &mut prof_last)?;
            if self.s().tc_attn != 0 {
                let ta = rvs_gen_tc128_args {
                    n,
                    np,
                    nkpad,
                    nk_valid,
                    tw: pw,
                    th: ph,
                    valid,
                    t_q: t_q as u32,
                    qh: 8,
                    qw: 16,
                    ntx,
                    nty,
                    qtiles,
                    win_h: wh,
                    win_w: ww,
                    // C's initializer passes 1 unconditionally here.
                    has_mask: 1,
                    scale: attn_scale,
                };
                let tkern = if ww == pw && (32..=40).contains(&pw) && pw % 4 == 0 {
                    "rvs_gen_tc128_attn_w40_bf16"
                } else {
                    "rvs_gen_tc128_attn_bf16"
                };
                self.dispatch(
                    tkern,
                    [qtiles, 24, 1],
                    [256, 1, 1],
                    &[q_rot, k_rot, v_src, sa],
                    &ta,
                )?;
            } else {
                for qs in (0..np).step_by(256) {
                    let qk = rvs_qk_bf16_args {
                        M: 256,
                        N: nk_eff,
                        np,
                        q_start: qs,
                        chunk: 256,
                        b_batch_stride: nkpad * 128,
                    };
                    self.dispatch(
                        "rvs_gemm_qk_bf16",
                        [2, nk_eff / 64, 24],
                        [128, 1, 1],
                        &[q_rot, k_rot, scores],
                        &qk,
                    )?;
                    let sm = rvs_softmax_gen_args {
                        M: 256,
                        N: nk_eff,
                        nk_valid,
                        n,
                        pw,
                        ph,
                        q_start: qs,
                        scale: attn_scale,
                        has_mask,
                        wh,
                        ww,
                    };
                    self.dispatch(
                        "rvs_softmax_gen_mask_f32_bf16",
                        [256 * 24, 1, 1],
                        [256, 1, 1],
                        &[scores, p_buf],
                        &sm,
                    )?;
                    let pv = rvs_pv_bf16_args {
                        chunk: 256,
                        K: nk_eff,
                        out_stride: 3072,
                        q_start: qs,
                    };
                    self.dispatch(
                        "rvs_gemm_pv_bf16",
                        [2, 2, 24],
                        [128, 1, 1],
                        &[p_buf, v_src, sa],
                        &pv,
                    )?;
                }
            }

            if i == 0 { self.snap_tok(sa, "b0_sa_raw")?; }
            self.linear(&bw.a1o, sa, buf_b, n, np, false)?;
            self.dispatch(
                "rvs_add_scaled_bf16",
                [DIM.div_ceil(1024), n, 1],
                [256, 1, 1],
                &[x, buf_b, self.mod_row(bw.mod_f32, 2), x],
                &ba,
            )?;
            if i == 0 { self.snap_tok(x, "b0_x1")?; }
            self.prof_mark(prof_on, 2, &mut prof_acc, &mut prof_last)?;

            // --- cross attention ---
            let da = rvs_dim_args { dim: 3072, rows: n };
            self.dispatch(
                "rvs_layernorm_affine_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[x, bw.norm2_w, bw.norm2_b, buf_a],
                &da,
            )?;
            if i == 0 { self.snap_tok(buf_a, "b0_nc")?; }
            self.linear(&bw.a2q, buf_a, buf_b, n, np, false)?;
            self.dispatch(
                "rvs_rmsnorm_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[buf_b, bw.a2_nq, qn],
                &na,
            )?;
            if i == 0 { self.snap_tok(qn, "b0_q2")?; }
            let ha = rvs_to_heads_args { n, np };
            self.dispatch(
                "rvs_tokens_to_heads_bf16",
                [(n * 384 + 255) / 256, 1, 1],
                [256, 1, 1],
                &[qn, q_rot],
                &ha,
            )?;
            if cross_tc_enabled() {
                let ctiles = n.div_ceil(128);
                let ca = rvs_gen_cross_args {
                    n,
                    np,
                    nk: 512,
                    qtiles: ctiles,
                    scale: attn_scale,
                };
                self.dispatch(
                    "rvs_gen_cross_attn_bf16",
                    [ctiles, 24, 1],
                    [256, 1, 1],
                    &[q_rot, self.w().cross[i].k, self.w().cross[i].v_tok, sa],
                    &ca,
                )?;
            } else {
                for qs in (0..np).step_by(256) {
                    let qk = rvs_qk_bf16_args {
                        M: 256,
                        N: 512,
                        np,
                        q_start: qs,
                        chunk: 256,
                        b_batch_stride: 512 * 128,
                    };
                    self.dispatch(
                        "rvs_gemm_qk_bf16",
                        [2, 8, 24],
                        [128, 1, 1],
                        &[q_rot, self.w().cross[i].k, scores],
                        &qk,
                    )?;
                    let sm = rvs_softmax_rows_args {
                        rows: 24 * 256,
                        N: 512,
                        scale: attn_scale,
                    };
                    self.dispatch(
                        "rvs_softmax_rows_f32_bf16",
                        [(24 * 256 + 7) / 8, 1, 1],
                        [256, 1, 1],
                        &[scores, p_buf],
                        &sm,
                    )?;
                    let pv = rvs_pv_bf16_args {
                        chunk: 256,
                        K: 512,
                        out_stride: 3072,
                        q_start: qs,
                    };
                    self.dispatch(
                        "rvs_gemm_pv_bf16",
                        [2, 2, 24],
                        [128, 1, 1],
                        &[p_buf, self.w().cross[i].vt, sa],
                        &pv,
                    )?;
                }
            }
            if i == 0 { self.snap_tok(sa, "b0_ca_raw")?; }
            self.linear(&bw.a2o, sa, buf_b, n, np, false)?;
            if i == 0 { self.snap_tok(buf_b, "b0_o2")?; }
            let total = np * 3072;
            self.dispatch(
                "rvs_add_bf16",
                [total.div_ceil(2048), 1, 1],
                [256, 1, 1],
                &[x, buf_b, x],
                &total,
            )?;
            if i == 0 { self.snap_tok(x, "b0_x2")?; }
            self.prof_mark(prof_on, 3, &mut prof_acc, &mut prof_last)?;

            // --- FFN; GELU is fused into ff1's epilogue. ---
            self.dispatch(
                "rvs_layernorm_mod_bf16",
                [n.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[
                    x,
                    self.mod_row(bw.mod_f32, 4),
                    self.mod_row(bw.mod_f32, 3),
                    buf_a,
                ],
                &ba,
            )?;
            self.linear(&bw.ff1, buf_a, ffb, n, np, true)?;
            self.linear(&bw.ff2, ffb, buf_b, n, np, false)?;
            self.dispatch(
                "rvs_add_scaled_bf16",
                [DIM.div_ceil(1024), n, 1],
                [256, 1, 1],
                &[x, buf_b, self.mod_row(bw.mod_f32, 5), x],
                &ba,
            )?;
            if i == 0 { self.snap_tok(x, "b0_out")?; }
            if i == 1 { self.snap_tok(x, "b1_out")?; }
            if i == 29 { self.snap_tok(x, "b29_out")?; }
            self.prof_mark(prof_on, 4, &mut prof_acc, &mut prof_last)?;
        }

        // Final norm + proj_out + unpatchify + z.
        let ba = rvs_binary_args { rows: n, dim: 3072 };
        let (om_scale, om_shift, yproj, pred) = {
            let w = self.w();
            let s = self.s();
            (w.om_scale, w.om_shift, s.yproj, s.pred)
        };
        let buf_a = self.s().buf_a;
        self.dispatch(
            "rvs_layernorm_mod_bf16",
            [n.div_ceil(8), 1, 1],
            [256, 1, 1],
            &[x, om_scale, om_shift, buf_a],
            &ba,
        )?;
        self.bf16_linear(
            self.w().proj_w,
            self.w().proj_b,
            192,
            192,
            3072,
            buf_a,
            yproj,
            n,
            np,
        )?;
        let ua = rvs_unpatch_args { ph, pw };
        self.dispatch(
            "rvs_unpatchify_bf16",
            [n, 1, 1],
            [192, 1, 1],
            &[yproj, pred],
            &ua,
        )?;
        self.snap_bf16(pred, "pred", (h * w * 48) as usize)?;
        let total = h * w * 48;
        self.dispatch(
            "rvs_sub_f32_bf16",
            [total.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[noise, pred, z_out],
            &total,
        )?;

        self.submit()?;
        if prof_on {
            prof_acc[6] += prof_last.elapsed().as_secs_f64();
            eprintln!(
                "[genprof] in+prep {:.3} qkv+rope+ring {:.3} selfattn+selfout {:.3} cross {:.3} ffn {:.3} final {:.3}",
                prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3], prof_acc[4], prof_acc[6]
            );
        }
        self.s().frame = frame + 1;
        Ok(())
    }

}

fn cross_tc_enabled() -> bool {
    std::env::var("RVS_GEN_CROSS").as_deref() == Ok("tc")
}

fn ctx_error(ctx: *mut rvs_ctx) -> String {
    unsafe {
        let p = rvs_ctx_error(ctx);
        if p.is_null() {
            return "unknown Metal error".into();
        }
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

fn check(value: i32, ctx: *mut rvs_ctx, what: &str) -> Result<(), String> {
    if value != 0 {
        Ok(())
    } else {
        Err(format!("{what}: {}", ctx_error(ctx)))
    }
}
