#ifndef RVS_GEN_INTERNAL_H
#define RVS_GEN_INTERNAL_H

#include "rvs_gen.h"

/* Shared with the native Rust executor. Ownership remains with rvs_ctx / the
   state object; rvs_buf values are lightweight views. */
struct rvs_gen_state {
    int Hp, Wp, h, w, ph, pw, n, np, nkpad;
    int ntx, nty, qtiles, tc_attn, kv_i8;
    int L1, Mp1;
    int frame;
    rvs_upsample_args upa;
    rvs_buf lr_native, noise, z, up;
    rvs_buf lq_unshuf, lq_c1, lq_c1n, lq_im2col, lq_c2, lq_c2n, lqt;
    rvs_buf patch_x, patch_o, x, buf_a, buf_b, qn, kt, vt, sa, ffb;
    rvs_buf qx, xs, q_rot, k_rot, scores, P, yproj, pred, vt_compact, v_tmp;
    int dbg; rvs_buf dbgbuf[16];
};

#endif
