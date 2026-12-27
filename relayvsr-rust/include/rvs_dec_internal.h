#ifndef RVS_DEC_INTERNAL_H
#define RVS_DEC_INTERNAL_H

#include "rvs_dec.h"

/* Shared with the native Rust executor. Ownership remains with rvs_ctx / the
   state object; rvs_buf values are lightweight views. */
struct rvs_dec_state {
    int Hp, Wp, th, tw, n, np, nkc, nkp, nb;
    int ntx, nty, qtiles;
    int ntx8, nty8, tiles8;
    int frame, has_prev, same_cond;
    int cur_start, cur_end;
    rvs_upsample_args upa;
    rvs_buf lr_f16, bic, c0, c1, c2, c3, im2col;
    rvs_buf x, hn, qraw, q_rot, kraw, ck_n, cv_n, ao, ao2, gu, act, ff, sh1, sh2, px, cond_in;
    rvs_buf out_ring[RVS_DEC_OUT_RING_MAX];
    int out_depth, out_slot;
    rvs_buf tc_s, tc_meta;
    rvs_buf vblk[RVS_DEC_LAYERS];
    rvs_buf k_all[RVS_DEC_LAYERS], v_t[RVS_DEC_LAYERS];
    rvs_buf prevK[RVS_DEC_LAYERS], prevV[RVS_DEC_LAYERS];
    struct { rvs_buf keys, vals; } cond[2];
};

#endif
