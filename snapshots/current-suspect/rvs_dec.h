#ifndef RVS_DEC_H
#define RVS_DEC_H

#include "rvs_common.h"

typedef struct rvs_dec_state rvs_dec_state;

int rvs_dec_load(rvs_ctx *ctx, rvs_dec_weights *dw, const char *weights_dir,
                 char *err, size_t err_size);
void rvs_dec_free(rvs_ctx *ctx, rvs_dec_weights *dw);

rvs_dec_state *rvs_dec_state_new(rvs_ctx *ctx, rvs_dec_weights *dw, int Hp, int Wp,
                                 char *err, size_t err_size);
void rvs_dec_state_free(rvs_ctx *ctx, rvs_dec_state *ds);

/* Emit an endpoint condition (10 blocks of rotated keys + transposed values) into slot 0/1.
 * latent_f32 is the reference latent f32 [th*tw*48] (from the generator z). */
int rvs_dec_prepare_condition(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds, int slot,
                              rvs_buf latent_f32, char *err, size_t err_size);
/* Fresh rolling video memory over (start_slot, end_slot). */
int rvs_dec_begin_stream(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds,
                         int start_slot, int end_slot, char *err, size_t err_size);
/* One LR frame: lr_native_f32 [Hp*Wp*3] in [-1,1] -> out_f32 cropped [H*4,W*4,3]. */
int rvs_dec_step(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds, int H, int W,
                 rvs_buf lr_native_f32, rvs_buf out_f32, char *err, size_t err_size);
rvs_buf *rvs_dec_state_out(rvs_dec_state *ds);

/* Output ring depth: rvs_dec_step writes the current slot; commit_out hands that slot
 * to the caller (so it can be encoded off the critical path) and advances. */
#define RVS_DEC_OUT_RING_MAX 4
rvs_buf *rvs_dec_state_commit_out(rvs_dec_state *ds);
int rvs_dec_state_out_depth(rvs_dec_state *ds);

#endif
