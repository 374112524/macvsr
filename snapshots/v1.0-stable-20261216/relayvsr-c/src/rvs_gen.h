#ifndef RVS_GEN_H
#define RVS_GEN_H

#include "rvs_common.h"

int rvs_gen_load(rvs_ctx *ctx, rvs_gen_weights *gw, const char *weights_dir, int w8,
                 char *err, size_t err_size);
void rvs_gen_free(rvs_ctx *ctx, rvs_gen_weights *gw);

struct rvs_gen_state;
struct rvs_gen_state *rvs_gen_state_new(rvs_ctx *ctx, rvs_gen_weights *gw, int Hp, int Wp,
                                        char *err, size_t err_size);
void rvs_gen_state_free(rvs_ctx *ctx, struct rvs_gen_state *st);

/* noise_f32: f32 [h*w*48] (CPU-filled shared buffer); lr_native: gs->lr_native (f32 [Hp*Wp*3] in [-1,1]);
 * z_out: f32 [h*w*48] reference latent (z buffer owned by state). */
int rvs_gen_step(rvs_ctx *ctx, rvs_gen_weights *gw, struct rvs_gen_state *st,
                 rvs_buf noise_f32, rvs_buf z_out, char *err, size_t err_size);
int rvs_gen_step_debug(rvs_ctx *ctx, rvs_gen_weights *gw, struct rvs_gen_state *st,
                       rvs_buf noise_f32, rvs_buf z_out, int stop_after_block, char *err, size_t err_size);

rvs_buf *rvs_gen_state_lr_native(struct rvs_gen_state *st);
rvs_buf *rvs_gen_state_noise(struct rvs_gen_state *st);
rvs_buf *rvs_gen_state_z(struct rvs_gen_state *st);
int rvs_gen_state_dims(struct rvs_gen_state *st, int *h, int *w, int *n);

#endif
