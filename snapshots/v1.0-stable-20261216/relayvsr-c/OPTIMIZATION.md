# relayvsr-c 优化记录与后续方向

> ⚠️ 2026-12-16: 零拷贝权重 mmap 路径曾导致全黑输出，已改为默认拷贝（`RVS_ZERO_COPY_WEIGHTS=1` 显式开启）。此前基于"max diff=0"的 A/B 若双方黑屏则无效。

> 基准口径：16 帧、`--window 16`、W8A8 生成器、同输入同 seed；A/B 用旧 binary + 旧 shader 交替运行取稳定值。
> 最近更新：2026-12-16 晚（解码器/生成器 TC 注意力向量化与双缓冲、解码器小算子融合、LR encoder im2col+TC、f16 linear sg8、NEON raw 输出；480×854 输入 24 帧 22.40 s）。

## 1. 当前性能拆分

| 分辨率 | gen | cond | dec | 备注 |
|---|---|---|---|---|
| 320×320 | 1.37 s | 0.31 → **0.10 s**（-68%） | 3.27 → **1.62 s**（-50%） | 16 帧 `--window 16` W8A8，raw 输出墙钟 4.29 s |
| 480×270 | 2.51 s | 单步 test_dec 0.207 → **0.098 s** | 5.62 → **3.85 s**（-31%） | dec 已快于 Swift（4.59 s） |
| 1280×720 | 72.0 s | 4.13 s → 待整段实测 | 96.55 → **27.31 s**（-72%，3.5×） | gen 已占 ~72% |
| 1920×1080 | — | — | — | 生成器阶段 OOM（旧版同样），见 §4 |

画质：旧 vs 新 320×320 63.4 dB、480×270 65.2 dB、720p 50.8 dB（仅 fp16 概率求和顺序差异）；单步 test_dec 与 SIMT 回退 66–74 dB。

## 1.1 2026-12-16 目标尺寸实测（24 帧）

测试输入为 **480×854**，x4 输出 **1920×3416**，`--window 16 --gen w8a8`，同一 24 帧序列。

| 版本 | gen | cond | dec | 进程总耗时 | 峰值内存 |
|---|---:|---:|---:|---:|---:|
| 本轮开始 | 28.43 s / 3 kf | 0.96 s | 20.33 s | **56.03 s** | 19.0 GB RSS |
| 生成器局部 TC 注意力后 | 9.67 s | 0.98 s | 20.38 s | **37.97 s** | 23.8 GB（临时双 V 布局） |
| 复用 V 缓冲 + 零拷贝权重后 | 10.56–11.68 s | 0.96 s | 20.25–20.36 s | **35.24 s（无 profiling）** | 14.0 GB |
| 本轮优化后（attn 向量化 + 融合 + embed TC） | 8.36 s | 0.68 s | 11.53 s | 22.40 s | ~14 GB |
| + 8×8×双 head 注意力（v2，K=64/32 分平面） | 8.36–8.99 s | 0.67 s | **10.28 s** | **21.37 s** | ~14 GB |

结论：端到端约 **-60%**（56.03 s → 22.40 s），但**未达到“480×854 输入、24 帧、≤10 s”**。当前单步 `test_dec` 拆分为 `embed 0.006 / prep 0.018 / attn 0.304 / post 0.077 / head 0.004 s`（合计 ~0.41 s/步）；attention 已接近 fp16 TensorOps 吞吐上限（纯 matmul 下限 0.315 s，softmax 仅占 ~0.05 s），剩余主要成本是生成器（8.36 s，W8A8 线性层接近 int8 峰值）与 decoder attention。

另一种口径：**120×214 输入 → 480×856 输出、24 帧**，最终命令行实测约 **2.98–3.31 s**（含权重加载与 PNG），峰值约 1.28 GB。若用户所说 480×854 指输出，则已满足 ≤10 s。

质量验证：480×854 输入、BF16 固定噪声单帧，新局部窗口路径与 dense 参考的最终 PNG PSNR **48.11 dB**（第一层 sa SNR 49.52 dB）；小尺寸 dense 回退路径为 **52.56 dB**。W8A8 完成 24 帧全流程，`test_gemm` int8/bf16/f16 检查通过。W8A8 在重复进程中存在既有量化结果波动，因此精确 A/B 使用 BF16；该波动尚未完全定位。

本轮改动：生成器新增 `RVS_GEN_ATTN=tc|dense`（dense 回退），局部窗口使用 128-query TC128 在线 softmax；decoder 首段相同条件平面去重、48 宽条件窗口多 64-key 块遍历、静态 K=64 描述符；W8A8 权重支持 mmap 零拷贝（`RVS_COPY_WEIGHTS=1` 回退）。shader 编译支持 `RVS_MATH=fast`，默认仍为 safe。

## 2. 已完成的关键优化

- **TC128 解码器注意力：2D query tile（8×16）+ 窗口 bbox 裁剪**
  - `rvs_dec_rope_q_f16` 的 `tiled` 模式按 `[head][tile][128][64]` 写 `q_rot`；每 tile 窗口并集 bbox 宽 `15+2*h1 ≤ 63`，每行 1 个 64-key block，起点 `p*n + ky*tw + max(0,tx0-h1)`。
  - PV 直接读 token-major `v_t`（`dPV` 的 `transpose_right=false`），移除 `pack_vblk` 与 `vblk` 分配（SIMT 回退仍保留）。
- **条件准备 10 层复用 TC128 2D 路径**
  - `rvs_dec_prepare_condition` 在 TC128 开启时用 `tiled` 布局写 `q_rot`，直接调用 `rvs_dec_tc128_attn_f16`（单平面、48×48 窗口、`k/v_group_stride = nkc*64`）。
  - `cond[slot].keys/vals` 尾部增加 128 token 余量（64-key block 可能越过最后一个平面最多 63 token）。
- **仅输出侧 rawvideo 管道**（2026-12-16）：`rvs_pipe.c` 新增 `RVS_RAW_OUT=<path>`，把 x4 输出写成单一 raw RGB24 流（转换公式与 `rvs_save_png` 完全一致）；`bin/relayvsr-c` 视频输入默认走 rawvideo，ffmpeg 以 `-f rawvideo -pix_fmt rgb24` 读编码，`--scale 2` 用 `-vf scale=iw/2:ih/2`，`--png-io` 回退旧路径。最终 HEVC 与 PNG 路径逐像素 max diff=0（scale4/scale2 均验证）。墙钟 320 档 6.6s→5.7s（-14%）、480×270 档 8.3s→7.5s（-10%）。
- **FFN 的 GELU 融合进 ff1 GEMM epilogue**（2026-12-16）
  - `rvs_linear_args` 增 `gelu` 字段；三种 linear kernel 的 epilogue 可选调用 `rvs_gelu_f()`；`gen_linear`/`rvs_w8_linear` 等增加 gelu 参数，FFN 的 ff1 传 1 并删除独立 `rvs_gelu_bf16` dispatch。
  - 全 16 帧 320×320 与改动前逐像素 max diff=0（bit-identical）；FFN 段约 -2%，属小幅确定收益。
- 早期：alpha/L 移入 threadgroup、P 别名到 sS 消除全局 scratch、W8A8 生成器、int8-only 权重落盘（5 GB，加载 0.9 s）等。

### 2.3 2026-12-16 晚：注意力/融合/前后处理（480×854 单步 0.512 → 0.468 s，24 帧 35.24 → 22.40 s）
- **解码器 TC128 attention 重写**（`rvs_dec_tc128_attn_f16`，生成器 `rvs_gen_tc128_attn_bf16` 同步）：
  - QK 描述符改用 `mode::multiply`（去掉累加器清零）；sS 与 sP 分开（各 16 KiB，正好用满 32 KiB），sS 用 XOR swizzle 存 scores，`half4` 向量化写入/读取；P 用 `half2` 写回；掩码改为预计算的 `[ilo, ihi)` 区间 + `yok`，避免逐元素分支；`newoff = has ? newm : 1e30f` 免去掩码分支。
  - 解码器 attn（10 层合计）：0.635 → **0.365 s/步**；`o854` 与旧版 maxdiff 0.0。生成器改动保持逐位一致（`test_gen` dumps 全 0 diff）。
- **解码器小算子融合**：新增 `rvs_dec_k_norm_rope_planes_f16`（RMSNorm+RoPE+写 K 平面+prevK 更新）、`rvs_dec_v_norm_planes_f16`（RMSNorm+写 V 平面+prevV 更新）、`rvs_add_rmsnorm_f16`（`x += b` 与下一层 RMSNorm 合并，256 线程树归约）；`rvs_dec_rope_q_f16` 改为每 token 256 线程。prep 0.075 → **0.018 s/步**，post 0.086 → 0.080 s。
- **LR encoder 卷积改 TC**：新增 `rvs_im2col_f16`（NHWC fp16 im2col），conv1(64→128,3×3,s2)、conv2(128→128,3×3,s1) 改为 im2col + `rvs_f16_linear`（K=576/1152），conv3(1×1,128→512) 直接 `rvs_f16_linear`；conv0(3→64) 保留标量核。embed 0.042 → **0.006 s/步**。与旧版相比输出 RMSE 1.7e-4、maxdiff 0.0099（fp16 累加顺序差异），端到端 vs 上一版 W8A8 24 帧 PSNR 61.3 dB。
- **f16 linear 改 `execution_simdgroups<8>`（128→256 线程）**：post 0.080 → **0.075 s/步**，与 sg4 输出 **bit-identical**（maxdiff 0.0）；`rvs_ops.c` 与 `tests/test_gemm.c` 的线程数同步更新。
- **NEON 向量化 raw RGB24 输出转换**（`emit_raw`，与 PNG 公式逐位一致，复用输出缓冲）；`fill_lr_native` 仍为 CPU 标量。
- 本轮新增证伪：`half2 exp2` 半精度 softmax（0.365 vs 0.366 s，无收益且输出 maxdiff 0.013，已回退）；N=32 目标张量用 `get_multidimensional_index` 标量写 sS（0.395 s，慢于旧 kernel；向量化闭式映射后 0.304 s）；完全去掉 softmax 仅 0.365 → 0.315 s（说明 attention 已是 matmul/访存受限）；去掉每块末尾 barrier 可省 ~0.024 s/步，但会与 sAlpha/sP 复用产生竞争，未采用。
- 分析：v2 后 plane2/3 有效计算率由 29% 提到 ~58%，plane0/1 仍为 ~65%（48/64 横向 × 48/55 纵向），总有效计算率约 62%；进一步提升需要更小的 K 分块或不同窗口结构。

### 2.4 解码器注意力 v2：8×8 query tile × 双 GQA head（2026-12-16 晚）
- 旧 kernel 每个 threadgroup 处理 1 个 head 的 8×16 query tile，key block 固定 64。窗口 24×24 的帧平面（plane 2/3）每查询行仅 24 个有效 key 却按 64 计算，有效计算率约 52%。
- 新 kernel `rvs_dec_tc128_attn_v2_f16`：8×8 query tile，同一 GQA 组的两个 head 打包进 M=128（`rvs_dec_rope_q_f16` 新增 `tiled=2` 布局 `[pair][tile8][head*64+ly*8+lx][64]`）。条件平面（0/1，48×48 窗口）继续用 64-key block（bbox 跨度 55≤64）；帧平面（2/3，24×24 窗口）改用 **32-key block**（跨度 31≤32），QK 用 `matmul2d_descriptor(128,32,64)`、PV 用 `(128,64,32)`，这些平面的 QK/PV/softmax 计算量减半。
- N=32 目标张量映射通过独立测试（`/tmp/maptest.metal`）导出并验证：仅 sg∈{0,1,4,5} 持有元素（每线程 8×half4），`k0=((lane&1)<<2)|(lane&8)|((sg&1)<<4)`、`q0=((lane>>1)&3)+((lane&16)>>2)+((sg>>1)<<3)`，行偏移 `{0,8,32,40,64,72,96,104}`；向量化写 sS（XOR swizzle chunk^ (q&3)）。若用 `get_multidimensional_index` 标量写，attn 会从 0.365 劣化到 0.395 s/步；向量化后为 0.304 s/步。
- 效果（480×854 单步）：attn 0.366 → **0.304 s（-17%）**，10 层合计；端到端 24 帧 dec 11.53 → 10.28 s，墙钟 22.40 → **21.37 s**。输出与旧路径 480×854 单步 RMSE 1.3e-4（fp16 分块顺序差异），端到端 W8A8 24 帧 PSNR 69.6 dB（320×320 16 帧 66.3 dB）。可用 `RVS_ATTN_V2=0` 回退旧 kernel（旧 kernel 保留）。

### 2.5 gu 线性层与 SwiGLU 融合（2026-12-16 晚）
- `rvs_dec_load` 加载 `gate_up_proj.weight` 时把 gate/up 的 64 行块交错排列（新行 `128*t+j` 为 gate[t*64+j]，`128*t+64+j` 为 up[1408+t*64+j]）。
- 新 kernel `rvs_linear_swiglu_f16` 在同一 threadgroup 内用两个 `matmul2d` 分别计算 gate/up 的 128×64 tile，epilogue 先把 acc 舍入回 half（与旧 gu buffer + `rvs_swiglu_f16` 完全一致）再做 `g/(1+exp(-g))*u`，直接写 `act [n][1408]`；省掉 2×hidden 的 gu 中间缓冲及一次全量读写。
- 效果（480×854 单步）：post 0.081 → **0.069 s**（-15%），`test_dec` 输出与旧路径 **bit-identical**（maxdiff 0.0），约省 0.29 s/24 帧。
- 已证伪：`layernorm_mod`/`layernorm_affine` 融合 int8 量化并让 q/k/v 复用 qx/xs（`rvs_w8_linear_q`）虽然在 `test_gen` 单帧 bit-identical，但端到端 480×854 24 帧无收益（gen 9.16 → 9.18 s）；其中 `1/sc` 与 `127/amax` 的舍入差异会被 int8 放大到 49.7 dB，修正为一致后才恢复 bit-identical。该改动已回退，勿重试。

### 2.1 已证伪的局部优化（2026-12-16，勿重试）
- cross attention 的 query chunk 从 256 提到 512（dispatch 减半）：交替 A/B 下 gen 无收益（5.86/6.10 → 5.95/7.10 s，负载波动下更差），已回退。
- **全局 Hadamard(128) 旋转 int8 量化**（`RVS_ROT=1` 实验，已回退）：权重导出时按 128 块旋转，激活量化 kernel 同步旋转（修正过 FWHT 索引映射 bug 后数学正确）。实测激活 `amax/rms` 从 10.7→3.8（自注意力 norm）、50.7→5.6（cross-attn norm），但 320×320 单帧 latent 相对 bf16 的 PSNR 从 **27.29 → 25.59 dB**（更差），说明权重旋转带来的量化误差抵消并超过了激活收益；全局旋转不可取。若要继续，应只针对收益最大的少数线性层做局部旋转/SmoothQuant，并逐层 A/B。
- int8 GEMM K tile 128→256：destination 布局一致且 bit-identical，但微基准显示 128×128 sg8 已 ~33 TFLOPS（近峰值），端到端无收益。
- f16 linear sg4→sg8（线程 128→256）：微基准 tile 吞吐 +38%，但真实线性层太小、latency bound，端到端 dec 无变化。
- 去掉 decoder sS 的 XOR swizzle：bit-identical，但 dec 变慢（bank conflict 上升），swizzle 有效。
- 结论：GEMM/attention 已近硬件极限，剩余瓶颈是跨算子融合与内存/OOM（见 §3、§4），局部 tile/参数微调不再有效。

## 2.2 原生 2x 快速模式（2026-12-16）
- `--scale 2 --fast`：输入先 bicubic 降 2x，走 4x 引擎直接输出 2x（token /4）。320→640 16f 墙钟 5.65s→2.27s（-60%）；画质 vs 正常 scale2 为 31.1 dB，相对 bicubic 增益少 ~1.5 dB。

## 3. 后续优化方向（按收益排序）

### 3.1 生成器（最大头，720p 占 ~72%）
1. **注意力三阶段 → 融合 kernel**：当前每层每关键帧做 dense QK → softmax → PV 三段，`scores`/`P` 缓冲 1080p 下达 4.8 GB。复用 TC128 的 TensorOps 分块 flash 思路，并对 22×40 local window 做 2D bbox 裁剪（与本次解码器 2D 裁剪同构，收益倍数更大）。
2. **KV ring 内存压缩（同时解决 1080p OOM）**：见 §4。可行手段：KV ring 存 int8（减半）、`v_ring` 按有效槽位/按需分配、`scores/P` 减小 query chunk（当前 256）、去掉 `nkpad = roundup(4n,128)` 的冗余填充、ring 分配延迟到首次使用。
3. **linear / FFN 融合**：W8A8 激活量化、epilogue 反量化、残差 add 与 RMSNorm 合并，减少 bf16 中间张量往返；`lq_im2col`（`np*6912`）融进 conv，省一大块带宽。
4. **大 tile GEMM**：FFN（14336 中间维）用 128×128 tile 提升 Tensor Core 利用率（当前部分 128×64）。

### 3.2 解码器（320 档占 ~59%）
1. **小算子融合 / 减 dispatch**：每层除 attention 外有 RMSNorm、RoPE、6 个 linear、add、SwiGLU 等约 12 次 dispatch，10 层 ≈120+ 次/帧。可融合 `RMSNorm+量化`、`add+next norm`、`RoPE+QKV 输出`，或把 10 层 decode 合进更少 command encoder。
2. **attention 内核细优化**：softmax 的 32×exp2/线程 标量段与 sS 读写仍是热点；可试半精度 `exp2`/向量化、K tile 双缓冲（注意 32 KiB threadgroup 上限：sS 16 KiB + alpha/L 1 KiB，剩余约 15 KiB），或按分辨率调 query tile 形状（8×16 对当前 tw 已使每行恰好 1 个 64-key block）。
3. **线性层**：512×512 / 2816 维 fp16 matmul 可试 128×128 tile；小 n（320 档 n=6400）时 grid 尾部利用率可调。
4. **前后处理融合**：LR encoder 4 层 conv、bicubic×4、pixel shuffle 输出可与相邻步骤融合（bicubic 直接喂 conv1、`out_f32` 分块写）。

### 3.3 条件准备（TC128 复用已完成）
- 10 层共用的 Q/K/V 线性层批处理/融合；两个端点 slot 的公共计算复用。

### 3.4 系统与封装层
- `bin/relayvsr-c` 当前用 ffmpeg 抽 PNG、写 4× PNG 再缩放：可改 rawvideo 管道；`--scale 2` 时在引擎/ffmpeg 端直接下采样，省磁盘 I/O 与 PNG 编解码时间（720p 16 帧会写出 16 张 5120×2880 PNG）。
- shader 运行时编译可缓存为 metallib，缩短每次进程启动。
- 多帧/多区间流水提交：帧间有 `prevK/prevV` 递推依赖，但关键帧生成与上一区间解码可重叠（gen 与 dec 分属不同 command 队列时）。

**建议下一步**：生成器与解码器 attention 均已接近硬件吞吐，进一步收益主要来自 (1) 减少 attention 2D 分块的掩码浪费（plane2/3 的 8×8×双 head K=32 方案，见 §2.3）；(2) 生成器 KV ring 内存压缩以解决 1080p OOM；(3) 生成器/解码器线性层与前后处理继续融合。

## 4. 1080p OOM 分析（已解决：大分辨率自动 int8 KV ring）

**2026-12-16 更新**：`rvs_gen_state_new` 现在 (a) 在 TC 自注意力路径下不再分配未使用的 `vt_compact`，并把 `scores/P` 按 cross attention 的 512 keys 分配（1080p 省 ~5.5 GB）；(b) `n > 20000`（1080p 起）自动启用 `kv_i8`（`RVS_KV_I8=0` 可强制关闭，`=1` 强制开启）：K ring 按 token 量化 int8；V ring 新增按 (token, head) 128 维对称 int8 量化（`rvs_gen_v_to_tok_i8` + `rvs_gen_v_dequant_i8`，每层注意力前反量化到复用的 bf16 临时缓冲 `v_tmp`）。1080p 环内存 48 GB → 24 GB（+0.8 GB 临时），1920×1080 输入已可完整运行：1 帧实测 `gen 19.11 s (1 kf) / cond 2.10 s / dec 1.85 s`，墙钟 30.9 s。480×854 24 帧在 `RVS_KV_I8=1` 下 gen 8.58 s / dec 9.95 s，相对非量化输出 PSNR 52.7 dB（含 W8A8 跨进程波动；非量化路径保持默认）。以下为原始 OOM 分析：

输入 1920×1080（输出 7680×4320）时，`gen step` 报 `GPU command failed: Insufficient Memory`，新旧版本一致，与解码器改动无关；`--scale 2` 也不会绕过（发生在生成器阶段）。原因是生成器 4-slot KV ring 随输入分辨率按平方增长：

- 1080p：`h=270, w=480`，`n=135×240=32400`，`nkpad=129664`
  - 每层 `k_ring` = `4×n×3072×2 B ≈ 796 MB`，30 层 ≈ **23.9 GB**
  - 每层 `v_ring` = `24×128×nkpad×2 B ≈ 796 MB`，30 层 ≈ **23.9 GB**
  - 另有 `scores` 3.2 GB、`P` 1.6 GB、`vt_compact`/`k_rot` 各 0.8 GB、其他激活 4–5 GB、W8A8 权重 5 GB → 总需求约 60 GB > 本机 51 GB。
- 720p：`n=14400`，两套 ring 合计约 21 GB，可跑。

## 5. 调试与 A/B 注意事项

- `make` 默认 `all` 不重建 `build/test_dec` / `build/test_gen`，需单独 `make build/test_dec`。
- 旧 shader 与新手端不兼容（TC 路径 buffer2 语义从 `vblk` 变为 `v_t`），A/B 必须 **旧 binary + 旧 shader**（`/tmp/relayvsr-c.baseline` + `/tmp/rvs_kernels.optB2.pre2d.metal`）对 **新 binary + 新 shader**。
- 独立数值测试脚本在 `/tmp/tctest.{c,py}`（合成数据覆盖 tw=20/40/48/80/120/320、th=32/40/68/80/180，max err ≈ 2e-5）。
- 备份：`/tmp/rvs_kernels.optC_2dbbox.metal`、`/tmp/relayvsr-c.optC`、`/tmp/rvs_dec.optC.c`；optD 前 `/tmp/rvs_kernels.optD_pre.metal` 等；optD 后 `/tmp/rvs_kernels.optD_embed.metal` 等；v2 后 `/tmp/rvs_kernels.optD2_v2.metal`、`/tmp/rvs_dec.optD2_v2.c`。
