# relayvsr-c — RelayVSR C11/Metal 引擎（W8A8 DiT）

用 C11 + Objective-C/Metal 重写的 [RelayVSR](../mlx-relayvsr-swift) 推理引擎，参考 `~/h3.c` 的架构：
Metal 4 TensorOps 做矩阵乘、按需运行时编译一组 MSL kernel、W8A8 量化 DiT（生成器）。

- **生成器（Wan2.2-TI2V-5B one-step DiT + LQ4xProj）**：所有大矩阵乘走 **W8A8 int8**（权重 per-output-channel 对称量化、激活 per-token 动态对称量化、int8×int8→int32 累加、epilogue 反量化 + bias→bf16），包括 30 层 block 的 q/k/v/out、cross-attn、FFN，以及文本/时间条件嵌入、lq_proj 的 1×1 conv / 3×3 conv（im2col 后走 int8 linear）与 out_proj。仅 `patch_embedding`（K=192）和 `proj_out`（N=192）这两个极小层保留 bf16。
- **解码器（FlashVSR variant-S，10 层 GQA + conv 编码 + PixelShuffle）**：fp16 权重/激活，TensorOps fp16 matmul（f32 累加），**融合窗口注意力**（在线 softmax、每个 (token, head) 一个 warp、4 个共享 KV group 的 head 同组提升 L1 复用、f32 概率/累加避免 fp16 P 精度损失）。
- **流式语义与 MLX-Swift 版本一致**：keyframe 间隔 `window-1`，每区间用首尾两个参考 latent 解码；参考条件张量按平面持久化在 GPU，滚动视频 K/V 窗口 = 2；4-slot 生成器 KV ring 按 `fixed_end` 相对 RoPE 位置旋转；运行时仅保留 W8A8 权重（约 5 GB）+ KV/条件缓存。
- 另有 `--gen bf16` 参考通道（保留原始 bf16 生成器权重，约 10 GB），用于与 bf16 参考对齐/对比。

## 构建

```sh
cd /Users/qitmac001806/relayvsr/relayvsr-c
make                      # 生成 build/relayvsr-c 与 build/test_gemm
# 可选测试工具
make build/test_gen build/test_dec build/test_gemm
./build/test_gemm src/rvs_kernels.metal   # int8 / bf16 / fp16 TensorOps GEMM 自检
```

要求：macOS 26+（Metal 4 TensorOps，M5 系列）、Xcode 26 工具链。

## 使用

帧目录模式：

```sh
./build/relayvsr-c <lrFramesDir> <outDir> <weightsDir> \
    [--gen w8a8|bf16] [--window 16] [--seed 42] [--noise noise.f32] [--limit N] [--shader path]
```

逐帧对应输出 `outDir/<同文件名>.png`（×4 输出，左上角裁掉补齐的 8 对齐边界）。
`--noise noise.f32` 为关键帧指定确定性噪声流（每个关键帧 `(Hp/4)*(Wp/4)*48` 个 float32 顺序拼接），
用于与参考实现逐像素对比；不指定时使用内部确定性 RNG（seed 可设）。

视频模式（脚本封装 ffmpeg 抽帧/编码，支持音频 remux）：

```sh
/Users/qitmac001806/relayvsr/bin/relayvsr-c in.mp4 out.mp4 \
    [--gen w8a8|bf16] [--window 16] [--crf 18] [--scale 4|2] [--fast] [--png-io] [--keep]
# 也可直接传帧目录：relayvsr-c lrFramesDir outDir ...
```

- **输出侧 rawvideo**（默认）：引擎把 ×4 结果写成单一 RGB24 裸流，ffmpeg 直接从 rawvideo 编码，
  省掉逐帧 PNG 编解码；端到端约 -10%~-14%。`--png-io` 回退到旧的逐帧 PNG 路径。
- **`--fast`**（仅 `--scale 2` 有效）：输入先 bicubic 降 2×，再走 4× 引擎直接得到 2× 输出，
  token 数降为 1/4，端到端约 -60%~-68%（480×854×24f：37s → 11.6s）；
  画质相对正常 `--scale 2` 约 31.5 dB PSNR（高频细节减少约 26%，结构/色彩基本不变）。
- shader 默认在构建时写入绝对路径；二进制被拷到其他机器时会自动回退到 CWD 下的
  `src/rvs_kernels.metal` 或 `./rvs_kernels.metal`。显式指定用 `RVS_SHADER` 环境变量或 `--shader`。

## int8-only 权重（可删掉 10 GB bf16 文件）

`--gen w8a8` 不再必须保留 `generator_bf16.safetensors`：

```sh
# 一次性：读取 bf16 源并量化，导出 weights/generator_w8a8.safetensors (~5.04 GB)
./build/relayvsr-c --make-w8 /Users/qitmac001806/relayvsr/weights
# 之后 W8A8 运行会自动优先加载这个 int8 文件（不再打开 generator_bf16.safetensors）
./build/relayvsr-c <lrFramesDir> <outDir> <weightsDir> --gen w8a8
# 想彻底只留 int8：weightsDir 只需 generator_w8a8.safetensors + prompt_bf16.safetensors + decoder_fp32.safetensors
```

- 文件内容：30 层 block 全部 10 个线性层 + 条件嵌入（文本/时间/时间投影）+ lq_proj conv1/conv2/out_proj 的
  **int8 权重**（`*.weight.i8`，dtype `I8`）、**f32 per-output-channel scales**（`*.scales`）与 bf16 bias；
  以及少量必须保留 bf16 的小张量（`patch_embedding`/`proj_out`、各 RMSNorm/LayerNorm 权重、`scale_shift_table`，合计 ~3 MB）。
  prompt 仍在 `prompt_bf16.safetensors`，解码器仍是原始 `decoder_fp32.safetensors`（127 MB，运行时转 fp16）。
- 实测：int8-only 加载 0.9 s（vs 首次量化 5–16 s），峰值 RSS 10.3 GB（vs 15.3 GB），输出与当次量化**逐像素完全一致**；
  用只含 `generator_w8a8 + prompt_bf16 + decoder_fp32 + config.json` 的目录验证通过。
- 环境变量：`RVS_W8_FILE=<path>` 可指定其他 int8 文件；`RVS_W8_OUTPUT=<path>` 控制导出路径。
  `--gen bf16` 参考通道仍需原始 `generator_bf16.safetensors`。

## 验证（对照独立 PyTorch 参考实现 `../ref/relayvsr_ref.py`，同一噪声）

| 场景 | C bf16 生成器 vs 参考 | C W8A8 生成器 vs 参考 | W8A8 vs C bf16 |
|---|---|---|---|
| 320×320 单帧（window 16，1 关键帧） | **55.79 dB** PSNR（rmse 0.41/255） | **47.28 dB**（rmse 1.10） | 47.30 dB |
| 320×320 4 帧流式（window 4，2 关键帧） | 43.9 – 45.2 dB | 43.3 – 44.2 dB | **49.3 – 49.7 dB**（mae 0.4/255） |
| 160×160 8 帧多区间（window 3，5 关键帧，含 4-slot ring 回绕） | 37.2 – 44.0 dB | 34.1 – 35.5 dB | 34.8 – 36.2 dB |

验证覆盖：单帧（mask 不生效）、320×320（生成器空间窗口 mask 生效、解码器条件/视频窗口 mask 生效）、
多区间流式（重叠帧去重、每区间重建滚动视频记忆、关键帧 ring 槽位回绕）。

逐层 tap 对比（64×64 / 320×320）：生成器 `lq`、各 block 的 LayerNorm/调制、QKV、注意力输出、cross-attn、FFN、
最终 latent 均与参考对齐；解码器 `tokens`、条件 K/V、QKV、block 输出与最终残差/图像逐级对齐。

## 性能与热点（M5 Pro，共享机器负载波动下的大致量级）

- 单帧 320×320→1280×1280：生成 1 关键帧（W8A8）约 1.7–2.5 s（bf16 约 2.7 s），条件准备约 0.22–0.65 s，
  解码约 0.45–1.5 s/帧（受系统负载影响显著；GPU 空闲时解码 0.45 s/帧，其中融合注意力占 ~89%）。
- 权重加载：bf16 直接 mmap→GPU 拷贝约 2 s（页缓存热）；W8A8 首次需 CPU 多线程量化 ~5 GB 权重（约 10–16 s，
  取决于磁盘/CPU 负载），每次进程启动会重新量化（尚未落盘缓存）。加载期峰值 RSS ~15 GB（含 mmap 的 10 GB
  bf16 源文件页），稳态约 6–7 GB（W8A8 权重 5 GB + 条件/注意力缓冲）。
- 已做的关键优化：生成器仅对有效 keyframe 槽位（valid=1..4）计算注意力（N_eff=align64(valid·n)）；
  解码器融合窗口注意力替代 materialized dense scores（省掉数百 MB scores/P 缓冲与多次全局访存）。

## 解码器注意力直接优化（已实现）

`rvs_dec_fused_attn_f16` 从"每 warp 32 lane 协作 1 个 key"改为 **2 lanes/key、每 warp 并行 16 个 key**：
- lane 持有 32 个 head dim（16 个 half2）与 64 维输出的一半（`acc[32]`），q 预转 `float2[16]`；
- 一对 lane 用 `simd_shuffle_xor(1)` 合并点积；每个 key-slot 独立维护在线 softmax（f32、硬 exp2），
  warp 末尾按 16 个 slot 做 log-sum-exp 归并（`xor 2/4/8/16`）再写回；
- 同一 threadgroup 的 4 个 warp 仍是同 KV group 的 4 个 query head（L1 复用 K/V）。
保留 `RVS_ATTN=direct` 回退旧 kernel 做 A/B。实测（320×320，单帧分段）：attention `0.42→0.38 s`，
条件准备 `0.22→0.17 s`；16 帧端到端（W8A8）：320×320 `10.67→10.09 s`，1280×768 `5.83→5.59 s`，
1080p `14.14→13.64 s`（约 -4~-5%），画质逐像素不变（320 单帧 bf16 55.79 dB / W8A8 47.28 dB）。

另实现了 64×64 TensorOps 分块 flash 原型（正确性对齐 41.13 dB），但当前形态未跑赢标量版（0.42–0.45 s/帧）：
微基准显示 64×64 `matmul2d` 在 `execution_simdgroups<4>` 仅 4.5 TFLOPS、`<2>` 17.3 TFLOPS、
128×128 `<8>` 22.6 TFLOPS；原型的 V 转置/softmax/barrier 开销 + 低占用率吃掉了 MMA 收益，已从主路径移除。
下一步若要真正追平 Swift（其 dense masked SDPA 约 20 TFLOPS 融合 Tensor Core 路径）：
128×128 tile（256 线程）+ 2D query tile 裁剪 + 双缓冲 V staging，或直接实现 simdgroup_matrix fused flash-attention。

## 解码器注意力：2D query tile + 窗口 bbox 裁剪（TC128，2026-12-16）

`rvs_dec_tc128_attn_f16` 的 query 分组从"线性 128 token"改为 **2D 8×16 tile**，并做窗口 bbox 裁剪：
- `rvs_dec_rope_q_f16` 增加 `tiled` 模式：按 `[head][tile][128][64]`（tile 内 `ly*16+lx`）写 `q_rot`，mmQK 直接连续读取（条件准备路径仍走线性布局 + SIMT kernel，不受影响）。
- 每个 query tile 的 2D 窗口并集 bbox：行 `[ty0-h0, ty0+7+h0-1]`、列 `[tx0-h1, tx0+15+h1-1]`；bbox 宽 `15+2*h1 ≤ 63`（win ≤ 48），所以**每行只需 1 个 64-key block**，起点 `x0 = max(0, tx0-h1)`（`start = p*n + ky*tw + x0`，跨行/越界的尾列在 softmax 中按 `jcol < tw` 与窗口条件掩码丢弃）。
- PV 直接用 token-major `v_t`（`dPV` 的 `transpose_right=false`，右操作数 `[64 keys][64 dims]` 不转置），不再需要 `pack_vblk` 预打包；TC 路径下省掉 `vblk` 分配与每层每帧的打包 kernel（`RVS_ATTN=lane2|direct` 回退仍用 vblk）。
- 掩码不再依赖 `n` 的线性下标，边缘 tile 的越界 query（`gy≥th`/`gx≥tw`）输出跳过。

A/B（16 帧 window16 W8A8，同输入/同 seed，旧 binary+旧 shader 对比，交替 2–3 次）：
| 分辨率 | 旧 dec | 新 dec | 变化 |
|---|---|---|---|
| 320×320 | 3.27 s | **2.89 s** | -12% |
| 480×270 | 5.62 s | **3.85 s** | -31% |
| 1280×720 | 96.55 s | **27.31 s** | -72%（3.5×） |
画质：旧 vs 新 320×320 65.4 dB、480×270 65.2 dB、720p 50.8 dB（仅 fp16 概率求和顺序差异）；单步 test_dec 与 SIMT lane2/direct 73.6 dB；独立数值测试覆盖 tw=20/40/48/80/120/320 与 th=32/40/68/80/180 全部 max err ≈ 2e-5。
（1920×1080 端到端当前在生成器阶段因显存不足失败，旧版同样，非本次改动引入；原因与优化方向见 `OPTIMIZATION.md`。）

条件准备（`rvs_dec_prepare_condition`）的 10 层注意力同样复用该 TC128 2D 路径（单平面 48×48 窗口、`q_rot` tiled 布局、K/V 用 `cond[slot]` 的 `[g][nkc][64]` token-major 布局，缓冲尾部留 128 token 余量）：320×320 16 帧 cond **0.31 → 0.14 s（-55%）**；单步 `test_dec` 480×270 cond 0.207 → 0.098 s；与 SIMT 路径 320×320 66.0 dB / 480×270 68.5 dB。`RVS_ATTN=lane2|direct` 时条件准备与解码仍走原 SIMT kernel。

## 环境变量与可选模式

| 变量 | 作用 | 默认 |
|---|---|---|
| `RVS_SHADER` | 显式指定 MSL kernel 路径（优先于 `--shader` 之外的默认路径） | 未设（构建时绝对路径，失败时回退 CWD 相对路径） |
| `RVS_RAW_OUT` | 帧目录模式下把 ×4 结果写成单一 RGB24 裸流（视频脚本自动设置） | 未设（逐帧 PNG） |
| `RVS_KV_I8=1` | 生成器 K ring 以 int8 + per-token scale 存储，内存减半；画质约 48.7 dB | 未设（bf16，bit-identical） |
| `RVS_ZERO_COPY_WEIGHTS=1` | 启用 mmap 零拷贝权重（**会产出全黑画面，勿用**） | 未设（显式拷贝，正确） |
| `RVS_MATH=fast` | Metal fast math（**画质崩至约 10 dB，勿用**） | 未设（safe） |
| `RVS_ATTN_V2=0` | 回退到旧版 decoder attention kernel（v2 为默认且更快） | 未设（v2 开启） |
| `RVS_ATTN=lane2\|direct` | 走 SIMT 注意力回退（仅调试，明显更慢） | 未设（TC128 TensorOps） |
| `RVS_DUMP` / `RVS_DEC_DUMP` | 导出生成器/解码器中间张量到指定目录前缀 | 未设 |
| `RVS_PROF=1` | 打印 gen/cond/dec 与 decoder 各阶段计时 | 未设 |

## 已知限制

- 1080p（1920×1080）输入在生成器阶段 OOM：KV ring 随分辨率平方增长（720p 约 21 GB、1080p 约 48 GB），
  `RVS_KV_I8=1` 只压 K ring 仍不足（v ring 未压缩）。720p 及以下可正常运行。
- `window`（关键帧间隔）默认 16，来自上游参考实现；减小会增加生成器调用、增大则会降低关键帧间细节。
- 本机负载波动大（load 常 6–30），耗时测量需多次交替取中位数；进程退出偶发 SIGABRT 多见于资源紧张时，
  输出在退出前已完整写出。

## 后续可继续优化

1. 生成器 KV ring 整体压缩（K+V 同时 int8，解决 1080p OOM）；仅 K ring 压缩已实现（opt-in）。
2. 解码器注意力跨 plane 融合 / 双缓冲降低 barrier 依赖链（局部 tile/exp2 调整已证伪，见 `OPTIMIZATION.md`）。
3. 生成器 FFN/attention 跨算子融合（GEMM 已近硬件峰值，需结构性改动）。
4. 多帧并行/流水线提交（当前每个关键帧/解码步一次 command buffer 等待）。
5. 完整优先级与内存分析见 `OPTIMIZATION.md`。

## 文件

| 文件 | 说明 |
|---|---|
| `src/rvs_metal.h/.m` | Metal 设备/队列/共享缓冲/运行时编译与 pipeline 缓存/command 调度 |
| `src/rvs_kernels.metal` | 全部 MSL kernel：TensorOps int8/fp16/bf16 matmul、激活量化、RMSNorm/LayerNorm+调制、RoPE、生成器注意力 GEMM、解码器融合窗口注意力、conv2d、上采样、像素反拼/重排等 |
| `src/rvs_common.h` | 维度常量、权重/缓冲结构与 kernel 参数结构体（与 MSL 一一对应） |
| `src/rvs_ops.c` | linear 等算子调度封装 |
| `src/rvs_gen.c` | 生成器权重加载（W8A8/bf16）、条件常量准备（temb/tproj/mod/crossK/V）、流式 step |
| `src/rvs_dec.c` | 解码器权重加载（fp32→fp16）、端点条件准备、区间滚动记忆、decode step |
| `src/rvs_pipe.c` | CLI、帧目录流式驱动（与 Swift `RelayVSRStream` 同调度）、PNG/raw RGB24 输出 |
| `src/rvs_util.c / rvs_image.m` | safetensors 解析、bf16/f16 转换、PNG 读写 |
| `tests/` | `test_gemm`（kernel 单测）、`test_gen`/`test_dec`（对齐参考的调试/测试工具） |

> 调试开关：`RVS_DUMP=/tmp/x_`（生成器中间量）、`RVS_DEC_DUMP=/tmp/x_`（解码器中间量）、
> `RVS_PROF=1`（解码器各阶段计时）。生产路径不受影响。
