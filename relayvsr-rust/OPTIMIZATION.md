> **迁移说明（2026-12-25）**：原 C11 参考引擎 `relayvsr-c/` 已于 2026-12-25 移除，Rust（`relayvsr-rust/`）成为唯一 Metal 引擎。C 版本最终完整源码、构建文件与包装脚本已归档在 [`../snapshots/relayvsr-c-final-20261225.tar.gz`](../snapshots/relayvsr-c-final-20261225.tar.gz)。本文保留全部历史优化记录未改写：文中 `relayvsr-c/src/rvs_kernels.metal` 现为 `shaders/rvs_kernels.metal`（sha256 `46ee4392…f814e` 保持一致）；`src/rvs_gen.c` / `rvs_dec.c` 的调度逻辑对应现在的 `src/generator.rs` / `src/decoder.rs`（宿主 Metal 运行时对应 `src/metal.rs`、`src/ops.rs`、`src/ffi.rs`）；文中 `test_gen` / `test_dec` / `test_gemm` C 测试程序已随 C 版本归档，现役自检为 `selftest.sh` 与 `cargo test`。

---

# relayvsr-c 优化记录与后续方向

> ⚠️ 2026-12-16: 零拷贝权重 mmap 路径曾导致全黑输出，已改为默认拷贝。
> ⚠️ 2026-12-17 复核: 零拷贝路径已用正确工具（raw RGB24 对照 + 复刻 Makefile 的构建）重测，结论不变：数值损坏（相对基线约 27 dB）且生成器慢约 29%，`RVS_ZERO_COPY_WEIGHTS` 已从代码删除，见 §6.6。
> ⚠️ 本轮同时修掉 `xs` 激活 scale 的越界写（§6.2）：480 档 W8A8 相对 bf16 参考 38.8 → **49.97 dB**，并消除同参数跨进程不自洽。320 档输出逐位不变。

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

质量验证：480×854 输入、BF16 固定噪声单帧，新局部窗口路径与 dense 参考的最终 PNG PSNR **48.11 dB**（第一层 sa SNR 49.52 dB）；小尺寸 dense 回退路径为 **52.56 dB**。W8A8 完成 24 帧全流程，`test_gemm` int8/bf16/f16 检查通过。W8A8 早期观察到的跨进程结果波动已定位为 `xs` 激活 scale 越界写并修复（§6.2），当前二进制下 W8A8 固定噪声跨进程逐位确定（§7.2）。

本轮改动：生成器新增 `RVS_GEN_ATTN=tc|dense`（dense 回退），局部窗口使用 128-query TC128 在线 softmax；decoder 首段相同条件平面去重、48 宽条件窗口多 64-key 块遍历、静态 K=64 描述符；W8A8 权重支持 mmap 零拷贝（`RVS_COPY_WEIGHTS=1` 回退）。shader 编译支持 `RVS_MATH=fast`，默认仍为 safe。

## 1.2 2026-12-17：Rust 主机执行层迁移与同条件 A/B

新增 `relayvsr-rust` crate。Rust 已负责 CLI、帧加载/排序、RNG、窗口与关键帧调度、输出 ring/编码线程，以及生成器和 10 层解码器的完整主机侧 kernel 参数流程；权重加载、state/显存分配、Metal 编译与具体 shader、ImageIO 编解码仍复用 C/Objective-C。`RVS_GEN_BACKEND=c|rust`、`RVS_DEC_BACKEND=c|rust` 可分别回退，默认均为 Rust。

同条件测试：480×854 输入 → 1920×3416 输出，24 帧，`--window 16 --gen w8a8`，默认 PNG，无 `RVS_PROF`，C/Rust 交替运行两轮。

| 实现 | 墙钟时间 | gen / cond / dec | 峰值内存 footprint |
|---|---:|---:|---:|
| C（alphasort + 当前 v2） | 20.63 / **19.45 s** | 约 8.37–8.40 / 0.62 / 9.59–9.60 s | 18.53 GB |
| Rust 原生 gen+dec | **19.93 / 19.49 s** | 约 8.35–8.36 / 0.62 / 9.58–9.60 s | 18.53–18.57 GB |

结论：两者最好值仅差 0.04 s，处于机器负载波动范围内，Rust 已达到 C 的同等性能水平；没有观察到稳定的大幅加速。**“480×854 输入、24 帧、端到端 ≤10 s”仍未达到**。这里的 480×854 是输入，不是 ×4 后的输出。当前成本仍主要是 GPU 生成器约 8.4 s 与解码器约 9.6 s，而不是 Rust 主机调度。

正确性：BF16、固定噪声下，单帧与 24 帧（覆盖窗口切换）的 raw RGB24 均与 C 逐字节一致；dense generator attention、`RVS_KV_I8=1`、`RVS_GEN_CROSS=tc` 的单帧结果也逐字节一致。1/2/16/24 帧均输出正确数量，关键帧数为 1/2/2/3；`RVS_OUT_RING=1` 强制最小 ring 时双帧 raw 仍逐字节一致。C 输入枚举已改为 `alphasort`，修复了 `scandir(..., NULL)` 与 Rust 排序导致的“不同首帧”假差异。

输出调度：Rust 在每帧解码前等待确切的 `out_slot`，而不是使用独立维护的 ring 下标；编码任务按实际槽位互斥，允许最多 `out_depth` 个 pending job 和最多 4 个 PNG worker。Q/K/V 共享 W8A8 activation quantization 曾尝试以减少重复量化 dispatch，但大尺寸无稳定收益，已回退，不保留额外复杂度。

### 1.3 Metal 宿主层迁移到 Rust（shader 仍为 MSL）

`relayvsr-rust/src/metal.rs` 用 `objc2` / `objc2-metal` 实现了整层 Metal 宿主 API：device/queue/library、编译选项（`RVS_MATH=fast` → `MTLMathModeFast`、`RVS_TENSOR=1` 宏）、pipeline 缓存与冷编译并行预创建、`rvs_buf` 分配/视图/释放、begin/dispatch（含 `RVS_NO_BARRIER` 与 `memoryBarrierWithScope`）、submit 后 `waitUntilCompleted` 与错误文本。

C 侧改造：

- `rvs_metal.m` 的符号用宏前缀改为 `mc_*`，逻辑未变；
- 新增 `rvs_metal_select.c` 保留公开 `rvs_*` 入口，按 `RVS_METAL_BACKEND` 选择后端（未设置= Rust，`c`= Objective-C）；
- 新增 `rvs_metal_rust_stub.c` 供纯 C 构建链接，其 `rm_backend_available()` 返回 0，选择器自动留在 Objective-C。

shader 未改一行，因此数值路径不变。验证：

- 单帧与双帧、BF16、固定噪声：Rust 宿主、Objective-C 宿主、C 可执行文件三份 raw RGB24 **逐字节一致**；
- 480×854 → 1920×3416、24 帧、`--gen w8a8 --window 16`、默认 PNG：Rust 宿主 19.59 / 20.26 s，Objective-C 宿主 19.58 / 20.55 s，`gen/cond/dec` 分段相同，峰值 footprint 18.54 GB；
- 冷 shader 编译约 23 s，两者一致（同一驱动缓存）；`RVS_MATH` 变化会触发重新编译，属预期；
- `relayvsr-c`、`test_dec`、`test_gen` 均可正常链接与运行。

### 1.4 剩余主机层全部迁移到 Rust（Rust 二进制不再编译任何 C/ObjC 目标）

`relayvsr-rust/build.rs` 现在只运行 bindgen 生成结构体/常量，不再调用 clang/ar；`relayvsr-rust` 二进制内没有任何 C/ObjC 编译产物，C 引擎源码与 Makefile 保持原样作为回退。

新增/替换：

- `src/image.rs`：`rvs_image.m` 的纯 Rust 版本，直接 FFI CoreGraphics/ImageIO/CoreFoundation（CFURL、CGImageSource、sRGB ARGB8 位图上下文、不插值绘制、PNG 量化 `(v+1)*127.5+0.5` 截断与 CGImageDestination），`ensure_dir` 用 `std::fs`。
- `src/util.rs`：`rvs_util.c` 的纯 Rust 版本：mmap + 逐字节 safetensors JSON 解析器、写入器、常驻 4 线程 `parallel_copy`（8 MB 阈值）、`bf16` 辅助；f32→f16 改为 AArch64 NEON `vcvt_f16_f32`（与 C `_Float16` 转换同为硬件指令），单帧 BF16 权重加载从 Rust 初版 1.79 s 回到与 C 相同的 1.68–1.70 s。
- `src/gen_model.rs`、`src/dec_model.rs`：`rvs_gen.c` / `rvs_dec.c` 的权重加载、W8A8 量化打包、`RVS_WRITE_W8` 导出、rope/时间嵌入/cross K/V 预计算、state 与 KV ring/输出 ring 分配及释放；`gen/dec` 执行仍由原有 `generator.rs` / `decoder.rs` 完成，`RVS_GEN_BACKEND` / `RVS_DEC_BACKEND` 的 C 回退分支已移除。
- `src/ops.rs`：`rvs_ops.c` 的 linear/upsample 参数/计时助手。
- `src/metal.rs`：去掉 `rm_*` C ABI 包装，直接提供 Rust API，`parallel_copy` 改调 `util`。

验证（BF16 固定噪声与 W8A8，raw RGB24 或 PNG 全文件逐字节比较）：

- 单帧、24 帧 BF16、24 帧 W8A8 raw 与迁移前/C 逐字节一致；480×854 输入 24 帧 PNG 全部一致；
- `RVS_GEN_ATTN=dense`、`RVS_KV_I8=1`、`RVS_GEN_CROSS=tc` 单帧与 C 逐字节一致；`RVS_OUT_RING=1` 双帧与 C 逐字节一致；
- 单帧 BF16（含 PNG）C 1.71–1.72 s vs Rust 1.68–1.70 s；480×854 24 帧 W8A8：C 20.28 s，Rust 19.65–21.1 s（冷/热页缓存波动），gen/cond/dec 分段一致（约 8.5 / 0.62 / 9.6 s），峰值 footprint ~18.5 GB。

### 1.5 算子内核替换尝试（部分完成，热内核保留 MSL）

- **已完成**：新增 `relayvsr-rust/kernel_gen.rs`，构建期用 Rust 生成 13 个逐元素内核（silu/gelu/add/add_scaled/sub/copy/cast 的 bf16/f16 版本）并拼接到 Rust 默认 shader（`OUT_DIR/rvs_kernels_rust.metal`），C 仍用原始 `rvs_kernels.metal`。BF16/W8A8 24 帧 raw 与 480×854 PNG 逐字节一致，gen/cond/dec 与替换前相同（480 档 8.53/0.62/9.60 s，总 21.09 s vs 21.13 s），无速度损失。
- **未完成/受阻**：其余 59 个内核（含全部热路径 `rvs_linear_int8`、`rvs_linear_f16`、`rvs_linear_bf16`、`rvs_linear_swiglu_f16`、TC128 注意力、卷积等）依赖 Metal 4 MetalPerformancePrimitives `matmul2d`/bf16 协作 tensor、`simd_shuffle_xor`/`simd_sum` 与 threadgroup 内存。当前环境只有 stable 工具链，无 rust-gpu/naga/spirv-cross，且 crates.io 不可达；SPIR-V/WGSL 也无法表达 MPP tensor ops。实测用普通 SIMT MSL 替换热内核 `rvs_linear_f16`（单帧 120×214 BF16）：cond 0.01→0.11 s（约 11×）、dec 0.02→0.13 s（约 6.5×），且输出不再逐位一致（raw 最大 1 字节差）。因此热内核保留 MSL 才能在当前硬件上不降速。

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

### 2.6 本轮检查（2026-12-16 晚 2）
- 修复 `[genprof]` 阶段标签错位（此前 "cross 1.04/ffn 0.00" 实为 "self+out/cross"）。真实拆分（480×854，每关键帧，30 层合计）：`qkv+rope+ring 0.53-0.68 / selfattn+selfout 0.50-0.86 / cross 0.48 / ffn 1.11`。**FFN 才是生成器最大段**。
- 微基准：FFN 的 `rvs_linear_int8`（M=25680,K=3072,N=14336）**32.9 TOPS**，与 128×128 sg8 历史峰值一致 → FFN 已贴 int8 硬件上限，无调参空间。
- 全局 `memoryBarrierWithScope` 开销实测为 0（RVS_NO_BARRIER=1 时 attn/prep/post 完全同时间）→ 该 barrier 不是瓶颈，无需按依赖裁剪。
- 并行化 PNG 帧解码（`rvs_pipe.c`，8 线程 `rvs_parallel_rows`）。raw 模式下收益 ~0.03 s（PNG 解码本来就快），PNG-io 模式与大图输入时有用；输出与改前逐位一致（24 帧 PSNR inf）。
- 墙钟：本轮多次运行 21.4–31.6 s 波动，同一二进制同参数，纯机器负载差异；低负载时约 21.4 s（gen 8.7 / cond 0.65 / dec 10.1）。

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

## 6. 2026-12-16 深夜：墙钟再降 20-25%，并修掉一个悄悄劣化画质 11 dB 的越界写

> 口径：M5 Pro，`--gen w8a8 --window 16`，fresh process，page cache 热，A/B 交替串行运行。
> 基线 = 本轮开始时的二进制（快照 `snapshots/pre-opt-20261216/`）。
> 快照清单见 §6.8；`snapshots/audit-20261217/` 与 `pre-opt-20261216/src.postxs/` 经查与 `pre-opt-20261216/src/` 逐字节相同，已删除。

### 6.1 本轮实测

| 尺寸/帧数 | 基线墙钟 | 本轮后墙钟 | 变化 |
|---|---:|---:|---:|
| 320×320 ×16（PNG 输出） | 4.51 / 4.50 s | **3.39 / 3.38 s** | **-24.9%** |
| 480×854 ×16（PNG 输出） | 15.77 / 16.03 s | **12.73 / 12.74 s** | **-20.5%** |
| 320×320 ×16（rawvideo 输出） | 4.00 s | 3.51 s | -12% |
| 480×854 ×16 + `RVS_GEN_CROSS=tc` | 12.56 / 12.52 s | **12.33 / 12.30 s** | -1.9%（51.9 dB） |

`make clean && make` 后复测（同一序列）：480 档 main total 12.46 s（`gen 5.20 / cond 0.41 / dec 6.14`），
与上表末态逐位一致；320 档 raw 输出与原 `base.rgb` 逐字节一致。

分阶段（320×320 16 帧，热缓存）：`states 0.4 / gen 1.36 / cond 0.10 / dec 1.42 / 池排空 0.05 / main 外 ~0.15`。
GPU 计算已占墙钟 ~83%，且经下列上限标定后确认接近硬件极限。

**硬件上限标定（本轮直接测生产形状，修正 §2.6 的口径）**
- int8 `rvs_linear_int8`：M=6400/K=3072/N=14336 → **32.1 TOPS**；K=14336/N=3072 → 34.8；M=25680 → 32.2；N=3072 → 33.9；N=9216 → 33.1。→ FFN（M=1600）实测 0.29 s/关键帧 vs 理论 0.26 s = **86-95% 峰值，确实没有调参空间**。
- fp16 `rvs_linear_f16`：M=1792/K=3072/N=3072 → **16.4 TFLOPS**；M=6400 → 20.1；M=6400/K=512 → 16.3。
- 由此反算 cross-attn 只有 fp16 峰值的 **12-14%**（每 dispatch ~0.2 ms 而纯 GEMM 下限 ~0.1 ms），这是 §3.1-1 之外唯一明显的低效段 → 见 5.4。
- 驱动缓存：`newLibraryWithSource` 冷 0.33 s / 热 0.002 s；70 个 pipeline 首次串行创建 0.858 s，之后跨进程几乎为 0。所以"冷启动"只发生在改动 shader 后的第一次运行。

### 6.2 【重要】`xs` 激活量化 scale 越界写：W8A8 在 480 档被污染 ~11 dB

`rvs_gen_state_new` 里 `A(xs, np * 4)`，但 **lq_proj conv1 走 `gen_linear(..., M=L1, Mp=Mp1)`**，`rvs_quant_rows_bf16` 按 `Mp1 = ROUND_UP(h*w,128)` 行写 `scales[row]`，而 `Mp1 ≈ 4·np`（320 档 6400 vs 1792，480 档 25728 vs 6656）→ 每帧越界写 18 KB（320）/ 76 KB（480+）**到 `xs` 这块 MTLBuffer 之外的显存**，踩到谁取决于驱动当时把什么放在后面。

定位过程（值得记录，因为结论两次反转）：
1. 最初观察到"只加一条 94 MB 的 `ALLOCT` 就让 320 档 FFN 从 0.30 s 变成 4.2 s、输出偏 30 dB"，我先后怀疑机器负载、shader 追加、Metal 缓存 —— 都是错的。二分后确认：**改变分配布局就会改变结果**，这是越界访问的签名，不是环境问题。
2. `RVS_ALLOC_ZERO=1`（强制所有分配 memset）让两次运行与基线三者逐位一致 → 说明被读的是**本进程从未写过的回收页**，即"读到脏邻居"而非"读到别的 buffer 的新内容"。
3. 顺着 `gen_linear` 的 (M, Mp) 逐个核对 scratch 尺寸，发现只有 `xs` 的 `np*4` 小于 `Mp1*4`。
4. 判据用项目自带的 `--gen bf16` 通道当裁判（bf16 不做 int8 量化，不受该 bug 影响；实测 bf16 修复前后逐位一致）：480×854 下 W8A8 相对 bf16 的 PSNR 从 **38.80 dB → 49.97 dB（+11.2 dB）**，且同一二进制两次运行由不自洽变为逐位一致。

修复：`qx` / `xs` 按 `max(Mp1, np)` 行分配（`qx` 再对 conv1 的 `Mp1*768` 取 max）。
注意 `xs` 的**读出**只用到 `[0, M)`，与分配无关，所以 320 档逐位不变；480 档因被踩的邻居恰好是 lq 的
`qx`（19.7 MB，能容纳 `Mp1*768` 的写入）而一直读到被覆盖的值，修复后与 bf16 通道从 38.8 dB 提到 49.97 dB。
副作用：**480 档及更大尺寸的 W8A8 输出与历史结果不同（38.7 dB），但新结果才是对的**；320×320 逐位不变。这也解释了 §1.1/§2.6 反复提到的"W8A8 重复进程间量化结果波动"——那不是量化波动，是这个越界写。

**遗留同类风险**：`scores`/`P` 按 cross 的 512 keys 分配（§4 的省内存改动）。默认 TC 自注意力路径不碰它们，但 `RVS_GEN_ATTN=dense` 回退需要 `24*256*nk_eff`，`nk_eff` 随 KV ring 增长 → 大分辨率下走 dense 回退会越界。要么恢复大尺寸分配，要么禁止该组合，尚未处理。

### 6.2b 排查方法教训（这一条比结论更值得留）

本轮为了找上面那个越界，写了两件工具，也都踩过坑：

- **PNG 不是可靠的比较对象。** 同一份像素在 ImageIO 里可能选不同 filter（实测同一二进制两次运行的 PNG md5 相同、但不同构建间 `f_00001.png` 大小差 20%），一开始我据此判定"输出偏 31 dB"，实际是**编码字节差异**被当成了像素差异。判身份要么用 `RVS_RAW_OUT` 的 RGB24 流，要么自己 zlib+unfilter 解出像素再比。
- **变体构建必须复刻 Makefile 的编译方式**：`.m` 用 `-fobjc-arc`、`.c` 不用；混着编会崩在无关位置（我一度以为"快照源码也崩"）。
- **别在诊断工具里让被测量随开关变化。** 我最初的 `RVS_GUARD` 只在开启时给每个 buffer 加 8 KiB 前后哨兵，于是"审计开/关"两种运行是**两个不同的堆布局**，越界后果也不同，得出的结论互相矛盾。审计工具要么恒开，要么不改布局。
- 上面这些错误造成的中间结论（"zero-copy 27.4 dB"、"加 94 MB 分配就慢 14 倍"、"xs 修复让 320 档也变"）都已在修正后重测；`§6.6` 的零拷贝结论是在正确工具下重测过的，仍然成立。

### 6.3 输出侧：解码→编码解耦（本轮最大单项收益）

- `rvs_dec_state` 的输出从单缓冲改为 **ring**（`out_ring[≤4]`，按 `800MB / 单帧字节` 定深度，`RVS_OUT_RING` 可覆盖），新增 `rvs_dec_state_commit_out()`：交出本帧缓冲并推进槽位。
- `rvs_pipe.c` 增加 emit 线程池：PNG 模式 3 个 worker 并行编码，raw 模式 1 个顺序 writer；主线程不再等编码。墙钟收益全部来自这里（320 档 ~0.6 s，480 档 ~3.2 s）。
- **队列容量必须 = ring 深度 - 1**：主线程是先 `rvs_dec_step(槽 k)` 再 push，所以 push 时槽 k 的旧任务必须已经结束；容量取深度才能保证 GPU 不会覆写正在编码的缓冲。第一版我把 `count--` 放在出队处，导致慢负载下帧被覆写（表现为"输出偏 30-43 dB、且随 ring 深度变化"），改成 `queued/pending` 双计数 + 容量 depth-1 后 320/480 均逐位一致。
- `emit_raw` 的转换缓冲改为 `__thread`，`fill_lr_native` 用 NEON **`vdivq_f32`**（不能用乘倒数：`1/127.5f` 不是精确值，会差 1 ulp 从而改变输出字节）；逐位一致。

### 6.4 生成器 cross-attn 融合（opt-in，`RVS_GEN_CROSS=tc`）

- 旧路径每层每关键帧 `np/256 × 3` 次 dispatch（QK→float32 scores→softmax→bf16 P→PV），320 档 630 次；实测每 dispatch ~0.2 ms 而该形状纯 GEMM 下限 ~0.1 ms，有效吞吐只有 fp16 峰值 12-14%。
- 新 kernel `rvs_gen_cross_attn_bf16`：一个 threadgroup = 1 head × 128 query × 512 key，8 个 64-key block 上跑 TC QK→在线 softmax→TC PV，scores/P 全程留在 threadgroup memory（32 KiB 用满）。
- 新增 `rvs_gen_v_pack_halves_bf16` 在 load 期把 cross V 打成 `[head][2 dim-half][512][64]`，与自注意力 TC kernel 的 PV 操作数布局一致（`transpose_right` 无法处理 stride 128 的行，所以必须预打包）。`v_tok` **只在开启 tc 时分配**（见 §6.2 的教训）。
- 效果：cross 段 0.134 → **0.096 s/关键帧**；480 档整轮 12.80 → 12.50 s（约 **-2%**，两次独立计时），320 档 -1.7%；画质 vs 默认路径 **51.9 dB**、vs bf16 参考 49.95 dB（默认 legacy 是 49.97 dB）。收益在计时噪声边缘且改数值，因此默认仍是 legacy 路径（320 档逐位一致）。

### 6.5 权重加载：并行 memcpy（`rvs_parallel_copy`）

- `rvs_buf_from_bytes` 的拷贝改为常驻 4 线程池分块。关键点是**源是 mmap 的 safetensors**，成本主要是 minor fault，可并行；实测 5 GB：单线程 0.90 s（5.6 GB/s）→ 4 线程 **0.21 s（23.7 GB/s）**，8 线程不再变快所以取 4。
- worker 必须在**释放 mutex 之后**再 memcpy —— 第一版我把拷贝写在锁内，4 线程被完全串行化，端到端一点没变快（这条也值得记着）。
- 小 tensor（<8 MB）退回普通 memcpy，避免唤醒开销。
- 效果：热缓存权重加载 0.7 s → **0.3-0.4 s**；冷缓存首次加载从 9.6 s 降到同量级改善（未单独计时）。

### 6.6 已证伪（追加，勿重试）

- **`RVS_ZERO_COPY_WEIGHTS`（mmap 零拷贝权重）已从代码中删除**：在修好 emit 竞态、排除干扰后重测，输出相对基线 **27.4 dB**（不是全黑，是数值损坏），且 gen 从 1.43 s 涨到 1.84 s（+29%）。`newBufferWithBytesNoCopy` 指向文件 mmap 在这台机器上不可用，别再试。
- 冷启动并行预创建 pipeline：`newLibraryWithSource` 一旦命中驱动缓存（~2 ms），pipeline 创建也随之命中，预创建只值 0.002 s；只有在"真的重新编译了 shader"时才值得，因此加了 `cold_compile > 30 ms` 的门槛。实测热路径 0.000 s（不再有 +0.096 s 的回退）。

### 6.7 还没做（含实测上限，按性价比排序）

1. **复核 §6.2 的越界写是否发生在 320 档**：修复 `xs` 尺寸后 320 档逐位不变（说明读侧只用 `[0,M)`），但写入侧是否仍踩到 `lq_im2col` 未证实。`RVS_ALLOC_ZERO=1` 与"改变分配布局看结果是否变化"是两个可用判据。
2. **把 §6.1 的所有历史结论用 raw RGB24 重新过一遍**（含 §2.3-§2.6 里以 PNG md5/maxdiff 为判据的 A/B）：既然 ImageIO 的 PNG 字节不稳定，那些"逐位一致/最大差 0"的判定需要在原始像素流上复现。
2. 生成器 qkv 三次 GEMM 合并（N=9216 实测 33.1 TOPS，与分开走的 33.9 几乎相同）→ 只能靠减少 dispatch/融合 rope 拿到 ~1%，**预计不划算**。
3. 解码器 attention 剩余空间：attn 占 dec 的 72%，而 §2.3 的"纯 matmul 下限"对照说明只剩 ~14% 即整轮 3-4%，需要重写 tile 结构。
4. 输入侧 rawvideo 管道（`bin/relayvsr-c` 目前仍 ffmpeg→PNG→引擎）：320 档无关紧要，1080p 输入 24 帧约 1 s。
5. 噪声 Box-Muller 并行：实测 1.23 M 元素 17 ms（320 档 5 ms），只在 1080p 关键帧上到 ~0.3 s/帧；要保持逐位一致必须按子序列快进 xorshift，收益 <1%，暂不做。


### 6.8 快照清单（2026-12-17 整理）

| 目录 | 内容 | 作用 |
|---|---|---|
| `v1.0-stable-20261216/` | 源码 + 说明 | 交付版本 |
| `v1.0.1-deliverable-20261216/` | 源码 + 说明 | 交付版本 |
| `pre-opt-20261216/` | `relayvsr-c.baseline` 二进制 + 完整 `src/` | **本轮所有 A/B 的唯一基线**（不含任何 §6 改动） |
| `current-suspect/` | 13 个源文件，**含**已撤销的 `xs` 尺寸改动 | 当时误判"越界已定位"的错误现场（未撤销前被 `src/` 覆盖），已无参考价值，仅作排查记录 |

- `current-suspect/` 与基线的关系：10 个文件不同（它抓的是当时被污染的 `src/`），不能用于复现任何结论。
- 判据提醒（§6.2b）：这些快照之间的差异**不能再用 PNG md5 对比**，要用 `RVS_RAW_OUT` 的 RGB24 流。

### 6.9 内核级优化：attention 精确化加速 + 热点剖析（2026-12-17 晚）

**背景**：`rvs_dec_tc128_attn_v2_f16`（480×854 16 帧下约占 35%）与 `rvs_gen_tc128_attn_bf16` 是最大热点。新增 `RVS_PROF_KERNELS=1`（`src/rvs_metal.m`）：每次 dispatch 后 submit+wait，退出时按独占时间排序输出 47 个 kernel 的 count/total/avg/min/max，并扣除预先标定的空 submit 开销（约 25–30 µs/call）。该模式**串行化了本可重叠的 kernel**，只用于相对热点定位，不代表正常墙钟时间（且会放大碎 launch 的开销，见下文 cross chunk 实验）。

**已采用（全部逐位一致，320×320 16f 与 480×854 16f 对基线 PNG 逐字节 max diff = 0）**：
- **alpha 重缩放跳过**：在线 softmax 中仅当 4 个行 alpha 任一 ≠ 1.0f 时才执行 `accO[e] *= av`；`*1.0f` 精确无误差，因此逐位一致。首次之后运行最大值迅速稳定，绝大多数 block 跳过。480p profile：v2 attention 4592.8 → 4277.5 ms（-315 ms），gen self-attn 963.8 → 821.2 ms（-143 ms）。
- **sS/P 复用去 barrier**：原 4 个 `threadgroup_barrier` 中，读分数→写 P 之间的 barrier 是为防止 P 覆写别的线程尚未读完的 sS。把 sS 的按行 chunk swizzle 限制在各自 32-key 半区内（64-key 分支 `(r&7)`→`(r&3)`，32-key 分支 `(r&3)`→`(r&1)`）后，每个线程读/写的物理地址集合完全相同（自己那半区），该 barrier 可安全去掉（仍保留 score 写后、P/alpha 写后、PV 后共 3 个）。320p/480p 逐位一致。代价是 swizzle 只有 2 位（潜在 bank conflict），与保留 3 位 swizzle 的 3-barrier 消融（4228.7 ms）相比实测只差 ~35 ms（4263.9 ms），换取了正确性。
- **端到端收益（480p 16f，交替 A/B，同二进制 + RVS_SHADER 区分新旧 shader）**：旧 shader 12.37 / 12.51 s，新 shader 11.04 / 11.70 s，平均 **-1.07 s（约 -8.6%）**。`test_gemm` 三线性用例通过，`relayvsr-rust/selftest.sh` 8/8 PASS（C/Rust 逐字节一致）。

**消融与已否决（勿重试）**：
- v2 消融（480p profile）：去掉 `mmQK64/32.run` 省 1.65 s、去掉 `mmPV64/32.run` 省 1.29 s；去掉 exp2 / mask 几乎无变化。⇒ TensorOps 本身是主成本，attention 有效约 25 TFLOPS fp16，接近本机 TensorOps 上限；纯删除位置无收益。
- 将 `rvs_gemm_qk_bf16`/`rvs_gemm_pv_bf16` 改为 256 线程 `execution_simdgroups<8>`：输出 PSNR 仅 32.9 dB（累加分配改变），**拒绝**。
- 给 QK/PV epilogue 加 shared 中转再合并 float4/uint4 写（怀疑全局 scatter 写）：QK 316.9 vs 325.7 ms、PV 273.9 vs 281.2 ms，无意义增益，已撤销。
- cross-attention 增大 row chunk（`RVS_XCHUNK`=512/1024/2048/全 np，需相应放大 scores/P 缓冲）：profile 中三段 kernel 合计 930 → 445 ms（2048）/ 352 ms（全 np），但**正常端到端无收益**（480p：256 档 10.99/11.25 s vs 2048 档 11.04/11.19 s；320p 均 ~3.02 s），说明正常路径下独立的 qs chunk 已由 GPU 重叠执行，profile 的串行化夸大了收益；且 2048 档多占 ~115 MB 显存。已全部回退，C/Rust 保持 256 固定。
- `rvs_dec_tc128_attn_v2_f16` 共享 sS/P 若改成独立 16 KiB P 缓冲可再降至 2 barriers，但 32 KiB threadgroup 内存上限 + 1 KiB alpha/L 放不下（设备实测 `maxThreadgroupMemoryLength=32768`），需牺牲 alpha 精度或重写 softmax 归属，不做。


### 6.10 交付清理：删除有害开关（2026-12-17）

- **已删除 `RVS_MATH`**：C `rvs_metal.m` 与 Rust `metal.rs` 现在无条件使用 `MTLMathModeSafe`。`fast` 曾把画质打到 ~10 dB（破坏 RoPE sin/cos），只省约 2% 时间。两份 README 的环境变量表已移除该行。
- **已删除 `RVS_ZERO_COPY_WEIGHTS` 的最后一处文档/注释残留**：C 实现此前已移除，现 `rvs_buf_from_bytes` 始终显式拷贝；README 中的“勿用”条目删除，Rust README 改为“C/Rust 均已删除零拷贝权重路径”。历史事故记录（§6.2b / §6.6）保留，但不再是可用开关。
- 回归：以 `RVS_MATH=fast RVS_ZERO_COPY_WEIGHTS=1` 运行 C 引擎，320p / 480p 16f 输出相对基线 **max diff = 0**（环境变数已完全忽略）；Rust 同法 320p max diff = 0；`selftest.sh` 8/8 PASS。
- 保留的 opt-in 开关均为诊断或可控权衡，不是已知画质崩塌：`RVS_GEN_CROSS=tc`（51.9 dB）、`RVS_KV_I8=1`（1080p 必需）、`RVS_ATTN=lane2|direct`（慢回退）、`RVS_NO_BARRIER`（实测无差异）。

### 6.11 删除 decoder attention V1（2026-12-17）

**结论：V1 与 V2 画质等价（差异 1 LSB 量级），V2 更快，因此删除 V1。** 用户指出初版结论把“V1/V2 的相对差异”误当成“谁更差”，复核后确认初版测量方法有误，见下方“测量陷阱”。

正确的 PNG 逐像素对比（先 zlib 解压 IDAT，再按 PNG filter 0–4 反滤波；snapshot `v1.0.1-deliverable-20261216` 二进制，固定噪声）：

| 场景 | V1 vs V2 画质 | 速度 |
|---|---|---|
| 320×320 1f bf16（同一帧 `f_00009`） | **70.90 dB**，max diff **1** | snapshot dec 1.77 s → V2 1.56 s（**-12%**） |
| 320×320 16f W8A8 | mean **66.64 dB**，min 64.01 dB，max diff 15 | 3.596 s → **3.257 s**（-9.4%） |
| 480×854 16f W8A8 | 未重跑逐像素（同上结论） | 13.164 s → **11.336 s**（-13.9%） |

与 PyTorch 参考（`--gen bf16 --dec fp16`，MPS，同一噪声、同一帧）对比：V1 **52.57 dB**、V2 **52.56 dB**、SIMT **52.55 dB** —— 三者对参考的误差基本相同，进一步确认 V1/V2 等价。历史 §2 记录的“V1/V2 约 66–70 dB 差异、仅 fp16 求和顺序不同”在正确反滤波后成立。

**测量陷阱（重要，勿重犯）**：初版直接比较 zlib 解压后的 PNG IDAT 原始字节，**没有做 PNG 反滤波**；不同像素内容会让编码器选择不同 filter，导致像素几乎相同的两幅图出现“20 dB / max diff 255”的假差异。这与 §6.2b 的教训同源。今后 PNG A/B 必须反滤波，或直接用 `RVS_RAW_OUT` 的 RGB24 裸流。

**已删除**：
- `rvs_kernels.metal` 中的 `rvs_dec_tc128_attn_f16`（8818 字节）及 `rvs_dec_rope_q_f16` 中仅供 V1 的 `tiled==1` 布局分支。
- `rvs_dec.c` 的 `dec_v2_enabled()` / `RVS_ATTN_V2` 开关、条件准备与解码步的 V1/V2 dispatch 分支；TC128 路径固定调用 `rvs_dec_tc128_attn_v2_f16`，grid `(qtiles,4,1)`。`RVS_ATTN=lane2|direct` SIMT 回退保留。
- 两份 README 的 `RVS_ATTN_V2` 条目；C README 历史段落加注为旧记录。

**回归**：320p / 480p 16f 输出相对 V2 基线逐字节 max diff 0；`RVS_ATTN_V2=0` 已失效；`selftest.sh` 8/8 PASS；`test_gemm` 通过；SIMT smoke 通过。

**结论不变**：删除 V1 是因为它冗余且更慢，不是因为画质更差；不要基于初版错误数据恢复它。

### 6.12 算子内核微优化批次（2026-12-18）

目标：不改数值（逐字节 bit-exact）、C 与 Rust 共享 shader 同步受益。两份 `rvs_kernels.metal` 必须逐字节一致（`relayvsr-c/src/rvs_kernels.metal` == `relayvsr-rust/shaders/rvs_kernels.metal`）。

**改动摘要（shader + C/Rust grid 同步）**：
- bf16 归一化（`rvs_layernorm_mod_bf16` / `layernorm_affine_bf16` / `rmsnorm_bf16` / `rmsnorm_silu_bf16`）：`dim % 256 == 0` 快路径，`bfloat4` 16B 读写 + 8 路部分和 + warp xor 折叠；保留标量回退。归约树顺序与原 256-leaf fold-by-half 完全一致。
- `rvs_rmsnorm_f16`：`dim == 512` 快路径（每 lane 8 列 × 2 chunk，`half4` 读写，树序不变）。
- `rvs_quant_rows_bf16`：`vec8 && K==Kpad && K==3072` 与 `K/8 <= 7*256` 分支单次读入寄存器缓存（`uint4`），block amax 归约后直接量化写出，省掉第二遍全局读；跳过 `row >= rows` 的 padding 行清零（`rvs_linear_int8` epilogue 先判 `row >= a.M || col >= a.N`，padding 行的任何 int8 值都不会被读，且乘积绝对值 ≤ 127²·14336 ≈ 2.3e8 不溢出 int32）。其他 K/Kpad 走原两遍或标量回退。
- 逐元素向量化：`rvs_silu_f16` / `rvs_add_f16` / `rvs_add_bf16`（每线程 8 元素 `uint4` 读 + `half4`/`bfloat4` 写，标量尾段）、`rvs_add_scaled_bf16`（每线程 4 列，`uint2`/`float4`/`bfloat4`）。C 与 Rust grid 同步改为 `ceil(count/8/256)` 与 `ceil(dim/4/256)`。
- `rvs_tokens_to_heads_bf16`：一维 flat grid，每线程 1 个 `uint4`（8 bf16），去掉 2D grid + 单元素拷贝；C/Rust grid 改为 `ceil(n*384/256)`、线程 256。
- `rvs_gemm_qk_bf16` / `rvs_gemm_pv_bf16`：用探针标定并闭式化 `matmul2d_descriptor(128,64)` + `execution_simdgroups<4>` 的输出布局（`k=q` 位映射见源码注释），每 4 个连续元素正好是一行连续 4 列：QK 用 `float4` 写 scores，PV 用 `bfloat4` 写 out；替代逐元素 `get_multidimensional_index` + 标量写。256 线程/描述符形状保持不变。
- `rvs_dec_copy_cond_keys_f16`：每线程 1 个 `uint4`（8 half），C/Rust grid 改为 `ceil(2*n*8/256)`。
- Rust `kernel_gen.rs` 生成的 elementwise MSL（`rvs_silu_f16`、`rvs_add_bf16`、`rvs_add_f16`、`rvs_add_scaled_bf16`）同步改为新的每线程 8 元素/4 列语义；`rvs_silu_bf16` 等其他替换 kernel 保持原 grid 语义。

**正确性**：
- C 320p 16f W8A8：`RVS_RAW_OUT` 与基线 `/tmp/rvs_base/base330.raw` 逐字节相同（sha256 `88ffa3cc…3c03d`）。
- Rust `selftest.sh`：10 PASS / 0 FAIL（W8A8 16f、bf16 1f、视频 smoke 全过）。

**负载感知测量（`vm.loadavg` 记录、AB/BA 交替、中位数）**：
- 机器持续被其他任务抢占（loadavg ~3→7 波动），墙钟噪声 ±0.05–0.1 s；`RVS_PROF_KERNELS=1` 为串行化逐 kernel 计时（含每次 dispatch 同步开销），仅用于同 kernel A/B 相对比较。
- 单 kernel 中位数（ms，4 轮交替，base→new）：`rvs_rmsnorm_f16` 27.8→18.2（-35%）、`rvs_add_rmsnorm_f16` 84.1→58.8（-30%）、`rvs_gemm_qk_bf16` 91.0→81.5、`rvs_gemm_pv_bf16` 79.9→70.6、`rvs_rmsnorm_bf16` 47.8→42.4、`rvs_layernorm_mod_bf16` 28.4→24.6、`rvs_layernorm_affine_bf16` 13.6→11.6、`rvs_tokens_to_heads_bf16` 21.8→19.1、`rvs_quant_rows_bf16` 130.8→126.3、`rvs_add_scaled_bf16` 30.4→28.9、`rvs_add_bf16` 17.1→15.2、`rvs_add_f16` 11.3→10.1、`rvs_silu_f16` 11.4→10.6、`rvs_dec_copy_cond_keys_f16` 8.1→7.2；未改动的 `rvs_linear_int8`（~1010 ms）与 `rvs_dec_tc128_attn_v2_f16`（~1130 ms，单次 profile 参考）仍是绝对大头。
- 端到端 16f 320p：`gen`/`dec` 段中位数略降（噪声内 2–3%），`main total` 含权重加载波动大，不作为主要判据。

**坑**：修改 C dispatch grid 后必须先 `make -C relayvsr-c build/relayvsr-c` 再跑 bit-exact 验证；旧 C 二进制配新 shader 会产生疑似“kernel 数值错误”的假象（本次排查曾误判 `tokens_to_heads`）。

### 6.13 算子内核优化（第四批，2026-12-18，全部 bit-exact）

目标与约束同 §6.12：不改任何数值（C 320p 16f W8A8 raw SHA256 `88ffa3cc…3c03d` 不变、Rust `selftest.sh` 10/10 PASS），C 与 Rust 共享同一份 shader（两份 `rvs_kernels.metal` 逐字节一致，sha256 `46ee4392…f814e`，3439 行）。

**改动清单**：

1. **解码器注意力 4×8 query tile**（`rvs_dec_tc128_attn_v2_f16`，C `rvs_dec.c` 与 Rust `decoder.rs` 同步）：query tile 由 8×8 改为 4×8（`qh=4, qw=8`，4 个头×4×8 = M=128 行，行号 `head_in_group*32 + ly*8 + lx`），grid 仍 `(qtiles, 2, 1)`、256 线程。共享 key 窗口的 x 跨度不变（每行仍是 1 个 32/64-key block），y 跨度缩小 4 行 → 被 mask 的 key 行更少；逐 query 的 key 顺序与累加顺序不变 ⇒ 逐位一致。dec ≈ −5%。
2. **`rvs_linear_int8_swz` 自适应 tile-block 访问顺序**：新增 `rvs_linear_swz_args{ M,K,N,Mp,Npad,has_bias,gelu, gxm,gyn,bm,bn }`。当 `gx>=8 && gy>=8` 时按 `bn = (gy%4==0)?4:((gy%2==0)?2:1)`、`bm=gx` 分块（`gxm/gy/gyn/bm/bn` 传入，grid `gx*gy`，越界 tile 直接 return）；使 A 条带与 4 个权重列保持 L2 驻留（ff1/ff2 权重超过 L2 时收益最明显）。所有生成器 int8 形状逐位一致，微基准 +2–25%；小形状仍走 `rvs_linear_int8`。C `rvs_ops.c` / Rust `ops.rs` 同步。
3. **bf16 路径 K 直接写 ring**：去掉 `kt→ring` 中间拷贝（`rvs_copy_bf16` 调用归零），生成器 K 投影直接落 ring，逐位一致。
4. **mask 单次无符号范围检查**：`rvs_dec_tc128_attn_v2_f16` 与生成器自注意力 `rvs_gen_tc128_attn_bf16` 的 key 窗口 mask 改为一次无符号比较 `(uint)(ky - qtop) >= win_h`（免去每元素两次有符号比较 + 分支），逐位一致；dec ≈ −2.5%。
5. **qkv 共享激活量化**：`rvs_w8_linear` 新增末参 `int q_ready`（C `rvs_common.h` / `rvs_ops.c` / `rvs_gen.c` 与 Rust `ffi.rs`/`ops.rs`/`generator.rs`/`gen_model.rs` 同步；Rust 绑定参数 `q_ready: bool`）。生成器 `a1q` 计算后 `qx/xs` 已是同一输入 `buf_a` 的量化结果，`a1k`/`a1v` 以 `q_ready=1` 调用跳过重新量化。每次 16f 运行省去 120 次 `rvs_quant_rows_bf16`，逐位一致。
6. **`rvs_quant_rows_bf16_128`（K=3072 专用量化内核）**：128 线程，每线程持 3 个 `uint4`（24 个 bf16，固定覆盖 3072 列），warp 内 `simd_shuffle_xor` 归约后每 warp 写 `sh[4]`，**仅 1 次** `threadgroup_barrier`，全线程直接读 4 个 warp 最大值；量化写回与 `rvs_quant_store8` 相同（`clamp((int)rint(f*inv), -127, 127)`）。微基准：逐位一致（data/scale diff=0），old 114.4 µs → new 86.1 µs（ratio 0.753，**−25%**，有效带宽 ~148 → ~196 GB/s）。dispatch：`K == 3072` 走 128 线程版，其余仍走 256 线程 `rvs_quant_rows_bf16`（C `rvs_ops.c`、Rust `ops.rs`）。
7. **`rvs_gen_tc128_attn_w40_bf16`（生成器自注意力 N=40 专用内核）**：启用条件 `ww == pw && 32 <= pw <= 40 && (pw & 3) == 0`（`pw` 为窗口宽度，320p 时 `pw=40` 命中；36/32 也支持；其余走 `rvs_gen_tc128_attn_bf16`，C `rvs_gen.c` 与 Rust `generator.rs` 同步）。
   - **约束推导**：QK 的 `matmul2d_descriptor` 要求 K 为 dynamic 或 16 的倍数（M/N 无 16 约束）；N=40 对 QK 合法（`descriptor(128,40,128)`，K 张量 `dextents(128,40)`），而 PV 的 K=40 非法 ⇒ PV 用 `descriptor(128,64,48)`，K=48 且 P/V 末尾 8 列补零（零权重乘任意数加 0，浮点逐位精确）。
   - **N=40 协作布局**（探针 dump `/tmp/dump_n40` 实测，`capacity=32` 对全部 256 线程，但仅 160 线程有效）：`sg_w=tid>>5`、`lane_w=tid&31`；有效条件 `acc_valid = ((sg_w&3)!=3) && !((sg_w&2) && ((lane_w&8)!=0))`（sg∈{0,1,4,5} 全 lane；{2,6} 仅 `lane bit3==0`；{3,7} 无效）。闭式坐标（5120 个元素全匹配）：
     ```
     acc_qbase = ((lane_w>>1)&3) | (((lane_w>>4)&1)<<2) | (((sg_w>>2)&1)<<4);
     acc_k0    = ((lane_w&1)<<2) | (((lane_w>>3)&1)<<3) | ((sg_w&1)<<4) | (((sg_w>>1)&1)<<5);
     // e=0..31: k = acc_k0 + (e&3); q = acc_qbase + (g&1)*8 + ((g>>1)&1)*32 + ((g>>2)&1)*64, g=e>>2
     ```
   - **寄存器压力处理**：初版 hpart0/hpart1 各持 32 个 `sc` 导致半线程分支发散且更慢（0.906×/0.916×）。改为统一 20/20 划分（每线程 `sc[20]`：`r = tid>>1` 为 query 行，`hpart = tid&1` 决定负责 `c0 = hpart*20` 的 20 列），softmax 后用 `simd_shuffle_xor(s,1)` 取另一 lane 的 5 个 `half4` 对应 5 个部分和（`pa[i]=w0+w1, pb[i]=w2+w3`），并按 hpart 分支重建原 32+8 fp32 求和结合顺序（hpart0：先累加自己的 5 对 `pa/pb` 再叠加对方 6 个跨 lane 部分和；hpart1：累加 `pa[3],pb[3],pa[4],pb[4]` 后合并）。结果与旧内核逐位一致。
   - **微基准**（`/tmp/bench_w40`，合成数据，15 tiles×24 heads×256 线程）：`valid=1 bitdiff=0/4915200`，old 2149.5 → new 2078.0 µs（**1.034×**）；`valid=2 bitdiff=0`，4233.3 → 4053.0 µs（**1.044×**）；tw=36 1.034×/1.038×；tw=32 1.018×/1.019×。kprof：`rvs_gen_tc128_attn_bf16` 199.1 → `rvs_gen_tc128_attn_w40_bf16` 193.4 ms（n=60）。

**回归**：
- C 320p 16f W8A8：`RVS_RAW_OUT=/tmp/verify7.raw` SHA256 `88ffa3ccaf798f38d69a85b5472d98fc3132afc987e718957e964c746129c03d`，与 `/tmp/rvs_base/base330.raw` 逐字节一致。
- `build/test_gemm`：int8 `max_abs=0.221359`、bf16 `0.205956`、f16 `0.0193787`（数值未变）。
- Rust：`selftest.sh` **10 PASS / 0 FAIL**；`cargo build --release` 通过。

**端到端 A/B**（同一 320p 16f 帧目录命令，基线 `/tmp/rvs_base/relayvsr-c`（本批之前，00:30，需配 `RVS_SHADER=/tmp/rvs_base/rvs_kernels.metal`）与当前 `build/relayvsr-c` 交替 3 轮，loadavg ~1.2–1.9）：

| 指标 | 基线 | 当前 | 变化 |
|---|---|---|---|
| gen（2 kf） | 1.18 s ×3 | 1.05 s ×3 | **−11.0%** |
| dec | 1.25 s ×3 | 1.13 s ×3 | **−9.6%** |
| main total（含权重加载等） | 2.95–3.11 s | 2.70 s | **−8.5% ~ −13%** |

视频模式（Rust `bin/relayvsr-rust test_input.mp4`，320p 16f W8A8 window16 seed42）：3.13–3.15 s（此前文档记 ≈3.5 s）。

**kprof 最新分布**（`/tmp/prof10.log`，`RVS_PROF_KERNELS=1`，48 kernels，sum 3.129 s / median-sum 2.860 s，submit 27 µs/call；该模式串行化+逐次同步，仅作相对分布）：

| 内核 | ms | 占比 | n | 备注 |
|---|---|---|---|---|
| `rvs_dec_tc128_attn_v2_f16` | 886.6 | 28.3% | 180 | med 5293.7 µs，~25 TFLOPS fp16，近 TensorOps 上限 |
| `rvs_linear_int8_swz` | 767.2 | 24.5% | 484 | 大形状 43–47 TF，近 int8 峰值 |
| `rvs_linear_f16` | 285.2 | 9.1% | 982 | 22–24 TF，带宽/发射受限 |
| `rvs_gen_tc128_attn_w40_bf16` | 193.4 | 6.2% | 60 | med 4132.7 µs（valid=1 ~2.1 ms / valid=2 ~4.2 ms） |
| `rvs_linear_swiglu_f16` | 169.5 | 5.4% | 180 | 2.4–2.5 TF，小内核 launch/带宽受限 |
| `rvs_gemm_qk_bf16` / `rvs_gemm_pv_bf16` / `rvs_softmax_rows_f32_bf16` | 81.4 / 72.4 / 73.3 | 7.2% | 420 | med ~170–190 µs（含 submit 27 µs） |
| `rvs_quant_rows_bf16_128` + `rvs_quant_rows_bf16` | 65.6 + 31.2 | 3.1% | 365 + 66 | K=3072 走 128 线程版 |
| `rvs_linear_int8`（小形状） | 58.9 | 1.9% | 67 | |
| `rvs_add_rmsnorm_f16` / `rvs_rmsnorm_bf16` | 57.5 / 57.4 | 3.6% | 304 / 210 | |
| 其余 ~27 个内核（`dec_rope_q_f16` 28.7、`gen_v_to_tok_bf16` 27.4、`add_scaled_bf16` 27.0、`dec_k_norm_rope_planes` 24.4、`dec_v_norm_planes` 23.7、`layernorm_mod` 22.7 …） | 各 ≤ 29 | 12.6% | — | 多数 med 130–280 µs，close to dispatch floor |

**已否决/勿重试（本轮实测负结果）**：
- w40 内核双缓冲、2-barrier 版（`/tmp/kernel_w40_v2.txt`）：0.992×/1.006×，更慢；branchless 20/20（`/tmp/kernel_w40_v2b.txt`）：1.034×，与带 `if` 版无差别，弃。
- w40 逐元素 `< tw` mask：0.983–0.998×，比逐组判断慢，回退。
- 交叉注意力 qs chunk 顺序调度：chunk=128 1684 µs/layer vs chunk=256 1029 µs/layer，保持 256。
- f16 `rvs_linear_f16` 任何 swizzle / 128×128 tile 均更慢；int8 128×256×K128 tile、decoder attention 去 alpha / 去 scale / epilogue 向量化等（§6.9 记录）均无收益。
- `/tmp/bench_f16swz` 曾报 163–357 TF 异常值（超出 M5 Pro 物理上限），同形状 `bench_peak` 为 23.8–24.8 TF；判定为异常测量，不采信，f16 优化结论维持原判。

**为什么停在这里（剩余空间评估）**：前 5 大内核（73.6% 内核时间）均已在各自硬件上限的 ~10–20% 以内：dec attention 与 gen attention 受 TensorOps fp16/bf16 吞吐与必需的 alpha barrier 限制；int8 线性层接近 int8 峰值；f16 线性层与 swiglu 受带宽/小块发射限制。其余 12.6% 的内核单个 ≤ 0.9%，且 med 130–280 µs 中 ~27 µs 是 kprof 的 submit 下限，正常批处理下已被 GPU 重叠。继续在不改数值的前提下，可榨取空间仅剩个位数毫秒（<1%）；再往下只能改算法/数值（如降低 decoder attention 精度、融合算子），会破坏 bit-exact 与已建立的画质基线，故本批为 bit-exact 微优化的终点。

### 6.14 Rust 调度层审查 + 480p 热点对照（2026-12-19，bit-exact）

任务 #23/#24 收尾：此前所有 A/B 均在 C 引擎上完成，本节补齐 Rust 调度层审查与 480×854 档位对照。

**C/Rust 等价性（320p 与 480p 均逐字节一致）**：
- 用重建的固定噪声（Python `random.gauss(0,1)` seed 4242，800000 floats for 320p / 4000000 for 480p；`/tmp` 清理后按历史命令精确复现），320p 16f W8A8 raw SHA `88ffa3cc…3c03d`、480p 16f raw SHA `0c2039e9…da0a9`，C 与 Rust 输出完全相同。
- 交替测量（loadavg 1.3–5.2）：C/Rust 的 gen/cond/dec 与 main total 互有胜负，无系统性差异；`emit blocked 0.00s`、帧加载 0.01s ⇒ 输出线程与帧读取均非瓶颈。此前观察到的“Rust 慢 1 秒”为负载波动假象。
- `submit()` 频率 C/Rust 一致（gen 每步 1 次、dec 每段 1 次），无 Rust 特有的额外同步等待。

**Rust 调度层微优化（`src/metal.rs`，bit-exact，已保留）**：
- `RVS_NO_BARRIER` 环境变量由每次 dispatch 的 `getenv` 改为 `ctx_new` 时读一次、缓存到 `MetalCtx.barrier`。
- kernel 名由 `to_string_lossy().into_owned()`（每次 dispatch 堆分配）改为 `CStr::to_str()` 零分配借用；pipeline 缓存以 `&str` 命中，仅冷路径分配 owned `String`。
- 480p 交替 A/B 4 轮收益在噪声内（base 10.24–11.15 s vs new 10.22–11.65 s），320p/480p 输出哈希不变、`selftest.sh` 10 PASS。结论：调度层 CPU 开销（getenv + String 分配各约 0.1–0.4 ms/4000 dispatch）远小于 GPU 内核时间，此优化为代码卫生改进而非性能突破——这也进一步印证优化空间已枯竭。

**480p 热点分布（`RVS_PROF_KERNELS=1`，`/tmp/prof480_1219.log`，sum 10.939 s，48 kernels）**：
| 内核 | ms | 占比 | 备注 |
|---|---|---|---|
| `rvs_dec_tc128_attn_v2_f16` | 3759.1 | 34.4% | 比 320p（28.3%）更高，仍是最大头；4×8 tile + mask range check + alpha skip 已在位 |
| `rvs_linear_int8_swz` | 2747.9 | 25.1% | 大形状近 int8 峰值 |
| `rvs_gen_tc128_attn_bf16`（旧内核） | 777.7 | 7.1% | w40 内核未命中：480p 输入 480×854 → ph=60/pw=107，`ww=40 < pw`，且 w40 的 QK tensor 固定 `dextents(128,40)` 要求整行 token 数=窗口宽度=40 |
| `rvs_linear_f16` | 756.9 | 6.9% | |
| `rvs_linear_swiglu_f16` | 586.6 | 5.4% | |

**480p gen attention 为何不套用 w40**：320p 时 pw=40 恰等于窗口宽度，整行即窗口，N=40 描述符省 37.5% QK 计算；480p 时 pw=107，窗口宽度仍 40，key 需跨行边界取 40 列，`dextents(128,40)` 无法直接套用。理论收益上限约 200 ms（占总 10 s 的 2%），但需重写跨行窗口 + bit-exact 验证，风险/收益比不划算，不做。

**结论**：480p 与 320p 的高频热点完全一致，前 5 大内核占 79%，均在硬件/算法上限附近；调度层无任何可测量收益。bit-exact 优化在 320p 与 480p 两个档位均已确认枯竭。

## 7. 2026-12-22：正确性修复 + W8A8 跨进程确定性确认

> 环境说明：`/private/tmp` 在上次重启后被清空，golden 已按本任务命令重生成（见 §7.3 清单）。
> 本轮所有正确性修复**不改数值**，验证全部为 bit-identical。

### 7.1 已完成的正确性修复（均 bit-identical）

| 文件 | 改动 | 风险/说明 |
|---|---|---|
| `src/rvs_util.c` | `rvs_st_open()` 里 `realloc(f->entries,…)` 判空：失败即 `rvs_st_close(f); return 0`，不再对已释放指针写 | 原代码 realloc 失败后 `f->entries` 为 NULL 或野指针，`f->entries[f->count++]` 越界写 |
| `src/rvs_dec.c` | `RVS_OUT_RING` 解析下限由 `>=1` 提到 `>=2`（`RVS_DEC_OUT_RING_MAX=4` 不变） | ring=1 时 GPU 可能在 worker 仍编码该槽时覆写；`rvs_pipe.c` 的 `cap=depth-1` 在 depth=1 时本就 cap=0 走内联，但显式钳位更稳 |
| `src/rvs_pipe.c` | `emit_frame` 里 `return ep.failed == 0` 由裸读改为 `__atomic_load_n(&ep.failed, __ATOMIC_ACQUIRE)` | worker 用 `__sync_fetch_and_add(&ep.failed,1)` 写、主线程裸读是数据竞争 |
| `README.md` | 删 `RVS_ALLOC_ZERO=1`（代码中已无此开关）；`RVS_OUT_RING=<1..4>` 改 `<2..4>` 并说明下限 2 的理由；1080p OOM 段改为“`n>20000` 自动 int8 KV ring 可完整跑 1080p”；`RVS_KV_I8` 描述补 V ring 量化 | 纯文档同步，不影响运行 |

说明：`rvs_gen.c` 的 `qx`/`xs` 常量分配两行（`ALLOCT(qx,512*4096)` / `ALLOCT(xs,512*4)`）在本轮开始时**已在源码中**（前序会话已恢复），故未重复改。`RVS_ZERO_COPY_WEIGHTS` 在 C 代码中已无残留，仅 OPTIMIZATION.md 历史事故段提及（符合预期，保留）。

### 7.2 任务二：W8A8 跨进程不确定性 → **已确认确定**

历史观测（§6.2/§6.2b）：W8A8 同参数跨进程曾出现 ~53 dB 波动，bf16 逐位确定，怀疑 padding 行/未初始化内存。本轮用当前二进制（含 §6.2 的 `xs` 越界写修复）系统复测：

- **test_gen（单关键帧，320×320，固定噪声）**：W8A8 连跑 3 次，`z` dump **逐位一致**；bf16 连跑 2 次逐位一致。
- **test_dec**：两跑输出逐位一致。
- **端到端**：320×320 16 帧 W8A8 两跑 raw **逐位一致**；480×854 24 帧 W8A8 两跑 raw **逐位一致**。

结论：跨进程不确定性**在当前二进制下不复存在**。根因即 §6.2 的 `xs` 激活 scale 越界写（写坏相邻缓冲/未初始化区），修复后 W8A8 已逐位确定。无需再查 padding：`rvs_quant_rows_bf16` 对 `row>=a.rows` 直接 `return`（不写 padding 行），而调用方 `rvs_buf_new(…,1)` 的 zero 路径已把 padding 区清零。`RVS_ALLOC_ZERO` 开关代码中已不存在，故无法/无需再做“对照跑”。**该项记为已解决，无遗留负结果。**

### 7.3 本轮重生的 golden（`/private/tmp`，供后续 A/B）

| 文件 | 内容 | 生成命令要点 |
|---|---|---|
| `check_oldbin.raw` | 320×320 2 帧 W8A8 | `--window 16 --limit 2` |
| `reg320v2.raw` | 320×320 16 帧 bf16 | `--gen bf16 --window 16 --limit 16` |
| `reg320w8.raw` | 320×320 16 帧 W8A8 | `--window 16 --limit 16` |
| `final854.raw` | 480×854 24 帧 W8A8（→1920×3416） | `--window 16 --limit 24` |

修复后重跑以上四条命令，输出与 golden **全部逐位一致**（含 `RVS_OUT_RING=1` 钳位路径）。`test_gemm` 三档：int8 0.221359 / bf16 0.205956 / f16 0.0193787。

## 8. 2026-12-22：速度优化实验（任务三，7 项按序 A/B）

> 本轮起点：/tmp golden 已重生（§7.3）。负载 loadavg 1.1–1.5，交替取中位数。
> 480×854×24f W8A8 基线（本轮实测）：**main 15.24–15.91 s**，gen 6.65–6.90 s（3 kf）/ cond 0.50 s / dec 7.5–7.84 s。
> 与任务描述的“21.4 s（gen 8.7 / cond 0.65 / dec 10.1）”相比，基线已快约 28%——是 2026-12-16~19 各轮
> 注意力向量化/双缓冲/小算子融合/输出编码解耦的累计收益（§6.9–§6.14），非本轮引入。
> 当前 480p decoder 单步 `[prof]`（6 帧平均）：embed 0.006 / prep 0.015 / **attn 0.22 s**（已低于描述的 0.304，
> 4×8 tile 改造后下降）/ **post 0.061 s** / head 0.005 s。gen 每关键帧：qkv+rope+ring 0.39–0.47 / selfattn+selfout
> 0.37–0.62 / **cross 0.33 s** / ffn 0.87–0.88 s。

### 8.1 [window 16/24/32 时间-画质] 已实测，结论：保持默认 window 16

480×854×24f W8A8，交替实测（loadavg 1.1–1.5）：

| window | 关键帧数 | gen | cond | dec | main total | 输出 vs window16 PSNR |
|---|---|---|---|---|---|---|
| 16 | 3 | 6.90 s | 0.50 s | 7.84 s | **15.91 s** | —（基线） |
| 24 | 2 | 4.38 s | 0.34 s | 7.75 s | **13.04 s**（-18%） | 39.65 dB |
| 32 | 2 | 4.15 s | 0.33 s | 7.26 s | **12.32 s**（-22%） | 与 24 **逐位相同** |

- **window 24 与 32 在 24 帧序列上产生相同的关键帧布局（均为 2 kf：帧 0 与帧 ≥24），输出逐位一致**（`cmp` 通过）。
  因此“24 帧”这一长度下 window 24/32 等价，window 32 不再带来额外收益；差异只会在 >32 帧序列显现。
- window 16（3 kf）比 window 24/32（2 kf）**更慢 ~2.5–3 s 但 PSNR 更高**（2 kf 输出 39.65 dB）。
  默认 window 16 来自上游参考实现的画质选择，**未改动**（改默认是画质/速度产品决策，超出本任务“不达标即回退”范围）。
- 结论：**window 增大只省 gen、不省 dec**（dec 固定 24 帧，~7.8 s，占总墙钟 ~50%）。若要提速应优先攻 decoder（见 §8.5/§8.6 负结果）。

### 8.2 [cross attention 融合单 kernel] 负结果：latent z 32 dB（最终 RGB ~49.4 dB）且提速 <2%，32 KB 共享内存是硬约束

代码中**已存在**融合 kernel `rvs_gen_cross_attn_bf16`（`RVS_GEN_CROSS=tc`，opt-in），QK/softmax/PV 全程在 threadgroup。
本轮实测其 latent z 精度（test_gen，单关键帧，与 legacy 三段路径对比；注意这是 latent z 口径，非最终 RGB）：

| 路径 | z vs legacy 路径 | 备注 |
|---|---|---|
| legacy（默认，bit-exact 参考） | — | scores/P 走 device f32/bf16 |
| `RVS_GEN_CROSS=tc`（bf16 权重） | **32.08 dB** | max_abs 0.477 |
| `RVS_GEN_CROSS=tc`（w8a8） | **28.86 dB** | max_abs 0.336 |

**根因定位（本轮关键发现）**：融合 kernel 把 QK 结果（scaled scores）以 **bf16** 写进 threadgroup `sS`
（`threadgroup bfloat sS[64*128]`，kernel 第 3079/3135 行），legacy 路径的 scores 是 **f32** device 内存
（`rvs_gemm_qk_bf16` 输出 float，`rvs_softmax_rows_f32_bf16` 全程 f32）。scores 经 bf16 舍入后进入 softmax，
相对 f32 引入 ~8.7 dB 额外误差（2⁻⁸ 幅度），这是 32 dB 的主因。P 在两条路径都是 bf16（`sP`/`rvs_gemm_pv_bf16`），非差异点。

**为何无法简单改为 f32 scores**：M5 Pro 每 threadgroup 共享内存上限 **32768 B（32 KB）**。融合 kernel 现用
`sS`(bf16,16 KB) + `sP`(bf16,16 KB) = 32 KB，已满。若 scores 升 f32 需 32 KB，加 `sP` 16 KB = 48 KB，超限；
要把 P 降 bf16 仍占 16 KB → 必须重排双缓冲/缩小 tile（64-key → 32-key，QK 描述符与 PV 重映射），属结构性重写。

**最终 RGB 口径校准（避免把 latent z PSNR 误读成画质崩塌）**：上表 32.08 dB 是生成器输出 latent `z`
与 legacy 路径的 PSNR。映射到最终解码 RGB，同族改动在 320p W8A8 上实测约 **49.42 dB**、480p 16f 实测 **51.9 dB**
（vs bf16 参考 49.95 dB，与默认 legacy 的 49.97 dB 相当，见 §6.4）。因此 `RVS_GEN_CROSS=tc` 的最终画面质量
**接近无损**，真正不把它设为默认的原因是**提速太小**：480p 整轮 12.80→12.50 s（约 −2%）、320p 约 −1.7%，
处于计时噪声边缘（§6.4）。

**判定**：若目标是 latent z 与默认路径 ≥90 dB（严格数值等价），融合路径须重写 threadgroup
布局（f32 scores + bf16 P 双缓冲 32-key tile），工作量大且 PV 走 `matmul2d_descriptor(128,64,64)` 对 N 的
约束已吃满（见 §8.4）。即便实现，预期整轮收益也仅 ~1–2%（<0.15 s/24 帧），**风险/收益比不划算，
保留 bit-exact legacy 三段路径为默认**。`RVS_GEN_CROSS=tc` 作为可控画质/速度权衡的 opt-in 开关保留。

### 8.3 [rope+ring 融合进 qkv 线性 epilogue] 未启动：依赖 GEMM epilogue 写 ring 布局，风险高、收益不确定

当前 480p 每关键帧 `qkv+rope+ring` 0.39–0.47 s（gen 单段最大头，ffn 0.87 s 之外）。任务预期省 30–40%。
- 结构：q/k/v 三个 `gen_linear`（int8 GEMM，epilogue 已是 bf16 dequant+bias）→ 各自 `rvs_rmsnorm_bf16` →
  `rvs_gen_rope_q_tile_bf16`（写 `q_rot`）/ k 的 rmsnorm 直接写 `k_ring`（bf16 路径已省掉 kt→ring 拷贝，
  见 §7 源码 773–781 行）/ `rvs_gen_v_to_tok_bf16`（写 `v_ring`）。
- 融合需把 RoPE 配对旋转 + ring 目标布局写进 int8 GEMM 的 TensorOps epilogue。`matmul2d` 的 destination
  cooperative tensor 只支持线性/固定 stride 写回，**RoPE 是 head 内同行配对、ring 是 4-slot 交错布局**，
  非 GEMM 输出自然排布，epilogue 无法表达任意 scatter。需把 rmsnorm+rope 做成独立 threadgroup 再写 ring
  （即“融合 rmsnorm+rope 成 1 kernel”，收益 ~1 次 `qv` 读写，约 10–15%，而非 30–40%）。
- **判定**：任务描述“epilogue 直接旋转并写 ring”在当前 Metal `matmul2d` API 下不可直接表达（同 §8.2 的
  API 约束）。可实现的是“rmsnorm+rope 单 kernel”（~10–15%，约 0.04–0.07 s/kf），低于任务 30–40% 预期且
  需逐头位精确验证 RoPE 配对，**本轮未实施**（避免半成品的 bit-exact 回归风险）。列入后续（§8.7）。

### 8.4 [K=48 maptest] 可行性已证实：`matmul2d_descriptor(128,48,64)` 编译通过、pipeline 可建

独立探针（`/private/tmp/maptest48.metal` + `.m`，复用引擎编译选项：`#include metal_tensor` +
`MetalPerformancePrimitives` + `using namespace mpp::tensor_ops` + `RVS_TENSOR` + safe math）：

```
shader compiled OK
PIPELINE BUILT OK: matmul2d_descriptor(128,48,64) accepted. simdgroup threads=32
```

- **结论：TensorOps 描述符接受 N=48**（128×48 的 QK 形状可编译、pipeline 可构建）。此前担心的“N 必须整除
  8/16”不成立——48 是合法 extent。
- **为何仍不给解码器条件平面加 K=48 分块**：条件平面是 48×48 窗口，当前 V2 kernel 用 `matmul2d_descriptor(128,32,…)`
  的 32-key 子块（64-key block 内的窄窗），K=48 需把 48 维 key 窗口拆成 32+16 两描述符或单 48 描述符+尾部掩码，
  要重写条件准备 + 解码两步的全部 V2 分支并逐位验证 tw/th 全组合。条件平面 attention 在 480p 单步仅占
  attn 0.22 s 的一小部分（条件平面只跑一次/关键帧，非每帧），**有效计算率 65% 的收益上限约 0.02 s/关键帧**
  （<0.1%/24 帧），低于测量噪声，**不实施**（记录可行性结论即可）。

### 8.5 [decoder attention alpha/L 双缓冲] 负结果：当前 V2 已非“单缓冲竞争”瓶颈，去中段 barrier 收益 < 噪声

任务描述“单缓冲竞争被否、可省 ~0.024 s/步 ≈ 0.6 s/24 帧”。核查当前 `rvs_dec_tc128_attn_v2_f16`（2026-12-18
第四批已改造，见 MEMORY/§6.13）：
- 现 kernel 的 alpha/L **已独立成 `sA[256]` 1 KB 数组，不再与 scores/P 共享 buffer**（第 2443–2450 行注释
  “alpha/L vector lives in its own 1 KiB array instead of aliasing sS. Total threadgroup memory 17 KiB (was 32 KiB)”）。
  即“单缓冲竞争”已在第四批被消除——sS/P 用 64×128 half 共享（16 KB），sA 独立 1 KB，总 17 KB（residency 反而提高）。
- 现 alpha 读取走 `sAlpha[w_q0]`（w_q0 由 lane 闭式计算），barrier 序列为：QK→写 sS→读 sS（barrier）→
  算 P 写 P + 写 sA（barrier）→ 读 sA 重缩放 accO → PV →（barrier）。中段 barrier 是 **PV 读 P 与 sA 写** 的
  跨 warp 依赖，非 alpha/L 单缓冲竞争。双缓冲 sAlpha/sL 交替并不能去掉这个 barrier（PV 仍要等全部 P 就绪）。
- **判定**：任务前提（单缓冲竞争可去 barrier 省 0.024 s/步）已被第四批改造推翻——竞争源已消除，剩余 barrier
  是 PV 数据依赖，无法用 alpha/L 双缓冲绕过。**负结果，不实施**。当前 attn 0.22 s 已是 V2 上限（§6.14 结论一致）。

### 8.6 [decoder post 段 add+RMSNorm 融合] 已实现（无需改动）

核查 `rvs_dec.c` 解码 step post 段（第 663–683 行）：
- `x += ao2; hn = rmsnorm(x)` 已由 **`rvs_add_rmsnorm_f16`** 单 kernel 完成（第 665–670 行，写回 `ds->x` 与 `ds->hn`）。
- 层间 `x += ff; hn = rmsnorm(x, blk[b+1].anorm)` 同样由 `rvs_add_rmsnorm_f16` 融合（第 675–678 行）。
- 即任务描述的“含一次独立 n×512 add+norm 读写”**已在前序轮次融合**（§6.13 小算子融合）。当前 post 0.061 s/步
  已是融合后数值（含 out_w linear + gu_swiglu + down_w linear 三个 GEMM，非纯 add+norm）。
- **判定**：无需改动。post 剩余时间是 3 个 f16 GEMM（out/gu_swiglu/down），非 add+norm 访存。不实施。

### 8.7 [1080p kv_i8 就地解量化] 负结果：kv_i8 已自动启用（1080p），就地解量化是纯读侧优化但非瓶颈

- **现状核查**：`s->kv_i8 = (kv!=NULL) || ((size_t)s->n > 20000)`（rvs_gen.c 563 行）。
  - 480×854：n = ph·pw = 60×107 = **6420 < 20000** → **不自动开**（final854.raw 走 bf16 ring，bit-exact 基准）。
  - 1920×1080：n = 240×135 = **32400 > 20000** → **自动开**。
  - 注：`n = ph*pw = (Hp/8)*(Wp/8)`（2×2 patchify），不是 Hp·Wp/16 误算的 25680；本轮已按源码修正 token 口径。
- **就地解量化**：现路径每层 attention 前整环 `rvs_gen_v_dequant_i8` 把 v_ring（int8+per-(token,head) scale）
  解回 bf16 `v_tmp` 再喂 PV。改“PV 读时按 key scale 就地解量化”需 PV 的 `matmul2d` 右操作数（V）在
  threadgroup 里乘 scale——但 PV 的 V 来自 device `v_ring`，TensorOps 的 source tensor 不支持在 MMA 内
  做非均匀逐列 scale（scale 是 per-(token,head) 128 维，非 MMA 可表达的常量）。需先把 int8 V 拷进
  threadgroup 再手动乘 scale 再 MMA，等于把 `rvs_gen_v_dequant_i8` 搬进 kernel 且占用 32 KB 共享内存
  （与 §8.2 同样的 32 KB 硬约束冲突）。
- **实测对照**（480p，`RVS_KV_I8=1` 强制开 vs 默认 bf16，24f）：
  - 速度：kv_i8=1 gen 6.78 s vs kv_i8=0 gen 6.65 s —— **kv_i8 反而略慢**（dequant 开销），无速度收益。
  - 画质：kv_i8=1 vs bf16 输出 **48.5 dB**（lossy，符合“对照历史 ~52.7 dB”量级）。
- **判定**：kv_i8 是**内存特性**（1080p 必需），不是速度特性；480p 上它更慢且降画质。就地解量化受 32 KB
  共享内存 + MMA 无逐列 scale 双重约束，**不实施**（负结果）。1080p 的 kv_i8 保留为自动 OOM 防护（§4 结论不变）。

### 8.8 本轮任务三小结

| # | 项 | 结果 | 是否实施 |
|---|---|---|---|
| 8.1 | window 16/24/32 | 已实测：24/32 在 24 帧下逐位相同（2 kf），16 更慢 2.5s 但画质更高；保持默认 16 | 仅实测记录 |
| 8.2 | cross 融合单 kernel | latent z 32.08 dB（最终 RGB ~49.4–51.9 dB，§6.4），提速仅 ~1.7–2%（噪声边缘） | **保留 legacy 默认，`tc` opt-in** |
| 8.3 | rope+ring 进 qkv epilogue | RoPE 配对/ring 布局非 MMA epilogue 可表达，预期收益低于任务 30–40% | 未实施（后续） |
| 8.4 | K=48 maptest | **描述符接受 N=48（可行）**；条件平面收益 <0.1%/24 帧 | 仅证实可行性 |
| 8.5 | attention alpha/L 双缓冲 | 单缓冲竞争已在 12-18 第四批消除（sA 独立 1 KB），剩余 barrier 是 PV 数据依赖 | **负结果** |
| 8.6 | post add+RMSNorm 融合 | 已由 `rvs_add_rmsnorm_f16` 实现（前序轮次） | 已存在，无需改 |
| 8.7 | kv_i8 就地解量化 | 1080p 已自动开；480p 上 kv_i8 更慢且 48.5 dB；MMA 无逐列 scale + 32 KB 约束 | **负结果** |

**综合结论**：本轮 7 项中 2 项（8.6/8.7 的前提）经核查已在代码中实现、3 项（8.2/8.5/8.7）经根因分析为结构性
不可行或收益 < 噪声（均记录负结果与数据），1 项（8.4）证实可行性但收益不足，1 项（8.1）完成实测，1 项
（8.3）因 Metal MMA epilogue 表达限制未启动。**480×854×24f W8A8 保持 15.24–15.91 s 不变**（所有验证仍
逐位一致，见 §7 验收）。与 §6.14 一致：**bit-exact / 高精度路径的优化空间已枯竭，剩余热点（dec_tc128 0.22 s/步、
gen ffn 0.87 s/kf）均在硬件/算法上限附近**。进一步提速只能走“允许画质损失”的路线（如 window 增大、kv_i8
在 480p 强制开省内存但降 48.5 dB 且更慢），属产品决策。

### 8.9 优化空间复核（2026-12-22 上午，`RVS_PROF_KERNELS` 全量热点 + 理论上限对比）

loadavg 1.05–1.26，480×854×24f W8A8，串行剖析 sum 17.04 s（中位数-sum 15.10 s，即墙钟口径），48 kernel：

| kernel | ms | 占比 | 效率评估 |
|---|---|---|---|
| `rvs_dec_tc128_attn_v2_f16` | 5845 | 34.4% | TensorOps 是主成本（v2 消融证，§6.9：去掉 mmQK/mmPV 省 1.65/1.29 s）；有效吞吐落在 f16 隔离微基准（26 TFLOPS）量级，已近 TC 平台。注：§8.9 初稿的 61.9/57.6 TFLOPS 为误算（参数口径错，见 §8.10），不采用 |
| `rvs_linear_int8_swz` | 4108 | 24.1% | 30.4 TOPS = int8 隔离微基准峰值 46.3 TFLOPS（64 TG 占满核，§8.11）的 **66%**（差在真实 5 GB 权重 L2 流量 + int32→bf16 反量化 epilogue）；同形状 f16 仅 26.0，**int8 比 f16 快 1.78×（非理论 4×，§8.11）** |
| `rvs_gen_tc128_attn_bf16` | 1564 | 9.2% | bf16 TC 近峰值（旧内核算法，w40 不适用 480p，§6.14 已证 2% 上限不做） |
| `rvs_linear_f16` | 1172 | 6.9% | 解码器 f16 GEMM，大形状近峰值 |
| `rvs_linear_swiglu_f16` | 914 | 5.4% | 融合版（§2.5），已含 epilogue |
| **Top5 合计** | **13603** | **79.9%** | 全部在硬件/算法上限附近 |
| cross 三段（qk+pv+softmax） | 1288 | 7.6% | 融合单点提速仅 ~1.7–2%（§8.2/§6.4），收益近噪声 |
| 长尾 27 个（单个 <1%） | 1406 | 8.3% | 2026-12-18 第三/四批已向量化（§6.12/§6.13），残余为 launch 开销 |

**结论（优化空间定量）**：
1. **可 bit-exact 收割的空间 ≈ 0**。Top5 全部贴本引擎 TC 平台（解码 f16 attention 有效吞吐与 f16 隔离微基准
   ~26 TFLOPS 同量级，int8 GEMM 30.4 TOPS 为 int8 微基准上限 46.3 的 ~66%，见本节表与 §8.10），长尾 8.3% 中大部分是
   固定 launch/同步开销（串行剖析下 submit 29 µs/次 ×~3000 次 ≈ 0.09 s，占比 0.5%），且 12-18 批次已把
   主要小算子全部向量化/融合完毕。
2. **cross-attn 7.6% 的融合单点收益近噪声**：`tc` 最终 RGB PSNR 49.4–51.9 dB（接近无损，§8.2/§6.4），但整轮提速仅
   ~1.7–2%，且 latent z 与默认路径非逐位等价，因此保留为 opt-in 而非默认。
3. **结构性天花板**：进一步提速只剩三条路，全部涉及产品决策而非引擎改动——
   a) window 16→24+（-18% 但 PSNR -~12 dB，§8.1）；
   b) 480p 强制 kv_i8（省内存但 -48.5 dB 且更慢，§8.7）；
   c) `--fast` 2× 输出路径（-60%~-68%，PSNR ~31.5 dB，README）。
4. 与 §6.13/§6.14 的枯竭结论一致且现在有逐 kernel 效率数字支撑：**480×854 档的 bit-exact 优化空间已
   收敛到 <1%（长尾 launch 开销级），无值得实施的下一项**。

### 8.10 §8.9 数据纠错：解码器 attention 吞吐与 int8/f16 速率比（用户质询后复核）

**纠错**：§8.9 初稿的 "61.9 TFLOPS ≈ f16 峰值 95%" 是**误算**——误用生成器自注意力 24 头×128 维
参数去算解码器内核（实际 8 头×64 维，`RVS_DEC_HEADS=8, RVS_DEC_HD=64`）。后续一次"更正"又给出
32.4/57.6 TFLOPS，该口径仍不可靠：每 tile 的有效 key 数取决于 2D 窗口位置（边缘 tile 更少），且
4 plane 的 tile 数不同，按"全 token × 平均窗"粗算会偏差很大；57.6 也超过本机 f16 隔离峰值（26），
物理上不成立。**本节不给出解码器 attention 的精确 TFLOPS**，只保留可靠结论：TensorOps 是主成本
（§6.9 v2 消融）、有效吞吐与 f16 隔离微基准（~26 TFLOPS）同量级、已近 TC 平台。

**int8 比 f16 快多少（2026-12-22 隔离微基准，`/private/tmp/tcbench.{metal,m}`）**：
同形状 128×128×16384 稠密 GEMM、int8 与 f16 完全同 tile/同 8 simdgroup，比值与 K、网格无关：

| 网格 | int8 | f16 | int8:f16 |
|---|---|---|---|
| 16 TG | 40.7 TFLOPS | 23.4 TFLOPS | 1.74× |
| 64 TG（占满 20 核） | 46.3 TFLOPS | 26.0 TFLOPS | **1.78×** |

- 引擎内 `rvs_linear_int8_swz` 实测 30.4 TOPS = int8 隔离峰值 46.3 的 **66%**（差在真实 5 GB
  权重 L2 流量 + int32 反量化 epilogue + bf16 写回，非 TC 速率问题）。
- **为何理论 4× 只兑现 ~1.75×**：4× = 2×（int8 半字节，同宽操作数槽打包 2× 元素）**×** 2×（整数
  MAC 通路 2× 速率）。Apple tensor core 是**固定 tile/周期吞吐的矩阵单元**——128×128×128 的 MMA
  无论 int8/f16 都按同一 tile 速率发射，int8 只兑现"同 tile 塞 2× 元素"的打包红利，**整数通路并未
  做成 2× 速率独立流水线**，故净得 ~1.75×（打包 2× 被共享 tile 发射率略摊薄），而非 4×。
- 结论：W8A8 算力侧只拿 ~1.7×，主要收益在**显存/带宽减半**（权重 10→5 GB、操作数流减半），与
  "FFN 贴 int8 上限无调参空间"（§2.6/§6.9）一致。

（§8.9 正文已按本节的隔离微基准口径更新：f16 隔离微基准 ~26 TFLOPS、int8 46.3 TFLOPS、比值 ~1.78×；引擎内 int8 GEMM 30.4 TOPS = 峰值 66%。）




## §9 官方 Comfy-Org ConvRot INT8（x4）与 LightX2V 2× 模型接入（2026-12-26）

### 9.1 格式与在线激活旋转（ConvRot）
- 官方 safetensors 中线性层为 `weight`（I8 `[N,K]`）+ `weight_scale`（F32 `[N]` per-row）+ `comfy_quant`（JSON：`int8_tensorwise`, `convrot=true`, `convrot_groupsize=256`）。
- H256 为 4 阶 H4 张量积 Hadamard 矩阵除以 16（对称、自逆）。权重离线已乘 H；**推理激活也必须按每 256 通道一组乘 H 再 per-row INT8 量化**。
- 实现：MSL 核 `rvs_quant_rows_convrot_bf16`（256 线程/行，threadgroup 蝶形 4 级 FWHT，两趟计算避免分配旋转中间显存缓冲），`ops::w8_linear(..., convrot: bool)` 在 `convrot && K%256==0` 时选用。FFI 为 `rvs_w8_linear_ex(..., convrot)`。
- 启用条件：`load_wlin` 中仅当 `RVS_CONVROT` 存在、来自 W8 文件、且 prefix 以 `blocks.` 开头时置 `w.convrot=1`（非 block 线性层仍是本地未旋转 W8A8 权重，不旋转）。
- 转换：`downloads/official/convert_convrot.py` 以本地 `generator_w8a8.safetensors` 为底覆盖 300 个 block 线性层。

### 9.2 运行方法
```bash
cd relayvsr-rust
# 1) x4 官方 ConvRot（输出仍为 4×）
RVS_CONVROT=1 RVS_W8_FILE=/Users/qitmac001806/relayvsr/downloads/official/generator_x4_convrot.safetensors \
  ./target/release/relayvsr-rust <lrDir> <outDir> ../weights --gen w8a8 --window 16

# 2) 官方 x2 lightx2v（真 2×，独立权重目录 + 独立 VAE）
W2=/Users/qitmac001806/relayvsr/downloads/official/weights_x2
RVS_SCALE=2 RVS_CONVROT=1 ./target/release/relayvsr-rust <lrDir> <outDir> "$W2" --gen w8a8 --window 16
```
- `weights_x2` 由 `downloads/official/convert_x2.py` 生成（含 x2 专属 VAE 与 K=192 的 lq_proj.conv1）。
- **注意**：官方 VAE 的 5 个卷积权重（`condition_encoder.projection`、`lr_encoder.layers.{0,2,4,6}`）在 safetensors 中都是 `[O,I,kh,kw]`，必须全部 `transpose(0,2,3,1)` 为本地 channels-last 布局。曾因漏掉 `layers.0`（shape `[64,3,3,3]` 三边相等不易察觉）导致 c0 特征错排、x2 输出 4/8px 网格条纹且残差放大到 0.109；修正后条纹消失、残差 abs 均值 0.0427。

### 9.3 结果与性能（M5 Pro）
- x4 ConvRot（320×320 1f，固定 noise）：对本地 bf16 的 PSNR 由自研 W8A8 的 **47.53 dB 提升到 50.21 dB（+2.68 dB）**，MAE 0.517→0.382。开销：320p 1f gen 0.80→1.02s；480×854 24f 端到端 27.29s→31.46s（约 +15%）。后续优化方向：激活旋转单趟化（小 K 缓存 threadgroup 或复用临时 bf16 缓冲后接原量化核）。
- x2 LightX2V（真 2×，latent 网格 H/8，patchify 后 token 网格 H/16）：320×320→640×640 4 帧流式全部正确输出；480×854 24f → 960×1708 端到端 **10.54s**（gen 3.28s / cond 0.25s / dec 3.67s），较 x4 快约 2.6–3×。x2 画质比纯 bicubic 锐利，但边缘有轻微锐化白边/光晕，若追求极致画质仍以 x4 ConvRot 为首选。
- 兼容性：所有改动默认关闭（`rvs_scale()` 默认 4，`convrot` 默认 0）；x4 原 Metal kernel 未改动（新增独立 `_x2` 核）；最终 `selftest.sh` **10 PASS / 0 FAIL**。

### 9.4 ConvRot 在线旋转+量化速度优化（2026-12-26，fused kernel）
- **问题**：原 `rvs_quant_rows_convrot_bf16`（单 threadgroup 串行 12/56 组 + 两趟 H256）使 480×854×24f 的 gen 从 baseline ~11.2s 增至 12.6–14.3s，该 kernel 单项 2390ms。
- **方案演进**：
  - v2（单 simdgroup SIMD 并行 + threadgroup 缓存）：2572+1638ms，更慢，弃。
  - v3（两阶段：`rvs_convrot_blocks_bf16` 旋转写 scratch + 现成 row quantizer）：~1981ms（1564+255+162），端到端收益不明显，弃。
  - **v4/v5（最终，fused 单趟）**：`rvs_convrot_fused_body<K_>` 模板 + `rvs_convrot_fused_3072` / `rvs_convrot_fused_14336`。每行一个 256-thread threadgroup（8 个 simdgroup，每组认领若干 256-group）；激活全程驻留寄存器，四级 H4 蝶形用 `simd_shuffle` 完成，行 amax 用 `rvs_quant_block_amax`，最后直接量化写出。无 scratch、无第二趟。
  - v5 布局（合并访存）：lane l 持连续 8 元素 `t = 8l + c`（16 字节向量加载 + uint2 打包 int8 写出）；蝶形分级：s=0 纯寄存器、s=1 lane^1×reg bit2、s=2 lane bits1,2、s=3 lane bits3,4。
- **正确性**：与优化前 ConvRot 输出 **逐像素 bit-identical**（320p 1f PSNR=inf, MAE=0）；vs bf16 50.209 dB 不变。调试中发现两个真实 bug：s0/s1 就地写污染同组寄存器（需临时 nv 数组）、s3 的 lmax 误用未乘 1/16 的 nv 值（scale 大 16 倍）——均通过独立 Metal 单元测试（`/tmp/mtl_test.swift` 逐级对比 numpy）定位修复。
- **性能（480×854×24f, M-series）**：fused_3072 922ms (n=510) + fused_14336 692ms (n=90) ≈ 1.61s，替代原 2.39s；gen 12.5–12.9s（旧 12.6–14.3s），ConvRot 相对 baseline (~11.2s) 的额外开销从 ~2.2s 降至 ~1.4s。剩余开销为蝶形计算本征成本（对比 baseline 同路径 quant kernel 0.42s），合并访存未再提速说明瓶颈在 ALU/shuffle 而非带宽。
- **注意**：shader 由 build.rs 在编译期嵌入，编辑 `rvs_kernels.metal` 后必须 `touch` + `cargo build --release` 才生效（cargo 的 rerun-if-changed 有时不会捕获编辑）。

### 9.5 旋转开销进一步压榨尝试与结论（2026-12-26 下午）
- **二进制陷阱（重要）**：`relayvsr-rust/` 目录的 crate 实际名为 `relayvsr-mac`，`cargo build --release` 输出到**工作区** `../target/release/relayvsr-mac`，而不是 `relayvsr-rust/target/release/relayvsr-rust`（后者是 13:15 的旧产物）。之前一轮的"v5 24f 计时"部分是在旧二进制上跑的；重新在真实二进制上验证：fused kernel 单帧 vs 旧 ConvRot **逐像素 bit-identical（PSNR=inf）**，selftest 10/10 PASS。真实每步激活行数 **m=6420**（此前假设的 2040 有误）。
- **kernel 实测（真实二进制，3f profile）**：`fused_3072` 754ms (n=360, med 2.31ms) + `fused_14336` 556ms (n=60, med 9.66ms) ≈ **1.31s**；24f 端到端 ConvRot 额外开销 ≈ +0.8s（gen 11.6–11.8s → 12.5s，波动 ±0.6s 内）。
- **瓶颈定位（独立 Swift/Metal 微基准，m=6420）**：纯量化（无旋转）310µs vs 完整 747µs（K=3072）；175µs vs 717µs（K=14336）→ 旋转纯开销 ~0.44/0.54ms，与 shuffle+ALU 计算量成正比，**不在带宽**（单次 15MB 搬运理论 ~75µs）。
- **SG 平衡化实验（body 参数化 `<K, SG>`，`rvs_quant_block_amax_sg`）**：
  - 隔离微基准：K=3072 用 12 simdgroups（384 线程，每组独占一个 simdgroup）比 8 simdgroups 快 16%（1292→1082µs）；K=14336 增线程反而更慢（threadgroup 内存受限）。
  - **真实 kernel profile：SG8 vs SG16（512 线程）耗时几乎相同（510.9 vs 514.1ms）**——隔离收益在真实管线中消失（真实 dispatch 的 launch 间隔/GPU 调度掩盖了该差异）。
  - 非 2 的幂 SG（6/12）在隔离环境 bit-exact 却在真实管线中数值漂移（PSNR 19–34），SG16（2 的幂）bit-exact；根因未完全定位，**不采纳非幂次 SG**。
  - 结论：**平衡化不带来真实收益**，保持 SG=8/256 线程（已验证 bit-exact + selftest）。
- **剩余开销的性质**：~1.2s 是 H256 旋转 4 级 shuffle 蝶形 × 30 blocks × 3 kframes 的本征 ALU/shuffle 成本，且 GEMM 侧（6.4s）两种路径完全相同，因此 ConvRot 相对无旋转 baseline 的 +0.8s 端到端开销**无法通过量化路径优化消除**。进一步逼近"免费"只剩三条路：① 权重侧改回非旋转格式（失去官方精度收益，不可行）；② bf16 GEMM 路径不用 convrot（画质 50.2→47.5dB，已否决）；③ 未来若支持 FP8/int4 激活，旋转可与更低精度量化合并摊薄——属架构级改动，非本次范围。

### 9.6 ConvRot 默认开启（2026-12-27）
- **以前**：ConvRot 默认关闭，必须显式设 `RVS_CONVROT=1` 环境变量才会对 `blocks.` 前缀层开启在线激活旋转。
- **现在**：默认开启。`gen_model::load` 在打开 int8 w8 权重文件时，若文件名包含 `convrot`（如官方 `generator_x4_convrot.safetensors`），自动设置 `RVS_CONVROT=1`，使 `load_wlin` 对 `blocks.` 层开启 convrot。普通非预旋转 W8A8/bf16 权重不受影响（convrot=0），避免激活旋转与未旋转权重错位。
- **关闭方式**：`--no-convrot` CLI 选项，或 `RVS_NO_CONVROT=1` 环境变量（优先级高于 `RVS_CONVROT`）。
- **实现**：
  - `gen_model.rs` `load_wlin`：`convrot = 1` 仅当 `from_w8file && prefix.starts_with("blocks.") && RVS_NO_CONVROT 不存在 && RVS_CONVROT 存在`。
  - `gen_model.rs` `load`：w8 权重文件名含 "convrot" 时自动 `set_var("RVS_CONVROT", "1")`。
  - `main.rs`：`Options` 新增 `convrot: bool`（默认 `true`）；CLI 新增 `--no-convrot`；`Engine::new` 中 `convrot=false` 时设置 `RVS_NO_CONVROT=1`。
- **验证**：selftest 10/10 PASS（非 convrot weights 结果不变）；x4 convrot weights 无需 `RVS_CONVROT=1` 即自动开启，输出与显式设 `RVS_CONVROT=1` bit-identical（PSNR=inf）；`--no-convrot`/`RVS_NO_CONVROT=1` 能关闭，gen 0.60s→0.52s（少旋转开销）。

### 9.7 x2 速度优化：流式编码管线（2026-12-28）
**背景**：x2 真 2× 在 480×854 24f 下引擎主耗时 gen 2.0s + dec 2.05s + cond 0.13s + 权重加载 0.5s，GPU 内核侧与 x4 同效率（int8 GEMM ~29–30 TOPS ≈ 隔离峰值 46.3 的 65%；decoder attention ~18 TFLOPS ≈ f16 峰值 26 的 70%），bit-exact 内核空间与 x4 一样已收敛；但墙钟里 ffmpeg 抽帧/编码（x265 0.45s）+ 4 次 ffprobe 启动（~0.1s）是串行在引擎前后的纯 CPU 开销。

**改动（`src/media.rs`）**：
- **流式编码**：默认 rawvideo 路径不再先写临时 `sr.raw` 再编码，而是 `mkfifo` 一个 FIFO，先 spawn `ffmpeg` 编码器从 FIFO 读 raw RGB24，引擎 `Emitter` 直接把帧写入 FIFO → GPU 推理与 x265 编码并行；编码失败/引擎失败均正确回收子进程。
- **x265 低延迟参数**：默认追加 `-x265-params rc-lookahead=4:bframes=2`（否则 x265 缓冲 ~20 帧 lookahead，EOF 时一次性 flush 0.35s，等于没藏住）；可用 `RVS_X265_PARAMS` 覆盖。同 CRF 下码率 +1.2%（测试片 764,783 → 774,131 B），编码输出仍逐字节确定。
- **单次 ffprobe**：fps/宽高/音轨从 4 次 ffprobe 调用合并为 1 次（`probe_video_info`）。
- png-io 路径保持原逻辑，同样应用默认 x265 参数；`--upmode 4x-down` / `--fast` 流式路径与 `-vf scale=iw/2:ih/2` 兼容（已验证输出 960×1708）。

**A/B（同机交替 3 轮，`/usr/bin/time -p`，480×854 24f `--scale 2` 默认）**：
| 指标 | 基线 | 优化后 | 变化 |
|---|---|---|---|
| 墙钟（3 轮） | 6.02 / 5.03 / 5.13 s（中位 5.13） | 4.61 / 4.62 / 4.68 s（中位 4.62） | **-10%** |
| 吞吐 | 4.68 fps | **5.19 fps** | +11% |
| 320×320 16f 墙钟（3 轮） | 1.46–1.50 s（中位 1.47） | 1.28–1.29 s | **-13%**（12.5 fps vs 10.9 fps） |

引擎内部耗时不变（gen/dec 与基线一致），省下的全部是编码/探测的串行 CPU 开销；输出 raw 逐字节一致（mp4 在默认参数下与旧版同 hash，仅 x265 参数改变后 bitstream 略异、画面内容不变）。
