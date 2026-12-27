# relayvsr-rust — RelayVSR Rust 调度引擎

用 Rust 2024 实现的 RelayVSR 推理调度层，Metal TensorOps 计算核心通过 FFI 复用 `relayvsr-c` 的模型与 kernel 底座。

## 架构

- **Rust 负责调度**：帧加载（多线程）、噪声 RNG、关键帧/窗口流式驱动、输出（PNG 或 raw RGB24）、计时。
- **C 底座负责 Metal/模型**：`src/ffi.rs` 通过 bindgen（build.rs）绑定 `../relayvsr-c/src/rvs_rust_abi.h` 的稳定 facade，复用生成器/解码器权重加载与 GPU 状态。
- **Kernel 生成**：`build.rs` + `kernel_gen.rs` 把 elementwise kernel（silu/gelu/add/cast/copy 等）替换为 Rust 生成的 MSL，TensorOps kernel（GEMM/attention）仍用 C 端 MSL。生成物在 `target/.../out/rvs_kernels_rust.metal`。
- **Decoder attention**：直接 dispatch `rvs_dec_tc128_attn_v2_f16`（v2，与 C 版本默认一致），不使用 v1 回退。
- **KV i8**：`n > 20000`（约 720p 以上）时默认自动开启 K ring int8 压缩，因此**能跑通 1080p**（C 版本默认 OOM）。

## 构建

```sh
cd /Users/qitmac001806/relayvsr/relayvsr-rust
cargo build --release
```

要求：Rust ≥ 1.85（实测 1.96）、macOS 26+ / M5 系列（Metal 4 TensorOps）、Xcode 工具链（bindgen 需要 libclang）。

## 使用

帧目录模式（CLI 直接调用）：

```sh
./target/release/relayvsr-rust <lrFramesDir> <outDir> <weightsDir> \
    [--gen w8a8|bf16] [--window 16] [--limit N] [--seed 42] [--noise f32] [--shader path]
```

视频模式（推荐，脚本封装 ffmpeg 抽帧/编码）：

```sh
/Users/qitmac001806/relayvsr/bin/relayvsr-rust in.mp4 out.mp4 \
    [--gen w8a8|bf16] [--window 16] [--crf 18] [--scale 4|2] [--fast] [--png-io] [--keep] [--weights dir]
```

- 输出侧默认 rawvideo（引擎写单一 RGB24 裸流，ffmpeg 直接编码）；`--png-io` 回退逐帧 PNG。
- `--fast`（仅 `--scale 2`）：输入先降 2× 再走 4× 引擎，速度约 2.5–3×，画质相对正常 scale2 约 31.5 dB。
- 未指定输出路径时默认 `<stem>_x<scale>_r.<ext>`（C 版本为 `_c`）。

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `RVS_SHADER` / `--shader` | 显式指定 MSL shader | build.rs 生成的 `RVS_COMPILED_SHADER` |
| `RVS_RAW_OUT` | 帧目录模式写单一 RGB24 裸流（视频脚本自动设置） | 未设（逐帧 PNG） |
| `RVS_KV_I8` | `1`/`0` 或 auto：`n>20000` 自动开启 | auto |
| `RVS_MATH` | `fast` 会破坏画质（与 C 版同），勿用 | safe |
| `RVS_PROF` | 打印各阶段计时 | 未设 |
| `RVS_GEN_ATTN=dense` | 关闭生成器 TC128 局部注意力（回退） | 未设 |
| `RVS_COMPILED_SHADER` | 编译期由 build.rs 写入，供诊断 | 自动生成 |

Rust 版本**没有** `RVS_ATTN_V2` 开关（始终 v2）、没有零拷贝权重路径（始终显式拷贝，避免 C 版本曾出现的全黑 bug）。

## 验证与数值等价

```sh
./selftest.sh
```

自检覆盖：clean build、CLI 边界、W8A8 16 帧固定 noise 与 C 引擎逐字节对照、bf16 1 帧对照、视频脚本 smoke。实测 **8/8 通过**。

已验证与 C 版本逐像素 **max diff = 0**（bit-identical）：320×320 1/16 帧 W8A8、320×320 bf16、480×854 16 帧、320×320 视频 HEVC 输出。速度在 320 档与 C 版本持平；480×854 16 帧约 17s（引擎）。

## 1080p 能力

Rust 版本可跑通 1920×1080 → 7680×4320（1 帧约 28s，输出正常非黑），得益于 KV i8 默认自动开启。C 版本同场景 OOM。

## 已知限制

- 帧目录 CLI 无 `--scale`/`--fast`/音频 remux；这些只在视频脚本中提供。
- 无独立 Rust 单测二进制；数值正确性通过 `selftest.sh` 的 C/Rust 对照保证。
- 本机负载波动大（load 6–30），耗时测量需多次交替取中位数。

## 文件

| 文件 | 说明 |
|---|---|
| `src/main.rs` | CLI、帧加载、流式驱动、输出 |
| `src/generator.rs` / `gen_model.rs` | 生成器调度与权重加载 |
| `src/decoder.rs` / `dec_model.rs` | 解码器调度（v2 attention）与权重加载 |
| `src/metal.rs` / `ops.rs` | Metal 封装、kernel 派发、算子 |
| `src/ffi.rs` | bindgen 绑定（C ABI facade） |
| `src/image.rs` / `util.rs` | PNG 读写、safetensors/工具函数 |
| `build.rs` / `kernel_gen.rs` | shader 生成与 bindgen |
| `selftest.sh` | 交付自检 |

C 引擎文档见 `../relayvsr-c/README.md`；优化记录见 `../relayvsr-c/OPTIMIZATION.md`。
