# RelayVSR for macOS — 快速 4× 视频超分引擎

RelayVSR 的 macOS 原生快速实现：在 Apple Silicon 上本地完成 **4× / 2× 视频超分**。引擎由 Rust 调度层与 Metal 4 TensorOps 内核组成，自包含、离线运行，附 SwiftUI 图形界面与完整命令行。

- 主交付：`dist/VSRStudio.dmg`（统一 App 名 **VSR Studio**，拖入“应用程序”即完成安装）
- 三种入口：图形 App、命令行单一二进制 `relayvsr-mac`、源码 `cargo run`
- 目标环境：Apple Silicon（M5 系列，Metal 4 TensorOps）+ macOS 26；实测环境为 M5 Pro 48 GB / macOS 26.4

## 亮点

- **快**：W8A8 生成器 + fp16 解码器，320×320×16 帧端到端约 3.1 s（约 2.7 s 纯引擎 + 抽帧/编码）；480×854×16 帧约 12 s。
- **省**：W8A8 int8-only 权重 4.6 GB；`n > 20000`（约 720p 以上）自动启用 KV int8 环，使 1080p 单帧（1920×1080 → 7680×4320）可在 48 GB 机器上完成。
- **2× 快速模式**：`--scale 2 --fast` 先把输入降到 1/2，再走 4× 引擎直出 2×，token 数降为 1/4，端到端约 −60% 至 −68%。
- **可控**：固定 seed 同机逐字节复现；支持 `--seed random`、App 内“随机 / 每次随机”。
- **原生 Apple 后处理**：从 `~/h3.c` 迁移的 VideoToolbox `HQ 4×` 超分与 `VTFrameRateConversion` 插帧；作为 VSR Studio 第三路线（调用内嵌 `hq4-mac`），独立 CLI 为 [`hq4-mac`](../hq4-rust/README.md)，`relayvsr-mac --native` 作为兼容入口转发给同目录 `hq4-mac`（不再重复实现）。
- **自包含**：RelayVSR 推理引擎为纯 Rust/Metal（原 C 参考引擎已于 2026-12-25 移除并归档至 `../snapshots/`）；仅原生后处理桥接编译一个小型 `native/vt_native.m`（弱链接 VideoToolbox，macOS 26+ 启用）；shader 与布局头文件已 vendor 到本 crate，`selftest.sh` 10/10 PASS。

## 快速开始

### 1. 安装

构建产物在 `dist/`：

| 格式 | 安装方式 | 适用场景 |
|---|---|---|
| `VSRStudio.dmg`（推荐） | 双击挂载，把 `VSR Studio` 拖入“应用程序” | 普通用户；卸载直接删除 app |
| `VSRStudio.pkg` | 双击安装，装到 `/Applications/VSRStudio.app`，并附带 `/usr/local/bin/{relayvsr,relayvsr-mac,seedvr2,hq4,hq4-mac}` | 需要终端直接调用各引擎 CLI |
| `VSRStudio.app` / `.app.zip` | 直接复制/解压到“应用程序” | 脚本分发、CI |

当前为 **ad-hoc 签名**（无 Developer ID、未公证）。从网络下载后被 Gatekeeper 拦截时：

```sh
# app 被拦截：右键 app 选“打开”，或
xattr -dr com.apple.quarantine /Applications/VSRStudio.app
# pkg 被拦截：右键“打开”，或
sudo installer -pkg VSRStudio.pkg -target /
```

### 2. 准备权重

权重不随 App / 仓库分发。三个引擎共用统一模型根目录 `~/VSRStudio/models`（`VSR_MODELS_DIR` 可覆盖）；RelayVSR 默认 `<根目录>/RelayVSR`（x4）与 `<根目录>/RelayVSR_x2`（x2），App 内可选择/打开根目录并一键下载，命令行用 `--weights` 指定或 `relayvsr-mac --download-weights [--scale 4|2]` 下载。默认下载 Comfy-Org/RelayVSR 官方 INT8 ConvRot（约 5.3 GB，源顺序 ModelScope → hf-mirror → Hugging Face，校验大小 + SHA-256），无需 BF16 和 `--make-w8`；其 ComfyUI/refvsr 键名（`self_attn.q`、`weight_scale`、`positive_conditioning`、`lq_proj_in`、`modulation` 等）由加载器自动映射。旧版 BF16 流程可用 `--download-legacy-bf16`（kopper/RelayVSR ~10 GB + 本地 W8A8，峰值约 15 GB，默认清理 bf16，`--download-keep-bf16` 保留）。

| 文件 | 大小 | 说明 |
|---|---|---|
| `generator_bf16.safetensors` | 9.3 GB | bf16 生成器权重；`--gen bf16` 必需，也是现场量化 W8A8 的源 |
| `generator_w8a8.safetensors` | 4.6 GB | int8-only W8A8 权重；`--gen w8a8` 优先加载，缺失时才从 bf16 现场量化 |
| `decoder_fp32.safetensors` | 122 MB | 解码器权重（加载时转 fp16） |
| `prompt_bf16.safetensors` | 4 MB | 文本条件权重 |
| `config.json` | 2 KB | 可选；仅上游 PyTorch 参考使用，引擎不读取 |

- **推荐组合**：四个 safetensors 全部放入默认目录。App 的就绪检查与模式一致：W8A8 模式要求 `generator_w8a8.safetensors` 或 `generator_bf16.safetensors` 任一存在，BF16 模式要求 `generator_bf16.safetensors`。
- **只保留 int8 权重**（约 5 GB）：`generator_w8a8.safetensors` + `prompt_bf16.safetensors` + `decoder_fp32.safetensors`，App（W8A8 模式）或 CLI `--gen w8a8` 均可直接运行。
- **导出现成 `generator_w8a8.safetensors`**（需要 `generator_bf16.safetensors`，覆盖写入约 4.6 GB，只需做一次）：

```sh
cd relayvsr-rust
../target/release/relayvsr-mac --make-w8 ~/VSRStudio/models/RelayVSR   # 导出后退出，不跑推理（可用 RVS_W8_OUTPUT 指定输出路径）
# 或在正常推理时顺带导出：
RVS_WRITE_W8=1 RVS_W8_OUTPUT="$HOME/VSRStudio/models/RelayVSR/generator_w8a8.safetensors" \
  ../target/release/relayvsr-mac ../test_frames /tmp/rvs_w8_export ~/VSRStudio/models/RelayVSR --gen w8a8 --limit 1
```

### 3. 使用 App

1. 顶部超分路线选择 **RelayVSR（4× / 2×）** / **SeedVR2（任意分辨率）** / **Apple HQ4（原生 4× + 插帧）**。
2. 把 `.mp4` / `.mov` 视频拖入窗口（SeedVR2 也支持图片），或点“选择视频…”。
3. RelayVSR 设置生成精度、缩放、快速 2×、window、seed、CRF；Apple HQ4 设置 HQ 4× 开关、插帧倍数（关/2×/3×/5×）与 CRF（默认 10）。
4. 点“开始超分”。RelayVSR 默认输出到 `~/Downloads/<原名>_x<缩放>_r.<原扩展名>`，Apple HQ4 输出到 `~/Downloads/<原名>_hq4x[_<N>x].mp4` 或 `_interp<N>x.mp4`。
4. 运行日志实时显示在“日志”区域；底部的“命令形式”同步生成当前参数对应的完整 CLI 命令，可一键复制。

| 参数 | 默认 | 说明 |
|---|---|---|
| 生成精度 | `W8A8（快）` | `W8A8` 更快、显存更低；`BF16（高保真）` 对齐参考数值，需 `generator_bf16.safetensors` |
| 缩放 | `4×` | `4×` 或 `2×` |
| 快速 2× | 关 | 仅 `2×` 有效；输入降采样 2× 后走 4× 引擎直出 2×，约快 3 倍，高频细节减少（画质约 31 dB PSNR vs 正常 2×） |
| window | `16` | 流式关键帧间隔（每 `window−1` 帧一个关键帧），最小 2；调小增加关键帧与耗时，调大降低关键帧间细节 |
| seed | `42` | 决定生成器关键帧初始噪声；固定值同机逐字节复现。“随机”即时取新值；勾选“每次随机”则每次运行自动换新值并记录到日志/命令中 |
| CRF | `18` | 输出 HEVC 编码质量（libx265，`-crf`，值越小画质越高、体积越大） |

### 4. 命令行

单一 Rust 二进制 `relayvsr-mac` 同时支持视频与帧目录输入，视频抽帧、HEVC 编码、音频 remux 均由二进制内部调用 ffmpeg/ffprobe 完成（无需 shell 包装脚本）。`ffmpeg` / `ffprobe` 及其 dylib 以重定位归档形式内嵌在二进制中，首次运行自动解压到 `~/Library/Caches/VSRStudio/ffmpeg-<hash>/`，不依赖 Homebrew。

```sh
# A. App 内嵌二进制（安装 App 后即可用；pkg 安装后也可直接用 /usr/local/bin/relayvsr 或 relayvsr-mac）
/Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac \
  input.mp4 output.mp4 --weights ~/VSRStudio/models/RelayVSR \
  --gen w8a8 --scale 4 --window 16 --seed 42 --crf 18

# B. 仓库构建二进制（默认权重目录为 ~/VSRStudio/models/RelayVSR，x2 为 RelayVSR_x2）
../target/release/relayvsr-mac input.mp4 output.mp4 --gen w8a8 --scale 4 --window 16 --seed random

# C. 源码直接运行（帧目录模式）
cd relayvsr-rust
cargo run --release -p relayvsr-mac -- ../test_frames /tmp/out ~/VSRStudio/models/RelayVSR \
  --gen w8a8 --window 16 --seed 42
```

视频模式选项：

| 选项 | 取值 | 默认 | 说明 |
|---|---|---|---|
| `--gen` | `w8a8` / `bf16` | `w8a8` | 生成器精度 |
| `--scale` | `4` / `2` | `4` | 输出相对输入的倍数 |
| `--fast` | 开关 | 关 | 仅 `--scale 2` 生效：输入降采样 2× 后由 4× 引擎直出 2× |
| `--window` | 整数 ≥ 2 | `16` | 关键帧间隔 |
| `--quality` | `high` / `balanced` | `high` | `high` 保持 bit-exact 默认路径（window 16）；`balanced` 为非 bit-exact 档，未显式给 `--window` 时用 window 24（480p 24f 实测 17.6s→13.3s，约 -25%，相对 high PSNR 约 40.3 dB） |
| `--crf` | 0–51 | `18` | x265 质量参数 |
| `--seed` | 整数 / `random` | `42` | `random`（或 `rand`/`auto`）取 1…999999999 并打印实际 seed |
| `--noise` | 文件.f32 | 未设 | 指定关键帧噪声流（float32 裸文件），用于逐像素复现/调试 |
| `--weights` | 目录 | `$VSR_MODELS_DIR/RelayVSR`（默认 `~/VSRStudio/models/RelayVSR`），兼容旧 `./weights` 与 `~/Downloads/RelayVSR/weights` | 权重目录 |
| `--download-weights` | 开关 | — | 默认从 Comfy-Org/RelayVSR 下载 INT8 ConvRot（ModelScope → hf-mirror → HF，按 `--scale` 选 x4/x2，约 5.3 GB）并校验精确大小 + SHA-256 后退出；下载前检查磁盘空间 |
| `--download-legacy-bf16` | 开关 | 关 | 与 `--download-weights` 同用：改用旧版 kopper/RelayVSR BF16（~10 GB）+ 本地 W8A8 转换（峰值约 15 GB）；`--download-no-w8` 跳过 W8 转换 |
| `--download-keep-bf16` | 开关 | 关 | legacy 模式与 `--download-weights` 同用：W8A8 就绪后保留 `generator_bf16.safetensors`（默认删除） |
| `--shader` | 路径 | 构建/打包时生成版 | 覆盖 MSL shader（等价 `RVS_SHADER`） |
| `--png-io` | 开关 | 关 | 回退为逐帧 PNG 中转（默认引擎输出 raw RGB24，直接送 ffmpeg 编码） |
| `--keep` | 开关 | 关 | 保留抽帧/中间文件目录并打印路径 |

- 省略输出路径时，视频模式写到输入同目录的 `<原名>_x<缩放>_r.<扩展名>`。
- 帧目录模式固定输出 ×4 PNG（`outDir/<同文件名>.png`），不处理 `--scale` / `--fast` / 音频 / CRF；需要 2× 或视频封装请用视频模式。
- 引擎原生参数另有 `--limit N`（只取前 N 帧）与 `--shader path`；`--noise` 同样可用。
- `relayvsr-mac` 默认使用内嵌的 `ffmpeg` / `ffprobe`（首启解压到 `~/Library/Caches/VSRStudio/ffmpeg-<hash>/`）；仍可用 `FFMPEG` / `FFPROBE`（或 `SV_FFMPEG` / `SV_FFPROBE`）覆盖为系统路径。

原生 Apple 后处理（从 `~/h3.c` 迁移，纯流式 raw RGB24，不需要 RelayVSR 权重；独立 CLI 为 `hq4-mac`，`relayvsr-mac --native` 为兼容入口，解析参数后转发给同目录 `hq4-mac`）：

| 选项 | 取值 | 默认 | 说明 |
|---|---|---|---|
| `--native` | 开关 | 关 | 转发到 `hq4-mac` 走 Apple VideoToolbox 原生管线；需同时指定 `--hq4` 和/或 `--interp` |
| `--hq4` | 开关 | 关 | `VTFrameProcessor` HQ 4× 超分（`VTSuperResolutionScalerConfiguration`，image 输入模式）；输出固定为输入 4×，输入每边 16–1920；需要 macOS 26+ 且 Apple ML 模型已下载 |
| `--interp N` | 2–16 | 关 | `VTFrameRateConversionConfiguration` 插帧；在每对相邻帧间插入 `N−1` 个均匀相位，输出 `N` 倍帧率、`N·(M−1)+1` 帧；需要 macOS 15.4+ |
| `--crf` | 0–51 | `18`（原生建议 `10`） | 原生输出 HEVC 编码 CRF |

```sh
# HQ 4× 超分（可用 --limit 2 快速验证）
./target/release/relayvsr-mac in.mp4 out_hq4x.mp4 --native --hq4 --crf 10

# 仅插帧（2× / 3× / 5× 等）
./target/release/relayvsr-mac in.mp4 out_2x_fps.mp4 --native --interp 2

# HQ 4× + 2× 插帧
./target/release/relayvsr-mac in.mp4 out_hq4_interp2.mp4 --native --hq4 --interp 2 --crf 10
```

- 原生模式省略输出路径时由 `hq4-mac` 命名（`<原名>_hq4x[_<N>x].mp4` 或 `<原名>_interp<N>x.mp4`）。
- 原生管线先按帧 `HQ 4×`（若开启），再对输出尺寸做 `VTFrameRateConversion` 插帧，最后与输入音频 remux 后 HEVC 编码；音频处理与 RelayVSR 视频模式一致。

## 性能参考

实测环境：Apple M5 Pro（48 GB 统一内存）/ macOS 26.4；W8A8、window 16、seed 42，端到端含抽帧与 HEVC 编码。本机负载波动较大（load 可达 6–30），以下为量级参考，精确测速请交替多次取中位数。

| 场景 | 输入 → 输出 | 耗时 |
|---|---|---|
| 4×，320×320 × 16 帧 | 320×320 → 1280×1280 | ≈ 3.1 s |
| 4×，480×854 × 16 帧 | 480×854 → 1920×3416 | ≈ 12 s |
| 2× 快速，480×854 × 24 帧 | 480×854 → 960×1708 | ≈ 11.6 s（正常 2× 约 37 s） |
| 4×，1920×1080 × 1 帧 | 1920×1080 → 7680×4320 | ≈ 31 s（gen 19.1 + cond 2.1 + dec 1.9） |

- **最新内核批（2026-12-18，逐位一致）**：320p 16 帧纯引擎 gen 1.18→1.05 s（−11%）、dec 1.25→1.13 s（−10%），详见 [OPTIMIZATION.md §6.13](OPTIMIZATION.md)。
- **`--fast` 的取舍**：token 数降为 1/4，端到端 −60% 至 −68%（320×320→640×640 × 16 帧：5.65 s → 2.27 s）；相对正常 2× 约 31.1–31.5 dB PSNR，高频细节约减少 26%，结构/色彩基本不变。
- **1080p**：生成器 KV 环内存随分辨率平方增长；`n > 20000` 自动启用 int8 KV（1080p 环内存 48 GB → 24 GB），48 GB 机器实测单帧通过。`RVS_KV_I8=0` 关闭后在 1080p 会 OOM。
- **W8A8 vs BF16**：W8A8 权重 4.6 GB，BF16 需 9.3 GB 源文件且计算更慢；要求最高保真或对齐参考数值时选 `bf16`。
- **权重加载**：`generator_w8a8.safetensors` 就绪时热缓存下 < 1 s 完成；只有 bf16 文件时需现场量化（约 5–16 s，取决于磁盘/CPU 负载，每次进程启动重复）。

## 画质与验证

`selftest.sh` 为 10/10 PASS，覆盖：构建与 vendored 资源、CLI 边界、W8A8 16 帧与 bf16 单帧固定噪声 raw SHA256 golden、视频端到端 smoke。golden 位于 `tests/golden.sha256`（同机同版本逐字节比对；不同 GPU 后端可能有 1 LSB 差异）。

与独立 PyTorch 参考（`../ref/relayvsr_ref.py`，同一噪声）的生成器 PSNR（历史 C 参考引擎实测，Rust 与其输出逐位一致）：

| 场景 | bf16 vs 参考 | W8A8 vs 参考 |
|---|---|---|
| 320×320 单帧 | 55.79 dB | 47.28 dB |
| 320×320 4 帧流式（window 4） | 43.9–45.2 dB | 43.3–44.2 dB |
| 160×160 8 帧多区间（window 3） | 37.2–44.0 dB | 34.1–35.5 dB |

- W8A8 相对 bf16：320×320 单帧 47.30 dB；480×854 49.97 dB。
- 生成器 KV int8 相对非量化路径：480×854 × 24 帧（强制开启 `RVS_KV_I8=1`）实测 52.7 dB；1080p 自动开启的是同一机制。
- 与历史 C 参考引擎交叉验证（C 版本已于 2026-12-25 移除并归档）：320×320 1/16 帧 W8A8、320×320 单帧 bf16、480×854 × 16 帧、320×320 视频输出，逐像素 max diff = 0。

## 环境变量

| 变量 | 说明 |
|---|---|
| `RELAYVSR_WEIGHTS` | 覆盖 RelayVSR 权重目录（默认 `$VSR_MODELS_DIR/RelayVSR`） |
| `VSR_MODELS_DIR` | 三个引擎统一模型根目录（默认 `~/VSRStudio/models`） |
| `FFMPEG` / `FFPROBE` | 覆盖内嵌 ffmpeg / ffprobe 路径（默认使用内嵌版本） |
| `RVS_SHADER` / `--shader` | 覆盖 MSL shader 路径；默认使用构建/打包时生成并编译进二进制的路径 |
| `RVS_RAW_OUT` | 帧目录模式显式指定单一 RGB24 裸流输出（视频模式内部自动管理） |
| `RVS_KV_I8` | `0` 关闭、`1` 强制开启、未设时 `n > 20000` 自动开启生成器 KV int8 环 |
| `RVS_OUT_RING` | 显式指定解码输出环深度（1–4 有效，越界忽略）；未设时按单帧字节数在约 800 MB 预算内自动取值（下限 2、上限 4）。设为 1 时由调度侧等待槽位空闲后复用，仍保证逐位一致 |
| `RVS_W8_FILE` / `RVS_WRITE_W8` / `RVS_W8_OUTPUT` | 指定 int8 权重文件 / 强制导出 int8-only 权重 / 导出路径 |
| `RVS_GEN_CROSS=tc` | 实验性：生成器 cross-attention 融合 TensorOps 路径（480p 约 −2%、320p 约 −1.7%，收益接近噪声；最终 RGB PSNR 相对默认路径为 51.9 dB（480p），latent z 口径 32.08 dB） |
| `RVS_GEN_ATTN=dense` | 关闭生成器 TC128 局部注意力（回退） |
| `RVS_ATTN=lane2\|direct` | 解码器走 SIMT 注意力回退（仅调试，明显更慢） |
| `RVS_PROF` | 打印生成器/解码器细分耗时（`[genprof]` / `[prof]`）及初始化各段耗时（诊断用，内部会分段 submit） |
| `RVS_PROF_KERNELS` | 设为 `1` 时每次 dispatch 单独 commit+wait 计时，进程退出时打印 `[kprof]` 逐内核耗时表（沿用原 C 引擎表格式） |
| `RVS_DUMP` | 设为文件前缀（如 `/tmp/gen_`）时导出关键生成器中间张量到 `<前缀><名字>.bin`（bf16 转 f32） |
| `RVS_DEC_DUMP` | 设为文件前缀时导出解码器中间张量到 `<前缀><名字>.bin`（f16 转 f32，`dec_out` 保留原始 f32） |

## 排错

- **“权重缺失” / 启动即报找不到 safetensors**：确认权重位于 `~/VSRStudio/models/RelayVSR/`（x4）或 `RelayVSR_x2/`（x2），可在 App 中点击“下载 RelayVSR INT8”，或运行 `relayvsr-mac --download-weights [--scale 2]`；也可用 `--weights` 指定旧目录。INT8 模式需要 `generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors` 与 `decoder_fp32.safetensors`（也兼容旧 `generator_w8a8.safetensors`）；BF16 模式仍需 `generator_bf16.safetensors`，可用 `--download-legacy-bf16 --download-keep-bf16` 下载保留。
- **`binary missing` 或 `shader missing`**：App 内嵌 `relayvsr-mac` 只能从 `.app/Contents/MacOS/` 内运行（或复制整个 app）；仓库构建需先 `cargo build --release -p relayvsr-mac`。shader 默认内嵌，只有显式 `--shader` / `RVS_SHADER` 才读外部文件。
- **ffmpeg 抽帧/编码失败**：内嵌 ffmpeg/ffprobe 会自动解压到 `~/Library/Caches/VSRStudio/ffmpeg-<hash>/`；如缓存目录不可写，可设置 `VSR_FFMPEG_CACHE_DIR=...`，或用 `FFMPEG=... FFPROBE=...` 指定系统工具。
- **被系统拦截**：见“安装”一节的 Gatekeeper 处理；当前包为 ad-hoc 签名，首次只能右键打开或去 quarantine。
- **1080p 报显存不足**：确认未设置 `RVS_KV_I8=0`；1080p 依赖自动 KV int8，48 GB 统一内存实测通过。
- **想换一次结果 / 复现结果**：换 seed 只改变生成器初始噪声（画质等价、细节略有差异）；同一机器、同一版本、同一 seed 与参数可逐字节复现。
- **耗时波动大**：本机常被其他任务抢占（load 可达 6–30），同一配置请交替多次测量再下结论。

## 构建与开发

```sh
cd relayvsr-rust
cargo build --release       # 在 workspace 中生成 ../target/release/relayvsr-mac
./selftest.sh               # 10 PASS, 0 FAIL
./app/build_app.sh          # 产出 dist/RelayVSR.{app,dmg,pkg,app.zip}
```

要求：Rust ≥ 1.85（实测 1.96，edition 2024）、Xcode 26 工具链（bindgen 需要 libclang）、macOS 26 + Apple Silicon（M5 系列，Metal 4 TensorOps）。App 的 `Info.plist` 声明最低系统 13.0 仅为打包兼容；引擎依赖 Metal 4 TensorOps，实际以 macOS 26 + 支持该特性的芯片为准。

- 自包含：`shaders/rvs_kernels.metal` 与 `include/*.h` 均在本 crate 内；`include/*.h` 仅供 `bindgen` 提取结构体布局与 `RVS_*` 常量（不生成 C 函数绑定、不编译或链接任何 C 文件），`build.rs` + `kernel_gen.rs` 用 Rust 生成 12 个逐元素 kernel 并替换进 shader，TensorOps 核（GEMM / attention）保持 MSL，生成的 shader 随 app 打包。
- 运行时零 C 依赖：Metal host、buffer、pipeline、权重加载、帧加载（多线程）、流式调度与输出全部由 Rust 实现。
- 流式语义：默认每 `window−1` 帧生成一个关键帧，首尾参考 latent 解码区间内帧；解码输出环与后台编码重叠，GPU 不等编码。
- 解码器注意力：固定 `rvs_dec_tc128_attn_v2_f16`（8×8 query tile、两个 GQA head 打包 M=128、窗口 bbox 裁剪、`v_t` token-major 直读）。

## 已知限制

- 仅 arm64（Apple Silicon，M5 系列实测）；未提供 Intel 或 Universal 版本。
- App 仅日志输出与状态提示，无进度条、暂停或取消按钮；长视频请用 CLI 便于观察日志。
- App 不内置权重；无 Developer ID 签名与公证。
- 1080p 仅实测单帧；更长的 1080p 序列耗时与内存随帧数增加，未做批量基准。
- 帧目录模式固定 ×4，不处理 `--scale` / `--fast` / 音频 / CRF。
- 视频模式使用二进制内嵌的 `ffmpeg` / `ffprobe`（无需系统安装）；帧目录模式不涉及视频编解码。

## 文件与相关文档

| 路径 | 说明 |
|---|---|
| `src/main.rs` | CLI、帧加载、流式驱动、输出 |
| `src/generator.rs` / `gen_model.rs` | 生成器调度与权重加载（W8A8 / bf16、KV int8） |
| `src/decoder.rs` / `dec_model.rs` | 解码器调度、输出环与权重加载 |
| `src/metal.rs` / `ops.rs` | Metal 宿主、pipeline 缓存、kernel 派发与算子 |
| `src/image.rs` / `util.rs` | PNG 读写、safetensors 与工具函数 |
| `shaders/rvs_kernels.metal`、`include/*.h` | vendored MSL 内核与结构体/常量布局头（仅用于 bindgen） |
| `OPTIMIZATION.md` | 内核优化历史记录（含 C 参考引擎时期，C 源码归档于 `../snapshots/relayvsr-c-final-20261225.tar.gz`） |
| `build.rs` / `kernel_gen.rs` | shader 生成与绑定生成 |
| `app/VSRStudioApp.swift` / `app/build_app.sh` | VSR Studio SwiftUI 壳（3 条超分路线）、打包脚本（内嵌 `relayvsr-mac` / `seedvr2-mac` / `hq4-mac`） |
| `dist/VSRStudio.dmg` / `VSRStudio.pkg` / `VSRStudio.app.zip` | 构建产物（dmg 推荐，pkg 带 `/usr/local/bin/{relayvsr,seedvr2,hq4}` 等命令） |
| `tests/golden.sha256`、`selftest.sh` | 固定噪声 raw golden 与自检 |

- 内核优化历史记录：[OPTIMIZATION.md](OPTIMIZATION.md)
- 独立 PyTorch 参考实现：`../ref/relayvsr_ref.py`
