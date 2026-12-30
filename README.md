# VSR Studio for macOS — RelayVSR + SeedVR2 + Apple 原生 HQ4 三路线超分工作台

本仓库以同一个 Cargo workspace 集成两套 Apple Silicon 原生 Rust + Metal 超分引擎，以及 Apple VideoToolbox 原生 HQ4 / 插帧后处理，统一在 `target/release/` 下构建：

| 引擎 | 能力 | 特点 |
|---|---|---|
| **RelayVSR**（`relayvsr-rust/`） | 4× / 2× 固定倍率视频超分 | Wan2.2-TI2V-5B 一步式 DiT（W8A8）+ FlashVSR 变体 S 解码器（fp16）；320×320×16f ≈ 3.1 s，480×854×16f ≈ 12 s；带 SwiftUI App / DMG / PKG 交付 |
| **SeedVR2**（`seedvr2-rust/`） | 任意分辨率视频 / 图像恢复与超分（1× / 2× / 最短边 / 自适应尺寸） | SeedVR2 DiT（W8） + 3D causal VAE（编码 fp16 / 解码 W8A8）；5→4 帧因果切片、1024 空间 tiling、逐帧 GroupNorm；1× 480×864×24f ≈ 17 s，2× ≈ 75 s |
| **Apple 原生 HQ4 / 插帧**（`hq4-rust/`，独立 CLI `hq4-mac` + VSR Studio 内 UI 路线） | 原生 HQ 4× 超分 + 帧率转换插帧（2× / 3× / 5× 等） | 由 `~/h3.c` 迁移的 `VTFrameProcessor` HQ 4× 与 `VTFrameRateConversion` 插帧；无需模型权重，输入每边 ≤1920；HQ4 需要 macOS 26+ 且已下载 Apple ML 模型，插帧需要 macOS 15.4+ |

两套神经引擎均为 Rust 调度 + Metal 4 TensorOps 内核，离线运行，不依赖 Python 运行时。三个 CLI/App 均已内嵌 `ffmpeg` / `ffprobe`（含所需 dylib，首次运行解压到 `~/Library/Caches/VSRStudio/`），无需系统安装 ffmpeg。

## 构建

环境要求：Apple Silicon（M5 系列，Metal 4 TensorOps）、macOS 26；实测环境为 M5 Pro 48 GB / macOS 26.4。需要 Rust stable、Xcode 命令行工具（clang / bindgen）。

```sh
cd macvsr
cargo build --release          # 同时生成 target/release/relayvsr-mac、seedvr2-mac 与 hq4-mac
# 也可以只构建单个引擎
cargo build --release -p relayvsr-mac
cargo build --release -p seedvr2-mac
cargo build --release -p hq4-mac
```

> 本机为离线 crates 缓存环境，可使用 `cargo build --release --offline`。`vendor/` 下仅包含上游 `serde`/`serde_derive` 的占位 patch，用于满足 `serde_json` 的 `cfg(any())` 目标依赖解析，macOS 构建不会编译它们。

## 统一入口

```sh
# 列出入口
./bin/vsr help

# RelayVSR：4× / 2× 视频或帧目录
./bin/vsr relay input.mp4 output.mp4 --gen w8a8 --window 16 --weights ./weights
./bin/vsr relay input.mp4 output_2x.mp4 --gen w8a8 --scale 2

# SeedVR2：任意分辨率 / 1× / 2× 图像或视频
./bin/vsr seedvr2 --video-path input.mp4 -o out.mp4 --profile
./bin/vsr seedvr2 --video-path input.mp4 -r 2x -o out_2x.mp4 --profile
./bin/vsr seedvr2 --image-path input.png -o out.png

# Apple 原生 HQ4 / 插帧：独立 CLI（不需要权重）
./bin/hq4 input.mp4 out_hq4_interp2.mp4 --hq4 --interp 2 --crf 10
./target/release/hq4-mac input.mp4 out_hq4x.mp4 --crf 10
./target/release/hq4-mac input.mp4 out_2x.mp4 --no-hq4 --interp 2
```

也可以直接调用 `./bin/seedvr2 ...`、`./bin/hq4 ...`，或直接运行 `target/release/relayvsr-mac` / `target/release/seedvr2-mac` / `target/release/hq4-mac`。三个二进制都是完整的单一 Rust CLI，视频抽帧/编码/音频 remux 由二进制内部完成。

## 权重

统一模型根目录：**`~/VSRStudio/models`**（环境变量 `VSR_MODELS_DIR` 可覆盖），三个引擎共用：
```text
~/VSRStudio/models/
  RelayVSR/                              # x4 真实权重目录
    generator_x4_convrot.safetensors
    decoder_fp32.safetensors
    prompt_bf16.safetensors              # 可选；与 x2 目录硬链接共享
    config.json
  RelayVSR_x2/                           # x2 真实权重目录
    generator_x2_convrot.safetensors
    decoder_fp32.safetensors
    prompt_bf16.safetensors              # 硬链接，与 x4 同一 inode
    config.json
  SeedVR2/
    seedvr2-3b-8bit/                     # SeedVR2 真实模型目录
      transformer/{0,1}.safetensors, model.safetensors.index.json
      vae/0.safetensors, model.safetensors.index.json
```
- 物理权重全部集中在该目录下，目录内及旧路径均不再使用软链接；旧位置 `~/vsr/weights`、`~/models/seedvr2-3b-8bit` 的兼容链接已移除。若用户自行在旧目录放置文件，代码仍保留回退兼容。
- **RelayVSR**：默认 `<根目录>/RelayVSR`（x4，或 `--weights` / `RELAYVSR_WEIGHTS`）与 `<根目录>/RelayVSR_x2`（`--scale 2` 真 2×），需要 `generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors`（Comfy-Org INT8 ConvRot 预旋转，约 4.81 GiB，默认自动开启 ConvRot；也兼容旧的 `generator_w8a8.safetensors`）或 `generator_bf16.safetensors`（9.3 GB）、`decoder_fp32.safetensors`；Comfy-Org INT8 生成器自带 `positive_conditioning`，无需单独 `prompt_bf16.safetensors`（旧目录有则优先使用）。命令行下载：`relayvsr-mac --download-weights --weights <根目录>/RelayVSR`（默认从 Comfy-Org/RelayVSR 下载官方 INT8 ConvRot，源顺序 ModelScope → hf-mirror → Hugging Face，单规格约 5.3 GB，校验精确大小 + SHA-256；`--scale 2` 下载 x2 到 `<根目录>/RelayVSR_x2`）；需要 BF16 时用 `--download-legacy-bf16`（kopper/RelayVSR ~10 GB + 本地 W8A8，峰值约 15 GB，默认清理 bf16，可加 `--download-keep-bf16`）。旧版路径仍然兼容回退。
- **SeedVR2**：默认 `<根目录>/SeedVR2/seedvr2-3b-8bit`，可通过 `--model/-m` 指定模型目录、别名（`seedvr2-3b` / `seedvr2-7b` / `seedvr2-7b-sharp`）或 Hugging Face 仓库；支持 `--quantize 3|4|5|6|8`。命令行下载：`seedvr2-mac --download-model --model AbstractFramework/seedvr2-3b-8bit`。

## RelayVSR 使用与性能

**App**：统一命名为 **VSR Studio**（`VSRStudio.app`），顶部切换 3 种超分路线；模型区域提供统一的“模型根目录”选择/打开，以及按路线一键下载：
- **RelayVSR**：拖入 `.mp4` / `.mov`，选择 W8A8 / BF16、4× / 2×、快速 2×、质量档（高保真 bit-exact / 均衡 window 24，480p 24f 实测约 -25% 耗时、相对高保真 PSNR 约 40 dB）、window、seed、CRF，点“开始超分”。默认输出到 `~/Downloads/<原名>_x<缩放>_r.<原扩展名>`。
- **SeedVR2**：拖入视频或图片，量化、分辨率（1× / 2× / 自动 / 自定义，如 `1080`、`3.5x`）、颜色校正、VAE tiling、低内存、自动/手动时序 chunk/overlap、seed。视频默认启用自动 chunk 与 `--auto-shrink-tile`，按内存预算自动缩小 VAE tile，避免 480p 24f 等场景超出安全内存档。默认输出到 `~/Downloads/<原名>_seedvr2_<分辨率>.<原扩展名>`。
- 模型目录：统一根目录默认 `~/VSRStudio/models`，可点“选择…”更换并“打开”查看；RelayVSR 与 SeedVR2 路线分别提供 **下载 RelayVSR INT8（x4/x2 约 5.3 GB）**、**下载 SeedVR2 8-bit（约 4.4 GB）** 按钮；下载/推理日志实时流式显示、解析进度，运行中可点“取消”。下载前会校验磁盘空间，完成后校验文件大小/SHA-256；HQ4 由 Apple 系统管理，无需下载。
- **Apple HQ4**：拖入视频，选择 HQ 4× 超分开关、插帧倍数（关 / 2× / 3× / 5×）与 CRF（默认 10）；无需权重。默认输出到 `~/Downloads/<原名>_hq4x[_<N>x].mp4` 或 `_interp<N>x.mp4`。

界面顶部以三张卡片切换超分路线，常用参数、下载状态与“高级设置”折叠区分开；底部“复制命令”按钮可一键复制当前参数对应的完整命令，运行日志可折叠查看。App 内同时内嵌 `relayvsr-mac`、`seedvr2-mac` 与 `hq4-mac` 三个完整 CLI 引擎（无额外 shell 包装层）。

```sh
# App 内嵌二进制（pkg 安装后也可直接用 relayvsr / relayvsr-mac）
/Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac \
  input.mp4 output.mp4 --weights ~/VSRStudio/models/RelayVSR \
  --gen w8a8 --scale 4 --window 16 --seed random --crf 18

# 仓库构建二进制（默认权重 ./weights）
./target/release/relayvsr-mac input.mp4 output.mp4 --gen w8a8 --scale 2 --fast --seed 42

# Apple 原生 HQ4 / 插帧（独立 CLI，不需要权重）
./target/release/hq4-mac input.mp4 out_hq4x.mp4 --crf 10
./target/release/hq4-mac input.mp4 out_hq4_interp2.mp4 --hq4 --interp 2 --crf 10

# 源码帧目录模式
cargo run --release -p relayvsr-mac -- test_frames /tmp/out weights --gen w8a8 --window 16
```

### 构建与产物

```sh
cd relayvsr-rust && ./app/build_app.sh
# 产物：relayvsr-rust/dist/VSRStudio.app / VSRStudio.dmg / VSRStudio.pkg / VSRStudio.app.zip
```

- `VSRStudio.dmg`：拖入 `/Applications` 安装。
- `VSRStudio.pkg`：安装 `/Applications/VSRStudio.app`，并安装 `/usr/local/bin/{relayvsr,relayvsr-mac,seedvr2,hq4,hq4-mac}`。
- App 内同时内嵌 `relayvsr-mac`、`seedvr2-mac`、`hq4-mac`，三个 App 内二进制共享一份 `Contents/Resources/ffmpeg`（约 38 MB），不再各自内嵌 16 MB 归档；单独构建的 `target/release/*` CLI 仍默认内嵌 ffmpeg，保持单文件可用。HQ4 也有独立 CLI [hq4-rust/README.md](hq4-rust/README.md)。
- App 图标为 `AppIcon.icns`；打包脚本支持 `SIGN_IDENTITY` + `NOTARY_PROFILE` 环境变量启用 Developer ID 签名与 Apple 公证/装订，未设置时保持 ad-hoc 签名。

打包 App：

```sh
cd relayvsr-rust && ./app/build_app.sh
# 产物：relayvsr-rust/dist/VSRStudio.app / VSRStudio.dmg / VSRStudio.pkg / VSRStudio.app.zip
```

常用选项：`--gen w8a8|bf16`、`--scale 4|2`、`--fast`（仅 2×）、`--quality high|balanced`（均衡档 window 24）、`--window N`、`--seed S|random`、`--crf N`、`--weights dir`、`--png-io`、`--keep`；下载：`--download-weights`（默认 INT8）、`--scale 4|2`、`--download-legacy-bf16`、`--download-no-w8`、`--download-keep-bf16`；原生模式：`--native`、`--hq4`、`--interp N`（兼容入口，转发给 `hq4-mac`）。完整说明见 [relayvsr-rust/README.md](relayvsr-rust/README.md)。

W8A8、window 16、seed 42，端到端含抽帧与 HEVC 编码：

| 场景 | 输入 → 输出 | 耗时 |
|---|---|---|
| 4×，320×320 × 16 帧 | 1280×1280 | ≈ 3.1 s |
| 4×，480×854 × 16 帧 | 1920×3416 | ≈ 12 s |
| 2× 快速，480×854 × 24 帧 | 960×1708 | ≈ 11.6 s（正常 2× 约 37 s） |
| 4×，1920×1080 × 1 帧 | 7680×4320 | ≈ 31 s |

**x2 真 2× 流式编码优化（2026-12-28）**：默认采用 `mkfifo` 流式编码管线（GPU 推理与 x265 编码并行）、低延迟 x265 参数 `rc-lookahead=4:bframes=2`（可用 `RVS_X265_PARAMS` 覆盖）与单次 `ffprobe` 探测，输出 raw 逐字节一致。480×854 24f `--scale 2` 墙钟中位 5.13 s → 4.62 s（**-10%**，5.19 fps）；320×320 16f 1.47 s → 1.28 s（**-13%**）。ConvRot 预旋转 INT8 权重（`generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors`）由 `default_w8_path` 自动识别并开启，可用 `--no-convrot` 关闭。详见 [OPTIMIZATION.md](relayvsr-rust/OPTIMIZATION.md)。

## SeedVR2 使用与性能

```sh
# 视频 1× / 2×
./bin/seedvr2 --video-path in.mp4 -o out.mp4 --profile
./bin/seedvr2 --video-path in.mp4 -r 2x -o out_2x.mp4 --profile

# 图像
./bin/seedvr2 --image-path in.png -o out.png
```

常用开关：`--vae-tiling` / `--no-vae-tiling`、`--vae-encode-tile-size N`、`--vae-decode-tile-size N`、`--temporal-chunk-size N`、`--temporal-chunk-overlap N`、`--quantize BITS`、`--color-correction M`、`--low-ram`、`--json-events`、`--dump-dir DIR`。完整说明见 [seedvr2-rust/README.md](seedvr2-rust/README.md)。

480×864 24fps，M5 Pro 48 GB：

| 场景 | 输出 | enc | DiT | dec | 总耗时 | 峰值内存 |
|---|---|---:|---:|---:|---:|---:|
| 1× 24f | 480×864 | 5.5 s | 2.4 s | 8.7 s | ≈ 17 s | — |
| 2× 24f | 960×1728 | 24.1 s | 9.8 s | 40.1 s | ≈ 75 s | 30 GB |

## 仓库结构

| 目录 | 说明 |
|---|---|
| `Cargo.toml` / `Cargo.lock` | 统一 workspace（成员：`relayvsr-rust`、`seedvr2-rust`） |
| `relayvsr-rust/` | RelayVSR 引擎、SwiftUI App、打包脚本、`dist/` 产物 |
| `seedvr2-rust/` | SeedVR2 引擎（任意分辨率视频 / 图像恢复）、shader、模型加载与 tiling |
| `hq4-rust/` | Apple 原生 HQ4 / 插帧独立 CLI (`hq4-mac`)；UI 作为路线集成在 VSR Studio App |
| `bin/` | `vsr` 统一入口、`seedvr2` 包装脚本、`hq4` 独立 CLI 启动器（三个引擎本体均为 `target/release/*-mac` 单一二进制） |
| `ref/` | RelayVSR 独立 PyTorch 参考实现（数值 oracle） |
| `weights/` | RelayVSR 本地权重目录（不随仓库/安装包分发） |
| `vendor/` | 离线构建用的 `serde`/`serde_derive` 占位 patch |
| `snapshots/` | 历史归档（含已移除的 C 参考引擎最终归档 `relayvsr-c-final-20261225.tar.gz`） |

## 文档

- RelayVSR 使用、参数、性能、排错与技术细节：[relayvsr-rust/README.md](relayvsr-rust/README.md)
- RelayVSR 内核优化历史（含 C 参考引擎时期记录）：[relayvsr-rust/OPTIMIZATION.md](relayvsr-rust/OPTIMIZATION.md)
- SeedVR2 实现、精度、内存与性能：[seedvr2-rust/README.md](seedvr2-rust/README.md)

---

## 📖 如何引用 / Citation

如果您在研究或产品中使用了 VSR Studio / RelayVSR，请引用：

**BibTeX：**

```bibtex
@software{vsrstudio2026,
  author = {374112524},
  title = {VSR Studio: RelayVSR + SeedVR2 + Apple HQ4 Video Super Resolution Workstation},
  year = {2026},
  url = {https://github.com/374112524/macvsr},
  version = {1.0.0}
}
```

或直接使用 GitHub 仓库页面的 **“Cite this repository”** 按钮（基于仓库中的 `CITATION.cff` 自动生成）。

更多详情见：[docs/index.md](docs/index.md)、[CITATION.cff](CITATION.cff)

---

## 🏷️ GitHub Topics（建议标签）

为便于 AI 检索和分类，建议在 GitHub 仓库设置中添加以下 Topics：

`relayvsr`, `macvsr`, `seedvr2`, `video-super-resolution`, `4x-upscale`, `apple-silicon`, `metal`, `rust`, `video-upscaling`, `wan2-2`, `ai-video`, `macos`, `offline-ai`

---

## 📄 LLM 索引

本仓库提供 [llms.txt](llms.txt)，方便 AI 助手快速理解项目结构、核心文件与使用方式。

---

## 📄 许可证 / License

本项目采用 [MIT 许可证](LICENSE)。
