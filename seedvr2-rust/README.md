# seedvr2-mac

Apple Silicon（Metal）原生 Rust 实现的 SeedVR2 视频 / 图像超分，围绕 Apple Silicon 的 TensorOps 与统一内存特性做端到端速度优化：DiT W8 int8 GEMM、VAE decoder W8A8 int8 conv3d 与 encoder fp16 直 conv3d 贴近硬件算力上限；5→4 帧因果切片 + 逐帧 GroupNorm 在保持与整段 full-pass 逐像素 bit-exact 的同时，把单批激活锁定在 5 帧以内；空间 VAE tiling（短边不切、余弦融合）配合 tile 级 buffer 回收与内存预算预检，压低单个 Metal command buffer 的驻留峰值以规避高分辨率 OOM。最终实测 480×864 24f：1x 16.93 s、2x 75.36 s（M5 Pro，48 GB 统一内存）。

## 最终实测速度

设备：M5 Pro（48 GB 统一内存），release 二进制；24f 素材为 480×864 24fps。

| 场景 | 输出 | enc | DiT | dec | 总耗时 | 峰值内存 | 输出 md5 |
|---|---|---:|---:|---:|---:|---:|---|
| 1x 24f（两次） | 480×864 | 5.52 / 5.55 s | 2.44 / 2.47 s | 8.64 / 8.72 s | **16.93 / 17.10 s** | — | `aa77ed0d…` |
| 2x 24f（两次） | 960×1728 | 24.06 / 24.71 s | 9.76 / 10.02 s | 40.11 / 40.46 s | **75.36 / 76.61 s** | 30 GB | `9bc92552…` |
| 1x 1024×768 5f | 1024×768 | 1.99 s | 1.32 s | 3.33 s | **6.6–6.9 s** | — | — |
| 1x 1080p 5f | 1920×1072 | 6.19 s | — | — | **21.53 s** | — | — |
| 2x 121f（单 chunk） | 960×1728 | 118.86 s | 67.20 s | 206.57 s | **398.89 s** | — | — |

2x 24f 系统内存观测：encode / decode 各约 20 GB，DiT 约 10 GB，整体峰值约 30 GB。

## 最终实测质量与一致性

| 项目 | 实测结果 |
|---|---|
| 1x 默认 vs 整段 full-pass | **bit-exact**（PSNR inf，md5 一致） |
| 2x 空间 tile 融合 vs 全分辨率直出 | PSNR y **43.73 dB** / avg 42.59 dB |
| Decoder W8A8 vs fp16 | 像素 PSNR **46.66 dB** / SSIM **0.995** |
| DiT W8 vs fp16 | PSNR y **42.72 dB** / avg 43.95 dB |
| 5→4 帧切片与整段 full-pass | bit-exact；逐帧 YAVG/UAVG/VAVG 偏移 ±0.03（8-bit），无边界闪烁 |
| 重复运行确定性 | 1x md5 `aa77ed0d…`、2x md5 `9bc92552…` 两次全同 |

## 核心实现

- **时序**：4n+1 帧 temporal chunk；VAE 内部 5→4 因果编码 / 2→1 latent 解码，跨片传递 `kt-1` 帧 padded 激活与 int8 scale；逐帧 GN（`SV_GN_SLICE_FRAMES=1` 默认）。
- **空间**：encode 1024×1024 方 tile（短边不切）、decode 1024×512，overlap 64 px + 余弦加权融合；mid-block 空间注意力按 4096 行分块，约束 scores 峰值。
- **精度**：encoder fp16 直 conv3d，decoder W8A8 int8 直 conv3d（pad + GN + SiLU + 量化融合），DiT W8 int8 GEMM。
- **内存**：tile 级 `flush_pool`；无 tiling 时每 2 次 VAE pass 分组 flush；预算预检 + `SV_MEMTRACE` 可选追踪。

## 用法

```bash
# 在仓库根目录构建（产物统一输出到 ../target/release）
cd ..
cargo build --release -p seedvr2-mac

# 或直接使用包装脚本
./bin/seedvr2 --video-path in.mp4 -o out.mp4 --profile

# 视频 1x / 2x
../target/release/seedvr2-mac --video-path in.mp4 -o out.mp4 --profile
../target/release/seedvr2-mac --video-path in.mp4 -r 2x -o out_2x.mp4 --profile

# 图像
../target/release/seedvr2-mac --image-path in.png -o out.png
```

常用开关：`--vae-tiling` / `--no-vae-tiling`、`--vae-encode-tile-size N`、`--vae-decode-tile-size N`、`--auto-shrink-tile`、`--temporal-chunk-size N`、`--temporal-chunk-overlap N`、`--quantize BITS`、`--color-correction M`、`--low-ram`、`--json-events`、`--dump-dir DIR`。`--help` 查看全部选项。

- **统一模型目录**：默认 `~/VSRStudio/models/SeedVR2/seedvr2-3b-8bit`（`VSR_MODELS_DIR` 可覆盖根目录），兼容旧 `~/models/seedvr2-3b-8bit`；`--download-model` 下载前检查磁盘空间，完成后校验 transformer/vae 文件完整性。
- **自动 chunk / 低内存**：视频默认自动规划 4n+1 chunk；当内存预算波动导致最小 5 帧 chunk 也放不下时，会自动触发 `--auto-shrink-tile` 缩小 VAE tile（打印 fallback 日志），而不是直接失败。480×854 24f 2× 实测默认自动 chunk=13/overlap=4；`--profile` 可查看 enc/DiT/dec 分阶段耗时（该场景 VAE enc+dec 约占 85%）。
