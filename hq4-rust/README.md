# HQ4 for macOS — Apple 原生 HQ 4× 超分 / 插帧

从 `~/h3.c` 迁移的独立 Apple VideoToolbox 工具：`VTFrameProcessor` HQ 4× 超分与 `VTFrameRateConversion` 帧率转换插帧。纯 raw RGB24 流式处理，不依赖任何模型权重。

## 构建

```sh
cd /Users/qitmac001806/relayvsr
cargo build --release -p hq4-mac
# 产物：target/release/hq4-mac
```

构建要求：macOS + Xcode 命令行工具（clang、Swift 可选）；`native/vt_native.m` 与 `relayvsr-rust/native/vt_native.m` 共用同一份源码，弱链接 VideoToolbox。

## 独立 CLI

```sh
./bin/hq4 in.mp4 out_hq4x.mp4 --crf 10
./target/release/hq4-mac in.mp4 out_hq4_interp2.mp4 --hq4 --interp 2 --crf 10
./target/release/hq4-mac in.mp4 out_2x_fps.mp4 --no-hq4 --interp 2
```

| 选项 | 取值 | 默认 | 说明 |
|---|---|---|---|
| `--hq4` | 开关 | 开 | `VTFrameProcessor` HQ 4× 超分；输出固定为输入 4×，输入每边 16–1920；需要 macOS 26+ 且 Apple ML 模型已下载 |
| `--no-hq4` | 开关 | — | 关闭 HQ 4×（配合 `--interp` 仅做插帧） |
| `--interp N` | 1–16 | 1（关） | `VTFrameRateConversion` 插帧；每对相邻帧插入 `N−1` 个均匀相位，输出 `N` 倍帧率、`N·(M−1)+1` 帧；需要 macOS 15.4+ |
| `--crf N` | 0–51 | 10 | 输出 HEVC（libx265）CRF |
| `--limit N` | ≥1 | 不限制 | 只处理前 N 帧 |
| `--output`, `-o PATH` | 路径 | `<原名>_hq4x[_<N>x].mp4` | 输出路径；仅插帧时 `<原名>_interp<N>x.mp4` |

- 保留源音频（remux 复制，`-shortest`）。
- 省略输出路径时写到输入同目录。
- 二进制内嵌 `ffmpeg` / `ffprobe` 及 dylib（`vendor/ffmpeg-darwin-arm64.tar.gz`，首启解压到 `~/Library/Caches/VSRStudio/ffmpeg-<hash>/`），无需系统安装；可用 `HQ4_FFMPEG`/`HQ4_FFPROBE` 或 `FFMPEG`/`FFPROBE` 覆盖，`VSR_FFMPEG_CACHE_DIR` 可改缓存目录。

## UI

HQ4 已作为第三种超分路线集成进统一 App **VSR Studio**（`relayvsr-rust/app/VSRStudioApp.swift`，`VSRStudio.app`）：
- 顶部路线选择 `Apple HQ4（原生 4× + 插帧）`。
- 可设置 HQ 4× 开关、插帧倍数（关/2×/3×/5×）、CRF（默认 10），命令调用 App 内嵌的 `hq4-mac`。
- 默认输出：`~/Downloads/<原名>_hq4x[_<N>x].mp4` / `_interp<N>x.mp4`。

## 限制

- HQ4 需要 macOS 26+ 且 VideoToolbox 已下载对应 ML 模型；不支持时在开始编码前 preflight 报错。
- 插帧需要 macOS 15.4+；当前使用 `vtfrc` 的 FRC 路线，未移植 `vtlfi` 低延迟工具。
- 当前仅支持视频输入（需包含视频流），不支持单张图片输入。
