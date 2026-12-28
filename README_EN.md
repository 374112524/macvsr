# VSR Studio for macOS — RelayVSR + SeedVR2 + Apple Native HQ4 Video Super Resolution Workstation

**English** | [中文](README.md)

This repository integrates two Apple Silicon native Rust + Metal video super-resolution engines and Apple VideoToolbox native HQ4 / frame-interpolation post-processing into a single Cargo workspace, all built under `target/release/`:

| Engine | Capability | Highlights |
|--------|-----------|------------|
| **RelayVSR** (`relayvsr-rust/`) | 4× / 2× fixed-factor video super resolution | Wan2.2-TI2V-5B one-step DiT (W8A8) + FlashVSR variant S decoder (fp16); 320×320×16f ≈ 3.1 s, 480×854×16f ≈ 12 s; SwiftUI App / DMG / PKG delivery |
| **SeedVR2** (`seedvr2-rust/`) | Arbitrary-resolution video / image restoration & super resolution (1× / 2× / shortest edge / adaptive) | SeedVR2 DiT (W8) + 3D causal VAE (fp16 encode / W8A8 decode); 5→4 frame causal slicing, 1024 spatial tiling, per-frame GroupNorm; 1× 480×864×24f ≈ 17 s, 2× ≈ 75 s |
| **Apple Native HQ4 / Frame Interpolation** (`hq4-rust/`, standalone CLI `hq4-mac` + VSR Studio UI route) | Native HQ 4× super resolution + frame rate conversion (2× / 3× / 5× etc.) | Migrated from `~/h3.c` `VTFrameProcessor` HQ 4× and `VTFrameRateConversion` frame interpolation; no model weights needed, input per side ≤ 1920; HQ4 requires macOS 26+ with Apple ML models downloaded, frame interpolation requires macOS 15.4+ |

Both neural engines use Rust scheduling + Metal 4 TensorOps kernels, run offline, and do not depend on a Python runtime. All three CLI/App binaries embed `ffmpeg` / `ffprobe` (including required dylibs, extracted to `~/Library/Caches/VSRStudio/` on first run), no system ffmpeg installation required.

---

## 🚀 Build

Requirements: Apple Silicon (M series), Metal 4 TensorOps, macOS 26; tested on M5 Pro 48 GB / macOS 26.4. Requires Rust stable and Xcode command-line tools (clang / bindgen).

```sh
cd macvsr
cargo build --release          # Builds all engines: relayvsr-mac, seedvr2-mac, hq4-mac
# Or build a single engine only
cargo build --release -p relayvsr-mac
cargo build --release -p seedvr2-mac
cargo build --release -p hq4-mac
```

> This machine uses an offline crates cache; use `cargo build --release --offline`. `vendor/` contains placeholder patches for upstream `serde`/`serde_derive` to satisfy `serde_json` target-specific `cfg(any())` dependency resolution; they are not compiled on macOS builds.

---

## 🖥️ Unified Entry Point

```sh
# List entry points
./bin/vsr help

# RelayVSR: 4× / 2× video or frame directory
./bin/vsr relay input.mp4 output.mp4 --gen w8a8 --window 16 --weights ./weights
./bin/vsr relay input.mp4 output_2x.mp4 --gen w8a8 --scale 2

# SeedVR2: arbitrary resolution / 1× / 2× video or image
./bin/seedvr2 --video-path in.mp4 -o out.mp4 --profile
./bin/seedvr2 --video-path in.mp4 -r 2x -o out_2x.mp4 --profile
./bin/seedvr2 --image-path in.png -o out.png

# Apple Native HQ4 / frame interpolation: standalone CLI (no weights needed)
./bin/hq4 input.mp4 out_hq4_interp2.mp4 --hq4 --interp 2 --crf 10
./target/release/hq4-mac input.mp4 out_hq4x.mp4 --crf 10
./target/release/hq4-mac input.mp4 out_2x.mp4 --no-hq4 --interp 2
```

You can also call `./bin/seedvr2 ...`, `./bin/hq4 ...` directly, or run `target/release/relayvsr-mac` / `target/release/seedvr2-mac` / `target/release/hq4-mac`. All three binaries are complete single Rust CLIs; video frame extraction, encoding, and audio remux are handled internally.

---

## ⚖️ Weights

Unified model root directory: **`~/VSRStudio/models`** (overridable via `VSR_MODELS_DIR` environment variable), shared by all three engines:

```text
~/VSRStudio/models/
  RelayVSR/                      # generator_x4_convrot / generator_bf16 / decoder_fp32 / prompt_bf16
  RelayVSR_x2/                   # generator_x2_convrot / decoder_fp32 / prompt_bf16 (--scale 2)
  SeedVR2/seedvr2-3b-8bit/       # transformer/, vae/ etc.
```

- **RelayVSR**: default `<root>/RelayVSR` (x4, or `--weights` / `RELAYVSR_WEIGHTS`) and `<root>/RelayVSR_x2` (`--scale 2` true 2×), requires `generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors` (ConvRot pre-rotated INT8, ~4.6 GB, ConvRot auto-enabled; legacy `generator_w8a8.safetensors` also accepted) or `generator_bf16.safetensors` (~9.3 GB), `decoder_fp32.safetensors`, `prompt_bf16.safetensors`. Command-line download: `relayvsr-mac --download-weights --weights <root>/RelayVSR` (from `kopper/RelayVSR` mirror and generates W8A8); legacy path remains compatible with fallback.
- **SeedVR2**: default `<root>/SeedVR2/seedvr2-3b-8bit`, model directory can be specified via `--model/-m`, aliases (`seedvr2-3b` / `seedvr2-7b` / `seedvr2-7b-sharp`) or Hugging Face repository; supports `--quantize 3|4|5|6|8`. Command-line download: `seedvr2-mac --download-model --model AbstractFramework/seedvr2-3b-8bit`.
- **Apple HQ4**: managed by Apple system, no download needed.

---

## 📊 RelayVSR Usage & Performance

**App**: unified name **VSR Studio** (`VSRStudio.app`), switch among 3 super-resolution routes at the top; model area provides unified “model root directory” selection/open, plus one-click download per route:

- **RelayVSR**: drag in `.mp4` / `.mov`, select W8A8 / BF16, 4× / 2×, fast 2×, window, seed, CRF, click “Start Super Resolution”. Default output to `~/Downloads/<basename>_x<scale>_r.<ext>`.
- **SeedVR2**: drag in video or image, quantization, resolution (1× / 2× / auto / custom, e.g. `1080`, `3.5x`), color correction, VAE tiling, low RAM, temporal chunk/overlap, seed. Default output to `~/Downloads/<basename>_seedvr2_<resolution>.<ext>`.
- Model directory: unified root defaults to `~/VSRStudio/models`, click “Choose…” to change and “Open” to view; RelayVSR and SeedVR2 routes provide **Download RelayVSR weights (~15 GB)** and **Download SeedVR2 8-bit (~4.4 GB)** buttons, with real-time log progress; HQ4 is managed by Apple system, no download needed.
- **Apple HQ4**: drag in video, select HQ 4× upscale toggle, frame interpolation factor (off / 2× / 3× / 5×) and CRF (default 10); no weights needed. Default output to `~/Downloads/<basename>_hq4x[_<N>x].mp4` or `_interp<N>x.mp4`.

Bottom of window displays the full command corresponding to current parameters, one-click copy; App embeds `relayvsr-mac`, `seedvr2-mac`, `hq4-mac` three complete CLI engines (no extra shell wrapper layer).

```sh
# Binary embedded in App (also available at /usr/local/bin after pkg install)
/Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac \
  input.mp4 output.mp4 --weights ~/VSRStudio/models/RelayVSR \
  --gen w8a8 --scale 4 --window 16 --seed random --crf 18

# Repository-built binary (default weights ./weights)
./target/release/relayvsr-mac input.mp4 output.mp4 --gen w8a8 --scale 2 --fast --seed 42

# Apple Native HQ4 / frame interpolation (standalone CLI, no weights)
./target/release/hq4-mac input.mp4 out_hq4x.mp4 --crf 10
./target/release/hq4-mac input.mp4 out_hq4_interp2.mp4 --hq4 --interp 2 --crf 10

# Source frame directory mode
cargo run --release -p relayvsr-mac -- test_frames /tmp/out weights --gen w8a8 --window 16
```

### Build & Artifacts

```sh
cd relayvsr-rust && ./app/build_app.sh
# Artifacts: relayvsr-rust/dist/VSRStudio.app / VSRStudio.dmg / VSRStudio.pkg / VSRStudio.app.zip
```

- `VSRStudio.dmg`: drag to `/Applications` to install.
- `VSRStudio.pkg`: installs `/Applications/VSRStudio.app`, and `/usr/local/bin/{relayvsr,relayvsr-mac,seedvr2,hq4,hq4-mac}`.
- App embeds `relayvsr-mac`, `seedvr2-mac`, `hq4-mac`; HQ4 also has standalone CLI [hq4-rust/README.md](hq4-rust/README.md).

Package App:

```sh
cd relayvsr-rust && ./app/build_app.sh
# Artifacts: relayvsr-rust/dist/VSRStudio.app / VSRStudio.dmg / VSRStudio.pkg / VSRStudio.app.zip
```

Common options: `--gen w8a8|bf16`, `--scale 4|2`, `--fast` (2× only), `--window N`, `--seed S|random`, `--crf N`, `--weights dir`, `--png-io`, `--keep`; native mode: `--native`, `--hq4`, `--interp N`. Full details see [relayvsr-rust/README.md](relayvsr-rust/README.md).

W8A8, window 16, seed 42, end-to-end including frame extraction and HEVC encoding:

| Scene | Input → Output | Time |
|-------|---------------|------|
| 4×, 320×320 × 16 f | 1280×1280 | ≈ 3.1 s |
| 4×, 480×854 × 16 f | 1920×3416 | ≈ 12 s |
| 2× fast, 480×854 × 24 f | 960×1708 | ≈ 11.6 s (normal 2× ≈ 37 s) |
| 4×, 1920×1080 × 1 f | 7680×4320 | ≈ 31 s |

**x2 true-2× streaming encode optimization (2026-12-28)**: default `mkfifo` streaming encode pipeline runs GPU inference and x265 encoding in parallel, with low-latency `-x265-params rc-lookahead=4:bframes=2` (override via `RVS_X265_PARAMS`) and a single `ffprobe` call; raw output remains bit-identical. 480×854 24f `--scale 2` wall-clock median 5.13 s → 4.62 s (**-10%**, 5.19 fps); 320×320 16f 1.47 s → 1.28 s (**-13%**). ConvRot pre-rotated INT8 weights (`generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors`) are auto-detected by `default_w8_path`; disable with `--no-convrot`. See [OPTIMIZATION.md](relayvsr-rust/OPTIMIZATION.md).

---

## 🌱 SeedVR2 Usage & Performance

```sh
# Video 1× / 2×
./bin/seedvr2 --video-path in.mp4 -o out.mp4 --profile
./bin/seedvr2 --video-path in.mp4 -r 2x -o out_2x.mp4 --profile

# Image
./bin/seedvr2 --image-path in.png -o out.png
```

Common switches: `--vae-tiling` / `--no-vae-tiling`, `--vae-encode-tile-size N`, `--vae-decode-tile-size N`, `--temporal-chunk-size N`, `--temporal-chunk-overlap N`, `--quantize BITS`, `--color-correction M`, `--low-ram`, `--json-events`, `--dump-dir DIR`. Full details see [seedvr2-rust/README.md](seedvr2-rust/README.md).

480×864 24fps, M5 Pro 48 GB:

| Scene | Output | enc | DiT | dec | Total | Peak Memory |
|-------|--------|-----|-----|-----|-------|-------------|
| 1× 24f | 480×864 | 5.5 s | 2.4 s | 8.7 s | ≈ 17 s | — |
| 2× 24f | 960×1728 | 24.1 s | 9.8 s | 40.1 s | ≈ 75 s | 30 GB |

---

## 📁 Repository Structure

| Directory | Description |
|-----------|-------------|
| `Cargo.toml` / `Cargo.lock` | Unified workspace (members: `relayvsr-rust`, `seedvr2-rust`) |
| `relayvsr-rust/` | RelayVSR engine, SwiftUI App, packaging scripts, `dist/` artifacts |
| `seedvr2-rust/` | SeedVR2 engine (arbitrary-resolution video / image restoration), shaders, model loading & tiling |
| `hq4-rust/` | Apple native HQ4 / frame interpolation standalone CLI (`hq4-mac`); UI route integrated in VSR Studio App |
| `bin/` | `vsr` unified entry, `seedvr2` wrapper script, `hq4` standalone CLI launcher (all three engine binaries are single `target/release/*-mac` binaries) |
| `ref/` | RelayVSR standalone PyTorch reference implementation (numerical oracle) |
| `weights/` | RelayVSR local weights directory (not distributed with repo / installer) |
| `vendor/` | Offline build `serde`/`serde_derive` placeholder patch |
| `snapshots/` | Historical archive (including removed C reference engine final archive `relayvsr-c-final-20261225.tar.gz`) |

---

## 📚 Documentation

- RelayVSR usage, parameters, performance, troubleshooting & technical details: [relayvsr-rust/README.md](relayvsr-rust/README.md)
- RelayVSR kernel optimization history (including C reference engine period records): [relayvsr-rust/OPTIMIZATION.md](relayvsr-rust/OPTIMIZATION.md)
- SeedVR2 implementation, precision, memory & performance: [seedvr2-rust/README.md](seedvr2-rust/README.md)

---

## 📖 Citation

If you use VSR Studio / RelayVSR in your research or product, please cite:

**BibTeX:**

```bibtex
@software{vsrstudio2026,
  author = {374112524},
  title = {VSR Studio: RelayVSR + SeedVR2 + Apple HQ4 Video Super Resolution Workstation},
  year = {2026},
  url = {https://github.com/374112524/macvsr},
  version = {1.0.0}
}
```

Or use the **"Cite this repository"** button on the GitHub repository page (auto-generated from `CITATION.cff` in this repository).

See also: [docs/index.md](docs/index.md), [CITATION.cff](CITATION.cff).

---

## 🏷️ Suggested GitHub Topics

For better AI retrieval and categorization, suggest adding the following Topics in GitHub repository settings:

`relayvsr`, `seedvr2`, `video-super-resolution`, `4x-upscale`, `apple-silicon`, `metal`, `rust`, `video-upscaling`, `wan2-2`, `ai-video`, `macos`, `offline-ai`

---

## 🤖 LLM Index

This repository provides [llms.txt](llms.txt) to help AI assistants quickly understand project structure, core files, and usage.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).