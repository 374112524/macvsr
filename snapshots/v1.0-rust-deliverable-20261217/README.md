# relayvsr-rust 交付快照 (2026-12-17)

Rust 调度引擎补齐到可交付状态。

## 本次补齐
1. `bin/relayvsr-rust`：视频封装脚本（rawvideo 默认 / --png-io / --scale 2 / --fast / 音频 remux），BIN 指向 Rust release 二进制。
2. `relayvsr-rust/selftest.sh`：交付自检（build / CLI 边界 / W8A8 16f + bf16 与 C 逐字节对照 / 视频 smoke），实测 8/8 通过。
3. `relayvsr-rust/README.md`：架构、构建、使用、环境变量、1080p 能力、已知限制、文件表。

## 澄清
- v2 attention **已实现**：Rust 直接 dispatch `rvs_dec_tc128_attn_v2_f16`，参数与 C 版本 v2 完全一致。此前"缺 RVS_ATTN_V2 环境变量"的判断是误读（Rust 硬编码 v2，无需开关）。

## 验证
- `cargo clean && cargo build --release`：零警告，产物 target/release/relayvsr-rust。
- 与 C 版本逐字节一致（max diff 0）：320 1f/16f W8A8、320 bf16、480x854 16f、视频 HEVC 输出。
- 1080p 1920x1080 -> 7680x4320 可跑通（KV i8 自动开启），C 版本同场景 OOM。
- selftest.sh：8 PASS / 0 FAIL。
