# relayvsr-c v1.0-stable (2026-12-16)

稳定基线快照。此目录包含源码、测试、构建产物与两个视频封装脚本的完整副本，
用于结构性重构期间的安全回退点。

## 已包含的优化（均经过验证）

1. **W8A8 生成器**：per-output-channel int8 权重量化，int8×int8 TensorOps GEMM（~33 TFLOPS，接近硬件峰值）。
2. **TC128 decoder attention**：2D query tile (qh=8, qw=16) + 窗口 bbox 裁剪，PV 直读 token-major `v_t`。
3. **条件准备复用 TC128 2D 路径**；`same_cond` 首帧单平面优化。
4. **FFN GELU 融合**进 ff1 GEMM epilogue（bit-identical，FFN 段约 -2%）。
5. **仅输出侧 rawvideo 管道**：`RVS_RAW_OUT` 环境变量，视频模式默认 raw RGB24 → ffmpeg 编码（端到端 -10%~-14%）。
6. **KV int8 压缩（opt-in）**：`RVS_KV_I8=1`，k_ring 内存减半，画质 48.7 dB，默认关闭时 bit-identical。
7. **2× 快速模式**：`--scale 2 --fast`，输入先降 2× 再走 4× 引擎（端到端 -68%，画质相对正常 scale2 为 31.5 dB）。
8. **零拷贝权重已禁用**：mmap 零拷贝产生全黑输出，默认改为显式拷贝（`RVS_ZERO_COPY_WEIGHTS=1` 显式 opt-in）。

## 已排除的方案（勿重试）

- `RVS_MATH=fast`：画质崩至 10 dB（破坏 RoPE sin/cos）。
- `fast::exp2` 仅 softmax：bit-identical 但零收益（exp2 已全流水）。
- cross attention 三阶段→融合：+4% 速度但 -40.6 dB 画质（在线 softmax bf16 误差经 30 层放大）。
- int8 GEMM K tile 128→256、f16 linear sg4→sg8、去 decoder sS XOR swizzle：均无端到端收益。

## 性能基线（16 帧 W8A8, window 16）

| 分辨率 | gen | cond | dec | 端到端墙钟 |
|---|---|---|---|---|
| 320×320 → 1280×1280 | 1.42s | 0.15s | 2.83s | ~5.7s (raw) |
| 480×270 → 1920×1080 | 2.40s | 0.20s | 4.12s | ~7.5s (raw) |
| 480×854 → 1920×3416 (24f) | 10.2–11.2s | 1.1–1.2s | 21.9–22.5s | 36.8–37.5s |
| 480×854 → 960×1708 (24f, --fast) | 2.61s | 0.27s | 6.09s | 11.61s |

对照 MLX/Swift（480×854 ×24f）：run_s 58–62s，C 引擎快 1.6–1.7×。

## 回退方法

```bash
cd /Users/qitmac001806/relayvsr
cp -r snapshots/v1.0-stable-20261216/relayvsr-c/src/* relayvsr-c/src/
cp snapshots/v1.0-stable-20261216/relayvsr-c/Makefile relayvsr-c/
cp -r snapshots/v1.0-stable-20261216/bin/* bin/
cd relayvsr-c && make -B
```

注意：shader 运行时从文件加载，回退源码后必须 `make -B` 重建 binary（struct ABI 与 shader 绑定）。
