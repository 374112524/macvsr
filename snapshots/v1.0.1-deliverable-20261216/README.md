# relayvsr-c v1.0.1-deliverable (2026-12-16)

可交付状态快照。基于 v1.0-stable，修复了交付前审查发现的问题。

## 相对 v1.0 的改动
1. 删除死代码 `swiglu_block`（已被 `gu_swiglu` 融合 kernel 取代）→ clean build 零警告。
2. 修复 `rvs_pipe.c` namelist 释放循环死代码（`for i=nfiles; i<nfiles`）→ 消除 limit 截断后的内存泄漏。
3. 修正 CLI usage：移除未实现的 `--win start:count` 和 `--scale 4` 声明。
4. `rvs_ctx_new` 增加 shader 路径回退：绝对路径读取失败时尝试 CWD 下 `src/rvs_kernels.metal` / `./rvs_kernels.metal`，提升跨机器可移植性。显式设置 `RVS_SHADER` 时不回退（保证 A/B 确定性）。
5. README 补全：rawvideo / `--fast` / `--png-io` / 环境变量表 / 已知限制（1080p OOM、勿用的 RVS_MATH=fast 与零拷贝）/ 更新文件表。

## 交付验证
- `make clean && make all build/test_gen build/test_dec`：零 error、零 warning，4 个二进制产出。
- `test_gemm`：int8/bf16/f16 三通道通过。
- 帧目录 320×320 16f：输出与 v1.0 bit-identical（max diff 0）。
- 视频模式 320×320 16f：端到端 4.31s，输出 1280×1280×16 帧，正常完成。
- 边界：`--window 1/0` 与未知参数正确返回 exit 2；单帧 `--limit 1` 正常。
- 可移植：二进制拷到临时目录（默认绝对路径失效）后，靠 `src/rvs_kernels.metal` 回退正常运行。

## 回退
如需回到审查前状态，使用 `snapshots/v1.0-stable-20261216/`。
