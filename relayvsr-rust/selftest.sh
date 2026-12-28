#!/bin/zsh
# relayvsr-mac 交付自检：构建 + CLI 边界 + 固定噪声 golden hash + 视频端到端 smoke。
# 自包含：不再调用 C 引擎；shader / bindgen 布局头文件都在本 crate 内（仅供类型/常量提取）。
# 用法: ./selftest.sh [项目根，默认脚本上两级]
set -u

ROOT="${1:-${0:A:h:h}}"
RUST_DIR="$ROOT/relayvsr-rust"
RUST_BIN="$ROOT/target/release/relayvsr-mac"
GOLDEN="$RUST_DIR/tests/golden.sha256"
WEIGHTS="${RELAYVSR_WEIGHTS:-$ROOT/weights}"
FRAMES="$ROOT/test_frames"
VIDEO="$ROOT/test_input.mp4"
FF="${FFMPEG:-/opt/homebrew/bin/ffmpeg}"
PROBE="${FFPROBE:-/opt/homebrew/bin/ffprobe}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/rvs-rust-selftest.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

pass=0; fail=0
ok()   { echo "  PASS  $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL  $1"; fail=$((fail+1)); }

echo "=== 1. 构建（vendored shader / headers）==="
(cd "$ROOT" && cargo build --release -p relayvsr-mac >/dev/null 2>&1) && ok "cargo build --release -p relayvsr-mac" || bad "cargo build --release -p relayvsr-mac"
[[ -x $RUST_BIN ]] && ok "二进制存在" || { bad "二进制存在"; exit 1; }
[[ -f $RUST_DIR/shaders/rvs_kernels.metal ]] && ok "vendored shader 存在" || bad "vendored shader 存在"
[[ -f $RUST_DIR/include/rvs_rust_bindings.h ]] && ok "vendored headers 存在" || bad "vendored headers 存在"

echo "=== 2. CLI 边界 ==="
$RUST_BIN >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "无参数返回错误" || bad "无参数返回错误"
$RUST_BIN "$FRAMES" "$WORK/o1" "$WEIGHTS" --window 1 >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "--window 1 拒绝" || bad "--window 1 拒绝"
$RUST_BIN "$FRAMES" "$WORK/o2" "$WEIGHTS" --bogus >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "未知参数拒绝" || bad "未知参数拒绝"

# 固定噪声：每关键帧 (Hp/4)*(Wp/4)*48 floats；320p 16f window16 -> 800000 足够。
python3 -c "
import struct, random
random.seed(4242)
with open('$WORK/noise.f32','wb') as f:
    for _ in range(800000): f.write(struct.pack('f', random.gauss(0,1)))
"

check_raw() {
  local label="$1" key="$2" raw="$3"
  if [[ ! -s $raw ]]; then bad "$label raw 输出缺失"; return; fi
  local got want
  got="$(shasum -a 256 "$raw" | awk '{print $1}')"
  want="$(awk -v k="$key" '$2==k {print $1}' "$GOLDEN")"
  [[ -n $want && $got == $want ]] && ok "$label raw SHA256" || bad "$label raw SHA256 (got $got, want $want)"
}

echo "=== 3. 数值回归：320x320 16f W8A8（固定 noise）==="
# 测试素材缺失时用 ffmpeg 现场生成（确定性：testsrc2 320x320 16f）。
if [[ ! -d $FRAMES && -x $FF ]]; then
  mkdir -p "$FRAMES"
  "$FF" -v error -f lavfi -i "testsrc2=size=320x320:rate=16" -frames:v 16 "$FRAMES/f_%05d.png" 2>/dev/null
fi
if [[ ! -f $VIDEO && -x $FF ]]; then
  "$FF" -v error -f lavfi -i "testsrc2=size=320x320:rate=16" -frames:v 16 -c:v libx264 -pix_fmt yuv420p "$VIDEO" 2>/dev/null
fi
RVS_RAW_OUT="$WORK/w8.raw" "$RUST_BIN" "$FRAMES" "$WORK/r16" "$WEIGHTS" \
  --gen w8a8 --window 16 --limit 16 --seed 42 --noise "$WORK/noise.f32" >/dev/null 2>&1
check_raw "W8A8 16f" w8a8_320_16f "$WORK/w8.raw"

echo "=== 4. 数值回归：320x320 bf16 1f ==="
if [[ -f $WEIGHTS/generator_bf16.safetensors ]]; then
  RVS_RAW_OUT="$WORK/bf.raw" "$RUST_BIN" "$FRAMES" "$WORK/rbf" "$WEIGHTS" \
    --gen bf16 --window 16 --limit 1 --seed 42 --noise "$WORK/noise.f32" >/dev/null 2>&1
  check_raw "bf16 1f" bf16_320_1f "$WORK/bf.raw"
else
  echo "  SKIP  bf16 1f（generator_bf16.safetensors 不存在）"
fi

echo "=== 5. 视频端到端 smoke ==="
if [[ -f $VIDEO && -x $FF && -x $PROBE ]]; then
  "$RUST_BIN" "$VIDEO" "$WORK/out.mp4" --weights "$WEIGHTS" --gen w8a8 --window 16 >/dev/null 2>&1
  frames=$($PROBE -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$WORK/out.mp4" 2>/dev/null)
  [[ $frames == 16 ]] && ok "视频 rawvideo 路径 (16 帧)" || bad "视频 rawvideo 路径 (得到 ${frames:-none})"
else
  echo "  SKIP  视频端到端（缺素材或 ffmpeg）"
fi

echo "=== 结果: $pass PASS, $fail FAIL ==="
[[ $fail -eq 0 ]]
