#!/bin/zsh
# relayvsr-rust 交付自检：构建 + CLI 边界 + 与 C 引擎 bit 对照 + 视频脚本 smoke。
# 用法: ./selftest.sh [项目根，默认脚本上两级]
set -u

ROOT="${1:-${0:A:h:h}}"
RUST_BIN="$ROOT/relayvsr-rust/target/release/relayvsr-rust"
C_BIN="$ROOT/relayvsr-c/build/relayvsr-c"
WEIGHTS="$ROOT/weights"
FRAMES="$ROOT/test_frames"
VIDEO="$ROOT/test_input.mp4"
FF="/opt/homebrew/bin/ffmpeg"
PROBE="/opt/homebrew/bin/ffprobe"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/rvs-rust-selftest.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

pass=0; fail=0
ok()   { echo "  PASS  $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL  $1"; fail=$((fail+1)); }

echo "=== 1. 构建 ==="
(cd "$ROOT/relayvsr-rust" && cargo build --release >/dev/null 2>&1) && ok "cargo build --release" || bad "cargo build --release"
[[ -x $RUST_BIN ]] && ok "二进制存在" || { bad "二进制存在"; exit 1; }
[[ -x $C_BIN ]] || { echo "C 引擎缺失（bit 对照需要）: $C_BIN"; exit 1; }

echo "=== 2. CLI 边界 ==="
$RUST_BIN >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "无参数返回错误" || bad "无参数返回错误"
$RUST_BIN "$FRAMES" "$WORK/o1" "$WEIGHTS" --window 1 >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "--window 1 拒绝" || bad "--window 1 拒绝"
$RUST_BIN "$FRAMES" "$WORK/o2" "$WEIGHTS" --bogus >/dev/null 2>&1; [[ $? -eq 1 ]] && ok "未知参数拒绝" || bad "未知参数拒绝"

echo "=== 3. 数值对照：320x320 16f W8A8（固定 noise）==="
# 需要足够长的 noise 文件（每关键帧 (Hp/4)*(Wp/4)*48 floats）
python3 -c "
import struct, random
random.seed(4242)
with open('$WORK/noise.f32','wb') as f:
    for _ in range(800000): f.write(struct.pack('f', random.gauss(0,1)))
"
$C_BIN "$FRAMES" "$WORK/c16" "$WEIGHTS" --gen w8a8 --window 16 --limit 16 --seed 42 --noise "$WORK/noise.f32" >/dev/null 2>&1
$RUST_BIN "$FRAMES" "$WORK/r16" "$WEIGHTS" --gen w8a8 --window 16 --limit 16 --seed 42 --noise "$WORK/noise.f32" >/dev/null 2>&1
python3 - "$WORK/c16" "$WORK/r16" <<'PY'
import sys, glob, struct, zlib

def pcr(p):
    d = open(p,'rb').read(); i = 8; idat = b''
    while i < len(d):
        ln = struct.unpack('>I', d[i:i+4])[0]; t = d[i+4:i+8]; dat = d[i+8:i+8+ln]; i += 12+ln
        if t == b'IDAT': idat += dat
        elif t == b'IEND': break
    return zlib.decompress(idat)

a = sorted(glob.glob(sys.argv[1]+'/*.png')); b = sorted(glob.glob(sys.argv[2]+'/*.png'))
if len(a) != 16 or len(b) != 16:
    print(f"  FAIL  帧数 C={len(a)} R={len(b)}"); sys.exit(1)
mx = max(max(abs(x-y) for x,y in zip(pcr(p), pcr(q))) for p,q in zip(a,b))
if mx == 0: print("  PASS  16 帧逐字节一致 (max diff 0)")
else: print(f"  FAIL  16 帧 max diff {mx}"); sys.exit(1)
PY
[[ $? -eq 0 ]] && pass=$((pass+1)) || fail=$((fail+1))

echo "=== 4. 数值对照：320x320 bf16 1f ==="
$C_BIN "$FRAMES" "$WORK/cbf" "$WEIGHTS" --gen bf16 --window 16 --limit 1 --seed 42 >/dev/null 2>&1
$RUST_BIN "$FRAMES" "$WORK/rbf" "$WEIGHTS" --gen bf16 --window 16 --limit 1 --seed 42 >/dev/null 2>&1
python3 - "$WORK/cbf" "$WORK/rbf" <<'PY'
import sys, glob, struct, zlib

def pcr(p):
    d = open(p,'rb').read(); i = 8; idat = b''
    while i < len(d):
        ln = struct.unpack('>I', d[i:i+4])[0]; t = d[i+4:i+8]; dat = d[i+8:i+8+ln]; i += 12+ln
        if t == b'IDAT': idat += dat
        elif t == b'IEND': break
    return zlib.decompress(idat)

a = glob.glob(sys.argv[1]+'/*.png'); b = glob.glob(sys.argv[2]+'/*.png')
if not a or not b: print("  FAIL  bf16 输出缺失"); sys.exit(1)
mx = max(abs(x-y) for x,y in zip(pcr(a[0]), pcr(b[0])))
if mx == 0: print("  PASS  bf16 逐字节一致")
else: print(f"  FAIL  bf16 max diff {mx}"); sys.exit(1)
PY
[[ $? -eq 0 ]] && pass=$((pass+1)) || fail=$((fail+1))

echo "=== 5. 视频脚本 smoke ==="
if [[ -f $VIDEO && -x $FF && -x $PROBE ]]; then
  "$ROOT/bin/relayvsr-rust" "$VIDEO" "$WORK/out.mp4" --gen w8a8 --window 16 >/dev/null 2>&1
  frames=$($PROBE -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$WORK/out.mp4" 2>/dev/null)
  [[ $frames == 16 ]] && ok "视频 rawvideo 路径 (16 帧)" || bad "视频 rawvideo 路径 (得到 ${frames:-none})"
else
  echo "  SKIP  视频脚本（缺素材或 ffmpeg）"
fi

echo "=== 结果: $pass PASS, $fail FAIL ==="
[[ $fail -eq 0 ]]
