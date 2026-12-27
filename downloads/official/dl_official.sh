#!/bin/bash
# Download the two official Comfy-Org RelayVSR int8_convrot safetensors models,
# resumable, with progress logging to downloads/official/status.json.
set -u

BASE="https://www.modelscope.cn/models/Comfy-Org/RelayVSR/resolve/master"
DEST="/Users/qitmac001806/relayvsr/downloads/official"
mkdir -p "$DEST"
cd "$DEST" || exit 1

FILES=(
  "diffusion_models/relayvsr_x4_int8_convrot.safetensors|5164179952|21303b3c5f9ab4e1fd3fe00df5dd2e0b343f0cf2e3d269e03a9872000a313a2e"
  "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors|5163295248|240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c"
)

hash_file() {
  local f="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print $1}'
  else
    sha256sum "$f" | awk '{print $1}'
  fi
}

size_of() {
  local f="$1"
  if [ -f "$f" ]; then
    stat -f%z "$f" 2>/dev/null || stat -c%s "$f" 2>/dev/null || echo 0
  else
    echo 0
  fi
}

write_status() {
  python3 - "$DEST/status.json" <<'PY'
import json, os, sys, time
dest = os.path.dirname(sys.argv[1])
files = []
for rel, expect, sha in [
    ("diffusion_models/relayvsr_x4_int8_convrot.safetensors", 5164179952, "21303b3c5f9ab4e1fd3fe00df5dd2e0b343f0cf2e3d269e03a9872000a313a2e"),
    ("diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors", 5163295248, "240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c"),
]:
    p = os.path.join(dest, rel)
    sz = os.path.getsize(p) if os.path.exists(p) else 0
    files.append({"path": rel, "size": sz, "expected": expect, "pct": round(100.0*sz/expect, 2), "sha256": sha,
                  "done": sz == expect})
status = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files}
tmp = sys.argv[1] + ".tmp"
open(tmp, "w").write(json.dumps(status, ensure_ascii=False, indent=2))
os.replace(tmp, sys.argv[1])
PY
}

for spec in "${FILES[@]}"; do
  IFS='|' read -r rel expect sha <<< "$spec"
  out="$DEST/$(basename "$rel")"
  url="$BASE/$rel"
  echo "[$(date '+%H:%M:%S')] === downloading $rel ($expect bytes) ==="
  # multiple small-range workers for speed; fall back to single stream
  aria2c -c -x 8 -s 8 -k 4M --file-allocation=none \
    --auto-file-renaming=false --allow-overwrite=true \
    --summary-interval=20 --console-log-level=warn \
    -d "$DEST" -o "$(basename "$rel")" "$url"
  rc=$?
  actual=$(size_of "$out")
  echo "[$(date '+%H:%M:%S')] aria2c rc=$rc size=$actual/"
  if [ "$actual" -ne "$expect" ]; then
    echo "[$(date '+%H:%M:%S')] size mismatch, single stream resume with curl"
    curl -L -C - -o "$out" "$url"
  fi
  actual=$(size_of "$out")
  got=$(hash_file "$out" 2>/dev/null || echo "")
  write_status
  if [ "$actual" -eq "$expect" ]; then
    if [ "$got" = "$sha" ]; then
      echo "[$(date '+%H:%M:%S')] OK $out sha256=$got"
    else
      echo "[$(date '+%H:%M:%S')] WARN sha256 mismatch got=$got want=$sha"
    fi
  else
    echo "[$(date '+%H:%M:%S')] FAILED size=$actual want=$expect"
  fi
done

# periodic progress monitor: append progress lines to progress.log every 60s for 2h
for i in $(seq 1 120); do
  write_status
  python3 - "$DEST/status.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
parts = []
for f in d["files"]:
    parts.append("%s %.2f%% (%d/%d)%s" % (f["path"].split("/")[-1], f["pct"], f["size"], f["expected"], " DONE" if f["done"] else ""))
print(d["updated"] + " | " + " | ".join(parts))
PY
  sleep 60
done 2>/dev/null
