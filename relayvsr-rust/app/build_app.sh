#!/bin/zsh
# 构建自包含 VSR Studio.app（RelayVSR + SeedVR2 + HQ4 三个单一 Rust 引擎 + SwiftUI 壳），并产出三种分发格式：
#   VSRStudio.dmg  — 拖入「应用程序」磁盘映像（主推，普通用户双击挂载即可安装）
#   VSRStudio.pkg  — 图形安装器（把 app 装到 /Applications，并装 /usr/local/bin/{relayvsr,relayvsr-mac,seedvr2,hq4,hq4-mac}）
#   VSRStudio.app.zip — 原始 app 压缩包（保留，便于脚本/CI）
set -euo pipefail

ROOT="${0:A:h:h}"
SRC="$ROOT/app"
DIST="$ROOT/dist"
APP="$DIST/VSRStudio.app"
BIN="$ROOT/../target/release/relayvsr-mac"
SEED_BIN="$ROOT/../target/release/seedvr2-mac"
HQ4_BIN="$ROOT/../target/release/hq4-mac"

echo "[1/8] cargo build --release (relayvsr-mac + seedvr2-mac + hq4-mac)"
(cd "$ROOT/.." && cargo build --release -p relayvsr-mac -p seedvr2-mac -p hq4-mac)

[[ -x $BIN ]] || { echo "missing $BIN" >&2; exit 1; }
[[ -x $SEED_BIN ]] || { echo "missing $SEED_BIN" >&2; exit 1; }
[[ -x $HQ4_BIN ]] || { echo "missing $HQ4_BIN" >&2; exit 1; }

echo "[2/8] create bundle"
rm -rf "$APP" "$DIST/RelayVSR.app"
rm -f "$DIST/RelayVSR.app.zip" "$DIST/RelayVSR.dmg" "$DIST/RelayVSR.pkg"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

echo "[3/8] compile SwiftUI shell"
swiftc -O -parse-as-library -target arm64-apple-macosx13.0 "$SRC/VSRStudioApp.swift" -o "$APP/Contents/MacOS/VSRStudio"

echo "[4/8] copy resources"
cp "$SRC/Info.plist" "$APP/Contents/Info.plist"
cp "$BIN" "$APP/Contents/MacOS/relayvsr-mac"
cp "$SEED_BIN" "$APP/Contents/MacOS/seedvr2-mac"
cp "$HQ4_BIN" "$APP/Contents/MacOS/hq4-mac"
cp "$SRC/README.txt" "$APP/Contents/Resources/README.txt"
chmod +x "$APP/Contents/MacOS/relayvsr-mac" "$APP/Contents/MacOS/seedvr2-mac" "$APP/Contents/MacOS/hq4-mac"

echo "[5/8] ad-hoc codesign"
codesign --force --deep --sign - "$APP" >/dev/null

echo "[6/8] zip"
rm -f "$DIST/VSRStudio.app.zip"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$DIST/VSRStudio.app.zip"

echo "[7/8] dmg (drag into Applications)"
STAGE="$DIST/.dmg-stage"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/VSRStudio.app"
ln -s /Applications "$STAGE/Applications"
rm -f "$DIST/VSRStudio.dmg"
hdiutil create -volname "VSR Studio" -srcfolder "$STAGE" -ov -format UDZO "$DIST/VSRStudio.dmg" >/dev/null
rm -rf "$STAGE"

echo "[8/8] pkg (installer: /Applications + /usr/local/bin CLI tools)"
PKGROOT="$DIST/.pkg-stage"
rm -rf "$PKGROOT"
mkdir -p "$PKGROOT/Applications" "$PKGROOT/usr/local/bin"
cp -R "$APP" "$PKGROOT/Applications/VSRStudio.app"
printf '%s\n' '#!/bin/zsh' 'exec /Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac "$@"' > "$PKGROOT/usr/local/bin/relayvsr"
printf '%s\n' '#!/bin/zsh' 'exec /Applications/VSRStudio.app/Contents/MacOS/relayvsr-mac "$@"' > "$PKGROOT/usr/local/bin/relayvsr-mac"
printf '%s\n' '#!/bin/zsh' 'exec /Applications/VSRStudio.app/Contents/MacOS/seedvr2-mac "$@"' > "$PKGROOT/usr/local/bin/seedvr2"
printf '%s\n' '#!/bin/zsh' 'exec /Applications/VSRStudio.app/Contents/MacOS/hq4-mac "$@"' > "$PKGROOT/usr/local/bin/hq4"
printf '%s\n' '#!/bin/zsh' 'exec /Applications/VSRStudio.app/Contents/MacOS/hq4-mac "$@"' > "$PKGROOT/usr/local/bin/hq4-mac"
chmod +x "$PKGROOT/usr/local/bin/relayvsr" "$PKGROOT/usr/local/bin/relayvsr-mac" "$PKGROOT/usr/local/bin/seedvr2" "$PKGROOT/usr/local/bin/hq4" "$PKGROOT/usr/local/bin/hq4-mac"
xattr -cr "$PKGROOT"
rm -f "$DIST/VSRStudio.pkg"
COPYFILE_DISABLE=1 pkgbuild --root "$PKGROOT" --identifier com.relayvsr.VSRStudio.pkg --version 1.0.0 --install-location / "$DIST/VSRStudio.pkg" >/dev/null
rm -rf "$PKGROOT"

echo "OK: $APP"
echo "OK: $DIST/VSRStudio.dmg"
echo "OK: $DIST/VSRStudio.pkg"
echo "OK: $DIST/VSRStudio.app.zip"
