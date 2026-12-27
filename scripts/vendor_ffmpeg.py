#!/usr/bin/env python3
"""Build vendor/ffmpeg-darwin-arm64.tar.gz from the local Homebrew ffmpeg.

Collects /opt/homebrew ffmpeg + ffprobe and every non-system dylib they load,
rewrites all Mach-O load paths to @loader_path relative paths, ad-hoc signs the
copies, verifies they run in isolation, and packs them as a relocatable tar.gz
embedded into relayvsr-mac, seedvr2-mac and hq4-mac.

Run from repo root:  python3 scripts/vendor_ffmpeg.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "vendor", "ffmpeg-darwin-arm64.tar.gz")
SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/", "/System/Volumes/")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def deps(path):
    out = run(["otool", "-L", path]).stdout
    result = []
    for line in out.splitlines()[1:]:
        m = re.match(r"\s+(\S+) \(", line)
        if not m:
            continue
        dep = m.group(1)
        if dep.startswith(SYSTEM_PREFIXES):
            continue
        if dep.startswith("@loader_path") or dep.startswith("@executable_path") or dep.startswith("@rpath"):
            continue
        result.append(dep)
    return result


def main():
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        sys.exit("ffmpeg / ffprobe not found in PATH")
    ffmpeg = os.path.realpath(ffmpeg)
    ffprobe = os.path.realpath(ffprobe)

    # Discover full lib closure.
    libs = {}
    stack = [ffmpeg, ffprobe]
    seen = set()
    while stack:
        p = stack.pop()
        rp = os.path.realpath(p)
        if rp in seen:
            continue
        seen.add(rp)
        if rp in (ffmpeg, ffprobe):
            stack.extend(deps(rp))
            continue
        base = os.path.basename(rp)
        libs[base] = rp
        stack.extend(deps(rp))

    tmp = tempfile.mkdtemp(prefix="rvs-ffmpeg-")
    try:
        os.makedirs(os.path.join(tmp, "bin"))
        os.makedirs(os.path.join(tmp, "lib"))
        bindir = os.path.join(tmp, "bin")
        libdir = os.path.join(tmp, "lib")

        shutil.copy2(ffmpeg, os.path.join(bindir, "ffmpeg"))
        shutil.copy2(ffprobe, os.path.join(bindir, "ffprobe"))
        for base, src in sorted(libs.items()):
            shutil.copy2(src, os.path.join(libdir, base))
        for d in (bindir, libdir):
            for name in os.listdir(d):
                os.chmod(os.path.join(d, name), 0o755)

        # Rewrite binary dependencies to @loader_path/../lib/<base>.
        for name in ("ffmpeg", "ffprobe"):
            target = os.path.join(bindir, name)
            for dep in deps(target):
                base = os.path.basename(os.path.realpath(dep))
                if base not in libs:
                    sys.exit(f"missing dylib {base} for {name}")
                run(["install_name_tool", "-change", dep,
                     f"@loader_path/../lib/{base}", target])
            run(["codesign", "--force", "--sign", "-", target])

        # Rewrite dylib dependencies to @loader_path/<base>, and set IDs.
        for base in sorted(libs):
            target = os.path.join(libdir, base)
            run(["install_name_tool", "-id", f"@rpath/{base}", target])
            for dep in deps(target):
                dbase = os.path.basename(os.path.realpath(dep))
                if dbase not in libs:
                    sys.exit(f"missing dylib {dbase} required by {base}")
                if dbase == base:
                    continue
                run(["install_name_tool", "-change", dep,
                     f"@loader_path/{dbase}", target])
            run(["codesign", "--force", "--sign", "-", target])

        # Verify isolated execution (no Homebrew paths remain).
        for name in ("ffmpeg", "ffprobe"):
            target = os.path.join(bindir, name)
            linked = run(["otool", "-L", target]).stdout
            bad = [ln for ln in linked.splitlines() if "/opt/homebrew" in ln or "/usr/local/" in ln]
            if bad:
                sys.exit(f"non-relocatable deps remain in {name}:\n" + "\n".join(bad))
            env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")}
            run([target, "-version"], env=env)

        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        tar_env = dict(os.environ, COPYFILE_DISABLE="1")
        subprocess.run([
            "tar", "-czf", OUT, "-C", tmp, "bin", "lib"
        ], check=True, env=tar_env)
        size = os.path.getsize(OUT)
        print(f"OK: {OUT} ({size / 1024 / 1024:.1f} MiB, {len(libs) + 2} files)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
