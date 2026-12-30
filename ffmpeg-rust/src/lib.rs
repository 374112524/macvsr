//! Embedded, relocatable ffmpeg / ffprobe for the three VSR CLIs.
//!
//! `vendor/ffmpeg-darwin-arm64.tar.gz` contains Homebrew ffmpeg + ffprobe with
//! all non-system dylibs rewritten to `@loader_path` paths and ad-hoc signed.
//! The archive is compiled into each binary; on first use it is extracted once
//! to `~/Library/Caches/VSRStudio/ffmpeg-<content-hash>/` and reused by all
//! three tools (or set `VSR_FFMPEG_CACHE_DIR` to override).

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[cfg(feature = "embed")]
const ARCHIVE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../vendor/ffmpeg-darwin-arm64.tar.gz"
));

static EXTRACTED: OnceLock<Result<PathBuf, String>> = OnceLock::new();

#[cfg(feature = "embed")]
fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cache_root() -> PathBuf {
    if let Some(v) = env::var_os("VSR_FFMPEG_CACHE_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    home.join("Library/Caches/VSRStudio")
}

fn cleanup(path: &Path) {
    let _ = fs::remove_dir_all(path);
    let _ = fs::remove_file(path);
}

#[cfg(not(feature = "embed"))]
fn extract_archive() -> Result<PathBuf, String> {
    Err("ffmpeg-embed was built without the embedded archive; set VSR_FFMPEG_DIR or place ffmpeg next to the app Resources".to_string())
}

#[cfg(feature = "embed")]
fn extract_archive() -> Result<PathBuf, String> {
    let hash = fnv1a64(ARCHIVE);
    let root = cache_root();
    let dir = root.join(format!("ffmpeg-{hash:016x}"));
    let ff = dir.join("bin/ffmpeg");
    let fp = dir.join("bin/ffprobe");
    if ff.is_file() && fp.is_file() {
        return Ok(dir);
    }
    fs::create_dir_all(&root)
        .map_err(|e| format!("cannot create ffmpeg cache {}: {e}", root.display()))?;
    let pid = std::process::id();
    let tmp = root.join(format!(".ffmpeg-{hash:016x}-{pid}.tmp"));
    if tmp.exists() {
        let _ = fs::remove_dir_all(&tmp);
    }
    fs::create_dir_all(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let archive_path = root.join(format!(".ffmpeg-{hash:016x}-{pid}.tar.gz"));
    if let Err(e) = fs::write(&archive_path, ARCHIVE) {
        cleanup(&tmp);
        return Err(format!("cannot write {}: {e}", archive_path.display()));
    }
    let out = Command::new("/usr/bin/tar")
        .args(["-xzf"])
        .arg(&archive_path)
        .arg("-C")
        .arg(&tmp)
        .output();
    let _ = fs::remove_file(&archive_path);
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            cleanup(&tmp);
            return Err(format!("cannot run /usr/bin/tar: {e}"));
        }
    };
    if !out.status.success() {
        cleanup(&tmp);
        return Err(format!(
            "embedded ffmpeg extract failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    for rel in ["bin/ffmpeg", "bin/ffprobe"] {
        let p = tmp.join(rel);
        let meta = fs::metadata(&p).map_err(|e| format!("missing {}: {e}", p.display()))?;
        let mut perm = meta.permissions();
        perm.set_mode(0o755);
        fs::set_permissions(&p, perm)
            .map_err(|e| format!("chmod {} failed: {e}", p.display()))?;
    }
    match fs::rename(&tmp, &dir) {
        Ok(()) => Ok(dir),
        Err(_) if ff.is_file() && fp.is_file() => {
            let _ = fs::remove_dir_all(&tmp);
            Ok(dir)
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp);
            Err(format!("cannot install ffmpeg cache at {}: {e}", dir.display()))
        }
    }
}

fn ensure_dir() -> Result<&'static Path, String> {
    match EXTRACTED.get_or_init(extract_archive) {
        Ok(p) => Ok(p.as_path()),
        Err(e) => Err(e.clone()),
    }
}

fn shared_dir() -> Option<PathBuf> {
    if let Some(v) = env::var_os("VSR_FFMPEG_DIR") {
        if !v.is_empty() {
            let p = PathBuf::from(v);
            if p.join("bin/ffmpeg").is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(macos) = exe.parent() {
            // VSRStudio.app/Contents/MacOS/<tool> -> Contents/Resources/ffmpeg
            if let Some(contents) = macos.parent() {
                let p = contents.join("Resources/ffmpeg");
                if p.join("bin/ffmpeg").is_file() && p.join("bin/ffprobe").is_file() {
                    return Some(p);
                }
            }
            let p = macos.join("ffmpeg");
            if p.join("bin/ffmpeg").is_file() && p.join("bin/ffprobe").is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub fn tool_path(name: &str) -> Result<PathBuf, String> {
    if name != "ffmpeg" && name != "ffprobe" {
        return Err(format!("unknown embedded tool: {name}"));
    }
    if let Some(dir) = shared_dir() {
        let p = dir.join("bin").join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    let dir = ensure_dir()?;
    let p = dir.join("bin").join(name);
    if p.is_file() {
        Ok(p)
    } else {
        Err(format!("embedded {name} missing at {}", p.display()))
    }
}

fn system_fallback(name: &str) -> String {
    for cand in [
        format!("/opt/homebrew/bin/{name}"),
        format!("/opt/local/bin/{name}"),
        format!("/usr/local/bin/{name}"),
    ] {
        if Path::new(&cand).is_file() {
            return cand;
        }
    }
    name.to_string()
}

/// Resolve a tool: explicit env override(s) first, then embedded ffmpeg/ffprobe,
/// then a system fallback if extraction somehow fails.
pub fn find_tool(name: &str, env_keys: &[&str]) -> String {
    for key in env_keys {
        if let Ok(v) = env::var(key) {
            let t = v.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    match tool_path(name) {
        Ok(p) => p.to_string_lossy().into_owned(),
        Err(e) => {
            eprintln!("[ffmpeg-embed] {e}; falling back to system {name}");
            system_fallback(name)
        }
    }
}
