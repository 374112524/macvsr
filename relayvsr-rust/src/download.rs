//! Download RelayVSR weights into the unified models directory.
//!
//! Default: official Comfy-Org INT8 ConvRot weights (x4 or x2), ~5.3 GB per
//! scale, with exact-size + SHA-256 verification. Sources: HF mirror,
//! ModelScope, Hugging Face. No BF16 download and no `--make-w8` conversion.
//!
//! Legacy mode (`--download-legacy-bf16`): download kopper/RelayVSR BF16
//! generator (~10 GB) + FP32 decoder and build W8A8 locally (~15 GB peak),
//! removing BF16 afterwards unless `--download-keep-bf16` is given.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const REPO_LEGACY: &str = "kopper/RelayVSR";
const REPO_COMFY: &str = "Comfy-Org/RelayVSR";
const W8_EXPECTED_MIN: u64 = 4_000_000_000;
const W8_ESTIMATE: u64 = 5_300_000_000;
const SPACE_MARGIN: u64 = 512 * 1024 * 1024;
const PARALLEL_THRESHOLD: u64 = 64 * 1024 * 1024;
const PARALLEL_SEGMENTS: usize = 4;

struct RemoteFile {
    remote: &'static str,
    local: &'static str,
    expected: u64,
    sha256: Option<&'static str>,
    min_ok: u64,
}

const LEGACY_FILES: &[RemoteFile] = &[
    RemoteFile {
        remote: "wan.safetensors",
        local: "generator_bf16.safetensors",
        expected: 10_066_399_024,
        sha256: None,
        min_ok: 9_500_000_000,
    },
    RemoteFile {
        remote: "flash.safetensors",
        local: "decoder_fp32.safetensors",
        expected: 127_759_784,
        sha256: None,
        min_ok: 120_000_000,
    },
];

const INT8_X4_FILES: &[RemoteFile] = &[
    RemoteFile {
        remote: "diffusion_models/relayvsr_x4_int8_convrot.safetensors",
        local: "generator_x4_convrot.safetensors",
        expected: 5_164_179_952,
        sha256: Some("21303b3c5f9ab4e1fd3fe00df5dd2e0b343f0cf2e3d269e03a9872000a313a2e"),
        min_ok: 5_000_000_000,
    },
    RemoteFile {
        remote: "vae/relayvsr_flash_vae_x4_fp32.safetensors",
        local: "decoder_fp32.safetensors",
        expected: 127_759_784,
        sha256: Some("7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714"),
        min_ok: 120_000_000,
    },
];

const INT8_X2_FILES: &[RemoteFile] = &[
    RemoteFile {
        remote: "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
        local: "generator_x2_convrot.safetensors",
        expected: 5_163_295_248,
        sha256: Some("240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c"),
        min_ok: 5_000_000_000,
    },
    RemoteFile {
        remote: "vae/relayvsr_flash_vae_x2_fp32.safetensors",
        local: "decoder_fp32.safetensors",
        expected: 127_759_464,
        sha256: Some("b5bb0339acb5b52545911ea29a51b4c5b805776a779222b5a14591571f42e21c"),
        min_ok: 120_000_000,
    },
];

fn legacy_endpoints() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(v) = std::env::var("HF_ENDPOINT") {
        let t = v.trim().trim_end_matches('/');
        if !t.is_empty() {
            out.push(t.to_string());
        }
    }
    for base in ["https://hf-mirror.com", "https://huggingface.co"] {
        if !out.iter().any(|x| x == base) {
            out.push(base.to_string());
        }
    }
    out
}

fn comfy_urls(remote: &str) -> Vec<String> {
    let mut out = Vec::new();
    // ModelScope is much faster than hf-mirror in mainland China (4 streams
    // ~10 MB/s vs ~0.8 MB/s); keep HF_ENDPOINT / hf-mirror / HF as fallbacks.
    out.push(format!(
        "https://www.modelscope.cn/models/{REPO_COMFY}/resolve/master/{remote}"
    ));
    if let Ok(v) = std::env::var("HF_ENDPOINT") {
        let t = v.trim().trim_end_matches('/');
        if !t.is_empty() {
            out.push(format!("{t}/{REPO_COMFY}/resolve/main/{remote}"));
        }
    }
    out.push(format!("https://hf-mirror.com/{REPO_COMFY}/resolve/main/{remote}"));
    out.push(format!("https://huggingface.co/{REPO_COMFY}/resolve/main/{remote}"));
    let mut uniq = Vec::new();
    for u in out {
        if !uniq.contains(&u) {
            uniq.push(u);
        }
    }
    uniq
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn free_bytes(dir: &Path) -> Option<u64> {
    let mut probe = dir.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    let out = Command::new("df").arg("-Pk").arg(&probe).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    let avail_kb: u64 = cols.get(3)?.parse().ok()?;
    Some(avail_kb.saturating_mul(1024))
}

fn require_space(dir: &Path, needed: u64, what: &str) -> Result<(), String> {
    if let Some(avail) = free_bytes(dir) {
        if avail < needed.saturating_add(SPACE_MARGIN) {
            return Err(format!(
                "not enough disk space for {what}: need {:.2} GiB, available {:.2} GiB in {}. Free space or choose another --weights directory.",
                needed as f64 / 1_073_741_824.0,
                avail as f64 / 1_073_741_824.0,
                dir.display()
            ));
        }
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let out = Command::new("shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run shasum: {e}"))?;
    if !out.status.success() {
        return Err(format!("shasum failed for {}", path.display()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let hash = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if hash.len() != 64 {
        return Err(format!("bad shasum output for {}", path.display()));
    }
    Ok(hash)
}

fn verify_existing(path: &Path, f: &RemoteFile) -> bool {
    if file_len(path) != f.expected {
        return false;
    }
    match f.sha256 {
        None => true,
        Some(want) => match sha256_file(path) {
            Ok(got) => got == want,
            Err(e) => {
                eprintln!("[relay-download] warning: {e}");
                true
            }
        },
    }
}

fn curl_download(url: &str, part: &Path, f: &RemoteFile) -> Result<(), String> {
    eprintln!("[relay-download] fetching {url}");
    let mut child = Command::new("curl")
        .args([
            "-fL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-C",
            "-",
            "-sS",
            "-o",
        ])
        .arg(part)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("cannot run curl: {e}"))?;
    let mut next_report = Instant::now() + Duration::from_secs(2);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= next_report {
                    let got = file_len(part);
                    eprintln!(
                        "[relay-download] {}: {:.1}/{:.1} MiB ({:.0}%)",
                        f.local,
                        got as f64 / 1_048_576.0,
                        f.expected as f64 / 1_048_576.0,
                        (got as f64 * 100.0 / f.expected as f64).min(100.0)
                    );
                    next_report = Instant::now() + Duration::from_secs(2);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            Err(e) => return Err(format!("curl wait failed: {e}")),
        }
    };
    if !status.success() {
        return Err(format!("{url}: curl exit {:?}", status.code()));
    }
    let got = file_len(part);
    if got != f.expected {
        return Err(format!(
            "{url}: size mismatch after download (got {got} bytes, expected {})",
            f.expected
        ));
    }
    Ok(())
}

fn seg_paths(part: &Path) -> Vec<std::path::PathBuf> {
    (0..PARALLEL_SEGMENTS)
        .map(|i| {
            let mut s = part.as_os_str().to_os_string();
            s.push(format!(".seg{i}"));
            std::path::PathBuf::from(s)
        })
        .collect()
}

fn seg_ranges(expected: u64) -> Vec<(u64, u64)> {
    let n = PARALLEL_SEGMENTS as u64;
    let chunk = expected.div_ceil(n);
    (0..n)
        .map(|i| {
            let start = i * chunk;
            let end = ((i + 1) * chunk).min(expected);
            (start, end)
        })
        .filter(|(s, e)| e > s)
        .collect()
}

/// Multi-connection range download (4 segments). ModelScope throttles a
/// single stream to ~2 MB/s in mainland China while 4 streams reach ~10 MB/s.
/// Segments live next to the `.part` file and are concatenated once complete;
/// requires ~2x file size free space, otherwise the caller uses single-stream.
fn download_parallel(url: &str, part: &Path, f: &RemoteFile) -> Result<(), String> {
    eprintln!("[relay-download] fetching {url} (4 parallel ranges)");
    let ranges = seg_ranges(f.expected);
    let segs = seg_paths(part);
    let mut children: Vec<(usize, std::process::Child, u64, u64, u64)> = Vec::new();
    for (i, (start, end)) in ranges.iter().enumerate() {
        let total = end - start;
        let sp = &segs[i];
        let have = file_len(sp);
        if have == total {
            continue;
        }
        if have > total {
            let _ = fs::remove_file(sp);
        }
        let have = file_len(sp);
        let from = *start + have;
        let to = *end - 1;
        let range = format!("{from}-{to}");
        let out = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(sp)
            .map_err(|e| format!("open {}: {e}", sp.display()))?;
        let child = Command::new("curl")
            .args([
                "-fL",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "-sS",
                "-r",
                &range,
            ])
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::from(out))
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot run curl: {e}"))?;
        children.push((i, child, *start, *end, total));
    }
    let mut next_report = Instant::now() + Duration::from_secs(2);
    let mut failed: Option<String> = None;
    while !children.is_empty() {
        let mut still = Vec::new();
        for (i, mut child, start, end, total) in children.drain(..) {
            match child.try_wait() {
                Ok(Some(st)) => {
                    if !st.success() {
                        failed = Some(format!(
                            "{url}: segment {i} curl exit {:?}",
                            st.code()
                        ));
                    }
                }
                Ok(None) => still.push((i, child, start, end, total)),
                Err(e) => {
                    failed = Some(format!("{url}: curl wait failed: {e}"));
                }
            }
        }
        children = still;
        if failed.is_some() {
            for (_, mut child, _, _, _) in children.drain(..) {
                let _ = child.kill();
                let _ = child.wait();
            }
            break;
        }
        if !children.is_empty() && Instant::now() >= next_report {
            let mut got = 0u64;
            for (i, (start, end)) in ranges.iter().enumerate() {
                let _ = (start, end);
                got = got.saturating_add(file_len(&segs[i]).min(end - start));
            }
            eprintln!(
                "[relay-download] {}: {:.1}/{:.1} MiB ({:.0}%)",
                f.local,
                got as f64 / 1_048_576.0,
                f.expected as f64 / 1_048_576.0,
                (got as f64 * 100.0 / f.expected as f64).min(100.0)
            );
            next_report = Instant::now() + Duration::from_secs(2);
        }
        if !children.is_empty() {
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }
    for (i, (start, end)) in ranges.iter().enumerate() {
        let want = end - start;
        let got = file_len(&segs[i]);
        if got != want {
            return Err(format!(
                "{url}: segment {i} size mismatch (got {got}, want {want})"
            ));
        }
    }
    // Concatenate segments into `.part`.
    let mut out = fs::File::create(part)
        .map_err(|e| format!("create {}: {e}", part.display()))?;
    for i in 0..ranges.len() {
        let mut src = fs::File::open(&segs[i])
            .map_err(|e| format!("open {}: {e}", segs[i].display()))?;
        std::io::copy(&mut src, &mut out)
            .map_err(|e| format!("append segment {i}: {e}"))?;
    }
    drop(out);
    for sp in &segs {
        let _ = fs::remove_file(sp);
    }
    let got = file_len(part);
    if got != f.expected {
        return Err(format!(
            "{url}: size mismatch after download (got {got} bytes, expected {})",
            f.expected
        ));
    }
    Ok(())
}

fn download_one(dir: &Path, f: &RemoteFile, urls: &[String]) -> Result<(), String> {
    let dest = dir.join(f.local);
    let existing = file_len(&dest);
    if existing == f.expected {
        if verify_existing(&dest, f) {
            eprintln!(
                "[relay-download] {} already present and verified ({:.1} MiB)",
                f.local,
                existing as f64 / 1_048_576.0
            );
            return Ok(());
        }
        eprintln!(
            "[relay-download] {} exists but checksum mismatch; removing",
            f.local
        );
        fs::remove_file(&dest).map_err(|e| format!("remove corrupt {}: {e}", dest.display()))?;
    } else if existing != 0 {
        eprintln!(
            "[relay-download] {} has unexpected size {} bytes (expected {}); removing",
            f.local, existing, f.expected
        );
        fs::remove_file(&dest).map_err(|e| format!("remove corrupt {}: {e}", dest.display()))?;
    }
    let part = dir.join(format!("{}.part", f.local));
    if file_len(&part) > f.expected {
        let _ = fs::remove_file(&part);
    }
    let mut remaining = f.expected.saturating_sub(file_len(&part));
    let parallel = f.expected >= PARALLEL_THRESHOLD
        && free_bytes(dir).map_or(false, |avail| {
            avail >= remaining.saturating_add(f.expected).saturating_add(SPACE_MARGIN)
        });
    if parallel && file_len(&part) != 0 && file_len(&part) != f.expected {
        // Incomplete single-stream partial; restart with segments.
        let _ = fs::remove_file(&part);
        remaining = f.expected;
    }
    require_space(dir, remaining, f.local)?;
    let mut last_err = String::new();
    for url in urls {
        let res = if parallel {
            download_parallel(url, &part, f)
        } else {
            curl_download(url, &part, f)
        };
        match res {
            Ok(()) => {
                if let Some(want) = f.sha256 {
                    match sha256_file(&part) {
                        Ok(got) if got == want => {}
                        Ok(got) => {
                            last_err = format!("{url}: sha256 mismatch (got {got}, want {want})");
                            eprintln!("[relay-download] {last_err}");
                            let _ = fs::remove_file(&part);
                            continue;
                        }
                        Err(e) => {
                            last_err = format!("{url}: {e}");
                            let _ = fs::remove_file(&part);
                            continue;
                        }
                    }
                }
                fs::rename(&part, &dest).map_err(|e| {
                    format!("rename {} to {}: {e}", part.display(), dest.display())
                })?;
                eprintln!(
                    "[relay-download] {} ready and verified ({:.1} MiB)",
                    f.local,
                    f.expected as f64 / 1_048_576.0
                );
                return Ok(());
            }
            Err(e) => {
                last_err = e;
                eprintln!("[relay-download] {last_err} (partial file kept for resume)");
                if file_len(&part) > f.expected {
                    let _ = fs::remove_file(&part);
                }
            }
        }
    }
    Err(format!("failed to download {}: {last_err}", f.local))
}

fn cleanup_bf16(dir: &Path, keep: bool) {
    let bf16 = dir.join("generator_bf16.safetensors");
    let part = dir.join("generator_bf16.safetensors.part");
    let _ = fs::remove_file(&part);
    if keep {
        if bf16.is_file() {
            eprintln!("[relay-download] keeping generator_bf16.safetensors (--download-keep-bf16)");
        }
        return;
    }
    if bf16.is_file() {
        let len = file_len(&bf16);
        match fs::remove_file(&bf16) {
            Ok(()) => eprintln!(
                "[relay-download] removed generator_bf16.safetensors (freed {:.1} GiB); W8A8 is ready. Use --download-keep-bf16 if you need --gen bf16.",
                len as f64 / 1_073_741_824.0
            ),
            Err(e) => eprintln!(
                "[relay-download] warning: could not remove generator_bf16.safetensors: {e}"
            ),
        }
    }
}

fn download_int8(dir: &Path, scale: u32) -> Result<(), String> {
    let files = if scale == 2 {
        INT8_X2_FILES
    } else {
        INT8_X4_FILES
    };
    let mut needed = 0u64;
    for f in files {
        let have = file_len(&dir.join(f.local));
        let part = file_len(&dir.join(format!("{}.part", f.local)));
        if have != f.expected {
            needed = needed.saturating_add(f.expected.saturating_sub(part));
        }
    }
    require_space(dir, needed, "RelayVSR INT8 weights")?;
    if let Some(avail) = free_bytes(dir) {
        eprintln!(
            "[relay-download] source: {REPO_COMFY} (INT8 ConvRot x{scale}), disk check: need {:.2} GiB, available {:.2} GiB",
            needed as f64 / 1_073_741_824.0,
            avail as f64 / 1_073_741_824.0
        );
    }
    for f in files {
        let urls = comfy_urls(f.remote);
        download_one(dir, f, &urls)?;
    }
    eprintln!("[relay-download] RelayVSR INT8 x{scale} weights ready: {}", dir.display());
    Ok(())
}

fn download_legacy(dir: &Path, convert_w8: bool, keep_bf16: bool) -> Result<(), String> {
    let w8 = dir.join("generator_w8a8.safetensors");
    let have_w8 = file_len(&w8) >= W8_EXPECTED_MIN;
    let mut needed = 0u64;
    for f in LEGACY_FILES {
        let existing = file_len(&dir.join(f.local));
        if existing != f.expected {
            let part = file_len(&dir.join(format!("{}.part", f.local)));
            needed = needed.saturating_add(f.expected.saturating_sub(part));
        }
    }
    if convert_w8 && !have_w8 {
        needed = needed.saturating_add(W8_ESTIMATE);
    }
    require_space(dir, needed, "RelayVSR BF16 weights")?;
    if let Some(avail) = free_bytes(dir) {
        eprintln!(
            "[relay-download] source: {REPO_LEGACY} (BF16), disk check: need {:.2} GiB, available {:.2} GiB",
            needed as f64 / 1_073_741_824.0,
            avail as f64 / 1_073_741_824.0
        );
    }
    for f in LEGACY_FILES {
        let urls: Vec<String> = legacy_endpoints()
            .into_iter()
            .map(|b| format!("{b}/{REPO_LEGACY}/resolve/main/{}", f.remote))
            .collect();
        download_one(dir, f, &urls)?;
    }
    if convert_w8 {
        if file_len(&w8) >= W8_EXPECTED_MIN {
            eprintln!("[relay-download] generator_w8a8.safetensors already present");
        } else {
            require_space(dir, W8_ESTIMATE, "W8A8 conversion")?;
            eprintln!("[relay-download] building generator_w8a8.safetensors (CPU/GPU quantize)...");
            let exe = std::env::current_exe()
                .map_err(|e| format!("cannot locate current executable: {e}"))?;
            let status = Command::new(&exe)
                .arg("--make-w8")
                .arg(dir)
                .stdin(Stdio::null())
                .status()
                .map_err(|e| format!("cannot run --make-w8: {e}"))?;
            if !status.success() {
                return Err(format!("--make-w8 failed (exit {:?})", status.code()));
            }
        }
        if file_len(&w8) < W8_EXPECTED_MIN {
            return Err(format!("W8A8 output missing or truncated: {}", w8.display()));
        }
        cleanup_bf16(dir, keep_bf16);
    }
    eprintln!("[relay-download] RelayVSR BF16 weights ready: {}", dir.display());
    Ok(())
}

pub fn download_relay_weights(
    dir: &Path,
    scale: u32,
    legacy_bf16: bool,
    convert_w8: bool,
    keep_bf16: bool,
) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create weights dir {}: {e}", dir.display()))?;
    if legacy_bf16 {
        if scale == 2 {
            return Err("--download-legacy-bf16 only supports x4; use default INT8 mode for --scale 2".into());
        }
        download_legacy(dir, convert_w8, keep_bf16)
    } else {
        if convert_w8 && !keep_bf16 {
            // Accepted for CLI compatibility; INT8 mode needs no conversion.
        }
        download_int8(dir, scale)
    }
}
