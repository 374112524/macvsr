//! Download RelayVSR weights from Hugging Face mirror (kopper/RelayVSR) into
//! the unified models directory and optionally build W8A8 weights.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const REPO: &str = "kopper/RelayVSR";

struct RemoteFile {
    remote: &'static str,
    local: &'static str,
    expected: u64,
    min_ok: u64,
}

const FILES: &[RemoteFile] = &[
    RemoteFile {
        remote: "wan.safetensors",
        local: "generator_bf16.safetensors",
        expected: 10_066_399_024,
        min_ok: 9_500_000_000,
    },
    RemoteFile {
        remote: "flash.safetensors",
        local: "decoder_fp32.safetensors",
        expected: 127_759_784,
        min_ok: 120_000_000,
    },
];

fn endpoints() -> Vec<String> {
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

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn download_one(dir: &Path, f: &RemoteFile) -> Result<(), String> {
    let dest = dir.join(f.local);
    let existing = file_len(&dest);
    if existing >= f.min_ok {
        eprintln!(
            "[relay-download] {} already present ({:.1} MiB)",
            f.local,
            existing as f64 / 1_048_576.0
        );
        return Ok(());
    }
    let part = dir.join(format!("{}.part", f.local));
    let mut last_err = String::new();
    for base in endpoints() {
        let url = format!("{base}/{REPO}/resolve/main/{}", f.remote);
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
            .arg(&part)
            .arg(&url)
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
                        let got = file_len(&part);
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
        if status.success() {
            let got = file_len(&part);
            if got < f.min_ok {
                last_err = format!("{url}: downloaded size too small ({got} bytes)");
                eprintln!("[relay-download] {last_err}");
                continue;
            }
            fs::rename(&part, &dest)
                .map_err(|e| format!("rename {} to {}: {e}", part.display(), dest.display()))?;
            eprintln!(
                "[relay-download] {} ready ({:.1} MiB)",
                f.local,
                got as f64 / 1_048_576.0
            );
            return Ok(());
        }
        let _ = fs::remove_file(&part);
        last_err = format!("{url}: curl exit {:?}", status.code());
        eprintln!("[relay-download] {last_err}");
    }
    Err(format!(
        "failed to download {}: {last_err}",
        f.remote
    ))
}

pub fn download_relay_weights(dir: &Path, convert_w8: bool) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create weights dir {}: {e}", dir.display()))?;
    for f in FILES {
        download_one(dir, f)?;
    }
    if convert_w8 {
        let w8 = dir.join("generator_w8a8.safetensors");
        if file_len(&w8) >= 4_000_000_000 {
            eprintln!("[relay-download] generator_w8a8.safetensors already present");
        } else {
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
                return Err(format!(
                    "--make-w8 failed (exit {:?})",
                    status.code()
                ));
            }
        }
    }
    eprintln!("[relay-download] RelayVSR weights ready: {}", dir.display());
    Ok(())
}
