//! SeedVR2 model handle resolution, local cache lookup, and Hugging Face downloads.

use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    V3B,
    V7B,
    V7BSharp,
}

impl Variant {
    pub fn sharp(self) -> bool {
        matches!(self, Variant::V7BSharp)
    }
}

#[derive(Clone, Debug)]
enum Layout {
    Prepared,
    Official { dit_file: String },
    Comfy { dit_file: String },
}

#[derive(Clone, Debug)]
struct RepoPlan {
    repo: String,
    layout: Layout,
    sharp_hint: bool,
}

fn home() -> PathBuf {
    std::env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("/"))
}

pub fn expand_home(p: &str) -> PathBuf {
    if p == "~" {
        return home();
    }
    if let Some(rest) = p.strip_prefix("~/") {
        return home().join(rest);
    }
    PathBuf::from(p)
}

/// Unified model root shared by all three engines (RelayVSR / SeedVR2 / HQ4).
/// Defaults to `~/VSRStudio/models` unless `VSR_MODELS_DIR` is set.
pub fn models_root() -> PathBuf {
    if let Ok(v) = std::env::var("VSR_MODELS_DIR") {
        let t = v.trim();
        if !t.is_empty() {
            return expand_home(t);
        }
    }
    home().join("VSRStudio/models")
}

pub fn seedvr2_models_dir() -> PathBuf {
    models_root().join("SeedVR2")
}

pub fn default_model_dir() -> String {
    seedvr2_models_dir()
        .join("seedvr2-3b-8bit")
        .to_string_lossy()
        .into_owned()
}

fn endpoints() -> Vec<String> {
    if let Ok(ep) = std::env::var("HF_ENDPOINT") {
        let ep = ep.trim_end_matches('/').to_string();
        if !ep.is_empty() {
            return vec![ep];
        }
    }
    vec!["https://huggingface.co".to_string(), "https://hf-mirror.com".to_string()]
}

fn curl_ok(url: &str, timeout_secs: u32, out: Option<&Path>) -> bool {
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "-L", "--fail", "-m", &timeout_secs.to_string()]);
    if let Some(p) = out {
        cmd.arg("-o").arg(p);
    } else {
        cmd.arg("-o").arg("/dev/null");
    }
    cmd.arg(url);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

fn pick_endpoint(repo: &str) -> String {
    let eps = endpoints();
    for ep in &eps {
        let url = format!("{ep}/api/models/{repo}");
        if curl_ok(&url, 10, None) {
            return ep.clone();
        }
    }
    eps.last().cloned().unwrap_or_else(|| "https://hf-mirror.com".to_string())
}

fn hf_tree_files(endpoint: &str, repo: &str) -> Result<Vec<(String, u64)>, String> {
    let url = format!("{endpoint}/api/models/{repo}/tree/main?recursive=true");
    let tmp = std::env::temp_dir().join(format!("sv_hf_tree_{}_{}.json", std::process::id(), repo.replace('/', "_")));
    if !curl_ok(&url, 30, Some(&tmp)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed to list HF repo files: {repo} via {endpoint}"));
    }
    let bytes = fs::read(&tmp).map_err(|e| format!("read tree json: {e}"))?;
    let _ = fs::remove_file(&tmp);
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("parse HF tree json for {repo}: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = v.as_array() {
        for item in arr {
            if item.get("type").and_then(|t| t.as_str()) == Some("file") {
                if let Some(p) = item.get("path").and_then(|p| p.as_str()) {
                    let size = item.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
                    out.push((p.to_string(), size));
                }
            }
        }
    }
    Ok(out)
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
    Some(cols.get(3)?.parse::<u64>().ok()?.saturating_mul(1024))
}

fn require_space(dir: &Path, needed: u64, what: &str) -> Result<(), String> {
    if let Some(avail) = free_bytes(dir) {
        if avail < needed.saturating_add(512 * 1024 * 1024) {
            return Err(format!(
                "not enough disk space for {what}: need {:.2} GiB, available {:.2} GiB in {}",
                needed as f64 / 1_073_741_824.0,
                avail as f64 / 1_073_741_824.0,
                dir.display()
            ));
        }
        eprintln!(
            "[model] disk check: need {:.2} GiB, available {:.2} GiB",
            needed as f64 / 1_073_741_824.0,
            avail as f64 / 1_073_741_824.0
        );
    }
    Ok(())
}

fn index_weight_files(dir: &Path, sub: &str) -> Option<Vec<String>> {
    let idx_path = dir.join(sub).join("model.safetensors.index.json");
    if idx_path.exists() {
        let txt = fs::read_to_string(&idx_path).ok()?;
        let v: Value = serde_json::from_str(&txt).ok()?;
        let map = v.get("weight_map")?.as_object()?;
        let mut names: Vec<String> = map.values().filter_map(|x| x.as_str().map(|s| format!("{sub}/{s}"))).collect();
        names.sort();
        names.dedup();
        return Some(names);
    }
    None
}

fn prepared_files_local(dir: &Path) -> Option<(Vec<String>, Vec<String>)> {
    if let (Some(t), Some(v)) = (index_weight_files(dir, "transformer"), index_weight_files(dir, "vae")) {
        return Some((t, v));
    }
    // Single-file or unindexed transformer/vae subdirectories
    let collect_sub = |sub: &str| -> Vec<String> {
        let d = dir.join(sub);
        let mut out: Vec<String> = fs::read_dir(&d)
            .into_iter()
            .flat_map(|rd| rd.filter_map(|e| e.ok()))
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .filter_map(|p| p.strip_prefix(dir).ok().map(|r| r.to_string_lossy().into_owned()))
            .collect();
        out.sort();
        out
    };
    let ts = collect_sub("transformer");
    let vs = collect_sub("vae");
    if !ts.is_empty() && !vs.is_empty() {
        return Some((ts, vs));
    }
    None
}

fn is_complete(dir: &Path, layout: &Layout) -> bool {
    match layout {
        Layout::Prepared => {
            prepared_files_local(dir).is_some()
                || (dir.join("transformer.safetensors").exists() && dir.join("vae.safetensors").exists())
        }
        Layout::Official { dit_file } => dir.join(dit_file).exists() && dir.join("ema_vae.pth").exists(),
        Layout::Comfy { dit_file } => dir.join(dit_file).exists() && dir.join("ema_vae_fp16.safetensors").exists(),
    }
}

fn hf_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    home().join(".cache/huggingface/hub")
}

fn local_candidates(repo: &str) -> Vec<PathBuf> {
    let name = repo.split('/').next_back().unwrap_or(repo);
    let mut out = vec![
        seedvr2_models_dir().join(name),
        PathBuf::from("models").join(name),
        home().join("models").join(name),
    ];
    let cache_sub = hf_cache_dir().join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    if let Ok(rd) = fs::read_dir(&cache_sub) {
        let mut snaps: Vec<(std::time::SystemTime, PathBuf)> = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .map(|e| {
                let t = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                (t, e.path())
            })
            .collect();
        snaps.sort_by(|a, b| b.0.cmp(&a.0));
        out.extend(snaps.into_iter().map(|(_, p)| p));
    }
    out
}

fn find_local(plan: &RepoPlan) -> Option<PathBuf> {
    for dir in local_candidates(&plan.repo) {
        if dir.is_dir() && is_complete(&dir, &plan.layout) {
            return dir.canonicalize().ok().or(Some(dir));
        }
    }
    None
}

fn parse_official_remote_size(url: &str) -> Option<u64> {
    for _ in 0..3 {
        let out = Command::new("curl")
            .args(["-sS", "-L", "-m", "30", "-r", "0-0", "-D", "-", "-o", "/dev/null"])
            .arg(url)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let l = line.trim().to_ascii_lowercase();
            if let Some(cr) = l.strip_prefix("content-range:") {
                if let Some((_, tot)) = cr.split_once('/') {
                    if let Ok(n) = tot.trim().parse::<u64>() {
                        if n > 0 {
                            return Some(n);
                        }
                    }
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    None
}

fn download_one(url: &str, out: &Path) -> Result<(), String> {
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let remote_size = parse_official_remote_size(url);
    if let (Some(sz), Ok(md)) = (remote_size, fs::metadata(out)) {
        if md.len() == sz {
            return Ok(());
        }
    }
    let part_tmp = out.with_extension("stmp");
    if remote_size.is_none() {
        for attempt in 0..6 {
            let ok = Command::new("curl")
                .args(["-sS", "-L", "--fail", "-m", "1200", "-o"])
                .arg(&part_tmp)
                .arg(url)
                .stdin(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok && fs::metadata(&part_tmp).map(|m| m.len() > 0).unwrap_or(false) {
                fs::rename(&part_tmp, out).map_err(|e| format!("rename {}: {e}", out.display()))?;
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_secs(3 * (attempt + 1) as u64));
        }
        let _ = fs::remove_file(&part_tmp);
        return Err(format!("download failed: {url}"));
    }
    let size = remote_size.unwrap() as usize;
    if size < 16 * 1024 * 1024 {
        for attempt in 0..6 {
            let ok = Command::new("curl")
                .args(["-sS", "-L", "--fail", "-m", "300", "-o"])
                .arg(&part_tmp)
                .arg(url)
                .stdin(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok && fs::metadata(&part_tmp).map(|m| m.len() as usize).ok() == Some(size) {
                fs::rename(&part_tmp, out).map_err(|e| format!("rename {}: {e}", out.display()))?;
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_secs(2 * (attempt + 1) as u64));
        }
        let _ = fs::remove_file(&part_tmp);
        return Err(format!("small download failed: {url}"));
    }

    let tmpdir = PathBuf::from(format!("{}.parts", out.display()));
    fs::create_dir_all(&tmpdir).map_err(|e| format!("mkdir {}: {e}", tmpdir.display()))?;
    let workers = 12usize;
    let chunk = size.div_ceil(workers);
    let tasks: Vec<(usize, usize, usize)> = (0..workers)
        .filter_map(|i| {
            let s = i * chunk;
            let e = ((i + 1) * chunk).min(size).saturating_sub(1);
            if s <= e && s < size { Some((i, s, e)) } else { None }
        })
        .collect();
    let failures = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for &(i, s, e) in &tasks {
            let failures = &failures;
            let url = url.to_string();
            let part = tmpdir.join(format!("{i:03}"));
            let want = e - s + 1;
            scope.spawn(move || {
                for attempt in 0..5 {
                    let done = fs::metadata(&part).map(|m| m.len() as usize).ok() == Some(want);
                    if done {
                        return;
                    }
                    let _ = Command::new("curl")
                        .args(["-sS", "-L", "--fail", "-m", "1200", "--retry", "3", "-r", &format!("{s}-{e}"), "-o"])
                        .arg(&part)
                        .arg(&url)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    if fs::metadata(&part).map(|m| m.len() as usize).ok() == Some(want) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(3 * (attempt + 1) as u64));
                }
                failures.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            });
        }
    });
    if failures.load(std::sync::atomic::Ordering::SeqCst) != 0 {
        return Err(format!("one or more range parts failed for {url}"));
    }
    let mut w = fs::File::create(&part_tmp).map_err(|e| format!("create {}: {e}", part_tmp.display()))?;
    for &(i, _, _) in &tasks {
        let part = tmpdir.join(format!("{i:03}"));
        let data = fs::read(&part).map_err(|e| format!("read part {}: {e}", part.display()))?;
        w.write_all(&data).map_err(|e| format!("write concat: {e}"))?;
    }
    drop(w);
    if fs::metadata(&part_tmp).map(|m| m.len() as usize).ok() != Some(size) {
        return Err(format!("assembled size mismatch for {url}"));
    }
    fs::rename(&part_tmp, out).map_err(|e| format!("rename {}: {e}", out.display()))?;
    let _ = fs::remove_dir_all(&tmpdir);
    eprintln!("[model] downloaded {}", out.display());
    Ok(())
}

fn download_plan(plan: &RepoPlan) -> Result<PathBuf, String> {
    let name = plan.repo.split('/').next_back().unwrap_or(&plan.repo);
    let dest = seedvr2_models_dir().join(name);
    fs::create_dir_all(&dest).map_err(|e| format!("mkdir {}: {e}", dest.display()))?;
    let endpoint = pick_endpoint(&plan.repo);
    eprintln!("[model] fetching {} ({}) into {}", plan.repo, endpoint, dest.display());
    let tree = hf_tree_files(&endpoint, &plan.repo).unwrap_or_default();

    let mut rel_files: Vec<String> = Vec::new();
    match &plan.layout {
        Layout::Prepared => {
            for sub in ["transformer", "vae"] {
                let idx_rel = format!("{sub}/model.safetensors.index.json");
                if tree.is_empty() || tree.iter().any(|(p, _)| p == &idx_rel) {
                    download_one(&format!("{endpoint}/{}/resolve/main/{idx_rel}", plan.repo), &dest.join(&idx_rel))?;
                    let idx: Value = serde_json::from_slice(
                        &fs::read(dest.join(&idx_rel)).map_err(|e| format!("read index: {e}"))?,
                    )
                    .map_err(|e| format!("parse index: {e}"))?;
                    let map = idx.get("weight_map").and_then(|m| m.as_object()).ok_or("index missing weight_map")?;
                    let mut files: Vec<String> = map
                        .values()
                        .filter_map(|x| x.as_str().map(|s| format!("{sub}/{s}")))
                        .collect();
                    files.sort();
                    files.dedup();
                    rel_files.extend(files);
                } else {
                    let sub_files: Vec<String> = tree
                        .iter()
                        .filter(|(p, _)| p.starts_with(&format!("{sub}/")) && p.ends_with(".safetensors"))
                        .map(|(p, _)| p.clone())
                        .collect();
                    if sub_files.is_empty() {
                        return Err(format!("repo {} has no {sub} safetensors", plan.repo));
                    }
                    rel_files.extend(sub_files);
                }
            }
        }
        Layout::Official { dit_file } => {
            rel_files.push(dit_file.clone());
            rel_files.push("ema_vae.pth".to_string());
            if tree.iter().any(|(p, _)| p == "pos_emb.pt") {
                rel_files.push("pos_emb.pt".to_string());
            }
        }
        Layout::Comfy { dit_file } => {
            rel_files.push(dit_file.clone());
            rel_files.push("ema_vae_fp16.safetensors".to_string());
        }
    }
    let mut needed = 0u64;
    for rel in &rel_files {
        let out = dest.join(rel);
        let want = tree
            .iter()
            .find(|(p, _)| p == rel)
            .map(|(_, s)| *s)
            .unwrap_or(0);
        let have = fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        if want > 0 {
            needed = needed.saturating_add(want.saturating_sub(have));
        } else if have == 0 {
            needed = needed.saturating_add(64 * 1024 * 1024);
        }
    }
    if needed == 0 {
        needed = 4_600_000_000;
    }
    require_space(&dest, needed, &plan.repo)?;
    for rel in &rel_files {
        download_one(&format!("{endpoint}/{}/resolve/main/{rel}", plan.repo), &dest.join(rel))?;
    }
    if !is_complete(&dest, &plan.layout) {
        return Err(format!(
            "SeedVR2 model download incomplete in {} (missing required transformer/vae files)",
            dest.display()
        ));
    }
    eprintln!("[model] verified model files in {}", dest.display());
    Ok(dest)
}

fn official_plan(repo: &str, sharp: bool) -> RepoPlan {
    let dit_file = if repo.eq_ignore_ascii_case("ByteDance-Seed/SeedVR2-3B") {
        "seedvr2_ema_3b.pth"
    } else if sharp {
        "seedvr2_ema_7b_sharp.pth"
    } else {
        "seedvr2_ema_7b.pth"
    };
    RepoPlan {
        repo: repo.to_string(),
        layout: Layout::Official { dit_file: dit_file.to_string() },
        sharp_hint: sharp,
    }
}

fn prepared_plan(repo: &str, sharp_hint: bool) -> RepoPlan {
    RepoPlan { repo: repo.to_string(), layout: Layout::Prepared, sharp_hint }
}

fn plan_for(model: &str, quantize: Option<u32>, default_model: &str) -> Result<(Option<RepoPlan>, Option<PathBuf>), String> {
    if let Some(q) = quantize {
        if !matches!(q, 3 | 4 | 5 | 6 | 8) {
            return Err(format!("unsupported --quantize {q} (use 3, 4, 5, 6, or 8)"));
        }
    }
    let expanded = expand_home(model);
    if expanded.exists() && (model.starts_with('/') || model.starts_with("./") || model.starts_with("../") || model.starts_with("~") || expanded.is_dir() || model.ends_with(".safetensors")) {
        let dir = if expanded.is_dir() { expanded } else { expanded.parent().map(|p| p.to_path_buf()).unwrap_or(expanded) };
        return Ok((None, Some(dir)));
    }
    let lm = model.to_lowercase();
    if lm == "seedvr2" || lm == "seedvr2-3b" {
        let find_default = || -> Option<PathBuf> {
            for cand in [PathBuf::from(default_model), home().join("models").join("seedvr2-3b-8bit")] {
                if cand.is_dir() && is_complete(&cand, &Layout::Prepared) {
                    return Some(cand);
                }
            }
            None
        };
        if let Some(q) = quantize {
            if q == 8 {
                if let Some(def) = find_default() {
                    return Ok((None, Some(def)));
                }
                return Ok((Some(prepared_plan("AbstractFramework/seedvr2-3b-8bit", false)), None));
            }
            if q == 4 {
                return Ok((Some(prepared_plan("AbstractFramework/seedvr2-3b-4bit", false)), None));
            }
            return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-3B", false)), None));
        }
        if let Some(def) = find_default() {
            return Ok((None, Some(def)));
        }
        return Ok((Some(prepared_plan("AbstractFramework/seedvr2-3b-8bit", false)), None));
    }
    if lm == "seedvr2-7b" || lm == "bytedance-seed/seedvr2-7b" || lm == "bytedance-seed/seedvr2_7b" {
        if let Some(q) = quantize {
            if q == 4 || q == 8 {
                return Ok((Some(prepared_plan(&format!("AbstractFramework/seedvr2-7b-{q}bit"), false)), None));
            }
            return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-7B", false)), None));
        }
        if lm != "seedvr2-7b" {
            return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-7B", false)), None));
        }
        return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-7B", false)), None));
    }
    if lm == "seedvr2-7b-sharp" || lm == "seedvr2-7b-sharp-fp16" {
        return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-7B", true)), None));
    }
    if lm == "numz/seedvr2_comfyui" {
        return Ok((
            Some(RepoPlan {
                repo: "numz/SeedVR2_comfyui".to_string(),
                layout: Layout::Comfy { dit_file: "seedvr2_ema_3b_fp16.safetensors".to_string() },
                sharp_hint: false,
            }),
            None,
        ));
    }
    if lm.starts_with("abstractframework/seedvr2-3b-") || lm.starts_with("abstractframework/seedvr2-7b-") {
        return Ok((Some(prepared_plan(model, false)), None));
    }
    if lm.starts_with("bytedance-seed/seedvr2-3b") || lm.starts_with("bytedance-seed/seedvr2_3b") {
        if let Some(q) = quantize {
            if q == 4 || q == 8 {
                return Ok((Some(prepared_plan(&format!("AbstractFramework/seedvr2-3b-{q}bit"), false)), None));
            }
        }
        return Ok((Some(official_plan("ByteDance-Seed/SeedVR2-3B", false)), None));
    }
    if lm.contains('/') && lm.matches('/').count() == 1 {
        let lower_name = model.split('/').next_back().unwrap_or("").to_lowercase();
        let sharp = lower_name.contains("7b-sharp") || lower_name.contains("7b_sharp");
        let layout = if lower_name.ends_with("-4bit") || lower_name.ends_with("-8bit") {
            Layout::Prepared
        } else {
            Layout::Official {
                dit_file: if lower_name.contains("3b") { "seedvr2_ema_3b.pth" } else if sharp { "seedvr2_ema_7b_sharp.pth" } else { "seedvr2_ema_7b.pth" }.to_string(),
            }
        };
        return Ok((Some(RepoPlan { repo: model.to_string(), layout, sharp_hint: sharp }), None));
    }
    Err(format!("unsupported SeedVR2 model handle {model:?} (local path, seedvr2[-3b], seedvr2-7b, seedvr2-7b-sharp, org/repo HF id)"))
}

/// Resolve `--model` (+ optional `-q` bits) to a local model directory. Returns `(dir, sharp_hint)`.
pub fn resolve_model(model: &str, quantize: Option<u32>, default_model: &str) -> Result<(String, bool), String> {
    let (plan_opt, local_opt) = plan_for(model, quantize, default_model)?;
    if let Some(local) = local_opt {
        let sharp = local.file_name().and_then(|s| s.to_str()).map(|s| s.contains("7b-sharp") || s.contains("7b_sharp")).unwrap_or(false);
        return Ok((local.to_string_lossy().into_owned(), sharp));
    }
    let plan = plan_opt.unwrap();
    if let Some(dir) = find_local(&plan) {
        return Ok((dir.to_string_lossy().into_owned(), plan.sharp_hint));
    }
    // A prepared repo that is not local and official default for 3B: if -q unspecified, fall back to
    // local 8-bit dir only for bare aliases (already handled above). Download otherwise.
    let dir = download_plan(&plan)?;
    Ok((dir.to_string_lossy().into_owned(), plan.sharp_hint))
}

/// Sum model weight file sizes (root `.pth`/`.safetensors` plus `transformer/` and `vae/` shards)
/// for memory-budget planning.
pub fn weight_bytes_on_disk(model_dir: &str) -> u64 {
    let mut sum = 0u64;
    for sub in ["", "transformer", "vae"] {
        let dir = if sub.is_empty() { PathBuf::from(model_dir) } else { Path::new(model_dir).join(sub) };
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.filter_map(|e| e.ok()) {
                let p = e.path();
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                if (ext == "safetensors" || ext == "pth") && p.is_file() {
                    sum = sum.saturating_add(p.metadata().map(|m| m.len()).unwrap_or(0));
                }
            }
        }
    }
    sum
}
