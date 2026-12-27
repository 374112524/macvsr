use serde_json::Value;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MFLUX_VERSION: &str = "0.38.0";

pub fn mflux_usage_text() -> &'static str {
    include_str!("mflux_usage.txt")
}

pub fn cli_print(msg: &str, json_events: bool, error: bool) {
    if json_events || error {
        eprintln!("{msg}");
        let _ = std::io::stderr().flush();
    } else {
        println!("{msg}");
        let _ = std::io::stdout().flush();
    }
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) >= 0x7f => {
                let code = c as u32;
                if code > 0xffff {
                    let v = code - 0x10000;
                    let hi = 0xd800 + ((v >> 10) & 0x3ff);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
                } else {
                    out.push_str(&format!("\\u{:04x}", code));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(v: &Value, indent: Option<usize>, sort_keys: bool, level: usize, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_json_string(out, s),
        Value::Array(arr) => {
            if arr.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                if let Some(n) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(n * (level + 1)));
                }
                write_json(item, indent, sort_keys, level + 1, out);
            }
            if let Some(n) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(n * level));
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut keys: Vec<&String> = map.keys().collect();
            if sort_keys {
                keys.sort();
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                if let Some(n) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(n * (level + 1)));
                }
                write_json_string(out, k);
                out.push_str(": ");
                write_json(&map[k.as_str()], indent, sort_keys, level + 1, out);
            }
            if let Some(n) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(n * level));
            }
            out.push('}');
        }
    }
}

/// Match Python `json.dumps(..., ensure_ascii=True)` separators for default and indent modes.
pub fn py_json_dumps(v: &Value, indent: Option<usize>, sort_keys: bool) -> String {
    let mut s = String::new();
    write_json(v, indent, sort_keys, 0, &mut s);
    s
}

pub fn created_at_now() -> String {
    unsafe {
        let mut tv: libc::timeval = std::mem::zeroed();
        libc::gettimeofday(&mut tv, std::ptr::null_mut());
        let secs = tv.tv_sec;
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&secs, &mut tm);
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
            tv.tv_usec
        )
    }
}

fn darwin_version_string() -> String {
    unsafe {
        let mut uts: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut uts) == 0 {
            let rel = std::ffi::CStr::from_ptr(uts.release.as_ptr())
                .to_string_lossy()
                .into_owned();
            let major = rel.split('.').next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(25);
            let mac_ver = major.saturating_sub(19);
            return format!("macOS-{}-arm64-arm-64bit-Mach-O", mac_ver);
        }
    }
    "macOS-arm64".to_string()
}

fn current_rss_bytes() -> u64 {
    let pid = std::process::id().to_string();
    if let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
    {
        if let Ok(s) = String::from_utf8(out.stdout) {
            if let Ok(kb) = s.trim().parse::<u64>() {
                return kb * 1024;
            }
        }
    }
    0
}

fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            return ru.ru_maxrss as u64;
        }
    }
    0
}

pub fn runtime_memory_snapshot(phase: &str) -> Value {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    serde_json::json!({
        "phase": phase,
        "timestamp": ts,
        "pid": std::process::id(),
        "platform": darwin_version_string(),
        "synchronized": false,
        "mlx_active_memory_bytes": 0u64,
        "mlx_peak_memory_bytes": 0u64,
        "mlx_cache_memory_bytes": 0u64,
        "process_rss_bytes": current_rss_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
        "darwin_physical_footprint_bytes": 0u64,
        "errors": {},
        "darwin_peak_physical_footprint_bytes": 0u64,
    })
}

pub fn build_exif_tiff(meta: &Value) -> Vec<u8> {
    let mut uc = b"ASCII\0\0\0".to_vec();
    uc.extend_from_slice(py_json_dumps(meta, None, false).as_bytes());
    let mut t = Vec::with_capacity(40 + uc.len());
    t.extend_from_slice(b"MM\x00*");
    t.extend_from_slice(&8u32.to_be_bytes());
    // IFD0 at offset 8
    t.extend_from_slice(&1u16.to_be_bytes());
    t.extend_from_slice(&0x8769u16.to_be_bytes());
    t.extend_from_slice(&4u16.to_be_bytes());
    t.extend_from_slice(&1u32.to_be_bytes());
    t.extend_from_slice(&26u32.to_be_bytes());
    t.extend_from_slice(&0u32.to_be_bytes());
    // ExifIFD at offset 26
    t.extend_from_slice(&1u16.to_be_bytes());
    t.extend_from_slice(&0x9286u16.to_be_bytes());
    t.extend_from_slice(&7u16.to_be_bytes());
    t.extend_from_slice(&(uc.len() as u32).to_be_bytes());
    t.extend_from_slice(&40u32.to_be_bytes());
    t.extend_from_slice(&uc);
    t
}

pub fn build_exif_bytes(meta: &Value) -> Vec<u8> {
    let mut out = b"Exif\0\0".to_vec();
    out.extend_from_slice(&build_exif_tiff(meta));
    out
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub fn xmp_packet(meta: &Value) -> String {
    let prompt = meta.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let prompt_escaped = xml_escape(prompt);
    let version = meta.get("mflux_version").and_then(|v| v.as_str()).unwrap_or("unknown");
    let model_name = meta
        .get("model_config")
        .filter(|v| !v.is_null())
        .or_else(|| meta.get("model"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let mut xmp = format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
<rdf:Description rdf:about=\"\"\n\
    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
    xmlns:photoshop=\"http://ns.adobe.com/photoshop/1.0/\"\n\
    xmlns:mflux=\"http://ns.mflux.ai/1.0/\">\n\
    <dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{prompt_escaped}</rdf:li></rdf:Alt></dc:description>\n\
    <dc:creator><rdf:Seq><rdf:li>MFLUX</rdf:li></rdf:Seq></dc:creator>\n\
    <dc:rights><rdf:Alt><rdf:li xml:lang=\"x-default\">AI Generated Content</rdf:li></rdf:Alt></dc:rights>\n\
    <xmp:CreatorTool>MFLUX {version}</xmp:CreatorTool>\n\
    <photoshop:Category>ART</photoshop:Category>\n\
    <photoshop:Credit>Generated by MFLUX</photoshop:Credit>"
    );
    if let Some(seed) = meta.get("seed") {
        xmp.push_str(&format!("\n    <mflux:seed>{seed}</mflux:seed>"));
    }
    if let Some(steps) = meta.get("steps") {
        xmp.push_str(&format!("\n    <mflux:steps>{steps}</mflux:steps>"));
    }
    if let Some(g) = meta.get("guidance") {
        xmp.push_str(&format!("\n    <mflux:guidance>{g}</mflux:guidance>"));
    }
    if !model_name.is_empty() {
        xmp.push_str(&format!("\n    <mflux:model>{model_name}</mflux:model>"));
    }
    if let Some(gts) = meta.get("generation_time_seconds") {
        xmp.push_str(&format!("\n    <mflux:generationTimeSeconds>{gts}</mflux:generationTimeSeconds>"));
    }
    xmp.push_str("\n</rdf:Description>\n</rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>");
    xmp
}

pub fn build_iptc_binary(meta: &Value) -> Vec<u8> {
    let prompt = meta.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let guidance = meta.get("guidance").map(|v| v.to_string()).unwrap_or_else(|| "1.0".into());
    let seed_str = meta.get("seed").map(|v| v.to_string()).unwrap_or_else(|| "0".into());
    let steps_str = meta.get("steps").map(|v| v.to_string()).unwrap_or_else(|| "1".into());
    let model_name = meta
        .get("model_config")
        .filter(|v| !v.is_null())
        .or_else(|| meta.get("model"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let mut entries: Vec<(u8, Vec<u8>)> = Vec::new();
    let pb = prompt.as_bytes();
    entries.push((120, pb[..pb.len().min(2000)].to_vec()));
    let p50: String = prompt.chars().take(50).collect();
    entries.push((5, format!("AI: {p50}...").into_bytes()));
    let p80: String = prompt.chars().take(80).collect();
    entries.push((105, format!("AI Generated: {p80}...").into_bytes()));
    entries.push((80, b"MFLUX".to_vec()));
    entries.push((85, b"AI Artist".to_vec()));
    entries.push((15, b"ART".to_vec()));
    entries.push((110, b"Generated by MFLUX".to_vec()));
    entries.push((115, b"AI Generation".to_vec()));
    entries.push((116, b"AI Generated Content".to_vec()));
    entries.push((118, b"AI Generated using MFLUX".to_vec()));
    entries.push((103, b"AI".to_vec()));
    entries.push((122, format!("Seed: {seed_str}").into_bytes()));
    if !model_name.is_empty() {
        entries.push((90, format!("Model: {model_name}").into_bytes()));
    }
    entries.push((101, format!("Steps:{steps_str} CFG:{guidance}").into_bytes()));
    let mut keywords = vec!["AI".to_string(), "Generated".to_string(), "MFLUX".to_string()];
    if meta.get("seed").is_some() {
        keywords.push(format!("seed-{seed_str}"));
    }
    if meta.get("steps").is_some() {
        keywords.push(format!("steps-{steps_str}"));
    }
    if meta.get("guidance").is_some() {
        keywords.push(format!("guidance-{guidance}"));
    }
    if !model_name.is_empty() {
        keywords.push(format!("model-{model_name}"));
    }
    entries.push((25, keywords.join(";").into_bytes()));

    let mut out = Vec::new();
    for (tag, val) in entries {
        if val.len() < 32768 {
            out.extend_from_slice(&[0x1c, 0x02, tag]);
            out.extend_from_slice(&(val.len() as u16).to_be_bytes());
            out.extend_from_slice(&val);
        }
    }
    out
}

fn read_u16(b: &[u8], off: usize, be: bool) -> Option<u16> {
    let s: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?;
    Some(if be { u16::from_be_bytes(s) } else { u16::from_le_bytes(s) })
}

fn read_u32(b: &[u8], off: usize, be: bool) -> Option<u32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(if be { u32::from_be_bytes(s) } else { u32::from_le_bytes(s) })
}

pub fn extract_usercomment_from_exif(exif_bytes: &[u8]) -> Option<String> {
    let tiff = if exif_bytes.starts_with(b"Exif\0\0") {
        &exif_bytes[6..]
    } else {
        exif_bytes
    };
    if tiff.len() < 8 {
        return None;
    }
    let be = match &tiff[0..2] {
        b"MM" => true,
        b"II" => false,
        _ => return None,
    };
    let ifd0 = read_u32(tiff, 4, be)? as usize;
    let count0 = read_u16(tiff, ifd0, be)? as usize;
    let mut exif_off: Option<usize> = None;
    let mut uc_inline: Option<(usize, usize)> = None;
    for i in 0..count0 {
        let e = ifd0 + 2 + i * 12;
        let tag = read_u16(tiff, e, be)?;
        let cnt = read_u32(tiff, e + 4, be)? as usize;
        if tag == 0x8769 {
            exif_off = Some(read_u32(tiff, e + 8, be)? as usize);
        } else if tag == 0x9286 {
            uc_inline = Some((e, cnt));
        }
    }
    if let Some(eo) = exif_off {
        let count = read_u16(tiff, eo, be)? as usize;
        for i in 0..count {
            let e = eo + 2 + i * 12;
            if read_u16(tiff, e, be) == Some(0x9286) {
                let cnt = read_u32(tiff, e + 4, be)? as usize;
                let start = if cnt > 4 { read_u32(tiff, e + 8, be)? as usize } else { e + 8 };
                if start + cnt <= tiff.len() {
                    return decode_usercomment(&tiff[start..start + cnt]);
                }
            }
        }
    }
    if let Some((e, cnt)) = uc_inline {
        let start = if cnt > 4 { read_u32(tiff, e + 8, be)? as usize } else { e + 8 };
        if start + cnt <= tiff.len() {
            return decode_usercomment(&tiff[start..start + cnt]);
        }
    }
    None
}

fn decode_usercomment(raw: &[u8]) -> Option<String> {
    let body = if raw.starts_with(b"ASCII\0\0\0") { &raw[8..] } else { raw };
    std::str::from_utf8(body).ok().map(|s| s.to_string())
}

pub fn read_source_exif_json(path: &str) -> Option<Value> {
    let data = std::fs::read(path).ok()?;
    let mut exif_payload: Option<Vec<u8>> = None;
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut pos = 8usize;
        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
            let next = pos + 12 + len;
            if next > data.len() {
                break;
            }
            if &data[pos + 4..pos + 8] == b"eXIf" {
                exif_payload = Some(data[pos + 8..pos + 8 + len].to_vec());
                break;
            }
            pos = next;
        }
    } else if data.starts_with(b"\xff\xd8") {
        let mut pos = 2usize;
        while pos + 4 <= data.len() {
            if data[pos] != 0xff {
                break;
            }
            let marker = data[pos + 1];
            if marker == 0xd8 || marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
                pos += 2;
                continue;
            }
            let seg_len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
            if seg_len < 2 || pos + 2 + seg_len > data.len() {
                break;
            }
            if marker == 0xe1 && data[pos + 4..pos + 2 + seg_len].starts_with(b"Exif\0\0") {
                exif_payload = Some(data[pos + 4..pos + 2 + seg_len].to_vec());
                break;
            }
            if marker == 0xda {
                break;
            }
            pos += 2 + seg_len;
        }
    }
    let payload = exif_payload?;
    let uc = extract_usercomment_from_exif(&payload)?;
    serde_json::from_str(&uc).ok()
}

fn is_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

pub fn apply_inheritance(meta: &mut Value, old_exif: Option<&Value>) {
    let Some(old) = old_exif else { return };
    if !is_truthy(meta.get("prompt")) && is_truthy(old.get("prompt")) {
        meta["prompt"] = old["prompt"].clone();
    }
    if !is_truthy(meta.get("negative_prompt")) && is_truthy(old.get("negative_prompt")) {
        meta["negative_prompt"] = old["negative_prompt"].clone();
    }
    let mw = meta.get("width").and_then(|v| v.as_u64()).unwrap_or(0);
    let mh = meta.get("height").and_then(|v| v.as_u64()).unwrap_or(0);
    if let Some(w) = old.get("width").and_then(|v| v.as_u64()) {
        if w != 0 && w != mw {
            meta["original_width"] = serde_json::json!(w);
        }
    }
    if let Some(h) = old.get("height").and_then(|v| v.as_u64()) {
        if h != 0 && h != mh {
            meta["original_height"] = serde_json::json!(h);
        }
    }
    const FIELDS: &[&str] = &[
        "seed",
        "steps",
        "guidance",
        "model",
        "lora_paths",
        "lora_scales",
        "lora_application_reports",
        "lora_applied_file_count",
        "lora_applied_target_count",
        "quantize",
    ];
    for f in FIELDS {
        if is_truthy(old.get(f)) {
            meta[&format!("original_{f}")] = old[*f].clone();
        }
    }
}

pub fn write_sidecar_json(path: &std::path::Path, meta: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, py_json_dumps(meta, Some(4), false)).map_err(|e| format!("write metadata: {e}"))
}

#[allow(clippy::too_many_arguments)]
pub fn emit_run_event(
    enabled: bool,
    model: &str,
    seed: u64,
    phase: &str,
    task: &str,
    step: usize,
    total_steps: usize,
    timestep: Option<usize>,
    output_path: Option<&str>,
) {
    if !enabled {
        return;
    }
    let progress = if total_steps == 0 { 0.0 } else { (step as f64 / total_steps as f64).min(1.0) };
    let mut m = serde_json::Map::new();
    m.insert("type".into(), Value::String("runtime".into()));
    m.insert("command".into(), Value::String("mlxgen upscale".into()));
    m.insert("model".into(), Value::String(model.to_string()));
    m.insert("seed".into(), serde_json::json!(seed));
    m.insert("phase".into(), Value::String(phase.to_string()));
    m.insert("task".into(), Value::String(task.to_string()));
    m.insert("step".into(), serde_json::json!(step));
    m.insert("total_steps".into(), serde_json::json!(total_steps));
    m.insert("progress".into(), serde_json::json!(progress));
    if let Some(t) = timestep {
        m.insert("timestep".into(), serde_json::json!(t));
    }
    if let Some(p) = output_path {
        if matches!(phase, "save" | "complete" | "failed") {
            m.insert("output_path".into(), Value::String(p.to_string()));
        }
    }
    println!("{}", py_json_dumps(&Value::Object(m), None, false));
    let _ = std::io::stdout().flush();
}

#[allow(clippy::too_many_arguments)]
pub fn emit_failed_event(
    enabled: bool,
    model: Option<&str>,
    seed: Option<u64>,
    task: Option<&str>,
    step: usize,
    total_steps: usize,
    progress: f64,
    output_path: Option<&str>,
    error: &str,
    error_type: &str,
    usage: Option<&str>,
    diagnostics_path: Option<&str>,
) {
    if !enabled {
        return;
    }
    let mut m = serde_json::Map::new();
    m.insert("type".into(), Value::String("runtime".into()));
    m.insert("command".into(), Value::String("mlxgen upscale".into()));
    if let Some(md) = model {
        m.insert("model".into(), Value::String(md.to_string()));
    }
    if let Some(s) = seed {
        m.insert("seed".into(), serde_json::json!(s));
    }
    m.insert("phase".into(), Value::String("failed".into()));
    if let Some(t) = task {
        m.insert("task".into(), Value::String(t.to_string()));
    }
    m.insert("step".into(), serde_json::json!(step));
    m.insert("total_steps".into(), serde_json::json!(total_steps));
    m.insert("progress".into(), serde_json::json!(progress));
    if let Some(p) = output_path {
        m.insert("output_path".into(), Value::String(p.to_string()));
    }
    if let Some(dp) = diagnostics_path {
        m.insert("diagnostics_path".into(), Value::String(dp.to_string()));
    }
    m.insert("error".into(), Value::String(error.to_string()));
    m.insert("error_type".into(), Value::String(error_type.to_string()));
    if let Some(u) = usage {
        m.insert(
            "remediation".into(),
            serde_json::json!({"kind": "cli-usage", "usage": u.trim()}),
        );
    }
    println!("{}", py_json_dumps(&Value::Object(m), None, false));
    let _ = std::io::stdout().flush();
}

fn option_value_argv(argv: &[String], name: &str) -> Option<String> {
    for (i, tok) in argv.iter().enumerate() {
        if tok == name {
            return argv.get(i + 1).cloned();
        }
        if let Some(rest) = tok.strip_prefix(&format!("{name}=")) {
            return Some(rest.to_string());
        }
    }
    None
}

pub fn emit_cli_argument_failure(raw_argv: &[String], message: &str) {
    let model = option_value_argv(raw_argv, "--model").or_else(|| option_value_argv(raw_argv, "-m"));
    let seed = option_value_argv(raw_argv, "--seed")
        .or_else(|| option_value_argv(raw_argv, "-s"))
        .and_then(|s| s.parse::<i64>().ok().map(|v| v as u64));
    let out = option_value_argv(raw_argv, "--output");
    emit_failed_event(
        true,
        model.as_deref(),
        seed,
        None,
        0,
        0,
        0.0,
        out.as_deref(),
        message,
        "CliArgumentError",
        Some(mflux_usage_text()),
        None,
    );
}
