//! Reference dump I/O and comparison helpers.

use std::fs;
use std::io::Write;

pub struct F32Dump {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn read_f32_dump(dir: &str, name: &str) -> Result<F32Dump, String> {
    let jpath = format!("{dir}/{name}.json");
    let fpath = format!("{dir}/{name}.f32");
    let txt = fs::read_to_string(&jpath).map_err(|e| format!("read {jpath}: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("json {jpath}: {e}"))?;
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .ok_or_else(|| format!("no shape in {jpath}"))?
        .iter()
        .map(|x| x.as_u64().unwrap_or(0) as usize)
        .collect();
    let bytes = fs::read(&fpath).map_err(|e| format!("read {fpath}: {e}"))?;
    let n = shape.iter().product::<usize>();
    if bytes.len() != n * 4 {
        return Err(format!("{fpath}: len {} != {}", bytes.len(), n * 4));
    }
    let mut data = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(F32Dump { shape, data })
}

pub fn write_f32_dump(dir: &str, name: &str, shape: &[usize], data: &[f32]) -> Result<(), String> {
    fs::create_dir_all(dir).ok();
    let jpath = format!("{dir}/{name}.json");
    let fpath = format!("{dir}/{name}.f32");
    let mut f = fs::File::create(&jpath).map_err(|e| format!("create {jpath}: {e}"))?;
    write!(f, "{{\"shape\": [{}]}}", shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "))
        .map_err(|e| format!("write {jpath}: {e}"))?;
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&fpath, bytes).map_err(|e| format!("write {fpath}: {e}"))?;
    Ok(())
}

pub fn save_f16_buf(dir: &str, name: &str, shape: &[usize], data: &[u16]) {
    let v: Vec<f32> = data.iter().map(|&h| crate::ops::half_to_f32(h)).collect();
    write_f32_dump(dir, name, shape, &v).unwrap();
}

pub fn save_f32_buf(dir: &str, name: &str, shape: &[usize], data: &[f32]) {
    write_f32_dump(dir, name, shape, data).unwrap();
}

pub struct Metrics {
    pub mad: f32,
    pub max: f32,
    pub max_ref: f32,
    pub rel_mad: f32,
    pub n_big: usize,
}

pub fn compare(got: &[f32], exp: &[f32]) -> Metrics {
    assert_eq!(got.len(), exp.len());
    let mut sum = 0f64;
    let mut max = 0f32;
    let mut max_ref = 0f32;
    let mut sum_ref = 0f64;
    let mut n_big = 0usize;
    for (g, e) in got.iter().zip(exp.iter()) {
        let d = (g - e).abs();
        sum += d as f64;
        max = max.max(d);
        let a = e.abs();
        max_ref = max_ref.max(a);
        sum_ref += a as f64;
        if d > 0.01 * a.max(1.0) {
            n_big += 1;
        }
    }
    let n = got.len() as f64;
    Metrics {
        mad: (sum / n) as f32,
        max,
        max_ref,
        rel_mad: if sum_ref > 0.0 { (sum / sum_ref) as f32 } else { 0.0 },
        n_big,
    }
}

pub fn fmt_metrics(m: &Metrics) -> String {
    format!(
        "mad={:.3e} relmad={:.3e} max={:.3e} maxref={:.3e} big={}",
        m.mad, m.rel_mad, m.max, m.max_ref, m.n_big
    )
}
