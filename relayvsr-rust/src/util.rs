//! Port of the original C reference `rvs_util.c` and the numeric helpers in
//! `include/rvs_util.h` (C reference removed 2026-12-25; see `../snapshots/`).
//!
//! Contains the mmap'd safetensors reader/writer, bit-exact float conversion
//! helpers, and the persistent 4-thread parallel copy used for loading weight
//! tensors.

use std::ffi::c_void;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

pub const DT_F32: i32 = 1;
pub const DT_BF16: i32 = 2;
pub const DT_F16: i32 = 3;
pub const DT_I8: i32 = 4;
pub const DT_U8: i32 = 5;
pub const DT_OTHER: i32 = 6;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

pub struct StEntry {
    pub name: String,
    pub dtype: i32,
    pub ndim: i32,
    pub shape: [i64; 8],
    pub offset: usize,
    pub nbytes: usize,
}

pub struct StFile {
    map: *mut u8,
    map_size: usize,
    data_base: usize,
    entries: Vec<StEntry>,
}

impl StFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("cannot open {}: {}", path.display(), e))?;
        let sz = file
            .metadata()
            .map_err(|e| format!("stat {} failed: {}", path.display(), e))?
            .len() as usize;
        if sz == 0 {
            return Err(format!("file too small: {}", path.display()));
        }
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                sz,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        drop(file);
        if ptr == MAP_FAILED || ptr.is_null() {
            return Err(format!("mmap {} failed", path.display()));
        }
        // `f` owns the mapping from here on; any early return unmaps via Drop.
        let mut f = StFile {
            map: ptr as *mut u8,
            map_size: sz,
            data_base: 0,
            entries: Vec::new(),
        };
        if sz < 8 {
            return Err(format!("file too small: {}", path.display()));
        }
        let mut hlen_bytes = [0u8; 8];
        hlen_bytes.copy_from_slice(unsafe { std::slice::from_raw_parts(f.map, 8) });
        let hlen = u64::from_le_bytes(hlen_bytes);
        if hlen > (sz - 8) as u64 {
            return Err(format!("bad header length in {}", path.display()));
        }
        f.data_base = 8 + hlen as usize;
        let hdr = unsafe { std::slice::from_raw_parts(f.map.add(8), hlen as usize) };
        f.entries = parse_header(hdr)?;
        Ok(f)
    }

    pub fn find(&self, name: &str) -> Option<&StEntry> {
        if let Some(e) = self.entries.iter().find(|e| e.name == name) {
            return Some(e);
        }
        if let Some(alias) = comfy_alias(name) {
            return self.entries.iter().find(|e| e.name == alias);
        }
        None
    }

    /// Official PyTorch/HF safetensors usually carry `__metadata__`; our
    /// locally converted weights strip it. Used to tell OIHW vs OHWI conv
    /// layouts apart for official downloads.
    pub fn has_metadata(&self) -> bool {
        let hlen = self.data_base.saturating_sub(8);
        if hlen == 0 {
            return false;
        }
        let hdr = unsafe { std::slice::from_raw_parts(self.map.add(8), hlen) };
        hdr.windows(12).any(|w| w == b"__metadata__")
    }

    pub unsafe fn data(&self, e: &StEntry) -> *const u8 {
        unsafe { self.map.add(self.data_base + e.offset) }
    }
}

/// Comfy-Org `refvsr-wan-v1` INT8 ConvRot files use ComfyUI key names
/// (`self_attn.q`, `ffn.0`, `weight_scale`, `positive_conditioning`, ...)
/// while the engine keeps the original Wan/LightX2V names. Translate on
/// lookup so both layouts load without a conversion pass.
fn comfy_alias(name: &str) -> Option<String> {
    let (stem, suffix) = if let Some(s) = name.strip_suffix(".weight.i8") {
        (s, ".weight")
    } else if let Some(s) = name.strip_suffix(".scales") {
        (s, ".weight_scale")
    } else if let Some(s) = name.strip_suffix(".weight") {
        (s, ".weight")
    } else if let Some(s) = name.strip_suffix(".bias") {
        (s, ".bias")
    } else {
        (name, "")
    };
    let mapped = if let Some(rest) = stem.strip_prefix("blocks.") {
        let (idx, tail) = rest.split_once('.')?;
        let new_tail = match tail {
            "attn1.to_q" => "self_attn.q",
            "attn1.to_k" => "self_attn.k",
            "attn1.to_v" => "self_attn.v",
            "attn1.to_out.0" => "self_attn.o",
            "attn1.norm_q" => "self_attn.norm_q",
            "attn1.norm_k" => "self_attn.norm_k",
            "attn2.to_q" => "cross_attn.q",
            "attn2.to_k" => "cross_attn.k",
            "attn2.to_v" => "cross_attn.v",
            "attn2.to_out.0" => "cross_attn.o",
            "attn2.norm_q" => "cross_attn.norm_q",
            "attn2.norm_k" => "cross_attn.norm_k",
            "ffn.net.0.proj" => "ffn.0",
            "ffn.net.2" => "ffn.2",
            "norm2" => "norm3",
            "scale_shift_table" => "modulation",
            _ => return None,
        };
        format!("blocks.{idx}.{new_tail}")
    } else {
        match stem {
            "condition_embedder.text_embedder.linear_1" => "text_embedding.0",
            "condition_embedder.text_embedder.linear_2" => "text_embedding.2",
            "condition_embedder.time_embedder.linear_1" => "time_embedding.0",
            "condition_embedder.time_embedder.linear_2" => "time_embedding.2",
            "condition_embedder.time_proj" => "time_projection.1",
            "lq_proj.conv1" => "lq_proj_in.conv1",
            "lq_proj.conv2" => "lq_proj_in.conv2",
            "lq_proj.out_proj" => "lq_proj_in.linear",
            "lq_proj.norm1" => "lq_proj_in.norm1",
            "lq_proj.norm2" => "lq_proj_in.norm2",
            "proj_out" => "head.head",
            "scale_shift_table" => "head.modulation",
            "prompt_embeds" => "positive_conditioning",
            _ => return None,
        }
        .to_string()
    };
    Some(format!("{mapped}{suffix}"))
}

impl Drop for StFile {
    fn drop(&mut self) {
        if !self.map.is_null() {
            unsafe {
                munmap(self.map as *mut c_void, self.map_size);
            }
        }
    }
}

/* ---- minimal JSON header parser (mirrors the C implementation) ---- */

fn skip_ws(b: &[u8], mut p: usize) -> usize {
    while p < b.len() && matches!(b[p], b' ' | b'\n' | b'\r' | b'\t') {
        p += 1;
    }
    p
}

fn skip_string(b: &[u8], mut p: usize) -> Option<usize> {
    if p >= b.len() || b[p] != b'"' {
        return None;
    }
    p += 1;
    while p < b.len() {
        if b[p] == b'\\' {
            p += 2;
            continue;
        }
        if b[p] == b'"' {
            return Some(p + 1);
        }
        p += 1;
    }
    None
}

fn skip_value(b: &[u8], p: usize) -> Option<usize> {
    let p = skip_ws(b, p);
    if p >= b.len() {
        return None;
    }
    match b[p] {
        b'"' => skip_string(b, p),
        b'{' => skip_object(b, p),
        b'[' => skip_array(b, p),
        _ => {
            // number / true / false / null
            let mut p = p;
            while p < b.len()
                && !matches!(b[p], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                p += 1;
            }
            Some(p)
        }
    }
}

fn skip_object(b: &[u8], mut p: usize) -> Option<usize> {
    if p >= b.len() || b[p] != b'{' {
        return None;
    }
    p += 1;
    loop {
        p = skip_ws(b, p);
        if p >= b.len() {
            return None;
        }
        if b[p] == b'}' {
            return Some(p + 1);
        }
        p = skip_string(b, p)?;
        p = skip_ws(b, p);
        if p >= b.len() || b[p] != b':' {
            return None;
        }
        p += 1;
        p = skip_ws(b, p);
        p = skip_value(b, p)?;
        p = skip_ws(b, p);
        if p < b.len() && b[p] == b',' {
            p += 1;
            continue;
        }
        if p < b.len() && b[p] == b'}' {
            return Some(p + 1);
        }
        return None;
    }
}

fn skip_array(b: &[u8], mut p: usize) -> Option<usize> {
    if p >= b.len() || b[p] != b'[' {
        return None;
    }
    p += 1;
    let mut depth: i32 = 1;
    while p < b.len() && depth > 0 {
        if b[p] == b'"' {
            p = skip_string(b, p)?;
            continue;
        }
        if b[p] == b'[' || b[p] == b'{' {
            depth += 1;
        } else if b[p] == b']' || b[p] == b'}' {
            depth -= 1;
        }
        p += 1;
    }
    if depth == 0 { Some(p) } else { None }
}

/// Parses a JSON string at `*pos`, storing up to `max_len` bytes in `out`.
fn parse_string(b: &[u8], pos: &mut usize, out: &mut Vec<u8>, max_len: usize) -> bool {
    let mut p = skip_ws(b, *pos);
    if p >= b.len() || b[p] != b'"' {
        return false;
    }
    p += 1;
    out.clear();
    while p < b.len() && b[p] != b'"' {
        let mut c = b[p];
        p += 1;
        if c == b'\\' && p < b.len() {
            c = b[p];
            p += 1;
        }
        if out.len() < max_len {
            out.push(c);
        }
    }
    if p >= b.len() {
        return false;
    }
    *pos = p + 1;
    true
}

/// Parses a base-10 integer at `*pos` (clamping on overflow like `strtoll`).
fn parse_int(b: &[u8], pos: &mut usize) -> Option<i64> {
    let mut p = skip_ws(b, *pos);
    if p >= b.len() {
        return None;
    }
    let neg = if b[p] == b'-' {
        p += 1;
        true
    } else if b[p] == b'+' {
        p += 1;
        false
    } else {
        false
    };
    let digits_start = p;
    while p < b.len() && b[p].is_ascii_digit() {
        p += 1;
    }
    if p == digits_start {
        return None;
    }
    let mut val: i128 = 0;
    for &d in &b[digits_start..p] {
        val = val
            .saturating_mul(10)
            .saturating_add((d - b'0') as i128);
    }
    if neg {
        val = -val;
    }
    let out = val.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    *pos = p;
    Some(out)
}

fn dtype_from_name(s: &[u8]) -> i32 {
    match s {
        b"F32" => DT_F32,
        b"BF16" => DT_BF16,
        b"F16" => DT_F16,
        b"I8" => DT_I8,
        b"U8" => DT_U8,
        _ => DT_OTHER,
    }
}

fn dtype_name(dt: i32) -> &'static str {
    match dt {
        DT_F32 => "F32",
        DT_BF16 => "BF16",
        DT_F16 => "F16",
        DT_I8 => "I8",
        DT_U8 => "U8",
        _ => "UNKNOWN",
    }
}

fn parse_header(hdr: &[u8]) -> Result<Vec<StEntry>, String> {
    let end = hdr.len();
    let mut p = skip_ws(hdr, 0);
    if p >= end || hdr[p] != b'{' {
        return Err("bad header json".into());
    }
    p += 1;
    let mut entries: Vec<StEntry> = Vec::new();
    let mut key: Vec<u8> = Vec::new();
    let mut field: Vec<u8> = Vec::new();
    let mut dt: Vec<u8> = Vec::new();
    loop {
        p = skip_ws(hdr, p);
        if p < end && hdr[p] == b'}' {
            break;
        }
        if p >= end {
            break;
        }
        if !parse_string(hdr, &mut p, &mut key, 511) {
            return Err("bad key".into());
        }
        p = skip_ws(hdr, p);
        if p >= end || hdr[p] != b':' {
            return Err("bad obj".into());
        }
        p += 1;
        p = skip_ws(hdr, p);
        if key == b"__metadata__" {
            p = skip_object(hdr, p).ok_or_else(|| "bad metadata".to_string())?;
        } else if p < end && hdr[p] == b'{' {
            p += 1;
            let mut e = StEntry {
                name: String::from_utf8_lossy(&key).into_owned(),
                dtype: 0,
                ndim: 0,
                shape: [0; 8],
                offset: 0,
                nbytes: 0,
            };
            let mut off0: i64 = 0;
            let mut off1: i64 = 0;
            loop {
                p = skip_ws(hdr, p);
                if p < end && hdr[p] == b'}' {
                    p += 1;
                    break;
                }
                if !parse_string(hdr, &mut p, &mut field, 63) {
                    return Err("bad field".into());
                }
                p = skip_ws(hdr, p);
                if p >= end || hdr[p] != b':' {
                    return Err("bad obj".into());
                }
                p += 1;
                p = skip_ws(hdr, p);
                if field == b"dtype" {
                    if !parse_string(hdr, &mut p, &mut dt, 31) {
                        return Err("bad dtype".into());
                    }
                    e.dtype = dtype_from_name(&dt);
                } else if field == b"shape" {
                    if p >= end || hdr[p] != b'[' {
                        return Err("bad shape".into());
                    }
                    p += 1;
                    p = skip_ws(hdr, p);
                    while p < end && hdr[p] != b']' {
                        let Some(v) = parse_int(hdr, &mut p) else {
                            return Err("bad shape".into());
                        };
                        if e.ndim < 8 {
                            e.shape[e.ndim as usize] = v;
                            e.ndim += 1;
                        }
                        p = skip_ws(hdr, p);
                        if p < end && hdr[p] == b',' {
                            p += 1;
                            p = skip_ws(hdr, p);
                        }
                    }
                    if p < end && hdr[p] == b']' {
                        p += 1;
                    }
                } else if field == b"data_offsets" {
                    if p >= end || hdr[p] != b'[' {
                        return Err("bad data_offsets".into());
                    }
                    p += 1;
                    let Some(v0) = parse_int(hdr, &mut p) else {
                        return Err("bad data_offsets".into());
                    };
                    off0 = v0;
                    p = skip_ws(hdr, p);
                    if p < end && hdr[p] == b',' {
                        p += 1;
                    }
                    let Some(v1) = parse_int(hdr, &mut p) else {
                        return Err("bad data_offsets".into());
                    };
                    off1 = v1;
                    p = skip_ws(hdr, p);
                    if p < end && hdr[p] == b']' {
                        p += 1;
                    }
                } else {
                    let Some(np) = skip_value(hdr, p) else {
                        return Err("bad field value".into());
                    };
                    p = np;
                }
                p = skip_ws(hdr, p);
                if p < end && hdr[p] == b',' {
                    p += 1;
                    continue;
                }
                if p < end && hdr[p] == b'}' {
                    p += 1;
                    break;
                }
                return Err("bad entry".into());
            }
            e.offset = off0 as usize;
            e.nbytes = off1.wrapping_sub(off0) as usize;
            entries.push(e);
        } else {
            let Some(np) = skip_value(hdr, p) else {
                return Err("bad value".into());
            };
            p = np;
        }
        p = skip_ws(hdr, p);
        if p < end && hdr[p] == b',' {
            p += 1;
            continue;
        }
        if p < end && hdr[p] == b'}' {
            break;
        }
    }
    Ok(entries)
}

/* ---- safetensors writer ---- */

pub struct OutEntry<'a> {
    pub name: &'a str,
    pub dtype: i32,
    pub ndim: i32,
    pub shape: [i64; 4],
    pub data: *const u8,
    pub nbytes: usize,
}

pub fn write_safetensors(path: &Path, entries: &[OutEntry]) -> Result<(), String> {
    let mut hdr = String::with_capacity(1 << 16);
    hdr.push('{');
    let mut off: usize = 0;
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            hdr.push(',');
        }
        hdr.push('"');
        hdr.push_str(e.name);
        hdr.push_str("\":{\"dtype\":\"");
        hdr.push_str(dtype_name(e.dtype));
        hdr.push_str("\",\"shape\":[");
        let ndim = (e.ndim.max(0) as usize).min(e.shape.len());
        for d in 0..ndim {
            if d > 0 {
                hdr.push(',');
            }
            hdr.push_str(&e.shape[d].to_string());
        }
        hdr.push_str("],\"data_offsets\":[");
        hdr.push_str(&off.to_string());
        hdr.push(',');
        hdr.push_str(&off.wrapping_add(e.nbytes).to_string());
        hdr.push_str("]}");
        off = off.wrapping_add(e.nbytes);
    }
    hdr.push('}');

    let fail = || format!("write failed: {}", path.display());
    let file = std::fs::File::create(path).map_err(|_| format!("cannot write {}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    let hlen = hdr.len() as u64;
    w.write_all(&hlen.to_le_bytes()).map_err(|_| fail())?;
    w.write_all(hdr.as_bytes()).map_err(|_| fail())?;
    for e in entries {
        if e.nbytes > 0 {
            if e.data.is_null() {
                return Err(fail());
            }
            let data = unsafe { std::slice::from_raw_parts(e.data, e.nbytes) };
            w.write_all(data).map_err(|_| fail())?;
        }
    }
    w.flush().map_err(|_| fail())?;
    Ok(())
}

/* ---- numeric helpers (bit-exact with the C inline functions) ---- */

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f32_to_bf16(f: f32) -> u16 {
    let mut u = f.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}

#[allow(dead_code)]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00; // infinity
        }
        // quiet NaN
        return sign | 0x7c00 | 0x0200 | ((mant >> 13) as u16);
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00; // overflow -> infinity
    }
    if e >= -14 {
        // normal half
        let rem = mant & 0x1fff;
        let half = 0x1000u32;
        let lsb = (mant >> 13) & 1;
        let mut hm = (mant >> 13) as u16;
        let mut he = (e + 15) as u16;
        if rem > half || (rem == half && lsb == 1) {
            hm += 1;
            if hm == 0x400 {
                hm = 0;
                he += 1;
                if he >= 31 {
                    return sign | 0x7c00;
                }
            }
        }
        return sign | (he << 10) | hm;
    }
    if e < -25 {
        return sign; // underflow to (signed) zero
    }
    // subnormal half: value = m * 2^(e - 23), half unit = 2^-24
    let m = mant | 0x80_0000;
    let s = (-1 - e) as u32;
    let half = 1u32 << (s - 1);
    let mask = (1u32 << s) - 1;
    let rem = m & mask;
    let mut hm = (m >> s) as u16;
    if rem > half || (rem == half && (hm & 1) == 1) {
        hm += 1;
    }
    sign | hm
}

/// Batch f32 -> f16 conversion matching C `_Float16` casts bit-exactly.
/// Uses the hardware NEON conversion (same instruction the C compiler emits)
/// on AArch64; falls back to the scalar routine elsewhere.
#[cfg(target_arch = "aarch64")]
pub unsafe fn convert_f32_to_f16(src: *const f32, dst: *mut u16, n: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let mut i = 0usize;
        while i + 4 <= n {
            let v = vld1q_f32(src.add(i));
            let h = vcvt_f16_f32(v);
            let bits: uint16x4_t = vreinterpret_u16_f16(h);
            vst1_u16(dst.add(i), bits);
            i += 4;
        }
        if i < n {
            let v = vld1q_f32(src.add(n - 4));
            let h = vcvt_f16_f32(v);
            let bits: uint16x4_t = vreinterpret_u16_f16(h);
            let tail = (i - (n - 4)) as usize;
            let mut tmp = [0u16; 4];
            vst1_u16(tmp.as_mut_ptr(), bits);
            for j in tail..4 {
                *dst.add(n - 4 + j) = tmp[j];
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn convert_f32_to_f16(src: *const f32, dst: *mut u16, n: usize) {
    for i in 0..n {
        unsafe { *dst.add(i) = f32_to_f16(*src.add(i)) };
    }
}

/* ---- persistent parallel memcpy ---- */

const PCPY_THREADS: usize = 4;
const PCPY_MIN: usize = 8_000_000;

#[derive(Clone, Copy)]
struct CopyJob {
    dst: *mut u8,
    src: *const u8,
    bytes: usize,
}

// SAFETY: the pointers are only dereferenced while the job is active; the
// dispatcher keeps them valid until all workers report completion.
unsafe impl Send for CopyJob {}

struct PoolState {
    job: CopyJob,
    generation: u64,
    ndone: usize,
    shutdown: bool,
}

struct Pool {
    state: Mutex<PoolState>,
    wakeup: Condvar,
    finished: Condvar,
}

fn pcopy_worker(pool: Arc<Pool>, idx: usize) {
    let mut seen: u64 = 0;
    loop {
        let job;
        {
            let mut st = match pool.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if st.shutdown {
                    return;
                }
                if st.generation != seen {
                    break;
                }
                st = match pool.wakeup.wait(st) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            seen = st.generation;
            job = st.job;
        }
        let ch = job.bytes.div_ceil(PCPY_THREADS);
        let off = idx * ch;
        if off < job.bytes {
            let n = (job.bytes - off).min(ch);
            unsafe {
                ptr::copy_nonoverlapping(job.src.add(off), job.dst.add(off), n);
            }
        }
        let mut st = match pool.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        st.ndone += 1;
        if st.ndone == PCPY_THREADS {
            pool.finished.notify_one();
        }
    }
}

static POOL: OnceLock<Option<Arc<Pool>>> = OnceLock::new();

fn get_pool() -> Option<&'static Arc<Pool>> {
    POOL.get_or_init(|| {
        let pool = Arc::new(Pool {
            state: Mutex::new(PoolState {
                job: CopyJob {
                    dst: ptr::null_mut(),
                    src: ptr::null(),
                    bytes: 0,
                },
                generation: 0,
                ndone: 0,
                shutdown: false,
            }),
            wakeup: Condvar::new(),
            finished: Condvar::new(),
        });
        let mut spawned = 0usize;
        for idx in 0..PCPY_THREADS {
            let p = Arc::clone(&pool);
            let res = std::thread::Builder::new()
                .name(format!("rvs-pcopy-{idx}"))
                .spawn(move || pcopy_worker(p, idx));
            if res.is_err() {
                break;
            }
            spawned += 1;
        }
        if spawned != PCPY_THREADS {
            if let Ok(mut st) = pool.state.lock() {
                st.shutdown = true;
            }
            pool.wakeup.notify_all();
            return None;
        }
        Some(pool)
    })
    .as_ref()
}

pub unsafe fn parallel_copy(dst: *mut u8, src: *const u8, bytes: usize) {
    if bytes == 0 {
        return;
    }
    if bytes < PCPY_MIN {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, bytes);
        }
        return;
    }
    let Some(pool) = get_pool() else {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, bytes);
        }
        return;
    };
    let mut st = match pool.state.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    st.job = CopyJob { dst, src, bytes };
    st.ndone = 0;
    st.generation = st.generation.wrapping_add(1);
    pool.wakeup.notify_all();
    while st.ndone < PCPY_THREADS {
        st = match pool.finished.wait(st) {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
    }
}
