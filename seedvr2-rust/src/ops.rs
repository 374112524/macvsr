//! Low-level GPU operations and weight loading helpers.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::metal::{Buf, MetalCtx, bytes_of};
use crate::util::{SafeTensors, TensorView};

pub fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}
pub fn align16(v: usize) -> usize {
    align_up(v, 16)
}
pub fn align64(v: usize) -> usize {
    align_up(v, 64)
}
pub fn align128(v: usize) -> usize {
    align_up(v, 128)
}

/// Zero-padded token buffer: Mp = align128(m) rows, ch columns.
pub fn alloc_tok(ctx: &MetalCtx, m: usize, ch: usize) -> (Buf, usize) {
    let mp = align128(m);
    let zero = mp != m;
    (ctx.alloc(mp * ch * 2, zero), mp)
}

enum Loc {
    Mmap { shard: usize, key: String },
    Owned { idx: usize },
}

pub struct OwnedTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub struct Shards {
    pub list: Vec<SafeTensors>,
    raw: Vec<Option<(Buf, usize)>>,
    lookup: std::collections::HashMap<String, Loc>,
    owned: Vec<OwnedTensor>,
}

fn strip_root_prefix(key: &str) -> &str {
    for pre in ["transformer.", "model."] {
        if let Some(rest) = key.strip_prefix(pre) {
            if rest.starts_with("blocks.")
                || rest.starts_with("vid_in.")
                || rest.starts_with("txt_in")
                || rest.starts_with("emb_in.")
                || rest.starts_with("vid_out")
                || rest.starts_with("encoder.")
                || rest.starts_with("decoder.")
            {
                return rest;
            }
        }
    }
    key
}

/// Map a raw SeedVR2 checkpoint name to its canonical mflux name(s).
fn canonical_targets(raw: &str) -> Vec<String> {
    let k = strip_root_prefix(raw);
    if let Some(rest) = k.strip_prefix("blocks.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            if let Some(sub) = tail.strip_prefix("attn.") {
                for prefix in ["proj_qkv.", "proj_out."] {
                    if let Some(rem) = sub.strip_prefix(prefix) {
                        if let Some((grp, leaf)) = rem.split_once('.') {
                            let base = prefix.trim_end_matches('.');
                            return match grp {
                                "vid" => vec![format!("blocks.{idx}.attn.{base}_vid.{leaf}")],
                                "txt" => vec![format!("blocks.{idx}.attn.{base}_txt.{leaf}")],
                                "all" => vec![
                                    format!("blocks.{idx}.attn.{base}_vid.{leaf}"),
                                    format!("blocks.{idx}.attn.{base}_txt.{leaf}"),
                                ],
                                _ => Vec::new(),
                            };
                        }
                    }
                }
                for prefix in ["norm_q.", "norm_k."] {
                    if let Some(rem) = sub.strip_prefix(prefix) {
                        if let Some((grp, leaf)) = rem.split_once('.') {
                            let base = prefix.trim_end_matches('.');
                            return match grp {
                                "vid" => vec![format!("blocks.{idx}.attn.{base}_vid.{leaf}")],
                                "txt" => vec![format!("blocks.{idx}.attn.{base}_txt.{leaf}")],
                                "all" => vec![
                                    format!("blocks.{idx}.attn.{base}_vid.{leaf}"),
                                    format!("blocks.{idx}.attn.{base}_txt.{leaf}"),
                                ],
                                _ => Vec::new(),
                            };
                        }
                    }
                }
                if sub == "rope.rope.freqs" {
                    return vec![format!("blocks.{idx}.attn.rope.freqs")];
                }
            }
            if let Some(rem) = tail.strip_prefix("ada.") {
                if let Some((grp, mode)) = rem.split_once('.') {
                    if matches!(grp, "vid" | "txt" | "all") {
                        return vec![format!("blocks.{idx}.ada.params_{grp}.{mode}")];
                    }
                }
            }
        }
    }
    match k {
        "vid_out_ada.out_scale" => return vec!["out_scale".into()],
        "vid_out_ada.out_shift" => return vec!["out_shift".into()],
        _ => {}
    }
    vec![k.to_string()]
}

fn transpose_5d_f16(data: &[u8], shape: &[usize]) -> Vec<u8> {
    // [O, I, T, H, W] -> [O, T, H, W, I]
    let (o, ic, t, h, w) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    let mut out = vec![0u8; data.len()];
    for oo in 0..o {
        for ii in 0..ic {
            for tt in 0..t {
                for hh in 0..h {
                    for ww in 0..w {
                        let src = (((oo * ic + ii) * t + tt) * h + hh) * w + ww;
                        let dst = (((oo * t + tt) * h + hh) * w + ww) * ic + ii;
                        out[dst * 2..dst * 2 + 2].copy_from_slice(&data[src * 2..src * 2 + 2]);
                    }
                }
            }
        }
    }
    out
}

fn insert_raw_tensor(
    lookup: &mut std::collections::HashMap<String, Loc>,
    owned: &mut Vec<OwnedTensor>,
    mmap_ref: Option<(usize, &str)>,
    raw_key: &str,
    dtype: &str,
    shape: &[usize],
    data: &[u8],
) {
    let is_conv5 = shape.len() == 5;
    let targets = canonical_targets(raw_key);
    if targets.is_empty() {
        return;
    }
    if !is_conv5 && (dtype == "F16" || dtype == "U32") {
        if let Some((shard, real_key)) = mmap_ref {
            for t in targets {
                lookup.insert(t, Loc::Mmap { shard, key: real_key.to_string() });
            }
            return;
        }
    }
    let f16_data = if dtype == "U32" {
        data.to_vec()
    } else {
        match crate::util::float_bytes_to_f16(data, dtype) {
            Ok(d) => d,
            Err(_) => return,
        }
    };
    let out_dtype = if dtype == "U32" { "U32" } else { "F16" };
    let (shp, bytes) = if is_conv5 && out_dtype == "F16" {
        (vec![shape[0], shape[2], shape[3], shape[4], shape[1]], transpose_5d_f16(&f16_data, shape))
    } else {
        (shape.to_vec(), f16_data)
    };
    let is_fanout = targets.len() > 1;
    for t in targets {
        let idx = owned.len();
        let data = bytes.clone();
        owned.push(OwnedTensor { dtype: out_dtype.to_string(), shape: shp.clone(), data });
        if is_fanout {
            lookup.entry(t).or_insert(Loc::Owned { idx });
        } else {
            lookup.insert(t, Loc::Owned { idx });
        }
    }
}

impl Shards {
    pub fn open(paths: &[String]) -> Result<Self, String> {
        let mut list = Vec::new();
        for p in paths {
            list.push(SafeTensors::open(p)?);
        }
        let mut s = Shards {
            raw: (0..list.len()).map(|_| None).collect(),
            list,
            lookup: std::collections::HashMap::new(),
            owned: Vec::new(),
        };
        for (si, st) in s.list.iter().enumerate() {
            let native = st.metadata.as_ref().map(|m| m.get("mflux_version").is_some() || m.get("quantization_level").is_some()).unwrap_or(false)
                || st.has("blocks.0.attn.proj_qkv_vid.weight");
            let mut keys: Vec<&String> = st.entries.keys().collect();
            keys.sort();
            for k in keys {
                let e = &st.entries[k];
                let v = st.get(k).unwrap();
                if native {
                    s.lookup.insert(k.clone(), Loc::Mmap { shard: si, key: k.clone() });
                } else {
                    insert_raw_tensor(&mut s.lookup, &mut s.owned, Some((si, k)), k, &e.dtype, &e.shape, v.data);
                }
            }
        }
        Ok(s)
    }

    pub fn open_raw_files(st_paths: &[String], pth_paths: &[String]) -> Result<Self, String> {
        let mut s = if st_paths.is_empty() {
            Shards { list: Vec::new(), raw: Vec::new(), lookup: std::collections::HashMap::new(), owned: Vec::new() }
        } else {
            Shards::open(st_paths)?
        };
        for p in pth_paths {
            let arch = crate::pth::PthArchive::open(p)?;
            for name in arch.tensor_names() {
                let info = arch.info(&name).unwrap();
                let data = arch.tensor_bytes(&name)?;
                insert_raw_tensor(&mut s.lookup, &mut s.owned, None, &name, &info.dtype, &info.shape, &data);
            }
        }
        Ok(s)
    }

    pub fn has_key(&self, name: &str) -> bool {
        self.lookup.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<TensorView<'_>, String> {
        self.opt(name).ok_or_else(|| format!("missing tensor: {name}"))
    }
    pub fn opt(&self, name: &str) -> Option<TensorView<'_>> {
        match self.lookup.get(name)? {
            Loc::Mmap { shard, key } => self.list[*shard].get(key),
            Loc::Owned { idx } => {
                let t = &self.owned[*idx];
                Some(TensorView { dtype: &t.dtype, shape: &t.shape, data: &t.data, rel_offset: 0 })
            }
        }
    }

    pub fn stored_bits(&self) -> Option<u32> {
        for st in &self.list {
            if let Some(m) = &st.metadata {
                if let Some(v) = m.get("quantization_level") {
                    let parsed = v
                        .as_str()
                        .and_then(|s| s.parse::<u32>().ok())
                        .or_else(|| v.as_u64().map(|u| u as u32));
                    if parsed.is_some() {
                        return parsed;
                    }
                }
            }
        }
        let has_u32_lin = self
            .lookup
            .keys()
            .filter(|k| k.ends_with(".weight") && (k.contains("proj") || k.contains("to_q") || k.contains("mlp")))
            .take(64)
            .any(|k| self.opt(k).map(|t| t.dtype == "U32").unwrap_or(false));
        if has_u32_lin { Some(8) } else { None }
    }
}

/// MLX affine `mx.quantize(..., group_size=64, bits=bits)` matching Metal `affine_quantize` kernel.
pub fn mlx_affine_quant(fbytes: &[u8], n: usize, k: usize, bits: u32) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let kpw = (k * bits as usize) / 32;
    let ns = k / 64;
    let mut wq = vec![0u32; n * kpw];
    let mut sc = vec![0u16; n * ns];
    let mut bi = vec![0u16; n * ns];
    let nmax = ((1u32 << bits) - 1) as f32;
    let nthreads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(n.max(1));
    let rows_per = (n + nthreads - 1) / nthreads;
    std::thread::scope(|s| {
        let mut wq_rest: &mut [u32] = wq.as_mut_slice();
        let mut sc_rest: &mut [u16] = sc.as_mut_slice();
        let mut bi_rest: &mut [u16] = bi.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n {
            let r1 = (r0 + rows_per).min(n);
            let rc = r1 - r0;
            let (w_chunk, w_tail) = wq_rest.split_at_mut(rc * kpw);
            let (s_chunk, s_tail) = sc_rest.split_at_mut(rc * ns);
            let (b_chunk, b_tail) = bi_rest.split_at_mut(rc * ns);
            wq_rest = w_tail;
            sc_rest = s_tail;
            bi_rest = b_tail;
            let src_base = &fbytes[r0 * k * 2..r1 * k * 2];
            s.spawn(move || {
                for lr in 0..rc {
                    let row = &src_base[lr * k * 2..(lr + 1) * k * 2];
                    let wrow = &mut w_chunk[lr * kpw..(lr + 1) * kpw];
                    let srow = &mut s_chunk[lr * ns..(lr + 1) * ns];
                    let brow = &mut b_chunk[lr * ns..(lr + 1) * ns];
                    for g in 0..ns {
                        let mut wvals = [0f32; 64];
                        let mut wmin = f32::MAX;
                        let mut wmax = 0.0f32;
                        for i in 0..64 {
                            let h = u16::from_le_bytes([row[(g * 64 + i) * 2], row[(g * 64 + i) * 2 + 1]]);
                            let v = half_to_f32(h);
                            wvals[i] = v;
                            if v < wmin {
                                wmin = v;
                            }
                            if v > wmax {
                                wmax = v;
                            }
                        }
                        let mut scale = ((wmax - wmin) / nmax).max(1e-7f32);
                        let side = wmin.abs() > wmax.abs();
                        if !side {
                            scale = -scale;
                        }
                        let edge = if side { wmin } else { wmax };
                        let q0 = (edge / scale).round();
                        let at_zero = q0 == 0.0;
                        if !at_zero {
                            scale = edge / q0;
                        }
                        let bias = if at_zero { 0.0 } else { edge };
                        srow[g] = half_from_f32(scale);
                        brow[g] = half_from_f32(bias);
                        for i in 0..64 {
                            let qf = ((wvals[i] - bias) / scale).round();
                            let q = qf.min(nmax).max(0.0) as u32;
                            let kidx = g * 64 + i;
                            let bitpos = kidx * bits as usize;
                            let wi = bitpos >> 5;
                            let sh = (bitpos & 31) as u32;
                            wrow[wi] |= q << sh;
                            if sh + bits > 32 && wi + 1 < kpw {
                                wrow[wi + 1] |= q >> (32 - sh);
                            }
                        }
                    }
                }
            });
            r0 = r1;
        }
    });
    (wq, sc, bi)
}

impl Shards {
    /// Prepare GPU raw backing buffers for mmap'd shards (used by zero-copy loaders).
    pub fn prepare_raw(&mut self, ops: &Ops) -> Result<(), String> {
        for (i, st) in self.list.iter().enumerate() {
            if self.raw[i].is_some() {
                continue;
            }
            let zc = st
                .zero_copy_region()
                .and_then(|(ptr, len, shift)| unsafe { ops.ctx.from_raw_ptr(ptr, len).map(|b| (b, shift)) });
            let (buf, shift) = match zc {
                Some(x) => x,
                None => (ops.ctx.from_bytes(st.data_section()), 0),
            };
            self.raw[i] = Some((buf, shift));
        }
        Ok(())
    }

    pub fn clear_raw(&mut self, ops: &Ops) {
        for r in self.raw.iter_mut() {
            *r = None;
        }
        self.owned.clear();
        self.owned.shrink_to_fit();
        ops.ctx.flush_pool();
    }

    /// (tensor view, shard raw buffer, byte offset relative to raw buffer).
    pub fn get_raw(&self, name: &str) -> Option<(TensorView<'_>, &Buf, usize)> {
        match self.lookup.get(name)? {
            Loc::Mmap { shard, key } => {
                let v = self.list[*shard].get(key)?;
                if let Some((raw, shift)) = &self.raw[*shard] {
                    let rel = v.rel_offset;
                    return Some((v, raw, rel + shift));
                }
                None
            }
            Loc::Owned { .. } => None,
        }
    }
}

pub fn tensor_f16_bytes<'a>(v: &TensorView<'a>, expected: usize, name: &str) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    if v.data.len() != expected * 2 && v.dtype != "F32" {
        return Err(format!(
            "unexpected tensor {name}: dtype={} shape={:?} bytes={} (want {expected} elems)",
            v.dtype,
            v.shape,
            v.data.len()
        ));
    }
    match v.dtype {
        "F16" if v.data.len() == expected * 2 => Ok(std::borrow::Cow::Borrowed(v.data)),
        "BF16" | "F32" => {
            let d = crate::util::float_bytes_to_f16(v.data, v.dtype)?;
            if d.len() != expected * 2 {
                return Err(format!("bad element count for {name}: {}", d.len() / 2));
            }
            Ok(std::borrow::Cow::Owned(d))
        }
        other => Err(format!("unsupported dtype {other} for {name}")),
    }
}

pub fn load_vec_f16(ops: &Ops, shards: &Shards, name: &str, len: usize) -> Result<Buf, String> {
    let v = shards.get(name)?;
    let bytes = tensor_f16_bytes(&v, len, name)?;
    Ok(ops.ctx.from_bytes(&bytes))
}

pub fn load_vec_f16_opt(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    len: usize,
) -> Result<Option<Buf>, String> {
    if shards.opt(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_vec_f16(ops, shards, name, len)?))
}

pub fn f16_to_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

pub fn half_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = 14 - e;
        let half_m = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let round = rem > halfway || (rem == halfway && (half_m & 1) == 1);
        return sign | ((half_m + round as u32) as u16);
    }
    let half_m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut he = e;
    let mut hm = half_m + ((rem > 0x1000 || (rem == 0x1000 && (half_m & 1) == 1)) as u32);
    if hm == 0x400 {
        hm = 0;
        he += 1;
        if he >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((he as u16) << 10) | (hm as u16)
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[derive(Clone)]
pub struct Linear {
    pub w: Option<Rc<Buf>>,
    pub wq: Option<Rc<Buf>>,
    pub wsc: Option<Rc<Buf>>,
    pub bias: Option<Rc<Buf>>,
    pub n: u32,
    pub kp: u32,
    pub np: u32,
}

impl Linear {
    pub fn is_w8(&self) -> bool {
        self.wq.is_some()
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct LinearW8Args {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub mp: u32,
    pub npad: u32,
    pub has_bias: u32,
    pub act: u32,
    pub out_row0: u32,
    pub gxm: u32,
    pub gyn: u32,
    pub bm: u32,
    pub bn: u32,
    pub has_mul: u32,
}

#[repr(C)]
struct QuantRowsArgs {
    rows: u32,
    k: u32,
    kpad: u32,
}
#[repr(C)]
struct RepackArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
}
#[repr(C)]
struct RepackOffArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
    w_off: u32,
    s_off: u32,
    b_off: u32,
}
#[repr(C)]
struct QuantMatArgs {
    rows: u32,
    npad: u32,
    k: u32,
    kpad: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct LinearArgs {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub mp: u32,
    pub npad: u32,
    pub has_bias: u32,
    pub act: u32,
    pub out_row0: u32,
}

#[repr(C)]
struct DequantArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
}
#[repr(C)]
struct DequantNfArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
    bits: u32,
    gs: u32,
    kpw: u32,
}
#[repr(C)]
struct CopyPadArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
}
#[repr(C)]
struct FoldConvArgs {
    cout: u32,
    cin: u32,
    kk: u32,
    kt: u32,
    kpad: u32,
    npad: u32,
}
#[repr(C)]
struct DequantOffArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
    w_off: u32,
    s_off: u32,
    b_off: u32,
}
#[repr(C)]
struct CopyPadOffArgs {
    n: u32,
    k: u32,
    kpad: u32,
    npad: u32,
    s_off: u32,
}
#[repr(C)]
struct FoldConvOffArgs {
    cout: u32,
    cin: u32,
    kk: u32,
    kt: u32,
    kpad: u32,
    npad: u32,
    s_off: u32,
}
#[repr(C)]
struct BuildModAllArgs {
    dim: u32,
    nslots: u32,
}
#[repr(C)]
struct ScaleArgs {
    n: u32,
    s: f32,
    div: u32,
}
#[repr(C)]
struct RmsNormArgs {
    rows: u32,
    dim: u32,
    has_w: u32,
    eps: f32,
}
#[repr(C)]
struct ModArgs {
    rows: u32,
    dim: u32,
}
#[repr(C)]
struct BuildModArgs {
    dim: u32,
    layer: u32,
    mode: u32,
}
#[repr(C)]
struct ElemArgs {
    n: u32,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct MatVecArgs {
    pub n: u32,
    pub k: u32,
    pub has_bias: u32,
    pub act: u32,
}
#[repr(C)]
struct PatchifyArgs {
    hl: u32,
    wl: u32,
    hp: u32,
    wp: u32,
    kpad: u32,
    mp: u32,
    tl: u32,
}
#[repr(C)]
struct UnpatchArgs {
    hp: u32,
    wp: u32,
    k: u32,
    tl: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TokenPlan {
    pub src: u32,
    pub pt: i32,
    pub ph: i32,
    pub pw: i32,
    pub is_txt: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WinMeta {
    pub tok_start: u32,
    pub nvid: u32,
    pub ntok: u32,
    pub mp: u32,
    pub dt: u32,
    pub dh: u32,
    pub dw: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnBatch {
    pub q_off: u32,
    pub s_off: u32,
    pub mp: u32,
    pub ntok: u32,
}
#[repr(C)]
struct AttnPrepArgs {
    heads: u32,
    n_windows: u32,
    txt_len: u32,
    qkv_dim: u32,
    eps: f32,
    rope_fdim: u32,
    rope_mode: u32,
}
#[repr(C)]
struct AttnTxtGlobalArgs {
    heads: u32,
    l: u32,
    txt_len: u32,
    qkv_dim: u32,
    dim: u32,
    eps: f32,
}
#[repr(C)]
struct AttnQkArgs {
    n_batches: u32,
    max_mp: u32,
    batch0: u32,
}
#[repr(C)]
struct AttnSoftmaxArgs {
    n_batches: u32,
    max_mp: u32,
    batch0: u32,
    scale: f32,
}
#[repr(C)]
struct AttnPvArgs {
    n_batches: u32,
    max_mp: u32,
    batch0: u32,
}
#[repr(C)]
struct AttnGatherVidArgs {
    heads: u32,
    n_windows: u32,
    dim: u32,
}
#[repr(C)]
struct AttnGatherTxtArgs {
    heads: u32,
    n_windows: u32,
    txt_len: u32,
    dim: u32,
}
#[repr(C)]
struct AttnGatherDirectArgs {
    heads: u32,
    txt_len: u32,
    dim: u32,
}
#[repr(C)]
struct Im2ColArgs {
    h: u32,
    w: u32,
    cin: u32,
    cstride: u32,
    kh: u32,
    kw: u32,
    kpad: u32,
    hout: u32,
    wout: u32,
    pt: i32,
    pl: i32,
    stride: u32,
    mp: u32,
    tok0: u32,
}
#[repr(C)]
struct PadArgs {
    h: u32,
    w: u32,
    mp: u32,
    vpt: u32,
    vshift: u32,
}
#[repr(C)]
struct PadGnArgs {
    h: u32,
    w: u32,
    mp: u32,
    vpt: u32,
    vshift: u32,
    ch: u32,
    groups: u32,
}
#[repr(C)]
struct ConvTapArgs {
    cin: u32,
    kpad: u32,
    npad: u32,
}
#[repr(C)]
struct ConvDirectArgs {
    h: u32,
    w: u32,
    cin: u32,
    n: u32,
    npad: u32,
    mp: u32,
    has_bias: u32,
    has_resid: u32,
}
#[repr(C)]
struct GnArgs {
    nsamples: u32,
    elems: u32,
    ch: u32,
    groups: u32,
    eps: f32,
}
#[repr(C)]
struct GnStatsArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    rows_per_chunk: u32,
}
#[repr(C)]
struct GnFinArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    nchunks: u32,
    eps: f32,
}
#[repr(C)]
struct GnApplyArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    act: u32,
}
#[repr(C)]
struct TransposeArgs {
    rows: u32,
    cols: u32,
    mp: u32,
}
#[repr(C)]
struct UpsampleArgs {
    h: u32,
    w: u32,
    ch: u32,
    vpt: u32,
    vshift: u32,
}
#[repr(C)]
struct VaeQkArgs {
    rows: u32,
    mp: u32,
    gxm: u32,
    gyn: u32,
    bm: u32,
    bn: u32,
}
#[repr(C)]
struct VaeSoftmaxArgs {
    rows: u32,
    mp: u32,
    ntok: u32,
    scale: f32,
}
#[repr(C)]
struct VaePvArgs {
    mp: u32,
    ntok: u32,
    rows: u32,
    gxm: u32,
    gyn: u32,
    bm: u32,
    bn: u32,
}
#[repr(C)]
struct WaveletArgs {
    ch: u32,
    h: u32,
    w: u32,
    radius: i32,
}
#[repr(C)]
struct CombineArgs {
    n: u32,
}
#[repr(C)]
struct EulerArgs {
    n: u32,
    t_norm: f32,
    s_norm: f32,
}

#[repr(C)]
struct Conv3dPackArgs {
    cout: u32,
    cin: u32,
    npad: u32,
    kt9: u32,
}

#[repr(C)]
struct PackConv3dTArgs {
    cout: u32,
    cin: u32,
    kt: u32,
    kt9: u32,
    npad: u32,
    ktcin: u32,
}
#[repr(C)]
struct PadInterArgs {
    h: u32,
    w: u32,
    mp: u32,
    cin: u32,
    t: u32,
    ttot: u32,
    mem: u32,
    vpt: u32,
    vshift: u32,
    groups: u32,
    has_norm: u32,
    gn_window: u32,
}
#[repr(C)]
struct Conv3dInterMemArgs {
    h: u32,
    w: u32,
    mp: u32,
    cin: u32,
    ttot: u32,
    mem: u32,
    vpt: u32,
    vshift: u32,
}#[repr(C)]
struct MemUpdateArgs {
    frame_halves: u32,
    kt: u32,
    st: u32,
    t: u32,
    m: u32,
    active: u32,
}
#[repr(C)]
struct PadVideoArgs {
    h: u32,
    w: u32,
    mp: u32,
    cin: u32,
    t: u32,
    vpt: u32,
    vshift: u32,
}
#[repr(C)]
struct PadVideoGnArgs {
    h: u32,
    w: u32,
    mp: u32,
    cin: u32,
    t: u32,
    vpt: u32,
    vshift: u32,
    groups: u32,
    gn_window: u32,
}
#[repr(C)]
struct GnStatsVideoArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    frames: u32,
    rows_per_chunk: u32,
    nchunks: u32,
    window: u32,
}
#[repr(C)]
struct GnFinVideoArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    nchunks: u32,
    frames: u32,
    window: u32,
    eps: f32,
}
#[repr(C)]
struct GnApplyVideoArgs {
    elems: u32,
    ch: u32,
    groups: u32,
    act: u32,
    frames: u32,
}
#[repr(C)]
struct QuantConv3dW8Args {
    cout: u32,
    cin: u32,
    npad: u32,
    kt9: u32,
}
#[repr(C)]
struct PadVideoQ8Args {
    h: u32,
    w: u32,
    mp: u32,
    cin: u32,
    t: u32,
    groups: u32,
    has_norm: u32,
    gn_window: u32,
}

/// Number of frames grouped together for video VAE GroupNorm statistics.
/// 1 = per-frame (ComfyUI causal_norm_wrapper semantics, default; makes sliced
/// VAE decode bit-exact with full-pass). N>1 shares one affine across N consecutive
/// frames within each causal slice; N>=slice length reproduces the legacy whole-slice
/// stats. Unlike a full-pass VAE switch, this never bypasses causal slicing or the
/// memory budget. Set with SV_GN_SLICE_FRAMES=N (clamped to >=1).
pub fn gn_slice_frames() -> usize {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("SV_GN_SLICE_FRAMES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1)
    })
}
#[derive(Clone, Copy)]
#[repr(C)]
struct Conv3dArgs {
    h: u32,
    w: u32,
    cin: u32,
    n: u32,
    npad: u32,
    mp: u32,
    t: u32,
    tin: u32,
    mem: u32,
    causal_pad: u32,
    kt: u32,
    has_bias: u32,
    has_res: u32,
    mem_swap: u32,
}
#[derive(Clone, Copy)]
pub struct Im2col3dArgsP {
    pub h: usize,
    pub w: usize,
    pub cin: usize,
    pub kt: usize,
    pub kpad: usize,
    pub hout: usize,
    pub wout: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: i32,
    pub pw: i32,
    pub st_t: usize,
    pub tin: usize,
    pub tout: usize,
    pub mem_frames: usize,
    pub mem_swap: bool,
    pub causal_pad: usize,
    pub mp: usize,
    pub tok0: usize,
}
#[repr(C)]
struct Im2col3dArgs {
    h: u32,
    w: u32,
    cin: u32,
    kt: u32,
    kpad: u32,
    hout: u32,
    wout: u32,
    sh: u32,
    sw: u32,
    ph: i32,
    pw: i32,
    st_t: u32,
    tin: u32,
    tout: u32,
    mem: u32,
    mem_swap: u32,
    causal_pad: u32,
    mp: u32,
    tok0: u32,
}
#[repr(C)]
struct UpscaleLinArgs {
    m: u32,
    k: u32,
    n: u32,
    mp: u32,
    npad: u32,
    t: u32,
    h: u32,
    w: u32,
    c: u32,
    tf: u32,
    drop: u32,
    has_bias: u32,
}
#[repr(C)]
struct CopyF16Args {
    n8: u32,
    n: u32,
}

pub struct Ops {
    pub zero: Buf,
    w8: Cell<bool>,
    quant_req: Cell<u32>,
    w8_bn_max: Cell<u32>,
    w8_q: RefCell<Buf>,
    w8_xs: RefCell<Buf>,
    retired: RefCell<Vec<Buf>>,
    // Must drop after every Buf above (Buf::drop touches MetalCtx).
    pub ctx: Box<MetalCtx>,
}

impl Ops {
    pub fn new(src: &str) -> Result<Self, String> {
        let ctx = MetalCtx::new(src)?;
        let zero = ctx.alloc(256, true);
        let w8_q = RefCell::new(ctx.alloc(16, true));
        let w8_xs = RefCell::new(ctx.alloc(16, true));
        let w8_bn_max = std::env::var("SV_W8_BN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let quant_req = std::env::var("SV_QUANT_REQ")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        Ok(Ops {
            ctx,
            zero,
            w8: Cell::new(true),
            quant_req: Cell::new(quant_req),
            w8_bn_max: Cell::new(w8_bn_max),
            w8_q,
            w8_xs,
            retired: RefCell::new(Vec::new()),
        })
    }

    pub fn set_w8(&self, on: bool) {
        self.w8.set(on);
    }

    pub fn set_quant_req(&self, bits: u32) {
        self.quant_req.set(bits);
    }

    pub fn quant_req(&self) -> u32 {
        self.quant_req.get()
    }

    pub fn w8_on(&self) -> bool {
        self.w8.get()
    }

    pub fn submit(&self) -> Result<(), String> {
        self.ctx.submit()?;
        self.retired.borrow_mut().clear();
        Ok(())
    }

    pub fn dispatch_1d(&self, kernel: &str, n: usize, bufs: &[&Buf], params: &[u8]) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let gx = ((n + 255) / 256) as u32;
        self.ctx.dispatch(kernel, (gx, 1, 1), (256, 1, 1), bufs, Some(params))
    }

    fn dispatch_2d(&self, kernel: &str, rows: usize, cols: usize, bufs: &[&Buf], params: &[u8]) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let gx = ((cols + 255) / 256) as u32;
        self.ctx.dispatch(kernel, (gx, rows as u32, 1), (256, 1, 1), bufs, Some(params))
    }

    pub fn linear(&self, x: &Buf, lin: &Linear, m: usize, mp: usize, out: &Buf, act: u32) -> Result<(), String> {
        const CHUNK_BYTES: usize = 256 << 20;
        let row_bytes = lin.kp as usize * 2;
        let max_rows = ((CHUNK_BYTES / row_bytes) / 128 * 128).max(128);
        if lin.is_w8() {
            let row_bytes = lin.kp as usize;
            let max_rows = ((CHUNK_BYTES / (row_bytes * 2)) / 128 * 128).max(128).min(16384);
            if m <= max_rows {
                return self.linear_w8_quant(x, lin, m, mp, out, act, 0, None);
            }
            let mut r0 = 0usize;
            while r0 < m {
                let cm = (m - r0).min(max_rows);
                let off = r0 * row_bytes * 2;
                let xv = unsafe { x.view(off, x.bytes().saturating_sub(off)) };
                self.linear_w8_quant(&xv, lin, cm, align128(cm), out, act, r0, None)?;
                r0 += cm;
            }
            return Ok(());
        }
        if m <= max_rows {
            return self.linear_at(x, lin, m, mp, out, act, 0);
        }
        let mut r0 = 0usize;
        while r0 < m {
            let cm = (m - r0).min(max_rows);
            let off = r0 * row_bytes;
            let xv = unsafe { x.view(off, x.bytes().saturating_sub(off)) };
            self.linear_at(&xv, lin, cm, align128(cm), out, act, r0)?;
            r0 += cm;
        }
        Ok(())
    }

    pub fn linear_row0(
        &self,
        x: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        out: &Buf,
        act: u32,
        out_row0: usize,
    ) -> Result<(), String> {
        if lin.is_w8() {
            return Err("linear_row0 requires f16 linear".into());
        }
        self.linear_at(x, lin, m, mp, out, act, out_row0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_row0_any(
        &self,
        x: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        out: &Buf,
        act: u32,
        out_row0: usize,
    ) -> Result<(), String> {
        if lin.is_w8() {
            self.linear_w8_quant(x, lin, m, mp, out, act, out_row0, None)
        } else {
            self.linear_at(x, lin, m, mp, out, act, out_row0)
        }
    }

    pub fn linear_mul(&self, x: &Buf, lin: &Linear, m: usize, mp: usize, out: &Buf, act: u32, mulbuf: &Buf) -> Result<(), String> {
        if lin.is_w8() {
            const CHUNK_BYTES: usize = 256 << 20;
            let row_bytes = lin.kp as usize;
            let max_rows = ((CHUNK_BYTES / (row_bytes * 2)) / 128 * 128).max(128).min(16384);
            if m <= max_rows {
                return self.linear_w8_quant(x, lin, m, mp, out, act, 0, Some(mulbuf));
            }
            let mut r0 = 0usize;
            while r0 < m {
                let cm = (m - r0).min(max_rows);
                let off = r0 * row_bytes * 2;
                let xv = unsafe { x.view(off, x.bytes().saturating_sub(off)) };
                self.linear_w8_quant(&xv, lin, cm, align128(cm), out, act, r0, Some(mulbuf))?;
                r0 += cm;
            }
            return Ok(());
        }
        self.linear(x, lin, m, mp, out, act)?;
        self.mul(out, mulbuf, out, m * lin.n as usize)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_w8_quant(
        &self,
        x: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        out: &Buf,
        act: u32,
        out_row0: usize,
        mul: Option<&Buf>,
    ) -> Result<(), String> {
        let k = lin.kp as usize;
        let need_q = mp * k;
        let need_s = mp * 4;
        let qv = {
            let mut b = self.w8_q.borrow_mut();
            if b.bytes() < need_q {
                let old = std::mem::replace(&mut *b, self.ctx.alloc(need_q, false));
                self.retired.borrow_mut().push(old);
            }
            unsafe { b.view(0, need_q) }
        };
        let sv = {
            let mut b = self.w8_xs.borrow_mut();
            if b.bytes() < need_s {
                let old = std::mem::replace(&mut *b, self.ctx.alloc(need_s, false));
                self.retired.borrow_mut().push(old);
            }
            unsafe { b.view(0, need_s) }
        };
        self.quant_rows_f16(x, &qv, &sv, m, k)?;
        self.linear_w8_at(&qv, &sv, lin, m, mp, out, act, out_row0, mul)
    }

    fn quant_rows_f16(&self, x: &Buf, q: &Buf, scales: &Buf, rows: usize, k: usize) -> Result<(), String> {
        let args = QuantRowsArgs { rows: rows as u32, k: k as u32, kpad: k as u32 };
        self.ctx
            .dispatch("quant_rows_f16", (rows as u32, 1, 1), (256, 1, 1), &[x, q, scales], Some(bytes_of(&args)))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_w8_at(
        &self,
        qx: &Buf,
        xs: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        out: &Buf,
        act: u32,
        out_row0: usize,
        mul: Option<&Buf>,
    ) -> Result<(), String> {
        let gx = ((m + 127) / 128) as u32;
        let gy = lin.np / 128;
        let mut bn = if gx >= 8 && gy >= 8 {
            4u32
        } else if gx >= 4 && gy >= 4 {
            2u32
        } else {
            1u32
        };
        while bn > 1 && (bn > self.w8_bn_max.get() || gy % bn != 0) {
            bn /= 2;
        }
        let has_bias = lin.bias.is_some() as u32;
        let has_mul = mul.is_some() as u32;
        let args = LinearW8Args {
            m: m as u32,
            k: lin.kp,
            n: lin.n,
            mp: mp as u32,
            npad: lin.np,
            has_bias,
            act,
            out_row0: out_row0 as u32,
            gxm: gx,
            gyn: gy,
            bm: gx,
            bn,
            has_mul,
        };
        let bias: &Buf = match &lin.bias {
            Some(b) => b,
            None => &self.zero,
        };
        let mb: &Buf = mul.unwrap_or(&self.zero);
        let wq: &Buf = lin.wq.as_deref().ok_or("not a w8 linear")?;
        let wsc: &Buf = lin.wsc.as_deref().ok_or("not a w8 linear")?;
        self.ctx.dispatch(
            "linear_w8_swz",
            (gx * gy, 1, 1),
            (256, 1, 1),
            &[qx, wq, xs, wsc, bias, out, mb],
            Some(bytes_of(&args)),
        )
    }

    fn linear_at(
        &self,
        x: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        out: &Buf,
        act: u32,
        out_row0: usize,
    ) -> Result<(), String> {
        let has_bias = lin.bias.is_some() as u32;
        let args = LinearArgs {
            m: m as u32,
            k: lin.kp,
            n: lin.n,
            mp: mp as u32,
            npad: lin.np,
            has_bias,
            act,
            out_row0: out_row0 as u32,
        };
        let bias: &Buf = match &lin.bias {
            Some(b) => b,
            None => &self.zero,
        };
        let w: &Buf = lin.w.as_deref().ok_or("not a f16 linear")?;
        let grid = (((m + 127) / 128) as u32, lin.np / 64, 1);
        self.ctx
            .dispatch("linear_f16", grid, (256, 1, 1), &[x, w, bias, out], Some(bytes_of(&args)))
    }

    pub fn silu(&self, x: &Buf, y: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("silu_f16_k", n, &[x, y], bytes_of(&ElemArgs { n: n as u32 }))
    }
    pub fn cast_f32_f16(&self, x: &Buf, y: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("cast_f32_f16_k", n, &[x, y], bytes_of(&ElemArgs { n: n as u32 }))
    }
    pub fn cast_f16_f32(&self, x: &Buf, y: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("cast_f16_f32_k", n, &[x, y], bytes_of(&ElemArgs { n: n as u32 }))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_q8_f32(
        &self,
        x: &Buf,
        wq: &Buf,
        sc: &Buf,
        bi: &Buf,
        bias: Option<&Buf>,
        out: &Buf,
        n: usize,
        k: usize,
        act: u32,
    ) -> Result<(), String> {
        let args = MatVecArgs {
            n: n as u32,
            k: k as u32,
            has_bias: bias.is_some() as u32,
            act,
        };
        let b: &Buf = bias.unwrap_or(&self.zero);
        self.dispatch_1d("matvec_q8_f32_k", n, &[x, wq, sc, bi, b, out], bytes_of(&args))
    }
    pub fn mul(&self, x: &Buf, y_in: &Buf, out: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("mul_f16_k", n, &[x, y_in, out], bytes_of(&ElemArgs { n: n as u32 }))
    }
    pub fn add(&self, x: &Buf, y_in: &Buf, out: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("add_f16_k", n, &[x, y_in, out], bytes_of(&ElemArgs { n: n as u32 }))
    }
    pub fn scale(&self, x: &Buf, y: &Buf, n: usize, s: f32, div: bool) -> Result<(), String> {
        let args = ScaleArgs { n: n as u32, s, div: div as u32 };
        self.dispatch_1d("scale_f16_k", n, &[x, y], bytes_of(&args))
    }
    pub fn take16(&self, x: &Buf, y: &Buf, n: usize, s: f32) -> Result<(), String> {
        let args = ScaleArgs { n: n as u32, s, div: 0 };
        self.dispatch_1d("take16_f16_k", n, &[x, y], bytes_of(&args))
    }

    pub fn rmsnorm(&self, x: &Buf, w: Option<&Buf>, out: &Buf, rows: usize, dim: usize, eps: f32) -> Result<(), String> {
        let (has_w, wp) = match w {
            Some(b) => (1u32, b),
            None => (0u32, &self.zero),
        };
        let args = RmsNormArgs { rows: rows as u32, dim: dim as u32, has_w, eps };
        let grid = (((rows + 7) / 8) as u32, 1, 1);
        self.ctx
            .dispatch("rmsnorm_f16_k", grid, (256, 1, 1), &[x, wp, out], Some(bytes_of(&args)))
    }

    pub fn build_mod(&self, emb: &Buf, param: &Buf, out: &Buf, dim: usize, layer: u32, mode: u32) -> Result<(), String> {
        let args = BuildModArgs { dim: dim as u32, layer, mode };
        self.dispatch_1d("build_mod_f16_k", dim, &[emb, param, out], bytes_of(&args))
    }
    pub fn build_mod_all(&self, emb: &Buf, params: &Buf, out: &Buf, dim: usize, nslots: usize) -> Result<(), String> {
        let args = BuildModAllArgs { dim: dim as u32, nslots: nslots as u32 };
        self.dispatch_1d("build_mod_all_f16_k", dim * nslots, &[emb, params, out], bytes_of(&args))
    }

    pub fn mod_in(&self, x: &Buf, scale: &Buf, shift: &Buf, out: &Buf, rows: usize, dim: usize) -> Result<(), String> {
        let args = ModArgs { rows: rows as u32, dim: dim as u32 };
        self.dispatch_1d("mod_in_f16_k", rows * dim, &[x, scale, shift, out], bytes_of(&args))
    }
    pub fn mod_gate(&self, x: &Buf, gate: &Buf, out: &Buf, rows: usize, dim: usize) -> Result<(), String> {
        let args = ModArgs { rows: rows as u32, dim: dim as u32 };
        self.dispatch_1d("mod_gate_f16_k", rows * dim, &[x, gate, out], bytes_of(&args))
    }
    pub fn gate_add(&self, x: &Buf, gate: &Buf, res: &Buf, out: &Buf, rows: usize, dim: usize) -> Result<(), String> {
        let args = ModArgs { rows: rows as u32, dim: dim as u32 };
        self.dispatch_1d("gate_add_f16_k", rows * (dim / 4), &[x, gate, res, out], bytes_of(&args))
    }

    pub fn rmsnorm_f32(&self, x: &Buf, w: Option<&Buf>, out: &Buf, rows: usize, dim: usize, eps: f32) -> Result<(), String> {
        let (has_w, wp) = match w {
            Some(b) => (1u32, b),
            None => (0u32, &self.zero),
        };
        let args = RmsNormArgs { rows: rows as u32, dim: dim as u32, has_w, eps };
        let grid = (((rows + 7) / 8) as u32, 1, 1);
        self.ctx
            .dispatch("rmsnorm_f32_k", grid, (256, 1, 1), &[x, wp, out], Some(bytes_of(&args)))
    }

    pub fn mod_in_f32(&self, x: &Buf, scale: &Buf, shift: &Buf, out: &Buf, rows: usize, dim: usize) -> Result<(), String> {
        let args = ModArgs { rows: rows as u32, dim: dim as u32 };
        self.dispatch_1d("mod_in_f32in_k", rows * dim, &[x, scale, shift, out], bytes_of(&args))
    }

    pub fn gate_add_f32(&self, x: &Buf, gate: &Buf, res: &Buf, out: &Buf, rows: usize, dim: usize) -> Result<(), String> {
        let args = ModArgs { rows: rows as u32, dim: dim as u32 };
        self.dispatch_1d("gate_add_f32res_k", rows * dim, &[x, gate, res, out], bytes_of(&args))
    }

    pub fn cast_f16_to_f32(&self, x: &Buf, out: &Buf, n: usize) -> Result<(), String> {
        let args = ElemArgs { n: n as u32 };
        self.dispatch_1d("cast_f16_to_f32_k", n, &[x, out], bytes_of(&args))
    }

    pub fn cast_f32_to_f16(&self, x: &Buf, out: &Buf, n: usize) -> Result<(), String> {
        let args = ElemArgs { n: n as u32 };
        self.dispatch_1d("cast_f32_to_f16_k", n, &[x, out], bytes_of(&args))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn patchify(&self, lat: &Buf, cond: &Buf, out: &Buf, tl: usize, hl: usize, wl: usize, hp: usize, wp: usize, kpad: usize) -> Result<(), String> {
        let ntoks = tl * hp * wp;
        let mp = align128(ntoks);
        let args = PatchifyArgs {
            hl: hl as u32,
            wl: wl as u32,
            hp: hp as u32,
            wp: wp as u32,
            kpad: kpad as u32,
            mp: mp as u32,
            tl: tl as u32,
        };
        self.ctx
            .dispatch("patchify_f16_k", (mp as u32, 1, 1), (256, 1, 1), &[lat, cond, out], Some(bytes_of(&args)))
    }
    pub fn unpatchify(&self, input: &Buf, lat: &Buf, tl: usize, hp: usize, wp: usize) -> Result<(), String> {
        let args = UnpatchArgs { hp: hp as u32, wp: wp as u32, k: 64, tl: tl as u32 };
        let ntoks = tl * hp * wp;
        self.ctx
            .dispatch("unpatchify_f16_k", (ntoks as u32, 1, 1), (256, 1, 1), &[input, lat], Some(bytes_of(&args)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep(
        &self,
        qkv_vid: &Buf,
        qkv_txt: &Buf,
        nq_vid: &Buf,
        nk_vid: &Buf,
        nq_txt: &Buf,
        nk_txt: &Buf,
        freqs: &Buf,
        tokens: &Buf,
        wins: &Buf,
        batches: &Buf,
        q: &Buf,
        k: &Buf,
        vt: &Buf,
        heads: u32,
        n_windows: u32,
        txt_len: u32,
        qkv_dim: u32,
        eps: f32,
        rope_fdim: u32,
        rope_mode: u32,
    ) -> Result<(), String> {
        let args = AttnPrepArgs { heads, n_windows, txt_len, qkv_dim, eps, rope_fdim, rope_mode };
        let bufs = [qkv_vid, qkv_txt, nq_vid, nk_vid, nq_txt, nk_txt, freqs, tokens, wins, batches, q, k, vt];
        self.ctx
            .dispatch("attn_prep_f16_k", (n_windows, heads, 1), (128, 1, 1), &bufs, Some(bytes_of(&args)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep_txt_global(
        &self,
        qkv_vid: &Buf,
        qkv_txt: &Buf,
        nk_vid: &Buf,
        nq_txt: &Buf,
        nk_txt: &Buf,
        tokens: &Buf,
        batches: &Buf,
        q: &Buf,
        k: &Buf,
        vt: &Buf,
        heads: u32,
        l: usize,
        txt_len: usize,
        qkv_dim: u32,
        dim: u32,
        eps: f32,
        mp_txt: u32,
    ) -> Result<(), String> {
        let args = AttnTxtGlobalArgs { heads, l: l as u32, txt_len: txt_len as u32, qkv_dim, dim, eps };
        let bufs = [qkv_vid, qkv_txt, nk_vid, nq_txt, nk_txt, tokens, batches, q, k, vt];
        self.ctx
            .dispatch("attn_prep_txt_global", (mp_txt.div_ceil(4), heads, 1), (128, 1, 1), &bufs, Some(bytes_of(&args)))
    }

    pub fn attn_gather_txt_global(
        &self,
        attn_out: &Buf,
        batches: &Buf,
        txt_out: &Buf,
        heads: u32,
        txt_len: u32,
        dim: u32,
    ) -> Result<(), String> {
        let args = AttnGatherDirectArgs { heads, txt_len, dim };
        self.ctx
            .dispatch("attn_gather_txt_global", (txt_len, heads, 1), (128, 1, 1), &[attn_out, batches, txt_out], Some(bytes_of(&args)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_qk(&self, q: &Buf, k: &Buf, scores: &Buf, batches: &Buf, n_batches: u32, max_mp: u32, batch0: u32) -> Result<(), String> {
        let args = AttnQkArgs { n_batches, max_mp, batch0 };
        let grid = ((max_mp + 127) / 128, (max_mp + 63) / 64, n_batches);
        self.ctx
            .dispatch("attn_qk_f16_k", grid, (256, 1, 1), &[q, k, scores, batches], Some(bytes_of(&args)))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attn_softmax(&self, scores: &Buf, p: &Buf, batches: &Buf, n_batches: u32, max_mp: u32, scale: f32, batch0: u32) -> Result<(), String> {
        let args = AttnSoftmaxArgs { n_batches, max_mp, batch0, scale };
        let grid = ((max_mp + 7) / 8, n_batches, 1);
        self.ctx
            .dispatch("attn_softmax_f16_k", grid, (256, 1, 1), &[scores, p, batches], Some(bytes_of(&args)))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attn_pv(&self, p: &Buf, vt: &Buf, out: &Buf, batches: &Buf, n_batches: u32, max_mp: u32, batch0: u32) -> Result<(), String> {
        let args = AttnPvArgs { n_batches, max_mp, batch0 };
        let grid = ((max_mp + 127) / 128, 2, n_batches);
        self.ctx
            .dispatch("attn_pv_f16_k", grid, (256, 1, 1), &[p, vt, out, batches], Some(bytes_of(&args)))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gather_vid(
        &self,
        attn_out: &Buf,
        tokens: &Buf,
        wins: &Buf,
        batches: &Buf,
        vid_out: &Buf,
        heads: u32,
        n_windows: u32,
    ) -> Result<(), String> {
        let args = AttnGatherVidArgs { heads, n_windows, dim: heads * 128 };
        let bufs = [attn_out, tokens, wins, batches, vid_out];
        self.ctx
            .dispatch("attn_gather_vid_f16_k", (n_windows, heads, 1), (128, 1, 1), &bufs, Some(bytes_of(&args)))
    }
    pub fn attn_gather_txt(
        &self,
        attn_out: &Buf,
        wins: &Buf,
        batches: &Buf,
        txt_out: &Buf,
        heads: u32,
        n_windows: u32,
        txt_len: u32,
    ) -> Result<(), String> {
        let args = AttnGatherTxtArgs { heads, n_windows, txt_len, dim: heads * 128 };
        let bufs = [attn_out, wins, batches, txt_out];
        self.ctx
            .dispatch("attn_gather_txt_f16_k", (txt_len, heads, 1), (128, 1, 1), &bufs, Some(bytes_of(&args)))
    }

    pub fn euler_step(&self, sample: &Buf, noise: &Buf, out: &Buf, n: usize, t_norm: f32, s_norm: f32) -> Result<(), String> {
        let args = EulerArgs { n: n as u32, t_norm, s_norm };
        self.dispatch_1d("euler_step_f16_k", n, &[sample, noise, out], bytes_of(&args))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn im2col(
        &self,
        x: &Buf,
        out: &Buf,
        h: usize,
        w: usize,
        cin: usize,
        hout: usize,
        wout: usize,
        kpad: usize,
        pt: i32,
        pl: i32,
        stride: usize,
        tok0: usize,
        mp: usize,
    ) -> Result<(), String> {
        let args = Im2ColArgs {
            h: h as u32,
            w: w as u32,
            cin: cin as u32,
            cstride: cin as u32,
            kh: 3,
            kw: 3,
            kpad: kpad as u32,
            hout: hout as u32,
            wout: wout as u32,
            pt,
            pl,
            stride: stride as u32,
            mp: mp as u32,
            tok0: tok0 as u32,
        };
        let params = bytes_of(&args);
        let cin = args.cin as usize;
        if args.kh == 3 && args.kw == 3 && args.kpad as usize == 9 * cin && cin % 8 == 0 && cin <= 2048 {
            let c8 = cin / 8;
            let tpg = 256 / c8;
            let ng = (mp + tpg - 1) / tpg;
            self.ctx
                .dispatch("im2col3x3_v8_k", (ng as u32, 1, 1), (256, 1, 1), &[x, out], Some(params))
        } else {
            self.ctx
                .dispatch("im2col_f16_k", (mp as u32, 1, 1), (256, 1, 1), &[x, out], Some(params))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn im2col_quant(
        &self,
        x: &Buf,
        out: &Buf,
        scales: &Buf,
        h: usize,
        w: usize,
        cin: usize,
        hout: usize,
        wout: usize,
        kpad: usize,
        pt: i32,
        pl: i32,
        stride: usize,
        tok0: usize,
        mp: usize,
    ) -> Result<(), String> {
        let args = Im2ColArgs {
            h: h as u32,
            w: w as u32,
            cin: cin as u32,
            cstride: cin as u32,
            kh: 3,
            kw: 3,
            kpad: kpad as u32,
            hout: hout as u32,
            wout: wout as u32,
            pt,
            pl,
            stride: stride as u32,
            mp: mp as u32,
            tok0: tok0 as u32,
        };
        self.ctx
            .dispatch("im2col_quant_f16", (mp as u32, 1, 1), (256, 1, 1), &[x, out, scales], Some(bytes_of(&args)))
    }

    #[allow(clippy::too_many_arguments)]
    fn groupnorm_impl(
        &self,
        x: &Buf,
        w: &Buf,
        b: &Buf,
        out: &Buf,
        elems: usize,
        ch: usize,
        groups: u32,
        eps: f32,
        act: u32,
    ) -> Result<(), String> {
        let qpr = ch / 4;
        if ch % 4 != 0 || !qpr.is_power_of_two() || 256 % qpr != 0 || ((ch / groups as usize) % 4 != 0) {
            let args = GnArgs {
                nsamples: 1,
                elems: elems as u32,
                ch: ch as u32,
                groups,
                eps,
            };
            let k = if act == 1 { "groupnorm_silu_f16_k" } else { "groupnorm_f16_k" };
            return self
                .ctx
                .dispatch(k, (groups, 1, 1), (256, 1, 1), &[x, w, b, out], Some(bytes_of(&args)));
        }
        let stats = self.ctx.alloc(groups as usize * 2 * 4, false);
        self.gn_stats(x, &stats, elems, ch, groups, eps)?;
        self.gn_apply(x, w, b, &stats, out, elems, ch, groups, act)
    }

    pub fn gn_stats(&self, x: &Buf, stats: &Buf, elems: usize, ch: usize, groups: u32, eps: f32) -> Result<(), String> {
        let rows_per_chunk = ((elems + 255) / 256).clamp(1, 4096) as u32;
        let nchunks = ((elems as u32) + rows_per_chunk - 1) / rows_per_chunk;
        let part_bytes = nchunks as usize * groups as usize * 2 * 4;
        let part = self.ctx.alloc(part_bytes, false);
        let a1 = GnStatsArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            rows_per_chunk,
        };
        self.ctx
            .dispatch("gn_stats_f16_k", (nchunks, 1, 1), (256, 1, 1), &[x, &part], Some(bytes_of(&a1)))?;
        let a2 = GnFinArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            nchunks,
            eps,
        };
        self.ctx
            .dispatch("gn_finalize_f16_k", (1, 1, 1), (256, 1, 1), &[&part, stats], Some(bytes_of(&a2)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gn_apply(
        &self,
        x: &Buf,
        w: &Buf,
        b: &Buf,
        stats: &Buf,
        out: &Buf,
        elems: usize,
        ch: usize,
        groups: u32,
        act: u32,
    ) -> Result<(), String> {
        let qpr = ch / 4;
        let a3 = GnApplyArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            act,
        };
        self.dispatch_1d("gn_apply_f16_k", elems * qpr, &[x, w, b, stats, out], bytes_of(&a3))
    }

    pub fn groupnorm(&self, x: &Buf, w: &Buf, b: &Buf, out: &Buf, elems: usize, ch: usize, groups: u32, eps: f32) -> Result<(), String> {
        self.groupnorm_impl(x, w, b, out, elems, ch, groups, eps, 0)
    }

    pub fn groupnorm_silu(&self, x: &Buf, w: &Buf, b: &Buf, out: &Buf, elems: usize, ch: usize, groups: u32, eps: f32) -> Result<(), String> {
        self.groupnorm_impl(x, w, b, out, elems, ch, groups, eps, 1)
    }

    pub fn pad_image(&self, x: &Buf, pad: &Buf, h: usize, w: usize, cin: usize, mp: usize) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = PadArgs {
            h: h as u32,
            w: w as u32,
            mp: mp as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
        };
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pad_img_f16_k",
            (gx, (h + 2) as u32, 1),
            (256, 1, 1),
            &[x, pad],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_image_gn(
        &self,
        x: &Buf,
        w: &Buf,
        bias: &Buf,
        stats: &Buf,
        pad: &Buf,
        h: usize,
        w_: usize,
        cin: usize,
        mp: usize,
        groups: u32,
    ) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = PadGnArgs {
            h: h as u32,
            w: w_ as u32,
            mp: mp as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
            ch: cin as u32,
            groups,
        };
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pad_img_gn_silu_f16_k",
            (gx, (h + 2) as u32, 1),
            (256, 1, 1),
            &[x, w, bias, stats, pad],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv3x3_direct(
        &self,
        pad: &Buf,
        wt: &Buf,
        bias: Option<&Buf>,
        out: &Buf,
        resid: Option<&Buf>,
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        npad: usize,
        mp: usize,
    ) -> Result<(), String> {
        let has_bias = bias.is_some() as u32;
        let has_resid = resid.is_some() as u32;
        let args = ConvDirectArgs {
            h: h as u32,
            w: w as u32,
            cin: cin as u32,
            n: cout as u32,
            npad: npad as u32,
            mp: mp as u32,
            has_bias,
            has_resid,
        };
        let b: &Buf = bias.unwrap_or(&self.zero);
        let r: &Buf = resid.unwrap_or(&self.zero);
        let gx = ((w + 127) / 128) as u32;
        let use128 = cin % 128 == 0
            && cout >= 128
            && npad % 128 == 0
            && std::env::var("SV_CONV_TILE128").map(|v| v != "0").unwrap_or(true);
        let (kernel, gy) = if use128 {
            ("conv3x3_f16_128", (npad / 128) as u32)
        } else {
            ("conv3x3_f16", (npad / 64) as u32)
        };
        self.ctx.dispatch(
            kernel,
            (gx, gy, h as u32),
            (256, 1, 1),
            &[pad, wt, b, out, r],
            Some(bytes_of(&args)),
        )
    }

    pub fn transpose_vt(&self, v: &Buf, vt: &Buf, rows: usize, cols: usize, mp: usize) -> Result<(), String> {
        let args = TransposeArgs { rows: rows as u32, cols: cols as u32, mp: mp as u32 };
        self.dispatch_1d("transpose_vt_f16_k", rows * cols, &[v, vt], bytes_of(&args))
    }

    pub fn upsample_shuffle(&self, up: &Buf, out: &Buf, h: usize, w: usize, ch: usize) -> Result<(), String> {
        let vpt = (ch / 8) as u32;
        let args = UpsampleArgs {
            h: h as u32,
            w: w as u32,
            ch: ch as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
        };
        self.dispatch_1d("upsample_shuffle_f16_k", h * 2 * w * 2 * (ch / 8), &[up, out], bytes_of(&args))
    }

    /// q is a [rows][512] view, k is [mp][512], scores is [rows][mp] (f32).
    pub fn vae_qk(&self, q: &Buf, k: &Buf, scores: &Buf, rows: usize, mp: usize) -> Result<(), String> {
        let gx = ((rows + 127) / 128) as u32;
        let gy = ((mp + 63) / 64) as u32;
        let (bm, bn) = if gx >= 16 && gy >= 16 {
            (8u32, 8u32)
        } else if gx >= 4 && gy >= 4 {
            (4u32, 4u32)
        } else {
            (1u32, 1u32)
        };
        let nblocks = ((gx + bm - 1) / bm) * ((gy + bn - 1) / bn);
        let args = VaeQkArgs {
            rows: rows as u32,
            mp: mp as u32,
            gxm: gx,
            gyn: gy,
            bm,
            bn,
        };
        self.ctx.dispatch(
            "vae_qk_f16_k",
            (nblocks * bm * bn, 1, 1),
            (256, 1, 1),
            &[q, k, scores],
            Some(bytes_of(&args)),
        )
    }
    /// scores is [rows][mp] (f32), p is [rows][mp] (f16); ntok = valid key columns.
    pub fn vae_softmax(&self, scores: &Buf, p: &Buf, rows: usize, mp: usize, ntok: usize, scale: f32) -> Result<(), String> {
        let args = VaeSoftmaxArgs { rows: rows as u32, mp: mp as u32, ntok: ntok as u32, scale };
        let grid = (((rows + 7) / 8) as u32, 1, 1);
        self.ctx
            .dispatch("vae_softmax_f16_k", grid, (256, 1, 1), &[scores, p], Some(bytes_of(&args)))
    }
    /// p is [rows][mp] (f16), vt is [mp][512], out is [rows][512].
    pub fn vae_pv(&self, p: &Buf, vt: &Buf, out: &Buf, rows: usize, mp: usize, ntok: usize) -> Result<(), String> {
        let gx = ((rows + 127) / 128) as u32;
        let gy = 8u32;
        let bm = if gx >= 2 { 2u32 } else { 1u32 };
        let bn = 8u32;
        let nblocks = (gx + bm - 1) / bm;
        let args = VaePvArgs {
            mp: mp as u32,
            ntok: ntok as u32,
            rows: rows as u32,
            gxm: gx,
            gyn: gy,
            bm,
            bn,
        };
        self.ctx.dispatch(
            "vae_pv_f16_k",
            (nblocks * bm * bn, 1, 1),
            (256, 1, 1),
            &[p, vt, out],
            Some(bytes_of(&args)),
        )
    }

    pub fn wavelet_blur(&self, x: &Buf, out: &Buf, ch: usize, h: usize, w: usize, radius: i32) -> Result<(), String> {
        let args = WaveletArgs { ch: ch as u32, h: h as u32, w: w as u32, radius };
        self.dispatch_1d("wavelet_blur_f32_k", h * w * ch, &[x, out], bytes_of(&args))
    }
    pub fn wavelet_combine(&self, high: &Buf, low: &Buf, out: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("wavelet_combine_f32_k", n, &[high, low, out], bytes_of(&CombineArgs { n: n as u32 }))
    }
    pub fn sub_acc(&self, acc: &Buf, cur: &Buf, low: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("sub_acc_f32_k", n, &[acc, cur, low], bytes_of(&CombineArgs { n: n as u32 }))
    }
    pub fn copy_f32(&self, x: &Buf, y: &Buf, n: usize) -> Result<(), String> {
        self.dispatch_1d("copy_f32_k", n, &[x, y], bytes_of(&CombineArgs { n: n as u32 }))
    }

    pub fn copy_f16(&self, x: &Buf, y: &Buf, n: usize) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let n8 = n / 8;
        let total = n8 + (n % 8);
        let gx = ((total + 255) / 256) as u32;
        let args = CopyF16Args { n8: n8 as u32, n: n as u32 };
        self.ctx
            .dispatch("copy_f16_k", (gx, 1, 1), (256, 1, 1), &[x, y], Some(bytes_of(&args)))
    }

    pub fn pack_conv3d_taps(
        &self,
        src: &Buf,
        dst: &Buf,
        cout: usize,
        cin: usize,
        npad: usize,
        kt9: usize,
    ) -> Result<(), String> {
        let args = Conv3dPackArgs {
            cout: cout as u32,
            cin: cin as u32,
            npad: npad as u32,
            kt9: kt9 as u32,
        };
        let total = npad * (cin / 8);
        let gx = ((total + 255) / 256) as u32;
        self.ctx.dispatch(
            "pack_conv3d_taps_f16_k",
            (gx, kt9 as u32, 1),
            (256, 1, 1),
            &[src, dst],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_conv3d_w8(
        &self,
        src: &Buf,
        dst: &Buf,
        wsc: &Buf,
        cout: usize,
        cin: usize,
        kt: usize,
        npad: usize,
    ) -> Result<(), String> {
        let args = QuantConv3dW8Args {
            cout: cout as u32,
            cin: cin as u32,
            npad: npad as u32,
            kt9: (kt * 9) as u32,
        };
        self.ctx.dispatch(
            "quant_conv3d_w8_k",
            (npad as u32, 1, 1),
            (256, 1, 1),
            &[src, dst, wsc],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_video_q8(
        &self,
        x: &Buf,
        w: Option<&Buf>,
        bias: Option<&Buf>,
        stats: Option<&Buf>,
        padq: &Buf,
        psa: &Buf,
        h: usize,
        wd: usize,
        cin: usize,
        mp: usize,
        t: usize,
        groups: u32,
        has_norm: bool,
    ) -> Result<(), String> {
        let args = PadVideoQ8Args {
            h: h as u32,
            w: wd as u32,
            mp: mp as u32,
            cin: cin as u32,
            t: t as u32,
            groups,
            has_norm: has_norm as u32,
            gn_window: gn_slice_frames() as u32,
        };
        let zb = &self.zero;
        let total_tokens = t * (h + 2) * (mp + 2);
        let gx = ((total_tokens + 7) / 8) as u32;
        self.ctx.dispatch(
            "pad_video_q8_k",
            (gx, 1, 1),
            (256, 1, 1),
            &[
                x,
                w.unwrap_or(zb),
                bias.unwrap_or(zb),
                stats.unwrap_or(zb),
                padq,
                psa,
            ],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_direct_w8(
        &self,
        padq: &Buf,
        psa: &Buf,
        memq: Option<&Buf>,
        msa: Option<&Buf>,
        wt: &Buf,
        wsc: &Buf,
        bias: Option<&Buf>,
        out: &Buf,
        resid: Option<&Buf>,
        h: usize,
        wd: usize,
        cin: usize,
        cout: usize,
        npad: usize,
        mp: usize,
        t: usize,
        tin: usize,
        mem_frames: usize,
        mem_swap: bool,
        causal_pad: usize,
        kt: usize,
    ) -> Result<(), String> {
        let args = Conv3dArgs {
            h: h as u32,
            w: wd as u32,
            cin: cin as u32,
            n: cout as u32,
            npad: npad as u32,
            mp: mp as u32,
            t: t as u32,
            tin: tin as u32,
            mem: mem_frames as u32,
            causal_pad: causal_pad as u32,
            kt: kt as u32,
            has_bias: bias.is_some() as u32,
            has_res: resid.is_some() as u32,
            mem_swap: mem_swap as u32,
        };
        let zb = &self.zero;
        let gx = ((wd + 63) / 64) as u32;
        let gy = (npad / 128) as u32;
        self.ctx.dispatch(
            "conv3d_w8_k3",
            (gx, gy, (t * h) as u32),
            (256, 1, 1),
            &[
                padq,
                psa,
                memq.unwrap_or(zb),
                msa.unwrap_or(zb),
                wt,
                wsc,
                bias.unwrap_or(zb),
                out,
                resid.unwrap_or(zb),
            ],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_video(
        &self,
        x: &Buf,
        pad: &Buf,
        h: usize,
        w: usize,
        cin: usize,
        mp: usize,
        t: usize,
    ) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = PadVideoArgs {
            h: h as u32,
            w: w as u32,
            mp: mp as u32,
            cin: cin as u32,
            t: t as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
        };
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pad_video_f16_k",
            (gx, (h + 2) as u32, t as u32),
            (256, 1, 1),
            &[x, pad],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_video_gn(
        &self,
        x: &Buf,
        w: &Buf,
        bias: &Buf,
        stats: &Buf,
        pad: &Buf,
        h: usize,
        w_: usize,
        cin: usize,
        mp: usize,
        t: usize,
        groups: u32,
    ) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = PadVideoGnArgs {
            h: h as u32,
            w: w_ as u32,
            mp: mp as u32,
            cin: cin as u32,
            t: t as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
            groups,
            gn_window: gn_slice_frames() as u32,
        };
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pad_video_gn_silu_f16_k",
            (gx, (h + 2) as u32, t as u32),
            (256, 1, 1),
            &[x, w, bias, stats, pad],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gn_video_stats(
        &self,
        x: &Buf,
        stats: &Buf,
        frames: usize,
        elems: usize,
        ch: usize,
        groups: u32,
        window: usize,
        eps: f32,
    ) -> Result<(), String> {
        let window = window.max(1);
        let nwindows = (frames + window - 1) / window;
        let rows_per_chunk = ((elems + 255) / 256).clamp(1, 4096) as u32;
        let nchunks = ((elems as u32) + rows_per_chunk - 1) / rows_per_chunk;
        let part = self
            .ctx
            .alloc(nwindows * nchunks as usize * groups as usize * 2 * 4, false);
        let a1 = GnStatsVideoArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            frames: frames as u32,
            rows_per_chunk,
            nchunks,
            window: window as u32,
        };
        self.ctx.dispatch(
            "gn_stats_video_f16_k",
            (nchunks, nwindows as u32, 1),
            (256, 1, 1),
            &[x, &part],
            Some(bytes_of(&a1)),
        )?;
        let a2 = GnFinVideoArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            nchunks,
            frames: frames as u32,
            window: window as u32,
            eps,
        };
        self.ctx.dispatch(
            "gn_fin_video_f16_k",
            (nwindows as u32, 1, 1),
            (256, 1, 1),
            &[&part, stats],
            Some(bytes_of(&a2)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gn_video_apply(
        &self,
        x: &Buf,
        w: &Buf,
        b: &Buf,
        stats: &Buf,
        out: &Buf,
        frames: usize,
        elems: usize,
        ch: usize,
        groups: u32,
        act: u32,
    ) -> Result<(), String> {
        let args = GnApplyVideoArgs {
            elems: elems as u32,
            ch: ch as u32,
            groups,
            act,
            frames: frames as u32,
        };
        let total = frames * elems * (ch / 4);
        let gx = ((total + 255) / 256) as u32;
        self.ctx
            .dispatch("gn_apply_video_f16_k", (gx, 1, 1), (256, 1, 1), &[x, w, b, stats, out], Some(bytes_of(&args)))
    }

    pub fn pack_conv3d_taps_t(
        &self,
        src: &Buf,
        dst: &Buf,
        cout: usize,
        cin: usize,
        kt: usize,
        npad: usize,
    ) -> Result<(), String> {
        let kt9 = kt * 9;
        let ktcin = kt * cin;
        let args = PackConv3dTArgs {
            cout: cout as u32,
            cin: cin as u32,
            kt: kt as u32,
            kt9: kt9 as u32,
            npad: npad as u32,
            ktcin: ktcin as u32,
        };
        let vpt = cin / 8;
        let row_vecs = npad * vpt;
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pack_conv3d_taps_t_f16_k",
            (gx, 9, 1),
            (256, 1, 1),
            &[src, dst],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pad_video_inter(
        &self,
        x: &Buf,
        w: Option<&Buf>,
        bias: Option<&Buf>,
        stats: Option<&Buf>,
        mem: Option<&Buf>,
        pad: &Buf,
        h: usize,
        w_: usize,
        cin: usize,
        mp: usize,
        t: usize,
        ttot: usize,
        mem_frames: usize,
        groups: u32,
    ) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = PadInterArgs {
            h: h as u32,
            w: w_ as u32,
            mp: mp as u32,
            cin: cin as u32,
            t: t as u32,
            ttot: ttot as u32,
            mem: mem_frames as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
            groups,
            has_norm: w.is_some() as u32,
            gn_window: gn_slice_frames() as u32,
        };
        let zb = &self.zero;
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "pad_video_inter_f16_k",
            (gx, (h + 2) as u32, ttot as u32),
            (256, 1, 1),
            &[
                x,
                w.unwrap_or(zb),
                bias.unwrap_or(zb),
                stats.unwrap_or(zb),
                mem.unwrap_or(zb),
                pad,
            ],
            Some(bytes_of(&args)),
        )
    }

    pub fn conv3d_inter_mem(
        &self,
        pad: &Buf,
        mem: &Buf,
        h: usize,
        w: usize,
        cin: usize,
        mp: usize,
        ttot: usize,
        mem_frames: usize,
    ) -> Result<(), String> {
        let vpt = (cin / 8) as u32;
        let args = Conv3dInterMemArgs {
            h: h as u32,
            w: w as u32,
            mp: mp as u32,
            cin: cin as u32,
            ttot: ttot as u32,
            mem: mem_frames as u32,
            vpt,
            vshift: vpt.trailing_zeros(),
        };
        let row_vecs = (mp + 2) * (cin / 8);
        let gx = ((row_vecs + 255) / 256) as u32;
        self.ctx.dispatch(
            "conv3d_inter_mem_f16_k",
            (gx, (h + 2) as u32, mem_frames as u32),
            (256, 1, 1),
            &[pad, mem],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_direct(
        &self,
        pad: &Buf,
        mem: Option<&Buf>,
        wt: &Buf,
        bias: Option<&Buf>,
        out: &Buf,
        resid: Option<&Buf>,
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        npad: usize,
        mp: usize,
        t: usize,
        tin: usize,
        mem_frames: usize,
        mem_swap: bool,
        causal_pad: usize,
        kt: usize,
    ) -> Result<(), String> {
        let args = Conv3dArgs {
            h: h as u32,
            w: w as u32,
            cin: cin as u32,
            n: cout as u32,
            npad: npad as u32,
            mp: mp as u32,
            t: t as u32,
            tin: tin as u32,
            mem: mem_frames as u32,
            causal_pad: causal_pad as u32,
            kt: kt as u32,
            has_bias: bias.is_some() as u32,
            has_res: resid.is_some() as u32,
            mem_swap: mem_swap as u32,
        };
        let b: &Buf = bias.unwrap_or(&self.zero);
        let m: &Buf = mem.unwrap_or(&self.zero);
        let r: &Buf = resid.unwrap_or(&self.zero);
        let use128 = cin % 128 == 0
            && cout >= 128
            && std::env::var("SV_CONV_TILE128").map(|v| v != "0").unwrap_or(true);
        let gx = ((w + 127) / 128) as u32;
        let f16acc = std::env::var("SV_CONV_F16ACC").map(|v| v != "0").unwrap_or(false);
        let (kernel, gy) = if use128 && kt == 3 && f16acc {
            ("conv3d_f16_128k3h", (npad / 128) as u32)
        } else if use128 && kt == 3 {
            ("conv3d_f16_128k3", (npad / 128) as u32)
        } else if use128 {
            ("conv3d_f16_128", (npad / 128) as u32)
        } else {
            ("conv3d_f16", (npad / 64) as u32)
        };
        self.ctx.dispatch(
            kernel,
            (gx, gy, (t * h) as u32),
            (256, 1, 1),
            &[pad, m, wt, b, out, r],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_direct_inter(
        &self,
        pad: &Buf,
        mem: Option<&Buf>,
        wt: &Buf,
        bias: Option<&Buf>,
        out: &Buf,
        resid: Option<&Buf>,
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        npad: usize,
        mp: usize,
        t: usize,
        tin: usize,
        mem_frames: usize,
        mem_swap: bool,
        causal_pad: usize,
        kt: usize,
    ) -> Result<(), String> {
        let args = Conv3dArgs {
            h: h as u32,
            w: w as u32,
            cin: cin as u32,
            n: cout as u32,
            npad: npad as u32,
            mp: mp as u32,
            t: t as u32,
            tin: tin as u32,
            mem: mem_frames as u32,
            causal_pad: causal_pad as u32,
            kt: kt as u32,
            has_bias: bias.is_some() as u32,
            has_res: resid.is_some() as u32,
            mem_swap: mem_swap as u32,
        };
        let b: &Buf = bias.unwrap_or(&self.zero);
        let m: &Buf = mem.unwrap_or(&self.zero);
        let r: &Buf = resid.unwrap_or(&self.zero);
        let gx = ((w + 127) / 128) as u32;
        let gy = (npad / 128) as u32;
        self.ctx.dispatch(
            "conv3d_f16_i128",
            (gx, gy, (t * h) as u32),
            (256, 1, 1),
            &[pad, m, wt, b, out, r],
            Some(bytes_of(&args)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mem_update(
        &self,
        cur: &Buf,
        oldmem: Option<&Buf>,
        newmem: &Buf,
        frame_halves: usize,
        kt: usize,
        st: usize,
        t: usize,
        m: usize,
        active: bool,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let args = MemUpdateArgs {
            frame_halves: frame_halves as u32,
            kt: kt as u32,
            st: st as u32,
            t: t as u32,
            m: m as u32,
            active: active as u32,
        };
        let old: &Buf = oldmem.unwrap_or(&self.zero);
        let nvec = frame_halves / 8;
        let gx = ((nvec + 255) / 256) as u32;
        self.ctx.dispatch(
            "mem_update_f16_k",
            (gx, m as u32, 1),
            (256, 1, 1),
            &[cur, old, newmem],
            Some(bytes_of(&args)),
        )
    }

    pub fn im2col3d(
        &self,
        x: &Buf,
        mem: Option<&Buf>,
        out: &Buf,
        p: Im2col3dArgsP,
    ) -> Result<(), String> {
        let args = Im2col3dArgs {
            h: p.h as u32,
            w: p.w as u32,
            cin: p.cin as u32,
            kt: p.kt as u32,
            kpad: p.kpad as u32,
            hout: p.hout as u32,
            wout: p.wout as u32,
            sh: p.sh as u32,
            sw: p.sw as u32,
            ph: p.ph,
            pw: p.pw,
            st_t: p.st_t as u32,
            tin: p.tin as u32,
            tout: p.tout as u32,
            mem: p.mem_frames as u32,
            mem_swap: p.mem_swap as u32,
            causal_pad: p.causal_pad as u32,
            mp: p.mp as u32,
            tok0: p.tok0 as u32,
        };
        let params = bytes_of(&args);
        let m: &Buf = mem.unwrap_or(&self.zero);
        if p.cin % 8 == 0 && p.kpad == p.kt * 9 * p.cin && p.cin <= 2048 {
            let c8 = p.cin / 8;
            let tpg = 256 / c8;
            let ng = (p.mp + tpg - 1) / tpg;
            self.ctx.dispatch(
                "im2col3d_v8_k",
                (ng as u32, 1, 1),
                (256, 1, 1),
                &[x, m, out],
                Some(params),
            )
        } else {
            let gx = ((p.mp + 255) / 256) as u32;
            self.ctx.dispatch(
                "im2col3d_f16_k",
                (gx, 1, 1),
                (256, 1, 1),
                &[x, m, out],
                Some(params),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upscale_shuffle_linear(
        &self,
        x: &Buf,
        lin: &Linear,
        m: usize,
        mp: usize,
        t: usize,
        h: usize,
        w: usize,
        c: usize,
        tf: usize,
        drop: bool,
        out: &Buf,
    ) -> Result<(), String> {
        let has_bias = lin.bias.is_some() as u32;
        let args = UpscaleLinArgs {
            m: m as u32,
            k: lin.kp,
            n: lin.n,
            mp: mp as u32,
            npad: lin.np,
            t: t as u32,
            h: h as u32,
            w: w as u32,
            c: c as u32,
            tf: tf as u32,
            drop: drop as u32,
            has_bias,
        };
        let bias: &Buf = match &lin.bias {
            Some(b) => b,
            None => &self.zero,
        };
        let w: &Buf = lin.w.as_deref().ok_or("upscale linear must be f16")?;
        let grid = (((m + 127) / 128) as u32, lin.np / 64, 1);
        self.ctx.dispatch(
            "upscale_shuffle_linear_f16_k",
            grid,
            (256, 1, 1),
            &[x, w, bias, out],
            Some(bytes_of(&args)),
        )
    }
}

fn load_bias(ops: &Ops, shards: &Shards, name: &str, n: usize) -> Result<Option<Rc<Buf>>, String> {
    let bias = match shards.opt(name) {
        Some(v) => {
            let bytes = tensor_f16_bytes(&v, n, name)?;
            Some(Rc::new(ops.ctx.from_bytes(&bytes)))
        }
        None => None,
    };
    Ok(bias)
}

fn quantize_w8(
    ops: &Ops,
    dst: Buf,
    n: usize,
    k: usize,
    kp: usize,
    np: usize,
    bias: Option<Rc<Buf>>,
    temps: &mut Vec<Buf>,
) -> Result<Linear, String> {
    let q = ops.ctx.alloc(np * kp, false);
    let wsc = ops.ctx.alloc(np * 4, false);
    let args = QuantMatArgs {
        rows: n as u32,
        npad: np as u32,
        k: k as u32,
        kpad: kp as u32,
    };
    ops.ctx.dispatch("quant_mat_f16", (np as u32, 1, 1), (256, 1, 1), &[&dst, &q, &wsc], Some(bytes_of(&args)))?;
    temps.push(dst);
    Ok(Linear {
        w: None,
        wq: Some(Rc::new(q)),
        wsc: Some(Rc::new(wsc)),
        bias,
        n: n as u32,
        kp: kp as u32,
        np: np as u32,
    })
}

/// Load a linear layer from either q8-quantized (U32 weight) or dense F16 weight.
pub fn load_linear(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    n: usize,
    k: usize,
    temps: &mut Vec<Buf>,
) -> Result<Linear, String> {
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype == "U32" {
        let sc = shards.get(&format!("{name}.scales"))?;
        let bi = shards.get(&format!("{name}.biases"))?;
        if k == 0 || wv.shape.len() < 2 {
            return Err(format!("bad quantized weight shape {:?} for {name}", wv.shape));
        }
        let kpw = wv.shape[wv.shape.len() - 1];
        let bits = (kpw * 32) / k;
        if kpw * 32 != bits * k || !(2..=8).contains(&bits) {
            return Err(format!("cannot infer quant bits for {name}: shape {:?}, k={k}", wv.shape));
        }
        let nsc = sc.data.len() / (2 * n.max(1));
        if nsc == 0 || k % nsc != 0 {
            return Err(format!("bad scale groups for {name}: {nsc} groups over k={k}"));
        }
        let gs = k / nsc;
        let sc_dt = sc.dtype;
        let sc_f16;
        let bi_f16;
        let sc_bytes = if sc_dt == "F16" { sc.data } else { sc_f16 = crate::util::float_bytes_to_f16(sc.data, sc_dt)?; &sc_f16 };
        let bi_bytes = if bi.dtype == "F16" { bi.data } else { bi_f16 = crate::util::float_bytes_to_f16(bi.data, &bi.dtype)?; &bi_f16 };
        if sc_bytes.len() != n * nsc * 2 || bi_bytes.len() != n * nsc * 2 {
            return Err(format!("bad scale/bias size for {name}"));
        }
        let use_w8 = ops.w8_on() && k % 128 == 0 && bits == 8 && gs == 64;
        let kp = if use_w8 { align128(k) } else { align16(k) };
        let np = if use_w8 { align128(n) } else { align64(n) };
        let bias = load_bias(ops, shards, &format!("{name}.bias"), n)?;

        if bits != 8 || gs != 64 {
            let dst = ops.ctx.alloc(np * kp * 2, false);
            let args = DequantNfArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
                bits: bits as u32,
                gs: gs as u32,
                kpw: kpw as u32,
            };
            let b_wq = ops.ctx.from_bytes(wv.data);
            let b_sc = ops.ctx.from_bytes(sc_bytes);
            let b_bi = ops.ctx.from_bytes(bi_bytes);
            ops.dispatch_2d("dequant_qnf_f16", np, kp, &[&b_wq, &b_sc, &b_bi, &dst], bytes_of(&args))?;
            temps.push(b_wq);
            temps.push(b_sc);
            temps.push(b_bi);
            let requant_w8 = ops.w8_on() && std::env::var("SV_REQUANT_W8").map(|v| v == "1").unwrap_or(false) && k % 128 == 0;
            if requant_w8 {
                let kp8 = align128(k);
                let np8 = align128(n);
                if kp8 != kp || np8 != np {
                    let dst2 = ops.ctx.alloc(np8 * kp8 * 2, false);
                    let ca = CopyPadArgs { n: n as u32, k: k as u32, kpad: kp8 as u32, npad: np8 as u32 };
                    ops.dispatch_2d("copy_pad_f16", np8, kp8, &[&dst, &dst2], bytes_of(&ca))?;
                    temps.push(dst);
                    return quantize_w8(ops, dst2, n, k, kp8, np8, bias, temps);
                }
                return quantize_w8(ops, dst, n, k, kp, np, bias, temps);
            }
            return Ok(Linear {
                w: Some(Rc::new(dst)),
                wq: None,
                wsc: None,
                bias,
                n: n as u32,
                kp: kp as u32,
                np: np as u32,
            });
        }
        let raw_trip = match (
            shards.get_raw(&format!("{name}.weight")),
            shards.get_raw(&format!("{name}.scales")),
            shards.get_raw(&format!("{name}.biases")),
        ) {
            (Some((_, rw, wo)), Some((_, rs, so)), Some((_, rb, bo)))
                if std::ptr::eq(rw as *const Buf, rs as *const Buf)
                    && std::ptr::eq(rw as *const Buf, rb as *const Buf) =>
            {
                Some((rw, wo, so, bo))
            }
            _ => None,
        };
        if use_w8 {
            let q = ops.ctx.alloc(np * kp, false);
            let wsc = ops.ctx.alloc(np * 4, false);
            if let Some((raw, wo, so, bo)) = raw_trip {
                let args = RepackOffArgs {
                    n: n as u32,
                    k: k as u32,
                    kpad: kp as u32,
                    npad: np as u32,
                    w_off: wo as u32,
                    s_off: so as u32,
                    b_off: bo as u32,
                };
                ops.ctx
                    .dispatch("repack_q8_w8_off", (np as u32, 1, 1), (256, 1, 1), &[raw, &q, &wsc], Some(bytes_of(&args)))?;
            } else {
                let b_wq = ops.ctx.from_bytes(wv.data);
                let b_sc = ops.ctx.from_bytes(sc.data);
                let b_bi = ops.ctx.from_bytes(bi.data);
                let args = RepackArgs {
                    n: n as u32,
                    k: k as u32,
                    kpad: kp as u32,
                    npad: np as u32,
                };
                ops.ctx.dispatch(
                    "repack_q8_w8",
                    (np as u32, 1, 1),
                    (256, 1, 1),
                    &[&b_wq, &b_sc, &b_bi, &q, &wsc],
                    Some(bytes_of(&args)),
                )?;
                temps.push(b_wq);
                temps.push(b_sc);
                temps.push(b_bi);
            }
            return Ok(Linear {
                w: None,
                wq: Some(Rc::new(q)),
                wsc: Some(Rc::new(wsc)),
                bias,
                n: n as u32,
                kp: kp as u32,
                np: np as u32,
            });
        }
        let dst = ops.ctx.alloc(np * kp * 2, false);
        if let Some((raw, wo, so, bo)) = raw_trip {
            let args = DequantOffArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
                w_off: wo as u32,
                s_off: so as u32,
                b_off: bo as u32,
            };
            ops.dispatch_2d("dequant_q8_f16_off", np, kp / 4, &[raw, &dst], bytes_of(&args))?;
        } else {
            let b_wq = ops.ctx.from_bytes(wv.data);
            let b_sc = ops.ctx.from_bytes(sc.data);
            let b_bi = ops.ctx.from_bytes(bi.data);
            let args = DequantArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
            };
            ops.dispatch_2d("dequant_q8_f16", np, kp, &[&b_wq, &b_sc, &b_bi, &dst], bytes_of(&args))?;
            temps.push(b_wq);
            temps.push(b_sc);
            temps.push(b_bi);
        }
        return Ok(Linear {
            w: Some(Rc::new(dst)),
            wq: None,
            wsc: None,
            bias,
            n: n as u32,
            kp: kp as u32,
            np: np as u32,
        });
    } else if wv.dtype == "F16" || wv.dtype == "BF16" || wv.dtype == "F32" {
        let fbytes = tensor_f16_bytes(&wv, n * k, name)?;
        let data: &[u8] = &fbytes;
        let qb = ops.quant_req();
        if qb >= 3 && qb <= 8 && k % 64 == 0 && n > 0 {
            let (wq, sc, bi) = mlx_affine_quant(data, n, k, qb);
            let kpw = (k * qb as usize) / 32;
            let ns = k / 64;
            debug_assert_eq!(wq.len(), n * kpw);
            debug_assert_eq!(sc.len(), n * ns);
            let wq_bytes = unsafe {
                std::slice::from_raw_parts(wq.as_ptr() as *const u8, wq.len() * 4)
            };
            let sc_bytes = unsafe {
                std::slice::from_raw_parts(sc.as_ptr() as *const u8, sc.len() * 2)
            };
            let bi_bytes = unsafe {
                std::slice::from_raw_parts(bi.as_ptr() as *const u8, bi.len() * 2)
            };
            let b_wq = ops.ctx.from_bytes(wq_bytes);
            let b_sc = ops.ctx.from_bytes(sc_bytes);
            let b_bi = ops.ctx.from_bytes(bi_bytes);
            let kp = align16(k);
            let np = align64(n);
            let dst = ops.ctx.alloc(np * kp * 2, false);
            let args = DequantNfArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
                bits: qb,
                gs: 64,
                kpw: kpw as u32,
            };
            ops.dispatch_2d("dequant_qnf_f16", np, kp, &[&b_wq, &b_sc, &b_bi, &dst], bytes_of(&args))?;
            temps.push(b_wq);
            temps.push(b_sc);
            temps.push(b_bi);
            let bias = load_bias(ops, shards, &format!("{name}.bias"), n)?;
            return Ok(Linear {
                w: Some(Rc::new(dst)),
                wq: None,
                wsc: None,
                bias,
                n: n as u32,
                kp: kp as u32,
                np: np as u32,
            });
        }
        let use_w8 = ops.w8_on() && k % 128 == 0;
        let kp = if use_w8 { align128(k) } else { align16(k) };
        let np = if use_w8 { align128(n) } else { align64(n) };
        let dst = ops.ctx.alloc(np * kp * 2, false);
        let args_off = if wv.dtype == "F16" {
            match shards.get_raw(&format!("{name}.weight")) {
                Some((_, raw, off)) => Some((raw, off)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((raw, off)) = args_off {
            let args = CopyPadOffArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
                s_off: off as u32,
            };
            ops.dispatch_2d("copy_pad_f16_off", np, kp, &[raw, &dst], bytes_of(&args))?;
        } else {
            let b_src = ops.ctx.from_bytes(data);
            let args = CopyPadArgs {
                n: n as u32,
                k: k as u32,
                kpad: kp as u32,
                npad: np as u32,
            };
            ops.dispatch_2d("copy_pad_f16", np, kp, &[&b_src, &dst], bytes_of(&args))?;
            temps.push(b_src);
        }
        let bias = load_bias(ops, shards, &format!("{name}.bias"), n)?;
        if use_w8 {
            return quantize_w8(ops, dst, n, k, kp, np, bias, temps);
        }
        return Ok(Linear {
            w: Some(Rc::new(dst)),
            wq: None,
            wsc: None,
            bias,
            n: n as u32,
            kp: kp as u32,
            np: np as u32,
        });
    }
    Err(format!("unsupported weight dtype {} for {name}", wv.dtype))
}

pub struct ConvW {
    pub lin: Linear,
    pub cout: u32,
    pub kpad: u32,
    pub wtaps: Option<Rc<Buf>>,
}

/// Load a conv weight stored as [cout, kt, 3, 3, cin] and fold over kt.
pub fn load_conv(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    cout: usize,
    cin: usize,
    kt: usize,
    temps: &mut Vec<Buf>,
) -> Result<ConvW, String> {
    let kk = 9usize;
    let k = kk * cin;
    let use_w8 = ops.w8_on() && k % 128 == 0;
    let kp = if use_w8 { align128(k) } else { align16(k) };
    let np = if use_w8 { align128(cout) } else { align64(cout) };
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != cout * kt * kk * cin * 2 {
        return Err(format!(
            "bad conv weight {name}: dtype={} shape={:?}",
            wv.dtype, wv.shape
        ));
    }
    let dst = ops.ctx.alloc(np * kp * 2, false);
    let raw_off = match shards.get_raw(&format!("{name}.weight")) {
        Some((_, raw, off)) if (off & 1) == 0 => Some((raw, off)),
        _ => None,
    };
    if let Some((raw, off)) = raw_off {
        let args = FoldConvOffArgs {
            cout: cout as u32,
            cin: cin as u32,
            kk: kk as u32,
            kt: kt as u32,
            kpad: kp as u32,
            npad: np as u32,
            s_off: off as u32,
        };
        ops.dispatch_2d("fold_conv_f16_off", np, kp, &[raw, &dst], bytes_of(&args))?;
    } else {
        let b_src = ops.ctx.from_bytes(wv.data);
        let args = FoldConvArgs {
            cout: cout as u32,
            cin: cin as u32,
            kk: kk as u32,
            kt: kt as u32,
            kpad: kp as u32,
            npad: np as u32,
        };
        ops.dispatch_2d("fold_conv_f16", np, kp, &[&b_src, &dst], bytes_of(&args))?;
        temps.push(b_src);
    }
    let bias = Some(Rc::new(load_vec_f16(ops, shards, &format!("{name}.bias"), cout)?));
    let wtaps = if !use_w8 && cin % 32 == 0 && (cin & (cin - 1)) == 0 && kp == k {
        let wb = ops.ctx.alloc(9 * np * cin * 2, false);
        let args = ConvTapArgs {
            cin: cin as u32,
            kpad: kp as u32,
            npad: np as u32,
        };
        let total = (np * (cin / 8)) as u32;
        let gx = (total + 255) / 256;
        ops.ctx.dispatch(
            "conv_taps_f16_k",
            (gx, 9, 1),
            (256, 1, 1),
            &[&dst, &wb],
            Some(bytes_of(&args)),
        )?;
        Some(Rc::new(wb))
    } else {
        None
    };
    let lin = if use_w8 {
        quantize_w8(ops, dst, cout, k, kp, np, bias, temps)?
    } else {
        Linear {
            w: Some(Rc::new(dst)),
            wq: None,
            wsc: None,
            bias,
            n: cout as u32,
            kp: kp as u32,
            np: np as u32,
        }
    };
    Ok(ConvW {
        lin,
        cout: cout as u32,
        kpad: kp as u32,
        wtaps,
    })
}

/// Load a 3x3 conv with kt=1 (e.g. encoder downsampler spatial_only).
pub fn load_conv1(ops: &Ops, shards: &Shards, name: &str, cout: usize, cin: usize, temps: &mut Vec<Buf>) -> Result<ConvW, String> {
    load_conv(ops, shards, name, cout, cin, 1, temps)
}

/// Load a 1x1 conv as a plain linear on tokens.
pub fn load_conv_1x1(ops: &Ops, shards: &Shards, name: &str, cout: usize, cin: usize, temps: &mut Vec<Buf>) -> Result<Linear, String> {
    let use_w8 = ops.w8_on() && cin % 128 == 0;
    let kp = if use_w8 { align128(cin) } else { align16(cin) };
    let np = if use_w8 { align128(cout) } else { align64(cout) };
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != cout * cin * 2 {
        return Err(format!("bad 1x1 conv {name}"));
    }
    let dst = ops.ctx.alloc(np * kp * 2, false);
    let raw_off = match shards.get_raw(&format!("{name}.weight")) {
        Some((_, raw, off)) if (off & 1) == 0 => Some((raw, off)),
        _ => None,
    };
    if let Some((raw, off)) = raw_off {
        let args = FoldConvOffArgs {
            cout: cout as u32,
            cin: cin as u32,
            kk: 1,
            kt: 1,
            kpad: kp as u32,
            npad: np as u32,
            s_off: off as u32,
        };
        ops.dispatch_2d("fold_conv_f16_off", np, kp, &[raw, &dst], bytes_of(&args))?;
    } else {
        let b_src = ops.ctx.from_bytes(wv.data);
        let args = FoldConvArgs {
            cout: cout as u32,
            cin: cin as u32,
            kk: 1,
            kt: 1,
            kpad: kp as u32,
            npad: np as u32,
        };
        ops.dispatch_2d("fold_conv_f16", np, kp, &[&b_src, &dst], bytes_of(&args))?;
        temps.push(b_src);
    }
    let bias = Some(Rc::new(load_vec_f16(ops, shards, &format!("{name}.bias"), cout)?));
    if use_w8 {
        return quantize_w8(ops, dst, cout, cin, kp, np, bias, temps);
    }
    Ok(Linear {
        w: Some(Rc::new(dst)),
        wq: None,
        wsc: None,
        bias,
        n: cout as u32,
        kp: kp as u32,
        np: np as u32,
    })
}

/// Load Upsample3D upscale_conv [4*C*tf, 1, 1, 1, C], extracting only frame ti=0 rows.
pub fn load_upscale(ops: &Ops, shards: &Shards, name: &str, c: usize, tf: usize, temps: &mut Vec<Buf>) -> Result<Linear, String> {
    let src_out = 4 * c * tf;
    let n = 4 * c;
    let use_w8 = ops.w8_on() && c % 128 == 0;
    let kp = if use_w8 { align128(c) } else { align16(c) };
    let np = if use_w8 { align128(n) } else { align64(n) };
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != src_out * c * 2 {
        return Err(format!("bad upscale weight {name}: {:?}", wv.shape));
    }
    let src: Vec<u16> = wv
        .data
        .chunks_exact(2)
        .map(|x| u16::from_le_bytes([x[0], x[1]]))
        .collect();
    let mut dstv = vec![0u16; np * kp];
    for block in 0..4usize {
        for ch in 0..c {
            let srow = (block * tf * c + ch) * c;
            let drow = (block * c + ch) * kp;
            dstv[drow..drow + c].copy_from_slice(&src[srow..srow + c]);
        }
    }
    let dst = ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(dstv.as_ptr() as *const u8, dstv.len() * 2)
    });
    let bv = shards.get(&format!("{name}.bias"))?;
    if bv.dtype != "F16" || bv.data.len() != src_out * 2 {
        return Err(format!("bad upscale bias {name}"));
    }
    let bias_src: Vec<u16> = bv
        .data
        .chunks_exact(2)
        .map(|x| u16::from_le_bytes([x[0], x[1]]))
        .collect();
    let mut biasv = vec![0u16; np];
    for block in 0..4usize {
        for ch in 0..c {
            biasv[block * c + ch] = bias_src[block * tf * c + ch];
        }
    }
    let bias = Rc::new(ops.ctx.from_bytes(unsafe {
        std::slice::from_raw_parts(biasv.as_ptr() as *const u8, biasv.len() * 2)
    }));
    if use_w8 {
        return quantize_w8(ops, dst, n, c, kp, np, Some(bias), temps);
    }
    Ok(Linear {
        w: Some(Rc::new(dst)),
        wq: None,
        wsc: None,
        bias: Some(bias),
        n: n as u32,
        kp: kp as u32,
        np: np as u32,
    })
}

pub struct Scratch {
    pub im2col: Buf,
    pub cap: usize,
    pub q8: Buf,
    pub q8_cap: usize,
    pub xs: Buf,
    pub xs_cap: usize,
    pub pad: Buf,
    pub pad_cap: usize,
}

impl Scratch {
    pub fn new(ops: &Ops) -> Scratch {
        Scratch {
            im2col: ops.ctx.alloc(16, true),
            cap: 16,
            q8: ops.ctx.alloc(16, true),
            q8_cap: 16,
            xs: ops.ctx.alloc(16, true),
            xs_cap: 16,
            pad: ops.ctx.alloc(16, true),
            pad_cap: 16,
        }
    }
}

/// Run a folded 3x3 conv on tokens [H*W, Cin] (compact stride Cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3(
    ops: &Ops,
    x: &Buf,
    conv: &ConvW,
    h: usize,
    w: usize,
    cin: usize,
    stride: usize,
    sc: &mut Scratch,
) -> Result<(Buf, usize, usize), String> {
    conv3x3_impl(ops, x, None, conv, h, w, cin, stride, None, sc)
}

/// Conv fed by fused groupnorm(affine)+SiLU stats of `x`, optional residual add.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_gn(
    ops: &Ops,
    x: &Buf,
    stats: &Buf,
    gw: &Buf,
    gb: &Buf,
    conv: &ConvW,
    h: usize,
    w: usize,
    cin: usize,
    stride: usize,
    resid: Option<&Buf>,
    sc: &mut Scratch,
) -> Result<(Buf, usize, usize), String> {
    conv3x3_impl(ops, x, Some((gw, gb, stats)), conv, h, w, cin, stride, resid, sc)
}

#[allow(clippy::too_many_arguments)]
fn conv3x3_impl(
    ops: &Ops,
    x_in: &Buf,
    norm: Option<(&Buf, &Buf, &Buf)>,
    conv: &ConvW,
    h: usize,
    w: usize,
    cin: usize,
    stride: usize,
    resid: Option<&Buf>,
    sc: &mut Scratch,
) -> Result<(Buf, usize, usize), String> {
    let (hout, wout) = if stride == 1 {
        (h, w)
    } else {
        // Downsample3D: zero-pad right/bottom by 1, kernel 3, stride 2, pad 0.
        ((h + 1 - 3) / stride + 1, (w + 1 - 3) / stride + 1)
    };
    let m = hout * wout;
    let (pt, pl) = if stride == 1 { (1i32, 1i32) } else { (0i32, 0i32) };
    let (out, _) = alloc_tok(&ops.ctx, m, conv.cout as usize);
    let w8 = conv.lin.is_w8();
    if !w8 && stride == 1 && pt == 1 && pl == 1 && cin % 32 == 0 && (cin & (cin - 1)) == 0 {
        if let Some(wt) = &conv.wtaps {
            let mp = align128(w);
            let need = (h + 2) * (mp + 2) * cin * 2;
            if sc.pad_cap < need {
                sc.pad = ops.ctx.alloc(need, false);
                sc.pad_cap = need;
            }
            let pad = unsafe { sc.pad.view(0, need) };
            if let Some((gw, gb, st)) = norm {
                ops.pad_image_gn(x_in, gw, gb, st, &pad, h, w, cin, mp, 32)?;
            } else {
                ops.pad_image(x_in, &pad, h, w, cin, mp)?;
            }
            ops.conv3x3_direct(
                &pad,
                wt,
                conv.lin.bias.as_deref(),
                &out,
                resid,
                h,
                w,
                cin,
                conv.cout as usize,
                conv.lin.np as usize,
                mp,
            )?;
            return Ok((out, hout, wout));
        }
    }
    let tmp_owned = if let Some((gw, gb, st)) = norm {
        let (t, _) = alloc_tok(&ops.ctx, h * w, cin);
        ops.gn_apply(x_in, gw, gb, st, &t, h * w, cin, 32, 1)?;
        Some(t)
    } else {
        None
    };
    let x = tmp_owned.as_ref().unwrap_or(x_in);
    const CHUNK_BYTES: usize = 256 << 20;
    let row_bytes = if w8 { conv.kpad as usize } else { conv.kpad as usize * 2 };
    let max_tokens = ((CHUNK_BYTES / row_bytes) / 128 * 128).max(128).min(16384);
    if w8 {
        let need_q = max_tokens * conv.lin.kp as usize;
        if sc.q8_cap < need_q {
            sc.q8 = ops.ctx.alloc(need_q, false);
            sc.q8_cap = need_q;
        }
        let need_s = max_tokens * 4;
        if sc.xs_cap < need_s {
            sc.xs = ops.ctx.alloc(need_s, false);
            sc.xs_cap = need_s;
        }
        if m <= max_tokens {
            let mp = align128(m);
            ops.im2col_quant(x, &sc.q8, &sc.xs, h, w, cin, hout, wout, conv.kpad as usize, pt, pl, stride, 0, mp)?;
            ops.linear_w8_at(&sc.q8, &sc.xs, &conv.lin, m, mp, &out, 0, 0, None)?;
        } else {
            let mut t0 = 0usize;
            while t0 < m {
                let cm = (m - t0).min(max_tokens);
                let cmp = align128(cm);
                ops.im2col_quant(x, &sc.q8, &sc.xs, h, w, cin, hout, wout, conv.kpad as usize, pt, pl, stride, t0, cmp)?;
                ops.linear_w8_at(&sc.q8, &sc.xs, &conv.lin, cm, cmp, &out, 0, t0, None)?;
                t0 += cm;
            }
        }
    } else if m <= max_tokens {
        let mp = align128(m);
        let need = mp * row_bytes;
        if sc.cap < need {
            sc.im2col = ops.ctx.alloc(need, false);
            sc.cap = need;
        }
        ops.im2col(x, &sc.im2col, h, w, cin, hout, wout, conv.kpad as usize, pt, pl, stride, 0, mp)?;
        ops.linear(&sc.im2col, &conv.lin, m, mp, &out, 0)?;
    } else {
        let mut t0 = 0usize;
        while t0 < m {
            let cm = (m - t0).min(max_tokens);
            let cmp = align128(cm);
            let need = cmp * row_bytes;
            if sc.cap < need {
                sc.im2col = ops.ctx.alloc(need, false);
                sc.cap = need;
            }
            ops.im2col(x, &sc.im2col, h, w, cin, hout, wout, conv.kpad as usize, pt, pl, stride, t0, cmp)?;
            ops.linear_at(&sc.im2col, &conv.lin, cm, cmp, &out, 0, t0)?;
            t0 += cm;
        }
    }
    if let Some(r) = resid {
        ops.add(&out, r, &out, m * conv.cout as usize)?;
    }
    Ok((out, hout, wout))
}

pub struct MemState {
    pub cur: Option<Buf>,
    pub alt: Option<Buf>,
    pub m: usize,
    pub frame_halves: usize,
    pub swap: bool,
}

pub struct Conv3W {
    pub lin: Option<Linear>,
    pub wtaps: Option<Rc<Buf>>,
    pub bias: Option<Rc<Buf>>,
    pub cout: usize,
    pub cin: usize,
    pub kt: usize,
    pub npad: usize,
    pub interleaved: bool,
    pub w8: bool,
    pub wsc: Option<Rc<Buf>>,
    pub memory: RefCell<Option<MemState>>,
}

/// Load a dense f16 [n, k] matrix (+ bias) as a f16 Linear (pad to kp/np).
pub fn load_dense_f16(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    n: usize,
    k: usize,
    temps: &mut Vec<Buf>,
) -> Result<Linear, String> {
    let kp = align16(k);
    let np = align64(n);
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != n * k * 2 {
        return Err(format!(
            "bad dense weight {name}: dtype={} shape={:?} bytes={} want {}",
            wv.dtype,
            wv.shape,
            wv.data.len(),
            n * k * 2
        ));
    }
    let dst = ops.ctx.alloc(np * kp * 2, false);
    let raw_off = match shards.get_raw(&format!("{name}.weight")) {
        Some((_, raw, off)) if (off & 1) == 0 => Some((raw, off)),
        _ => None,
    };
    if let Some((raw, off)) = raw_off {
        let args = CopyPadOffArgs {
            n: n as u32,
            k: k as u32,
            kpad: kp as u32,
            npad: np as u32,
            s_off: off as u32,
        };
        ops.dispatch_2d("copy_pad_f16_off", np, kp, &[raw, &dst], bytes_of(&args))?;
    } else {
        let b_src = ops.ctx.from_bytes(wv.data);
        let args = CopyPadArgs {
            n: n as u32,
            k: k as u32,
            kpad: kp as u32,
            npad: np as u32,
        };
        ops.dispatch_2d("copy_pad_f16", np, kp, &[&b_src, &dst], bytes_of(&args))?;
        temps.push(b_src);
    }
    let bias = load_bias(ops, shards, &format!("{name}.bias"), n)?;
    Ok(Linear {
        w: Some(Rc::new(dst)),
        wq: None,
        wsc: None,
        bias,
        n: n as u32,
        kp: kp as u32,
        np: np as u32,
    })
}

/// Load a CausalConv3d weight [cout, kt, 3, 3, cin] for the direct MPP conv3d path.
pub fn load_conv3_direct(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    cout: usize,
    cin: usize,
    kt: usize,
    temps: &mut Vec<Buf>,
) -> Result<Conv3W, String> {
    let kt9 = kt * 9;
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != cout * kt9 * cin * 2 {
        return Err(format!("bad conv3 weight {name}: dtype={} shape={:?}", wv.dtype, wv.shape));
    }
    if cin % 8 != 0 || !(cin / 8).is_power_of_two() {
        return Err(format!("direct conv3d requires cin multiple of 8 power-of-two, got {cin} ({name})"));
    }
    let inter = std::env::var("SV_CONV_INTERLEAVED").map(|v| v != "0").unwrap_or(false)
        && cin % 128 == 0
        && cout >= 128
        && kt >= 1;
    let use_w8 = ops.w8_on() && !inter && cin % 128 == 0 && cout >= 128 && align64(cout) % 128 == 0;
    if use_w8 {
        let np = align64(cout);
        let wtaps = ops.ctx.alloc(kt9 * np * cin, false);
        let wsc = ops.ctx.alloc(np * 4, false);
        let b_src = ops.ctx.from_bytes(wv.data);
        ops.quant_conv3d_w8(&b_src, &wtaps, &wsc, cout, cin, kt, np)?;
        temps.push(b_src);
        let bias = Some(Rc::new(load_vec_f16(ops, shards, &format!("{name}.bias"), cout)?));
        return Ok(Conv3W {
            lin: None,
            wtaps: Some(Rc::new(wtaps)),
            bias,
            cout,
            cin,
            kt,
            npad: np,
            interleaved: false,
            w8: true,
            wsc: Some(Rc::new(wsc)),
            memory: RefCell::new(None),
        });
    }
    let np = if inter { align128(cout) } else { align64(cout) };
    let wtaps = ops.ctx.alloc(kt9 * np * cin * 2, false);
    let b_src = ops.ctx.from_bytes(wv.data);
    if inter {
        ops.pack_conv3d_taps_t(&b_src, &wtaps, cout, cin, kt, np)?;
    } else {
        ops.pack_conv3d_taps(&b_src, &wtaps, cout, cin, np, kt9)?;
    }
    temps.push(b_src);
    let bias = Some(Rc::new(load_vec_f16(ops, shards, &format!("{name}.bias"), cout)?));
    Ok(Conv3W {
        lin: None,
        wtaps: Some(Rc::new(wtaps)),
        bias,
        cout,
        cin,
        kt,
        npad: np,
        interleaved: inter,
        w8: false,
        wsc: None,
        memory: RefCell::new(None),
    })
}

/// Load a CausalConv3d weight for the im2col3d + f16 linear path.
pub fn load_conv3_linear(
    ops: &Ops,
    shards: &Shards,
    name: &str,
    cout: usize,
    cin: usize,
    kt: usize,
    temps: &mut Vec<Buf>,
) -> Result<Conv3W, String> {
    let k = kt * 9 * cin;
    let use_w8 = ops.w8_on() && k % 128 == 0;
    let kp = if use_w8 { align128(k) } else { align16(k) };
    let np = if use_w8 { align128(cout) } else { align64(cout) };
    let wv = shards.get(&format!("{name}.weight"))?;
    if wv.dtype != "F16" || wv.data.len() != cout * k * 2 {
        return Err(format!("bad conv3 linear weight {name}: dtype={} shape={:?}", wv.dtype, wv.shape));
    }
    let dst = ops.ctx.alloc(np * kp * 2, false);
    let b_src = ops.ctx.from_bytes(wv.data);
    let args = CopyPadArgs {
        n: cout as u32,
        k: k as u32,
        kpad: kp as u32,
        npad: np as u32,
    };
    ops.dispatch_2d("copy_pad_f16", np, kp, &[&b_src, &dst], bytes_of(&args))?;
    temps.push(b_src);
    let bias = Some(Rc::new(load_vec_f16(ops, shards, &format!("{name}.bias"), cout)?));
    let lin = if use_w8 {
        quantize_w8(ops, dst, cout, k, kp, np, bias.clone(), temps)?
    } else {
        Linear {
            w: Some(Rc::new(dst)),
            wq: None,
            wsc: None,
            bias: bias.clone(),
            n: cout as u32,
            kp: kp as u32,
            np: np as u32,
        }
    };
    Ok(Conv3W {
        lin: Some(lin),
        wtaps: None,
        bias,
        cout,
        cin,
        kt,
        npad: np,
        interleaved: false,
        w8: false,
        wsc: None,
        memory: RefCell::new(None),
    })
}
