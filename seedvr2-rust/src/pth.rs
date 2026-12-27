//! Pure-Rust reader for PyTorch `torch.save` `.pt` / `.pth` zip archives.
//! Uses only `std` plus the system zlib `uncompress` symbol.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::os::raw::{c_int, c_ulong};
use std::os::unix::fs::FileExt;
use std::rc::Rc;

#[link(name = "z")]
unsafe extern "C" {
    fn uncompress(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
    ) -> c_int;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PthTensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Clone)]
struct TensorMeta {
    storage_key: String,
    storage_type: String,
    storage_offset: i64,
    shape: Vec<usize>,
    stride: Vec<i64>,
}

#[derive(Clone)]
struct ZipEntry {
    method: u16,
    comp_size: u64,
    uncomp_size: u64,
    data_offset: u64,
}

pub struct PthArchive {
    file: File,
    prefix: String,
    entries: HashMap<String, ZipEntry>,
    infos: HashMap<String, PthTensorInfo>,
    metas: HashMap<String, TensorMeta>,
    names: Vec<String>,
    little_endian: bool,
    root: Py,
}

impl PthArchive {
    pub fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let (entries, file) = parse_central_directory(&file, path)?;

        let pkl_name = entries
            .keys()
            .find(|k| k.as_str() == "data.pkl" || k.ends_with("/data.pkl"))
            .cloned()
            .ok_or_else(|| format!("no data.pkl entry in {path}"))?;
        let prefix = if pkl_name == "data.pkl" {
            String::new()
        } else {
            pkl_name[..pkl_name.len() - "/data.pkl".len()].to_string()
        };

        let byteorder_name = join_prefix(&prefix, "byteorder");
        let mut little_endian = true;
        if let Some(e) = entries.get(&byteorder_name) {
            let raw = read_zip_entry(&file, e)?;
            little_endian = raw != b"big";
        }

        let pkl_entry = entries
            .get(&pkl_name)
            .ok_or_else(|| format!("missing pickle entry {pkl_name}"))?;
        let pkl_bytes = read_zip_entry(&file, pkl_entry)?;
        let root = run_pickle(&pkl_bytes)?;

        let canonical_dict = match &root {
            Py::Tensor(_) => None,
            Py::Dict(d) => {
                let mut chosen = d.clone();
                for unwrap_key in ["state_dict", "model", "module"] {
                    let candidate = {
                        let borrowed = d.borrow();
                        borrowed.iter().find_map(|(k, v)| match (k, v) {
                            (Py::Str(s), Py::Dict(inner)) if s == unwrap_key => {
                                let has_tensor =
                                    inner.borrow().iter().any(|(_, v)| matches!(v, Py::Tensor(_)));
                                if has_tensor {
                                    Some(inner.clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                    };
                    if let Some(inner) = candidate {
                        chosen = inner;
                        break;
                    }
                }
                Some(chosen)
            }
            _ => return Err("top-level pickle value is neither a Tensor nor a Dict".to_string()),
        };

        let mut infos = HashMap::new();
        let mut metas = HashMap::new();
        let mut names = Vec::new();
        if let Some(d) = canonical_dict {
            for (k, v) in d.borrow().iter() {
                if let (Py::Str(name), Py::Tensor(meta)) = (k, v) {
                    let (dtype, _) = storage_dtype_info(&meta.storage_type)?;
                    names.push(name.clone());
                    infos.insert(
                        name.clone(),
                        PthTensorInfo {
                            dtype: dtype.to_string(),
                            shape: meta.shape.clone(),
                        },
                    );
                    metas.insert(name.clone(), meta.clone());
                }
            }
        }

        Ok(Self {
            file,
            prefix,
            entries,
            infos,
            metas,
            names,
            little_endian,
            root,
        })
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.names.clone()
    }

    pub fn info(&self, name: &str) -> Option<&PthTensorInfo> {
        self.infos.get(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .metas
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        self.read_meta_bytes(meta)
    }

    pub fn tensor_f16(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        let meta = self
            .metas
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        self.meta_f16(meta)
    }

    fn meta_f16(&self, meta: &TensorMeta) -> Result<(Vec<u8>, Vec<usize>), String> {
        let (dtype, _) = storage_dtype_info(&meta.storage_type)?;
        let raw = self.read_meta_bytes(meta)?;
        let converted = bytes_to_f16_le(&raw, dtype)?;
        Ok((converted, meta.shape.clone()))
    }

    fn read_meta_bytes(&self, meta: &TensorMeta) -> Result<Vec<u8>, String> {
        let (_, elem_size) = storage_dtype_info(&meta.storage_type)?;
        let entry_name = if self.prefix.is_empty() {
            format!("data/{}", meta.storage_key)
        } else {
            format!("{}/data/{}", self.prefix, meta.storage_key)
        };
        let entry = self
            .entries
            .get(&entry_name)
            .ok_or_else(|| format!("storage zip entry not found: {entry_name}"))?;

        if meta.storage_offset < 0 {
            return Err(format!("negative storage_offset {}", meta.storage_offset));
        }
        let numel = checked_numel(&meta.shape)?;
        let out_len = numel
            .checked_mul(elem_size)
            .ok_or_else(|| "tensor byte length overflow".to_string())?;
        let base_off = (meta.storage_offset as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| "storage byte offset overflow".to_string())?;

        if is_contiguous(&meta.shape, &meta.stride) {
            let end = base_off
                .checked_add(out_len as u64)
                .ok_or_else(|| "storage range overflow".to_string())?;
            if end > entry.uncomp_size {
                return Err(format!(
                    "storage read [{base_off}, {end}) exceeds entry size {}",
                    entry.uncomp_size
                ));
            }
            let mut raw = self.read_storage_span(entry, base_off, out_len)?;
            if !self.little_endian {
                for chunk in raw.chunks_exact_mut(elem_size) {
                    chunk.reverse();
                }
            }
            return Ok(raw);
        }

        if meta.stride.len() != meta.shape.len() {
            return Err(format!(
                "stride rank {} != shape rank {}",
                meta.stride.len(),
                meta.shape.len()
            ));
        }
        let mut out = vec![0u8; out_len];
        for out_idx in 0..numel {
            let mut rem = out_idx;
            let mut src_elem = meta.storage_offset;
            for d in (0..meta.shape.len()).rev() {
                let dim = meta.shape[d];
                if dim == 0 {
                    break;
                }
                let coord = (rem % dim) as i64;
                rem /= dim;
                let term = coord
                    .checked_mul(meta.stride[d])
                    .ok_or_else(|| "stride multiplication overflow".to_string())?;
                src_elem = src_elem
                    .checked_add(term)
                    .ok_or_else(|| "storage offset overflow".to_string())?;
            }
            if src_elem < 0 {
                return Err("computed negative element offset".to_string());
            }
            let off = (src_elem as u64)
                .checked_mul(elem_size as u64)
                .ok_or_else(|| "element byte offset overflow".to_string())?;
            let chunk = self.read_storage_span(entry, off, elem_size)?;
            out[out_idx * elem_size..(out_idx + 1) * elem_size].copy_from_slice(&chunk);
        }
        if !self.little_endian {
            for chunk in out.chunks_exact_mut(elem_size) {
                chunk.reverse();
            }
        }
        Ok(out)
    }

    fn read_storage_span(
        &self,
        entry: &ZipEntry,
        rel_off: u64,
        len: usize,
    ) -> Result<Vec<u8>, String> {
        if entry.method == 0 {
            let mut buf = vec![0u8; len];
            read_at_exact(&self.file, &mut buf, entry.data_offset + rel_off)?;
            Ok(buf)
        } else {
            let full = read_zip_entry(&self.file, entry)?;
            let start = rel_off as usize;
            let end = start
                .checked_add(len)
                .ok_or_else(|| "span overflow".to_string())?;
            if end > full.len() {
                return Err("decompressed storage span out of bounds".to_string());
            }
            Ok(full[start..end].to_vec())
        }
    }
}

pub fn load_pt_f16(path: &str, prefer_key: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
    let arc = PthArchive::open(path)?;
    match &arc.root {
        Py::Tensor(meta) => arc.meta_f16(meta),
        Py::Dict(d) => {
            let borrowed = d.borrow();
            for (k, v) in borrowed.iter() {
                if let (Py::Str(s), Py::Tensor(meta)) = (k, v) {
                    if s == prefer_key {
                        return arc.meta_f16(meta);
                    }
                }
            }
            let tensors: Vec<&TensorMeta> = borrowed
                .iter()
                .filter_map(|(_, v)| match v {
                    Py::Tensor(m) => Some(m),
                    _ => None,
                })
                .collect();
            if tensors.len() == 1 {
                return arc.meta_f16(tensors[0]);
            }
            let keys: Vec<String> = borrowed
                .iter()
                .map(|(k, _)| match k {
                    Py::Str(s) => s.clone(),
                    Py::Int(i) => i.to_string(),
                    _ => "<non-string key>".to_string(),
                })
                .collect();
            Err(format!(
                "prefer_key {prefer_key:?} not found in {path}; available keys: {keys:?}"
            ))
        }
        _ => Err(format!("unsupported top-level pickle value in {path}")),
    }
}

fn join_prefix(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{prefix}/{suffix}")
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    let mut n: usize = 1;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| "numel overflow".to_string())?;
    }
    Ok(n)
}

fn is_contiguous(shape: &[usize], stride: &[i64]) -> bool {
    if stride.len() != shape.len() {
        return false;
    }
    let mut expected: i64 = 1;
    for d in (0..shape.len()).rev() {
        if shape[d] > 1 && stride[d] != expected {
            return false;
        }
        expected = expected.saturating_mul(shape[d] as i64);
    }
    true
}

fn storage_dtype_info(storage_type: &str) -> Result<(&'static str, usize), String> {
    let short = storage_type
        .rsplit(['.', ':'])
        .next()
        .unwrap_or(storage_type);
    match short {
        "HalfStorage" => Ok(("F16", 2)),
        "BFloat16Storage" => Ok(("BF16", 2)),
        "FloatStorage" => Ok(("F32", 4)),
        "DoubleStorage" => Ok(("F64", 8)),
        "IntStorage" => Ok(("I32", 4)),
        "LongStorage" => Ok(("I64", 8)),
        "ShortStorage" => Ok(("I16", 2)),
        "CharStorage" => Ok(("I8", 1)),
        "ByteStorage" => Ok(("U8", 1)),
        "BoolStorage" => Ok(("BOOL", 1)),
        "ComplexHalfStorage" => Ok(("C32", 4)),
        "ComplexFloatStorage" => Ok(("C64", 8)),
        "ComplexDoubleStorage" => Ok(("C128", 16)),
        other => Err(format!("unsupported storage type: {other}")),
    }
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut half_m = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half_m & 1) != 0) {
            half_m += 1;
        }
        sign | (half_m as u16)
    } else if exp >= 31 {
        if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 }
    } else {
        let mut h = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
            h += 1;
        }
        h
    }
}

fn bytes_to_f16_le(raw: &[u8], dtype: &str) -> Result<Vec<u8>, String> {
    match dtype {
        "F16" => Ok(raw.to_vec()),
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err("odd BF16 byte length".to_string());
            }
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                let f = f32::from_bits((bits as u32) << 16);
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err("misaligned F32 byte length".to_string());
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(4) {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F64" => {
            if raw.len() % 8 != 0 {
                return Err("misaligned F64 byte length".to_string());
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(8) {
                let f = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                out.extend_from_slice(&f32_to_f16_bits(f as f32).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("cannot convert dtype {other} to F16")),
    }
}

// ---------------- ZIP reader ----------------

fn read_at_exact(file: &File, buf: &mut [u8], mut offset: u64) -> Result<(), String> {
    let mut written = 0usize;
    while written < buf.len() {
        match file.read_at(&mut buf[written..], offset) {
            Ok(0) => return Err("unexpected EOF in archive".to_string()),
            Ok(n) => {
                written += n;
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read_at failed: {e}")),
        }
    }
    Ok(())
}

fn rd_u16(b: &[u8], p: usize) -> Result<u16, String> {
    let s = b
        .get(p..p + 2)
        .ok_or_else(|| "unexpected EOF reading u16".to_string())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], p: usize) -> Result<u32, String> {
    let s = b
        .get(p..p + 4)
        .ok_or_else(|| "unexpected EOF reading u32".to_string())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], p: usize) -> Result<u64, String> {
    let s = b
        .get(p..p + 8)
        .ok_or_else(|| "unexpected EOF reading u64".to_string())?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn parse_central_directory(
    file: &File,
    path: &str,
) -> Result<(HashMap<String, ZipEntry>, File), String> {
    let file_len = file
        .metadata()
        .map_err(|e| format!("metadata {path}: {e}"))?
        .len();
    if file_len < 22 {
        return Err(format!("{path} is too small to be a zip archive"));
    }
    let tail_len = file_len.min(65536 + 22 + 64);
    let tail_start = file_len - tail_len;
    let mut tail = vec![0u8; tail_len as usize];
    read_at_exact(file, &mut tail, tail_start)?;

    let mut eocd_pos = None;
    for i in (0..=tail.len() - 22).rev() {
        if rd_u32(&tail, i)? == 0x0605_4b50 {
            let comment_len = rd_u16(&tail, i + 20)? as usize;
            if i + 22 + comment_len == tail.len() {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let e = eocd_pos.ok_or_else(|| "End of Central Directory record not found".to_string())?;

    let disk_num = rd_u16(&tail, e + 4)?;
    let cd_disk = rd_u16(&tail, e + 6)?;
    if disk_num != 0 || cd_disk != 0 {
        return Err("multi-disk zip archives are not supported".to_string());
    }
    let mut total_entries = rd_u16(&tail, e + 10)? as u64;
    let mut cd_size = rd_u32(&tail, e + 12)? as u64;
    let mut cd_offset = rd_u32(&tail, e + 16)? as u64;

    if (total_entries == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff) && e >= 20
    {
        let loc = e - 20;
        if rd_u32(&tail, loc)? == 0x0706_4b50 {
            let z64_off = rd_u64(&tail, loc + 8)?;
            let mut z64 = [0u8; 56];
            read_at_exact(file, &mut z64, z64_off)?;
            if rd_u32(&z64, 0)? != 0x0606_4b50 {
                return Err("invalid ZIP64 EOCD signature".to_string());
            }
            total_entries = rd_u64(&z64, 32)?;
            cd_size = rd_u64(&z64, 40)?;
            cd_offset = rd_u64(&z64, 48)?;
        }
    }

    if cd_size > usize::MAX as u64 {
        return Err("central directory too large".to_string());
    }
    let mut cd = vec![0u8; cd_size as usize];
    read_at_exact(file, &mut cd, cd_offset)?;

    let mut raw_entries = Vec::with_capacity(total_entries as usize);
    let mut pos = 0usize;
    for _ in 0..total_entries {
        if pos + 46 > cd.len() || rd_u32(&cd, pos)? != 0x0201_4b50 {
            return Err("invalid central directory file header".to_string());
        }
        let method = rd_u16(&cd, pos + 10)?;
        let mut comp_size = rd_u32(&cd, pos + 20)? as u64;
        let mut uncomp_size = rd_u32(&cd, pos + 24)? as u64;
        let fname_len = rd_u16(&cd, pos + 28)? as usize;
        let extra_len = rd_u16(&cd, pos + 30)? as usize;
        let comment_len = rd_u16(&cd, pos + 32)? as usize;
        let mut local_off = rd_u32(&cd, pos + 42)? as u64;
        let fname_start = pos + 46;
        let extra_start = fname_start + fname_len;
        let next = extra_start + extra_len + comment_len;
        if next > cd.len() {
            return Err("truncated central directory entry".to_string());
        }
        let name = String::from_utf8_lossy(&cd[fname_start..extra_start]).into_owned();

        let extra = &cd[extra_start..extra_start + extra_len];
        let mut ep = 0usize;
        while ep + 4 <= extra.len() {
            let tag = rd_u16(extra, ep)?;
            let sz = rd_u16(extra, ep + 2)? as usize;
            ep += 4;
            if ep + sz > extra.len() {
                break;
            }
            if tag == 0x0001 {
                let mut zp = 0usize;
                let zdata = &extra[ep..ep + sz];
                if uncomp_size == 0xffff_ffff {
                    uncomp_size = rd_u64(zdata, zp)?;
                    zp += 8;
                }
                if comp_size == 0xffff_ffff {
                    comp_size = rd_u64(zdata, zp)?;
                    zp += 8;
                }
                if local_off == 0xffff_ffff {
                    local_off = rd_u64(zdata, zp)?;
                }
            }
            ep += sz;
        }

        let mut lh = [0u8; 30];
        read_at_exact(file, &mut lh, local_off)?;
        if rd_u32(&lh, 0)? != 0x0403_4b50 {
            return Err(format!("bad local file header signature for {name}"));
        }
        let l_fname = rd_u16(&lh, 26)? as u64;
        let l_extra = rd_u16(&lh, 28)? as u64;
        let data_offset = local_off + 30 + l_fname + l_extra;
        raw_entries.push((
            name,
            ZipEntry {
                method,
                comp_size,
                uncomp_size,
                data_offset,
            },
        ));
        pos = next;
    }

    let mut map = HashMap::with_capacity(raw_entries.len());
    for (name, entry) in raw_entries {
        map.insert(name, entry);
    }
    Ok((map, file.try_clone().map_err(|e| e.to_string())?))
}

fn read_zip_entry(file: &File, entry: &ZipEntry) -> Result<Vec<u8>, String> {
    let csize: usize = entry
        .comp_size
        .try_into()
        .map_err(|_| "compressed entry too large".to_string())?;
    let mut comp = vec![0u8; csize];
    read_at_exact(file, &mut comp, entry.data_offset)?;
    match entry.method {
        0 => Ok(comp),
        8 => {
            let usize_len: usize = entry
                .uncomp_size
                .try_into()
                .map_err(|_| "uncompressed entry too large".to_string())?;
            let mut out = vec![0u8; usize_len.max(1)];
            let mut dest_len = usize_len as c_ulong;
            let ret = unsafe {
                uncompress(
                    out.as_mut_ptr(),
                    &mut dest_len,
                    comp.as_ptr(),
                    comp.len() as c_ulong,
                )
            };
            if ret != 0 || dest_len as u64 != entry.uncomp_size {
                return Err(format!(
                    "zlib uncompress failed (ret={ret}, got={dest_len}, expected={})",
                    entry.uncomp_size
                ));
            }
            out.truncate(usize_len);
            Ok(out)
        }
        other => Err(format!("unsupported zip compression method {other}")),
    }
}

// ---------------- Pickle VM ----------------

#[allow(dead_code)]
#[derive(Clone)]
enum Py {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Py>),
    List(Rc<RefCell<Vec<Py>>>),
    Dict(Rc<RefCell<Vec<(Py, Py)>>>),
    Global(String, String),
    Mark,
    Tensor(TensorMeta),
    StorageRef {
        storage_type: String,
        key: String,
        numel: usize,
    },
}

fn py_key_eq(a: &Py, b: &Py) -> bool {
    match (a, b) {
        (Py::Str(x), Py::Str(y)) => x == y,
        (Py::Int(x), Py::Int(y)) => x == y,
        (Py::Bool(x), Py::Bool(y)) => x == y,
        _ => false,
    }
}

fn dict_set(d: &Rc<RefCell<Vec<(Py, Py)>>>, key: Py, val: Py) {
    let mut b = d.borrow_mut();
    if let Some(slot) = b.iter_mut().find(|(k, _)| py_key_eq(k, &key)) {
        slot.1 = val;
    } else {
        b.push((key, val));
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        let v = *self
            .data
            .get(self.pos)
            .ok_or_else(|| "unexpected end of pickle".to_string())?;
        self.pos += 1;
        Ok(v)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self
            .data
            .get(self.pos..self.pos + n)
            .ok_or_else(|| "unexpected end of pickle bytes".to_string())?;
        self.pos += n;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn line(&mut self) -> Result<String, String> {
        let rest = &self.data[self.pos..];
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| "unterminated pickle line string".to_string())?;
        let s = std::str::from_utf8(&rest[..nl])
            .map_err(|e| format!("invalid utf8 in pickle line: {e}"))?
            .to_string();
        self.pos += nl + 1;
        Ok(s)
    }
}

fn pop_mark(stack: &mut Vec<Py>) -> Result<Vec<Py>, String> {
    let pos = stack
        .iter()
        .rposition(|v| matches!(v, Py::Mark))
        .ok_or_else(|| "MARK not found on pickle stack".to_string())?;
    let items = stack.split_off(pos + 1);
    stack.pop();
    Ok(items)
}

fn as_int(v: &Py) -> Result<i64, String> {
    match v {
        Py::Int(i) => Ok(*i),
        Py::Bool(b) => Ok(if *b { 1 } else { 0 }),
        _ => Err("expected Int in pickle value".to_string()),
    }
}

fn as_usize_vec(v: &Py) -> Result<Vec<usize>, String> {
    match v {
        Py::Tuple(items) => items
            .iter()
            .map(|x| {
                let n = as_int(x)?;
                usize::try_from(n).map_err(|_| "negative dimension in tensor size".to_string())
            })
            .collect(),
        _ => Err("expected Tuple of ints".to_string()),
    }
}

fn as_i64_vec(v: &Py) -> Result<Vec<i64>, String> {
    match v {
        Py::Tuple(items) => items.iter().map(as_int).collect(),
        _ => Err("expected Tuple of ints".to_string()),
    }
}

fn decode_long_le(bytes: &[u8]) -> Result<i64, String> {
    if bytes.len() > 8 {
        return Err("LONG integer exceeds 64 bits".to_string());
    }
    if bytes.is_empty() {
        return Ok(0);
    }
    let mut buf = [if bytes[bytes.len() - 1] & 0x80 != 0 { 0xff } else { 0u8 }; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    Ok(i64::from_le_bytes(buf))
}

fn key_to_string(v: &Py) -> String {
    match v {
        Py::Str(s) => s.clone(),
        Py::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
        Py::Int(i) => i.to_string(),
        _ => String::new(),
    }
}

fn run_pickle(data: &[u8]) -> Result<Py, String> {
    let mut c = Cursor { data, pos: 0 };
    let mut stack: Vec<Py> = Vec::new();
    let mut memo: HashMap<usize, Py> = HashMap::new();

    loop {
        let op = c.u8()?;
        match op {
            0x80 => {
                let _proto = c.u8()?;
            }
            0x95 => {
                let _frame_len = c.u64()?;
            }
            b'.' => {
                return stack
                    .pop()
                    .ok_or_else(|| "STOP with empty stack".to_string());
            }
            b'(' => stack.push(Py::Mark),
            b'0' => {
                stack.pop().ok_or_else(|| "POP on empty stack".to_string())?;
            }
            b'1' => {
                pop_mark(&mut stack)?;
            }
            b'2' => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| "DUP on empty stack".to_string())?;
                stack.push(top);
            }
            b'N' => stack.push(Py::None),
            0x88 => stack.push(Py::Bool(true)),
            0x89 => stack.push(Py::Bool(false)),
            b'J' => stack.push(Py::Int(c.i32()? as i64)),
            b'K' => stack.push(Py::Int(c.u8()? as i64)),
            b'M' => stack.push(Py::Int(c.u16()? as i64)),
            0x8a => {
                let n = c.u8()? as usize;
                stack.push(Py::Int(decode_long_le(c.take(n)?)?));
            }
            0x8b => {
                let n = c.u32()? as usize;
                stack.push(Py::Int(decode_long_le(c.take(n)?)?));
            }
            b'X' => {
                let n = c.u32()? as usize;
                let s = std::str::from_utf8(c.take(n)?)
                    .map_err(|e| format!("BINUNICODE utf8 error: {e}"))?;
                stack.push(Py::Str(s.to_string()));
            }
            0x8c => {
                let n = c.u8()? as usize;
                let s = std::str::from_utf8(c.take(n)?)
                    .map_err(|e| format!("SHORT_BINUNICODE utf8 error: {e}"))?;
                stack.push(Py::Str(s.to_string()));
            }
            b'V' => {
                let s = c.line()?;
                stack.push(Py::Str(s));
            }
            b'B' => {
                let n = c.u32()? as usize;
                stack.push(Py::Bytes(c.take(n)?.to_vec()));
            }
            b'C' => {
                let n = c.u8()? as usize;
                stack.push(Py::Bytes(c.take(n)?.to_vec()));
            }
            b'T' => {
                let n = c.u32()? as usize;
                stack.push(Py::Bytes(c.take(n)?.to_vec()));
            }
            b'U' => {
                let n = c.u8()? as usize;
                stack.push(Py::Bytes(c.take(n)?.to_vec()));
            }
            b'q' => {
                let idx = c.u8()? as usize;
                let v = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| "BINPUT on empty stack".to_string())?;
                memo.insert(idx, v);
            }
            b'r' => {
                let idx = c.u32()? as usize;
                let v = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| "LONG_BINPUT on empty stack".to_string())?;
                memo.insert(idx, v);
            }
            b'h' => {
                let idx = c.u8()? as usize;
                let v = memo
                    .get(&idx)
                    .cloned()
                    .ok_or_else(|| format!("BINGET unknown memo index {idx}"))?;
                stack.push(v);
            }
            b'j' => {
                let idx = c.u32()? as usize;
                let v = memo
                    .get(&idx)
                    .cloned()
                    .ok_or_else(|| format!("LONG_BINGET unknown memo index {idx}"))?;
                stack.push(v);
            }
            0x94 => {
                let idx = memo.len();
                let v = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| "MEMOIZE on empty stack".to_string())?;
                memo.insert(idx, v);
            }
            b')' => stack.push(Py::Tuple(Vec::new())),
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Py::Tuple(items));
            }
            0x85 => {
                let a = stack.pop().ok_or_else(|| "TUPLE1 underflow".to_string())?;
                stack.push(Py::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().ok_or_else(|| "TUPLE2 underflow".to_string())?;
                let a = stack.pop().ok_or_else(|| "TUPLE2 underflow".to_string())?;
                stack.push(Py::Tuple(vec![a, b]));
            }
            0x87 => {
                let cc = stack.pop().ok_or_else(|| "TUPLE3 underflow".to_string())?;
                let b = stack.pop().ok_or_else(|| "TUPLE3 underflow".to_string())?;
                let a = stack.pop().ok_or_else(|| "TUPLE3 underflow".to_string())?;
                stack.push(Py::Tuple(vec![a, b, cc]));
            }
            b']' => stack.push(Py::List(Rc::new(RefCell::new(Vec::new())))),
            b'a' => {
                let v = stack.pop().ok_or_else(|| "APPEND underflow".to_string())?;
                match stack.last() {
                    Some(Py::List(l)) => l.borrow_mut().push(v),
                    _ => return Err("APPEND target is not a list".to_string()),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Py::List(l)) => l.borrow_mut().extend(items),
                    _ => return Err("APPENDS target is not a list".to_string()),
                }
            }
            b'}' => stack.push(Py::Dict(Rc::new(RefCell::new(Vec::new())))),
            b's' => {
                let val = stack.pop().ok_or_else(|| "SETITEM underflow".to_string())?;
                let key = stack.pop().ok_or_else(|| "SETITEM underflow".to_string())?;
                match stack.last() {
                    Some(Py::Dict(d)) => dict_set(d, key, val),
                    _ => return Err("SETITEM target is not a dict".to_string()),
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                if items.len() % 2 != 0 {
                    return Err("SETITEMS odd item count".to_string());
                }
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    pairs.push((k, v));
                }
                match stack.last() {
                    Some(Py::Dict(d)) => {
                        for (k, v) in pairs {
                            dict_set(d, k, v);
                        }
                    }
                    _ => return Err("SETITEMS target is not a dict".to_string()),
                }
            }
            0x8f => stack.push(Py::List(Rc::new(RefCell::new(Vec::new())))),
            0x90 => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Py::List(l)) => l.borrow_mut().extend(items),
                    _ => return Err("ADDITEMS target is not a set/list".to_string()),
                }
            }
            b'c' => {
                let module = c.line()?;
                let name = c.line()?;
                stack.push(Py::Global(module, name));
            }
            0x93 => {
                let name = stack
                    .pop()
                    .ok_or_else(|| "STACK_GLOBAL underflow".to_string())?;
                let module = stack
                    .pop()
                    .ok_or_else(|| "STACK_GLOBAL underflow".to_string())?;
                stack.push(Py::Global(key_to_string(&module), key_to_string(&name)));
            }
            b'R' | 0x81 => {
                let args = stack
                    .pop()
                    .ok_or_else(|| "REDUCE/NEWOBJ missing args".to_string())?;
                let callable = stack
                    .pop()
                    .ok_or_else(|| "REDUCE/NEWOBJ missing callable".to_string())?;
                let arg_list: &[Py] = match &args {
                    Py::Tuple(v) => v.as_slice(),
                    _ => &[],
                };
                let result = match &callable {
                    Py::Global(module, name)
                        if module == "torch._utils"
                            && matches!(
                                name.as_str(),
                                "_rebuild_tensor_v2" | "_rebuild_tensor" | "_rebuild_tensor_v3"
                            ) =>
                    {
                        if arg_list.len() < 4 {
                            return Err("_rebuild_tensor args too short".to_string());
                        }
                        let (storage_type, storage_key, numel) = match &arg_list[0] {
                            Py::StorageRef {
                                storage_type,
                                key,
                                numel,
                            } => (storage_type.clone(), key.clone(), *numel),
                            _ => return Err("_rebuild_tensor first arg is not StorageRef".to_string()),
                        };
                        let storage_offset = as_int(&arg_list[1])?;
                        let shape = as_usize_vec(&arg_list[2])?;
                        let stride = as_i64_vec(&arg_list[3])?;
                        let actual = checked_numel(&shape)?;
                        if storage_offset == 0 && actual > numel {
                            return Err("tensor shape exceeds storage size".to_string());
                        }
                        Py::Tensor(TensorMeta {
                            storage_key,
                            storage_type,
                            storage_offset,
                            shape,
                            stride,
                        })
                    }
                    Py::Global(module, name)
                        if module == "torch._utils" && name == "_rebuild_parameter" =>
                    {
                        match arg_list.first() {
                            Some(Py::Tensor(m)) => Py::Tensor(m.clone()),
                            _ => return Err("_rebuild_parameter expected Tensor".to_string()),
                        }
                    }
                    Py::Global(module, name)
                        if module == "collections"
                            && matches!(name.as_str(), "OrderedDict" | "defaultdict") =>
                    {
                        Py::Dict(Rc::new(RefCell::new(Vec::new())))
                    }
                    Py::Global(module, name) if module == "torch" && name == "Size" => {
                        match arg_list.first() {
                            Some(Py::Tuple(v)) => Py::Tuple(v.clone()),
                            _ => Py::Tuple(Vec::new()),
                        }
                    }
                    _ => Py::None,
                };
                stack.push(result);
            }
            b'b' => {
                let state = stack.pop().ok_or_else(|| "BUILD underflow".to_string())?;
                if matches!(state, Py::None) {
                    continue;
                }
                match stack.last_mut() {
                    Some(Py::Dict(dst)) => {
                        if let Py::Dict(src) = &state {
                            let pairs = src.borrow().clone();
                            for (k, v) in pairs {
                                dict_set(dst, k, v);
                            }
                        }
                    }
                    Some(slot) => *slot = state,
                    None => return Err("BUILD on empty stack".to_string()),
                }
            }
            b'Q' => {
                let pid = stack
                    .pop()
                    .ok_or_else(|| "BINPERSID on empty stack".to_string())?;
                match pid {
                    Py::Tuple(items) if items.len() >= 5 => {
                        let storage_type = match &items[1] {
                            Py::Global(_, name) => name.clone(),
                            Py::Str(s) => s.rsplit('.').next().unwrap_or(s).to_string(),
                            _ => return Err("unexpected storage class in persistent id".to_string()),
                        };
                        let key = key_to_string(&items[2]);
                        let numel = usize::try_from(as_int(&items[4])?)
                            .map_err(|_| "negative storage numel".to_string())?;
                        stack.push(Py::StorageRef {
                            storage_type,
                            key,
                            numel,
                        });
                    }
                    _ => return Err("unsupported persistent id tuple".to_string()),
                }
            }
            other => return Err(format!("unsupported pickle opcode 0x{other:02x} at {}", c.pos - 1)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    const PY: &str = "/Users/qitmac001806/mlxgen-venv/bin/python";
    const TEST_ROOT: &str = "/tmp/pth_test_dir";

    #[test]
    fn generated_archives_protocols_and_views() {
        let dir = format!("{TEST_ROOT}/gen_{}", std::process::id());
        fs::create_dir_all(&dir).unwrap();
        let script = r#"
import os, sys, torch
from collections import OrderedDict
out = sys.argv[1]
torch.manual_seed(1234)
long_key = "long_key_" + ("k" * 400)
for proto in (2, 4):
    base = torch.randn(11, 13, 17, dtype=torch.float32)
    off_contig = torch.randn(3 * 5 * 7 + 40)[40:].view(3, 5, 7)
    items = [
        ("fp16", torch.randn(3, 5, 7).half()),
        ("bf16", torch.randn(3, 5, 7).bfloat16()),
        ("f32", torch.randn(3, 5, 7)),
        ("off_view", off_contig),
        ("noncontig", base[2:8, 3:10, 4:12]),
        ("transposed", base.transpose(0, 2)),
        (long_key, torch.randn(2, 300).to(torch.bfloat16)),
        ("f64", torch.randn(4, 2, dtype=torch.float64)),
    ]
    inner = OrderedDict(items) if proto == 2 else dict(items)
    outer = {"state_dict": inner, "epoch": 3}
    path = os.path.join(out, f"m{proto}.pth")
    torch.save(outer, path, pickle_protocol=proto)
    for i, (k, t) in enumerate(items):
        tag = f"{proto}_{i}"
        raw = t.detach().contiguous().view(torch.uint8).numpy().tobytes()
        with open(os.path.join(out, tag + ".raw"), "wb") as f:
            f.write(raw)
        with open(os.path.join(out, tag + ".f16"), "wb") as f:
            f.write(t.detach().to(torch.float16).contiguous().numpy().tobytes())
        with open(os.path.join(out, tag + ".meta"), "w") as f:
            f.write(k + "\n" + "x".join(str(s) for s in t.shape) + "\n")
"#;
        let status = Command::new(PY)
            .args(["-c", script, &dir])
            .output()
            .expect("failed to run python");
        assert!(status.status.success(), "python failed: {}", String::from_utf8_lossy(&status.stderr));

        for proto in [2, 4] {
            let arc = PthArchive::open(&format!("{dir}/m{proto}.pth")).unwrap();
            assert_eq!(arc.prefix, format!("m{proto}"));
            let names = arc.tensor_names();
            assert_eq!(names.len(), 8);
            assert!(names.iter().any(|n| n.len() > 400));
            for i in 0..8 {
                let meta_txt = fs::read_to_string(format!("{dir}/{proto}_{i}.meta")).unwrap();
                let mut lines = meta_txt.lines();
                let name = lines.next().unwrap();
                let shape: Vec<usize> = lines
                    .next()
                    .unwrap()
                    .split('x')
                    .map(|s| s.parse().unwrap())
                    .collect();
                assert_eq!(names[i], name);
                let info = arc.info(name).unwrap();
                assert_eq!(info.shape, shape);
                let expected_raw = fs::read(format!("{dir}/{proto}_{i}.raw")).unwrap();
                assert_eq!(arc.tensor_bytes(name).unwrap(), expected_raw, "raw mismatch {name} proto {proto}");
                let expected_f16 = fs::read(format!("{dir}/{proto}_{i}.f16")).unwrap();
                let (got_f16, got_shape) = arc.tensor_f16(name).unwrap();
                assert_eq!(got_shape, shape);
                assert_eq!(got_f16, expected_f16, "f16 mismatch {name} proto {proto}");
            }
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn official_pos_emb_matches_torch() {
        let dir = format!("{TEST_ROOT}/real_{}", std::process::id());
        fs::create_dir_all(&dir).unwrap();
        let real_path = "/Users/qitmac001806/models/seedvr2-downloads/test/pos_emb.pt";
        let script = r#"
import sys, torch
t = torch.load(sys.argv[1], weights_only=True).to(torch.float16).contiguous()
with open(sys.argv[2], "wb") as f:
    f.write(t.numpy().tobytes())
"#;
        let out = Command::new(PY)
            .args(["-c", script, real_path, &format!("{dir}/expected.f16")])
            .output()
            .expect("failed to run python");
        assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
        let expected = fs::read(format!("{dir}/expected.f16")).unwrap();

        let (bytes, shape) = load_pt_f16(real_path, "embedding").unwrap();
        assert_eq!(shape, vec![58, 5120]);
        assert_eq!(bytes, expected);

        let arc = PthArchive::open(real_path).unwrap();
        assert_eq!(arc.prefix, "pos_emb");
        assert!(arc.tensor_names().is_empty());

        fs::remove_dir_all(&dir).unwrap();
        let _ = fs::remove_dir(TEST_ROOT);
    }
}
