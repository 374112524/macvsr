//! Minimal mmap'd safetensors reader.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;

pub struct SafeTensors {
    map: *mut u8,
    len: usize,
    data_base: usize,
    pub entries: HashMap<String, Entry>,
    pub metadata: Option<serde_json::Value>,
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = 14 - exp;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let half_way = 1u32 << (shift - 1);
        if rem > half_way || (rem == half_way && (half & 1) != 0) {
            half += 1;
        }
        return sign | half;
    }
    if exp >= 31 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }
    let mut half = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1fff) > 0x1000 || ((mant & 0x1fff) == 0x1000 && (half & 1) != 0) {
        half += 1;
    }
    half
}

pub fn bf16_bits_to_f16_bits(b: u16) -> u16 {
    f32_to_f16_bits(f32::from_bits((b as u32) << 16))
}

pub fn float_bytes_to_f16(data: &[u8], dtype: &str) -> Result<Vec<u8>, String> {
    match dtype {
        "F16" => Ok(data.to_vec()),
        "BF16" => {
            let mut out = Vec::with_capacity(data.len());
            for c in data.chunks_exact(2) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                let f = f32::from_bits((b as u32) << 16);
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F32" => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for c in data.chunks_exact(4) {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("unsupported float dtype {other}")),
    }
}

#[derive(Clone)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

pub struct TensorView<'a> {
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub data: &'a [u8],
    pub rel_offset: usize,
}

impl SafeTensors {
    pub fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {path}: {e}"))?
            .len() as usize;
        if len < 16 {
            return Err(format!("file too small: {path}"));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        drop(file);
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(format!("mmap {path} failed"));
        }
        let map = ptr as *mut u8;
        let slice = unsafe { std::slice::from_raw_parts(map, len) };
        let header_len = u64::from_le_bytes(slice[..8].try_into().unwrap()) as usize;
        if 8 + header_len > len {
            return Err(format!("bad header length in {path}"));
        }
        let header: serde_json::Value = serde_json::from_slice(&slice[8..8 + header_len])
            .map_err(|e| format!("bad header json in {path}: {e}"))?;
        let data_base = 8 + header_len;
        let mut entries = HashMap::new();
        let metadata = header.get("__metadata__").cloned();
        if let Some(obj) = header.as_object() {
            for (name, v) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"]
                    .as_str()
                    .ok_or_else(|| format!("missing dtype for {name}"))?
                    .to_string();
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .ok_or_else(|| format!("missing shape for {name}"))?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = v["data_offsets"]
                    .as_array()
                    .ok_or_else(|| format!("missing data_offsets for {name}"))?;
                let start = data_base + offs[0].as_u64().unwrap_or(0) as usize;
                let end = data_base + offs[1].as_u64().unwrap_or(0) as usize;
                if end > len || start > end {
                    return Err(format!("bad offsets for {name} in {path}"));
                }
                entries.insert(
                    name.clone(),
                    Entry {
                        dtype,
                        shape,
                        offset: start,
                        nbytes: end - start,
                    },
                );
            }
        }
        Ok(SafeTensors { map, len, data_base, entries, metadata })
    }

    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let e = self.entries.get(name)?;
        let data = unsafe { std::slice::from_raw_parts(self.map.add(e.offset), e.nbytes) };
        Some(TensorView {
            dtype: &e.dtype,
            shape: &e.shape,
            data,
            rel_offset: e.offset - self.data_base,
        })
    }

    /// Page-aligned base pointer, page-rounded length, and shift from data_base.
    /// None if the mapping has no page padding past the file end.
    pub fn zero_copy_region(&self) -> Option<(*mut u8, usize, usize)> {
        let page = 4096usize;
        let page_off = self.data_base & !(page - 1);
        let shift = self.data_base - page_off;
        let avail = self.len - page_off;
        let aligned = (avail + page - 1) & !(page - 1);
        if aligned - avail < 16 {
            return None;
        }
        Some((unsafe { self.map.add(page_off) }, aligned, shift))
    }

    /// Bytes from the start of the data section to end of file.
    pub fn data_section(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.map.add(self.data_base), self.len - self.data_base) }
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
}

impl Drop for SafeTensors {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.map as *mut libc::c_void, self.len);
        }
    }
}

unsafe impl Send for SafeTensors {}
unsafe impl Sync for SafeTensors {}
