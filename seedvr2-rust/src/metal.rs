//! Metal host backend: runtime-compiled MSL library, pipeline cache, one command
//! buffer with a single compute encoder per submit, shared-storage buffers.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_void};
use std::ptr::{self, NonNull};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSDictionary, NSObject, NSString};
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLBarrierScope, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLMathMode,
    MTLResourceOptions, MTLSize,
};

type Device = ProtocolObject<dyn MTLDevice>;
type Library = ProtocolObject<dyn MTLLibrary>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
type Buffer = ProtocolObject<dyn MTLBuffer>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

pub struct MetalCtx {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<Library>,
    pipelines: RefCell<HashMap<String, Retained<Pipeline>>>,
    cmd: RefCell<Option<Retained<CommandBuffer>>>,
    enc: RefCell<Option<Retained<Encoder>>>,
    err: RefCell<CString>,
    pool: RefCell<HashMap<usize, Vec<RawBuf>>>,
    pooled_bytes: RefCell<usize>,
    in_flight: RefCell<HashSet<usize>>,
    // Observational allocation tracking (SV_MEMTRACE=1): bytes actually handed out by
    // Metal device (live, incl. pooled-but-dead) and the high-water mark. This is the
    // real GPU footprint that triggers kIOGPUCommandBufferCallbackErrorOutOfMemory,
    // as opposed to the estimate_working_set_bytes analytical model.
    mem_live: Cell<u64>,
    mem_peak: Cell<u64>,
    mem_allocs: Cell<u64>,
    mem_submits: Cell<u64>,
    mem_trace: bool,
    fp_peak: Cell<u64>,
    pub pool_cap: Cell<usize>,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct RawBuf {
    pub mtl: *mut c_void,
    pub cpu: *mut u8,
    pub bytes: usize,
    pub offset: usize,
    pub own: i32,
}

pub struct Buf {
    raw: RawBuf,
    ctx: *mut MetalCtx,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn bytes(&self) -> usize {
        self.raw.bytes
    }
    pub fn cpu_ptr(&self) -> *mut u8 {
        unsafe { self.raw.cpu.add(self.raw.offset) }
    }
    pub fn raw(&self) -> RawBuf {
        self.raw
    }
    /// Non-owning byte view into this buffer.
    pub unsafe fn view(&self, offset: usize, bytes: usize) -> Buf {
        Buf {
            raw: RawBuf {
                offset: self.raw.offset + offset,
                bytes,
                own: 0,
                ..self.raw
            },
            ctx: self.ctx,
        }
    }
    pub fn as_f16_slice(&self) -> &[u16] {
        let n = self.raw.bytes / 2;
        unsafe { std::slice::from_raw_parts(self.cpu_ptr() as *const u16, n) }
    }
    pub fn as_f32_slice(&self) -> &[f32] {
        let n = self.raw.bytes / 4;
        unsafe { std::slice::from_raw_parts(self.cpu_ptr() as *const f32, n) }
    }
    pub fn read_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.cpu_ptr() as *const u8, self.raw.bytes) }
    }
}

const POOL_CAP_BYTES: usize = 4 << 30;

/// macOS task_vm_info (TASK_VM_INFO, rev3) — exposes the exact phys_footprint
/// ledger used by Activity Monitor / `footprint`, including IOAccelerator (Metal)
/// dirty memory. This is the real resident footprint, unlike mem_live which only
/// counts Buf handles tracked by Rust.
#[repr(C)]
struct TaskVmInfo {
    virtual_size: u64,
    region_count: u32,
    page_size: u32,
    resident_size: u64,
    resident_size_peak: u64,
    device: u64,
    device_peak: u64,
    internal: u64,
    internal_peak: u64,
    external: u64,
    external_peak: u64,
    reusable: u64,
    reusable_peak: u64,
    purgeable_volatile_pmap: u64,
    purgeable_volatile_resident: u64,
    purgeable_volatile_virtual: u64,
    compressed: u64,
    compressed_peak: u64,
    compressed_lifetime: u64,
    phys_footprint: u64,
    min_address: u64,
    max_address: u64,
    ledgers: [i64; 21],
}
unsafe extern "C" {
    fn mach_task_self() -> u32;
    fn task_info(
        target_task: u32,
        flavor: u32,
        task_info_out: *mut u8,
        task_info_count: *mut u32,
    ) -> i32;
}
pub fn phys_footprint_bytes() -> Option<u64> {
    let mut info: TaskVmInfo = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<TaskVmInfo>() / 4) as u32;
    let rc = unsafe { task_info(mach_task_self(), 22, &mut info as *mut _ as *mut u8, &mut count) };
    if rc == 0 { Some(info.phys_footprint) } else { None }
}
pub fn mem_trace_on() -> bool {
    std::env::var("SV_MEMTRACE").map(|v| v != "0").unwrap_or(false)
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.raw.own == 1 && !self.raw.mtl.is_null() {
            let buf = self.raw;
            let pooled = unsafe {
                let ctx = &*self.ctx;
                let mut total = ctx.pooled_bytes.borrow_mut();
                if *total + buf.bytes <= ctx.pool_cap.get() {
                    *total += buf.bytes;
                    ctx.pool.borrow_mut().entry(buf.bytes).or_default().push(buf);
                    true
                } else {
                    false
                }
            };
            if !pooled {
                unsafe {
                    let ctx = &*self.ctx;
                    ctx.mem_free(buf.bytes);
                    let _ = Retained::from_raw(buf.mtl as *mut Buffer);
                }
            }
        } else if self.raw.mtl.is_null() == false && self.raw.own == 2 {
            unsafe {
                let ctx = &*self.ctx;
                ctx.mem_free(self.raw.bytes);
                let _ = Retained::from_raw(self.raw.mtl as *mut Buffer);
            }
        }
    }
}

impl MetalCtx {
    fn set_error(&self, msg: &str) {
        *self.err.borrow_mut() = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    }

    pub fn error(&self) -> String {
        self.err.borrow().to_string_lossy().into_owned()
    }

    pub fn new(source: &str) -> Result<Box<MetalCtx>, String> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Err("no Metal device".into());
        };
        if std::env::var("SV_MEMTRACE").map(|v| v != "0").unwrap_or(false) {
            eprintln!("[memtrace] Metal recommendedMaxWorkingSetSize = {:.3} GB (device GI unrealistic)",
                device.recommendedMaxWorkingSetSize() as f64 / 1e9);
        }
        let Some(queue) = device.newCommandQueue() else {
            return Err("no command queue".into());
        };
        let started = std::time::Instant::now();
        let options = MTLCompileOptions::new();
        // Safe math is mandatory: fast math breaks transcendental accuracy.
        options.setMathMode(MTLMathMode::Safe);
        let key = NSString::from_str("RVS_TENSOR");
        let value = NSString::from_str("1");
        let value: Retained<NSObject> = unsafe { Retained::cast_unchecked(value) };
        let macros: Retained<NSDictionary<NSString, NSObject>> =
            NSDictionary::from_slices(&[&*key], &[&*value]);
        unsafe { options.setPreprocessorMacros(Some(&macros)) };
        let name = NSString::from_str(source);
        let library = match device.newLibraryWithSource_options_error(&name, Some(&options)) {
            Ok(lib) => lib,
            Err(e) => {
                return Err(format!("shader compile failed: {}", e.localizedDescription()));
            }
        };
        let cold_compile = started.elapsed().as_secs_f64() > 0.030;
        let ctx = Box::new(MetalCtx {
            device,
            queue,
            library,
            pipelines: RefCell::new(HashMap::new()),
            cmd: RefCell::new(None),
            enc: RefCell::new(None),
            err: RefCell::new(CString::new("").unwrap()),
            pool: RefCell::new(HashMap::new()),
            pooled_bytes: RefCell::new(0),
            in_flight: RefCell::new(HashSet::new()),
            mem_live: Cell::new(0),
            mem_peak: Cell::new(0),
            mem_allocs: Cell::new(0),
            mem_submits: Cell::new(0),
            mem_trace: std::env::var("SV_MEMTRACE").map(|v| v != "0").unwrap_or(false),
            fp_peak: Cell::new(0),
            pool_cap: Cell::new(POOL_CAP_BYTES),
        });
        if cold_compile {
            let t0 = std::time::Instant::now();
            let names: Retained<NSArray<NSString>> = ctx.library.functionNames();
            let labels: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            let device_ptr = Retained::as_ptr(&ctx.device) as usize;
            let library_ptr = Retained::as_ptr(&ctx.library) as usize;
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .max(1);
            let chunk = labels.len().div_ceil(threads).max(1);
            let made: Vec<(String, usize)> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for part in labels.chunks(chunk) {
                    handles.push(scope.spawn(move || {
                        let device = unsafe { &*(device_ptr as *const Device) };
                        let library = unsafe { &*(library_ptr as *const Library) };
                        let mut out = Vec::new();
                        for label in part {
                            let ns = NSString::from_str(label);
                            let Some(function) = library.newFunctionWithName(&ns) else {
                                continue;
                            };
                            if let Ok(pipeline) =
                                device.newComputePipelineStateWithFunction_error(&function)
                            {
                                out.push((label.clone(), Retained::into_raw(pipeline) as usize));
                            }
                        }
                        out
                    }));
                }
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap_or_default())
                    .collect()
            });
            {
                let mut cache = ctx.pipelines.borrow_mut();
                for (label, raw) in made {
                    if let Some(p) = unsafe { Retained::from_raw(raw as *mut Pipeline) } {
                        cache.insert(label, p);
                    }
                }
            }
            if std::env::var_os("SV_PROF").is_some() {
                eprintln!(
                    "[sv] pipeline precreate {:.3}s ({} kernels, cold=1)",
                    t0.elapsed().as_secs_f64(),
                    labels.len()
                );
            }
        }
        Ok(ctx)
    }

    pub fn alloc(&self, bytes: usize, zero: bool) -> Buf {
        self.alloc_inner(bytes, zero, zero)
    }

    /// Allocation for buffers the CPU will write into before any GPU op.
    pub fn alloc_cpu(&self, bytes: usize, zero: bool) -> Buf {
        self.alloc_inner(bytes, zero, true)
    }

    /// Track a fresh Metal allocation (bytes actually resident on the device).
    fn mem_alloc(&self, len: usize) {
        let live = self.mem_live.get() + len as u64;
        self.mem_live.set(live);
        self.mem_allocs.set(self.mem_allocs.get() + 1);
        if live > self.mem_peak.get() {
            self.mem_peak.set(live);
        }
        if self.mem_trace {
            if let Some(fp) = phys_footprint_bytes() {
                if fp > self.fp_peak.get() { self.fp_peak.set(fp); }
            }
            if len > (512 << 20) || self.mem_allocs.get() % 500 == 0 {
                eprintln!("[memtrace] alloc#{} live {:.3}GB peak {:.3}GB fp {:.2}GiB (just +{:.1}MB){}",
                    self.mem_allocs.get(), live as f64/1e9, self.mem_peak.get() as f64/1e9,
                    self.fp_peak.get() as f64/(1<<30) as f64, len as f64/1e6,
                    if len > (512 << 20) { " <-- BIG" } else { "" });
            }
        }
    }

    /// Track a Metal buffer release (Retained dropped back to the device).
    fn mem_free(&self, len: usize) {
        self.mem_live.set(self.mem_live.get().saturating_sub(len as u64));
    }

    /// Reset the phys_footprint high-water mark for a new pipeline stage.
    pub fn mem_fp_reset(&self) {
        self.fp_peak.set(phys_footprint_bytes().unwrap_or(0));
    }

    /// Dump the real allocation high-water mark. Called at OOM or process milestones.
    pub fn mem_report(&self, tag: &str) {
        if let Some(fp) = phys_footprint_bytes() {
            if fp > self.fp_peak.get() { self.fp_peak.set(fp); }
        }
        eprintln!("[memtrace] {tag}: live {:.3}GB peak {:.3}GB pooled {:.3}GB fp {:.2}GiB fp_peak {:.2}GiB allocs {}",
            self.mem_live.get() as f64/1e9,
            self.mem_peak.get() as f64/1e9,
            *self.pooled_bytes.borrow() as f64/1e9,
            phys_footprint_bytes().unwrap_or(0) as f64/(1<<30) as f64,
            self.fp_peak.get() as f64/(1<<30) as f64,
            self.mem_allocs.get());
    }

    fn alloc_inner(&self, bytes: usize, zero: bool, cpu_write: bool) -> Buf {
        let len = ((if bytes == 0 { 16 } else { bytes }) + 255) & !255usize;
        let reused = if cpu_write {
            let mut pool = self.pool.borrow_mut();
            let mut picked = None;
            if let Some(v) = pool.get_mut(&len) {
                let flight = self.in_flight.borrow();
                if let Some(idx) = v.iter().position(|raw| !flight.contains(&(raw.mtl as usize))) {
                    picked = Some(v.swap_remove(idx));
                    *self.pooled_bytes.borrow_mut() -= len;
                }
            }
            picked
        } else {
            let mut raw = self.pool.borrow_mut().get_mut(&len).and_then(|v| v.pop());
            if raw.is_some() {
                *self.pooled_bytes.borrow_mut() -= len;
            }
            raw.take()
        };
        let raw = if let Some(mut raw) = reused {
            if zero {
                unsafe { ptr::write_bytes(raw.cpu, 0, len) };
            }
            raw.offset = 0;
            raw.own = 1;
            raw
        } else {
            match self
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            {
                Some(buffer) => {
                    let cpu = buffer.contents().as_ptr() as *mut u8;
                    if zero {
                        unsafe { ptr::write_bytes(cpu, 0, len) };
                    }
                    self.mem_alloc(len);
                    RawBuf {
                        mtl: Retained::into_raw(buffer) as *mut c_void,
                        cpu,
                        bytes: len,
                        offset: 0,
                        own: 1,
                    }
                }
                None => {
                    self.set_error(&format!("buffer allocation failed ({len} bytes)"));
                    if self.mem_trace {
                        self.mem_report(&format!("ALLOC FAIL len={:.1}MB", len as f64/1e6));
                    }
                    RawBuf::default()
                }
            }
        };
        Buf {
            raw,
            ctx: self as *const MetalCtx as *mut MetalCtx,
        }
    }

    /// Wrap external page-aligned memory in a shared Metal buffer (not pooled).
    pub unsafe fn from_raw_ptr(&self, ptr: *mut u8, len: usize) -> Option<Buf> {
        let np = NonNull::new(ptr as *mut c_void)?;
        let buffer = self
            .device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                np,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )?;
        let cpu = buffer.contents().as_ptr() as *mut u8;
        self.mem_alloc(len);
        Some(Buf {
            raw: RawBuf {
                mtl: Retained::into_raw(buffer) as *mut c_void,
                cpu,
                bytes: len,
                offset: 0,
                own: 2,
            },
            ctx: self as *const MetalCtx as *mut MetalCtx,
        })
    }

    pub fn from_bytes(&self, data: &[u8]) -> Buf {
        let out = self.alloc_cpu(data.len() + 16, false);
        let n = data.len();
        if out.raw.bytes >= n {
            parallel_copy(unsafe { out.cpu_ptr() }, data);
        }
        out
    }

    pub fn set_pool_cap_gb(&self, gb: f64) {
        let bytes = if gb <= 0.0 { 0 } else { (gb * 1e9).min(usize::MAX as f64) as usize };
        self.pool_cap.set(bytes);
        self.flush_pool();
    }

    pub fn flush_pool(&self) {
        let mut pool = self.pool.borrow_mut();
        for (_, bufs) in pool.drain() {
            for b in bufs {
                if !b.mtl.is_null() {
                    self.mem_free(b.bytes);
                    unsafe {
                        let _ = Retained::from_raw(b.mtl as *mut Buffer);
                    }
                }
            }
        }
        *self.pooled_bytes.borrow_mut() = 0;
    }

    fn pipeline(&self, name: &str) -> Result<Retained<Pipeline>, String> {
        if let Some(found) = self.pipelines.borrow().get(name) {
            return Ok(found.clone());
        }
        let ns_name = NSString::from_str(name);
        let Some(function) = self.library.newFunctionWithName(&ns_name) else {
            return Err(format!("kernel not found: {name}"));
        };
        match self.device.newComputePipelineStateWithFunction_error(&function) {
            Ok(p) => {
                self.pipelines.borrow_mut().insert(name.to_string(), p.clone());
                Ok(p)
            }
            Err(e) => Err(format!("pipeline {name} failed: {}", e.localizedDescription())),
        }
    }

    pub fn begin(&self) -> Result<(), String> {
        if self.cmd.borrow().is_some() {
            return Err("begin while a command buffer is open".into());
        }
        let Some(cmd) = self.queue.commandBuffer() else {
            return Err("command buffer allocation failed".into());
        };
        *self.cmd.borrow_mut() = Some(cmd);
        *self.enc.borrow_mut() = None;
        Ok(())
    }

    pub fn dispatch(
        &self,
        kernel: &str,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        bufs: &[&Buf],
        params: Option<&[u8]>,
    ) -> Result<(), String> {
        if self.cmd.borrow().is_none() {
            self.begin()?;
        }
        let state = self.pipeline(kernel)?;
        if self.enc.borrow().is_none() {
            let cmd = self.cmd.borrow();
            let Some(cmd) = cmd.as_ref() else {
                return Err("no command buffer".into());
            };
            let Some(enc) = cmd.computeCommandEncoder() else {
                return Err("encoder allocation failed".into());
            };
            *self.enc.borrow_mut() = Some(enc);
        }
        let enc_guard = self.enc.borrow();
        let Some(enc) = enc_guard.as_ref() else {
            return Err("no encoder".into());
        };
        enc.setComputePipelineState(&state);
        for (i, b) in bufs.iter().enumerate() {
            if b.raw.mtl.is_null() {
                return Err(format!("null Metal buffer for {kernel} at index {i}"));
            }
            let buf = unsafe { &*(b.raw.mtl as *const Buffer) };
            self.in_flight.borrow_mut().insert(b.raw.mtl as usize);
            unsafe { enc.setBuffer_offset_atIndex(Some(buf), b.raw.offset, i) };
        }
        if let Some(p) = params {
            if !p.is_empty() {
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new_unchecked(p.as_ptr() as *mut c_void),
                        p.len(),
                        bufs.len(),
                    )
                };
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid.0 as usize,
                height: grid.1 as usize,
                depth: grid.2 as usize,
            },
            MTLSize {
                width: tg.0 as usize,
                height: tg.1 as usize,
                depth: tg.2 as usize,
            },
        );
        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        Ok(())
    }

    pub fn submit(&self) -> Result<(), String> {
        if let Some(enc) = self.enc.borrow_mut().take() {
            enc.endEncoding();
        }
        let Some(cmd) = self.cmd.borrow_mut().take() else {
            return Ok(());
        };
        let sn = self.mem_submits.get() + 1;
        self.mem_submits.set(sn);
        cmd.commit();
        cmd.waitUntilCompleted();
        if self.mem_trace {
            if let Some(fp) = phys_footprint_bytes() {
                if fp > self.fp_peak.get() { self.fp_peak.set(fp); }
            }
        }
        self.in_flight.borrow_mut().clear();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            let detail = match cmd.error() {
                Some(e) => e.localizedDescription().to_string(),
                None => "unknown".to_string(),
            };
            if self.mem_trace {
                self.mem_report(&format!("SUBMIT#{sn} FAILED"));
            }
            return Err(format!("GPU command failed: {detail}"));
        }
        if self.mem_trace && (sn == 1 || sn % 5 == 0) {
            eprintln!("[memtrace] submit#{sn}: live {:.3}GB peak {:.3}GB pooled {:.3}GB",
                self.mem_live.get() as f64/1e9, self.mem_peak.get() as f64/1e9,
                *self.pooled_bytes.borrow() as f64/1e9);
        }
        Ok(())
    }
}

impl Drop for MetalCtx {
    fn drop(&mut self) {
        if let Some(enc) = self.enc.borrow_mut().take() {
            enc.endEncoding();
        }
        if let Some(cmd) = self.cmd.borrow_mut().take() {
            cmd.commit();
            cmd.waitUntilCompleted();
        }
        let mut pool = self.pool.borrow_mut();
        for (_, bufs) in pool.drain() {
            for b in bufs {
                if !b.mtl.is_null() {
                    self.mem_free(b.bytes);
                    unsafe {
                        let _ = Retained::from_raw(b.mtl as *mut Buffer);
                    }
                }
            }
        }
        if self.mem_trace {
            self.mem_report("FINAL");
        }
    }
}

/// Helper to reinterpret a plain-old-data struct as a byte slice for setBytes.
pub fn bytes_of<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// Copy large slices across a few threads; small slices stay single-threaded.
fn parallel_copy(dst: *mut u8, src: &[u8]) {
    let n = src.len();
    let threads = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(4)
        .clamp(2, 8)
        .min(n / (1 << 19));
    if threads <= 1 {
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, n) };
        return;
    }
    let chunk = ((n + threads - 1) / threads + 63) & !63usize;
    std::thread::scope(|scope| {
        for (i, part) in src.chunks(chunk).enumerate() {
            let d = dst as usize + i * chunk;
            scope.spawn(move || unsafe {
                ptr::copy_nonoverlapping(part.as_ptr(), d as *mut u8, part.len());
            });
        }
    });
}
