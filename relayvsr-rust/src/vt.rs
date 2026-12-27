//! Safe wrappers around `native/vt_native.m` (Apple VideoToolbox HQ 4x and
//! VTFrameRateConversion frame interpolation).

use std::ffi::{c_char, c_double, c_int, c_void, CStr};
use std::ptr;

const ERR_CAP: usize = 1024;

unsafe extern "C" {
    #[allow(dead_code)]
    fn rvs_vt_hq4_available() -> c_int;
    fn rvs_vt_frc_available() -> c_int;
    fn rvs_vt_hq4_preflight(w: c_int, h: c_int, err: *mut c_char, err_size: usize) -> c_int;
    fn rvs_vt_hq4_new(w: c_int, h: c_int, err: *mut c_char, err_size: usize) -> *mut c_void;
    fn rvs_vt_hq4_free(ctx: *mut c_void);
    fn rvs_vt_hq4_frame(
        ctx: *mut c_void,
        rgb24: *const u8,
        out_rgb24: *mut u8,
        err: *mut c_char,
        err_size: usize,
    ) -> c_int;
    fn rvs_vt_frc_new(
        w: c_int,
        h: c_int,
        phases: *const c_double,
        nphases: c_int,
        fps: c_double,
        err: *mut c_char,
        err_size: usize,
    ) -> *mut c_void;
    fn rvs_vt_frc_free(ctx: *mut c_void);
    fn rvs_vt_frc_pair(
        ctx: *mut c_void,
        prev_rgb24: *const u8,
        cur_rgb24: *const u8,
        prev_index: i64,
        out_rgb24: *mut u8,
        err: *mut c_char,
        err_size: usize,
    ) -> c_int;
}

fn err_text(buf: &[c_char]) -> String {
    let text = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
    if text.trim().is_empty() {
        "VideoToolbox error".to_string()
    } else {
        text.into_owned()
    }
}

pub fn hq4_preflight(width: usize, height: usize) -> Result<(), String> {
    let mut err = [0 as c_char; ERR_CAP];
    let rc = unsafe {
        rvs_vt_hq4_preflight(width as c_int, height as c_int, err.as_mut_ptr(), ERR_CAP)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(err_text(&err))
    }
}

pub fn frc_available() -> bool {
    unsafe { rvs_vt_frc_available() != 0 }
}

#[allow(dead_code)]
pub fn hq4_available() -> bool {
    unsafe { rvs_vt_hq4_available() != 0 }
}

pub struct Hq4 {
    ctx: *mut c_void,
}

impl Hq4 {
    pub fn new(width: usize, height: usize) -> Result<Self, String> {
        let mut err = [0 as c_char; ERR_CAP];
        let ctx = unsafe {
            rvs_vt_hq4_new(width as c_int, height as c_int, err.as_mut_ptr(), ERR_CAP)
        };
        if ctx.is_null() {
            Err(err_text(&err))
        } else {
            Ok(Self { ctx })
        }
    }

    pub fn process(&mut self, input: &[u8], output: &mut [u8]) -> Result<(), String> {
        let mut err = [0 as c_char; ERR_CAP];
        let rc = unsafe {
            rvs_vt_hq4_frame(
                self.ctx,
                input.as_ptr(),
                output.as_mut_ptr(),
                err.as_mut_ptr(),
                ERR_CAP,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(err_text(&err))
        }
    }
}

impl Drop for Hq4 {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { rvs_vt_hq4_free(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}

pub struct Frc {
    ctx: *mut c_void,
}

impl Frc {
    pub fn new(width: usize, height: usize, phases: &[f64], fps: f64) -> Result<Self, String> {
        let mut err = [0 as c_char; ERR_CAP];
        let ctx = unsafe {
            rvs_vt_frc_new(
                width as c_int,
                height as c_int,
                phases.as_ptr(),
                phases.len() as c_int,
                fps,
                err.as_mut_ptr(),
                ERR_CAP,
            )
        };
        if ctx.is_null() {
            Err(err_text(&err))
        } else {
            Ok(Self { ctx })
        }
    }

    pub fn pair(
        &mut self,
        prev: &[u8],
        cur: &[u8],
        prev_index: i64,
        out: &mut [u8],
    ) -> Result<(), String> {
        let mut err = [0 as c_char; ERR_CAP];
        let rc = unsafe {
            rvs_vt_frc_pair(
                self.ctx,
                prev.as_ptr(),
                cur.as_ptr(),
                prev_index,
                out.as_mut_ptr(),
                err.as_mut_ptr(),
                ERR_CAP,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(err_text(&err))
        }
    }
}

impl Drop for Frc {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { rvs_vt_frc_free(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}
