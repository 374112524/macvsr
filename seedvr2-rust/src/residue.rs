//! One-step lattice residue metric (reference `_max_tile_lattice_pct`).

fn fft1d(re: &mut [f32], im: &mut [f32], inv: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = 2.0 * std::f64::consts::PI / len as f64 * if inv { 1.0 } else { -1.0 };
        let wlen = (ang.cos() as f32, ang.sin() as f32);
        let half = len / 2;
        let mut i = 0usize;
        while i < n {
            let mut w = (1.0f32, 0.0f32);
            for k in 0..half {
                let a = i + k;
                let b = a + half;
                let (ur, ui) = (re[a], im[a]);
                let (vr, vi) = (
                    re[b] * w.0 - im[b] * w.1,
                    re[b] * w.1 + im[b] * w.0,
                );
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;
                let nw = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
                w = nw;
            }
            i += len;
        }
        len <<= 1;
    }
    if inv {
        let s = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= s;
        }
        for v in im.iter_mut() {
            *v *= s;
        }
    }
}

pub fn max_tile_lattice_pct(lum: &[f32], h: usize, w: usize) -> f32 {
    const SIZE: usize = 256;
    if h < SIZE || w < SIZE {
        return f32::NAN;
    }
    let mut win = vec![0f32; SIZE];
    for i in 0..SIZE {
        win[i] = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (SIZE - 1) as f32).cos();
    }
    let mut high = vec![false; SIZE * SIZE];
    let mut lat = vec![false; SIZE * SIZE];
    let mut high_lat = Vec::new();
    for i in 0..SIZE {
        let fy = i as i32 - 128;
        let ay = fy.abs() % 32;
        let y_on = ay <= 1 || ay >= 31;
        for j in 0..SIZE {
            let fx = j as i32 - 128;
            let ax = fx.abs() % 32;
            let on = y_on && (ax <= 1 || ax >= 31);
            let hp = fy * fy + fx * fx >= SIZE as i32;
            let idx = i * SIZE + j;
            high[idx] = hp;
            lat[idx] = on;
            if hp && on {
                high_lat.push(idx);
            }
        }
    }
    let mut re = vec![0f32; SIZE * SIZE];
    let mut im = vec![0f32; SIZE * SIZE];
    let mut best = f32::NAN;
    let mut y0 = 0usize;
    while y0 + SIZE <= h {
        let mut x0 = 0usize;
        while x0 + SIZE <= w {
            let mut mean = 0f64;
            for y in 0..SIZE {
                let row = (y0 + y) * w + x0;
                for x in 0..SIZE {
                    mean += lum[row + x] as f64;
                }
            }
            let mean = (mean / (SIZE * SIZE) as f64) as f32;
            for y in 0..SIZE {
                let row = (y0 + y) * w + x0;
                for x in 0..SIZE {
                    re[y * SIZE + x] = (lum[row + x] - mean) * win[y] * win[x];
                    im[y * SIZE + x] = 0.0;
                }
            }
            // rows
            for y in 0..SIZE {
                fft1d(
                    &mut re[y * SIZE..(y + 1) * SIZE],
                    &mut im[y * SIZE..(y + 1) * SIZE],
                    false,
                );
            }
            // cols
            let mut cr = vec![0f32; SIZE];
            let mut ci = vec![0f32; SIZE];
            for x in 0..SIZE {
                for y in 0..SIZE {
                    cr[y] = re[y * SIZE + x];
                    ci[y] = im[y * SIZE + x];
                }
                fft1d(&mut cr, &mut ci, false);
                for y in 0..SIZE {
                    re[y * SIZE + x] = cr[y];
                    im[y * SIZE + x] = ci[y];
                }
            }
            let mut total = 0f64;
            let mut lattice = 0f64;
            for i in 0..SIZE {
                let ky = (i + 128) & 255;
                for j in 0..SIZE {
                    let idx = i * SIZE + j;
                    if !high[idx] {
                        continue;
                    }
                    let kx = (j + 128) & 255;
                    let kidx = ky * SIZE + kx;
                    let p = (re[kidx] as f64) * (re[kidx] as f64)
                        + (im[kidx] as f64) * (im[kidx] as f64);
                    total += p;
                    if lat[idx] {
                        lattice += p;
                    }
                }
            }
            if total > 0.0 {
                let pct = (100.0 * lattice / total) as f32;
                if !best.is_finite() || pct > best {
                    best = pct;
                }
            }
            x0 += SIZE;
        }
        y0 += SIZE;
    }
    best
}

pub fn one_step_residue_detected(decoded_pct: f32, reference_pct: f32) -> bool {
    if !decoded_pct.is_finite() {
        return false;
    }
    let threshold = 3.0f32.max(2.0 * reference_pct.max(0.5));
    decoded_pct > threshold
}
