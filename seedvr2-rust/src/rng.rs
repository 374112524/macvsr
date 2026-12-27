//! MLX-compatible PRNG: mx.random.normal(shape, key=seed) -> astype(float16).

const ROT: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];

#[inline]
fn rotl(x: u32, r: u32) -> u32 {
    (x << r) | (x >> (32 - r))
}

fn threefry2x32(key: (u32, u32), count: (u32, u32)) -> (u32, u32) {
    let ks = [key.0, key.1, key.0 ^ key.1 ^ 0x1BD11BDA];
    let mut vx = count.0.wrapping_add(ks[0]);
    let mut vy = count.1.wrapping_add(ks[1]);
    for i in 0..5u32 {
        for &r in ROT[(i % 2) as usize].iter() {
            vx = vx.wrapping_add(vy);
            vy = rotl(vy, r);
            vy ^= vx;
        }
        vx = vx.wrapping_add(ks[((i + 1) % 3) as usize]);
        vy = vy
            .wrapping_add(ks[((i + 2) % 3) as usize])
            .wrapping_add(i + 1);
    }
    (vx, vy)
}

/// MLX metal `erfinv` (erf.h) in f32.
pub fn erfinv_metal(a: f32) -> f32 {
    let mut t = a.mul_add(-a, 1.0f32);
    t = t.ln();
    let mut p;
    if t.abs() > 6.125f32 {
        p = 3.03697567e-10f32;
        for &c in &[
            2.93243101e-8f32,
            1.22150334e-6,
            2.84108955e-5,
            3.93552968e-4,
            3.02698812e-3,
            4.83185798e-3,
            -2.64646143e-1,
            8.40016484e-1,
        ] {
            p = p.mul_add(t, c);
        }
    } else {
        p = 5.43877832e-9f32;
        for &c in &[
            1.43285448e-7f32,
            1.22774793e-6,
            1.12963626e-7,
            -5.61530760e-5,
            -1.47697632e-4,
            2.31468678e-3,
            1.15392581e-2,
            -2.32015476e-1,
            8.86226892e-1,
        ] {
            p = p.mul_add(t, c);
        }
    }
    a * p
}

/// Reproduce mx.random.normal(shape=[1,C,1,H,W], key=seed) cast to f16,
/// returned in NCHW linear order as f16 bits.
pub fn mlx_normal_f16_nchw(seed: u64, total: usize) -> Vec<u16> {
    let key = ((seed >> 32) as u32, seed as u32);
    let half = total / 2;
    let odd = total % 2;
    let mut bits = vec![0u32; total];
    for j in 0..half {
        let (x, y) = threefry2x32(key, (j as u32, (j + half) as u32));
        bits[j] = x;
        bits[j + half] = y;
    }
    if odd == 1 {
        let (x, _) = threefry2x32(key, (half as u32, 0));
        bits[half] = x;
    }
    let maxval: f32 = u32::MAX as f32; // 2^32 in f32
    let upper = 0.99999994f32; // nextafter(1.0f, 0.0f)
    let low = -0.99999994f32; // nextafter(-1.0f, 0.0f)
    let range = 1.0f32 - low;
    let sqrt2 = 2.0f64.sqrt() as f32;
    let mut out = Vec::with_capacity(total);
    for &b in &bits {
        let u = (b as f32) / maxval;
        let u = u.min(upper);
        let s = range * u + low;
        let e = erfinv_metal(s);
        out.push(crate::ops::half_from_f32(sqrt2 * e));
    }
    out
}
