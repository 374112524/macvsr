//! Spatial VAE tiling helpers matching the reference VAETiler cosine blending.

pub fn cos_ramp(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        out.push(0.5 - 0.5 * (t * std::f32::consts::PI).cos());
    }
    out
}

/// Latent tile ranges [start,end) with the reference sliver skip rule.
pub fn latent_tile_ranges(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    let tile = tile.max(1);
    let ov = overlap.min(tile.saturating_sub(1));
    let stride = (tile - ov).max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < total {
        let end = (start + tile).min(total);
        if !(start > 0 && end - start <= ov) {
            out.push((start, end));
        }
        start += stride;
        if start >= total {
            break;
        }
    }
    out
}

/// Short side kept unsplit; long side split into the smallest number of
/// balanced tiles whose segments all fit within `tile` (2, 3, 4, ...).
pub fn short_side_strip_ranges(
    total: usize,
    tile: usize,
    overlap: usize,
) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    let tile = tile.max(1);
    let ov = overlap.min(tile.saturating_sub(1));
    let balanced = |n: usize| -> Vec<(usize, usize)> {
        let pad = ov / 2;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let seg_start = i * total / n;
            let seg_end = if i + 1 == n { total } else { (i + 1) * total / n };
            let start = if i == 0 { 0 } else { seg_start.saturating_sub(pad) };
            let end = if i + 1 == n { total } else { (seg_end + pad).min(total) };
            if end > start {
                out.push((start, end));
            }
        }
        out
    };
    let mut n = 2usize;
    loop {
        let seg = (total + n - 1) / n;
        if seg + ov <= tile {
            let out = balanced(n);
            if out.len() >= 2 {
                return out;
            }
        }
        n += 1;
        if n > total {
            break;
        }
    }
    balanced((total / (tile.saturating_sub(ov)).max(1) + 1).max(2))
}

/// Per-pixel 1D cosine blend weights for a tile of effective extent `eff`.
pub fn axis_weights(
    eff: usize,
    start: usize,
    end: usize,
    total: usize,
    overlap: usize,
    ramp: &[f32],
) -> Vec<f32> {
    let mut w = vec![1.0f32; eff];
    if overlap == 0 || eff <= 1 {
        return w;
    }
    let ov = overlap.min(eff - 1).min(ramp.len());
    if ov == 0 {
        return w;
    }
    if start > 0 {
        for i in 0..ov {
            w[i] = ramp[i];
        }
    }
    if end < total {
        for i in 0..ov {
            w[eff - ov + i] = 1.0 - ramp[i];
        }
    }
    w
}
