//! Median filters: 3 x 3, and any radius and shape by tiles of ranked values.

use super::*;

/// For each row of a window of radius `r`, how far it reaches each side.
pub(super) fn half_widths(r: usize, shape: Shape) -> Vec<usize> {
    (-(r as isize)..=r as isize)
        .map(|dy| match shape {
            Shape::Circle => (((r * r) as f64 - (dy * dy) as f64).sqrt() + 1e-9) as usize,
            _ => r,
        })
        .collect()
}

#[inline(always)]
pub(super) fn med3(a: f32, b: f32, c: f32) -> f32 {
    hi(lo(a, b), lo(hi(a, b), c))
}

pub(super) fn median3(src: &[f32], w: usize, h: usize, stop: &Stop) -> Res<Vec<f32>> {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2]),
        |(a, b, c, l, m, u), (y, o)| {
            stop.check()?;
            let up = reflect(y as isize - 1, h);
            let dn = reflect(y as isize + 1, h);
            pad_row(&src[up * w..(up + 1) * w], a, 1);
            pad_row(&src[y * w..(y + 1) * w], b, 1);
            pad_row(&src[dn * w..(dn + 1) * w], c, 1);
            median3_row(a, b, c, l, m, u, o);
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

/// The `k`-th (from 0) set bit of `v`.
#[inline(always)]
pub(super) fn select_bit<const BMI: bool>(v: u64, k: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if BMI {
        return unsafe { std::arch::x86_64::_pdep_u64(1u64 << k, v) }.trailing_zeros();
    }
    select_bit_broadword(v, k)
}

/// The `k`-th set bit of `v` without BMI2 (Apple silicon, ARM Linux, older x86): each byte's
/// count of set bits by arithmetic, the byte holding the bit found in one step, then a table
/// for the bit within that byte. Clearing bits one at a time took up to 63 steps, each waiting
/// on the last.
#[inline(always)]
pub(super) fn select_bit_broadword(v: u64, k: u32) -> u32 {
    const L8: u64 = 0x0101_0101_0101_0101;
    const H8: u64 = 0x8080_8080_8080_8080;
    let mut s = v - ((v >> 1) & 0x5555_5555_5555_5555);
    s = (s & 0x3333_3333_3333_3333) + ((s >> 2) & 0x3333_3333_3333_3333);
    s = (s + (s >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    // Byte i: the set bits in bytes 0 to i (at most 64, so the top bit of each byte is free).
    let upto = s.wrapping_mul(L8);
    // The top bit of byte i is set where more than k bits are in bytes 0 to i.
    let more = ((upto | H8) - (k as u64 + 1) * L8) & H8;
    let byte = more.trailing_zeros() >> 3;
    let before = ((upto << 8) >> (8 * byte)) as u32 & 0xFF;
    8 * byte + SELECT_IN_BYTE[(((v >> (8 * byte)) & 0xFF) as usize) * 8 + (k - before) as usize] as u32
}

/// A value as an integer in `total_cmp`'s order (negative numbers flipped, positive ones' sign
/// set), and back.
#[inline(always)]
pub(super) fn order_key(v: f32) -> u32 {
    let b = v.to_bits();
    b ^ (((b as i32 >> 31) as u32) | 0x8000_0000)
}

#[inline(always)]
pub(super) fn from_order_key(k: u32) -> f32 {
    f32::from_bits(if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k })
}

/// `(key << 32 | place)` values sorted by their key: a radix sort, 11 bits at a time, a pass left
/// out where every key has the same digit.
pub(super) fn radix_by_key(a: &mut Vec<u64>, tmp: &mut Vec<u64>) {
    let n = a.len();
    if n < 2 {
        return;
    }
    tmp.resize(n, 0);
    let mut hist = [[0u32; 2048]; 3];
    for &v in a.iter() {
        let k = (v >> 32) as u32;
        hist[0][(k & 2047) as usize] += 1;
        hist[1][((k >> 11) & 2047) as usize] += 1;
        hist[2][(k >> 22) as usize] += 1;
    }
    for (p, h) in hist.iter_mut().enumerate() {
        let shift = 32 + 11 * p as u32;
        if h[(a[0] >> shift) as usize & 2047] as usize == n {
            continue;
        }
        let mut sum = 0u32;
        for c in h.iter_mut() {
            (*c, sum) = (sum, sum + *c);
        }
        for &v in a.iter() {
            let d = (v >> shift) as usize & 2047;
            tmp[h[d] as usize] = v;
            h[d] += 1;
        }
        std::mem::swap(a, tmp);
    }
}

/// A rank leaving the window (`a`) and one entering (`b`); `below` counts the window's ranks in
/// the words before `wp`.
#[inline(always)]
pub(super) fn swap_ranks(bits: &mut [u64], a: usize, b: usize, wp: usize, below: &mut usize) {
    bits[a >> 6] ^= 1 << (a & 63);
    *below -= ((a >> 6) < wp) as usize;
    bits[b >> 6] ^= 1 << (b & 63);
    *below += ((b >> 6) < wp) as usize;
}

/// The window's `target`-th rank's value, moving `wp` to the word that holds it.
#[inline(always)]
pub(super) fn middle<const BMI: bool>(bits: &[u64], vals: &[f32], wp: &mut usize, below: &mut usize, target: usize) -> f32 {
    loop {
        if *below > target {
            *wp -= 1;
            *below -= bits[*wp].count_ones() as usize;
        } else {
            let c = bits[*wp].count_ones() as usize;
            if *below + c <= target {
                *below += c;
                *wp += 1;
            } else {
                break;
            }
        }
    }
    vals[*wp * 64 + select_bit::<BMI>(bits[*wp], (target - *below) as u32) as usize]
}

/// Exact median of one tile. The tile and its surroundings are ranked once (a radix sort of
/// `keys`, each pixel's `order_key`), so the window is a bit set of ranks: moving it a pixel flips
/// 2 x (2r + 1) bits, whatever the data type. The window goes along a row, down one, and back
/// along the next, never built again. `out` starts at row `y0` of the image and has rows of `w`.
/// Against sorting each tile by value, building the window afresh for each row and keeping counts
/// per word: radius 5 at 4096 px, 105 to 54 ms; radius 25, 356 to 133 ms (M4 Pro, 14 threads).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn median_tile_impl<const BMI: bool>(keys: &[u32], w: usize, h: usize, r: usize, spans: &[usize], x0: usize, x1: usize, y0: usize, y1: usize, out: &mut [f32], t: &mut MedianTile) {
    let (tw, th) = (x1 - x0, y1 - y0);
    let (rw, rh) = (tw + 2 * r, th + 2 * r);
    let n = rw * rh;
    t.cols.clear();
    t.cols.extend((0..rw).map(|i| reflect(x0 as isize + i as isize - r as isize, w)));
    t.keys.clear();
    let inside = x0 >= r && x0 + rw - r <= w;
    for j in 0..rh {
        let sy = reflect(y0 as isize + j as isize - r as isize, h);
        let row = &keys[sy * w..(sy + 1) * w];
        let base = (j * rw) as u64;
        if inside {
            t.keys.extend(row[x0 - r..x0 - r + rw].iter().enumerate().map(|(i, &k)| ((k as u64) << 32) | (base + i as u64)));
        } else {
            t.keys.extend(t.cols.iter().enumerate().map(|(i, &c)| ((row[c] as u64) << 32) | (base + i as u64)));
        }
    }
    radix_by_key(&mut t.keys, &mut t.tmp);
    t.vals.clear();
    t.vals.extend(t.keys.iter().map(|p| from_order_key((p >> 32) as u32)));
    t.ranks.resize(n, 0);
    for (rank, p) in t.keys.iter().enumerate() {
        t.ranks[(*p as u32) as usize] = rank as u16;
    }
    let nw = n.div_ceil(64);
    t.bits.clear();
    t.bits.resize(nw, 0);
    let target = (spans.iter().map(|s| 2 * s + 1).sum::<usize>() - 1) / 2;
    let (ranks, vals, bits) = (&t.ranks, &t.vals, &mut t.bits);
    // The window at the tile's first pixel.
    for (k, &s) in spans.iter().enumerate() {
        for &q in &ranks[k * rw + r - s..k * rw + r + s + 1] {
            bits[q as usize >> 6] |= 1 << (q & 63);
        }
    }
    let (mut wp, mut below) = (0usize, 0usize);
    let nk = spans.len();
    for oy in 0..th {
        let right = oy % 2 == 0;
        let start = if right { 0 } else { tw - 1 };
        if oy > 0 {
            // Down a row at `start`: each column of the window (as tall as its row is wide; the
            // shapes are symmetric) loses its top and gains a new bottom.
            for (c, &s) in spans.iter().enumerate() {
                let x = start + c;
                swap_ranks(bits, ranks[(oy - 1 + r - s) * rw + x] as usize, ranks[(oy + r + s) * rw + x] as usize, wp, &mut below);
            }
        }
        let row = oy * w + x0;
        out[row + start] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
        // Each window row's left and right ends with the window at the row's first pixel.
        t.edges.clear();
        t.edges.extend(spans.iter().enumerate().map(|(k, &s)| (oy + k) * rw + r - s));
        t.edges.extend(spans.iter().enumerate().map(|(k, &s)| (oy + k) * rw + r + s));
        let (left, rgt) = t.edges.split_at(nk);
        if right {
            for ox in 1..tw {
                for k in 0..nk {
                    swap_ranks(bits, ranks[left[k] + ox - 1] as usize, ranks[rgt[k] + ox] as usize, wp, &mut below);
                }
                out[row + ox] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
            }
        } else {
            for ox in (0..tw - 1).rev() {
                for k in 0..nk {
                    swap_ranks(bits, ranks[rgt[k] + ox + 1] as usize, ranks[left[k] + ox] as usize, wp, &mut below);
                }
                out[row + ox] = middle::<BMI>(bits, vals, &mut wp, &mut below, target);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn median_tile_bmi(keys: &[u32], w: usize, h: usize, r: usize, spans: &[usize], x0: usize, x1: usize, y0: usize, y1: usize, out: &mut [f32], t: &mut MedianTile) {
    median_tile_impl::<true>(keys, w, h, r, spans, x0, x1, y0, y1, out, t)
}

/// BMI2 is there and its bit deposit is quick: on AMD before Zen 3 it takes up to a few hundred
/// cycles, against a few for `select_bit_broadword`. On a Ryzen 9 9950X it was 5 to 10 % faster
/// than that (4096 px, radius 5 circle: 43-50 against 55-57 ms).
#[cfg(target_arch = "x86_64")]
pub(super) fn quick_pdep() -> bool {
    static QUICK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *QUICK.get_or_init(|| {
        if !(std::arch::is_x86_feature_detected!("bmi2") && std::arch::is_x86_feature_detected!("popcnt")) {
            return false;
        }
        let (v, f) = (std::arch::x86_64::__cpuid(0), std::arch::x86_64::__cpuid(1));
        let amd = (v.ebx, v.edx, v.ecx) == (0x6874_7541, 0x6974_6E65, 0x444D_4163); // "AuthenticAMD"
        let family = ((f.eax >> 8) & 0xF) + if (f.eax >> 8) & 0xF == 0xF { (f.eax >> 20) & 0xFF } else { 0 };
        !amd || family >= 0x19
    })
}

/// Same result as `scipy.ndimage.median_filter(img, size=2*r+1, mode="reflect")`.
pub fn median(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Vec<f32>> {
    median_shaped(src, w, h, r, Shape::Square, stop)
}

/// Median over a square or circular window (same as scipy's `median_filter` with that footprint).
pub fn median_shaped(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, stop: &Stop) -> Res<Vec<f32>> {
    match (r, shape) {
        (0, _) => return Ok(src.to_vec()),
        (1, Shape::Square) => return median3(src, w, h, stop),
        _ => {}
    }
    let spans = half_widths(r, shape);
    let spans = &spans;
    const TILE: usize = 64;
    #[cfg(target_arch = "x86_64")]
    let bmi = quick_pdep();
    // Every pixel's value as an integer in total_cmp's order, once, for the tiles' radix sorts.
    let keys: Vec<u32> = src.par_iter().map(|v| order_key(*v)).collect();
    let keys = &keys;
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(TILE * w).enumerate().try_for_each_init(MedianTile::default, |t, (b, chunk)| {
        let y0 = b * TILE;
        let y1 = (y0 + TILE).min(h);
        let mut x0 = 0;
        while x0 < w {
            stop.check()?;
            let x1 = (x0 + TILE).min(w);
            #[cfg(target_arch = "x86_64")]
            if bmi {
                unsafe { median_tile_bmi(keys, w, h, r, spans, x0, x1, y0, y1, chunk, t) };
                x0 = x1;
                continue;
            }
            median_tile_impl::<false>(keys, w, h, r, spans, x0, x1, y0, y1, chunk, t);
            x0 = x1;
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

/// Same value as `numpy.median`, without sorting everything: count into bins in parallel, then
/// sort only the bins holding the middle.
pub fn np_median(v: &[f32]) -> f32 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let (r0, r1) = ((n - 1) / 2, n / 2);
    if n < 1 << 16 {
        let mut s = v.to_vec();
        s.sort_unstable_by(f32::total_cmp);
        return ((s[r0] as f64 + s[r1] as f64) / 2.0) as f32;
    }
    let (mn, mx) = v
        .par_chunks(1 << 14)
        .map(|c| c.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (lo(a, x), hi(b, x))))
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |p, q| (lo(p.0, q.0), hi(p.1, q.1)));
    if !(mx > mn) {
        return mn;
    }
    const BINS: usize = 1 << 14;
    let f = (BINS as f64 - 1.0) / (mx as f64 - mn as f64);
    let bin = |x: f32| (((x as f64 - mn as f64) * f) as usize).min(BINS - 1);
    let counts = v
        .par_chunks(1 << 16)
        .fold(
            || vec![0u32; BINS],
            |mut c, s| {
                for &x in s {
                    c[bin(x)] += 1;
                }
                c
            },
        )
        .reduce(
            || vec![0u32; BINS],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    let (mut seen, mut b0, mut before0, mut b1) = (0usize, 0, 0, 0);
    let mut got0 = false;
    for (i, &c) in counts.iter().enumerate() {
        let c = c as usize;
        if !got0 && seen + c > r0 {
            (b0, before0, got0) = (i, seen, true);
        }
        if seen + c > r1 {
            b1 = i;
            break;
        }
        seen += c;
    }
    let mut mid: Vec<f32> = v.par_iter().copied().filter(|&x| (b0..=b1).contains(&bin(x))).collect();
    mid.par_sort_unstable_by(f32::total_cmp);
    ((mid[r0 - before0] as f64 + mid[r1 - before0] as f64) / 2.0) as f32
}
