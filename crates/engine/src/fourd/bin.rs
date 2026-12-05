//! Binning patterns into the held pixel types (`Cell`): how a bin's pixels are summed, from bytes or floats.

/// A held pixel's type.
pub(super) trait Cell: Copy + Default + Send + Sync + 'static {
    fn of(v: f32) -> Self;
    fn f(self) -> f32;
    /// `v` to the nearest value of this type (whole numbers rounded, not cut).
    fn near(v: f32) -> Self {
        Self::of(v)
    }
    /// The sum of a run of values: one after another as f32, or exactly for whole numbers (as
    /// integers, which the processor adds several at a time). Half a 3 GB scan's patterns at full
    /// size: 0.55-0.76 s before, 0.52-0.63 s after, much of it within the runs' spread: reading
    /// half the held data is the memory's speed.
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| v.f()).sum::<f32>() as f64
    }
}
impl Cell for u8 {
    fn of(v: f32) -> Self {
        v as u8
    }
    fn near(v: f32) -> Self {
        v.round() as u8
    }
    fn f(self) -> f32 {
        self as f32
    }
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| *v as u64).sum::<u64>() as f64
    }
}
impl Cell for u16 {
    fn of(v: f32) -> Self {
        v as u16
    }
    fn near(v: f32) -> Self {
        v.round() as u16
    }
    fn f(self) -> f32 {
        self as f32
    }
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| *v as u64).sum::<u64>() as f64
    }
}
impl Cell for f32 {
    fn of(v: f32) -> Self {
        v
    }
    fn f(self) -> f32 {
        self
    }
}

/// An 8-bit frame `w` wide binned `bin` x `bin` into `dst`, `dh` x `dw`, with integer sums.
pub(super) fn bin_bytes_into<T: Cell>(f: &[u8], w: usize, bin: usize, dh: usize, dw: usize, dst: &mut [T]) {
    if bin == 1 {
        for (d, v) in dst.iter_mut().zip(f) {
            *d = T::of(*v as f32);
        }
        return;
    }
    match bin {
        2 => return bin_bytes_fixed::<T, 2>(f, w, dh, dw, dst),
        4 => return bin_bytes_fixed::<T, 4>(f, w, dh, dw, dst),
        8 => return bin_bytes_fixed::<T, 8>(f, w, dh, dw, dst),
        16 => return bin_bytes_fixed::<T, 16>(f, w, dh, dw, dst),
        _ => {}
    }
    let mut row = vec![0u32; dw];
    for oy in 0..dh {
        row.fill(0);
        for y in oy * bin..(oy + 1) * bin {
            for (x, v) in f[y * w..y * w + dw * bin].iter().enumerate() {
                row[x / bin] += *v as u32;
            }
        }
        for (d, v) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(&row) {
            *d = T::of(*v as f32);
        }
    }
}

/// `bin_bytes_into` for a bin size known when compiled: the rows added as 16-bit integers (at
/// most 255 x 16 x 16 = 65,280), then `B` at a time across. Dividing by a bin size known only
/// when running managed 0.75 GB a second on a core, this 12.
pub(super) fn bin_bytes_fixed<T: Cell, const B: usize>(f: &[u8], w: usize, dh: usize, dw: usize, dst: &mut [T]) {
    let mut col = vec![0u16; dw * B];
    for oy in 0..dh {
        col.fill(0);
        for y in oy * B..(oy + 1) * B {
            for (c, v) in col.iter_mut().zip(&f[y * w..y * w + dw * B]) {
                *c += *v as u16;
            }
        }
        for (d, c) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(col.chunks_exact(B)) {
            *d = T::of(c.iter().sum::<u16>() as f32);
        }
    }
}

/// A frame `w` wide binned `bin` x `bin` into `dst`, `dh` x `dw`.
pub(super) fn bin_into<T: Cell>(f: &[f32], w: usize, bin: usize, dh: usize, dw: usize, dst: &mut [T]) {
    if bin == 1 {
        for (d, v) in dst.iter_mut().zip(f) {
            *d = T::of(*v);
        }
        return;
    }
    let mut row = vec![0f32; dw];
    for oy in 0..dh {
        row.fill(0.0);
        for y in oy * bin..(oy + 1) * bin {
            for (x, v) in f[y * w..y * w + dw * bin].iter().enumerate() {
                row[x / bin] += v;
            }
        }
        for (d, v) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(&row) {
            *d = T::of(*v);
        }
    }
}
