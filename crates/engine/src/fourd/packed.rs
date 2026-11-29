//! Frames packed in memory, so that a scan too large to hold as it is can still be held at full
//! size. Counting detectors give mostly 0s and small counts: 0.9 counts a pixel on average on
//! the MoS2 scan, 80 % of pixels 0. Each frame's pixels are split into bit planes (bit 0 of
//! every pixel, then bit 1, ...; the bytes of wider pixels first split as HDF5's shuffle does),
//! which leaves the top planes all zeros and the rest far more regular, then compressed with
//! zstd at its fastest level. The 17 GB MoS2 scan packs into about 2.3 GB this way, and every
//! core unpacks its own frames at a few GB a second.

use std::io;

/// Bytes `x` (a multiple of 8 long) as bit planes, into `out`: byte k of plane b holds bit b of
/// bytes 8k to 8k+7.
fn to_planes(x: &[u8], out: &mut [u8]) {
    let g = x.len() / 8;
    for (k, c) in x.as_chunks::<8>().0.iter().enumerate() {
        let t = transpose8(u64::from_le_bytes(*c));
        for b in 0..8 {
            out[b * g + k] = (t >> (8 * b)) as u8;
        }
    }
}

/// [`to_planes`] undone: with vector instructions 16 groups of 8 bytes at a time (NEON on ARM,
/// SSE2 on x86), the rest one group at a time.
fn from_planes(p: &[u8], out: &mut [u8]) {
    let g = p.len() / 8;
    let done = vector::from_planes(p, g, out);
    from_planes_scalar(p, g, done, out);
}

/// Groups `from..` of [`from_planes`], one at a time.
fn from_planes_scalar(p: &[u8], g: usize, from: usize, out: &mut [u8]) {
    let planes: [&[u8]; 8] = std::array::from_fn(|b| &p[b * g..(b + 1) * g]);
    for (k, c) in out.as_chunks_mut::<8>().0.iter_mut().enumerate().skip(from) {
        let mut x = 0u64;
        for (b, pl) in planes.iter().enumerate() {
            x |= (pl[k] as u64) << (8 * b);
        }
        *c = transpose8(x).to_le_bytes();
    }
}

/// The bit planes put back 16 groups at a time. Each group's 8 plane bytes are an 8 x 8 bit
/// matrix; 16 groups' planes side by side are 8 vectors, transposed by the same three swaps as
/// [`transpose8`] across the vectors, then interleaved byte by byte into place. How many groups
/// were done.
mod vector {
    #[cfg(target_arch = "aarch64")]
    pub(super) fn from_planes(p: &[u8], g: usize, out: &mut [u8]) -> usize {
        use std::arch::aarch64::*;
        let whole = g / 16 * 16;
        // SAFETY: NEON is always there on aarch64; every load reads 16 bytes of plane b from
        // k < whole <= g, inside p, and every store writes 128 bytes at 8k inside out.
        unsafe {
            for k in (0..whole).step_by(16) {
                let mut r: [uint8x16_t; 8] = std::array::from_fn(|b| vld1q_u8(p.as_ptr().add(b * g + k)));
                macro_rules! swap {
                    ($s:literal, $m:literal) => {
                        for a in 0..8 {
                            if a & $s == 0 {
                                let t = vandq_u8(veorq_u8(vshrq_n_u8::<$s>(r[a]), r[a + $s]), vdupq_n_u8($m));
                                r[a + $s] = veorq_u8(r[a + $s], t);
                                r[a] = veorq_u8(r[a], vshlq_n_u8::<$s>(t));
                            }
                        }
                    };
                }
                swap!(4, 0x0F);
                swap!(2, 0x33);
                swap!(1, 0x55);
                // r[i][j]: byte i of group k + j. Interleave so each group's 8 bytes lie together.
                let z = |a: uint8x16_t, b: uint8x16_t| (vzip1q_u8(a, b), vzip2q_u8(a, b));
                let (a0, a1) = z(r[0], r[1]);
                let (b0, b1) = z(r[2], r[3]);
                let (c0, c1) = z(r[4], r[5]);
                let (d0, d1) = z(r[6], r[7]);
                let z16 = |a: uint8x16_t, b: uint8x16_t| (vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))), vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))));
                let z32 = |a: uint8x16_t, b: uint8x16_t| (vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))), vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))));
                let o = out.as_mut_ptr().add(8 * k);
                for (h, (ab, cd)) in [(a0, b0, c0, d0), (a1, b1, c1, d1)].into_iter().map(|(a, b, c, d)| (z16(a, b), z16(c, d))).enumerate() {
                    let (e0, e1) = z32(ab.0, cd.0);
                    let (f0, f1) = z32(ab.1, cd.1);
                    for (q, v) in [e0, e1, f0, f1].into_iter().enumerate() {
                        vst1q_u8(o.add(64 * h + 16 * q), v);
                    }
                }
            }
        }
        whole
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn from_planes(p: &[u8], g: usize, out: &mut [u8]) -> usize {
        use std::arch::x86_64::*;
        let whole = g / 16 * 16;
        // SAFETY: SSE2 is always there on x86_64; loads and stores as for aarch64, unaligned.
        unsafe {
            for k in (0..whole).step_by(16) {
                let mut r: [__m128i; 8] = std::array::from_fn(|b| _mm_loadu_si128(p.as_ptr().add(b * g + k) as *const __m128i));
                // Shifts of 16-bit lanes: the mask keeps only bits from the byte's own lane.
                macro_rules! swap {
                    ($s:literal, $m:literal) => {
                        for a in 0..8 {
                            if a & $s == 0 {
                                let t = _mm_and_si128(_mm_xor_si128(_mm_srli_epi16::<$s>(r[a]), r[a + $s]), _mm_set1_epi8($m as i8));
                                r[a + $s] = _mm_xor_si128(r[a + $s], t);
                                r[a] = _mm_xor_si128(r[a], _mm_slli_epi16::<$s>(t));
                            }
                        }
                    };
                }
                swap!(4, 0x0F);
                swap!(2, 0x33);
                swap!(1, 0x55);
                let z = |a: __m128i, b: __m128i| (_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b));
                let z16 = |a: __m128i, b: __m128i| (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
                let z32 = |a: __m128i, b: __m128i| (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
                let (a0, a1) = z(r[0], r[1]);
                let (b0, b1) = z(r[2], r[3]);
                let (c0, c1) = z(r[4], r[5]);
                let (d0, d1) = z(r[6], r[7]);
                let o = out.as_mut_ptr().add(8 * k);
                for (h, (ab, cd)) in [(a0, b0, c0, d0), (a1, b1, c1, d1)].into_iter().map(|(a, b, c, d)| (z16(a, b), z16(c, d))).enumerate() {
                    let (e0, e1) = z32(ab.0, cd.0);
                    let (f0, f1) = z32(ab.1, cd.1);
                    for (q, v) in [e0, e1, f0, f1].into_iter().enumerate() {
                        _mm_storeu_si128(o.add(64 * h + 16 * q) as *mut __m128i, v);
                    }
                }
            }
        }
        whole
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub(super) fn from_planes(_: &[u8], _: usize, _: &mut [u8]) -> usize {
        0
    }
}

/// [`from_planes`] one group at a time, for the tests.
#[cfg(test)]
fn from_planes_plain(p: &[u8], out: &mut [u8]) {
    let g = p.len() / 8;
    let planes: [&[u8]; 8] = std::array::from_fn(|b| &p[b * g..(b + 1) * g]);
    for (k, c) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut x = 0u64;
        for (b, pl) in planes.iter().enumerate() {
            x |= (pl[k] as u64) << (8 * b);
        }
        *c = transpose8(x).to_le_bytes();
    }
}

/// An 8 x 8 bit matrix (byte i is row i, bit j column j) transposed: bit j of byte i goes to bit
/// i of byte j (Hacker's Delight, 7-3).
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// The work buffers and zstd's state for packing or unpacking frames, kept by each core.
pub struct Packer {
    z: zstd::bulk::Compressor<'static>,
    u: zstd::bulk::Decompressor<'static>,
    shuffled: Vec<u8>,
    planes: Vec<u8>,
    packed: Vec<u8>,
}

impl Packer {
    pub fn new() -> io::Result<Packer> {
        let mut z = zstd::bulk::Compressor::new(1)?;
        // Each frame's size is known: zstd needn't write it.
        z.include_contentsize(false)?;
        z.include_checksum(false)?;
        Ok(Packer { z, u: zstd::bulk::Decompressor::new()?, shuffled: Vec::new(), planes: Vec::new(), packed: Vec::new() })
    }

    /// One frame's bytes (`elem` bytes a pixel, little-endian), packed.
    pub fn pack(&mut self, raw: &[u8], elem: usize, planes: bool) -> io::Result<Box<[u8]>> {
        let n = raw.len();
        let src: &[u8] = if planes {
            // Bytes of wider pixels grouped, then each group's whole multiple of 8 as bit planes;
            // what is left over at the end of each group is kept as it is.
            self.shuffled.resize(n, 0);
            let per = n / elem;
            if elem > 1 {
                for k in 0..elem {
                    for i in 0..per {
                        self.shuffled[k * per + i] = raw[i * elem + k];
                    }
                }
            } else {
                self.shuffled.copy_from_slice(raw);
            }
            self.planes.resize(n, 0);
            let whole = per / 8 * 8;
            for k in 0..elem {
                let (s, o) = (&self.shuffled[k * per..(k + 1) * per], &mut self.planes[k * per..(k + 1) * per]);
                to_planes(&s[..whole], &mut o[..whole]);
                o[whole..].copy_from_slice(&s[whole..]);
            }
            &self.planes
        } else {
            raw
        };
        self.packed.clear();
        self.packed.reserve(zstd::zstd_safe::compress_bound(n));
        self.z.compress_to_buffer(src, &mut self.packed)?;
        Ok(self.packed.as_slice().into())
    }

    /// A frame packed by [`Packer::pack`] unpacked into `out`, `out.len()` bytes.
    pub fn unpack(&mut self, stored: &[u8], elem: usize, planes: bool, out: &mut [u8]) -> io::Result<()> {
        let n = out.len();
        if !planes {
            let got = self.u.decompress_to_buffer(stored, out)?;
            return if got == n { Ok(()) } else { Err(io::Error::other("a packed frame is the wrong size")) };
        }
        self.planes.resize(n, 0);
        let got = self.u.decompress_to_buffer(stored, &mut self.planes[..])?;
        if got != n {
            return Err(io::Error::other("a packed frame is the wrong size"));
        }
        let per = n / elem;
        let whole = per / 8 * 8;
        if elem == 1 {
            from_planes(&self.planes[..whole], &mut out[..whole]);
            out[whole..].copy_from_slice(&self.planes[whole..]);
            return Ok(());
        }
        self.shuffled.resize(n, 0);
        for k in 0..elem {
            let (p, s) = (&self.planes[k * per..(k + 1) * per], &mut self.shuffled[k * per..(k + 1) * per]);
            from_planes(&p[..whole], &mut s[..whole]);
            s[whole..].copy_from_slice(&p[whole..]);
        }
        for k in 0..elem {
            for i in 0..per {
                out[i * elem + k] = self.shuffled[k * per + i];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bit_transpose_moves_each_bit_where_it_should() {
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..1000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = transpose8(s);
            for i in 0..8 {
                for j in 0..8 {
                    assert_eq!((s >> (8 * i + j)) & 1, (t >> (8 * j + i)) & 1);
                }
            }
            assert_eq!(transpose8(t), s);
        }
    }

    #[test]
    fn the_vector_planes_match_the_plain_ones() {
        let mut s = 3u64;
        for n in [8usize, 120, 128, 136, 256, 1000, 265_224, 8 * 16 * 7 + 40] {
            let x: Vec<u8> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 37) as u8
                })
                .collect();
            let mut p = vec![0u8; n];
            to_planes(&x, &mut p);
            let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
            from_planes(&p, &mut a);
            from_planes_plain(&p, &mut b);
            assert_eq!(a, b, "{n}");
            assert_eq!(a, x, "{n}");
        }
    }

    #[test]
    fn frames_come_back_as_they_went_in() {
        let mut p = Packer::new().unwrap();
        let mut s = 7u64;
        for (elem, n) in [(1usize, 515 * 515), (2, 256 * 256 * 2), (2, 13 * 2), (4, 37 * 4), (1, 5), (1, 0)] {
            let raw: Vec<u8> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    // Mostly small counts, now and then anything.
                    if s >> 60 == 0 { (s >> 40) as u8 } else { ((s >> 33) % 3) as u8 }
                })
                .collect();
            for planes in [true, false] {
                let packed = p.pack(&raw, elem, planes).unwrap();
                let mut back = vec![0u8; n];
                p.unpack(&packed, elem, planes, &mut back).unwrap();
                assert_eq!(back, raw, "{elem} {n} {planes}");
            }
        }
    }
}
