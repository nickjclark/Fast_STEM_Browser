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

/// [`to_planes`] undone.
fn from_planes(p: &[u8], out: &mut [u8]) {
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
