use super::*;

#[test]
fn the_broadword_bit_select_finds_every_bit() {
    let mut v = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..20000 {
        v ^= v << 13;
        v ^= v >> 7;
        v ^= v << 17;
        // Sparse and dense words as well as even ones.
        for w in [v, v & (v >> 3) & (v >> 5), v | (v << 1) | (v << 2), u64::MAX, 1 << (v % 64)] {
            let mut x = w;
            for k in 0..w.count_ones() {
                assert_eq!(select_bit_broadword(w, k), x.trailing_zeros(), "{w:#x} bit {k}");
                x &= x - 1;
            }
        }
    }
}

#[test]
fn median_matches_sorting_each_window() {
    let (w, h) = (75, 70);
    // Many equal values, so ties are covered.
    let src: Vec<f32> = (0..w * h).map(|i| ((i * 7919 + i * i * 31) % 53) as f32).collect();
    for shape in [Shape::Square, Shape::Circle] {
        for r in [1, 2, 3, 6, 25] {
            let got = median_shaped(&src, w, h, r, shape, &Stop::never()).unwrap();
            let spans = half_widths(r, shape);
            for y in 0..h {
                for x in 0..w {
                    let mut v = Vec::new();
                    for (k, &s) in spans.iter().enumerate() {
                        let sy = reflect(y as isize + k as isize - r as isize, h);
                        for dx in -(s as isize)..=s as isize {
                            v.push(src[sy * w + reflect(x as isize + dx, w)]);
                        }
                    }
                    v.sort_by(f32::total_cmp);
                    assert_eq!(got[y * w + x], v[(v.len() - 1) / 2], "{shape:?} r {r} at ({x}, {y})");
                }
            }
        }
    }
}
