use super::*;

#[test]
fn the_first_detectors_sit_on_the_bright_disc() {
    // A 40 x 40 mean pattern with a bright disc of radius 5 at (25, 15).
    let det = [40, 40];
    let mean: Vec<f32> = (0..1600).map(|i| {
        let (x, y) = ((i % 40) as f64 + 0.5, (i / 40) as f64 + 0.5);
        if (x - 25.0).hypot(y - 15.0) < 5.0 { 100.0 } else { 1.0 }
    }).collect();
    let d = first_placed(&mean, det, 2);
    let DetShape::Ring { c, r0, r1 } = d[0].1 else { panic!() };
    // In full pattern pixels: twice the binned ones. The faint background pulls the centre of
    // mass a little toward the middle.
    assert!((c[0] - 50.0).abs() < 4.0 && (c[1] - 30.0).abs() < 4.0, "{c:?}");
    assert!(r0 == 0.0 && (r1 - 10.0).abs() < 1.0, "{r1}");
    assert!(matches!(d[1].1, DetShape::Ring { r0, .. } if r0 > r1));
    assert_eq!((d[0].0, d[1].0), (Preset::Bf, Preset::Haadf));
}

#[test]
fn presets_sit_on_the_bright_disc_in_mrad() {
    // A 256 x 256 mean pattern (binned 2 x 2 from 512 x 512) with a bright disc of radius 20
    // held pixels at (60, 70): 40 full pixels, so 25 mrad gives 0.625 mrad a full pixel.
    let det = [128, 128];
    let mean: Vec<f32> = (0..128 * 128).map(|i| {
        let (x, y) = ((i % 128) as f64 + 0.5, (i / 128) as f64 + 0.5);
        if (x - 30.0).hypot(y - 35.0) < 20.0 { 50.0 } else { 0.5 }
    }).collect();
    let (c, r) = bright_disc(&mean, det).unwrap();
    let (c, r) = ([c[0] * 2.0, c[1] * 2.0], r * 2.0);
    assert!((r - 40.0).abs() < 1.0, "{r}");
    let k = 25.0 / r;
    // Cut to 160 x 160 pixels, so that HAADF reaches past the far corner.
    let full = [160, 160];
    let ring = |p: Preset| match p.shape(c, r, full) {
        Some(DetShape::Ring { r0, r1, .. }) => (r0 * k, r1 * k),
        _ => panic!("{p:?}"),
    };
    let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 0.01 && (a.1 - b.1).abs() < 0.01;
    assert!(near(ring(Preset::Bf), (0.0, 25.0)), "{:?}", ring(Preset::Bf));
    assert!(near(ring(Preset::Abf), (12.5, 25.0)));
    assert!(near(ring(Preset::Adf), (30.0, 75.0)));
    // HAADF would reach 150 mrad: cut at the farthest corner, (160, 160) from about (60, 70).
    let far = (160.0 - c[0]).hypot(160.0 - c[1]) * k;
    assert!(far < 150.0);
    assert!(near(ring(Preset::Haadf), (75.0, far)), "{:?} {far}", ring(Preset::Haadf));
    assert_eq!(ring_text(30.0 / k, 75.0 / k, Some(k)), "30–75 mrad");
    assert_eq!(ring_text(0.0, 40.0, None), "0–40.0 px");
    // A disc so large that HAADF would start off the pattern isn't offered.
    assert!(Preset::Haadf.shape([128.0, 128.0], 100.0, full).is_none());
}

#[test]
fn detectors_collect_the_pixels_inside_and_leave_masked_ones_out() {
    let det = [10, 10];
    let rect = DetShape::Region(RegionKind::Rect, vec![[2.0, 3.0], [5.0, 5.0]]);
    // Pixel centres from 2.5 to 4.5 across, 3.5 and 4.5 down: 3 x 2.
    assert_eq!(rect.pixels(det, 1, None).pixels.len(), 6);
    let mut mask = vec![false; 100];
    mask[3 * 10 + 2] = true;
    assert_eq!(rect.pixels(det, 1, Some(&mask)).pixels.len(), 5);
    // Binned 2 x 2, the same rectangle covers fewer, larger pixels.
    let disc = DetShape::Ring { c: [10.0, 10.0], r0: 0.0, r1: 4.0 };
    assert_eq!(disc.pixels([10, 10], 2, None), Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0));
    // A triangle's pixels are those whose centres are inside it.
    let tri = DetShape::Region(RegionKind::Polygon, vec![[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]]);
    let n = tri.pixels(det, 1, None).pixels.len();
    assert!(n > 20 && n < 40, "{n}");
}
