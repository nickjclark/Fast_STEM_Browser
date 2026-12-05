use super::*;

#[test]
fn a_measurement_table_holds_numbers_with_their_units() {
    let item = |tool: Tool, pts: Vec<[f64; 2]>, fft: bool| Item { tool, pts, colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() };
    let s = Scale::square(0.5, "nm");
    // A line 30 px across, 40 px up: 25 nm long at 0.5 nm a pixel, 53.13 degrees.
    let q = item(Tool::Distance, vec![[0.0, 40.0], [30.0, 0.0]], false).quantities(&s);
    assert_eq!((q[0].0, q[0].1, q[0].2.as_str()), ("length", 25.0, "nm"));
    assert_eq!((q[1].0, q[1].2.as_str()), ("direction", "degrees"));
    assert!((q[1].1 - 53.130102).abs() < 1e-5);
    // On the FFT: 0.125 cycles a pixel at 0.5 nm a pixel is 0.25 cycles a nm, a 4 nm spacing.
    let q = item(Tool::Distance, vec![[0.0, 0.0], [0.125, 0.0]], true).quantities(&s);
    assert_eq!(q.iter().map(|x| (x.0, x.1, x.2.as_str())).collect::<Vec<_>>()[..2], [("|g|", 0.25, "1/nm"), ("spacing", 4.0, "nm")]);
    // A rectangle not yet measured: its size.
    let q = item(Tool::Region(ShapeKind::Rect), vec![[0.0, 0.0], [10.0, 4.0]], false).quantities(&s);
    assert_eq!(q.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), [("width", 5.0), ("height", 2.0)]);
}

#[test]
fn a_known_length_gives_the_pixel_size() {
    // A spot of 0.1 cycles a pixel (10 px period) known to be 0.3135 nm apart: 0.03135 nm a pixel.
    assert!((pixel_size_from(0, Some(0.1), 0.3135).unwrap() - 0.03135).abs() < 1e-12);
    // A line of 200 px known to be 5 nm: 0.025.
    assert_eq!(pixel_size_from(1, Some(200.0), 5.0), Some(0.025));
    assert_eq!(pixel_size_from(2, None, 0.012), Some(0.012));
    // Nothing measured, or nonsense typed: nothing.
    assert_eq!(pixel_size_from(0, None, 0.3), None);
    assert_eq!(pixel_size_from(2, None, -1.0), None);
    assert_eq!(pixel_size_from(1, Some(0.0), 5.0), None);
}

#[test]
fn a_rule_for_images_alike_matches_their_folder_size_and_recorded_pixel_size() {
    let recorded = Some((0.0149, "nm".to_string()));
    assert!(same_recorded(&recorded, Some(0.01491), "nm"));
    assert!(!same_recorded(&recorded, Some(0.0152), "nm"));
    assert!(!same_recorded(&recorded, Some(0.0149), "µm"));
    assert!(same_recorded(&None, None, ""));
    assert!(!same_recorded(&None, Some(0.0149), "nm"));
}

#[test]
fn lengths_read_in_a_sensible_unit() {
    let nm = Scale::square(0.01, "nm");
    assert_eq!(length_text(0.284, &nm), "284.0 pm");
    assert_eq!(length_text(2.5, &nm), "2.500 nm");
    assert_eq!(length_text(1500.0, &nm), "1.500 µm");
    assert_eq!(length_text(12.34, &Scale::pixels()), "12.3 px");
}

#[test]
fn the_strongest_repeat_of_a_wave_is_its_period() {
    // 12.5 repeats of a wave over a 400-sample line of 4 nm, with a slope: period 0.32 nm.
    let n = 400;
    let position: Vec<f64> = (0..n).map(|i| 4.0 * i as f64 / (n - 1) as f64).collect();
    let value: Vec<f64> = position.iter().map(|x| 100.0 + 5.0 * x + 10.0 * (std::f64::consts::TAU * x / 0.32).cos()).collect();
    let prof = measure::Profile { position, value, lines_used: vec![1; n], length: 4.0, unit: "nm".into(), angle_deg: Some(0.0) };
    let (period, cycles) = measure::strongest_repeat(&prof).unwrap();
    assert!((period - 0.32).abs() < 0.004, "{period}");
    assert!((cycles - 12.5).abs() < 0.2, "{cycles}");
    // A flat line has none.
    let flat = measure::Profile { value: vec![3.0; n], ..prof.clone() };
    assert!(measure::strongest_repeat(&flat).is_none());
}


#[test]
fn a_span_on_the_plot_reads_its_length_and_change() {
    // A ramp of 10 per nm over 4 nm, sampled every 0.01 nm.
    let position: Vec<f64> = (0..=400).map(|i| i as f64 * 0.01).collect();
    let value: Vec<f64> = position.iter().map(|x| 10.0 * x).collect();
    let prof = measure::Profile { position, value, lines_used: vec![1; 401], length: 4.0, unit: "nm".into(), angle_deg: Some(0.0) };
    let len = |v: f64| length_text(v, &Scale::square(1.0, "nm"));
    // Either way round, 1 to 3 nm is 2 nm long and climbs by 20.
    assert_eq!(span_text(&prof, 3.0, 1.0, &len), "2.000 nm  ·  Δ 20.00");
    assert_eq!(span_text(&prof, 1.0, 3.0, &len), "2.000 nm  ·  Δ 20.00");
}

#[test]
fn values_follow_the_shape() {
    let s = Scale::square(0.1, "nm");
    let line = Item { tool: Tool::Distance, pts: vec![[0.0, 0.0], [30.0, 40.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
    // 50 px at 0.1 nm, going down the screen: 126.9 degrees from the horizontal, so 126.9 within 0 to 180.
    assert_eq!(line.value(&s), "5.000 nm  ·  126.9°");
    let angle = Item { tool: Tool::Angle, pts: vec![[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
    assert_eq!(angle.value(&s), "90.0°");
    let mut region = Item { tool: Tool::Region(ShapeKind::Rect), pts: vec![[1.0, 1.0], [3.0, 3.0]], colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
    let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let px = Pixels { data: std::sync::Arc::new(data), offset: 0, w: 4, h: 4, step: 1, nm_per_px: Some(0.1) };
    region.update(0, 7, &px, &s);
    // Pixels (1,1), (2,1), (1,2), (2,2): 5, 6, 9, 10.
    assert_eq!(region.value(&s), "mean 7.50  ·  sd 2.06");
    // Asked for off the window's thread, it comes the same, and isn't asked for again.
    let mut fresh = region.bare();
    let (mut asked, ctx) = (HashMap::new(), egui::Context::default());
    let at = (((1, Where { start: Start::Channel(0), size: (4, 4, None) }), ON_IMAGE), 0, 0);
    ask(&mut asked, at, &mut fresh, 7, &px, &s, &ctx);
    let t = std::time::Instant::now();
    while fresh.stale(0, 7) && t.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(2));
        ask(&mut asked, at, &mut fresh, 7, &px, &s, &ctx);
    }
    assert_eq!(fresh.value(&s), "mean 7.50  ·  sd 2.06");
    assert!(asked.is_empty());
}

#[test]
fn circle_and_polygon_regions_count_the_pixels_inside() {
    let s = Scale::pixels();
    // A 64 x 64 picture whose value is its column number.
    let data: Vec<f32> = (0..64 * 64).map(|i| (i % 64) as f32).collect();
    let px = Pixels { data: std::sync::Arc::new(data.clone()), offset: 0, w: 64, h: 64, step: 1, nm_per_px: None };
    let count = |it: &Item| match &it.result {
        Some((_, _, _, Ok(Worked::Stats(st)))) => (st.count, st.mean.unwrap()),
        _ => panic!("no statistics"),
    };
    let item = |tool, pts| Item { tool, pts, colour: None, width: 1, result: None, other: None, fft: false, spans: Vec::new() };
    let mut disc = item(Tool::Region(ShapeKind::Circle), vec![[32.0, 32.0], [52.0, 32.0]]);
    disc.update(0, 1, &px, &s);
    let (n, mean) = count(&disc);
    assert!((n as f64 / (std::f64::consts::PI * 400.0) - 1.0).abs() < 0.02, "{n}");
    // Symmetric about column 31.5 (pixel centres at 32), so the mean is the middle column.
    assert!((mean - 31.5).abs() < 0.6, "{mean}");
    // A triangle with legs of 40 px: about 800 pixels.
    let mut tri = item(Tool::Region(ShapeKind::Polygon), vec![[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]]);
    tri.update(0, 1, &px, &s);
    assert!((count(&tri).0 as f64 / 800.0 - 1.0).abs() < 0.05);
    // On a picture at half size (step 2), a circle counts a quarter of the pixels.
    let half: Vec<f32> = (0..32 * 32).map(|i| (i % 32) as f32).collect();
    let px2 = Pixels { data: std::sync::Arc::new(half), offset: 0, w: 32, h: 32, step: 2, nm_per_px: None };
    let mut small = item(Tool::Region(ShapeKind::Circle), vec![[32.0, 32.0], [52.0, 32.0]]);
    small.update(0, 2, &px2, &s);
    assert!((count(&small).0 as f64 * 4.0 / (std::f64::consts::PI * 400.0) - 1.0).abs() < 0.05);
    // Moving it changes what it counts, and the result follows.
    shapes::translate(&mut disc.pts, [-10.0, 0.0]);
    disc.update(0, 1, &px, &s);
    assert!((count(&disc).1 - 21.5).abs() < 0.6);
}


#[test]
fn on_the_fft_a_distance_reads_as_frequency_and_spacing() {
    // From 0 to (0.3, 0.4) cycles a pixel at 0.1 nm a pixel: |g| 5 /nm, a spacing of 0.2 nm.
    let line = Item { tool: Tool::Distance, pts: vec![[0.0, 0.0], [0.3, 0.4]], colour: None, width: 1, result: None, other: None, fft: true, spans: Vec::new() };
    assert_eq!(line.value(&Scale::square(0.1, "nm")), "|g| 5.000 /nm  ·  d 200.0 pm  ·  126.9°");
    // The pixel size set again: the same spot, read with it.
    assert_eq!(line.value(&Scale::square(0.2, "nm")), "|g| 2.500 /nm  ·  d 400.0 pm  ·  126.9°");
    let px = Item { pts: vec![[0.0, 0.0], [0.1, 0.0]], ..line.clone() };
    assert_eq!(px.value(&Scale::pixels()), "|g| 0.100 /px  ·  d 10.00 px  ·  0.0°");
}
