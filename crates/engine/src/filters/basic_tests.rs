use super::super::NoChannels;
use super::*;

fn noise(seed: u32) -> Plane {
    let mut x = seed.wrapping_mul(2654435761) | 1;
    let d = (0..128 * 128)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 16) as f32
        })
        .collect();
    Plane::new(128, 128, d)
}

/// A lattice whose lines are moved and brightened by known, irregular amounts.
fn jittered() -> Plane {
    let (w, h) = (160usize, 160usize);
    let mut x = 77u32;
    let mut rand = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let jitter: Vec<(f32, f32)> = (0..h).map(|_| (2.0 * rand(), 8.0 * rand())).collect();
    let tau = std::f32::consts::TAU;
    let d = (0..h).flat_map(|y| {
        let (s, b) = jitter[y];
        (0..w).map(move |i| 100.0 + b + 30.0 * ((i as f32 - s) * tau / 14.0).cos() + 12.0 * (y as f32 * tau / 23.0).cos())
    });
    Plane::new(w, h, d.collect())
}

fn scan_cx<'a>(info: &'a ImageInfo, step: f64, stop: &'a Stop, progress: &'a AtomicU32, note: &'a Mutex<Option<String>>) -> Cx<'a> {
    Cx { info, step, stop, channels: &NoChannels, progress, note, slow: None, second: None }
}

/// The defaults with Shift on (it is off by default).
fn shift_on(f: &ScanLines, info: &ImageInfo) -> Params {
    let mut v: Params = f.params(info).into_iter().map(|d| d.default).collect();
    v[2] = Value::Choice(1);
    v
}

#[test]
fn the_lines_window_shows_what_the_filter_measured() {
    let f = ScanLines::default();
    let info = ImageInfo { w: 160, h: 160, scale: Some(0.02), unit: "nm".into(), ..Default::default() };
    let p = jittered();
    let v = shift_on(&f, &info);
    let (columns, o) = ScanLines::options(&v);
    let want = scanline::correct(&p.data, p.w, p.h, columns, o, &Stop::never()).unwrap();
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
    let d = f.tool_data(&p, &v, &info, &stop).unwrap();
    assert_eq!(d.charts.len(), 2);
    let (shift, bright) = (&d.charts[0].series[0].points, &d.charts[1].series[0].points);
    assert_eq!((shift.len(), bright.len()), (160, 160));
    for y in 0..160 {
        // 20 pm per pixel.
        assert!((shift[y][1] - want.shifts[y] * 20.0).abs() < 1e-3);
        assert_eq!(bright[y][1], want.offsets[y]);
    }
    assert!(want.shifts.iter().any(|v| v.abs() > 0.05), "the test image should have shifts");
    assert!(d.charts[0].y_label.contains("pm"));
    let t = d.table.unwrap();
    assert_eq!((t.rows[0][0].as_str(), t.rows[1][0].as_str()), ("Shift", "Brightness"));
}

#[test]
fn a_strength_move_uses_the_kept_shifts_and_matches_a_fresh_correction() {
    let f = ScanLines::default();
    let info = ImageInfo { w: 160, h: 160, ..Default::default() };
    let p = jittered();
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    for columns in [0, 1] {
        let mut v = shift_on(&f, &info);
        v[0] = Value::Choice(columns);
        f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
        for strength in [0.5, 0.2] {
            v[3] = Value::Num(strength);
            let got = f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
            let (c, o) = ScanLines::options(&v);
            assert_eq!(got, scanline::correct(&p.data, p.w, p.h, c, o, &stop).unwrap().image);
        }
    }
    assert_eq!(f.shifts.len(), 2);
}

#[test]
fn the_noise_window_shows_the_level_each_filter_takes_off() {
    let info = ImageInfo { w: 128, h: 128, scale: Some(0.05), unit: "nm".into(), ..Default::default() };
    let p = noise(21);
    let stop = Stop::never();
    let level = |d: &ToolData, s: usize, i: usize| d.charts[0].series[s].points[i][1];
    let wiener = FourierNoise::default().tool_data(&p, &vec![Value::Num(2.0), Value::Choice(0)], &info, &stop).unwrap();
    assert_eq!(wiener.charts[0].series.len(), 3);
    assert!((level(&wiener, 2, 10) - level(&wiener, 1, 10) - 2f32.log10()).abs() < 1e-4);
    let absf = FourierNoise::default().tool_data(&p, &vec![Value::Num(2.0), Value::Choice(1)], &info, &stop).unwrap();
    assert!((level(&absf, 2, 10) - level(&absf, 1, 10) - std::f32::consts::PI.log10()).abs() < 1e-4);
    // At strength 1 the Wiener level is the noise level: one line, named as both.
    let one = FourierNoise::default().tool_data(&p, &vec![Value::Num(1.0), Value::Choice(0)], &info, &stop).unwrap();
    assert_eq!(one.charts[0].series.len(), 2);
    assert_eq!(one.charts[0].series[1].name, "Measured noise, taken off");
    // At no strength nothing is taken off.
    assert_eq!(FourierNoise::default().tool_data(&p, &vec![Value::Num(0.0), Value::Choice(0)], &info, &stop).unwrap().charts[0].series.len(), 2);
    // The highest frequency is one cycle per two pixels, here 10 per nm.
    let last = *wiener.charts[0].series[0].points.last().unwrap();
    assert!((last[0] - 10.0).abs() < 1e-3);
    assert!(wiener.charts[0].x_label.contains("1/nm"));
}

#[test]
fn the_fft_mask_is_what_the_filter_does() {
    let f = FftFilter::default();
    let (w, h) = (256usize, 256usize);
    let info = ImageInfo { w, h, ..Default::default() };
    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
    for (mode, shape) in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[0] = Value::Choice(mode);
        v[1] = Value::Choice(shape);
        v[2] = Value::Num(6.0);
        v[3] = Value::Num(40.0);
        let empty = Plane::new(w, h, vec![0.0; w * h]);
        let d = f.tool_data(&empty, &v, &info, &stop).unwrap();
        let mask = d.fft_mask.unwrap();
        assert_eq!(mask.rings.len(), if mode == 2 { 2 } else { 1 });
        // A wave that fits the filter's mirrored edges exactly: only its height changes.
        for k in [6usize, 20, 45, 90] {
            let freq = k as f64 / (2.0 * w as f64);
            let wave: Vec<f32> = (0..h).flat_map(|_| (0..w).map(move |x| (std::f64::consts::PI * k as f64 * (x as f64 + 0.5) / w as f64).cos() as f32)).collect();
            let out = f.apply(&Plane::new(w, h, wave.clone()), &v, &Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None }).unwrap();
            let top: f64 = wave.iter().zip(&out).map(|(a, b)| (*a * *b) as f64).sum();
            let bottom: f64 = wave.iter().map(|a| (*a * *a) as f64).sum();
            let measured = top / bottom;
            assert!((measured - (mask.gain)(freq)).abs() < 0.01, "mode {mode} shape {shape} at {freq}: filter {measured}, mask {}", (mask.gain)(freq));
        }
    }
}
