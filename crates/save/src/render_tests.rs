use super::*;

#[test]
fn round_lengths_are_one_two_or_five() {
    assert_eq!(round_length(10.0), 2.0);
    assert_eq!(round_length(5.0), 1.0);
    assert_eq!(round_length(29.0), 5.0);
    assert_eq!(round_length(0.0), 0.0);
    assert_eq!(round_length(f64::INFINITY), 0.0);
    assert!((round_length(0.34) - 0.05).abs() < 1e-12);
    // A field a hair under a round number's five times still gets that number.
    assert_eq!(round_length(10.0 * (1.0 - 1e-12)), 2.0);
}

#[test]
fn bar_labels_move_to_a_unit_that_suits_them() {
    assert_eq!(length_label(0.5, "nm"), "500 pm");
    assert_eq!(length_label(2000.0, "nm"), "2 µm");
    assert_eq!(length_label(20.0, "nm"), "20 nm");
    assert_eq!(length_label(5e-9, "m"), "5 nm");
    assert_eq!(length_label(0.5, "µm"), "500 nm");
    assert_eq!(length_label(5.0, "Å"), "5 Å");
    assert_eq!(length_label(0.2, "1/nm"), "0.2 1/nm");
}

#[test]
fn percentiles_become_limits_as_on_screen() {
    // -200 to 800.
    let values: Vec<f32> = (0..=1000).map(|i| i as f32 - 200.0).collect();
    let o = RenderOptions { contrast: Contrast::Percentile { low: 0.0, high: 100.0 }, ..Default::default() };
    let l = o.look(&values).unwrap();
    assert_eq!((l.lo, l.hi, l.mode), (-200.0, 800.0, Mode::Plain));
    // A log scale: log10 of them, as the screen takes it.
    let l = RenderOptions { mode: Mode::Log, ..o }.look(&values).unwrap();
    assert_eq!((l.lo, l.hi), Look::log_limits(-200.0, 800.0));
    // About zero: the larger size either side.
    let l = RenderOptions { mode: Mode::Diverging, ..o }.look(&values).unwrap();
    assert_eq!((l.lo, l.hi), (-800.0, 800.0));
    // Limits given are used as they are.
    let l = RenderOptions { contrast: Contrast::Range { min: 2.0, max: 3.0 }, mode: Mode::Log, gamma: 0.5, ..o }.look(&values).unwrap();
    assert_eq!((l.lo, l.hi, l.gamma), (2.0, 3.0, 0.5));
    assert!(RenderOptions { gamma: 0.0, ..o }.look(&values).is_err());
}

#[test]
fn a_picture_has_the_screen_s_colours() {
    let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.37 - 3.0).chain([f32::NAN]).collect();
    let s = Signal::image("t", 5, 13, &values);
    for (colormap, mode) in [(Colormap::INFERNO, Mode::Plain), (Colormap::INFERNO, Mode::Log), (Colormap::ICEBURN, Mode::Diverging)] {
        let o = RenderOptions { colormap, mode, gamma: 0.7, contrast: Contrast::Range { min: 0.5, max: 12.0 }, ..Default::default() };
        let im = render(&s, &o).unwrap();
        let look = Look { map: colormap, lo: 0.5, hi: 12.0, gamma: 0.7, mode };
        for (p, v) in im.rgba.chunks_exact(4).zip(&values) {
            let c = look.rgb(*v);
            assert_eq!(p, [c[0], c[1], c[2], 255], "{mode:?} at {v}");
        }
    }
}

/// Count the black and white pixels in a box.
fn black_white(im: &RgbaImage, x0: usize, y0: usize, x1: usize, y1: usize) -> (usize, usize) {
    let (mut b, mut w) = (0, 0);
    for y in y0..y1 {
        for x in x0..x1 {
            match &im.rgba[(y * im.width + x) * 4..][..3] {
                [0, 0, 0] => b += 1,
                [255, 255, 255] => w += 1,
                _ => {}
            }
        }
    }
    (b, w)
}

#[test]
fn the_scale_bar_is_black_and_its_label_stands_out() {
    let bar = ScaleBar::default();
    for (grey, label_black) in [(40u8, false), (220u8, true)] {
        let mut im = RgbaImage { width: 800, height: 600, rgba: vec![grey; 800 * 600 * 4] };
        draw_scale_bar(&mut im, 0.01, "nm", &bar).unwrap();
        let (margin, thick) = (600 / 32, 600 / 100);
        // The bar sits at the bottom left, black with a white edge.
        let bar_y = 600 - margin - thick;
        let (b, _) = black_white(&im, margin, bar_y, margin + 20, bar_y + thick);
        assert_eq!(b, 20 * thick, "grey {grey}: the bar is black");
        // The label, above the bar from its left end: text and its edge, in black and white.
        let px = text_px(800, 600);
        let top = bar_y - (px / 6.0).round() as usize - px.ceil() as usize;
        let (b, w) = black_white(&im, margin, top, margin + 60, top + px.ceil() as usize);
        assert!(b > 0 && w > 0, "grey {grey}: text and its edge");
        // Its colour is the one that stands out: black on a light picture.
        let plain = RgbaImage { width: 800, height: 600, rgba: vec![grey; 800 * 600 * 4] };
        assert_eq!(light_box(&plain, margin, top, 60, px as usize), label_black, "grey {grey}");
    }
}
