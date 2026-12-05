use super::*;
use fsb_engine::Colormap;
use fsb_engine::filters::Stop;
use fsb_engine::filters::fft_view::{Padding, Pixels, Request, Window, compute};
use crate::tools::measure_ui::Tool;
use crate::tools::overlays::scene::{self, LabelBox, Pic};
use crate::tools::overlays::shapes::ShapeKind;

fn wave_fft(nm: Option<f64>, f: [f64; 2]) -> Arc<FftImage> {
    let n = 256;
    let tau = std::f64::consts::TAU;
    let data: Vec<f32> = (0..n * n).map(|i| {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        (10.0 + (tau * (f[0] * x + f[1] * y)).cos()) as f32
    }).collect();
    let pixels = Pixels { data: Arc::new(data), offset: 0, w: n, h: n, step: 1, nm_per_px: nm };
    Arc::new(compute(&Request { pixels, area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap())
}

fn grey(lo: f32, hi: f32) -> Look {
    Look::plain(Colormap::GREY, lo, hi)
}

#[test]
fn a_spot_is_drawn_where_its_frequency_says() {
    let nm = 0.02;
    let f = [0.125, -0.0625];
    let m = wave_fft(Some(nm), f);
    let unit = unit_of(&m);
    let view = FftView { span: 0.3 * unit, centre: [0.01 * unit, -0.02 * unit] };
    let pane = [500.0, 400.0];
    let (w, h) = sized(pane[0] as f64 / pane[1] as f64, 1000);
    assert_eq!((w, h), (1000, 800));
    let (at, per_out, corner) = fft_placing(&m, &view, pane, w);
    // Picture and marks agree: the brightest pixel away from the centre is the spot.
    let c = Look::plain(Colormap::GREY, m.levels.min, m.levels.max);
    let im = paint(&m.picture.data, m.picture.meta.w, m.picture.meta.h, &at, true, &c, w, h);
    let want = spot_on_output([f[0] * unit, f[1] * unit], corner, per_out);
    let mirror = spot_on_output([-f[0] * unit, -f[1] * unit], corner, per_out);
    let centre = spot_on_output([0.0, 0.0], corner, per_out);
    let (mut best, mut at_best) = (0u8, [0.0, 0.0]);
    for y in 0..h {
        for x in 0..w {
            let q = [x as f64 + 0.5, y as f64 + 0.5];
            if (q[0] - centre[0]).hypot(q[1] - centre[1]) < 40.0 || (q[0] - mirror[0]).hypot(q[1] - mirror[1]) < 40.0 {
                continue;
            }
            let v = im.rgba[(y * w + x) * 4];
            if v > best {
                (best, at_best) = (v, q);
            }
        }
    }
    assert!(best > 100, "{best}");
    let miss = (at_best[0] - want[0]).hypot(at_best[1] - want[1]);
    assert!(miss < 3.0, "the spot is {miss} output pixels from where its frequency says");
}

#[test]
fn the_fft_scale_bar_is_calibrated() {
    let m = wave_fft(Some(0.05), [0.1, 0.0]);
    let unit = unit_of(&m);
    let view = FftView { span: 0.2 * unit, centre: [0.0, 0.0] };
    let pane = [600.0, 300.0];
    let (w, _) = sized(2.0, 1200);
    let (_, per_out, corner) = fft_placing(&m, &view, pane, w);
    // The pane's shorter side is 300 points, so its half reaches the span.
    assert!((per_out * 150.0 * (w as f64 / 600.0) - view.span).abs() < 1e-9);
    assert!((corner[0] + per_out * 600.0).abs() < 1e-3 && (corner[1] + per_out * 300.0).abs() < 1e-3);
    let (len, px, label) = reciprocal_bar(per_out, w, true);
    assert!((px * per_out - len).abs() < 1e-9, "the bar is the length it says");
    assert!(px <= w as f64 / 5.0 + 1e-6);
    assert_eq!(label, format!("{} 1/nm", tidy(len)));
    let (_, _, plain) = reciprocal_bar(0.001, 1000, false);
    assert_eq!(plain, "0.2 1/px");
}

#[test]
fn the_log_polar_picture_is_placed_by_angle_and_log_g() {
    let m = wave_fft(Some(0.05), [0.1, -0.05]);
    let worker = fsb_engine::filters::fft_view::FftWorker::new(Some(1), Box::new(|| {}));
    worker.want_polar(vec![m.clone()]);
    let t = std::time::Instant::now();
    while m.polar().is_none() && t.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let polar = m.polar().expect("log-polar form");
    let unit = unit_of(&m);
    let top = (polar.r_max * unit).ln();
    let bottom = (polar.r_min * unit).ln();
    let whole = PolarView { a: [0.0, 180.0], y: [bottom, top] };
    let p = polar_placing(&polar, &whole, unit, 720, 512);
    assert!(p.x0.abs() < 1e-9 && p.y0.abs() < 1e-9);
    assert!((p.dx - 1.0).abs() < 1e-9 && (p.dy - 1.0).abs() < 1e-9);
    // A part of it: 30 to 60 degrees over the upper half of the rows.
    let middle = (top + bottom) / 2.0;
    let part = polar_placing(&polar, &PolarView { a: [30.0, 60.0], y: [middle, top] }, unit, 360, 256);
    assert!((part.x0 - 120.0).abs() < 1e-9 && part.y0.abs() < 1e-9);
    assert!((part.dx - 120.0 / 360.0).abs() < 1e-9 && (part.dy - 1.0).abs() < 1e-9);
}

fn image_panel_of(w: usize, h: usize, crop: [f64; 4]) -> Panel {
    let data: Vec<f32> = (0..w * h).map(|i| (i % w) as f32).collect();
    Panel {
        picture: Picture::Image(ImagePanel {
            data: Arc::new(data),
            offset: 0,
            w,
            h,
            step: 1,
            crop,
            colours: grey(0.0, (w - 1) as f32),
            colour: None,
            scale: None,
            measures: Vec::new(),
            overlay: Vec::new(),
        }),
        label: None,
    }
}

#[test]
fn a_figure_is_the_width_asked_with_its_letter_colour_bar_and_bar() {
    let mut p = image_panel_of(400, 200, [0.0, 0.0, 400.0, 200.0]);
    if let Picture::Image(ip) = &mut p.picture {
        ip.scale = Some((0.1, "nm".into()));
    }
    let plain = draw_figure(&p, 1000, &FigureLook { bar: BarChoice::Off, ..Default::default() }).unwrap();
    assert_eq!((plain.width, plain.height), (1000, 500));
    let full = draw_figure(&p, 1000, &FigureLook { bar: BarChoice::Length(10.0), colour_bar: true, letter: "a".into(), ..Default::default() }).unwrap();
    let differs = |x0: usize, x1: usize, y0: usize, y1: usize| (y0..y1).any(|y| (x0..x1).any(|x| plain.rgba[(y * 1000 + x) * 4..][..3] != full.rgba[(y * 1000 + x) * 4..][..3]));
    assert!(differs(0, 120, 0, 120), "the letter, top left");
    assert!(differs(900, 1000, 150, 350), "the colour bar, right");
    assert!(differs(0, 500, 400, 500), "the scale bar, bottom left");
    // 10 nm at 0.1 nm a pixel is 100 image pixels, 250 output pixels.
    let row = 500 - 25;
    let black: Vec<usize> = (0..1000).filter(|&x| full.rgba[(row * 1000 + x) * 4..][..3] == [0, 0, 0]).collect();
    assert!((black.len() as i64 - 250).abs() <= 4, "{} px", black.len());
}

#[test]
fn a_scale_bar_length_set_by_hand_is_labelled_like_the_automatic_one() {
    assert_eq!(bar_of(BarChoice::Length(5.0), 100.0, "nm").unwrap().1, "5 nm");
    assert_eq!(bar_of(BarChoice::Length(0.5), 100.0, "nm").unwrap().1, "500 pm");
    assert_eq!(bar_of(BarChoice::Auto, 25.0, "nm").unwrap().1, "5 nm");
}

#[test]
fn an_rgb_tiff_of_a_figure_reads_back() {
    let p = image_panel_of(64, 32, [0.0, 0.0, 64.0, 32.0]);
    let im = draw_figure(&p, 300, &FigureLook::default()).unwrap();
    let path = std::env::temp_dir().join(format!("fsb_figure_{}.tif", std::process::id()));
    let (done, bytes) = write_rgb_tiff(&path, IfExists::Replace, &im).unwrap();
    assert_eq!(bytes as usize, 8 + 2 + 10 * 12 + 4 + 8 + 300 * 150 * 3);
    let back = fsb_engine::reader::open(&done, 0);
    let _ = std::fs::remove_file(&done);
    let back = back.unwrap();
    assert_eq!((back.w, back.h), (300, 150));
}

#[test]
fn a_colour_picture_is_drawn_in_its_own_colours() {
    let info = Arc::new(fsb_engine::filters::ImageInfo::default());
    let px: Vec<u8> = (0..4).flat_map(|i| [i * 60, 255 - i * 60, 7, 255]).collect();
    let c = Arc::new(fsb_engine::graph::Rgba::new(2, 2, px, fsb_engine::graph::Part::whole(2, 2, 1), info));
    let mut p = image_panel_of(2, 2, [0.0, 0.0, 2.0, 2.0]);
    if let Picture::Image(ip) = &mut p.picture {
        ip.colour = Some(c);
    }
    let im = p.draw(4, 4);
    assert_eq!(&im.rgba[..3], &[0, 255, 7]);
    assert_eq!(&im.rgba[(3 * 4 + 3) * 4..][..3], &[180, 75, 7]);
}

#[test]
fn panels_sit_side_by_side_at_one_height() {
    let (a, b) = (image_panel_of(1200, 800, [0.0, 0.0, 1200.0, 800.0]), image_panel_of(600, 600, [0.0, 0.0, 600.0, 600.0]));
    let im = draw_all(&[a, b]);
    assert_eq!(im.height, 1000, "a shorter image is drawn at the smallest panel height");
    assert_eq!(im.width, 1500 + GAP + 1000);
    // The gap is white, and the panels don't overlap it.
    let at = |x: usize, y: usize| im.rgba[(y * im.width + x) * 4];
    assert_eq!((at(1500, 5), at(1500 + GAP - 1, 5)), (255, 255));
}

#[test]
fn measurements_are_drawn_where_they_are_on_the_image() {
    // A grey ramp, 200 px wide shown at 200 output pixels, with a red line along row 100.
    let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
    if let Picture::Image(ip) = &mut p.picture {
        ip.measures = vec![MeasureShot { tool: Tool::Distance, pts: vec![[20.0, 100.0], [180.0, 100.0]], colour: [255, 0, 0], label: "1  2.000 nm · 0.0°".into(), width: 1 }];
    }
    let im = p.draw(200, 200);
    let px = |x: usize, y: usize| im.rgba[(y * 200 + x) * 4..(y * 200 + x) * 4 + 3].to_vec();
    // On the line it is red; well above it the ramp is grey.
    let on = px(60, 100);
    assert!(on[0] > 200 && on[1] < 60 && on[2] < 60, "{on:?}");
    let off = px(60, 40);
    assert_eq!(off[0], off[1]);
}

/// An FFT pane 400 points square shown at 800 pixels, 0.001 cycles per image pixel to the
/// pixel with zero frequency in the middle, with these marks over it.
fn fft_panel_of(overlay: Vec<Mark>) -> Panel {
    let m = wave_fft(Some(0.02), [0.1, 0.0]);
    let view = FftView { span: 0.4 * unit_of(&m), centre: [0.0, 0.0] };
    let colours = Look::plain(Colormap::GREY, m.levels.min, m.levels.max);
    Panel { picture: Picture::Fft(FftPanel { m, view, pane: [400.0, 400.0], colours, overlay }), label: None }
}

fn pixel(im: &RgbaImage, x: usize, y: usize) -> [i32; 3] {
    let p = &im.rgba[(y * im.width + x) * 4..][..3];
    [p[0] as i32, p[1] as i32, p[2] as i32]
}

const RED: Color32 = Color32::from_rgb(255, 0, 0);

#[test]
fn a_bragg_aperture_is_drawn_where_its_frequency_says() {
    // An aperture of radius 0.05 at (0.2, -0.1) cycles per pixel, with its soft edge at 0.075.
    let (f, r) = ([0.2, -0.1], 0.05);
    let mut marks = scene::shape(ShapeKind::Circle, &[f, [f[0] + r, f[1]]], RED, 1.4, false);
    marks.push(Mark::Circle { centre: f, radius: Radius::Units(r * 1.5), pen: Pen::plain(1.0, RED.gamma_multiply(0.45)) });
    let (im, bare) = (fft_panel_of(marks).draw(800, 800), fft_panel_of(Vec::new()).draw(800, 800));
    let red = |x: usize, y: usize| {
        let p = pixel(&im, x, y);
        p[0] > p[1] + 60 && p[0] > p[2] + 60
    };
    // Its centre is 200 pixels right of the middle and 100 above; its rim 50 pixels out.
    assert!(red(600, 300), "the centre's cross: {:?}", pixel(&im, 600, 300));
    for (x, y) in [(650, 300), (550, 300), (600, 250), (600, 350)] {
        assert!(red(x, y), "the rim at {x}, {y}: {:?}", pixel(&im, x, y));
    }
    // The soft edge is fainter, 75 pixels out.
    let (soft, rim) = (pixel(&im, 675, 300)[0], pixel(&im, 650, 300)[0]);
    assert!(soft > pixel(&bare, 675, 300)[0] + 30 && soft < rim - 60, "{soft} and {rim}");
    // Nothing between them, nor at the mirror spot, which is an aperture of its own.
    for (x, y) in [(625, 310), (660, 300), (200, 500)] {
        assert_eq!(pixel(&im, x, y), pixel(&bare, x, y), "{x}, {y}");
    }
}

#[test]
fn the_fft_mask_and_its_rings_are_drawn_over_the_fft() {
    // A mask two pixels wide over half a cycle per pixel either side of zero: blue on the
    // left, clear on the right. A ring at 0.2 cycles per pixel.
    let orange = Color32::from_rgb(255, 170, 40);
    let image = Pic { texture: eframe::egui::TextureId::Managed(0), size: [2, 1], rgba: Arc::new(vec![0, 0, 255, 255, 0, 0, 0, 0]) };
    let marks = vec![Mark::Picture { a: [-0.5, -0.5], b: [0.5, 0.5], image }, Mark::Circle { centre: [0.0, 0.0], radius: Radius::Units(0.2), pen: Pen::plain(1.2, orange) }];
    let (im, bare) = (fft_panel_of(marks).draw(800, 800), fft_panel_of(Vec::new()).draw(800, 800));
    // 0.3 cycles per pixel left of the middle it is the mask's blue; as far right, the FFT.
    assert_eq!(pixel(&im, 100, 300), [0, 0, 255]);
    assert_eq!(pixel(&im, 100, 790), [0, 0, 255], "it reaches the edge of the picture");
    assert_eq!(pixel(&im, 700, 300), pixel(&bare, 700, 300));
    // The ring is over the mask, 200 pixels from the middle.
    for (x, y) in [(600, 400), (200, 400), (400, 200), (400, 600)] {
        let p = pixel(&im, x, y);
        assert!(p[0] > 150 && p[1] > 100, "the ring at {x}, {y}: {p:?}");
    }
}

#[test]
fn the_reference_area_is_drawn_where_it_is_on_the_image() {
    // 200 px shown at 400 output pixels: the area from (40, 60) to (160, 140), named above
    // its top-left corner.
    let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
    if let Picture::Image(ip) = &mut p.picture {
        ip.overlay = scene::shape(ShapeKind::Rect, &[[160.0, 140.0], [40.0, 60.0]], RED, 1.4, false);
        let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
        ip.overlay.push(Mark::Label { at: [40.0, 60.0], text: "Reference".into(), size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame });
    }
    let (im, bare) = (p.draw(400, 400), image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]).draw(400, 400));
    // The middle of each edge is red; inside and outside the area the image is untouched.
    for (x, y) in [(200, 120), (200, 280), (80, 200), (320, 200)] {
        let q = pixel(&im, x, y);
        assert!(q[0] > q[1] + 100, "the edge at {x}, {y}: {q:?}");
    }
    for (x, y) in [(200, 200), (90, 130), (360, 200), (200, 40)] {
        assert_eq!(pixel(&im, x, y), pixel(&bare, x, y), "{x}, {y}");
    }
    // The name's dark box starts at the area's left edge and ends just above it, with white
    // text in it.
    assert!(pixel(&im, 82, 110)[0] < pixel(&bare, 82, 110)[0] / 2, "{:?}", pixel(&im, 82, 110));
    assert_eq!(pixel(&im, 78, 110), pixel(&bare, 78, 110));
    // Smooth letters: nearly white where they cover a pixel most.
    assert!((80..140).any(|x| (104..118).any(|y| pixel(&im, x, y).iter().all(|&v| v > 200))));
    // An area against the top-left corner keeps its name inside the picture.
    let mut p = image_panel_of(200, 200, [0.0, 0.0, 200.0, 200.0]);
    if let Picture::Image(ip) = &mut p.picture {
        let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
        ip.overlay = vec![Mark::Label { at: [0.0, 0.0], text: "Reference".into(), size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame }];
    }
    let im = p.draw(400, 400);
    assert!((2..62).any(|x| (2..16).any(|y| pixel(&im, x, y).iter().all(|&v| v > 200))));
}

#[test]
fn every_kind_of_mark_shows_in_a_picture() {
    let bare = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]).draw(200, 200);
    let (a, b) = ([20.0, 30.0], [70.0, 60.0]);
    let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 2.0], rounding: 3.0, shade: 160 };
    let marks = [
        Mark::Line { a, b, pen: Pen::outlined(1.6, RED) },
        Mark::Rect { a, b, pen: Pen::plain(1.0, RED.gamma_multiply(0.45)) },
        Mark::Poly { pts: vec![a, b, [20.0, 60.0]], closed: false, pen: Pen::outlined(1.4, RED) },
        Mark::Circle { centre: a, radius: Radius::Points(6.0), pen: Pen::plain(1.4, RED) },
        Mark::Cross { at: b, arm: 6.0, diagonal: true, pen: Pen::over(1.2, RED, 2.4) },
        Mark::Text { at: b, anchor: eframe::egui::Align2::RIGHT_BOTTOM, text: "12 px".into(), size: 12.0, colour: RED },
        Mark::Label { at: a, text: "0.21 nm".into(), size: 11.5, colour: Color32::WHITE, place: Place::UpRight { by: 12.0 }, frame },
        Mark::Handle { between: [a, b], colour: RED },
        Mark::Arrow { a, b, head: [8.0, 4.0], pen: Pen::plain(1.5, RED) },
        Mark::Dot { at: b, radius: 3.0, colour: RED },
        Mark::Label { at: b, text: "1  2 nm".into(), size: 12.0, colour: Color32::WHITE, place: Place::Right { by: 6.0 }, frame },
        Mark::Label { at: a, text: "0.21 nm".into(), size: 12.0, colour: RED, place: Place::Ahead { from: b, by: 6.0, back: [4.0, 2.0] }, frame },
    ];
    for m in marks {
        let mut p = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.overlay = vec![m.clone()];
        }
        let im = p.draw(200, 200);
        assert!(im.rgba != bare.rgba, "{m:?}");
        // Nothing is drawn far from it: the bottom-left corner is the image's own.
        assert_eq!(pixel(&im, 10, 190), pixel(&bare, 10, 190), "{m:?}");
    }
    // Text ends at its point when anchored by its bottom-right corner.
    let mut p = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]);
    if let Picture::Image(ip) = &mut p.picture {
        ip.overlay = vec![Mark::Text { at: b, anchor: eframe::egui::Align2::RIGHT_BOTTOM, text: "12 px".into(), size: 12.0, colour: RED }];
    }
    let im = p.draw(200, 200);
    let changed = |x0: usize, x1: usize, y0: usize, y1: usize| (y0..y1).any(|y| (x0..x1).any(|x| pixel(&im, x, y) != pixel(&bare, x, y)));
    assert!(changed(100, 140, 100, 120) && !changed(141, 200, 0, 200) && !changed(0, 200, 121, 200));
}

#[test]
fn a_list_is_in_its_corner_of_the_picture() {
    let bare = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]).draw(200, 200);
    for (corner, inside, outside) in [(Corner::BottomLeft, (12, 185), (185, 10)), (Corner::TopRight, (185, 10), (12, 185))] {
        let mut p = image_panel_of(100, 100, [0.0, 0.0, 100.0, 100.0]);
        if let Picture::Image(ip) = &mut p.picture {
            ip.overlay = vec![Mark::List { lines: vec![("0.5 nm".into(), RED)], size: 11.0, corner }];
        }
        let im = p.draw(200, 200);
        assert_ne!(pixel(&im, inside.0, inside.1), pixel(&bare, inside.0, inside.1), "{corner:?}");
        assert_eq!(pixel(&im, outside.0, outside.1), pixel(&bare, outside.0, outside.1), "{corner:?}");
        assert!(im.rgba.chunks(4).any(|q| q[0] > 200 && q[1] < 60 && q[2] < 60), "its text is in its colour");
    }
}

#[test]
fn a_crop_shows_only_that_part() {
    let p = image_panel_of(100, 50, [50.0, 0.0, 100.0, 50.0]);
    let im = p.draw(50, 50);
    // Nearest pixel: the left edge of the output is column 50 of the image.
    let c = 50.0 / 99.0 * 255.0;
    assert!((im.rgba[0] as f32 - c).abs() <= 1.5, "{}", im.rgba[0]);
    assert_eq!(im.rgba[49 * 4], 255);
}

#[test]
fn copy_all_shows_the_image_then_the_fft_or_the_two_halves() {
    use Part::{Fft, Image};
    let f = Which::Final;
    assert_eq!(order_panels(&[Image(f)], Fft(f)), vec![Image(f), Fft(f)]);
    assert_eq!(order_panels(&[Fft(f)], Image(f)), vec![Image(f), Fft(f)], "the same order when swapped");
    let (b, a) = (Which::Before, Which::After);
    assert_eq!(order_panels(&[Image(b), Image(a)], Fft(a)), vec![Image(b), Image(a)]);
    assert_eq!(order_panels(&[Fft(b), Fft(a)], Image(a)), vec![Fft(b), Fft(a)]);
}

#[test]
fn a_png_never_replaces_a_file_unless_told_to() {
    let dir = std::env::temp_dir().join(format!("stem_panel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("fft.png");
    let one = RgbaImage { width: 2, height: 1, rgba: vec![10, 10, 10, 255, 20, 20, 20, 255] };
    let two = RgbaImage { width: 1, height: 1, rgba: vec![200, 0, 0, 255] };
    let (done, bytes) = write_png(&path, IfExists::Refuse, &one).unwrap();
    assert_eq!(done, path);
    assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
    let before = std::fs::read(&path).unwrap();
    assert!(write_png(&path, IfExists::Refuse, &two).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before, "a refused save leaves the file as it was");
    write_png(&path, IfExists::Replace, &two).unwrap();
    assert_ne!(std::fs::read(&path).unwrap(), before);
    // Nothing temporary is left beside it.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}
