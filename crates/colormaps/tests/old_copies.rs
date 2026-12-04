//! The colouring each part of the program did for itself before `Look`, copied here as it was,
//! against `Look`: values, gammas, limits, every map and every mode. Prints how many results
//! differ and by how many entries of the map (`cargo test -p fsb_colormaps --test old_copies --
//! --nocapture`), and fails if a copy that already matched the shader now differs at all, or any
//! other differs by more than it is known to.

use fsb_colormaps::{Colormap, Family, Look, Mode};

// ---------------------------------------------------------------- the old copies

/// `Colours::index` in the window's `out/pane_export.rs` (Copy image, Copy FFT, figures).
fn old_pane_export(lo: f32, hi: f32, gamma: f32, mode: Mode, v: f32) -> usize {
    if mode == Mode::Diverging {
        let s = (v / hi.max(1e-30)).clamp(-1.0, 1.0);
        let s = if s.is_nan() { 0.0 } else { s };
        let m = s.signum() * s.abs().powf(gamma);
        let m = if s == 0.0 { 0.0 } else { m };
        return ((m + 1.0) * 255.0).round() as usize;
    }
    let v = if mode == Mode::Log { v.max(1e-30).log10() } else { v };
    let span = hi - lo;
    let span = if span >= 0.0 { span.max(1e-30) } else { span.min(-1e-30) };
    let t = ((v - lo) / span).clamp(0.0, 1.0);
    let t = if t.is_nan() { 0.0 } else { t.powf(gamma) };
    (t * 255.0 + 0.5) as usize
}

/// `diverging_index` in the window's `picture/view.rs`, which the shader's test used.
fn old_diverging_index(v: f32, limit: f32, gamma: f32) -> usize {
    let s = (v / limit.max(1e-30)).clamp(-1.0, 1.0);
    let m = s.signum() * s.abs().powf(gamma);
    let m = if s == 0.0 { 0.0 } else { m };
    ((m + 1.0) * 255.0).round() as usize
}

/// `render` in `save/src/render.rs`: saved PNGs, the clipboard through Save, video frames.
fn old_saved_png(map: Colormap, lo: f32, hi: f32, gamma: f64, v: f32) -> usize {
    let last = (map.len() - 1) as f64;
    let span = (hi - lo) as f64;
    let mut t = if span != 0.0 { (v - lo) as f64 / span } else { 0.0 };
    t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
    if gamma != 1.0 {
        t = t.powf(gamma);
    }
    (t * last).round() as usize
}

/// `pattern_picture` in the window's `fourd/pattern.rs`, once the values are spread over 0 to 1.
fn old_pattern(map: Colormap, lo: f32, hi: f32, gamma: f32, x: f32) -> usize {
    const STEPS: usize = 1024;
    let span = hi - lo;
    let span = if span >= 0.0 { span.max(1e-6) } else { span.min(-1e-6) };
    let f = (x - lo) / span;
    let f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
    let i = (f * (STEPS - 1) as f32) as usize;
    let f = (i as f32 / (STEPS - 1) as f32).powf(gamma.max(0.01));
    (f * (map.len() - 1) as f32).round() as usize
}

/// `picture_part` in the window's `n2v/n2v_ui.rs`: Noise2Void's live picture.
fn old_n2v(map: Colormap, lo: f32, hi: f32, x: f32) -> usize {
    let n = map.len();
    let g = (n - 1) as f32 / (hi - lo).max(1e-30);
    ((x - lo) * g).clamp(0.0, (n - 1) as f32) as usize
}

/// `light_under` in the window's `picture/main_view.rs`: the colour under the scale bar's label.
fn old_light_under(map: Colormap, lo: f32, hi: f32, gamma: f32, val: f32) -> usize {
    let n = map.len().max(1);
    let t = if hi > lo { ((val - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.5 };
    ((t.powf(gamma.max(1e-3)) * (n - 1) as f32).round() as usize).min(n - 1)
}

/// Patch-PCA's component maps in the window's `filters/layer_views.rs`.
fn old_component_map(map: Colormap, top: f32, v: f32) -> usize {
    let t = (0.5 + 0.5 * v / top).clamp(0.0, 1.0);
    (t * (map.len() - 1) as f32).round() as usize
}

/// Strain's maps in the engine's `filters/gpa.rs`.
fn old_strain(lim: f32, x: f32) -> usize {
    let t = if x.is_finite() { ((x / lim + 1.0) * 0.5).clamp(0.0, 1.0) } else { 0.5 };
    (t * (Colormap::ICEBURN.len() - 1) as f32).round() as usize
}

/// A spectrum image's component pictures in the window's `spectrum/mod.rs`: grey.
fn old_spectrum_component(lo: f32, hi: f32, v: f32) -> usize {
    ((((v - lo) / (hi - lo).max(1e-30)) * 255.0) as u8) as usize
}

/// `component_picture` in the window's `fourd/pattern.rs`: grey, a signed one about the middle.
fn old_4d_component(lo: f32, hi: f32, v: f32, signed: bool) -> usize {
    if signed {
        let m = lo.abs().max(hi.abs()).max(1e-30);
        ((128.0 + v / m * 127.0).clamp(0.0, 255.0) as u8) as usize
    } else {
        let span = (hi - lo).max(1e-30);
        (((v - lo) / span * 255.0).clamp(0.0, 255.0) as u8) as usize
    }
}

/// `tile_rgba` in the window's `filters/tool_plots.rs`: a filter's small pictures (Patch-PCA's
/// components and example patches, Bragg's outputs), grey.
fn old_tile(lo: f32, hi: f32, v: f32) -> usize {
    let g = 255.0 / (hi - lo);
    (((v - lo) * g).clamp(0.0, 255.0) as u8) as usize
}

// ---------------------------------------------------------------- the sweep

const GAMMAS: [f32; 9] = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0];
/// Black and white the right way round.
const LIMITS: [(f32, f32); 6] = [(0.0, 1.0), (2.0, 4.0), (100.0, 157.0), (-3.0, 3.0), (0.0, 65535.0), (0.013, 0.021)];
/// Black dragged past white.
const INVERTED: [(f32, f32); 2] = [(1.0, 0.0), (4.0, 2.0)];
const STEPS: usize = 2000;

/// Values from a quarter of the span below `lo` to a quarter above `hi`, both limits among them,
/// and for whole-number limits every whole number between too.
fn values(lo: f32, hi: f32) -> Vec<f32> {
    let span = hi - lo;
    let mut v: Vec<f32> = (0..=STEPS).map(|i| lo - 0.25 * span + 1.5 * span * i as f32 / STEPS as f32).collect();
    v.extend([lo, hi, (lo + hi) / 2.0, 0.0]);
    if lo.fract() == 0.0 && hi.fract() == 0.0 && span.abs() <= 1000.0 {
        v.extend((lo.min(hi) as i32 - 5..=lo.max(hi) as i32 + 5).map(|i| i as f32));
    }
    v
}

#[derive(Default, Clone, Copy)]
struct Count {
    n: u64,
    differ: u64,
    /// The furthest apart, in entries of the map.
    most: usize,
    /// The furthest apart in red, green or blue.
    most_rgb: u8,
}

impl Count {
    fn add(&mut self, map: Colormap, old: usize, new: usize) {
        self.n += 1;
        if old != new {
            self.differ += 1;
            self.most = self.most.max(old.abs_diff(new));
            let last = map.len() - 1;
            let (a, b) = (map.rgb(old.min(last)), map.rgb(new.min(last)));
            self.most_rgb = self.most_rgb.max((0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0));
        }
    }

    fn say(&self, what: &str) {
        println!("{what:<58} {:>10} of {:>10} differ, by at most {} entries ({} levels of red, green or blue)", self.differ, self.n, self.most, self.most_rgb);
    }
}

fn both_ways() -> impl Iterator<Item = Colormap> {
    Colormap::all().flat_map(|m| [m, m.with_reversed(true)])
}

fn sequential() -> impl Iterator<Item = Colormap> {
    both_ways().filter(|m| m.family() == Family::Sequential)
}

fn diverging() -> impl Iterator<Item = Colormap> {
    both_ways().filter(|m| m.family() == Family::Diverging)
}

#[test]
fn the_copies_that_matched_the_shader_give_the_same_entries() {
    // Copy image, Copy FFT and figures: every map, every mode, limits either way round.
    let mut c = Count::default();
    for map in both_ways() {
        for mode in [Mode::Plain, Mode::Diverging, Mode::Log] {
            for gamma in GAMMAS {
                for (lo, hi) in LIMITS.into_iter().chain(INVERTED) {
                    let look = Look { map, lo, hi, gamma, mode };
                    for v in values(lo, hi) {
                        // On a log scale the limits are powers of ten.
                        let v = if mode == Mode::Log { 10f32.powf(v.clamp(-35.0, 35.0)) } else { v };
                        c.add(map, old_pane_export(lo, hi, gamma, mode, v), look.index(v));
                    }
                }
            }
        }
    }
    c.say("Copy image, Copy FFT, figures (every mode)");
    assert_eq!(c.differ, 0);

    let mut c = Count::default();
    for gamma in GAMMAS {
        for limit in [1.0, 3.0, 51.0, 102.0, 0.004] {
            let look = Look { map: Colormap::ICEBURN, lo: -limit, hi: limit, gamma, mode: Mode::Diverging };
            for v in values(-limit, limit) {
                c.add(Colormap::ICEBURN, old_diverging_index(v, limit, gamma), look.index(v));
            }
        }
    }
    c.say("The shader's own test (diverging)");
    assert_eq!(c.differ, 0);
}

#[test]
fn the_other_copies_differ_by_a_level_at_most() {
    // Saved PNGs, the clipboard through Save, video frames: plain, in a sequential map.
    let (mut png, mut png_inv) = (Count::default(), Count::default());
    for map in sequential() {
        for gamma in GAMMAS {
            for (lo, hi) in LIMITS {
                let look = Look { map, lo, hi, gamma, mode: Mode::Plain };
                values(lo, hi).into_iter().for_each(|v| png.add(map, old_saved_png(map, lo, hi, gamma as f64, v), look.index(v)));
            }
            for (lo, hi) in INVERTED {
                let look = Look { map, lo, hi, gamma, mode: Mode::Plain };
                values(lo, hi).into_iter().for_each(|v| png_inv.add(map, old_saved_png(map, lo, hi, gamma as f64, v), look.index(v)));
            }
        }
    }
    png.say("Saved PNG, clipboard, video frames");
    png_inv.say("  the same, black above white");
    assert!(png.most <= 1 && png_inv.most <= 1);

    // The 4D pattern: its values already 0 to 1, black and white as fractions of that, either way
    // round. The old picture cut the range into 1024 steps before the gamma, so below gamma 1 its
    // darkest steps were far apart.
    let fractions: [(f32, f32); 6] = [(0.0, 1.0), (0.1, 0.6), (0.0, 0.05), (0.25, 0.26), (1.0, 0.0), (0.6, 0.1)];
    let mut by_gamma = [Count::default(); GAMMAS.len()];
    for map in sequential() {
        for (g, gamma) in GAMMAS.into_iter().enumerate() {
            for (lo, hi) in fractions {
                let look = Look { map, lo, hi, gamma: gamma.max(0.01), mode: Mode::Plain };
                for i in 0..=STEPS {
                    let x = -0.1 + 1.2 * i as f32 / STEPS as f32;
                    by_gamma[g].add(map, old_pattern(map, lo, hi, gamma, x), look.index(x));
                }
            }
        }
    }
    for (c, gamma) in by_gamma.iter().zip(GAMMAS) {
        c.say(&format!("4D pattern, gamma {gamma}"));
        assert!(gamma < 1.0 || c.most <= 1);
    }

    // Noise2Void's live picture: no gamma.
    let (mut n2v, mut n2v_inv) = (Count::default(), Count::default());
    for map in sequential() {
        for (lo, hi) in LIMITS {
            let look = Look::plain(map, lo, hi);
            values(lo, hi).into_iter().for_each(|v| n2v.add(map, old_n2v(map, lo, hi, v), look.index(v)));
        }
        for (lo, hi) in INVERTED {
            let look = Look::plain(map, lo, hi);
            values(lo, hi).into_iter().for_each(|v| n2v_inv.add(map, old_n2v(map, lo, hi, v), look.index(v)));
        }
    }
    n2v.say("Noise2Void's live picture");
    n2v_inv.say("  the same, black above white");
    assert!(n2v.most <= 1);

    // The colour under the scale bar's label.
    let (mut light, mut light_inv) = (Count::default(), Count::default());
    for map in sequential() {
        for gamma in GAMMAS {
            for (lo, hi) in LIMITS {
                let look = Look { map, lo, hi, gamma, mode: Mode::Plain };
                values(lo, hi).into_iter().for_each(|v| light.add(map, old_light_under(map, lo, hi, gamma, v), look.index(v)));
            }
            for (lo, hi) in INVERTED {
                let look = Look { map, lo, hi, gamma, mode: Mode::Plain };
                values(lo, hi).into_iter().for_each(|v| light_inv.add(map, old_light_under(map, lo, hi, gamma, v), look.index(v)));
            }
        }
    }
    light.say("Under the scale bar's label, plain");
    light_inv.say("  the same, black above white");
    assert!(light.most <= 1);

    // Patch-PCA's component maps and Strain's maps: about zero, no gamma.
    let (mut maps, mut strain) = (Count::default(), Count::default());
    for top in [1.0, 3.0, 51.0, 102.0, 0.004, 1e-12] {
        for map in diverging() {
            let look = Look { map, lo: -top, hi: top, gamma: 1.0, mode: Mode::Diverging };
            values(-top, top).into_iter().for_each(|v| maps.add(map, old_component_map(map, top, v), look.index(v)));
        }
        let look = Look { map: Colormap::ICEBURN, lo: -top, hi: top, gamma: 1.0, mode: Mode::Diverging };
        values(-top, top).into_iter().for_each(|v| strain.add(Colormap::ICEBURN, old_strain(top, v), look.index(v)));
    }
    maps.say("Patch-PCA's component maps");
    strain.say("Strain's maps");
    assert!(maps.most <= 1 && strain.most <= 1);

    // The component pictures: grey.
    let (mut spectrum, mut unsigned, mut signed, mut tiles) = (Count::default(), Count::default(), Count::default(), Count::default());
    let grey = Colormap::GREY;
    assert!((0..256).all(|i| grey.rgb(i) == [i as u8; 3]));
    for (lo, hi) in LIMITS {
        let look = Look::plain(grey, lo, hi);
        let m = lo.abs().max(hi.abs()).max(1e-30);
        let about_zero = Look::plain(grey, -m, m);
        // A component's picture runs from its lowest value to its highest: nothing lies outside.
        for i in 0..=STEPS {
            let v = lo + (hi - lo) * i as f32 / STEPS as f32;
            spectrum.add(grey, old_spectrum_component(lo, hi, v), look.index(v));
            unsigned.add(grey, old_4d_component(lo, hi, v, false), look.index(v));
            signed.add(grey, old_4d_component(lo, hi, v, true), about_zero.index(v));
        }
        // A filter's small pictures have a range of their own, which values can lie outside.
        values(lo, hi).into_iter().for_each(|v| tiles.add(grey, old_tile(lo, hi, v), look.index(v)));
    }
    spectrum.say("Spectrum components' pictures");
    unsigned.say("4D components' pictures (NMF)");
    signed.say("4D components' pictures (PCA, about zero)");
    tiles.say("A filter's small pictures (components, patches, outputs)");
    assert!(spectrum.most <= 1 && unsigned.most <= 1 && signed.most <= 1 && tiles.most <= 1);
}

#[test]
fn halves_on_a_diverging_map_go_away_from_zero() {
    // The shader's `round` takes an exact half to the even entry; `Look`, like the window's
    // pictures before it, takes it to the further one. How many swept values that touches.
    let (mut n, mut halves) = (0u64, 0u64);
    for gamma in GAMMAS {
        for limit in [1.0f32, 3.0, 51.0, 102.0, 0.004] {
            for v in values(-limit, limit) {
                let s = (v / limit.max(1e-30)).clamp(-1.0, 1.0);
                let m = if s == 0.0 { 0.0 } else { s.signum() * s.abs().powf(gamma) };
                let x = (m + 1.0) * 255.0;
                n += 1;
                halves += u64::from(x.round() != x.round_ties_even());
            }
        }
    }
    println!("{:<58} {halves:>10} of {n:>10} are an exact half, where the shader goes to the even entry", "Diverging, every gamma");
}
