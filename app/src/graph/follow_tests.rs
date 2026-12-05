use super::*;
use fsb_engine::graph::{FileId, FileSpec, Graph, OnDisk, OutRef};
use fsb_engine::filters::{Kind, Registry, Value};
use fsb_engine::filters::bragg::{self, OBJECTS as BRAGG_SPOTS};
use fsb_engine::reader::ScanTiming;

fn image(w: usize, nm: Option<f64>) -> ImageInfo {
    ImageInfo { w, h: w, scale: nm, unit: if nm.is_some() { "nm".into() } else { String::new() }, channels: vec!["HAADF".into()], ..Default::default() }
}

fn layer(id: &str, info: &ImageInfo) -> Layer {
    Layer::new(Registry::builtin().get(id).unwrap(), info)
}

/// One layer on the first channel of a file, carried to another file whose images are `to`:
/// the layer as it comes out, and whether it was only switched off because `to` can't run it.
fn carried_layer(l: &Layer, from: &ImageInfo, to: &ImageInfo, parked: bool) -> (Layer, bool) {
    let (mut g, file) = Graph::of_file(FileSpec::Follow);
    let channel = OutRef::new(file, "HAADF");
    let end = g.add_chain(channel.clone(), std::slice::from_ref(l));
    let mut r = Recipe::new(g);
    r.set_end(channel, end);
    let id = |key: u64| FileId { key, path: std::path::PathBuf::new(), version: 0 };
    let disk = |file: &FileId, info: &ImageInfo| {
        let mut d = OnDisk::new();
        d.tell_like(file, &info.channels, info, 1);
        d
    };
    let (a, b) = (id(1), id(2));
    let old = r.graph().shapes(&disk(&a, from), Some(&a));
    let kept = if parked { HashSet::from([BoxId(l.id)]) } else { HashSet::new() };
    let c = r.carried(&disk(&b, to), Some(&b), &old, &kept);
    let node = c.recipe.graph().nodes().iter().find(|n| matches!(n.what, What::Box(_))).unwrap();
    let mut out = l.clone();
    out.params = node.v.clone();
    out.on = node.on;
    (out, !c.parked.is_empty())
}


/// Follow from image 1 to image 2, both with filters.
fn moved(f: &mut Follow, a: &ImageInfo, b: &ImageInfo) {
    let t = Instant::now();
    f.mark_filters((1, 0), true);
    f.arrive((1, 0), a, t);
    f.left_as((1, 0), None);
    f.arrive((2, 0), b, t);
}

#[test]
fn switched_off_nothing_is_carried() {
    let mut f = Follow { on: false, ..Follow::new() };
    let a = image(256, Some(0.02));
    moved(&mut f, &a, &a);
    assert!(f.source(&None, (2, 0)).is_none());
    assert!(!f.passing(Instant::now(), true), "browsing is never held back while it is off");
}

#[test]
fn hand_picked_spots_stay_behind_and_the_image_is_unchanged() {
    let a = image(256, Some(0.02));
    let mut b = layer("bragg", &a);
    b.params[0] = Value::Num(7.0);
    b.params[BRAGG_SPOTS] = Value::Weights(vec![12.0, -3.0]);
    let (l, _) = carried_layer(&b, &a, &a, false);
    assert_eq!(l.params[BRAGG_SPOTS], Value::Weights(vec![]));
    assert_eq!(l.params[0], Value::Num(7.0), "its radius is a setting and goes with it");
    assert_eq!(l.filter.summary(&l.params, &a), "none");
    assert!(l.on);
}

#[test]
fn a_bragg_lattice_comes_along_switched_off_until_fit() {
    use fsb_engine::lattice::LatticeKind;
    let a = image(256, Some(0.02));
    let mut b = layer("bragg", &a);
    let spot = bragg::Object::spot([0.1, 0.0], true);
    let lattice = bragg::Object { id: 1, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
    b.params[BRAGG_SPOTS] = bragg::to_value(&[spot, lattice.clone()]);
    let (l, _) = carried_layer(&b, &a, &a, false);
    // Only the lattice, and the filter off until Fit puts it on this image's spots.
    assert_eq!(bragg::objects(&l.params[BRAGG_SPOTS]), vec![lattice]);
    assert!(!l.on);
}

#[test]
fn strain_s_spots_come_along_switched_off_until_fit_and_its_reference_stays_behind() {
    use fsb_engine::filters::gpa;
    let a = image(256, Some(0.02));
    let mut s = layer("gpa", &a);
    s.params[gpa::SPOTS] = gpa::spots_value([[0.1, 0.0], [0.02, 0.12]]);
    s.params[gpa::REFERENCE] = Value::Weights(vec![0.1, 0.1, 0.5, 0.5]);
    s.params[gpa::MASK] = Value::Num(0.2);
    let (l, _) = carried_layer(&s, &a, &a, false);
    assert_eq!(gpa::spots(&l.params), Some([[0.1, 0.0], [0.02, 0.12]]));
    assert!(!l.on, "off until Fit puts them on this image's spots");
    assert_eq!(l.params[gpa::REFERENCE], Value::Weights(vec![]), "an area of the last image means nothing here");
    assert_eq!(l.params[gpa::MASK], Value::Num(0.2));
    // Without spots, it comes as it was: on, waiting for them to be picked.
    let (l, _) = carried_layer(&layer("gpa", &a), &a, &a, false);
    assert!(gpa::spots(&l.params).is_none() && l.on);
}





#[test]
fn lengths_stay_physical_and_inside_the_new_image() {
    let (a, b) = (image(1024, Some(0.02)), image(512, Some(0.05)));
    let mut fft = layer("fft", &a);
    fft.params[2] = Value::Num(0.4);
    fft.params[3] = Value::Num(20.0);
    let (c, _) = carried_layer(&fft, &a, &b, false);
    assert!((c.params[2].num() - 0.4).abs() < 1e-9, "the same nm on another magnification");
    assert!((c.params[3].num() - 20.0).abs() < 1e-9);
    // A feature larger than the new image comes down to its largest setting.
    let (d, _) = carried_layer(&fft, &a, &image(128, Some(0.02)), false);
    assert!((d.params[3].num() - 128.0 * 0.02).abs() < 1e-9);
    // Below two of the new pixels comes up to two.
    let (e, _) = carried_layer(&fft, &a, &image(512, Some(0.5)), false);
    assert!((e.params[2].num() - 1.0).abs() < 1e-9);
    // A length in another unit is converted.
    let mut angstrom = image(1024, Some(0.2));
    angstrom.unit = "Å".into();
    let mut half = layer("fft", &a);
    half.params[2] = Value::Num(0.5);
    let (c, _) = carried_layer(&half, &a, &angstrom, false);
    assert!((c.params[2].num() - 5.0).abs() < 1e-9, "0.5 nm is 5 Å: {}", c.params[2].num());
    // Without a calibration a length keeps its pixels.
    let (a, b) = (image(1024, Some(0.02)), image(1024, None));
    let mut fft = layer("fft", &a);
    fft.params[2] = Value::Num(0.2);
    let (c, _) = carried_layer(&fft, &a, &b, false);
    assert!((c.params[2].num() - 10.0).abs() < 1e-9);
    let (back, _) = carried_layer(&c, &b, &a, false);
    assert!((back.params[2].num() - 0.2).abs() < 1e-9);
}

#[test]
fn a_setting_left_automatic_is_worked_out_for_the_new_image() {
    let (a, b) = (image(2048, Some(0.02)), image(512, Some(0.1)));
    let l = layer("clahe", &a);
    let (c, _) = carried_layer(&l, &a, &b, false);
    assert_eq!(c.params[0], Layer::new(l.filter.clone(), &b).params[0]);
    // Patch-PCA's settings are Auto: they stay Auto.
    let (q, _) = carried_layer(&layer("patch_pca", &a), &a, &b, false);
    assert!(q.params[0].num().is_nan());
}

#[test]
fn a_pixel_setting_is_kept_inside_the_new_image() {
    let (a, b) = (image(2048, None), image(64, None));
    let mut l = layer("clahe", &a);
    l.params[0] = Value::Num(900.0);
    let (c, _) = carried_layer(&l, &a, &b, false);
    assert_eq!(c.params[0], Value::Num(64.0));
    let mut p = layer("patch_pca", &a);
    p.params[0] = Value::Num(201.0);
    let (q, _) = carried_layer(&p, &a, &b, false);
    assert_eq!(q.params[0], Value::Num(64.0));
}

fn timed(dwell: Option<f64>, sync: Option<bool>) -> ImageInfo {
    ImageInfo { timing: ScanTiming { dwell_s: dwell, flyback_s: None, line_s: None, line_sync: sync }, ..image(512, Some(0.02)) }
}

#[test]
fn scan_timing_is_never_taken_from_another_file() {
    let l = layer("mains", &timed(Some(10e-6), Some(true)));
    // The next file records its own.
    let (c, _) = carried_layer(&l, &timed(Some(10e-6), Some(true)), &timed(Some(4e-6), Some(false)), false);
    assert!((c.params[5].num() - 4.0).abs() < 1e-9);
    assert_eq!(c.params[7], Value::Choice(0));
    // The next file records none: it asks for one rather than using the other file's.
    let (d, _) = carried_layer(&l, &timed(Some(10e-6), Some(true)), &timed(None, None), false);
    assert_eq!(d.params[5], Value::Num(0.0));
    // A time typed for a file without one goes on to the next without one.
    let (a, b) = (timed(None, None), timed(None, None));
    let mut l = layer("mains", &a);
    l.params[5] = Value::Num(12.0);
    let (c, _) = carried_layer(&l, &a, &b, false);
    assert_eq!(c.params[5], Value::Num(12.0));
    let (d, _) = carried_layer(&l, &a, &timed(Some(3e-6), None), false);
    assert!((d.params[5].num() - 3.0).abs() < 1e-9, "a recorded time wins");
}

fn channels(names: &[&str]) -> ImageInfo {
    ImageInfo { channels: names.iter().map(|s| s.to_string()).collect(), ..image(256, Some(0.02)) }
}

#[test]
fn channel_weights_stay_only_on_the_same_channels() {
    let (a, same_names, other) = (channels(&["HAADF", "BF"]), channels(&["HAADF", "BF"]), channels(&["BF", "HAADF", "DF"]));
    let mut l = layer("channel_mix", &a);
    l.params[0] = Value::Weights(vec![0.5, 0.5]);
    assert_eq!(carried_layer(&l, &a, &same_names, false).0.params[0], Value::Weights(vec![0.5, 0.5]));
    assert_eq!(carried_layer(&l, &a, &other, false).0.params[0], Value::Weights(vec![1.0, 0.0, 0.0]));
}

#[test]
fn a_box_this_image_cannot_run_is_off_and_comes_back_on_the_next_that_can() {
    let (two, one) = (channels(&["HAADF", "BF"]), channels(&["HAADF"]));
    let l = layer("channel_mix", &two);
    let (off, parks) = carried_layer(&l, &two, &one, false);
    assert!(!off.on && parks);
    let (back, parks) = carried_layer(&off, &one, &two, true);
    assert!(back.on && !parks);
    // Switched off by hand, it stays off.
    let mut by_hand = layer("channel_mix", &two);
    by_hand.on = false;
    let (still, parks) = carried_layer(&by_hand, &two, &two, false);
    assert!(!still.on && !parks);
}



#[test]
fn every_filter_keeps_valid_settings_on_every_kind_of_image() {
    let images = [image(16, None), image(4096, Some(0.008)), image(333, Some(1.5)), channels(&["A", "B", "C"]), timed(Some(5e-6), Some(true))];
    for f in Registry::builtin().filters {
        for a in &images {
            for b in &images {
                let l = Layer::new(f.clone(), a);
                // The channel the line starts at has to be one of the file's.
                let (mut a, mut b) = (a.clone(), b.clone());
                for i in [&mut a, &mut b] {
                    if !i.channels.iter().any(|c| c == "HAADF") {
                        i.channels.insert(0, "HAADF".into());
                    }
                }
                let (c, _) = carried_layer(&l, &a, &b, false);
                let defs = f.params(&b);
                assert_eq!(c.params.len(), defs.len(), "{}", f.id());
                for (d, v) in defs.iter().zip(&c.params) {
                    if let (Kind::Num { min, max, .. }, Value::Num(x)) = (&d.kind, v) {
                        assert!(x >= min && x <= max, "{} {}: {x} outside {min} to {max}", f.id(), d.label);
                    }
                    if let (Kind::Weights, Value::Weights(w)) = (&d.kind, v) {
                        assert_eq!(w.len(), b.channels.len().max(1), "{}", f.id());
                    }
                }
            }
        }
    }
}

#[test]
fn filters_are_carried_only_with_the_option_on_and_to_another_file() {
    let a = image(256, Some(0.02));
    let mut f = Follow::new();
    f.mark_filters((1, 0), true);
    f.arrive((1, 0), &a, Instant::now());
    f.left_as((1, 0), None);
    assert_eq!(f.source(&None, (2, 0)).map(|s| s.0), Some((1, 0)));
    assert!(f.source(&None, (1, 3)).is_none(), "another channel of the file is no other file");
    f.on = false;
    assert!(f.source(&None, (2, 0)).is_none());
}

#[test]
fn what_is_carried_goes_by_what_was_looked_at() {
    let a = image(256, Some(0.02));
    let mut f = Follow::new();
    // An image file with filters, then a 4D file with some, then an image file reached again.
    f.mark_filters((1, 0), true);
    f.mark_filters((2, 0), true);
    f.arrive((1, 0), &a, Instant::now());
    f.left_as((1, 0), None);
    f.arrive((2, 0), &a, Instant::now());
    f.left_as((2, 0), Some("4D scan".into()));
    f.arrive((3, 0), &a, Instant::now());
    assert_eq!(f.source(&None, (3, 0)).map(|s| s.0), Some((1, 0)), "an image gets the image file's");
    assert_eq!(f.source(&Some("4D scan".into()), (3, 0)).map(|s| s.0), Some((2, 0)));
    assert!(f.source(&Some("EELS core-loss".into()), (3, 0)).is_none(), "nothing was left looking at that");
    // A file left with no filters carries nothing of that kind on, and nothing of another.
    f.mark_filters((3, 0), false);
    f.left_as((3, 0), None);
    assert!(f.source(&None, (4, 0)).is_none());
    assert_eq!(f.source(&Some("4D scan".into()), (4, 0)).map(|s| s.0), Some((2, 0)));
}

/// A recipe with one box of this filter on the file's first channel.
fn recipe_with(id: &str, info: &ImageInfo) -> Recipe {
    let (mut g, f) = Graph::of_file(FileSpec::Follow);
    g.add_chain(OutRef::new(f, "HAADF"), &[layer(id, info)]);
    Recipe::new(g)
}

#[test]
fn filters_a_file_has_are_its_own_unless_they_are_a_copy_left_as_it_was() {
    let a = image(256, Some(0.02));
    let mut f = Follow::new();
    let to = (2, 0);
    let bare = Recipe::new(Graph::of_file(FileSpec::Follow).0);
    // Nothing, or a file box alone: nothing of its own.
    assert!(!f.keeps_own(to, None));
    assert!(!f.keeps_own(to, Some(&bare)));
    // Filters it made itself are its own, until it is one that was carried and has not been changed.
    let carried = recipe_with("median", &a);
    assert!(f.keeps_own(to, Some(&carried)));
    f.took_graph(2, carried.fingerprint(), &[], &[]);
    assert!(!f.keeps_own(to, Some(&carried)), "a copy left as it was is replaced");
    assert!(f.keeps_own(to, Some(&recipe_with("gaussian", &a))), "one edited is kept");
    // Loaded by the user, they are the file's own.
    f.loaded_graph(2, &[]);
    assert!(f.keeps_own(to, Some(&carried)));
}

#[test]
fn a_line_copied_onto_a_channel_is_replaced_until_it_is_changed_or_run() {
    let mut f = Follow::new();
    let to = (1, 1);
    assert!(f.keeps_line(to, 5, false), "no copy on record: its own");
    f.took_line(to, 5, 10, 11, &[BoxId(3)]);
    assert!(!f.keeps_line(to, 5, false));
    assert!(f.keeps_line(to, 6, false), "changed");
    assert!(f.keeps_line(to, 5, true), "run");
    assert_eq!(f.row_note(3, true, true, false, false), Some("waiting"));
    // The file's own copy, left as it was, stays a copy.
    f.took_graph(1, 10, &[], &[]);
    f.took_line(to, 7, 10, 11, &[]);
    let r = recipe_with("median", &image(256, Some(0.02)));
    assert!(f.keeps_own((1, 0), Some(&r)));
    f.took_graph(1, r.fingerprint(), &[], &[]);
    f.took_line(to, 7, r.fingerprint(), 12, &[]);
    assert!(f.keeps_own((1, 0), Some(&r)), "the recipe is no longer as it was carried");
}
