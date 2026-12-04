//! Filters > Keep filters when changing image. On by default, for the session, and nothing is
//! written to disk. With it on, moving to another file gives that file the filters of the file
//! you were just using, fitted to it ([`fsb_engine::graph::Recipe::carried`]): every channel whose
//! name it has. Moving to another channel of the same file copies the line of filters onto the
//! new channel. A file with filters of its own keeps them. Slow boxes that arrive with a copy
//! start once the image has stayed on screen for a second, and stop if you move away first.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use fsb_engine::graph::{BoxId, Recipe, What};
use fsb_engine::filters::{ImageInfo, Layer};

/// How long an image has to stay on screen before its layers start. A held key changes image
/// faster than this, so it never starts work that would only be thrown away.
pub const QUIET: Duration = Duration::from_millis(70);

/// How long a video has to stay on screen before its whole run starts. The frame on screen is
/// processed long before this, and flicking past a video never starts a run only to stop it.
pub const VIDEO_QUIET: Duration = Duration::from_millis(500);

/// How long an image has to stay on screen before slow layers that came with it start by themselves.
pub const SLOW_QUIET: Duration = Duration::from_secs(1);


/// An image: its file key and channel.
type ImageId = (u64, usize);

/// What a file was looked at as: None for its images, else the key of the 4D scan or spectrum
/// image its picture is made from.
pub type Seen = Option<String>;

/// A file reached while looking at a scan or spectrum image: it opens on the same one if it has it.
#[derive(Clone, Debug, PartialEq)]
pub struct Opening {
    pub to: ImageId,
    /// The key of the scan or spectrum image left.
    pub key: String,
    /// Whether the file is given a graph carried from where it was left (it has none of its own).
    pub carry: bool,
}

#[derive(Default)]
pub struct Follow {
    /// The menu item.
    pub on: bool,
    /// The image the layers were last on.
    last: Option<(ImageId, ImageInfo)>,
    /// Images whose file has filters, as the window has told it ([`Follow::mark_filters`]).
    filtered: HashSet<ImageId>,
    /// The file whose graph is carried on, for each kind of thing looked at, with how its image was.
    sources: HashMap<Seen, (ImageId, ImageInfo)>,
    /// The scan or spectrum image the file reached opens on, once its own are known.
    opening: Option<Opening>,
    /// How each file's graph looked when it was carried to it. One that has changed since is the
    /// file's own.
    graph_copies: HashMap<u64, u64>,
    /// Lines copied onto a channel of the file on screen, and how each looked then. One that has
    /// changed or run since is the channel's own.
    copies: HashMap<ImageId, u64>,
    /// Boxes switched off on arrival because this image can't run them.
    parked: HashSet<u64>,
    /// Slow boxes that arrived with a copy and haven't been started.
    not_run: HashSet<u64>,
    /// Slow boxes that started by themselves, and their image. They stop when you move away.
    auto: HashMap<u64, ImageId>,
    /// Boxes to stop, because you moved away from the image they started on by themselves.
    leaving: Vec<u64>,
    /// When the image last changed.
    moved: Option<Instant>,
}

impl Follow {
    /// On, as the program starts.
    pub fn new() -> Self {
        Follow { on: true, ..Default::default() }
    }

    /// The image `arrive` was last told of.
    pub fn last_image(&self) -> Option<ImageId> {
        self.last.as_ref().map(|x| x.0)
    }

    /// What `arrive` was last told of that image.
    pub fn last_info(&self) -> Option<&ImageInfo> {
        self.last.as_ref().map(|x| &x.1)
    }

    /// Says whether an image's file has filters, before an arrival that leaves or reaches it.
    pub fn mark_filters(&mut self, image: ImageId, has: bool) {
        if has {
            self.filtered.insert(image);
        } else {
            self.filtered.remove(&image);
        }
    }

    /// The file `image` is left, looked at as `seen`: if it has filters, they are the ones
    /// carried to the next file looked at as the same. Told before `arrive` moves on.
    pub fn left_as(&mut self, image: ImageId, seen: Seen) {
        match self.last_info().cloned().filter(|_| self.filtered.contains(&image)) {
            Some(info) => self.sources.insert(seen, (image, info)),
            None => self.sources.remove(&seen),
        };
    }

    /// The filters arriving at `to` carry, if any: with the option on, those of the last file left
    /// with filters while looked at as `seen`, if it is another file. Its image and how it was.
    pub fn source(&self, seen: &Seen, to: ImageId) -> Option<(ImageId, ImageInfo)> {
        self.sources.get(seen).filter(|(from, _)| self.on && from.0 != to.0 && self.filtered.contains(from)).cloned()
    }

    /// The file reached opens on this scan or spectrum image, once it is known to have it.
    pub fn open_on(&mut self, opening: Opening) {
        self.opening = Some(opening);
    }

    /// What the file reached is waiting to open on.
    pub fn opening(&self) -> Option<&Opening> {
        self.opening.as_ref()
    }

    /// Done with, or no longer wanted.
    pub fn opened(&mut self) {
        self.opening = None;
    }

    /// Whether an arrival keeps the filters `to`'s file has: ones it has made or changed, but not
    /// a copy made on an arrival and left as it was. `recipe` is its file's.
    pub fn keeps_own(&self, to: ImageId, recipe: Option<&Recipe>) -> bool {
        let Some(r) = recipe.filter(|r| r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_)))) else { return false };
        self.graph_copies.get(&to.0) != Some(&r.fingerprint())
    }

    /// Whether the line on a channel of the file on screen is its own: one that was copied onto it
    /// (`print` is how it looks now) and is as it was, with nothing run, is replaced by the next copy.
    pub fn keeps_line(&self, to: ImageId, print: u64, ran: bool) -> bool {
        ran || self.copies.get(&to) != Some(&print)
    }

    /// The boxes that are off only because the file left couldn't run them.
    pub fn parked_boxes(&self) -> HashSet<BoxId> {
        self.parked.iter().map(|id| BoxId(*id)).collect()
    }

    /// A line was copied onto a channel (`to`) of a file whose recipe looked as `before` and now
    /// looks as `after`: how the line looks, and the slow boxes in it, which wait. A file that had
    /// been given filters and left them as they were still has a copy.
    pub fn took_line(&mut self, to: ImageId, line: u64, before: u64, after: u64, slow: &[BoxId]) {
        self.copies.insert(to, line);
        if self.graph_copies.get(&to.0) == Some(&before) {
            self.graph_copies.insert(to.0, after);
        }
        self.not_run.extend(slow.iter().map(|b| b.0));
    }

    /// A file was given a graph carried to it: how it looked, the boxes switched off because it
    /// can't run them, and the slow ones, which wait.
    pub fn took_graph(&mut self, file: u64, print: u64, parked: &[BoxId], slow: &[BoxId]) {
        self.graph_copies.insert(file, print);
        self.parked.extend(parked.iter().map(|b| b.0));
        self.not_run.extend(slow.iter().map(|b| b.0));
    }

    /// Filters were loaded on a file by the user: the boxes switched off because it can't run them.
    /// The filters are the file's own, not a copy that a later arrival may replace.
    pub fn loaded_graph(&mut self, file: u64, parked: &[BoxId]) {
        self.graph_copies.remove(&file);
        self.parked.extend(parked.iter().map(|b| b.0));
    }

    /// The image on screen has changed. Slow boxes that started by themselves on the image left
    /// behind stop, and start again if you come back.
    pub fn arrive(&mut self, to: ImageId, info: &ImageInfo, now: Instant) {
        let last = self.last.replace((to, info.clone()));
        self.moved = Some(now);
        if let Some((from, _)) = last.as_ref().filter(|x| x.0 != to) {
            let gone: Vec<u64> = self.auto.iter().filter(|(_, im)| *im == from).map(|(id, _)| *id).collect();
            for id in gone {
                self.auto.remove(&id);
                self.not_run.insert(id);
                self.leaving.push(id);
            }
        }
    }

    /// The image has only just changed, or a held key is still changing it: its layers wait.
    pub fn passing(&self, now: Instant, key_held: bool) -> bool {
        self.on && (key_held || self.moved.is_some_and(|t| now.duration_since(t) < QUIET))
    }

    /// Slow layers on this image to start now: they came with its copy, haven't finished, and the
    /// image has stayed on screen for `SLOW_QUIET`.
    pub fn slow_due(&mut self, here: ImageId, layers: &[Layer], now: Instant, finished: &dyn Fn(u64) -> bool) -> Vec<u64> {
        if !self.on || self.moved.is_some_and(|t| now.duration_since(t) < SLOW_QUIET) {
            return Vec::new();
        }
        let due: Vec<u64> = layers.iter().filter(|l| l.on && l.filter.slow() && self.not_run.contains(&l.id) && !finished(l.id)).map(|l| l.id).collect();
        for id in &due {
            self.not_run.remove(id);
            self.auto.insert(*id, here);
        }
        due
    }

    /// How long until a slow layer here is due to start, if one is waiting.
    pub fn slow_wait(&self, layers: &[Layer], now: Instant) -> Option<Duration> {
        let waiting = self.on && layers.iter().any(|l| l.on && l.filter.slow() && self.not_run.contains(&l.id));
        waiting.then(|| SLOW_QUIET.saturating_sub(self.moved.map_or(SLOW_QUIET, |t| now.duration_since(t))))
    }

    /// Slow layers to stop now, because you moved away from the image they started on by themselves.
    pub fn take_leaving(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.leaving)
    }

    /// A video has only just come on screen: its whole run waits.
    pub fn video_waits(&self, now: Instant) -> bool {
        self.on && self.moved.is_some_and(|t| now.duration_since(t) < VIDEO_QUIET)
    }

    /// What a layer's row should say instead of its settings, if anything.
    pub fn row_note(&self, id: u64, on: bool, slow: bool, has_run: bool, wanted: bool) -> Option<&'static str> {
        if !on && self.parked.contains(&id) {
            return Some("off: can't run here");
        }
        (slow && !has_run && !wanted && self.not_run.contains(&id)).then_some("waiting")
    }
}

#[cfg(test)]
mod tests {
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

    fn never(_: u64) -> bool {
        false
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

    /// A slow box that came with a carried recipe.
    fn waiting_box(f: &mut Follow, info: &ImageInfo) -> Layer {
        let l = layer("patch_pca", info);
        f.took_graph(2, 0, &[], &[BoxId(l.id)]);
        l
    }

    #[test]
    fn a_slow_box_arrives_waiting_and_says_so() {
        let mut f = Follow::new();
        let l = waiting_box(&mut f, &image(256, Some(0.02)));
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), false, false), Some("waiting"));
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), true, false), None, "once it has run");
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), false, true), None, "once Run has been pressed");
    }

    #[test]
    fn a_slow_box_starts_after_a_second_and_stops_if_you_leave() {
        let mut f = Follow::new();
        let a = image(256, Some(0.02));
        let l = waiting_box(&mut f, &a);
        let (layers, id) = (vec![l.clone()], l.id);
        let t = Instant::now();
        f.arrive((1, 0), &a, t);
        f.arrive((2, 0), &a, t);
        let unfinished = |_: u64| false;
        assert!(f.slow_due((2, 0), &layers, t + Duration::from_millis(900), &unfinished).is_empty());
        assert_eq!(f.slow_wait(&layers, t + Duration::from_millis(900)), Some(Duration::from_millis(100)));
        assert_eq!(f.slow_due((2, 0), &layers, t + SLOW_QUIET, &unfinished), [id]);
        assert!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 2, &unfinished).is_empty(), "started once");
        assert_eq!(f.slow_wait(&layers, t + SLOW_QUIET), None);
        // Away before it finished: it stops, and starts again on coming back.
        f.arrive((1, 0), &a, t + SLOW_QUIET * 2);
        assert_eq!(f.take_leaving(), [id]);
        assert!(f.take_leaving().is_empty());
        f.arrive((2, 0), &a, t + SLOW_QUIET * 3);
        assert_eq!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 4, &unfinished), [id]);
        // One that has finished doesn't run again.
        f.arrive((1, 0), &a, t + SLOW_QUIET * 5);
        f.arrive((2, 0), &a, t + SLOW_QUIET * 6);
        assert!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 7, &|_| true).is_empty());
    }

    #[test]
    fn a_slow_box_you_added_yourself_never_starts_by_itself() {
        let mut f = Follow::new();
        let a = image(256, Some(0.02));
        let layers = vec![layer("patch_pca", &a)];
        let t = Instant::now();
        f.arrive((1, 0), &a, t);
        assert!(f.slow_due((1, 0), &layers, t + SLOW_QUIET * 2, &never).is_empty());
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
    fn a_box_off_because_of_the_image_is_parked_and_says_so() {
        let mut f = Follow::new();
        f.took_graph(2, 0, &[BoxId(7)], &[]);
        assert!(f.parked_boxes().contains(&BoxId(7)));
        assert_eq!(f.row_note(7, false, false, false, false), Some("off: can't run here"));
        assert_eq!(f.row_note(7, true, false, false, false), None);
    }

    #[test]
    fn nothing_starts_until_the_image_has_stayed_on_screen() {
        let mut f = Follow::new();
        let a = image(64, None);
        let t = Instant::now();
        f.arrive((1, 0), &a, t);
        assert!(f.passing(t, false));
        assert!(f.passing(t + QUIET / 2, false));
        assert!(!f.passing(t + QUIET, false));
        assert!(f.passing(t + QUIET * 5, true), "a held key keeps it waiting");
        // A video's whole run waits until you stay on it.
        let mut f = Follow::new();
        f.arrive((1, 0), &image(64, None), t);
        assert!(f.video_waits(t + VIDEO_QUIET / 2));
        assert!(!f.video_waits(t + VIDEO_QUIET));
        f.on = false;
        assert!(!f.video_waits(t), "with the option off a video starts as it always has");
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
}
