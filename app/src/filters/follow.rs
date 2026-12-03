//! Filters > Keep filters when changing image. On by default, for the session, and nothing is
//! written to disk. With it on, moving to another image gives that image copies of the layers
//! you were just using, and moving to another file from one whose filters are a graph gives that
//! file the graph, fitted to it. An image or file with filters of its own keeps them. Slow layers
//! that arrive with a copy start once the image has stayed on screen for a second, and stop if
//! you move away first.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use fsb_engine::graph::{BoxId, Recipe, What, carried_params};
use fsb_engine::layers::{ImageInfo, Layer, Stack, Value};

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
    /// Images whose filters are a graph, as the window has told it ([`Follow::mark_graph`]).
    graphs: HashSet<ImageId>,
    /// The file whose graph is carried on, for each kind of thing looked at, with how its image was.
    sources: HashMap<Seen, (ImageId, ImageInfo)>,
    /// The scan or spectrum image the file reached opens on, once its own are known.
    opening: Option<Opening>,
    /// How each file's graph looked when it was carried to it. One that has changed since is the
    /// file's own.
    graph_copies: HashMap<u64, u64>,
    /// Copies made on arrival, and how they looked then. One that has changed since is the
    /// image's own.
    copies: HashMap<ImageId, u64>,
    /// Layers switched off on arrival because this image can't run them.
    parked: HashSet<u64>,
    /// Slow layers that arrived with the stack and haven't been started.
    not_run: HashSet<u64>,
    /// Slow layers that started by themselves, and their image. They stop when you move away.
    auto: HashMap<u64, ImageId>,
    /// Layers to stop, because you moved away from the image they started on by themselves.
    leaving: Vec<u64>,
    /// When the image last changed.
    moved: Option<Instant>,
}

/// Identifies a stack's filters, order, on/off state and settings, whatever its layers' ids.
fn fingerprint(layers: &[Layer]) -> u64 {
    let mut h = DefaultHasher::new();
    for l in layers {
        l.filter.id().hash(&mut h);
        l.on.hash(&mut h);
        for v in &l.params {
            match v {
                Value::Num(x) => (0u8, x.to_bits()).hash(&mut h),
                Value::Choice(c) => (1u8, *c).hash(&mut h),
                Value::Weights(w) => {
                    2u8.hash(&mut h);
                    w.iter().for_each(|x| x.to_bits().hash(&mut h));
                }
            }
        }
    }
    h.finish()
}

/// A copy of a layer for another image, with a new identity. `parked` says it was only switched
/// off because the last image couldn't run it. The result's flag says this image can't either.
pub fn carried_layer(l: &Layer, from: &ImageInfo, to: &ImageInfo, parked: bool) -> (Layer, bool) {
    let mut out = Layer::new(l.filter.clone(), to);
    let src = l.filter.recalibrated(&l.params, from, to);
    if let Some(params) = carried_params(&l.filter.params(from), &l.filter.params(to), &src, from, to) {
        out.params = params;
    }
    // The filter's own say: Mains takes this file's scan timing; Bragg's lattices wait switched
    // off until Fit snaps them onto this image's spots.
    let unfitted = l.filter.carry(&src, &mut out.params, to);
    let can_run = l.filter.available(to);
    out.on = (l.on || parked) && can_run && !unfitted;
    let parks = (l.on || parked) && !can_run;
    (out, parks)
}

/// Whether an image keeps the stack it has. `copy` is how its copy looked on arrival, if it has
/// one: a copy that has been changed or run has become its own.
fn keeps_own(stack: Option<&Stack>, copy: Option<u64>, has_run: &dyn Fn(u64) -> bool) -> bool {
    let Some(st) = stack else { return false };
    match copy {
        Some(print) => fingerprint(&st.layers) != print || st.layers.iter().any(|l| has_run(l.id)),
        None => !st.layers.is_empty(),
    }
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

    /// Says whether an image's filters are a graph, before an arrival that leaves or reaches it.
    pub fn mark_graph(&mut self, image: ImageId, graph: bool) {
        if graph {
            self.graphs.insert(image);
        } else {
            self.graphs.remove(&image);
        }
    }

    /// The file `image` is left, looked at as `seen`: if its filters are a graph, it is the one
    /// carried to the next file looked at as the same. Told before `arrive` moves on.
    pub fn left_as(&mut self, image: ImageId, seen: Seen) {
        match self.last_info().cloned().filter(|_| self.graphs.contains(&image)) {
            Some(info) => self.sources.insert(seen, (image, info)),
            None => self.sources.remove(&seen),
        };
    }

    /// The graph arriving at `to` carries, if any: with the option on, that of the last file left
    /// with a graph while looked at as `seen`, if it is another file. Its image and how it was.
    pub fn source(&self, seen: &Seen, to: ImageId) -> Option<(ImageId, ImageInfo)> {
        self.sources.get(seen).filter(|(from, _)| self.on && from.0 != to.0 && self.graphs.contains(from)).cloned()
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

    /// Whether an arrival keeps the filters `to` has: a graph or lines it has made or changed,
    /// but not a copy made on an arrival and left as it was. `recipe` is its file's; `lists` the
    /// lists of the images of the arrival that are lines.
    pub fn keeps_own(&self, to: ImageId, recipe: Option<&Recipe>, lists: &HashMap<ImageId, Stack>, has_run: &dyn Fn(u64) -> bool) -> bool {
        let Some(r) = recipe.filter(|r| r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_)))) else { return false };
        if self.graphs.contains(&to) {
            return self.graph_copies.get(&to.0) != Some(&r.fingerprint());
        }
        // Lines of another channel of the file are the file's own too.
        lists.get(&to).is_none() || keeps_own(lists.get(&to), self.copies.get(&to).copied(), has_run)
    }

    /// The boxes that are off only because the file left couldn't run them.
    pub fn parked_boxes(&self) -> HashSet<BoxId> {
        self.parked.iter().map(|id| BoxId(*id)).collect()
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

    /// The image on screen has changed. With the option on, give it copies of the layers of the
    /// image before it, unless it has a stack of its own. `has_run` says a slow layer has run.
    pub fn arrive(&mut self, stacks: &mut HashMap<ImageId, Stack>, to: ImageId, info: &ImageInfo, now: Instant, has_run: &dyn Fn(u64) -> bool) {
        let last = self.last.replace((to, info.clone()));
        self.moved = Some(now);
        // Slow layers that started by themselves on the image left behind stop, and start again
        // if you come back.
        if let Some((from, _)) = last.as_ref().filter(|x| x.0 != to) {
            let gone: Vec<u64> = self.auto.iter().filter(|(_, im)| *im == from).map(|(id, _)| *id).collect();
            for id in gone {
                self.auto.remove(&id);
                self.not_run.insert(id);
                self.leaving.push(id);
            }
        }
        // Lines are copied onto lines: a file with a graph is neither copied onto nor from.
        if !self.on || self.graphs.contains(&to) {
            return;
        }
        let Some((from, from_info)) = last.filter(|x| x.0 != to && !self.graphs.contains(&x.0)) else { return };
        let Some(source) = stacks.get(&from).filter(|s| !s.layers.is_empty()) else { return };
        if keeps_own(stacks.get(&to), self.copies.get(&to).copied(), has_run) {
            return;
        }
        let mut copy = Stack::default();
        let (mut parked, mut slow) = (Vec::new(), Vec::new());
        for l in &source.layers {
            let (new, parks) = carried_layer(l, &from_info, info, self.parked.contains(&l.id));
            if parks {
                parked.push(new.id);
            }
            if new.filter.slow() {
                slow.push(new.id);
            }
            copy.add(new);
        }
        let print = fingerprint(&copy.layers);
        self.copies.insert(to, print);
        // The same layers it already has: leave them, with any results they have.
        if stacks.get(&to).is_some_and(|s| fingerprint(&s.layers) == print) {
            return;
        }
        self.parked.extend(parked);
        self.not_run.extend(slow);
        stacks.insert(to, copy);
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
    use fsb_engine::layers::{Kind, Registry};
    use fsb_engine::layers::bragg::{self, OBJECTS as BRAGG_SPOTS};
    use fsb_engine::reader::ScanTiming;

    fn image(w: usize, nm: Option<f64>) -> ImageInfo {
        ImageInfo { w, h: w, scale: nm, unit: if nm.is_some() { "nm".into() } else { String::new() }, channels: vec!["HAADF".into()], ..Default::default() }
    }

    fn layer(id: &str, info: &ImageInfo) -> Layer {
        Layer::new(Registry::builtin().get(id).unwrap(), info)
    }

    fn never(_: u64) -> bool {
        false
    }

    /// Follow from image 1 to image 2.
    fn moved(f: &mut Follow, stacks: &mut HashMap<ImageId, Stack>, a: &ImageInfo, b: &ImageInfo) {
        let t = Instant::now();
        f.arrive(stacks, (1, 0), a, t, &never);
        f.arrive(stacks, (2, 0), b, t, &never);
    }

    fn following() -> (Follow, HashMap<ImageId, Stack>) {
        (Follow { on: true, ..Default::default() }, HashMap::new())
    }

    #[test]
    fn switched_off_nothing_is_copied() {
        let mut f = Follow { on: false, ..Follow::new() };
        let a = image(256, Some(0.02));
        let mut stacks = HashMap::new();
        let mut st = Stack::default();
        st.add(layer("gaussian", &a));
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        assert!(!stacks.contains_key(&(2, 0)));
        assert!(!f.passing(Instant::now(), true), "browsing is never held back while it is off");
    }

    #[test]
    fn layers_arrive_with_their_settings_and_state_as_new_layers() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut g = layer("gaussian", &a);
        g.params[0] = Value::Num(3.5);
        let mut m = layer("median", &a);
        m.on = false;
        let ids = [g.id, m.id];
        let mut st = Stack::default();
        st.add(g);
        st.add(m);
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let got = &stacks[&(2, 0)].layers;
        assert_eq!(got.iter().map(|l| l.filter.id()).collect::<Vec<_>>(), ["gaussian", "median"]);
        assert_eq!(got[0].params[0], Value::Num(3.5));
        assert_eq!((got[0].on, got[1].on), (true, false));
        assert!(got.iter().all(|l| !ids.contains(&l.id)), "a copy must not share results with the original");
    }

    #[test]
    fn hand_picked_spots_stay_behind_and_the_image_is_unchanged() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut b = layer("bragg", &a);
        b.params[0] = Value::Num(7.0);
        b.params[BRAGG_SPOTS] = Value::Weights(vec![12.0, -3.0]);
        let mut st = Stack::default();
        st.add(b);
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let l = &stacks[&(2, 0)].layers[0];
        assert_eq!(l.params[BRAGG_SPOTS], Value::Weights(vec![]));
        assert_eq!(l.params[0], Value::Num(7.0), "its radius is a setting and goes with it");
        assert_eq!(l.filter.summary(&l.params, &a), "none");
        assert!(l.on);
    }

    #[test]
    fn a_bragg_lattice_comes_along_switched_off_until_fit() {
        use fsb_engine::lattice::LatticeKind;
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut b = layer("bragg", &a);
        let spot = bragg::Object::spot([0.1, 0.0], true);
        let lattice = bragg::Object { id: 1, ..bragg::Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true) };
        b.params[BRAGG_SPOTS] = bragg::to_value(&[spot, lattice.clone()]);
        let mut st = Stack::default();
        st.add(b);
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let l = &stacks[&(2, 0)].layers[0];
        // Only the lattice, and the filter off until Fit puts it on this image's spots.
        assert_eq!(bragg::objects(&l.params[BRAGG_SPOTS]), vec![lattice]);
        assert!(!l.on);
    }

    #[test]
    fn strain_s_spots_come_along_switched_off_until_fit_and_its_reference_stays_behind() {
        use fsb_engine::layers::gpa;
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut s = layer("gpa", &a);
        s.params[gpa::SPOTS] = gpa::spots_value([[0.1, 0.0], [0.02, 0.12]]);
        s.params[gpa::REFERENCE] = Value::Weights(vec![0.1, 0.1, 0.5, 0.5]);
        s.params[gpa::MASK] = Value::Num(0.2);
        let mut st = Stack::default();
        st.add(s);
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let l = &stacks[&(2, 0)].layers[0];
        assert_eq!(gpa::spots(&l.params), Some([[0.1, 0.0], [0.02, 0.12]]));
        assert!(!l.on, "off until Fit puts them on this image's spots");
        assert_eq!(l.params[gpa::REFERENCE], Value::Weights(vec![]), "an area of the last image means nothing here");
        assert_eq!(l.params[gpa::MASK], Value::Num(0.2));
        // Without spots, it comes as it was: on, waiting for them to be picked.
        let (mut f, mut stacks) = following();
        let mut st = Stack::default();
        st.add(layer("gpa", &a));
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let l = &stacks[&(2, 0)].layers[0];
        assert!(gpa::spots(&l.params).is_none() && l.on);
    }

    #[test]
    fn a_slow_layer_arrives_waiting_and_says_so() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut st = Stack::default();
        st.add(layer("patch_pca", &a));
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let l = stacks[&(2, 0)].layers[0].clone();
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), false, false), Some("waiting"));
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), true, false), None, "once it has run");
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), false, true), None, "once Run has been pressed");
    }

    #[test]
    fn hand_picked_spots_are_still_there_when_you_come_back() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut b = layer("bragg", &a);
        b.params[BRAGG_SPOTS] = Value::Weights(vec![12.0, -3.0]);
        let mut st = Stack::default();
        let id = st.add(b);
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        // Spots picked on the second image too, then back to the first and on to the second.
        stacks.get_mut(&(2, 0)).unwrap().layers[0].params[BRAGG_SPOTS] = Value::Weights(vec![5.0, 6.0]);
        let t = Instant::now();
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        assert_eq!(stacks[&(1, 0)].layers[0].id, id);
        assert_eq!(stacks[&(1, 0)].layers[0].params[BRAGG_SPOTS], Value::Weights(vec![12.0, -3.0]));
        f.arrive(&mut stacks, (2, 0), &a, t, &never);
        assert_eq!(stacks[&(2, 0)].layers[0].params[BRAGG_SPOTS], Value::Weights(vec![5.0, 6.0]));
    }

    #[test]
    fn a_slow_layer_starts_after_a_second_and_stops_if_you_leave() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut st = Stack::default();
        st.add(layer("patch_pca", &a));
        stacks.insert((1, 0), st);
        let t = Instant::now();
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        f.arrive(&mut stacks, (2, 0), &a, t, &never);
        let layers = stacks[&(2, 0)].layers.clone();
        let id = layers[0].id;
        let unfinished = |_: u64| false;
        assert!(f.slow_due((2, 0), &layers, t + Duration::from_millis(900), &unfinished).is_empty());
        assert_eq!(f.slow_wait(&layers, t + Duration::from_millis(900)), Some(Duration::from_millis(100)));
        assert_eq!(f.slow_due((2, 0), &layers, t + SLOW_QUIET, &unfinished), [id]);
        assert!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 2, &unfinished).is_empty(), "started once");
        assert_eq!(f.slow_wait(&layers, t + SLOW_QUIET), None);
        // Away before it finished: it stops, and starts again on coming back.
        f.arrive(&mut stacks, (1, 0), &a, t + SLOW_QUIET * 2, &never);
        assert_eq!(f.take_leaving(), [id]);
        assert!(f.take_leaving().is_empty());
        f.arrive(&mut stacks, (2, 0), &a, t + SLOW_QUIET * 3, &never);
        assert_eq!(stacks[&(2, 0)].layers[0].id, id, "the same copy, not a new one");
        assert_eq!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 4, &unfinished), [id]);
        // One that has finished doesn't run again.
        f.arrive(&mut stacks, (1, 0), &a, t + SLOW_QUIET * 5, &never);
        f.arrive(&mut stacks, (2, 0), &a, t + SLOW_QUIET * 6, &never);
        assert!(f.slow_due((2, 0), &layers, t + SLOW_QUIET * 7, &|_| true).is_empty());
    }

    #[test]
    fn a_slow_layer_you_added_yourself_never_starts_by_itself() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut st = Stack::default();
        st.add(layer("patch_pca", &a));
        stacks.insert((1, 0), st);
        let t = Instant::now();
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        let layers = stacks[&(1, 0)].layers.clone();
        assert!(f.slow_due((1, 0), &layers, t + SLOW_QUIET * 2, &|_| false).is_empty());
    }

    #[test]
    fn an_image_with_its_own_stack_keeps_it() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let (mut one, mut two) = (Stack::default(), Stack::default());
        one.add(layer("gaussian", &a));
        let own = two.add(layer("median", &a));
        stacks.insert((1, 0), one);
        stacks.insert((2, 0), two);
        moved(&mut f, &mut stacks, &a, &a);
        assert_eq!(stacks[&(2, 0)].layers.len(), 1);
        assert_eq!(stacks[&(2, 0)].layers[0].id, own);
    }

    #[test]
    fn a_copy_follows_until_it_is_changed_or_run() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut st = Stack::default();
        st.add(layer("gaussian", &a));
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &a, &a);
        let t = Instant::now();
        // Back on the first image, with a new setting: the untouched copy takes it.
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        stacks.get_mut(&(1, 0)).unwrap().layers[0].params[0] = Value::Num(4.0);
        f.arrive(&mut stacks, (2, 0), &a, t, &never);
        assert_eq!(stacks[&(2, 0)].layers[0].params[0], Value::Num(4.0));
        // Changed by hand, it is that image's own.
        stacks.get_mut(&(2, 0)).unwrap().layers[0].params[0] = Value::Num(9.0);
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        f.arrive(&mut stacks, (2, 0), &a, t, &never);
        assert_eq!(stacks[&(2, 0)].layers[0].params[0], Value::Num(9.0));
            // A copy that has run keeps its result.
        {
            let (mut f, mut stacks) = following();
            let a = image(256, Some(0.02));
            let mut st = Stack::default();
            st.add(layer("patch_pca", &a));
            stacks.insert((1, 0), st);
            moved(&mut f, &mut stacks, &a, &a);
            let run = stacks[&(2, 0)].layers[0].id;
            let t = Instant::now();
            f.arrive(&mut stacks, (1, 0), &a, t, &never);
            stacks.get_mut(&(1, 0)).unwrap().layers[0].params[4] = Value::Num(5.0);
            f.arrive(&mut stacks, (2, 0), &a, t, &|id| id == run);
            assert_eq!(stacks[&(2, 0)].layers[0].id, run);
    
        }
            // Coming back to a copy with nothing new leaves it alone.
        {
            let (mut f, mut stacks) = following();
            let a = image(256, Some(0.02));
            let mut st = Stack::default();
            st.add(layer("patch_pca", &a));
            stacks.insert((1, 0), st);
            moved(&mut f, &mut stacks, &a, &a);
            let id = stacks[&(2, 0)].layers[0].id;
            let t = Instant::now();
            f.arrive(&mut stacks, (1, 0), &a, t, &never);
            f.arrive(&mut stacks, (2, 0), &a, t, &never);
            assert_eq!(stacks[&(2, 0)].layers[0].id, id);
    
        }
    }

    #[test]
    fn lengths_stay_physical_and_inside_the_new_image() {
        let (a, b) = (image(1024, Some(0.02)), image(512, Some(0.05)));
        let mut fft = layer("fft", &a);
        fft.params[2] = Value::Num(0.4);
        fft.params[3] = Value::Num(20.0);
        let (c, _) = carried_layer(&fft, &a, &b, false);
        assert!((c.params[2].num() - 0.4).abs() < 1e-9, "the same nm on another magnification");
        // 20 nm is wider than this image's 25.6 nm? It fits, and stays.
        assert!((c.params[3].num() - 20.0).abs() < 1e-9);
        // A feature larger than the new image comes down to its largest setting.
        let small = image(128, Some(0.02));
        let (d, _) = carried_layer(&fft, &a, &small, false);
        assert!((d.params[3].num() - 128.0 * 0.02).abs() < 1e-9);
        // Below two of the new pixels comes up to two.
        let coarse = image(512, Some(0.5));
        let (e, _) = carried_layer(&fft, &a, &coarse, false);
        assert!((e.params[2].num() - 1.0).abs() < 1e-9);
            // A length in another unit is converted.
        {
            let a = image(1024, Some(0.02));
            let mut b = image(1024, Some(0.2));
            b.unit = "Å".into();
            let mut fft = layer("fft", &a);
            fft.params[2] = Value::Num(0.5);
            let (c, _) = carried_layer(&fft, &a, &b, false);
            assert!((c.params[2].num() - 5.0).abs() < 1e-9, "0.5 nm is 5 Å: {}", c.params[2].num());
    
        }
            // Without a calibration a length keeps its pixels.
        {
            let (a, b) = (image(1024, Some(0.02)), image(1024, None));
            let mut fft = layer("fft", &a);
            fft.params[2] = Value::Num(0.2);
            let (c, _) = carried_layer(&fft, &a, &b, false);
            assert!((c.params[2].num() - 10.0).abs() < 1e-9);
            let (back, _) = carried_layer(&c, &b, &a, false);
            assert!((back.params[2].num() - 0.2).abs() < 1e-9);
    
        }
    }

    #[test]
    fn a_setting_left_automatic_is_worked_out_for_the_new_image() {
        let (a, b) = (image(2048, Some(0.02)), image(512, Some(0.1)));
        let l = layer("clahe", &a);
        let (c, _) = carried_layer(&l, &a, &b, false);
        assert_eq!(c.params[0], Layer::new(l.filter.clone(), &b).params[0]);
        // Patch-PCA's settings are Auto: they stay Auto.
        let p = layer("patch_pca", &a);
        let (q, _) = carried_layer(&p, &a, &b, false);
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
        {
            let (a, b) = (timed(None, None), timed(None, None));
            let mut l = layer("mains", &a);
            l.params[5] = Value::Num(12.0);
            let (c, _) = carried_layer(&l, &a, &b, false);
            assert_eq!(c.params[5], Value::Num(12.0));
            let (d, _) = carried_layer(&l, &a, &timed(Some(3e-6), None), false);
            assert!((d.params[5].num() - 3.0).abs() < 1e-9, "a recorded time wins");
    
        }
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
    fn a_layer_this_image_cannot_run_is_off_and_comes_back_on_the_next_that_can() {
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
    fn the_row_says_when_a_layer_is_off_because_of_the_image() {
        let (mut f, mut stacks) = following();
        let (two, one) = (channels(&["HAADF", "BF"]), channels(&["HAADF"]));
        let mut st = Stack::default();
        st.add(layer("channel_mix", &two));
        stacks.insert((1, 0), st);
        moved(&mut f, &mut stacks, &two, &one);
        let l = stacks[&(2, 0)].layers[0].clone();
        assert!(!l.on);
        assert_eq!(f.row_note(l.id, l.on, l.filter.slow(), false, false), Some("off: can't run here"));
    }

    #[test]
    fn nothing_starts_until_the_image_has_stayed_on_screen() {
        let (mut f, mut stacks) = following();
        let a = image(64, None);
        let t = Instant::now();
        f.arrive(&mut stacks, (1, 0), &a, t, &never);
        assert!(f.passing(t, false));
        assert!(f.passing(t + QUIET / 2, false));
        assert!(!f.passing(t + QUIET, false));
        assert!(f.passing(t + QUIET * 5, true), "a held key keeps it waiting");
            // A video's whole run waits until you stay on it.
        {
            let (mut f, mut stacks) = following();
            let t = Instant::now();
            f.arrive(&mut stacks, (1, 0), &image(64, None), t, &never);
            assert!(f.video_waits(t + VIDEO_QUIET / 2));
            assert!(!f.video_waits(t + VIDEO_QUIET));
            f.on = false;
            assert!(!f.video_waits(t), "with the option off a video starts as it always has");
    
        }
    }

    #[test]
    fn every_filter_keeps_valid_settings_on_every_kind_of_image() {
        let images = [image(16, None), image(4096, Some(0.008)), image(333, Some(1.5)), channels(&["A", "B", "C"]), timed(Some(5e-6), Some(true))];
        for f in Registry::builtin().filters {
            for a in &images {
                for b in &images {
                    let l = Layer::new(f.clone(), a);
                    let (c, _) = carried_layer(&l, a, b, false);
                    let defs = f.params(b);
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

    /// What the window does before an arrival: says which of the two images have a graph.
    fn arrive_at(f: &mut Follow, stacks: &mut HashMap<ImageId, Stack>, to: ImageId, info: &ImageInfo, graphs: &[ImageId]) {
        if let Some(left) = f.last_image() {
            f.mark_graph(left, graphs.contains(&left));
        }
        f.mark_graph(to, graphs.contains(&to));
        f.arrive(stacks, to, info, Instant::now(), &never);
    }

    #[test]
    fn lines_are_neither_copied_onto_a_graph_nor_from_one() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let (b, c, d) = ((1, 0), (2, 0), (3, 0));
        let mut st = Stack::default();
        st.add(layer("gaussian", &a));
        stacks.insert(b, st);
        arrive_at(&mut f, &mut stacks, b, &a, &[c]);
        // Arriving at a file with a graph copies no lines onto it.
        arrive_at(&mut f, &mut stacks, c, &a, &[c]);
        assert!(!stacks.contains_key(&c));
        // Leaving it, nothing is copied from it: the next file is given what the window carries
        // (the graph), not lines.
        arrive_at(&mut f, &mut stacks, d, &a, &[c]);
        assert!(!stacks.contains_key(&d));
    }

    #[test]
    fn nothing_changes_for_lines_when_no_graph_is_told() {
        let (mut f, mut stacks) = following();
        let a = image(256, Some(0.02));
        let mut st = Stack::default();
        st.add(layer("gaussian", &a));
        stacks.insert((1, 0), st);
        arrive_at(&mut f, &mut stacks, (1, 0), &a, &[]);
        arrive_at(&mut f, &mut stacks, (2, 0), &a, &[]);
        assert_eq!(stacks[&(2, 0)].layers.len(), 1);
        assert!(f.source(&None, (3, 0)).is_none());
    }

    #[test]
    fn a_graph_is_carried_only_with_the_option_on_and_to_another_file() {
        let a = image(256, Some(0.02));
        let mut f = Follow::new();
        let (mut stacks, never) = (HashMap::new(), never);
        f.mark_graph((1, 0), true);
        f.arrive(&mut stacks, (1, 0), &a, Instant::now(), &never);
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
        let mut stacks = HashMap::new();
        // An image file with a graph, then a 4D file with one, then an image file reached again.
        f.mark_graph((1, 0), true);
        f.mark_graph((2, 0), true);
        f.arrive(&mut stacks, (1, 0), &a, Instant::now(), &never);
        f.left_as((1, 0), None);
        f.arrive(&mut stacks, (2, 0), &a, Instant::now(), &never);
        f.left_as((2, 0), Some("4D scan".into()));
        f.arrive(&mut stacks, (3, 0), &a, Instant::now(), &never);
        assert_eq!(f.source(&None, (3, 0)).map(|s| s.0), Some((1, 0)), "an image gets the image file's");
        assert_eq!(f.source(&Some("4D scan".into()), (3, 0)).map(|s| s.0), Some((2, 0)));
        assert!(f.source(&Some("EELS core-loss".into()), (3, 0)).is_none(), "nothing was left looking at that");
        // A file left that has no graph carries nothing of that kind on, and nothing of another.
        f.mark_graph((3, 0), false);
        f.left_as((3, 0), None);
        assert!(f.source(&None, (4, 0)).is_none());
        assert_eq!(f.source(&Some("4D scan".into()), (4, 0)).map(|s| s.0), Some((2, 0)));
    }

    /// A recipe with one box of this filter on the file's first channel.
    fn recipe_with(id: &str, info: &ImageInfo) -> Recipe {
        use fsb_engine::graph::{FileSpec, Graph, OutRef};
        let (mut g, f) = Graph::of_file(FileSpec::Follow);
        g.add_chain(OutRef::new(f, "HAADF"), &[layer(id, info)]);
        Recipe::new(g)
    }

    #[test]
    fn filters_a_file_has_are_its_own_unless_they_are_a_copy_left_as_it_was() {
        let a = image(256, Some(0.02));
        let mut f = Follow::new();
        let lists = HashMap::new();
        let to = (2, 0);
        let bare = Recipe::new(fsb_engine::graph::Graph::of_file(fsb_engine::graph::FileSpec::Follow).0);
        // Nothing, or a file box alone: nothing of its own.
        assert!(!f.keeps_own(to, None, &lists, &never));
        assert!(!f.keeps_own(to, Some(&bare), &lists, &never));
        // Lines of another channel of the file are its own.
        let lines = recipe_with("median", &a);
        assert!(f.keeps_own(to, Some(&lines), &lists, &never));
        // A graph is its own until it is one that was carried and has not been changed.
        f.mark_graph(to, true);
        assert!(f.keeps_own(to, Some(&lines), &lists, &never));
        f.took_graph(2, lines.fingerprint(), &[], &[]);
        assert!(!f.keeps_own(to, Some(&lines), &lists, &never));
        let changed = recipe_with("gaussian", &a);
        assert!(f.keeps_own(to, Some(&changed), &lists, &never));
    }

    #[test]
    fn a_carried_copy_is_replaced_until_it_is_changed_and_a_file_with_filters_of_its_own_keeps_them() {
        let a = image(256, Some(0.02));
        let f = Follow::new();
        let to = (2, 0);
        let recipe = recipe_with("median", &a);
        // Lines: a copy left as it was is replaced; changed, or run, it is kept.
        let mut st = Stack::default();
        st.add(layer("median", &a));
        let mut copy = Follow::new();
        copy.copies.insert(to, fingerprint(&st.layers));
        let lists = HashMap::from([(to, st.clone())]);
        assert!(!copy.keeps_own(to, Some(&recipe), &lists, &never));
        assert!(copy.keeps_own(to, Some(&recipe), &lists, &|_| true), "run");
        let mut edited = st.clone();
        edited.layers[0].params[0] = Value::Num(9.0);
        assert!(copy.keeps_own(to, Some(&recipe), &HashMap::from([(to, edited)]), &never), "changed");
        // Lines the file made itself, with no copy on record, are kept.
        assert!(f.keeps_own(to, Some(&recipe), &lists, &never));
        // A graph carried to it, left as it was, is replaced; after one edit it is kept.
        let mut g = Follow::new();
        g.mark_graph(to, true);
        g.took_graph(2, recipe.fingerprint(), &[], &[]);
        assert!(!g.keeps_own(to, Some(&recipe), &HashMap::new(), &never));
        assert!(g.keeps_own(to, Some(&recipe_with("gaussian", &a)), &HashMap::new(), &never));
        // A graph the file had before any carry is kept.
        let mut own = Follow::new();
        own.mark_graph(to, true);
        assert!(own.keeps_own(to, Some(&recipe), &HashMap::new(), &never));
    }

    #[test]
    fn a_carried_graph_remembers_the_boxes_that_wait_and_the_ones_that_cannot_run() {
        let a = image(256, Some(0.02));
        let mut f = Follow::new();
        let r = recipe_with("patch_pca", &a);
        let slow = r.graph().nodes().iter().find(|n| matches!(n.what, What::Box(_))).unwrap().id;
        f.took_graph(2, r.fingerprint(), &[BoxId(7)], &[slow]);
        assert!(f.parked_boxes().contains(&BoxId(7)));
        assert_eq!(f.row_note(7, false, false, false, false), Some("off: can't run here"));
        assert_eq!(f.row_note(slow.0, true, true, false, false), Some("waiting"));
    }
}
