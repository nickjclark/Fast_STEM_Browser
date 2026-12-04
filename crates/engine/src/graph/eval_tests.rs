//! Tests of working out a graph, on graphs a list of layers can't make.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::*;
use crate::filters::{FilterError, ImageInfo, ParamDef, Params, Plane, Quality, Stop, Value};

/// Files held in memory: each file's outputs by name, every pixel of one value.
struct Held(Vec<(u64, &'static str, usize, f32)>);

impl Files for Held {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let image = |&(_, name, w, _): &(u64, &'static str, usize, f32)| {
            let info = ImageInfo { w, h: w, scale: Some(1.0), unit: "nm".into(), ..Default::default() };
            (OutputDef { key: name.into(), name: name.into(), kind: DataKind::Image }, Shape::Image { info, frames: 1, values: Values::counts() })
        };
        self.0.iter().filter(|f| f.0 == file.key).map(image).collect()
    }
    fn image(&self, file: &FileId, output: &str, _: usize) -> Result<Plane, String> {
        let f = self.0.iter().find(|f| f.0 == file.key && f.1 == output).ok_or("no such image")?;
        Ok(Plane::new(f.2, f.2, vec![f.3; f.2 * f.2]))
    }
}

/// The outputs each run of a test box was asked for.
type Log = Arc<Mutex<Vec<Vec<bool>>>>;

/// A box for tests: each output is made pixel by pixel from the inputs' pixels and the first
/// setting, by `each(output, pixels, setting)`.
struct PerPixel {
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    main: Option<usize>,
    each: fn(usize, &[f32], f32) -> f32,
    fails: bool,
    log: Log,
}

impl BoxDef for PerPixel {
    fn id(&self) -> &'static str {
        "per_pixel"
    }
    fn name(&self) -> &'static str {
        "Per pixel"
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn inputs(&self) -> Vec<InputDef> {
        self.inputs.iter().map(|key| InputDef { key, name: key, kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }).collect()
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        self.outputs.iter().map(|key| OutputDef { key: key.to_string(), name: key.to_string(), kind: DataKind::Image }).collect()
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let first = inputs.first().and_then(|w| w.first()).map_or(Shape::Unknown(DataKind::Image), |f| f.shape.clone());
        vec![first; self.outputs.len()]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        self.log.lock().unwrap().push(job.wanted.to_vec());
        if self.fails {
            return Err(FilterError::Msg("it is broken".into()));
        }
        let images: Vec<&Image> = job.inputs.iter().filter_map(|w| if let In::One(Data::Image(i)) = &w.first()?.data { Some(i) } else { None }).collect();
        let first = images[0];
        // Sums on pixels need images of one full size.
        if images.iter().any(|i| (i.info.w, i.info.h) != (first.info.w, first.info.h) || (i.w, i.h) != (first.w, first.h)) {
            return Err(FilterError::Msg("sizes differ".into()));
        }
        let by = job.v.first().map_or(0.0, |v| v.num()) as f32;
        let make = |o: usize| {
            let data: Vec<f32> = (0..first.w * first.h).map(|k| (self.each)(o, &images.iter().map(|i| i.data[k]).collect::<Vec<f32>>(), by)).collect();
            Data::Image(Image { data: data.into(), ..first.clone() })
        };
        Ok(job.wanted.iter().enumerate().map(|(o, wanted)| wanted.then(|| make(o))).collect())
    }
    fn main_input(&self) -> Option<usize> {
        self.main
    }
    fn reach(&self, _: &Params, _: &[Vec<Feed>]) -> Option<usize> {
        Some(0)
    }
}

/// A graph being built, with its files.
struct Built {
    graph: Graph,
    files: Arc<dyn Files>,
}

impl Built {
    /// One file box for each file number in `files`, in order.
    fn new(files: Vec<(u64, &'static str, usize, f32)>) -> (Built, Vec<BoxId>) {
        let mut keys: Vec<u64> = files.iter().map(|f| f.0).collect();
        keys.dedup();
        let mut graph = Graph::default();
        let mut ids = Vec::new();
        for key in keys {
            let node = Node::new(What::File(FileSpec::Fixed(FileId { key, path: PathBuf::new(), version: 0 })), Vec::new());
            ids.push(node.id);
            graph.add(node);
        }
        (Built { graph, files: Arc::new(Held(files)) }, ids)
    }

    /// A box with its first setting, wired from `from`, input by input.
    fn add(&mut self, def: PerPixel, by: f64, from: &[OutRef]) -> (BoxId, Log) {
        let (log, inputs) = (def.log.clone(), def.inputs);
        let node = Node::new(What::Box(Arc::new(def)), vec![Value::Num(by)]);
        let id = node.id;
        self.graph.add(node);
        for (from, input) in from.iter().zip(inputs) {
            self.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input }).unwrap();
        }
        (id, log)
    }

    /// Its input plus the setting.
    fn plus(&mut self, by: f64, from: &OutRef) -> (BoxId, Log) {
        self.add(PerPixel { inputs: &["image"], outputs: &["out"], main: Some(0), each: |_, x, by| x[0] + by, fails: false, log: Log::default() }, by, std::slice::from_ref(from))
    }

    /// Three images in, a + 10 b + 100 c out: a box that joins, with no main input.
    fn mix(&mut self, from: &[OutRef; 3]) -> BoxId {
        self.add(PerPixel { inputs: &["a", "b", "c"], outputs: &["out"], main: None, each: |_, x, _| x[0] + 10.0 * x[1] + 100.0 * x[2], fails: false, log: Log::default() }, 0.0, from).0
    }

    /// One picture of these asks, with the settings settled.
    fn request(&self, asks: Vec<Asked>, on_screen: Option<OnScreen>) -> Request {
        Request { graph: Arc::new(self.graph.clone()), files: self.files.clone(), following: None, pictures: vec![Picture { asks, frame: 0, on_screen }], settled: true }
    }
}

fn out(node: BoxId) -> OutRef {
    OutRef::new(node, "out")
}

fn engine() -> Engine {
    Engine::new(1 << 30, Box::new(|| {}))
}

/// The first results that `ok` takes.
fn wait(e: &Engine, ok: impl Fn(&Results) -> bool) -> Results {
    let t = Instant::now();
    loop {
        if let Some(r) = e.poll().filter(&ok) {
            return r;
        }
        assert!(t.elapsed() < Duration::from_secs(120), "gave up waiting for results that fit");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Each of `n` asks is there, finished.
fn all_full(n: usize) -> impl Fn(&Results) -> bool {
    move |r| r.shown.len() == n && r.shown.iter().all(|s| s.full)
}

fn image(s: &Shown) -> &Image {
    match &s.data {
        Ok(Data::Image(i)) => i,
        Ok(_) => panic!("not an image"),
        Err(a) => panic!("absent: {a:?}"),
    }
}

fn value(s: &Shown) -> f32 {
    image(s).data[0]
}

fn absent(s: &Shown) -> Option<&Absent> {
    s.data.as_ref().err()
}

#[test]
fn two_branches_off_one_channel_come_at_the_same_level_and_part() {
    let (mut b, files) = Built::new(vec![(1, "A", 2048, 10.0)]);
    let channel = OutRef::new(files[0], "A");
    let (one, two) = (b.plus(1.0, &channel).0, b.plus(2.0, &channel).0);
    let e = engine();
    // Zoomed in: the part on screen first, the same part of both.
    let mut r = b.request(vec![Asked::Output(out(one)), Asked::Output(out(two))], Some(OnScreen { x0: 100.0, y0: 100.0, x1: 400.0, y1: 300.0 }));
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 2);
    assert!(quick.shown.iter().all(|s| !s.full));
    let (p, q) = (image(&quick.shown[0]), image(&quick.shown[1]));
    assert_eq!((p.part, p.w, p.h), (q.part, q.w, q.h));
    assert!(p.part.step == 1 && p.part.rect[0] <= 100 && p.part.rect[2] >= 400 && p.w < 2048, "{:?}", p.part);
    assert_eq!((value(&quick.shown[0]), value(&quick.shown[1])), (11.0, 12.0));
    let full = wait(&e, all_full(2));
    assert_eq!((image(&full.shown[0]).w, value(&full.shown[0]), value(&full.shown[1])), (2048, 11.0, 12.0));
    assert_eq!(full.content, quick.content);
}

#[test]
fn a_box_joins_three_inputs() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0), (2, "B", 64, 20.0)]);
    let (a, other) = (OutRef::new(files[0], "A"), OutRef::new(files[1], "B"));
    let (plus, plus_log) = b.plus(1.0, &a);
    let mix = b.mix(&[a.clone(), out(plus), other]);
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(mix))], None));
    let r = wait(&e, all_full(1));
    assert_eq!(value(&r.shown[0]), 10.0 + 10.0 * 11.0 + 100.0 * 20.0);
    assert!(r.boxes.is_empty(), "{:?}", r.boxes);
    assert_eq!(plus_log.lock().unwrap().len(), 1);
}

#[test]
fn only_the_output_asked_for_is_worked_out() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0)]);
    let two = PerPixel { inputs: &["image"], outputs: &["plus", "times"], main: Some(0), each: |o, x, by| if o == 0 { x[0] + by } else { x[0] * by }, fails: false, log: Log::default() };
    let (id, log) = b.add(two, 3.0, &[OutRef::new(files[0], "A")]);
    let e = engine();
    e.submit(b.request(vec![Asked::Output(OutRef::new(id, "times"))], None));
    assert_eq!(value(&wait(&e, all_full(1)).shown[0]), 30.0);
    assert_eq!(*log.lock().unwrap(), vec![vec![false, true]]);
    // Both asked for: one run makes the one that is missing.
    e.submit(b.request(vec![Asked::Output(OutRef::new(id, "plus")), Asked::Output(OutRef::new(id, "times"))], None));
    let r = wait(&e, all_full(2));
    assert_eq!((value(&r.shown[0]), value(&r.shown[1])), (13.0, 30.0));
    assert_eq!(*log.lock().unwrap(), vec![vec![false, true], vec![true, false]]);
    // An output the box doesn't have.
    e.submit(b.request(vec![Asked::Output(OutRef::new(id, "none"))], None));
    assert_eq!(absent(&wait(&e, all_full(1)).shown[0]), Some(&Absent::NoInput { because: id }));
}

#[test]
fn two_requests_share_what_is_kept() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0)]);
    let (first, first_log) = b.plus(1.0, &OutRef::new(files[0], "A"));
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(first))], None));
    let r = wait(&e, all_full(1));
    assert!(!r.shown[0].cached);
    // Another graph with the same box on the same file, and one more after it.
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0)]);
    let (again, again_log) = b.plus(1.0, &OutRef::new(files[0], "A"));
    let (second, second_log) = b.plus(5.0, &out(again));
    e.submit(b.request(vec![Asked::Output(out(second)), Asked::Output(out(again))], None));
    let r2 = wait(&e, all_full(2));
    assert_eq!((value(&r2.shown[0]), value(&r2.shown[1])), (16.0, 11.0));
    assert_eq!((first_log.lock().unwrap().len(), again_log.lock().unwrap().len(), second_log.lock().unwrap().len()), (1, 0, 1));
    assert_eq!(r2.shown[1].key, r.shown[0].key, "the same result has the same name");
    // Asked again: taken from what is kept, and nothing runs.
    e.submit(b.request(vec![Asked::Output(out(second))], None));
    assert!(wait(&e, all_full(1)).shown[0].cached);
    assert_eq!(second_log.lock().unwrap().len(), 1);
    // The part on screen is not part of what identifies a request; what is asked for is.
    let content = |asks: Vec<Asked>, on_screen| content_of(b.request(asks, on_screen));
    let view = Some(OnScreen { x0: 0.0, y0: 0.0, x1: 9.0, y1: 9.0 });
    assert_eq!(content(vec![Asked::Output(out(second))], None), content(vec![Asked::Output(out(second))], view));
    assert_ne!(content(vec![Asked::Output(out(second))], None), content(vec![Asked::Output(out(again))], None));
}

#[test]
fn a_join_of_images_of_one_size_has_a_quick_result_and_of_two_sizes_fails() {
    let (mut b, files) = Built::new(vec![(1, "A", 2048, 10.0), (1, "B", 2048, 20.0), (2, "C", 1024, 30.0)]);
    let (a, same, smaller) = (OutRef::new(files[0], "A"), OutRef::new(files[0], "B"), OutRef::new(files[1], "C"));
    let mix = b.mix(&[a.clone(), same.clone(), a.clone()]);
    let e = engine();
    // Zoomed out: the whole of it, reduced.
    let mut r = b.request(vec![Asked::Output(out(mix))], None);
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let p = image(&quick.shown[0]);
    assert!(!quick.shown[0].full && p.part.step >= 2 && p.w < 2048 && p.part.rect == [0, 0, 2048, 2048], "{:?}", p.part);
    assert_eq!(value(&quick.shown[0]), 10.0 + 200.0 + 1000.0);
    assert_eq!(image(&wait(&e, all_full(1)).shown[0]).w, 2048);
    // Zoomed in, on another join so that nothing is kept: the part on screen at full size.
    let mix = b.mix(&[same.clone(), a.clone(), a.clone()]);
    let mut r = b.request(vec![Asked::Output(out(mix))], Some(OnScreen { x0: 500.0, y0: 500.0, x1: 600.0, y1: 600.0 }));
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let p = image(&quick.shown[0]);
    assert!(!quick.shown[0].full && p.part.step == 1 && p.w < 2048 && p.part.rect[0] <= 500 && p.part.rect[2] >= 600, "{:?}", p.part);
    wait(&e, all_full(1));
    // Two sizes: never the part on screen, and the box says the sizes differ.
    let mix = b.mix(&[a, same, smaller]);
    let mut r = b.request(vec![Asked::Output(out(mix))], Some(OnScreen { x0: 500.0, y0: 500.0, x1: 600.0, y1: 600.0 }));
    r.settled = false;
    e.submit(r);
    let r = wait(&e, all_full(1));
    assert_eq!(absent(&r.shown[0]), Some(&Absent::Failed("sizes differ".into())));
    assert_eq!(r.boxes, vec![BoxState { node: mix, error: Some("sizes differ".into()), note: None, passed: false }]);
}

#[test]
fn a_box_that_fails_with_nothing_to_pass_on_is_absent_and_so_is_what_reads_it() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0)]);
    let a = OutRef::new(files[0], "A");
    let broken = PerPixel { inputs: &["image"], outputs: &["out"], main: None, each: |_, x, _| x[0], fails: true, log: Log::default() };
    let (broken, broken_log) = b.add(broken, 0.0, std::slice::from_ref(&a));
    let (reader, reader_log) = b.plus(1.0, &out(broken));
    // One that fails with a main input passes it on; and a box with its input left without a wire.
    // (Another setting, as a result is named by its box's kind and settings, which are all the
    // test boxes differ by for the engine.)
    let passes = PerPixel { inputs: &["image"], outputs: &["out"], main: Some(0), each: |_, x, _| x[0], fails: true, log: Log::default() };
    let (passes, _) = b.add(passes, 1.0, std::slice::from_ref(&a));
    let (unwired, _) = b.add(PerPixel { inputs: &["image"], outputs: &["out"], main: Some(0), each: |_, x, _| x[0], fails: false, log: Log::default() }, 0.0, &[]);
    let e = engine();
    let asks = vec![Asked::Output(out(broken)), Asked::Output(out(reader)), Asked::Output(out(passes)), Asked::Output(out(unwired))];
    e.submit(b.request(asks.clone(), None));
    let r = wait(&e, all_full(4));
    assert_eq!(absent(&r.shown[0]), Some(&Absent::Failed("it is broken".into())));
    assert_eq!(absent(&r.shown[1]), Some(&Absent::NoInput { because: broken }));
    assert_eq!(value(&r.shown[2]), 10.0);
    assert_eq!(absent(&r.shown[3]), Some(&Absent::NoInput { because: unwired }));
    let state = |id: BoxId| r.boxes.iter().find(|s| s.node == id).cloned();
    assert_eq!(state(broken), Some(BoxState { node: broken, error: Some("it is broken".into()), note: None, passed: false }));
    assert_eq!(state(passes), Some(BoxState { node: passes, error: Some("it is broken".into()), note: None, passed: true }));
    assert_eq!((state(reader), reader_log.lock().unwrap().len()), (None, 0));
    // Asked again, the failure is remembered: the box is not run again.
    e.submit(b.request(asks[..2].to_vec(), None));
    wait(&e, all_full(2));
    assert_eq!(broken_log.lock().unwrap().len(), 1);
}

#[test]
fn a_difference_is_the_first_minus_the_second_and_needs_one_size() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0), (2, "C", 32, 30.0)]);
    let (a, smaller) = (OutRef::new(files[0], "A"), OutRef::new(files[1], "C"));
    let (plus, _) = b.plus(3.0, &a);
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(plus)), Asked::Output(a.clone()), Asked::Difference(out(plus), a.clone()), Asked::Difference(a.clone(), smaller)], None));
    let r = wait(&e, all_full(4));
    assert_eq!((value(&r.shown[0]), value(&r.shown[1]), value(&r.shown[2])), (13.0, 10.0, 3.0));
    assert!(r.shown[2].stats.is_some() && r.shown[2].key != r.shown[0].key);
    assert_eq!(absent(&r.shown[3]), Some(&Absent::Failed("sizes differ".into())));
    // What a filter removed is its input minus its result: nothing, of an image of one value.
    let def = Boxes::builtin().get("gaussian").unwrap();
    let node = Node::new(What::Box(def.clone()), def.params(&[]).into_iter().map(|d| d.default).collect());
    let blur = node.id;
    b.graph.add(node);
    b.graph.connect(a, DataKind::Image, InRef { node: blur, input: FilterBox::IMAGE }).unwrap();
    e.submit(b.request(vec![Asked::Output(OutRef::new(blur, REMOVED))], None));
    assert!(value(&wait(&e, all_full(1)).shown[0]).abs() < 1e-3);
    // The test box has none.
    e.submit(b.request(vec![Asked::Output(OutRef::new(plus, REMOVED))], None));
    assert_eq!(absent(&wait(&e, all_full(1)).shown[0]), Some(&Absent::NoInput { because: plus }));
}

impl Built {
    /// A request for small pictures of these outputs, each at frame 0.
    fn small_request(&self, small: Vec<(OutRef, u32)>) -> SmallRequest {
        SmallRequest { graph: Arc::new(self.graph.clone()), files: self.files.clone(), following: None, small: small.into_iter().map(|(o, px)| (o, 0, px)).collect() }
    }
}

/// The small pictures made so far, once `ok` takes them.
fn wait_small(e: &Engine, ok: impl Fn(&[(OutRef, u64, Image)]) -> bool) -> Vec<(OutRef, u64, Image)> {
    let t = Instant::now();
    loop {
        if let Some(r) = e.poll_small().filter(|r| ok(r)) {
            return r;
        }
        assert!(t.elapsed() < Duration::from_secs(120), "gave up waiting for small pictures that fit");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_small_picture_fits_its_size_and_is_named_by_the_full_result() {
    let (mut b, files) = Built::new(vec![(1, "A", 2048, 10.0)]);
    let (plus, _) = b.plus(1.0, &OutRef::new(files[0], "A"));
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(plus))], None));
    e.submit_small(b.small_request(vec![(out(plus), 96)]));
    let r = wait(&e, all_full(1));
    let small = wait_small(&e, |s| !s.is_empty());
    let (o, name, small) = &small[0];
    assert!(*o == out(plus) && small.w <= 96 && small.w >= 48 && small.data[0] == 11.0, "{}", small.w);
    // It comes with the name of the result it is of: the full result's own.
    assert_eq!(*name, r.shown[0].key);
}

#[test]
fn small_pictures_come_without_a_picture_and_one_by_one() {
    let (mut b, files) = Built::new(vec![(1, "A", 256, 10.0)]);
    let (one, _) = b.plus(1.0, &OutRef::new(files[0], "A"));
    let (two, _) = b.plus(2.0, &OutRef::new(files[0], "A"));
    let e = engine();
    e.submit_small(b.small_request(vec![(out(one), 64), (out(two), 64)]));
    let made = wait_small(&e, |s| s.len() == 2);
    assert_eq!((made[0].0.clone(), made[1].0.clone()), (out(one), out(two)));
    assert_eq!((made[0].2.data[0], made[1].2.data[0]), (11.0, 12.0));
}

#[test]
fn a_new_ask_is_answered_while_the_small_pictures_are_held() {
    static GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let (mut b, files) = Built::new(vec![(1, "A", 256, 10.0)]);
    let a = OutRef::new(files[0], "A");
    let (held, _) = b.add(PerPixel { inputs: &["image"], outputs: &["out"], main: Some(0), each: |_, x, by| { while GATE.load(std::sync::atomic::Ordering::Relaxed) { std::thread::sleep(Duration::from_millis(1)); } x[0] + by }, fails: false, log: Log::default() }, 1.0, std::slice::from_ref(&a));
    let (plus, _) = b.plus(2.0, &a);
    GATE.store(true, std::sync::atomic::Ordering::Relaxed);
    let e = engine();
    e.submit_small(b.small_request(vec![(out(held), 64)]));
    std::thread::sleep(Duration::from_millis(200));
    e.submit(b.request(vec![Asked::Output(out(plus))], None));
    let r = wait(&e, all_full(1));
    assert_eq!(value(&r.shown[0]), 12.0);
    assert!(e.poll_small().is_none());
    GATE.store(false, std::sync::atomic::Ordering::Relaxed);
    let made = wait_small(&e, |s| !s.is_empty());
    assert_eq!(made[0].2.data[0], 11.0);
}

#[test]
fn a_changed_small_list_runs_no_box_again_and_a_kept_result_runs_none() {
    let (mut b, files) = Built::new(vec![(1, "A", 256, 10.0)]);
    let (plus, log) = b.plus(1.0, &OutRef::new(files[0], "A"));
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(plus))], None));
    wait(&e, all_full(1));
    let runs = log.lock().unwrap().len();
    // The full result is kept: a small picture of it runs nothing.
    e.submit_small(b.small_request(vec![(out(plus), 64)]));
    wait_small(&e, |s| s.len() == 1);
    // Another list: again nothing.
    e.submit_small(b.small_request(vec![(out(plus), 32)]));
    let made = wait_small(&e, |s| s.len() == 1);
    assert!(made[0].2.w <= 32);
    assert_eq!(log.lock().unwrap().len(), runs);
}

#[test]
fn a_small_pictures_name_changes_when_a_setting_behind_it_does() {
    let (mut b, files) = Built::new(vec![(1, "A", 256, 10.0)]);
    let (plus, _) = b.plus(1.0, &OutRef::new(files[0], "A"));
    // Each asked of an engine of its own, which has nothing kept.
    let name = |b: &Built| {
        let e = engine();
        e.submit_small(b.small_request(vec![(out(plus), 64)]));
        wait_small(&e, |s| !s.is_empty())[0].1
    };
    let first = name(&b);
    assert_eq!(name(&b), first, "the same graph gives the same name");
    b.graph.set(plus, vec![Value::Num(5.0)]);
    assert_ne!(name(&b), first);
}

const SIDE: usize = 4;

/// A pixel of a series held by [`Movies`]: the file's own value, 100 for each frame before it,
/// and its place in the frame.
fn pixel(base: f32, frame: usize, at: usize) -> f32 {
    base + 100.0 * frame as f32 + at as f32
}

/// One frame of a series held by [`Movies`].
fn frame_of(base: f32, frame: usize) -> Vec<f32> {
    (0..SIDE * SIDE).map(|at| pixel(base, frame, at)).collect()
}

/// Series held in memory: each file's one output by name, how many frames it has and its value.
struct Movies(Vec<(u64, &'static str, usize, f32)>);

impl Files for Movies {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let image = |&(_, name, frames, _): &(u64, &'static str, usize, f32)| {
            let info = ImageInfo { w: SIDE, h: SIDE, scale: Some(1.0), unit: "nm".into(), ..Default::default() };
            (OutputDef { key: name.into(), name: name.into(), kind: DataKind::Image }, Shape::Image { info, frames, values: Values::counts() })
        };
        self.0.iter().filter(|f| f.0 == file.key).map(image).collect()
    }
    fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<Plane, String> {
        let f = self.0.iter().find(|f| f.0 == file.key && f.1 == output).ok_or("no such image")?;
        assert!(frame < f.2, "frame {frame} asked of a file with {}", f.2);
        Ok(Plane::new(SIDE, SIDE, frame_of(f.3, frame)))
    }
}

/// A graph with a file box for each series, and each one's output.
fn movies(files: Vec<(u64, &'static str, usize, f32)>) -> (Built, Vec<OutRef>) {
    let mut graph = Graph::default();
    let mut outs = Vec::new();
    for f in &files {
        let node = Node::new(What::File(FileSpec::Fixed(FileId { key: f.0, path: PathBuf::new(), version: 0 })), Vec::new());
        outs.push(OutRef::new(node.id, f.1));
        graph.add(node);
    }
    (Built { graph, files: Arc::new(Movies(files)) }, outs)
}

/// The `Job::frame` of each run of a [`Framed`] box.
type FrameLog = Arc<Mutex<Vec<usize>>>;

/// A box for tests that goes with frames in a way no filter does. Picking frames, it is never
/// run. Given whole series and making every frame in one run, it gives the sum of the frames
/// (first setting 0) or every frame doubled. Making one frame at a time, it gives the frame
/// asked for plus 1000.
struct Framed {
    how: Frames,
    log: FrameLog,
}

impl BoxDef for Framed {
    fn id(&self) -> &'static str {
        "framed"
    }
    fn name(&self) -> &'static str {
        "Framed"
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: "image", name: "image", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: "out".into(), name: "out".into(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, v: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        let Some(Shape::Image { info, frames, values }) = inputs.first().and_then(|w| w.first()).map(|f| f.shape.clone()) else { return vec![Shape::Unknown(DataKind::Image)] };
        let sum = self.how == Frames::Series { all_at_once: true } && v[0].num() == 0.0;
        vec![Shape::Image { info, frames: if sum { 1 } else { frames }, values }]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        self.log.lock().unwrap().push(job.frame);
        let In::Series(series) = &job.inputs[0][0].data else { return Err(FilterError::Msg("not given a series".into())) };
        let made = match self.how {
            Frames::Series { all_at_once: true } => {
                // Every frame asked for at once, from several threads.
                let frames: Vec<Image> = (0..series.frames()).into_par_iter().map(|k| series.frame(k)).collect::<Result<_, _>>()?;
                let first = &frames[0];
                let data: Vec<f32> = if job.v[0].num() == 0.0 {
                    (0..first.w * first.h).map(|at| frames.iter().map(|f| f.data[at]).sum()).collect()
                } else {
                    frames.iter().flat_map(|f| f.data.iter().map(|x| 2.0 * x)).collect()
                };
                Image { frames: data.len() / (first.w * first.h), data: data.into(), ..first.clone() }
            }
            Frames::Series { all_at_once: false } => {
                let frame = series.frame(job.frame)?;
                let data: Vec<f32> = frame.data.iter().map(|x| x + 1000.0).collect();
                Image { data: data.into(), ..frame }
            }
            _ => panic!("a box that picks frames was run"),
        };
        Ok(vec![Some(Data::Image(made))])
    }
    fn frames(&self, _: &Params, _: &[Vec<Feed>]) -> Frames {
        self.how
    }
}

impl Built {
    fn framed(&mut self, how: Frames, by: f64, from: &OutRef) -> (BoxId, FrameLog) {
        let log = FrameLog::default();
        let node = Node::new(What::Box(Arc::new(Framed { how, log: log.clone() })), vec![Value::Num(by)]);
        let id = node.id;
        self.graph.add(node);
        self.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input: "image" }).unwrap();
        (id, log)
    }

    /// Two images in, a + 10 b out.
    fn join(&mut self, a: &OutRef, b: &OutRef) -> (BoxId, Log) {
        self.add(PerPixel { inputs: &["a", "b"], outputs: &["out"], main: None, each: |_, x, _| x[0] + 10.0 * x[1], fails: false, log: Log::default() }, 0.0, &[a.clone(), b.clone()])
    }
}

/// One output on one frame, finished.
fn shown_at(e: &Engine, b: &Built, o: &OutRef, frame: usize) -> Shown {
    let mut r = b.request(vec![Asked::Output(o.clone())], None);
    r.pictures[0].frame = frame;
    e.submit(r);
    wait(e, all_full(1)).shown.remove(0)
}

#[test]
fn a_filter_after_a_box_that_picks_frames_works_on_the_frames_picked() {
    let (mut b, files) = movies(vec![(1, "A", 8, 10.0)]);
    let (pick, pick_log) = b.framed(Frames::Picked { first: 3, count: 3 }, 0.0, &files[0]);
    let (plus, plus_log) = b.plus(1.0, &out(pick));
    let e = engine();
    let graph = Arc::new(b.graph.clone());
    let mut keys = Vec::new();
    for k in 0..3 {
        let s = shown_at(&e, &b, &out(plus), k);
        assert_eq!((image(&s).data.to_vec(), image(&s).frames), (frame_of(11.0, 3 + k), 1), "frame {k}");
        keys.push(s.key);
        // The frame picked is the file's, under the file's name.
        assert_eq!(e.name_of(&graph, &b.files, None, &out(pick), k), e.name_of(&graph, &b.files, None, &files[0], 3 + k));
    }
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2]);
    // It has three frames: asked for a later one, it stays on its last.
    let s = shown_at(&e, &b, &out(plus), 7);
    assert_eq!((image(&s).data.to_vec(), s.key), (frame_of(11.0, 5), keys[2]));
    assert_eq!((pick_log.lock().unwrap().len(), plus_log.lock().unwrap().len()), (0, 3));
    // Three frames of the file and three results: nothing is kept twice.
    assert_eq!(e.cache_entries(), 6);
}

#[test]
fn one_frame_picked_is_one_image_whatever_frame_is_asked() {
    let (mut b, files) = movies(vec![(1, "A", 8, 10.0)]);
    let (pick, _) = b.framed(Frames::Picked { first: 4, count: 1 }, 0.0, &files[0]);
    let (plus, plus_log) = b.plus(1.0, &out(pick));
    let e = engine();
    let (first, later) = (shown_at(&e, &b, &out(plus), 0), shown_at(&e, &b, &out(plus), 6));
    assert_eq!(image(&first).data.to_vec(), frame_of(11.0, 4));
    assert_eq!((image(&later).data.to_vec(), later.key), (frame_of(11.0, 4), first.key));
    assert_eq!(plus_log.lock().unwrap().len(), 1);
    let graph = Arc::new(b.graph.clone());
    let name = |o: &OutRef, k: usize| e.name_of(&graph, &b.files, None, o, k);
    assert_eq!((name(&out(pick), 0), name(&out(pick), 6)), (name(&files[0], 4), name(&files[0], 4)));
}

/// The Frames box, from First to Last counted from 1, wired from `from`.
fn frames_box(b: &mut Built, first: f64, last: f64, from: &OutRef) -> OutRef {
    let node = Node::new(What::Box(Arc::new(FramesBox)), vec![Value::Num(first), Value::Num(last)]);
    let id = node.id;
    b.graph.add(node);
    b.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input: FramesBox::IMAGE }).unwrap();
    OutRef::new(id, FramesBox::RESULT)
}

#[test]
fn the_frames_box_with_one_number_is_one_image_whatever_frame_is_asked() {
    let (mut b, files) = movies(vec![(1, "A", 8, 10.0)]);
    let pick = frames_box(&mut b, 5.0, 5.0, &files[0]);
    let e = engine();
    let (first, later) = (shown_at(&e, &b, &pick, 0), shown_at(&e, &b, &pick, 6));
    assert_eq!((image(&first).data.to_vec(), image(&first).frames), (frame_of(10.0, 4), 1));
    assert_eq!((image(&later).data.to_vec(), later.key), (frame_of(10.0, 4), first.key));
    let shapes = b.graph.shapes(&*b.files, None);
    let frames = shapes.iter().find(|s| s.0 == pick).map(|s| if let Shape::Image { frames, .. } = s.2 { frames } else { 0 });
    assert_eq!(frames, Some(1));
}

#[test]
fn the_frames_box_with_two_numbers_is_a_series_of_the_frames_from_first_to_last_and_copies_nothing() {
    let (mut b, files) = movies(vec![(1, "A", 8, 10.0)]);
    let pick = frames_box(&mut b, 3.0, 6.0, &files[0]);
    let e = engine();
    for k in 0..4 {
        let (got, from_file) = (shown_at(&e, &b, &pick, k), shown_at(&e, &b, &files[0], 2 + k));
        assert_eq!((image(&got).data.to_vec(), image(&got).frames), (frame_of(10.0, 2 + k), 1), "frame {k}");
        assert!(image(&got).data.same(&image(&from_file).data), "frame {k} is the file's own pixels");
    }
    let shapes = b.graph.shapes(&*b.files, None);
    let frames = shapes.iter().find(|s| s.0 == pick).map(|s| if let Shape::Image { frames, .. } = s.2 { frames } else { 0 });
    assert_eq!(frames, Some(4));
    // Past the end it stays on the last frame.
    let (past, last) = (shown_at(&e, &b, &pick, 9), shown_at(&e, &b, &pick, 3));
    assert_eq!((image(&past).data.to_vec(), past.key), (frame_of(10.0, 5), last.key));
}

#[test]
fn the_frames_box_from_a_single_image_gives_that_image_and_holds_its_range_to_the_series() {
    let (mut b, files) = movies(vec![(1, "A", 1, 10.0), (2, "B", 3, 20.0)]);
    let single = frames_box(&mut b, 1.0, 1.0, &files[0]);
    // Both numbers past the end of the series: its last frame.
    let late = frames_box(&mut b, 7.0, 9.0, &files[1]);
    let e = engine();
    assert_eq!(image(&shown_at(&e, &b, &single, 4)).data.to_vec(), frame_of(10.0, 0));
    for k in [0, 5] {
        assert_eq!(image(&shown_at(&e, &b, &late, k)).data.to_vec(), frame_of(20.0, 2), "frame {k}");
    }
}

#[test]
fn a_sum_of_frames_after_a_filter_is_made_once_from_every_frame() {
    let (mut b, files) = movies(vec![(1, "A", 5, 10.0)]);
    let (plus, plus_log) = b.plus(1.0, &files[0]);
    let (sum, sum_log) = b.framed(Frames::Series { all_at_once: true }, 0.0, &out(plus));
    let by_hand: Vec<f32> = (0..SIDE * SIDE).map(|at| (0..5).map(|k| pixel(11.0, k, at)).sum()).collect();
    let e = engine();
    let first = shown_at(&e, &b, &out(sum), 0);
    assert_eq!(image(&first).data.to_vec(), by_hand);
    assert_eq!((plus_log.lock().unwrap().len(), sum_log.lock().unwrap().len()), (5, 1));
    // Asked again on another frame: the same image under the same name, and nothing is run.
    let again = shown_at(&e, &b, &out(sum), 3);
    assert_eq!((image(&again).data.to_vec(), again.key, again.cached), (by_hand, first.key, true));
    assert_eq!((plus_log.lock().unwrap().len(), sum_log.lock().unwrap().len()), (5, 1));
}

#[test]
fn a_box_that_makes_one_frame_at_a_time_is_asked_for_the_frame_wanted() {
    let (mut b, files) = movies(vec![(1, "A", 4, 10.0)]);
    let (lag, log) = b.framed(Frames::Series { all_at_once: false }, 0.0, &files[0]);
    let e = engine();
    let two = shown_at(&e, &b, &out(lag), 2);
    assert_eq!(image(&two).data.to_vec(), frame_of(1010.0, 2));
    // Past its last frame, its last. A frame made already is not made again.
    let last = shown_at(&e, &b, &out(lag), 9);
    assert_eq!(image(&last).data.to_vec(), frame_of(1010.0, 3));
    let again = shown_at(&e, &b, &out(lag), 2);
    assert_eq!((again.key, again.cached), (two.key, true));
    assert_ne!(two.key, last.key);
    assert_eq!(*log.lock().unwrap(), vec![2, 3]);
}

#[test]
fn a_single_image_serves_every_frame_and_a_shorter_series_stays_on_its_last() {
    let (mut b, files) = movies(vec![(1, "A", 4, 10.0), (2, "B", 1, 5.0), (3, "C", 2, 7.0)]);
    let (single, single_log) = b.join(&files[0], &files[1]);
    let (shorter, _) = b.join(&files[0], &files[2]);
    let (single_first, _) = b.join(&files[1], &files[0]);
    let joined = |x: (f32, usize), y: (f32, usize)| -> Vec<f32> { (0..SIDE * SIDE).map(|at| pixel(x.0, x.1, at) + 10.0 * pixel(y.0, y.1, at)).collect() };
    let e = engine();
    for k in 0..4 {
        assert_eq!(image(&shown_at(&e, &b, &out(single), k)).data.to_vec(), joined((10.0, k), (5.0, 0)), "frame {k}");
        assert_eq!(image(&shown_at(&e, &b, &out(shorter), k)).data.to_vec(), joined((10.0, k), (7.0, k.min(1))), "frame {k}");
        assert_eq!(image(&shown_at(&e, &b, &out(single_first), k)).data.to_vec(), joined((5.0, 0), (10.0, k)), "frame {k}");
    }
    assert_eq!(single_log.lock().unwrap().len(), 4);
    // Each has as many frames as the longest series wired in, whichever input that is on.
    let shapes = b.graph.shapes(&*b.files, None);
    let frames = |o: OutRef| shapes.iter().find(|s| s.0 == o).map(|s| if let Shape::Image { frames, .. } = s.2 { frames } else { 0 });
    assert_eq!((frames(out(single)), frames(out(shorter)), frames(out(single_first))), (Some(4), Some(4), Some(4)));
}

#[test]
fn a_box_given_a_series_with_a_frame_missing_is_absent_for_that_reason() {
    let (mut b, files) = movies(vec![(1, "A", 3, 10.0)]);
    let (broken, _) = b.add(PerPixel { inputs: &["image"], outputs: &["out"], main: None, each: |_, x, _| x[0], fails: true, log: Log::default() }, 0.0, &[files[0].clone()]);
    let (sum, _) = b.framed(Frames::Series { all_at_once: true }, 0.0, &out(broken));
    let e = engine();
    assert_eq!(absent(&shown_at(&e, &b, &out(sum), 0)), Some(&Absent::NoInput { because: broken }));
}

#[test]
fn an_output_worked_out_on_the_calling_thread_is_the_same_bytes_under_the_same_name() {
    let (mut b, files) = movies(vec![(1, "A", 6, 10.0)]);
    let (plus, _) = b.plus(1.0, &files[0]);
    let (doubled, log) = b.framed(Frames::Series { all_at_once: true }, 1.0, &out(plus));
    let (after, _) = b.plus(3.0, &out(doubled));
    let e = engine();
    let graph = Arc::new(b.graph.clone());
    let stop = Stop::never();
    let how = Now { run_slow: true, stop_at_failure: true, stop: &stop, channels: None };
    let kept = Kept::new(1 << 30);
    let now = |o: OutRef, k: usize| {
        let worked = work_out(&kept, &graph, &b.files, None, &o, k, &how).unwrap();
        assert!(worked.failed.is_none());
        match worked.data {
            Ok(Data::Image(i)) => (i, worked.name),
            _ => panic!("absent"),
        }
    };
    for k in [4, 1] {
        let by_hand: Vec<f32> = frame_of(11.0, k).iter().map(|x| 2.0 * x + 3.0).collect();
        let shown = shown_at(&e, &b, &out(after), k);
        let (image_now, name) = now(out(after), k);
        assert_eq!((image(&shown).data.to_vec(), shown.key), (by_hand.clone(), name), "frame {k}");
        assert_eq!(image_now.data.to_vec(), by_hand, "frame {k}");
    }
    // Every frame was made in one run each way, and a frame of the run is a part of it.
    assert_eq!(log.lock().unwrap().len(), 2);
    let (two, five) = (now(out(doubled), 2).0, now(out(doubled), 5).0);
    assert!(Arc::ptr_eq(two.data.buffer().0, five.data.buffer().0) && !two.data.is_whole());
    assert_eq!((two.frames, five.data.to_vec()), (1, frame_of(11.0, 5).iter().map(|x| 2.0 * x).collect::<Vec<f32>>()));
    assert_eq!(log.lock().unwrap().len(), 2);
}

#[test]
fn a_run_of_every_frame_behind_a_box_that_asks_from_several_threads_is_made_once() {
    let (mut b, files) = movies(vec![(1, "A", 6, 10.0)]);
    let (doubled, doubled_log) = b.framed(Frames::Series { all_at_once: true }, 1.0, &files[0]);
    let (plus, plus_log) = b.plus(1.0, &out(doubled));
    let (sum, _) = b.framed(Frames::Series { all_at_once: true }, 0.0, &out(plus));
    let by_hand: Vec<f32> = (0..SIDE * SIDE).map(|at| (0..6).map(|k| 2.0 * pixel(10.0, k, at) + 1.0).sum()).collect();
    let e = engine();
    assert_eq!(image(&shown_at(&e, &b, &out(sum), 0)).data.to_vec(), by_hand);
    assert_eq!((doubled_log.lock().unwrap().len(), plus_log.lock().unwrap().len()), (1, 6));
}

/// Files held in memory that differ from pixel to pixel: each file's output by name, its size and
/// its base value; the pixel at `at` is the base plus `at` taken modulo 977.
struct Ramps(Vec<(u64, &'static str, usize, f32)>);

fn ramp(base: f32, at: usize) -> f32 {
    base + (at % 977) as f32
}

impl Files for Ramps {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        let image = |&(_, name, w, _): &(u64, &'static str, usize, f32)| {
            let info = ImageInfo { w, h: w, scale: Some(1.0), unit: "nm".into(), ..Default::default() };
            (OutputDef { key: name.into(), name: name.into(), kind: DataKind::Image }, Shape::Image { info, frames: 1, values: Values::counts() })
        };
        self.0.iter().filter(|f| f.0 == file.key).map(image).collect()
    }
    fn image(&self, file: &FileId, output: &str, _: usize) -> Result<Plane, String> {
        let f = self.0.iter().find(|f| f.0 == file.key && f.1 == output).ok_or("no such image")?;
        Ok(Plane::new(f.2, f.2, (0..f.2 * f.2).map(|at| ramp(f.3, at)).collect()))
    }
}

impl Built {
    /// A Maths box doing operation `op`, with the inputs that are given wired.
    fn maths(&mut self, op: usize, a: Option<&OutRef>, b: Option<&OutRef>) -> BoxId {
        let node = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(op)]);
        let id = node.id;
        self.graph.add(node);
        for (from, input) in [(a, "a"), (b, "b")] {
            if let Some(from) = from {
                self.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input }).unwrap();
            }
        }
        id
    }
}

fn result_of(node: BoxId) -> OutRef {
    OutRef::new(node, "result")
}

#[test]
fn maths_does_each_operation_on_every_pixel_of_two_images_and_a_single_image_serves_every_frame() {
    let (mut b, files) = movies(vec![(1, "A", 4, 10.0), (2, "B", 1, 0.0), (3, "C", 2, 7.0)]);
    let e = engine();
    let expect = |op: usize, x: f32, y: f32| match op {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        _ if y == 0.0 => 0.0,
        _ => x / y,
    };
    for op in 0..4 {
        let m = b.maths(op, Some(&files[0]), Some(&files[1]));
        let swapped = b.maths(op, Some(&files[1]), Some(&files[2]));
        for k in 0..4 {
            // B has pixel 0 at zero, so Divide meets a division by zero.
            let want: Vec<f32> = (0..SIDE * SIDE).map(|at| expect(op, pixel(10.0, k, at), pixel(0.0, 0, at))).collect();
            assert_eq!(image(&shown_at(&e, &b, &result_of(m), k)).data.to_vec(), want, "operation {op}, frame {k}");
            let want: Vec<f32> = (0..SIDE * SIDE).map(|at| expect(op, pixel(0.0, 0, at), pixel(7.0, k.min(1), at))).collect();
            assert_eq!(image(&shown_at(&e, &b, &result_of(swapped), k)).data.to_vec(), want, "operation {op}, single image first, frame {k}");
        }
        // A series and a single image: as many frames as the series has.
        let shapes = b.graph.shapes(&*b.files, None);
        assert!(shapes.iter().any(|s| s.0 == result_of(m) && matches!(s.2, Shape::Image { frames: 4, .. })));
    }
}

#[test]
fn maths_with_an_input_unwired_is_absent_and_with_two_sizes_fails() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0), (2, "B", 32, 2.0)]);
    let (a, small) = (OutRef::new(files[0], "A"), OutRef::new(files[1], "B"));
    let (no_b, no_a, apart) = (b.maths(0, Some(&a), None), b.maths(0, None, Some(&a)), b.maths(1, Some(&a), Some(&small)));
    let e = engine();
    e.submit(b.request(vec![Asked::Output(result_of(no_b)), Asked::Output(result_of(no_a)), Asked::Output(result_of(apart))], None));
    let r = wait(&e, all_full(3));
    assert_eq!(absent(&r.shown[0]), Some(&Absent::NoInput { because: no_b }));
    assert_eq!(absent(&r.shown[1]), Some(&Absent::NoInput { because: no_a }));
    assert_eq!(absent(&r.shown[2]), Some(&Absent::Failed("sizes differ".into())));
}

#[test]
fn a_compare_box_gives_a_minus_b_says_not_wired_for_a_missing_wire_and_fails_across_two_sizes() {
    let (mut b, files) = Built::new(vec![(1, "A", 64, 10.0), (2, "B", 64, 3.0), (3, "C", 32, 2.0)]);
    let (a, c, small) = (OutRef::new(files[0], "A"), OutRef::new(files[1], "B"), OutRef::new(files[2], "C"));
    let compare = |b: &mut Built, from: [Option<&OutRef>; 2]| {
        let node = Node::new(What::Box(Arc::new(Compare)), Vec::new());
        let id = node.id;
        b.graph.add(node);
        for (from, input) in from.into_iter().zip([Compare::A, Compare::B]) {
            if let Some(from) = from {
                b.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input }).unwrap();
            }
        }
        id
    };
    let (good, no_b, apart) = (compare(&mut b, [Some(&a), Some(&c)]), compare(&mut b, [Some(&a), None]), compare(&mut b, [Some(&a), Some(&small)]));
    let out = |id: BoxId| OutRef::new(id, Compare::DIFFERENCE);
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(good)), Asked::Output(out(no_b)), Asked::Output(out(apart))], None));
    let r = wait(&e, all_full(3));
    let want: Vec<f32> = (0..64 * 64).map(|at| ramp(10.0, at) - ramp(3.0, at)).collect();
    assert_eq!(image(&r.shown[0]).data.to_vec(), want);
    assert_eq!(absent(&r.shown[1]), Some(&Absent::NoInput { because: no_b }));
    assert_eq!(absent(&r.shown[2]), Some(&Absent::Failed("sizes differ".into())));
    // It is a box that compares its two inputs, and no filter or other box does.
    assert_eq!(Compare.compares(), Some((0, 1)));
    assert!(Boxes::builtin().defs.iter().filter(|d| d.compares().is_some()).count() == 1);
}

#[test]
fn maths_on_the_part_on_screen_gives_the_pixels_the_finished_result_has_there() {
    const W: usize = 2048;
    let mut graph = Graph::default();
    let (fa, fb) = (Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: PathBuf::new(), version: 0 })), Vec::new()), Node::new(What::File(FileSpec::Fixed(FileId { key: 2, path: PathBuf::new(), version: 0 })), Vec::new()));
    let (a, c) = (OutRef::new(fa.id, "A"), OutRef::new(fb.id, "B"));
    graph.add(fa);
    graph.add(fb);
    let mut b = Built { graph, files: Arc::new(Ramps(vec![(1, "A", W, 10.0), (2, "B", W, 3.0)])) };
    let m = b.maths(1, Some(&a), Some(&c));
    let e = engine();
    let mut r = b.request(vec![Asked::Output(result_of(m))], Some(OnScreen { x0: 500.0, y0: 500.0, x1: 600.0, y1: 600.0 }));
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let q = image(&quick.shown[0]);
    assert!(!quick.shown[0].full && q.part.step == 1 && q.w < W, "{:?}", q.part);
    let full = wait(&e, all_full(1));
    let f = image(&full.shown[0]);
    assert_eq!((f.w, f.part.rect), (W, [0, 0, W, W]));
    let [x0, y0, x1, y1] = q.part.rect;
    for y in y0..y1 {
        for x in x0..x1 {
            assert_eq!(q.data[(y - y0) * q.w + (x - x0)], f.data[y * W + x]);
        }
    }
    assert_eq!(f.data[W + 5], ramp(10.0, W + 5) - ramp(3.0, W + 5));
}

impl Built {
    /// A Mix box (Normalise as given) with every output of `from` wired into it.
    fn mix_of(&mut self, normalise: bool, from: &[OutRef]) -> BoxId {
        let node = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(normalise as usize)]);
        let id = node.id;
        self.graph.add(node);
        for f in from {
            self.graph.connect(f.clone(), DataKind::Image, InRef { node: id, input: "in" }).unwrap();
        }
        id
    }
}

#[test]
fn a_mix_on_its_own_range_is_worked_out_from_all_of_an_image_and_on_a_range_by_hand_from_the_part_on_screen() {
    const W: usize = 2048;
    let mut graph = Graph::default();
    let (fa, fb) = (Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: PathBuf::new(), version: 0 })), Vec::new()), Node::new(What::File(FileSpec::Fixed(FileId { key: 2, path: PathBuf::new(), version: 0 })), Vec::new()));
    let (a, c) = (OutRef::new(fa.id, "A"), OutRef::new(fb.id, "B"));
    graph.add(fa);
    graph.add(fb);
    let mut b = Built { graph, files: Arc::new(Ramps(vec![(1, "A", W, 10.0), (2, "B", W, 40000.0)])) };
    let auto = b.mix_of(true, &[a.clone(), c.clone()]);
    let by_hand = b.mix_of(true, &[a.clone(), c.clone()]);
    let to = InRef { node: by_hand, input: "in" };
    b.graph.set_wire(to, 0, vec![Value::Num(1.0), Value::Choice(0), Value::Num(10.0), Value::Num(986.0)]);
    b.graph.set_wire(to, 1, vec![Value::Num(1.0), Value::Choice(0), Value::Num(40000.0), Value::Num(40976.0)]);
    let e = engine();
    let on_screen = || Some(OnScreen { x0: 500.0, y0: 500.0, x1: 600.0, y1: 600.0 });
    // Auto: the whole of the image, reduced, comes first, as a range from the part on screen would be wrong.
    let mut r = b.request(vec![Asked::Output(result_of(auto))], on_screen());
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let q = image(&quick.shown[0]);
    assert!(!quick.shown[0].full && q.part.step >= 2 && q.part.rect == [0, 0, W, W], "{:?}", q.part);
    let full = wait(&e, all_full(1));
    let f = image(&full.shown[0]);
    assert_eq!((f.w, f.part.step), (W, 1));
    // The reduced result is within 2 per cent of the finished one: by their means, against the range of the finished one.
    let mean = |d: &[f32]| d.iter().map(|x| *x as f64).sum::<f64>() / d.len() as f64;
    let (lo, hi) = f.data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    assert!((mean(&q.data) - mean(&f.data)).abs() < 0.02 * (hi - lo) as f64, "{} against {}", mean(&q.data), mean(&f.data));
    // Ranges by hand: the part on screen, at full size, with the finished result's own pixels.
    let mut r = b.request(vec![Asked::Output(result_of(by_hand))], on_screen());
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let q = image(&quick.shown[0]);
    assert!(!quick.shown[0].full && q.part.step == 1 && q.w < W && q.part.rect[0] <= 500 && q.part.rect[2] >= 600, "{:?}", q.part);
    let full = wait(&e, all_full(1));
    let f = image(&full.shown[0]);
    let [x0, y0, x1, y1] = q.part.rect;
    for y in y0..y1 {
        for x in x0..x1 {
            assert_eq!(q.data[(y - y0) * q.w + (x - x0)], f.data[y * W + x]);
        }
    }
}

/// The colour picture of a shown output.
fn colour_of(s: &Shown) -> Arc<Rgba> {
    match &s.data {
        Ok(Data::Colour(c)) => c.clone(),
        Ok(_) => panic!("not a colour picture"),
        Err(a) => panic!("absent: {a:?}"),
    }
}

#[test]
fn an_overlay_gives_a_colour_picture_whose_quick_pass_matches_the_full_one_and_a_small_one_of_it() {
    const W: usize = 2048;
    let mut graph = Graph::default();
    let (fa, fb) = (Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: PathBuf::new(), version: 0 })), Vec::new()), Node::new(What::File(FileSpec::Fixed(FileId { key: 2, path: PathBuf::new(), version: 0 })), Vec::new()));
    let (a, c) = (OutRef::new(fa.id, "A"), OutRef::new(fb.id, "B"));
    graph.add(fa);
    graph.add(fb);
    let mut b = Built { graph, files: Arc::new(Ramps(vec![(1, "A", W, 0.0), (2, "B", W, 0.0)])) };
    let node = Node::new(What::Box(Arc::new(Overlay)), vec![Value::Choice(1)]);
    let id = node.id;
    b.graph.add(node);
    let to = InRef { node: id, input: "in" };
    for f in [&a, &c] {
        b.graph.connect(f.clone(), DataKind::Image, to).unwrap();
    }
    // The first wire starts white, the second red; ranges by hand, so that the part on screen is enough.
    assert_eq!(b.graph.wires_into(to).iter().map(|w| w.v[1].choice()).collect::<Vec<_>>(), vec![6, 0]);
    b.graph.set_wire(to, 0, vec![Value::Num(1.0), Value::Choice(6), Value::Num(0.0), Value::Num(976.0)]);
    b.graph.set_wire(to, 1, vec![Value::Num(1.0), Value::Choice(1), Value::Num(0.0), Value::Num(488.0)]);
    let picture = OutRef::new(id, "picture");
    let e = engine();
    let mut r = b.request(vec![Asked::Output(picture.clone())], Some(OnScreen { x0: 500.0, y0: 500.0, x1: 600.0, y1: 600.0 }));
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 1);
    let q = colour_of(&quick.shown[0]);
    assert!(!quick.shown[0].full && q.part.step == 1 && q.w < W && q.part.rect[0] <= 500 && q.part.rect[2] >= 600, "{:?}", q.part);
    let full = wait(&e, all_full(1));
    let f = colour_of(&full.shown[0]);
    assert_eq!((f.w, f.h, f.px.len(), f.part.step), (W, W, W * W * 4, 1));
    let [x0, y0, x1, y1] = q.part.rect;
    for y in y0..y1 {
        for x in x0..x1 {
            assert_eq!(q.rgb_at(x - x0, y - y0), f.rgb_at(x, y));
        }
    }
    // Brightness is what its statistics are made of.
    assert!(full.shown[0].stats.is_some());
    // The small picture of it is in colour, of the same name.
    e.submit_small(b.small_request(vec![(picture.clone(), 96)]));
    let t = Instant::now();
    let small = loop {
        if let Some(s) = e.poll_small_colour() {
            break s;
        }
        assert!(t.elapsed() < Duration::from_secs(60), "no small colour picture");
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!((small[0].0.clone(), small[0].1), (picture, full.shown[0].key));
    assert!(small[0].2.w <= 96 && small[0].2.w >= 48);
}

#[test]
fn a_mix_s_wires_keep_their_own_settings_when_one_is_taken_off_or_two_are_swapped() {
    let (mut b, files) = Built::new(vec![(1, "A", 8, 1.0), (1, "B", 8, 2.0), (1, "C", 8, 3.0)]);
    let (a, c, d) = (OutRef::new(files[0], "A"), OutRef::new(files[0], "B"), OutRef::new(files[0], "C"));
    let mix = b.mix_of(false, &[a.clone(), c.clone(), d.clone()]);
    let to = InRef { node: mix, input: "in" };
    for (place, weight) in [(0, 10.0), (1, 20.0), (2, 30.0)] {
        b.graph.set_wire(to, place, vec![Value::Num(weight), Value::Choice(0), Value::Num(f64::NAN), Value::Num(f64::NAN)]);
    }
    let weights = |g: &Graph| g.wires_into(to).iter().map(|w| (w.from.output.clone(), w.v[0].num())).collect::<Vec<_>>();
    b.graph.reorder(to, 0, 2);
    assert_eq!(weights(&b.graph), vec![("B".to_string(), 20.0), ("C".to_string(), 30.0), ("A".to_string(), 10.0)]);
    b.graph.disconnect(to, 1);
    assert_eq!(weights(&b.graph), vec![("B".to_string(), 20.0), ("A".to_string(), 10.0)]);
    let e = engine();
    e.submit(b.request(vec![Asked::Output(result_of(mix))], None));
    assert_eq!(value(&wait(&e, all_full(1)).shown[0]), 20.0 * 2.0 + 10.0 * 1.0);
}

#[test]
fn the_fft_filter_s_parts_and_what_it_removed_are_worked_out_from_one_box() {
    const W: usize = 64;
    let mut graph = Graph::default();
    let file = Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: PathBuf::new(), version: 0 })), Vec::new());
    let a = OutRef::new(file.id, "A");
    graph.add(file);
    let mut b = Built { graph, files: Arc::new(Ramps(vec![(1, "A", W, 10.0)])) };
    let def = Boxes::builtin().get("fft").unwrap();
    let mut v: Params = def.params(&[]).into_iter().map(|d| d.default).collect();
    v[0] = Value::Choice(2);
    v[2] = Value::Num(4.0);
    v[3] = Value::Num(16.0);
    let node = Node::new(What::Box(def), v);
    let id = node.id;
    b.graph.add(node);
    b.graph.connect(a, DataKind::Image, InRef { node: id, input: "image" }).unwrap();
    let e = engine();
    let asks = ["result", "low", "band", "high", REMOVED].map(|k| Asked::Output(OutRef::new(id, k))).to_vec();
    e.submit(b.request(asks, None));
    let r = wait(&e, all_full(5));
    let [result, low, band, high, removed] = [0, 1, 2, 3, 4].map(|k| image(&r.shown[k]).data.to_vec());
    let input: Vec<f32> = (0..W * W).map(|at| ramp(10.0, at)).collect();
    let range = 976.0f32;
    for k in 0..W * W {
        assert!((low[k] + band[k] + high[k] - input[k]).abs() < 1e-5 * range, "pixel {k}");
        // What it removed is the input less the result.
        assert!((removed[k] - (input[k] - result[k])).abs() < 1e-5 * range, "pixel {k}");
    }
    assert_ne!(low, high);
    // The result is the filter's, whichever other parts are asked for.
    let alone = Asked::Output(OutRef::new(id, "result"));
    e.submit(b.request(vec![alone], None));
    assert_eq!(image(&wait(&e, all_full(1)).shown[0]).data.to_vec(), result);
}

/// A box whose quick result differs from its full one: the setting plus the pixel, and 1000 more
/// on the quick pass. It logs the setting and the pass of each run.
struct Rough {
    log: Arc<Mutex<Vec<(f32, Pass)>>>,
    differs: bool,
}

impl BoxDef for Rough {
    fn id(&self) -> &'static str {
        "rough"
    }
    fn name(&self) -> &'static str {
        "Rough"
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn inputs(&self) -> Vec<InputDef> {
        vec![InputDef { key: "image", name: "image", kind: DataKind::Image, optional: false, many: false, per_wire: Vec::new() }]
    }
    fn outputs(&self, _: &Params, _: &[Vec<Feed>]) -> Vec<OutputDef> {
        vec![OutputDef { key: "out".into(), name: "out".into(), kind: DataKind::Image }]
    }
    fn params(&self, _: &[Vec<Feed>]) -> Vec<ParamDef> {
        Vec::new()
    }
    fn shapes(&self, _: &Params, inputs: &[Vec<Feed>]) -> Vec<Shape> {
        vec![inputs.first().and_then(|w| w.first()).map_or(Shape::Unknown(DataKind::Image), |f| f.shape.clone())]
    }
    fn run(&self, job: &Job, _: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let by = job.v.first().map_or(0.0, |v| v.num()) as f32;
        self.log.lock().unwrap().push((by, job.pass));
        let In::One(Data::Image(i)) = &job.inputs[0][0].data else { return Err(FilterError::Msg("not an image".into())) };
        let more = if self.differs && job.pass == Pass::Quick { 1000.0 } else { 0.0 };
        let data: Vec<f32> = i.data.iter().map(|x| x + by + more).collect();
        Ok(vec![Some(Data::Image(Image { data: data.into(), ..i.clone() }))])
    }
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn quick_differs(&self) -> bool {
        self.differs
    }
}

impl Built {
    fn rough(&mut self, differs: bool, by: f64, from: &OutRef) -> (BoxId, Arc<Mutex<Vec<(f32, Pass)>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let node = Node::new(What::Box(Arc::new(Rough { log: log.clone(), differs })), vec![Value::Num(by)]);
        let id = node.id;
        self.graph.add(node);
        self.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input: "image" }).unwrap();
        (id, log)
    }
}

#[test]
fn a_small_image_behind_a_box_with_a_rougher_quick_result_has_a_quick_pass_and_a_full_one() {
    let (mut b, files) = Built::new(vec![(1, "A", 16, 10.0)]);
    let (rough, rough_log) = b.rough(true, 1.0, &OutRef::new(files[0], "A"));
    let (after, after_log) = b.plus(5.0, &out(rough));
    let e = engine();
    let mut r = b.request(vec![Asked::Output(out(after)), Asked::Output(out(rough))], None);
    r.settled = false;
    e.submit(r);
    let quick = wait(&e, |r| r.shown.len() == 2);
    assert!(quick.shown.iter().all(|s| !s.full));
    assert_eq!((value(&quick.shown[0]), value(&quick.shown[1])), (1016.0, 1011.0));
    assert_eq!(image(&quick.shown[0]).w, 16);
    let full = wait(&e, all_full(2));
    assert_eq!((value(&full.shown[0]), value(&full.shown[1])), (16.0, 11.0));
    assert_eq!(*rough_log.lock().unwrap(), vec![(1.0, Pass::Quick), (1.0, Pass::Full)]);
    assert_eq!(after_log.lock().unwrap().len(), 2);
    // The box and the filter after it each have a quick name and a full one; the file has one.
    let file = OutRef::new(files[0], "A");
    assert_eq!(eval::quick_names_differ(b.request(vec![Asked::Output(out(after))], None), &[out(rough), out(after), file]), vec![true, true, false]);
}

#[test]
fn a_change_before_the_wait_ends_drops_the_full_pass() {
    let (mut b, files) = Built::new(vec![(1, "A", 16, 10.0)]);
    let (rough, log) = b.rough(true, 1.0, &OutRef::new(files[0], "A"));
    let e = engine();
    let mut r = b.request(vec![Asked::Output(out(rough))], None);
    r.settled = false;
    e.submit(r);
    wait(&e, |r| r.shown.len() == 1);
    // Changed again at once, still being changed.
    let (mut b2, files2) = Built::new(vec![(1, "A", 16, 10.0)]);
    let (rough2, log2) = b2.rough(true, 2.0, &OutRef::new(files2[0], "A"));
    let mut r = b2.request(vec![Asked::Output(out(rough2))], None);
    r.settled = false;
    e.submit(r);
    assert_eq!(value(&wait(&e, |r| r.shown.len() == 1 && !r.shown[0].full && value(&r.shown[0]) == 1012.0).shown[0]), 1012.0);
    assert_eq!(value(&wait(&e, all_full(1)).shown[0]), 12.0);
    assert!(log.lock().unwrap().iter().all(|r| r.1 == Pass::Quick), "{:?}", log.lock().unwrap());
    assert_eq!(*log2.lock().unwrap(), vec![(2.0, Pass::Quick), (2.0, Pass::Full)]);
}

#[test]
fn with_no_box_that_differs_a_small_image_has_one_result() {
    let (mut b, files) = Built::new(vec![(1, "A", 16, 10.0)]);
    let (rough, log) = b.rough(false, 1.0, &OutRef::new(files[0], "A"));
    let e = engine();
    e.submit(b.request(vec![Asked::Output(out(rough))], None));
    let r = wait(&e, |r| !r.shown.is_empty());
    assert!(r.shown[0].full);
    assert_eq!(value(&r.shown[0]), 11.0);
    assert_eq!(*log.lock().unwrap(), vec![(1.0, Pass::Full)]);
}
