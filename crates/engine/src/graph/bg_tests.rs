//! Tests of boxes that run in the background: a test box that waits for the test to let it
//! finish, and counts what it does. Nothing here goes by the clock.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::*;
use crate::layers::{FilterError, ImageInfo, ParamDef, Params, Plane, Quality, Stop, Value};

/// Permits the test hands out, one for each result the test box makes.
#[derive(Clone, Default)]
struct Gate(Arc<(Mutex<usize>, Condvar)>);

impl Gate {
    fn open(&self, n: usize) {
        *self.0 .0.lock().unwrap() += n;
        self.0 .1.notify_all();
    }
    /// Takes one permit, waiting for it; a stop ends the wait.
    fn take(&self, stop: &Stop) -> Result<(), FilterError> {
        let mut n = self.0 .0.lock().unwrap();
        while *n == 0 {
            stop.check()?;
            n = self.0 .1.wait_timeout(n, Duration::from_millis(5)).unwrap().0;
        }
        *n -= 1;
        Ok(())
    }
}

/// What the test boxes did, in order.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<String>>>);

impl Log {
    fn add(&self, what: String) {
        self.0.lock().unwrap().push(what);
    }
    fn all(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
    fn count(&self, what: &str) -> usize {
        self.all().iter().filter(|w| w.starts_with(what)).count()
    }
}

/// How many test boxes work at once, and the most that have.
#[derive(Clone, Default)]
struct Live(Arc<(AtomicUsize, AtomicUsize)>);

/// A box for tests: its input plus its first setting. As `way` says, it is made with the request
/// or in the background; in the background it waits for a permit from its gate first.
struct Test {
    way: Runs,
    gate: Gate,
    log: Log,
    live: Live,
    fails: bool,
    /// Hands over a rough result before it waits.
    rough: bool,
}

impl Test {
    fn plain(log: &Log) -> Test {
        Test { way: Runs::WithRequest, gate: Gate::default(), log: log.clone(), live: Live::default(), fails: false, rough: false }
    }
    fn background(log: &Log, gate: &Gate) -> Test {
        Test { way: Runs::Background, gate: gate.clone(), log: log.clone(), live: Live::default(), fails: false, rough: false }
    }
}

impl BoxDef for Test {
    fn id(&self) -> &'static str {
        if self.way == Runs::Background { "test_background" } else { "test_plain" }
    }
    fn name(&self) -> &'static str {
        "Test"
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
    fn main_input(&self) -> Option<usize> {
        Some(0)
    }
    fn runs(&self, _: &Params) -> Runs {
        self.way
    }
    fn run(&self, job: &Job, emit: &mut dyn FnMut(Made, Quality)) -> Result<Made, FilterError> {
        let by = job.v[0].num();
        let Some(In::One(Data::Image(i))) = job.inputs[0].first().map(|w| &w.data) else { return Err(FilterError::Msg("no image".into())) };
        let make = |extra: f64| Data::Image(Image { data: (0..i.data.len()).map(|k| i.data[k] + (by + extra) as f32).collect::<Vec<f32>>().into(), ..i.clone() });
        if self.way == Runs::WithRequest {
            return Ok(vec![Some(make(0.0))]);
        }
        let live = &self.live.0;
        self.log.add(format!("start {by} {:?}", std::thread::current().id()));
        let now = live.0.fetch_add(1, Ordering::SeqCst) + 1;
        live.1.fetch_max(now, Ordering::SeqCst);
        if self.rough {
            emit(vec![Some(make(1000.0))], Quality::Interim);
        }
        let taken = self.gate.take(job.stop);
        live.0.fetch_sub(1, Ordering::SeqCst);
        if let Err(e) = taken {
            self.log.add(format!("stop {by}"));
            return Err(e);
        }
        if self.fails {
            return Err(FilterError::Msg("it is broken".into()));
        }
        self.log.add(format!("done {by}"));
        Ok(vec![Some(make(0.0))])
    }
}

/// One file, number 1, with one 4 x 4 image of 10s called "A".
struct Held;

impl Files for Held {
    fn outputs(&self, _: &FileId) -> Vec<(OutputDef, Shape)> {
        let info = ImageInfo { w: 4, h: 4, scale: Some(1.0), unit: "nm".into(), ..Default::default() };
        vec![(OutputDef { key: "A".into(), name: "A".into(), kind: DataKind::Image }, Shape::Image { info, frames: 1, values: Values::counts() })]
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Ok(Plane::new(4, 4, vec![10.0; 16]))
    }
}

/// A graph with the file, and boxes added to it.
struct Rig {
    graph: Graph,
    file: OutRef,
    files: Arc<dyn Files>,
}

impl Rig {
    fn new() -> Rig {
        let node = Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: PathBuf::new(), version: 0 })), Vec::new());
        let file = OutRef::new(node.id, "A");
        let mut graph = Graph::default();
        graph.add(node);
        Rig { graph, file, files: Arc::new(Held) }
    }
    /// A box with its setting, wired from `from`: its output.
    fn add(&mut self, def: Test, by: f64, from: &OutRef) -> (BoxId, OutRef) {
        let node = Node::new(What::Box(Arc::new(def)), vec![Value::Num(by)]);
        let id = node.id;
        self.graph.add(node);
        self.graph.connect(from.clone(), DataKind::Image, InRef { node: id, input: "image" }).unwrap();
        (id, OutRef::new(id, "out"))
    }
    fn request(&self, asks: &[&OutRef]) -> Request {
        let asks = asks.iter().map(|o| Asked::Output((*o).clone())).collect();
        Request { graph: Arc::new(self.graph.clone()), files: self.files.clone(), following: None, pictures: vec![Picture { asks, frame: 0, on_screen: None }], small: Vec::new(), settled: true }
    }
}

fn engine() -> Engine {
    Engine::new(1 << 28, Box::new(|| {}))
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

/// Waits until `cond` holds.
fn until(what: &str, mut cond: impl FnMut() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(120), "gave up waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What ask `k` shows: its first pixel, or why there is none.
fn first(r: &Results, k: usize) -> Result<f32, Absent> {
    match &r.shown[k].data {
        Ok(Data::Image(i)) => Ok(i.data[0]),
        Ok(_) => panic!("not an image"),
        Err(a) => Err(a.clone()),
    }
}

fn state(r: &Results, node: BoxId) -> Option<BoxState> {
    r.boxes.iter().find(|b| b.node == node).cloned()
}

#[test]
fn a_box_in_the_background_goes_on_when_another_branch_or_something_downstream_changes() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let (bg, bg_out) = rig.add(Test::background(&log, &gate), 1.0, &rig.file.clone());
    let (down, down_out) = rig.add(Test::plain(&log), 100.0, &bg_out);
    let (_, other) = rig.add(Test::plain(&log), 5.0, &rig.file.clone());
    let e = engine();
    // Nothing yet: working.
    e.submit(rig.request(&[&down_out]));
    let r = wait(&e, |r| r.shown.len() == 1);
    // Behind another box it shows as that box having nothing.
    assert_eq!(first(&r, 0), Err(Absent::NoInput { because: bg }));
    until("the box to start", || log.count("start") == 1);
    // Another branch on show: nothing happens to it.
    e.submit(rig.request(&[&other]));
    let r = wait(&e, |r| r.shown.len() == 1);
    assert_eq!(first(&r, 0), Ok(15.0));
    // Back, with something downstream changed.
    rig.graph.set(down, vec![Value::Num(200.0)]);
    e.submit(rig.request(&[&down_out]));
    let r = wait(&e, |r| r.shown.len() == 1);
    assert_eq!(first(&r, 0), Err(Absent::NoInput { because: bg }));
    assert_eq!(e.work().len(), 1);
    gate.open(1);
    let r = wait(&e, |r| r.shown.len() == 1 && r.shown[0].full);
    assert_eq!(first(&r, 0), Ok(211.0));
    // The one run did it all.
    assert_eq!(log.all().iter().filter(|w| !w.starts_with("done")).count(), 1, "{:?}", log.all());
    assert_eq!(log.count("stop"), 0);
    // Its result is kept: another look makes no new run.
    e.submit(rig.request(&[&down_out, &other]));
    let r = wait(&e, |r| r.shown.len() == 2);
    assert_eq!((first(&r, 0), r.shown[0].full), (Ok(211.0), true));
    assert_eq!(log.count("start"), 1);
    assert!(e.work().is_empty());
}

#[test]
fn a_change_to_its_own_setting_stops_it_and_the_new_run_starts_after_the_old_has_ended() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let (bg, bg_out) = rig.add(Test::background(&log, &gate), 1.0, &rig.file.clone());
    let (_, down_out) = rig.add(Test::plain(&log), 100.0, &bg_out);
    let e = engine();
    e.submit(rig.request(&[&down_out]));
    until("the first run to start", || log.count("start 1") == 1);
    gate.open(1);
    let r = wait(&e, |r| r.shown.len() == 1 && r.shown[0].full);
    assert_eq!(first(&r, 0), Ok(111.0));
    // New setting: the new run waits at its gate, and the last finished result stands in.
    rig.graph.set(bg, vec![Value::Num(2.0)]);
    e.submit(rig.request(&[&down_out]));
    let r = wait(&e, |r| r.shown.len() == 1);
    assert_eq!((first(&r, 0), r.shown[0].full), (Ok(111.0), false));
    until("the second run to start", || log.count("start 2") == 1);
    // Another change while it works: the second is stopped, and the third starts after.
    rig.graph.set(bg, vec![Value::Num(3.0)]);
    e.submit(rig.request(&[&down_out]));
    let r = wait(&e, |r| r.shown.len() == 1);
    assert_eq!((first(&r, 0), r.shown[0].full), (Ok(111.0), false));
    until("the third run to start", || log.count("start 3") == 1);
    let events: Vec<String> = log.all().iter().map(|w| w.split(' ').take(2).collect::<Vec<_>>().join(" ")).collect();
    assert_eq!(events, ["start 1", "done 1", "start 2", "stop 2", "start 3"]);
    assert_eq!(e.work().len(), 1);
    gate.open(1);
    let r = wait(&e, |r| r.shown.len() == 1 && r.shown[0].full);
    assert_eq!(first(&r, 0), Ok(113.0));
    assert!(e.work().is_empty());
}

#[test]
fn a_rough_result_shows_as_not_finished_until_the_run_is_done() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let mut def = Test::background(&log, &gate);
    def.rough = true;
    let (_, bg_out) = rig.add(def, 1.0, &rig.file.clone());
    let e = engine();
    e.submit(rig.request(&[&bg_out]));
    let r = wait(&e, |r| r.shown.len() == 1 && first(r, 0).is_ok());
    assert_eq!((first(&r, 0), r.shown[0].full), (Ok(1011.0), false));
    gate.open(1);
    let r = wait(&e, |r| r.shown.len() == 1 && r.shown[0].full);
    assert_eq!(first(&r, 0), Ok(11.0));
}

#[test]
fn two_boxes_in_the_background_take_turns() {
    let log = Log::default();
    let (gate_a, gate_b) = (Gate::default(), Gate::default());
    let live = Live::default();
    let mut rig = Rig::new();
    let mut a = Test::background(&log, &gate_a);
    let mut b = Test::background(&log, &gate_b);
    (a.live, b.live) = (live.clone(), live.clone());
    let (_, a_out) = rig.add(a, 1.0, &rig.file.clone());
    let (_, b_out) = rig.add(b, 2.0, &rig.file.clone());
    let e = engine();
    e.submit(rig.request(&[&a_out, &b_out]));
    // Both are listed, in the order started; one works and the other waits.
    until("both to be listed and one to work", || {
        let bars = e.work();
        bars.len() == 2 && bars.iter().filter(|b| b.frac < 0.0).count() == 1 && bars.iter().all(|b| b.stop.is_some())
    });
    until("the first to start", || log.count("start") == 1);
    // Whichever has the turn finishes; then the other has it.
    let working = if log.count("start 1") == 1 { &gate_a } else { &gate_b };
    working.open(1);
    until("the second to start", || log.count("start") == 2);
    gate_a.open(1);
    gate_b.open(1);
    let r = wait(&e, |r| r.shown.len() == 2 && r.shown.iter().all(|s| s.full));
    assert_eq!((first(&r, 0), first(&r, 1)), (Ok(11.0), Ok(12.0)));
    assert_eq!(live.0 .1.load(Ordering::SeqCst), 1, "two ran at once");
}

#[test]
fn removing_the_box_stops_it() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let (_, bg_out) = rig.add(Test::background(&log, &gate), 1.0, &rig.file.clone());
    let e = engine();
    e.submit(rig.request(&[&bg_out]));
    until("the box to start", || log.count("start") == 1);
    assert_eq!(e.work().len(), 1);
    // The same file with another box, and the first gone.
    let mut other = Rig::new();
    other.graph = {
        let mut g = Graph::default();
        for n in rig.graph.nodes().iter().filter(|n| matches!(n.what, What::File(_))) {
            g.add(n.clone());
        }
        g
    };
    let (_, plus) = other.add(Test::plain(&log), 5.0, &rig.file);
    e.submit(other.request(&[&plus]));
    until("the box to be stopped", || log.count("stop") == 1);
    until("nothing to be working", || e.work().is_empty());
    wait(&e, |r| r.shown.len() == 1);
    assert_eq!(log.count("start"), 1);
}

#[test]
fn work_out_runs_it_to_its_end_on_the_callers_thread() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let (_, bg_out) = rig.add(Test::background(&log, &gate), 1.0, &rig.file.clone());
    let (_, down) = rig.add(Test::plain(&log), 100.0, &bg_out);
    let kept = Kept::new(1 << 28);
    let stop = Stop::never();
    let graph = Arc::new(rig.graph.clone());
    // Not run: the main input passes.
    let passed = work_out(&kept, &graph, &rig.files, None, &down, 0, &Now { run_slow: false, stop_at_failure: false, stop: &stop, channels: None }).unwrap();
    assert!(matches!(&passed.data, Ok(Data::Image(i)) if i.data[0] == 110.0));
    assert_eq!(log.count("start"), 0);
    gate.open(1);
    let worked = work_out(&kept, &graph, &rig.files, None, &down, 0, &Now { run_slow: true, stop_at_failure: false, stop: &stop, channels: None }).unwrap();
    assert!(matches!(&worked.data, Ok(Data::Image(i)) if i.data[0] == 111.0));
    assert_eq!(log.all(), vec![format!("start 1 {:?}", std::thread::current().id()), "done 1".to_string()]);
}

#[test]
fn one_that_was_stopped_stays_stopped_until_run_again() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let (bg, bg_out) = rig.add(Test::background(&log, &gate), 1.0, &rig.file.clone());
    let (_, down) = rig.add(Test::plain(&log), 100.0, &bg_out);
    let e = engine();
    e.submit(rig.request(&[&down]));
    until("the box to start", || log.count("start") == 1);
    e.stop_run(bg);
    until("the run to end", || log.count("stop") == 1 && e.work().is_empty());
    // Asked again, differently: it is not started again; it says Stopped and passes its input.
    e.submit(rig.request(&[&down, &rig.file.clone()]));
    let r = wait(&e, |r| r.shown.len() == 2 && state(r, bg).is_some_and(|s| s.note.as_deref() == Some("Stopped")));
    assert_eq!((first(&r, 0), state(&r, bg).map(|s| s.passed)), (Ok(110.0), Some(true)));
    assert_eq!(log.count("start"), 1);
    // Run again.
    e.run(bg);
    until("the box to start again", || log.count("start") == 2);
    gate.open(1);
    e.submit(rig.request(&[&down]));
    let r = wait(&e, |r| r.shown.len() == 1 && r.shown[0].full);
    assert_eq!(first(&r, 0), Ok(111.0));
    assert!(state(&r, bg).is_none());
}

#[test]
fn one_that_failed_says_why_and_is_not_started_again() {
    let (log, gate) = (Log::default(), Gate::default());
    let mut rig = Rig::new();
    let mut def = Test::background(&log, &gate);
    def.fails = true;
    let (bg, bg_out) = rig.add(def, 1.0, &rig.file.clone());
    let e = engine();
    gate.open(1);
    e.submit(rig.request(&[&bg_out]));
    let r = wait(&e, |r| r.shown.len() == 1 && state(r, bg).is_some_and(|s| s.error.is_some()));
    assert_eq!((first(&r, 0), state(&r, bg).map(|s| (s.error, s.passed))), (Ok(10.0), Some((Some("it is broken".into()), true))));
    e.submit(rig.request(&[&bg_out, &rig.file.clone()]));
    wait(&e, |r| r.shown.len() == 2);
    assert_eq!(log.count("start"), 1);
}
