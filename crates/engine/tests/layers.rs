//! Behaviour of the layer engine, with small test-only filters.

mod list_engine;

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use list_engine::{Engine, Published, Source, Stack, ViewHint};
use fsb_engine::filters::*;

/// Adds its setting to every pixel and counts how often it ran.
struct Add(Arc<AtomicUsize>, &'static str);

impl Filter for Add {
    fn id(&self) -> &'static str {
        self.1
    }
    fn name(&self) -> &'static str {
        self.1
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![ParamDef { label: "v", kind: Kind::Num { min: -100.0, max: 100.0, log: false, int: false, unit: Unit::None }, default: Value::Num(1.0), show_if: None }]
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        cx.stop.check()?;
        Ok(p.data.iter().map(|x| x + v[0].num() as f32).collect())
    }
}

/// Waits at a gate the test holds (open when the flag is set) and then adds its setting, unless cancelled while it waits.
struct Held(Arc<AtomicBool>, Arc<AtomicUsize>);

impl Filter for Held {
    fn id(&self) -> &'static str {
        "held"
    }
    fn name(&self) -> &'static str {
        "held"
    }
    fn params(&self, i: &ImageInfo) -> Vec<ParamDef> {
        Add(self.1.clone(), "x").params(i)
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        loop {
            cx.stop.check()?;
            if self.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.1.fetch_add(1, Ordering::SeqCst);
        Ok(p.data.iter().map(|x| x + v[0].num() as f32).collect())
    }
}

/// Permits a test hands out, one per result a `FakeSlow` makes. The test lets one go and waits for that result, so no clock decides the order.
#[derive(Clone, Default)]
struct Gate(Arc<(Mutex<usize>, Condvar)>);

impl Gate {
    /// Lets `n` more results through.
    fn open(&self, n: usize) {
        *self.0 .0.lock().unwrap() += n;
        self.0 .1.notify_all();
    }
    /// Permits not yet taken.
    fn left(&self) -> usize {
        *self.0 .0.lock().unwrap()
    }
    /// Takes one permit, waiting for it; a stop ends the wait.
    fn take(&self, cx: &Cx) -> Result<(), FilterError> {
        let mut n = self.0 .0.lock().unwrap();
        while *n == 0 {
            cx.stop.check()?;
            n = self.0 .1.wait_timeout(n, Duration::from_millis(5)).unwrap().0;
        }
        *n -= 1;
        Ok(())
    }
}

/// Waits until `cond` holds. The limit is only a way out of a hang; the panic names what was waited for.
fn until(what: &str, mut cond: impl FnMut() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(120), "gave up waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A fake slow layer standing in for patch-PCA or Noise2Void: each iteration adds 1. It makes a result only when the test has given its `gate` a permit.
struct FakeSlow {
    gate: Gate,
    max: usize,
}

impl Filter for FakeSlow {
    fn id(&self) -> &'static str {
        "fake_slow"
    }
    fn name(&self) -> &'static str {
        "fake slow"
    }
    fn params(&self, i: &ImageInfo) -> Vec<ParamDef> {
        Add(Arc::new(AtomicUsize::new(0)), "x").params(i)
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.to_vec())
    }
    fn slow(&self) -> bool {
        true
    }
    fn iterate(&self, p: &Plane, _: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>)) -> Result<(), FilterError> {
        let mut cur = p.data.to_vec();
        for _ in 0..self.max {
            self.gate.take(cx)?;
            cx.stop.check()?;
            cur.iter_mut().for_each(|v| *v += 1.0);
            emit(cur.clone());
        }
        Ok(())
    }
}

fn source(w: usize, h: usize, id: u64) -> Arc<Source> {
    let info = ImageInfo { w, h, scale: Some(0.1), unit: "nm".into(), channels: vec!["A".into()], channel: 0, ..Default::default() };
    Arc::new(Source { id: (id, 0, 0), version: 0, info, plane: Plane::new(w, h, vec![10.0; w * h]), path: PathBuf::new() })
}

fn engine(budget: usize) -> Engine {
    Engine::new(budget, Box::new(|| {}))
}

/// Wait for a full-resolution result that satisfies `ok`.
fn wait_full(e: &Engine, ok: impl Fn(&Published) -> bool) -> Published {
    let mut found = None;
    until("a full result that fits", || {
        if let Some(p) = e.poll() {
            if p.full && ok(&p) {
                found = Some(p);
            }
        }
        found.is_some()
    });
    found.unwrap()
}

fn value(p: &Published) -> f32 {
    p.plane.data[0]
}

fn layer(f: impl Filter + 'static, info: &ImageInfo, v: f64) -> Layer {
    let mut l = Layer::new(Arc::new(f), info);
    l.params[0] = Value::Num(v);
    l
}

#[test]
fn edit_recomputes_only_from_that_layer_up_and_original_is_untouched() {
    let s = source(64, 64, 1);
    let (a, b, c) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut st = Stack::default();
    st.add(layer(Add(a.clone(), "a"), &s.info, 1.0));
    let mid = st.add(layer(Add(b.clone(), "b"), &s.info, 2.0));
    st.add(layer(Add(c.clone(), "c"), &s.info, 4.0));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    assert_eq!(value(&wait_full(&e, |p| p.plane.data[0] == 17.0)), 17.0);
    assert_eq!((a.load(Ordering::SeqCst), b.load(Ordering::SeqCst), c.load(Ordering::SeqCst)), (1, 1, 1));
    let i = st.index(mid).unwrap();
    st.layers[i].params[0] = Value::Num(3.0);
    e.submit(s.clone(), &st.layers, None, true);
    assert_eq!(value(&wait_full(&e, |p| p.plane.data[0] == 18.0)), 18.0);
    assert_eq!(a.load(Ordering::SeqCst), 1, "the layer below an edit must not run again");
    assert_eq!(b.load(Ordering::SeqCst), 2);
    assert_eq!(c.load(Ordering::SeqCst), 2);
    assert!(s.plane.data.iter().all(|v| *v == 10.0), "the original must not change");
}

#[test]
fn toggling_and_returning_uses_stored_results() {
    let s = source(64, 64, 2);
    let (a, b) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut st = Stack::default();
    st.add(layer(Add(a.clone(), "a"), &s.info, 1.0));
    let top = st.add(layer(Add(b.clone(), "b"), &s.info, 2.0));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 13.0);
    st.set_on(top, false);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 11.0);
    st.set_on(top, true);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 13.0);
    assert_eq!((a.load(Ordering::SeqCst), b.load(Ordering::SeqCst)), (1, 1), "nothing should have been recomputed");
}

#[test]
fn reorder_changes_the_order_of_application() {
    /// Doubles: the order of "add 1" and "double" is visible in the result.
    struct Double;
    impl Filter for Double {
        fn id(&self) -> &'static str {
            "double"
        }
        fn name(&self) -> &'static str {
            "double"
        }
        fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
            vec![]
        }
        fn summary(&self, _: &Params, _: &ImageInfo) -> String {
            String::new()
        }
        fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
            Some(0)
        }
        fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
            Ok(p.data.iter().map(|x| x * 2.0).collect())
        }
    }
    let s = source(16, 16, 3);
    let mut st = Stack::default();
    let add = st.add(layer(Add(Arc::new(AtomicUsize::new(0)), "a"), &s.info, 1.0));
    st.add(Layer::new(Arc::new(Double), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 22.0);
    st.move_to(add, 1);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 21.0);
    st.remove(add);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 20.0);
}

#[test]
fn stale_work_is_dropped_and_submit_never_blocks() {
    let s = source(64, 64, 4);
    let done = Arc::new(AtomicUsize::new(0));
    let mut st = Stack::default();
    let open = Arc::new(AtomicBool::new(false));
    let id = st.add(layer(Held(open.clone(), done.clone()), &s.info, 0.0));
    let e = Arc::new(engine(1 << 30));
    // The work waits at a gate that stays shut: a submit that waited for it would never come back.
    let (e2, s2, mut st2) = (e.clone(), s.clone(), st.clone());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for k in 0..200 {
            let i = st2.index(id).unwrap();
            st2.layers[i].params[0] = Value::Num(k as f64);
            e2.submit(s2.clone(), &st2.layers, None, false);
            std::thread::sleep(Duration::from_millis(1));
        }
        tx.send(st2).unwrap();
    });
    let st = rx.recv_timeout(Duration::from_secs(120)).expect("a submit waited for the work");
    e.submit(s.clone(), &st.layers, None, true);
    open.store(true, Ordering::SeqCst);
    wait_full(&e, |p| value(p) == 209.0);
    assert_eq!(done.load(Ordering::SeqCst), 1, "only the newest request should finish");
}

#[test]
fn memory_stays_within_the_budget_dropping_oldest() {
    let s = source(256, 256, 5);
    let n = Arc::new(AtomicUsize::new(0));
    let mut st = Stack::default();
    let id = st.add(layer(Add(n.clone(), "a"), &s.info, 0.0));
    let budget = 256 * 256 * 4 * 3;
    let e = engine(budget);
    for k in 1..12 {
        let i = st.index(id).unwrap();
        st.layers[i].params[0] = Value::Num(k as f64);
        e.submit(s.clone(), &st.layers, None, true);
        wait_full(&e, |p| value(p) == 10.0 + k as f32);
        assert!(e.cache_bytes() <= budget, "{} bytes", e.cache_bytes());
    }
    // The newest results are still there, the oldest are not.
    let before = n.load(Ordering::SeqCst);
    let i = st.index(id).unwrap();
    st.layers[i].params[0] = Value::Num(10.0);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 20.0);
    assert_eq!(n.load(Ordering::SeqCst), before, "a recent result should be reused");
    st.layers[i].params[0] = Value::Num(1.0);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 11.0);
    assert_eq!(n.load(Ordering::SeqCst), before + 1, "the oldest result should have been dropped");
}

#[test]
fn large_image_gets_a_preview_then_the_full_result() {
    let s = source(2048, 2048, 6);
    let mut st = Stack::default();
    st.add(layer(Add(Arc::new(AtomicUsize::new(0)), "a"), &s.info, 1.0));
    let e = engine(1 << 30);
    // Zoomed in: a full-resolution region first.
    e.submit(s.clone(), &st.layers, Some(ViewHint { x0: 100.0, y0: 100.0, x1: 400.0, y1: 300.0 }), false);
    let t = Instant::now();
    let first = loop {
        if let Some(p) = e.poll() {
            break p;
        }
        assert!(t.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_micros(200));
    };
    assert!(!first.full);
    assert_eq!(first.step, 1);
    assert!(first.rect[0] <= 100 && first.rect[2] >= 400 && first.rect[2] - first.rect[0] < 2048);
    wait_full(&e, |p| p.plane.w == 2048 && value(p) == 11.0);
    // Zoomed out, new setting: a reduced image first.
    st.layers[0].params[0] = Value::Num(2.0);
    e.submit(s.clone(), &st.layers, None, false);
    let t = Instant::now();
    let first = loop {
        if let Some(p) = e.poll() {
            break p;
        }
        assert!(t.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_micros(200));
    };
    assert!(!first.full && first.step >= 2 && first.plane.w < 2048);
    wait_full(&e, |p| p.plane.w == 2048 && value(p) == 12.0);
}

#[test]
fn slow_layer_publishes_each_iteration_and_stops_keeping_the_latest() {
    let s = source(64, 64, 7);
    let n = Arc::new(AtomicUsize::new(0));
    let gate = Gate::default();
    let mut st = Stack::default();
    let slow = st.add(Layer::new(Arc::new(FakeSlow { gate: gate.clone(), max: 10_000 }), &s.info));
    let above = st.add(layer(Add(n.clone(), "above"), &s.info, 100.0));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    // Not run yet: it passes its input through.
    wait_full(&e, |p| value(p) == 110.0);
    e.run_slow(slow);
    // Each iteration reaches the view, through the layer above it.
    for k in 1..=5 {
        gate.open(1);
        wait_full(&e, |p| value(p) == 110.0 + k as f32);
    }
    assert!(e.slow_status(slow).unwrap().running);
    // Editing the layer above works while it runs, and does not stop it. The filter is held at the gate: that submit returns is the proof it never waits.
    let i = st.index(above).unwrap();
    st.layers[i].params[0] = Value::Num(1000.0);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) > 1010.0);
    assert!(e.slow_status(slow).unwrap().running);
    // Stop: the latest result stays.
    e.stop_slow(slow);
    until("the slow layer to stop", || !e.slow_status(slow).unwrap().running);
    let done = e.slow_status(slow).unwrap();
    assert!(done.iterations == 5 && done.current);
    let expect = 10.0 + done.iterations as f32 + 1000.0;
    wait_full(&e, |p| value(p) == expect);
    // It must really have stopped: permits given now are not taken and no result follows.
    gate.open(3);
    assert_eq!(e.slow_status(slow).unwrap().iterations, done.iterations, "it must really have stopped");
    assert_eq!(gate.left(), 3, "it must really have stopped");
    assert!(!e.slow_status(slow).unwrap().running);
}

#[test]
fn finished_slow_results_are_kept_for_only_a_few_other_images() {
    // As Keep filters does: each image gets its own copy of the layer, with a new id.
    let e = engine(1 << 30);
    let mut ids = Vec::new();
    for k in 0..7u64 {
        let s = source(64, 64, 100 + k);
        let mut st = Stack::default();
        let gate = Gate::default();
        let slow = st.add(Layer::new(Arc::new(FakeSlow { gate: gate.clone(), max: 2 }), &s.info));
        e.submit(s.clone(), &st.layers, None, true);
        wait_full(&e, |p| p.source == s.id);
        e.run_slow(slow);
        gate.open(2);
        until("the slow layer to finish both iterations", || e.slow_status(slow).is_some_and(|x| !x.running && x.iterations >= 2));
        wait_full(&e, |p| p.source == s.id && value(p) == 12.0);
        ids.push(slow);
    }
    // On the seventh image: the four images before it keep theirs, the two oldest have gone.
    assert!(e.slow_status(ids[0]).is_none() && e.slow_status(ids[1]).is_none());
    for id in &ids[2..] {
        assert!(e.slow_status(*id).is_some());
    }
}

#[test]
fn slow_layer_stops_when_a_layer_below_it_changes() {
    let s = source(64, 64, 8);
    let mut st = Stack::default();
    let below = st.add(layer(Add(Arc::new(AtomicUsize::new(0)), "below"), &s.info, 1.0));
    let gate = Gate::default();
    let slow = st.add(Layer::new(Arc::new(FakeSlow { gate: gate.clone(), max: 100_000 }), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 11.0);
    e.run_slow(slow);
    gate.open(2);
    until("two iterations", || e.slow_status(slow).is_some_and(|x| x.iterations >= 2));
    let i = st.index(below).unwrap();
    st.layers[i].params[0] = Value::Num(5.0);
    e.submit(s.clone(), &st.layers, None, true);
    // Its old result no longer applies: the input shows through.
    wait_full(&e, |p| value(p) == 15.0);
    until("the slow layer to stop", || !e.slow_status(slow).is_some_and(|x| x.running));
    assert!(!e.slow_status(slow).unwrap().current);
}

#[test]
fn stop_abandons_the_full_result_and_a_new_setting_starts_again() {
    let s = source(64, 64, 9);
    let done = Arc::new(AtomicUsize::new(0));
    let mut st = Stack::default();
    let open = Arc::new(AtomicBool::new(false));
    let id = st.add(layer(Held(open.clone(), done.clone()), &s.info, 1.0));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    until("the work to start", || e.progress().is_some());
    e.stop_current();
    until("the stop to take effect", || e.progress().is_none());
    // Let the gate go: the stopped work must not finish.
    open.store(true, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert!(e.poll().is_none(), "a stopped result must not appear");
    assert_eq!(done.load(Ordering::SeqCst), 0);
    let i = st.index(id).unwrap();
    st.layers[i].params[0] = Value::Num(2.0);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 12.0);
}

#[test]
fn the_plotted_response_is_what_the_filter_does() {
    use fsb_engine::filters::dsp::{self, BandShape};
    // A cosine that is one exact frequency of the transform: the output is the gain times it.
    let (w, h) = (256usize, 192usize);
    let st = Stop::never();
    for shape in [BandShape::Gaussian, BandShape::Butterworth(3)] {
        for (fine, coarse) in [(Some(6.0), None), (None, Some(40.0)), (Some(6.0), Some(40.0))] {
            for (kx, ky) in [(5usize, 0usize), (20, 9), (60, 40)] {
                let img: Vec<f32> = (0..w * h)
                    .map(|i| {
                        let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                        ((std::f64::consts::PI * kx as f64 * x / w as f64).cos() * (std::f64::consts::PI * ky as f64 * y / h as f64).cos()) as f32
                    })
                    .collect();
                let out = dsp::bandpass(&img, w, h, fine, coarse, shape, &st).unwrap();
                let f = ((kx as f64 / (2.0 * w as f64)).powi(2) + (ky as f64 / (2.0 * h as f64)).powi(2)).sqrt();
                let g = dsp::band_gain(f, fine, coarse, shape) as f32;
                let worst = img.iter().zip(&out).map(|(a, b)| (a * g - b).abs()).fold(0f32, f32::max);
                assert!(worst < 2e-4, "{shape:?} {fine:?} {coarse:?} ({kx},{ky}): off by {worst}");
            }
        }
    }
}

#[test]
fn the_mains_layer_keeps_its_measurement_while_strength_moves() {
    // Pixels with no wobble: nothing is above the noise, so nothing is changed.
    let (w, h) = (512usize, 256usize);
    let data: Vec<f32> = (0..w * h).map(|i| ((i % w) as f32 * 0.7).sin() * ((i / w) as f32 * 0.5).cos() * 100.0 + 200.0).collect();
    let mut info = ImageInfo { w, h, scale: Some(0.01), unit: "nm".into(), channels: vec!["A".into()], channel: 0, ..Default::default() };
    info.timing.dwell_s = Some(5e-6);
    info.timing.flyback_s = Some(500e-6);
    let s = Arc::new(Source { id: (77, 0, 0), version: 0, info: info.clone(), plane: Plane::new(w, h, data.clone()), path: PathBuf::new() });
    let mut st = Stack::default();
    let id = st.add(Layer::new(Registry::builtin().get("mains").unwrap(), &info));
    let e = engine(1 << 30);
    for k in 0..30 {
        let i = st.index(id).unwrap();
        st.layers[i].params[2] = Value::Num(0.2 + k as f64 * 0.02);
        e.submit(s.clone(), &st.layers, None, false);
        std::thread::sleep(Duration::from_millis(1));
    }
    e.submit(s.clone(), &st.layers, None, true);
    let p = wait_full(&e, |_| true);
    assert_eq!(p.plane.w, w);
    assert!(p.notes.iter().any(|(l, n)| *l == id && n.contains("50 Hz")), "the layer should say what it measured");
    assert!(p.errors.is_empty(), "{:?}", p.errors);
}

#[test]
fn the_mains_layer_asks_for_a_dwell_time_when_the_file_has_none() {
    let s = source(64, 64, 78);
    let mut st = Stack::default();
    let id = st.add(Layer::new(Registry::builtin().get("mains").unwrap(), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    let p = wait_full(&e, |_| true);
    assert!(p.errors.iter().any(|(l, m)| *l == id && m.contains("dwell")), "{:?}", p.errors);
    assert_eq!(value(&p), 10.0, "the image passes through unchanged");
}

/// A series held in memory: `frames` frames one after another in `data`, each like `info`.
struct Series {
    info: ImageInfo,
    frames: usize,
    data: Arc<Vec<f32>>,
}

impl Series {
    /// A list of layers on every frame, for the background video run.
    fn job(&self, layers: &[Layer]) -> fsb_engine::filters::video::VideoJob {
        list_engine::video_job(std::path::Path::new(""), &self.info, self.frames, self.data.clone(), layers)
    }
}

fn video(n: usize, w: usize) -> Arc<Series> {
    let info = ImageInfo { w, h: w, channels: vec!["A".into()], ..Default::default() };
    let data: Vec<f32> = (0..n).flat_map(|f| std::iter::repeat_n(f as f32, w * w)).collect();
    Arc::new(Series { info, frames: n, data: Arc::new(data) })
}

/// Records the order frames are finished in (their value is the frame number). While `hold` is
/// set, each frame waits at its start, stopping there if it is told to; `started` counts the
/// frames begun.
#[derive(Default)]
struct Order {
    log: Arc<Mutex<Vec<usize>>>,
    hold: Arc<AtomicBool>,
    started: Arc<AtomicUsize>,
}

impl Filter for Order {
    fn id(&self) -> &'static str {
        "order"
    }
    fn name(&self) -> &'static str {
        "order"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![]
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, _: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        while self.hold.load(Ordering::SeqCst) {
            cx.stop.check()?;
            std::thread::sleep(Duration::from_micros(200));
        }
        // A frame let go after it was told to stop isn't finished.
        cx.stop.check()?;
        self.log.lock().unwrap().push(p.data[0] as usize);
        Ok(p.data.iter().map(|v| v + 1000.0).collect())
    }
}

fn wait_video(v: &fsb_engine::filters::video::Video) -> fsb_engine::filters::video::VideoStatus {
    let t = Instant::now();
    loop {
        let s = v.status().unwrap();
        if s.finished && s.ms.is_some() {
            return s;
        }
        assert!(t.elapsed() < Duration::from_secs(120), "{s:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_video_is_processed_from_the_current_frame_outward() {
    use fsb_engine::filters::video::Video;
    let src = video(21, 8);
    let order = Order::default();
    let log = order.log.clone();
    let l = Layer::new(Arc::new(order), &src.info);
    let v = Video::new(2, 1 << 30, Box::new(|| {}));
    v.start(src.job(std::slice::from_ref(&l)), 10, false);
    let s = wait_video(&v);
    assert_eq!((s.done, s.total, s.limit), (21, 21, None));
    let order = log.lock().unwrap().clone();
    assert_eq!(&order[..6], &[10, 11, 9, 12, 13, 8], "nearest first, frames ahead counted as nearer");
    assert_eq!(v.frame(7).unwrap()[0], 1007.0);
    assert!(src.data[7 * 64] == 7.0, "the original must not change");
    assert_eq!(v.ready_runs(), vec![(0, 20)]);
}

#[test]
fn jumping_to_an_unfinished_frame_puts_it_first() {
    use fsb_engine::filters::video::Video;
    let src = video(200, 8);
    // Each frame waits until let go, so that what is tested is the order, not how fast it goes.
    let order = Order::default();
    let (log, hold, started) = (order.log.clone(), order.hold.clone(), order.started.clone());
    hold.store(true, Ordering::SeqCst);
    let l = Layer::new(Arc::new(order), &src.info);
    let v = Video::new(2, 1 << 30, Box::new(|| {}));
    v.start(src.job(std::slice::from_ref(&l)), 0, false);
    // The jump comes while the first frame is under way and the others are queued behind it.
    let t = Instant::now();
    while started.load(Ordering::SeqCst) == 0 {
        assert!(t.elapsed() < Duration::from_secs(120), "no frame was begun");
        std::thread::sleep(Duration::from_millis(1));
    }
    v.set_focus(150);
    hold.store(false, Ordering::SeqCst);
    while !v.is_ready(150) {
        assert!(t.elapsed() < Duration::from_secs(120), "frame 150 wasn't made");
        std::thread::sleep(Duration::from_millis(1));
    }
    let log = log.lock().unwrap().clone();
    assert_eq!(log.first(), Some(&150), "the jump must not wait for the queue or for the frame under way: {:?}", &log[..log.len().min(10)]);
    v.cancel();
    assert!(v.status().is_none());
}

#[test]
fn a_video_too_big_for_memory_keeps_the_frames_around_the_position() {
    use fsb_engine::filters::video::Video;
    let src = video(100, 16);
    let frame = 16 * 16 * 4;
    let l = Layer::new(Arc::new(Order::default()), &src.info);
    let v = Video::new(2, 12 * frame, Box::new(|| {}));
    v.start(src.job(std::slice::from_ref(&l)), 50, false);
    let s = wait_video(&v);
    assert_eq!((s.done, s.limit), (12, Some(12)));
    assert!(s.bytes <= s.budget);
    assert!(v.is_ready(50) && v.is_ready(57) && !v.is_ready(20));
    v.set_focus(20);
    let t = Instant::now();
    while !(v.is_ready(20) && v.is_ready(25) && v.status().unwrap().done == 12) {
        assert!(t.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!v.is_ready(50), "frames far from the position are dropped");
    assert!(v.status().unwrap().bytes <= 12 * frame);
}

#[test]
fn the_fake_slow_layer_is_not_in_the_add_menu() {
    let r = Registry::builtin();
    assert!(r.filters.iter().all(|f| f.id() != "fake_slow"));
    assert_eq!(r.filters.iter().filter(|f| f.slow()).map(|f| f.id()).collect::<Vec<_>>(), ["patch_pca"]);
    for id in ["gaussian", "median", "nlm", "fft", "mains", "fourier_noise", "local_wiener", "bragg", "flatten", "scanlines", "despike", "clahe", "sobel", "entropy", "channel_mix"] {
        assert!(r.get(id).is_some(), "{id}");
    }
}

/// Fails on the frame whose pixels hold this value; adds 1 to the others.
struct FailsOn(f32);
impl Filter for FailsOn {
    fn id(&self) -> &'static str {
        "fails_on"
    }
    fn name(&self) -> &'static str {
        "Fails"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        if p.data[0] == self.0 {
            return Err(FilterError::Msg("failed".into()));
        }
        Ok(p.data.iter().map(|v| v + 1.0).collect())
    }
}

#[test]
fn a_frame_a_layer_failed_on_is_never_offered_for_saving() {
    use fsb_engine::filters::video::Video;
    let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into()], ..Default::default() };
    let layers = vec![Layer::new(Arc::new(FailsOn(1.0)), &info)];
    let src = Series { info, frames: 3, data: Arc::new(vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0]) };
    let v = Video::new(1, 1 << 20, Box::new(|| {}));
    v.start(src.job(&layers), 0, false);
    let t = Instant::now();
    while !v.status().is_some_and(|s| s.finished) {
        assert!(t.elapsed() < Duration::from_secs(120), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(v.frame(1).is_some(), "the frame is still shown");
    assert!(v.finished_frame(1).is_none(), "but it must not be saved as processed");
    assert!(v.finished_frame(0).is_some() && v.finished_frame(2).is_some());
}

/// Like patch-PCA: the first run gives a quick result and then the final one; a later run gives
/// the final one straight away, from its stored fit.
struct QuickThenFinal(Arc<AtomicUsize>);
impl Filter for QuickThenFinal {
    fn id(&self) -> &'static str {
        "quick_then_final"
    }
    fn name(&self) -> &'static str {
        "quick then final"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.to_vec())
    }
    fn slow(&self) -> bool {
        true
    }
    fn iterate(&self, p: &Plane, _: &Params, _: &Cx, emit: &mut dyn FnMut(Vec<f32>)) -> Result<(), FilterError> {
        if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            emit(vec![1.0; p.data.len()]);
            // Long enough for the quick result to be computed and cached.
            std::thread::sleep(Duration::from_millis(150));
        }
        emit(vec![2.0; p.data.len()]);
        Ok(())
    }
}

#[test]
fn running_again_never_brings_back_the_quick_result_as_the_final_one() {
    let s = source(32, 32, 77);
    let mut st = Stack::default();
    let slow = st.add(Layer::new(Arc::new(QuickThenFinal(Arc::new(AtomicUsize::new(0)))), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 10.0);
    e.run_slow(slow);
    wait_full(&e, |p| value(p) == 2.0);
    let wait_stopped = || {
        let t = Instant::now();
        while e.slow_status(slow).is_none_or(|x| x.running) {
            assert!(t.elapsed() < Duration::from_secs(120), "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    wait_stopped();
    // The second run gives one result, the final one.
    e.run_slow(slow);
    let t = Instant::now();
    while e.slow_status(slow).is_none_or(|x| x.running || x.iterations != 1) {
        assert!(t.elapsed() < Duration::from_secs(120), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
    let want = e.result_key(&s, &st.layers);
    let got = wait_full(&e, |p| p.key == want);
    assert_eq!(value(&got), 2.0, "the quick result came back as the final one");
}

/// Gives one quick result, then waits to be stopped.
struct QuickOnly;
impl Filter for QuickOnly {
    fn id(&self) -> &'static str {
        "quick_only"
    }
    fn name(&self) -> &'static str {
        "quick only"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        Vec::new()
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        String::new()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.to_vec())
    }
    fn slow(&self) -> bool {
        true
    }
    fn iterate_marked(&self, p: &Plane, _: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
        emit(vec![1.0; p.data.len()], Quality::Interim);
        while !cx.stop.stale() {
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(FilterError::Cancelled)
    }
}

#[test]
fn a_quick_result_is_shown_as_a_preview_and_never_as_final() {
    let s = source(32, 32, 78);
    let mut st = Stack::default();
    let slow = st.add(Layer::new(Arc::new(QuickOnly), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(&e, |p| value(p) == 10.0);
    e.run_slow(slow);
    let t = Instant::now();
    loop {
        if let Some(p) = e.poll() {
            assert!(!(p.full && value(&p) == 1.0), "a quick result was published as final");
            if value(&p) == 1.0 {
                break;
            }
        }
        assert!(t.elapsed() < Duration::from_secs(120), "no preview arrived");
        std::thread::sleep(Duration::from_millis(1));
    }
    e.stop_slow(slow);
    let t = Instant::now();
    while e.slow_status(slow).unwrap().running {
        assert!(t.elapsed() < Duration::from_secs(120), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
    let x = e.slow_status(slow).unwrap();
    assert!(x.current && x.iterations == 1 && !x.complete, "stopped on a quick result: {x:?}");
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(200) {
        if let Some(p) = e.poll() {
            assert!(!(p.full && value(&p) == 1.0), "a quick result was published as final");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_quick_result_is_not_kept_as_a_frame_of_a_saved_video() {
    struct QuickThenStop;
    impl Filter for QuickThenStop {
        fn id(&self) -> &'static str { "quick_then_stop" }
        fn name(&self) -> &'static str { "quick then stop" }
        fn params(&self, _: &ImageInfo) -> Vec<ParamDef> { Vec::new() }
        fn summary(&self, _: &Params, _: &ImageInfo) -> String { String::new() }
        fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> { None }
        fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> { Ok(p.data.to_vec()) }
        fn slow(&self) -> bool { true }
        fn iterate_marked(&self, p: &Plane, _: &Params, _: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
            emit(vec![1.0; p.data.len()], Quality::Interim);
            Ok(())
        }
    }
    let info = ImageInfo { w: 2, h: 1, channels: vec!["A".into()], ..Default::default() };
    let layers = vec![Layer::new(Arc::new(QuickThenStop), &info)];
    let (_, failure) = list_engine::run_list(Plane::new(2, 1, vec![5.0, 5.0]), &info, &layers, true, false);
    assert!(failure.is_some_and(|e| e.layer == "quick then stop"));
}

#[test]
fn a_slow_layer_stops_when_no_layer_is_left() {
    let s = source(32, 32, 78);
    let mut st = Stack::default();
    let slow = st.add(Layer::new(Arc::new(QuickOnly), &s.info));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    e.run_slow(slow);
    let t = Instant::now();
    while e.slow_status(slow).is_none_or(|x| !x.running || x.iterations == 0) {
        assert!(t.elapsed() < Duration::from_secs(120), "it never started");
        std::thread::sleep(Duration::from_millis(1));
    }
    // What the window does when the only layer is deleted or switched off.
    e.clear();
    // Another image's run is left alone.
    e.stop_slow_of((s.id.0 + 1, s.id.1));
    std::thread::sleep(Duration::from_millis(30));
    assert!(e.slow_status(slow).is_some_and(|x| x.running));
    e.stop_slow_of((s.id.0, s.id.1));
    let t = Instant::now();
    while e.slow_status(slow).is_some_and(|x| x.running) {
        assert!(t.elapsed() < Duration::from_secs(120), "still running with no layer left");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_new_version_of_the_same_frame_gets_its_own_result() {
    // A pixel size set by hand, or a 4D file's next detector: the same file, channel and frame.
    let s = source(16, 16, 91);
    let mut st = Stack::default();
    st.add(layer(Add(Arc::new(AtomicUsize::new(0)), "a"), &s.info, 1.0));
    let e = engine(1 << 30);
    e.submit(s.clone(), &st.layers, None, true);
    let first = wait_full(&e, |p| p.version == 0);
    let v7 = Arc::new(Source { version: 7, ..(*s).clone() });
    e.submit(v7.clone(), &st.layers, None, true);
    let second = wait_full(&e, |p| p.version == 7);
    // The frame stays the frame; the result is the new version's own.
    assert_eq!(first.source, second.source);
    assert_eq!(second.source.2, 0);
    assert_ne!(e.result_key(&s, &st.layers), e.result_key(&v7, &st.layers));
}

#[test]
fn old_filter_names_still_give_their_filter() {
    let reg = Registry::builtin();
    let (f, set) = reg.by_name("absf").unwrap();
    assert_eq!((f.id(), set), ("fourier_noise", vec![(1, Value::Choice(1))]));
    assert_eq!(reg.by_name("wiener").unwrap().1, vec![(1, Value::Choice(0))]);
    assert!(reg.by_name("gaussian").unwrap().1.is_empty());
    assert!(reg.by_name("no_such_filter").is_none());
    assert_eq!(Registry::id_now("absf"), "fourier_noise");
    // Channel mix was called mix: it comes back by that name, with no setting of its own.
    let (f, set) = reg.by_name("mix").unwrap();
    assert_eq!((f.id(), set.is_empty()), ("channel_mix", true));
    assert!(reg.get("mix").is_none());
    assert_eq!(Registry::id_now("mix"), "channel_mix");
    assert_eq!(Registry::id_now("median"), "median");
}
#[test]
fn a_mask_from_a_blurred_copy_keeps_the_original_and_a_blend_mixes_it_back() {
    // Left half bright with a fine checker on it, right half dark: blurred, the checker goes, so
    // the image the mask keeps must be the original's.
    let (w, h) = (64, 48);
    let img: Vec<f32> = (0..w * h).map(|i| if i % w < w / 2 { 100.0 + 20.0 * ((i % w + i / w) % 2) as f32 } else { 10.0 }).collect();
    let info = ImageInfo { w, h, channels: vec!["A".into()], ..Default::default() };
    let src = Arc::new(Source { id: (77, 0, 0), version: 0, info: info.clone(), plane: Plane::new(w, h, img.clone()), path: PathBuf::new() });
    let reg = Registry::builtin();
    let blur = layer_of(&reg, "gaussian", &info, &[(0, Value::Num(2.0))]);
    let mask = layer_of(&reg, "mask", &info, &[(2, Value::Num(0.0))]);
    let e = engine(1 << 30);
    e.submit(src.clone(), &[blur.clone(), mask], None, true);
    let out = wait_full(&e, |_| true).plane;
    for y in [5, 24, 40] {
        assert_eq!(out.data[y * w + 5], img[y * w + 5], "kept from the original");
        assert_eq!(out.data[y * w + 60], 0.0, "taken away");
    }
    // Blend with the original at 1: the original again.
    let blend = layer_of(&reg, "blend", &info, &[(1, Value::Num(1.0))]);
    e.submit(src, &[blur, blend], None, true);
    let out = wait_full(&e, |p| p.plane.data[5] != 0.0).plane;
    assert_eq!(*out.data, img);
}

fn layer_of(reg: &Registry, id: &str, info: &ImageInfo, set: &[(usize, Value)]) -> Layer {
    let mut l = Layer::new(reg.get(id).unwrap(), info);
    for (i, v) in set {
        l.params[*i] = v.clone();
    }
    l
}

/// Every built-in filter gives exactly the same result on a frame handed over where it lies in a
/// series' pixels as on the same frame copied out, at full size and on a reduced preview.
#[test]
fn a_frame_given_by_its_place_in_a_series_filters_as_a_copy_of_it() {
    use std::sync::atomic::AtomicU32;
    let (w, h, n) = (48usize, 40usize, 3usize);
    let mut seed = 12345u64;
    let series: Vec<f32> = (0..w * h * n)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (x, y) = ((i % w) as f32, ((i / w) % h) as f32);
            100.0 + 30.0 * (x * 0.7).sin() * (y * 0.5).cos() + (seed % 1000) as f32 * 0.02
        })
        .collect();
    let series = Arc::new(series);
    let info = ImageInfo { w, h, scale: Some(0.02), unit: "nm".into(), channels: vec!["HAADF".into()], ..Default::default() };
    let reg = Registry::builtin();
    let mut checked = 0;
    for f in &reg.filters {
        if !f.available(&info) {
            continue;
        }
        let v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        for frame in [1, 2] {
            let shared = Plane::frame_of(series.clone(), w, h, frame);
            let copied = Plane::new(w, h, series[frame * w * h..(frame + 1) * w * h].to_vec());
            assert_eq!(&shared.data[..], &copied.data[..]);
            let run = |p: &Plane| {
                let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
                let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
                f.apply_plane(p, &v, &cx).map(|q| (q.w, q.h, q.data.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()))
            };
            let (a, b) = (run(&shared), run(&copied));
            assert!(a == b, "{} on frame {frame}: {:?} against {:?}", f.id(), a.as_ref().map(|x| (x.0, x.1)), b.as_ref().map(|x| (x.0, x.1)));
            if a.is_ok() {
                checked += 1;
            }
        }
    }
    assert!(checked >= 30, "only {checked} results compared");
}

/// One image with a gated slow layer on it, submitted; `(source, layer, gate)`.
fn gated(e: &Engine, id: u64, max: usize) -> (Arc<Source>, u64, Gate) {
    let s = source(64, 64, id);
    let gate = Gate::default();
    let mut st = Stack::default();
    let slow = st.add(Layer::new(Arc::new(FakeSlow { gate: gate.clone(), max }), &s.info));
    e.submit(s.clone(), &st.layers, None, true);
    wait_full(e, |p| p.source == s.id);
    (s, slow, gate)
}

/// Runs the layer and waits until it holds the turn and has made one result.
fn running_first(e: &Engine, slow: u64, gate: &Gate) {
    e.run_slow(slow);
    gate.open(1);
    until("the first run's first result", || e.slow_status(slow).is_some_and(|x| x.iterations >= 1));
    assert!(!e.slow_status(slow).unwrap().queued);
}

#[test]
fn a_second_run_waits_for_the_first_and_then_runs() {
    let q = fsb_engine::lanes::Queue::new();
    let e = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, first, g1) = gated(&e, 200, 10_000);
    running_first(&e, first, &g1);
    let (_, second, g2) = gated(&e, 201, 1);
    e.run_slow(second);
    until("the second run to be queued", || e.slow_status(second).is_some_and(|x| x.running && x.queued) && q.state().1.len() == 1);
    g2.open(1);
    assert_eq!(q.state().1.len(), 1);
    assert_eq!(e.slow_status(second).unwrap().iterations, 0);
    assert_eq!(g2.left(), 1);
    e.stop_slow(first);
    until("the second run to start and finish", || e.slow_status(second).is_some_and(|x| !x.running && x.iterations == 1));
    assert!(!e.slow_status(second).unwrap().queued);
    until("the queue to empty", || !q.busy());
}

#[test]
fn stop_on_a_queued_run_takes_it_out_and_it_never_runs() {
    let q = fsb_engine::lanes::Queue::new();
    let e = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, first, g1) = gated(&e, 210, 10_000);
    running_first(&e, first, &g1);
    let (_, second, g2) = gated(&e, 211, 5);
    e.run_slow(second);
    until("the second run to be queued", || e.slow_status(second).is_some_and(|x| x.queued));
    e.stop_slow(second);
    until("the second run to leave", || e.slow_status(second).is_some_and(|x| !x.running) && q.state().1.is_empty());
    e.stop_slow(first);
    until("the first run to end", || !q.busy());
    g2.open(1);
    // Nothing holds the turn, so nothing is running it.
    assert!(!q.busy());
    assert_eq!(e.slow_status(second).unwrap().iterations, 0);
    assert_eq!(g2.left(), 1);
}

#[test]
fn the_file_on_screen_goes_first_and_single_jobs_go_before_bulk() {
    let q = fsb_engine::lanes::Queue::new();
    let e = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, first, g1) = gated(&e, 220, 10_000);
    running_first(&e, first, &g1);
    let (_, second, g2) = gated(&e, 221, 10_000);
    e.run_slow(second);
    until("the second run to be queued", || e.slow_status(second).is_some_and(|x| x.queued));
    let (s3, third, g3) = gated(&e, 222, 10_000);
    e.run_slow(third);
    until("two runs queued", || q.state().1.len() == 2);
    // A bulk job that arrived before them all gives way to both.
    let (tx, rx) = std::sync::mpsc::channel();
    let q2 = q.clone();
    let bulk = std::thread::spawn(move || {
        let turn = q2.enter(fsb_engine::lanes::Ticket { file: Some(1), quick: true, bulk: true, beside: false, label: "bulk".into(), stop: fsb_engine::task::Stop::never() }).unwrap();
        tx.send(()).unwrap();
        drop(turn);
    });
    until("three waiting", || q.state().1.len() == 3);
    // The third image is on screen: its run goes before the second's.
    q.set_front(Some(s3.id.0));
    g2.open(1);
    g3.open(1);
    e.stop_slow(first);
    until("the third run to start", || e.slow_status(third).is_some_and(|x| !x.queued && x.iterations >= 1));
    assert!(e.slow_status(second).unwrap().queued);
    e.stop_slow(third);
    until("the second run to start", || e.slow_status(second).is_some_and(|x| !x.queued && x.iterations >= 1));
    assert!(rx.try_recv().is_err(), "the bulk job went before a single one");
    e.stop_slow(second);
    rx.recv_timeout(Duration::from_secs(60)).unwrap();
    bulk.join().unwrap();
}

#[test]
fn a_replaced_run_leaves_the_queue() {
    let q = fsb_engine::lanes::Queue::new();
    let e = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, first, g1) = gated(&e, 230, 10_000);
    running_first(&e, first, &g1);
    let (_, second, g2) = gated(&e, 231, 1);
    e.run_slow(second);
    until("the run to be queued", || q.waiting_ids().len() == 1);
    let older = q.waiting_ids()[0];
    e.run_slow(second);
    // Only the newer one stays.
    until("the older ticket to leave", || q.waiting_ids().iter().all(|&i| i > older) && !q.waiting_ids().is_empty());
    assert_eq!(q.waiting_ids().len(), 1);
    e.stop_slow(first);
    g2.open(1);
    until("the run to finish", || e.slow_status(second).is_some_and(|x| !x.running && x.iterations == 1));
    until("the queue to empty", || !q.busy());
    assert_eq!(g2.left(), 0);
}

#[test]
fn engines_with_queues_of_their_own_do_not_wait_for_each_other() {
    let e1 = engine(1 << 30);
    let e2 = engine(1 << 30);
    let (_, first, g1) = gated(&e1, 240, 10_000);
    running_first(&e1, first, &g1);
    let (_, second, g2) = gated(&e2, 241, 1);
    running_first(&e2, second, &g2);
}

#[test]
fn dropping_an_engine_frees_its_waiting_runs() {
    let q = fsb_engine::lanes::Queue::new();
    let e1 = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, first, g1) = gated(&e1, 250, 10_000);
    running_first(&e1, first, &g1);
    let e2 = Engine::with_queue(1 << 30, q.clone(), Box::new(|| {}));
    let (_, second, _g2) = gated(&e2, 251, 1);
    e2.run_slow(second);
    until("the run to be queued", || q.state().1.len() == 1);
    drop(e2);
    until("the waiting run to be freed", || q.state().1.is_empty());
    assert!(q.busy());
}
