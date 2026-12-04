//! Tests of a file's scan read in the background through the engine, and of what a 4D file's
//! outputs are, on a small made-up Merlin file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use super::*;
use crate::filters::Plane;

/// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 at the
/// middle on a faint background.
fn tiny_file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("stem_files_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scan.mib");
    let mut bytes = Vec::new();
    for f in 0..64u32 {
        let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
        h.resize(64, b' ');
        bytes.extend(h);
        for p in 0..256u32 {
            let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
            let v: u16 = if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + (p % 3) as u16 };
            bytes.extend(v.to_be_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn file_id(path: &Path, version: u64) -> FileId {
    FileId { key: 1, path: path.to_path_buf(), version }
}

/// A graph of the one file, and what asks for its scan.
struct Rig {
    graph: Arc<Graph>,
    node: BoxId,
}

impl Rig {
    fn new(file: FileId) -> Rig {
        let node = Node::new(What::File(FileSpec::Fixed(file)), Vec::new());
        let id = node.id;
        let mut graph = Graph::default();
        graph.add(node);
        Rig { graph: Arc::new(graph), node: id }
    }
    /// The same file box, with the file's new version.
    fn again(&self, file: FileId) -> Rig {
        let mut node = Node::new(What::File(FileSpec::Fixed(file)), Vec::new());
        node.id = self.node;
        let mut graph = Graph::default();
        graph.add(node);
        Rig { graph: Arc::new(graph), node: self.node }
    }
    fn ask(&self, files: &Arc<dyn Files>) -> Request {
        let asks = vec![Asked::Output(OutRef::new(self.node, "4D scan"))];
        Request { graph: self.graph.clone(), files: files.clone(), following: None, pictures: vec![Picture { asks, frame: 0, on_screen: None }], settled: true }
    }
}

/// Disk files, with a scan that waits for the test to let it go.
struct Slow {
    disk: OnDisk,
    open: Arc<AtomicBool>,
    started: Arc<AtomicUsize>,
}

impl Files for Slow {
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)> {
        self.disk.outputs(file)
    }
    fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<Plane, String> {
        self.disk.image(file, output, frame)
    }
    fn scan(&self, file: &FileId, output: &str, read: &Read) -> Result<Scan, String> {
        // Some patterns in, with their totals.
        read.done.store(read.total, Ordering::Relaxed);
        for (i, v) in read.live.iter().enumerate() {
            v.store((i as f32).to_bits(), Ordering::Relaxed);
        }
        self.started.fetch_add(1, Ordering::SeqCst);
        while !self.open.load(Ordering::SeqCst) {
            if read.flag().load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.disk.scan(file, output, read)
    }
}

fn engine() -> Engine {
    Engine::new(1 << 28, Box::new(|| {}))
}

fn wait(e: &Engine, ok: impl Fn(&Results) -> bool) -> Results {
    let t = Instant::now();
    loop {
        if let Some(r) = e.poll().filter(&ok) {
            return r;
        }
        assert!(t.elapsed() < Duration::from_secs(60), "gave up waiting for results that fit");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn until(what: &str, mut cond: impl FnMut() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(60), "gave up waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn scan_of(r: &Results) -> Option<Scan> {
    match &r.shown.first()?.data {
        Ok(Data::FourD(s)) => Some(s.clone()),
        _ => None,
    }
}

#[test]
fn a_4d_file_gives_one_output_its_scan() {
    let path = tiny_file("outputs");
    let mut disk = OnDisk::new();
    let file = file_id(&path, 0);
    let outs = disk.outputs(&file);
    assert_eq!(outs.len(), 1);
    assert_eq!((outs[0].0.key.as_str(), outs[0].0.name.as_str(), outs[0].0.kind), ("4D scan", "4D scan", DataKind::FourD));
    let Shape::FourD { scan, det, convergence, kv, quad, .. } = &outs[0].1 else { panic!("not a scan: {:?}", outs[0].1) };
    assert_eq!((*scan, *det, *convergence, *kv, *quad), ([8, 8], [16, 16], None, None, false));
    // It is not an image to read frames of.
    assert!(disk.image(&file, "4D scan", 0).is_err());
    // A convergence set by hand is the file's.
    disk.set_convergence(&path, 21.5);
    let made = FileId { version: 1, ..file };
    let Shape::FourD { convergence, .. } = &disk.outputs(&made)[0].1 else { panic!("not a scan") };
    assert_eq!(*convergence, Some(21.5));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_scan_is_read_in_the_background_and_kept_by_the_file_whatever_its_version() {
    let path = tiny_file("engine");
    let (open, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let files: Arc<dyn Files> = Arc::new(Slow { disk: OnDisk::new(), open: open.clone(), started: started.clone() });
    let rig = Rig::new(file_id(&path, 0));
    let e = engine();
    e.submit(rig.ask(&files));
    // Working, with the file being read and its totals so far.
    let r = wait(&e, |r| r.shown.len() == 1 && r.reading.first().is_some_and(|x| x.totals.is_some()));
    assert!(matches!(r.shown[0].data, Err(Absent::Working)));
    let reading = &r.reading[0];
    assert_eq!((reading.node, reading.output.as_str(), reading.what.as_str()), (rig.node, "4D scan", "Reading patterns"));
    let totals = reading.totals.as_ref().unwrap();
    assert_eq!((totals.w, totals.h, totals.data[9]), (8, 8, 9.0));
    let bars = e.work();
    assert_eq!(bars.len(), 1);
    assert!(bars[0].stop.is_some() && bars[0].what == "Reading patterns");
    assert_eq!(started.load(Ordering::SeqCst), 1);
    // Asked again while it reads: no second read.
    e.submit(Request { settled: false, ..rig.ask(&files) });
    open.store(true, Ordering::SeqCst);
    let r = wait(&e, |r| scan_of(r).is_some());
    assert_eq!(started.load(Ordering::SeqCst), 1);
    assert!(r.reading.is_empty());
    let first = scan_of(&r).unwrap();
    drop(r);
    assert_eq!((first.held.scan, first.held.det, first.held.bin), ([8, 8], [16, 16], 1));
    assert!(first.full.is_none() && first.cross.is_none() && first.left_out.is_none());
    until("the work to end", || e.work().is_empty());
    // Kept: another look reads nothing.
    e.submit(Request { settled: false, pictures: rig.ask(&files).pictures, ..rig.ask(&files) });
    assert_eq!(started.load(Ordering::SeqCst), 1);
    // The file with a new version (a convergence set by hand): its patterns are the same ones,
    // in a scan with the new facts, and nothing is read.
    let mut disk = OnDisk::new();
    disk.set_convergence(&path, 21.5);
    let files2: Arc<dyn Files> = Arc::new(Slow { disk, open: open.clone(), started: started.clone() });
    let rig2 = rig.again(file_id(&path, 1));
    e.submit(rig2.ask(&files2));
    let r = wait(&e, |r| scan_of(r).is_some());
    let second = scan_of(&r).unwrap();
    drop(r);
    assert!(Arc::ptr_eq(&first.held, &second.held));
    assert_eq!((first.microscope.semi_angle, second.microscope.semi_angle), (None, Some(0.0215)));
    assert!(Arc::ptr_eq(&first.cube, &second.cube));
    // Taking the file box out of the graph lets go of what it kept.
    let weak: Weak<_> = Arc::downgrade(&first.held);
    drop((first, second));
    assert!(e.big_bytes() > 0);
    let empty = Request { graph: Arc::new(Graph::default()), pictures: Vec::new(), ..rig.ask(&files) };
    e.submit(empty);
    until("the scan to be let go", || e.big_bytes() == 0 && weak.upgrade().is_none());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_read_the_user_stops_says_so_and_is_read_again_when_run() {
    let path = tiny_file("stop");
    let (open, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let files: Arc<dyn Files> = Arc::new(Slow { disk: OnDisk::new(), open: open.clone(), started: started.clone() });
    let rig = Rig::new(file_id(&path, 0));
    let e = engine();
    e.submit(rig.ask(&files));
    until("the read to start", || started.load(Ordering::SeqCst) == 1);
    let bars = e.work();
    bars[0].stop.as_ref().unwrap().store(true, Ordering::Relaxed);
    until("the read to end", || e.work().is_empty());
    e.submit(Request { settled: false, ..rig.ask(&files) });
    let r = wait(&e, |r| r.shown.len() == 1 && matches!(&r.shown[0].data, Err(Absent::Failed(m)) if m == "Stopped"));
    assert!(r.reading.is_empty());
    assert_eq!(started.load(Ordering::SeqCst), 1);
    // Run, it is read again.
    open.store(true, Ordering::SeqCst);
    e.run(rig.node);
    let r = wait(&e, |r| scan_of(r).is_some());
    assert!(scan_of(&r).is_some());
    assert_eq!(started.load(Ordering::SeqCst), 2);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn work_out_reads_a_scan_on_the_callers_thread() {
    let path = tiny_file("now");
    let files: Arc<dyn Files> = Arc::new(OnDisk::new());
    let rig = Rig::new(file_id(&path, 0));
    let kept = Kept::new(1 << 28);
    let stop = crate::filters::Stop::never();
    let out = OutRef::new(rig.node, "4D scan");
    let worked = work_out(&kept, &rig.graph, &files, None, &out, 0, &Now { run_slow: true, stop_at_failure: false, stop: &stop, channels: None }).unwrap();
    assert!(matches!(&worked.data, Ok(Data::FourD(s)) if s.held.scan == [8, 8]));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn two_4d_files_in_one_graph_are_both_read() {
    let (a, b) = (tiny_file("two_a"), tiny_file("two_b"));
    let (na, nb) = (Node::new(What::File(FileSpec::Fixed(FileId { key: 1, path: a.clone(), version: 0 })), Vec::new()), Node::new(What::File(FileSpec::Fixed(FileId { key: 2, path: b.clone(), version: 0 })), Vec::new()));
    let (ia, ib) = (na.id, nb.id);
    let mut graph = Graph::default();
    graph.add(na);
    graph.add(nb);
    let files: Arc<dyn Files> = Arc::new(OnDisk::new());
    let asks = vec![Asked::Output(OutRef::new(ia, "4D scan")), Asked::Output(OutRef::new(ib, "4D scan"))];
    let e = engine();
    e.submit(Request { graph: Arc::new(graph), files, following: None, pictures: vec![Picture { asks, frame: 0, on_screen: None }], settled: true });
    let r = wait(&e, |r| r.shown.len() == 2 && r.shown.iter().all(|s| matches!(s.data, Ok(Data::FourD(_)))));
    let scans: Vec<Scan> = r.shown.iter().map(|s| match &s.data { Ok(Data::FourD(s)) => s.clone(), _ => unreachable!() }).collect();
    assert!(!Arc::ptr_eq(&scans[0].held, &scans[1].held));
    assert_eq!(scans.iter().map(|s| (s.held.scan, s.held.det, s.held.bin)).collect::<Vec<_>>(), vec![([8, 8], [16, 16], 1); 2]);
    for p in [a, b] {
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}

#[test]
fn a_scan_that_cannot_be_held_even_binned_says_not_enough_memory() {
    let path = tiny_file("no_room");
    let slot = std::sync::Mutex::new(None);
    let (done, stop, binned) = (AtomicUsize::new(0), Arc::new(AtomicBool::new(false)), AtomicUsize::new(0));
    let none = crate::fourd::read::hold_file_in(0, &path, &done, &stop, &slot, &[], &binned);
    assert_eq!(none.err().as_deref(), Some("Not enough memory"));
    // With room it is held.
    assert!(crate::fourd::read::hold_file_in(1 << 30, &path, &done, &stop, &slot, &[], &binned).is_ok());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
