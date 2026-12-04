//! The walk back from each thing asked for through the results kept, working out what is missing
//! (`Walk`): a file's frames (`file_full`, `FileChannels`), a box's inputs (`Brought`), and the
//! images of a series handed to a box that works on a whole series as it asks (`Feeder`).

use super::*;

/// Whether a run still goes with its box's settings and what is wired into it in this request.
pub(super) fn run_matches(req: &Req, id: BoxId, j: &RunJob, runs: &HashMap<BoxId, Ran>) -> bool {
    let Some((node, def)) = req.boxed(id) else { return false };
    node.on && def.runs(&node.v) == Runs::OnRun && Names::new(req, req.frame_of(id), Some(runs)).base(node, def, Level::Full) == j.key
}

/// The run of a box that runs on Run is making its outputs again for settings of how its result is read out, or has outputs made before them.
fn being_read(j: &RunJob, node: &Node, def: &Arc<dyn BoxDef>) -> bool {
    if j.latest.is_empty() { j.again && j.running } else { j.read != readout_hash(node, def) }
}

/// What a box that runs in the background answers with.
pub(super) enum BgAnswer {
    /// Results by output, their number, and whether they are the finished ones for the name.
    Made(Vec<(String, Data)>, u64, bool),
    Failed(String),
    Working,
    /// Stopped with nothing.
    Ended,
}

/// A file's output at full size: kept from before, or read and kept.
fn file_full(sh: &Store, req: &Req, o: &OutRef, frame: usize) -> Got {
    let Some((file, shape, at)) = req.file_output(o, frame) else { return Err(req.file_miss(o)) };
    let name = file_name(file, &o.output, at);
    if let Some(d) = sh.cache.lock().unwrap().get(name) {
        return Ok(d);
    }
    let p = req.files.image(file, &o.output, at.unwrap_or(0)).map_err(|m| Miss::Absent(Absent::Failed(m)))?;
    let (info, values) = match shape {
        Shape::Image { info, values, .. } => (info.clone(), values.clone()),
        _ => (ImageInfo { w: p.w, h: p.h, ..Default::default() }, Values::counts()),
    };
    let d = Data::Image(Image { part: Part::whole(p.w, p.h, 1), w: p.w, h: p.h, data: p.data, frames: 1, info: Arc::new(info), values });
    sh.cache.lock().unwrap().put(name, d.clone(), o.node);
    Ok(d)
}

/// The other channels of the file a box's image came from, read once and kept, at the level
/// being worked out.
pub(super) struct FileChannels {
    pub(super) sh: Arc<Store>,
    pub(super) req: Arc<Req>,
    /// The file output the box's image came from.
    pub(super) root: OutRef,
    pub(super) frame: usize,
    pub(super) lv: Level,
}

impl Channels for FileChannels {
    fn get(&self, ch: usize) -> Result<Plane, String> {
        let Some(def) = self.req.filed.get(&self.root.node).and_then(|f| f.1.get(ch)) else { return Err(format!("the file has no channel {}", ch + 1)) };
        let o = OutRef { node: self.root.node, output: def.0.key.clone() };
        let plane = |d: Data| match d {
            Data::Image(i) => Ok(i.frame(0)),
            _ => Err("not an image".to_string()),
        };
        let said = |m: Miss| match m {
            Miss::Absent(Absent::Failed(m)) => m,
            _ => "no such channel".to_string(),
        };
        let at = Names::new(&self.req, self.frame, None).name(&o, self.lv);
        if self.lv != Level::Full {
            if let Some(d) = self.sh.cache.lock().unwrap().get(at) {
                return plane(d);
            }
        }
        let full = file_full(&self.sh, &self.req, &o, self.frame).map_err(said)?;
        let size = |d: &Data| match d {
            Data::Image(i) => (i.w, i.h),
            _ => (0, 0),
        };
        // An image of another size goes as it is: the box says so.
        if self.lv == Level::Full || file_full(&self.sh, &self.req, &self.root, self.frame).is_ok_and(|r| size(&r) != size(&full)) {
            return plane(full);
        }
        let d = derive(&full, self.lv);
        self.sh.cache.lock().unwrap().put(at, d.clone(), o.node);
        plane(d)
    }
}

/// What one wire brings to a box about to run: the data, or for a box that works on a whole
/// series, an image as its frames.
pub(super) enum Brought<'a> {
    One(Data),
    Series(Feeder<'a>),
}

impl Brought<'_> {
    /// As it is handed to the box.
    pub(super) fn handed(&self) -> In<'_> {
        match self {
            Brought::One(d) => In::One(d.clone()),
            Brought::Series(f) => In::Series(f),
        }
    }
}

/// The frames of what one wire brings, each worked out when the box asks for it. Each call is a
/// walk of its own, which shares with the others only what is kept, behind its locks, so a box
/// may ask from several threads at once. No lock is held while a box runs. Two threads that ask
/// for the same frame at the same moment both work it out, to the same result under the same
/// name.
pub(super) struct Feeder<'a> {
    pub(super) sh: &'a Arc<Store>,
    pub(super) req: &'a Arc<Req>,
    pub(super) lv: Level,
    pub(super) stop: &'a Stop,
    pub(super) runs: &'a HashMap<BoxId, Ran>,
    pub(super) wanted: &'a [OutRef],
    pub(super) inline: bool,
    pub(super) told: Option<&'a Told>,
    pub(super) channels: Option<&'a dyn Channels>,
    /// What the wire comes from, the box it goes to, and what it will be.
    pub(super) from: OutRef,
    pub(super) reader: BoxId,
    pub(super) shape: Shape,
    /// Why a frame asked for wasn't there, the first time.
    missed: Mutex<Option<Absent>>,
}

impl Series for Feeder<'_> {
    fn frames(&self) -> usize {
        match &self.shape {
            Shape::Image { frames, .. } => (*frames).max(1),
            _ => 1,
        }
    }
    fn frame(&self, k: usize) -> Result<Image, FilterError> {
        if self.told.is_some_and(|t| t.ended.load(Ordering::Relaxed)) {
            return Err(FilterError::Cancelled);
        }
        let mut walk = Walk::new(self.sh, self.req, k, self.lv, self.stop, self.runs, self.wanted).now(self.inline, self.told, self.channels);
        match walk.get(&self.from)? {
            Ok(Data::Image(i)) => Ok(i),
            Ok(_) => Err(FilterError::Msg("not an image".into())),
            Err(m) => {
                self.missed.lock().unwrap().get_or_insert(m.read_by(self.reader, self.from.node));
                Err(FilterError::Msg("a frame wired in is missing".into()))
            }
        }
    }
}

/// Who a walk for [`work_out`] tells of the first box that failed, with what it passed on, and
/// whether the work ends there.
pub(super) struct Told {
    pub(super) first: Mutex<Option<(BoxId, String, Option<Data>)>>,
    pub(super) end_there: bool,
    pub(super) ended: AtomicBool,
}

impl Told {
    /// Takes a box's failure, if it is the first. Cancelled if the work ends there.
    fn fail(&self, node: BoxId, m: String, passed: Option<Data>) -> Result<(), Cancelled> {
        self.first.lock().unwrap().get_or_insert((node, m, passed));
        if self.end_there {
            self.ended.store(true, Ordering::Relaxed);
            return Err(Cancelled);
        }
        Ok(())
    }
}

/// One walk back from what is wanted, at one level, through what is kept.
pub(super) struct Walk<'a> {
    pub(super) sh: &'a Arc<Store>,
    pub(super) req: &'a Arc<Req>,
    pub(super) frame: usize,
    pub(super) lv: Level,
    pub(super) stop: &'a Stop,
    pub(super) names: Names<'a>,
    pub(super) runs: &'a HashMap<BoxId, Ran>,
    /// Every output behind what this walk is for: a box is asked for all of its outputs among
    /// them in one run.
    pub(super) wanted: &'a [OutRef],
    /// For the bar: how many boxes the walk runs, and how many it has.
    to_run: u32,
    ran: u32,
    /// What the walk has in hand, by name at its level.
    pub(super) got: HashMap<u64, Got>,
    /// Boxes that run on Run are run here, to their end, not looked up among the runs.
    pub(super) inline: bool,
    /// The bar is not for this walk: it is for a frame a box asked for, or on the caller's thread.
    quiet: bool,
    /// Who is told of the first box that fails.
    pub(super) told: Option<&'a Told>,
    /// The other channels of the file, where the caller holds them: a box is given these, not
    /// the file's own read through the request's files.
    pub(super) channels: Option<&'a dyn Channels>,
}

impl<'a> Walk<'a> {
    pub(super) fn new(sh: &'a Arc<Store>, req: &'a Arc<Req>, frame: usize, lv: Level, stop: &'a Stop, runs: &'a HashMap<BoxId, Ran>, wanted: &'a [OutRef]) -> Self {
        sh.sweep(req);
        Self::bare(sh, req, frame, lv, stop, runs, wanted)
    }

    /// As [`Walk::new`], without letting go of what is kept for boxes not in `req`: for a walk on
    /// a request that may be an old one by now.
    pub(super) fn bare(sh: &'a Arc<Store>, req: &'a Arc<Req>, frame: usize, lv: Level, stop: &'a Stop, runs: &'a HashMap<BoxId, Ran>, wanted: &'a [OutRef]) -> Self {
        Walk { sh, req, frame, lv, stop, names: Names::new(req, frame, Some(runs)), runs, wanted, to_run: 0, ran: 0, got: HashMap::new(), inline: false, quiet: false, told: None, channels: None }
    }

    /// The walk as one the bar is not for: for a frame a box asked for, or for [`work_out`].
    pub(super) fn now(mut self, inline: bool, told: Option<&'a Told>, channels: Option<&'a dyn Channels>) -> Self {
        (self.inline, self.names.inline, self.quiet, self.told, self.channels) = (inline, inline, true, told, channels);
        self
    }

    /// `work` done as on another frame.
    fn at_frame<R>(&mut self, frame: usize, work: impl FnOnce(&mut Self) -> R) -> R {
        let was = std::mem::replace(&mut self.frame, frame);
        self.names.frame = frame;
        let r = work(self);
        (self.frame, self.names.frame) = (was, was);
        r
    }

    pub(super) fn get(&mut self, o: &OutRef) -> Result<Got, Cancelled> {
        let at = self.names.name(o, self.lv);
        if let Some(g) = self.got.get(&at) {
            return Ok(g.clone());
        }
        let g = self.find(o, at)?;
        self.got.insert(at, g.clone());
        Ok(g)
    }

    /// What is kept under a name at this level, or at full size, which is then brought to it.
    pub(super) fn kept(&self, at: u64, full: u64, owner: BoxId) -> Option<Data> {
        let mut c = self.sh.cache.lock().unwrap();
        if let Some(d) = c.get(at) {
            return Some(d);
        }
        if self.lv == Level::Full {
            return None;
        }
        let d = c.get(full)?;
        drop(c);
        let d = derive(&d, self.lv);
        self.sh.cache.lock().unwrap().put(at, d.clone(), owner);
        Some(d)
    }

    fn is_kept(&mut self, o: &OutRef) -> bool {
        let (at, full) = (self.names.stored(o, self.lv), self.names.stored(o, Level::Full));
        let c = self.sh.cache.lock().unwrap();
        c.has(at) || c.has(full)
    }

    pub(super) fn find(&mut self, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else {
            // A scan or spectrum image is read in the background, and kept as long as the file
            // output is in the graph.
            if let Some((_, shape, _)) = req.file_output(o, self.frame) {
                if matches!(shape.kind(), DataKind::FourD | DataKind::SpectrumImage) {
                    return Ok(self.file_big(o, at));
                }
            }
            // A file's output, read at full size and brought to the level.
            let full = self.names.name(o, Level::Full);
            if let Some(d) = self.kept(at, full, o.node) {
                return Ok(Ok(d));
            }
            return Ok(file_full(self.sh, req, o, self.frame).map(|d| {
                if self.lv == Level::Full {
                    return d;
                }
                let d = derive(&d, self.lv);
                self.sh.cache.lock().unwrap().put(at, d.clone(), o.node);
                d
            }));
        };
        // Switched off: what its main input brings.
        if let Some(main) = req.passed(node, def) {
            let Some(from) = main else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
            return Ok(self.get(&from)?.map_err(|m| Miss::Absent(m.read_by(node.id, from.node))));
        }
        let kind = if o.output == REMOVED { Frames::Each } else { req.kind(node.id) };
        // It picks frames: the frame it picks of what it reads, and the box is not run.
        if let Frames::Picked { first, count } = kind {
            let Some(from) = req.picked_from(node, def) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
            let frame = first + self.frame.min(count.max(1) - 1);
            return Ok(self.at_frame(frame, |walk| walk.get(&from))?.map_err(|m| Miss::Absent(m.read_by(node.id, from.node))));
        }
        if kind == (Frames::Series { all_at_once: true }) {
            return self.of_run(node, def, o, at);
        }
        let full = self.names.name(o, Level::Full);
        if let Some(d) = self.kept(at, full, o.node) {
            // Kept from a box that failed, it is the box's input passed on.
            if let Some(told) = self.told {
                let failed = self.sh.errs.lock().unwrap().get(&full).cloned();
                if let Some(m) = failed {
                    told.fail(node.id, m, Some(d.clone()))?;
                }
            }
            return Ok(Ok(d));
        }
        if let Some(m) = self.sh.failed.lock().unwrap().get(&at) {
            return Ok(Err(Miss::Absent(Absent::Failed(m.clone()))));
        }
        if o.output == REMOVED {
            return self.removed(node, def, at);
        }
        self.run_box(node, def, o, at, kind)
    }

    /// Runs a box, or for one that runs on Run finds what its run has made.
    fn run_box(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64, kind: Frames) -> Result<Got, Cancelled> {
        match def.runs(&node.v) {
            Runs::WithRequest => self.work(node, def, o, at),
            Runs::OnRun if self.inline => self.work(node, def, o, at),
            Runs::OnRun if kind == Frames::Each => self.ran(node, def, o, at),
            Runs::OnRun if kind == (Frames::Series { all_at_once: true }) => self.ran_whole(node, def, o),
            Runs::OnRun => Ok(Err(Miss::Absent(Absent::Failed("Boxes that work on a whole series can't be run in the background yet".into())))),
            Runs::Background if self.inline => self.work(node, def, o, at),
            Runs::Background if kind == Frames::Each => self.background(node, def, o, at),
            Runs::Background => Ok(Err(Miss::Absent(Absent::Failed("Boxes that work on a whole series can't be run in the background yet".into())))),
        }
    }

    /// A file's scan or spectrum image: kept from before, or read in the background (on the
    /// caller's thread where the walk is for [`work_out`], or the store has no engine).
    fn file_big(&mut self, o: &OutRef, at: u64) -> Got {
        let req = self.req;
        let Some((file, shape, _)) = req.file_output(o, self.frame) else { return Err(req.file_miss(o)) };
        let name = file_name(file, &o.output, None);
        let found = |sh: &Store| sh.cache.lock().unwrap().get(name);
        if let Some(d) = self.kept(at, name, o.node) {
            return Ok(d);
        }
        let (kind, scan, step) = match shape {
            Shape::FourD { scan, scan_step, .. } => (DataKind::FourD, *scan, scan_step.clone()),
            s => (s.kind(), [0, 0], None),
        };
        let patterns = scan[0] * scan[1];
        let failed = |m: String| Miss::Absent(Absent::Failed(m));
        if self.inline || self.sh.read_starter.get().is_none() {
            let read = Read::new(Arc::new(AtomicBool::new(false)), if kind == DataKind::FourD { patterns } else { 0 });
            let d = read_data(&*req.files, file, &o.output, kind, &read).map_err(failed)?;
            self.sh.cache.lock().unwrap().put(name, d.clone(), o.node);
            return Ok(d);
        }
        let mut reads = self.sh.reads.lock().unwrap();
        // It may have finished since it was looked for.
        if let Some(d) = found(self.sh) {
            return Ok(d);
        }
        match reads.get(&name) {
            Some(j) if j.running => return Err(Miss::Absent(Absent::Working)),
            Some(j) if j.error.is_some() => return Err(failed(j.error.clone().unwrap_or_default())),
            Some(j) if j.stopped => return Err(failed("Stopped".into())),
            _ => {}
        }
        let read = Arc::new(Read::new(Arc::new(AtomicBool::new(false)), if kind == DataKind::FourD { patterns } else { 0 }));
        reads.insert(name, ReadJob { owner: o.node, file: file.clone(), output: o.output.clone(), read: read.clone(), running: true, stopped: false, error: None, started: Instant::now(), totals: None });
        drop(reads);
        if let Some(starter) = self.sh.read_starter.get() {
            starter(ReadStart { req: req.clone(), name, owner: o.node, file: file.clone(), output: o.output.clone(), kind, read, scan, step });
        }
        Err(Miss::Absent(Absent::Working))
    }

    /// What the run of a box that runs on Run and makes every frame of its outputs at once has
    /// made, or if it has not been run, what its main input brings where that is an output of the
    /// same kind. The whole of it is kept under the run's one name, and what is given is the frame
    /// asked for, a part of it.
    fn ran_whole(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef) -> Result<Got, Cancelled> {
        let key = self.names.base(node, def, Level::Full);
        let (latest, revision) = {
            let jobs = self.sh.jobs.lock().unwrap();
            if jobs.get(&node.id).is_some_and(|j| j.key == key && being_read(j, node, def)) {
                return Ok(Err(Miss::Absent(Absent::Working)));
            }
            let job = jobs.get(&node.id).filter(|j| j.key == key && !j.latest.is_empty());
            (job.and_then(|j| j.latest.iter().find(|l| l.0 == o.output).map(|l| l.1.clone())), job.map_or(0, |j| j.revision))
        };
        // A newer result arrived after the names were worked out: its arrival starts a new pass.
        if revision != self.runs.get(&node.id).filter(|r| r.key == key).map_or(0, |r| r.revision) {
            return Err(Cancelled);
        }
        let whole = match latest {
            Some(d) => d,
            None => {
                let Some(main) = def.main_input() else { return Ok(Err(Miss::Absent(Absent::NotRun))) };
                let Some(from) = self.req.wired(node, def, main) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
                let d = match self.get(&from)? {
                    Ok(d) => d,
                    Err(m) => return Ok(Err(Miss::Absent(m.read_by(node.id, from.node)))),
                };
                let feeds = self.req.feeds(node, def, &|o| self.req.shape(o).cloned());
                if def.outputs(&node.v, &feeds).iter().find(|x| x.key == o.output).map(|x| x.kind) != Some(d.kind()) {
                    return Ok(Err(Miss::Absent(Absent::NotRun)));
                }
                d
            }
        };
        let run_full = self.names.stored(o, Level::Full);
        self.sh.cache.lock().unwrap().put(run_full, whole.clone(), node.id);
        let d = framed(whole, self.frame.min(self.req.frames_of(o) - 1));
        if self.lv == Level::Full {
            return Ok(Ok(d));
        }
        let d = derive(&d, self.lv);
        let at = self.names.name(o, self.lv);
        self.sh.cache.lock().unwrap().put(at, d.clone(), node.id);
        Ok(Ok(d))
    }

    /// What a box that has not been run gives: what its main input brings, or nothing.
    fn unrun(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> Result<Got, Cancelled> {
        let Some(main) = def.main_input() else { return Ok(Err(Miss::Absent(Absent::NotRun))) };
        let Some(from) = self.req.wired(node, def, main) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
        Ok(self.get(&from)?.map_err(|m| Miss::Absent(m.read_by(node.id, from.node))))
    }

    /// Looks at the run of a box that runs in the background for its name now, and the answer it
    /// gives with that answer's number. A name with no run gets one, started once the run for an
    /// older name has stopped (that one is stopped here). The store must have a starter.
    pub(super) fn bg_look(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> (BgAnswer, u64) {
        let key = self.names.base(node, def, Level::Full);
        let mut bg = self.sh.bg.lock().unwrap();
        let mut begin: Option<Option<Standing>> = None;
        let answer = match bg.get_mut(&node.id) {
            Some(e) if e.key == key => {
                if !e.latest.is_empty() {
                    BgAnswer::Made(e.latest.clone(), e.revision, e.complete)
                } else if let Some(m) = &e.error {
                    BgAnswer::Failed(m.clone())
                } else if let Some((d, r)) = &e.last {
                    BgAnswer::Made(d.clone(), *r, false)
                } else if e.running {
                    BgAnswer::Working
                } else {
                    BgAnswer::Ended
                }
            }
            // An older name: it is stopped, and the new one starts when it has stopped.
            Some(e) => {
                let stand = e.stand();
                if e.running {
                    e.replaced = true;
                    e.stop.store(true, Ordering::Relaxed);
                } else {
                    begin = Some(stand.clone());
                }
                stand.map_or(BgAnswer::Working, |(d, r)| BgAnswer::Made(d, r, false))
            }
            None => {
                begin = Some(None);
                BgAnswer::Working
            }
        };
        let number = match &answer {
            BgAnswer::Made(_, r, _) => *r,
            BgAnswer::Failed(_) => BG_FAILED,
            BgAnswer::Working => 0,
            BgAnswer::Ended => BG_ENDED,
        };
        let start = begin.map(|last| begin_bg(&mut bg, self.req, node.id, def.name().to_string(), self.frame, key, last));
        drop(bg);
        if let (Some(s), Some(starter)) = (start, self.sh.starter.get()) {
            starter(s);
        }
        (answer, number)
    }

    /// What a box that runs in the background answers with: the result of its run for this name;
    /// else the last it finished under any name; else nothing yet. A name with no run gets one,
    /// started once the run for an older name has stopped.
    fn background(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        for input in def.inputs() {
            if !input.optional && self.req.graph.wires_into(InRef { node: node.id, input: input.key }).is_empty() {
                return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id })));
            }
        }
        if self.sh.starter.get().is_none() {
            return self.unrun(node, def);
        }
        let expected = self.names.bg_revision(node, def, self.frame);
        let (answer, number) = self.bg_look(node, def);
        // Something arrived after the names were worked out: its arrival starts a new pass.
        if number != expected {
            return Err(Cancelled);
        }
        match answer {
            BgAnswer::Made(data, _, complete) => {
                let Some(d) = data.iter().find(|l| l.0 == o.output).map(|l| derive(&l.1, self.lv)) else { return Ok(Err(Miss::Absent(Absent::Failed("It gave no result".into())))) };
                // A scan or spectrum image is answered from the run each time: kept under every
                // number it would stay as long as the box.
                if complete && !Big::takes(&d) {
                    self.sh.cache.lock().unwrap().put(at, d.clone(), node.id);
                }
                Ok(Ok(d))
            }
            BgAnswer::Failed(m) => self.passes(node, def, m),
            BgAnswer::Working => Ok(Err(Miss::Absent(Absent::Working))),
            BgAnswer::Ended => self.unrun(node, def),
        }
    }

    /// One frame of an output of a box that makes every frame in one run. The run's result is
    /// kept whole under one name, and a frame of it is a part of it, not a copy.
    fn of_run(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let k = self.frame.min(self.req.frames_of(o) - 1);
        let (run_at, run_full) = (self.names.stored(o, self.lv), self.names.stored(o, Level::Full));
        let kept = self.sh.cache.lock().unwrap().get(run_at);
        if let Some(d) = kept {
            return Ok(Ok(framed(d, k)));
        }
        if self.lv != Level::Full {
            // From the run at full size: its frame brought to the level, an image of its own.
            let (own, whole) = {
                let mut c = self.sh.cache.lock().unwrap();
                (c.get(at), c.get(run_full))
            };
            if let Some(d) = own {
                return Ok(Ok(d));
            }
            if let Some(d) = whole {
                let d = derive(&framed(d, k), self.lv);
                self.sh.cache.lock().unwrap().put(at, d.clone(), node.id);
                return Ok(Ok(d));
            }
        }
        // The run failed: every frame is what its main input brings, with the reason.
        let failed = self.sh.failed.lock().unwrap().get(&run_at).cloned();
        if let Some(m) = failed {
            let full = self.names.name(o, Level::Full);
            self.sh.errs.lock().unwrap().insert(full, m.clone());
            return self.passes(node, def, m);
        }
        self.run_box(node, def, o, at, Frames::Series { all_at_once: true })
    }

    /// What a box that failed gives: what its main input brings, or nothing, with the reason.
    pub(super) fn passes(&mut self, node: &Node, def: &Arc<dyn BoxDef>, m: String) -> Result<Got, Cancelled> {
        let from = def.main_input().and_then(|i| self.req.wired(node, def, i));
        let got = match &from {
            Some(from) => Some(self.get(from)?),
            None => None,
        };
        if let Some(told) = self.told {
            told.fail(node.id, m.clone(), got.as_ref().and_then(|g| g.as_ref().ok()).cloned())?;
        }
        Ok(match (got, from) {
            (Some(Ok(d)), _) => Ok(d),
            (Some(Err(miss)), Some(from)) => Err(Miss::Absent(miss.read_by(node.id, from.node))),
            _ => Err(Miss::Absent(Absent::Failed(m))),
        })
    }

    /// What a box removed: one of its inputs minus its first output.
    pub(super) fn removed(&mut self, node: &Node, def: &Arc<dyn BoxDef>, at: u64) -> Result<Got, Cancelled> {
        let Some((input, first)) = self.req.removed(node, def) else { return Ok(Err(Miss::Gone)) };
        let Some(input) = input else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
        let a = match self.get(&input)? {
            Ok(d) => d,
            Err(m) => return Ok(Err(Miss::Absent(m.read_by(node.id, input.node)))),
        };
        let b = match self.get(&first)? {
            Ok(d) => d,
            Err(m) => return Ok(Err(m)),
        };
        Ok(match difference(&a, &b) {
            Ok(d) => {
                self.sh.cache.lock().unwrap().put(at, d.clone(), node.id);
                Ok(d)
            }
            Err(m) => Err(Miss::Absent(Absent::Failed(m))),
        })
    }

    /// The latest result of a box that runs on Run, if it is for these settings and inputs;
    /// otherwise what its main input brings.
    fn ran(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let key = self.names.base(node, def, Level::Full);
        let (latest, revision) = {
            let jobs = self.sh.jobs.lock().unwrap();
            if jobs.get(&node.id).is_some_and(|j| j.key == key && being_read(j, node, def)) {
                return Ok(Err(Miss::Absent(Absent::Working)));
            }
            let job = jobs.get(&node.id).filter(|j| j.key == key && !j.latest.is_empty());
            (job.and_then(|j| j.latest.iter().find(|l| l.0 == o.output).map(|l| l.1.clone())), job.map_or(0, |j| j.revision))
        };
        // A newer result arrived after the names were worked out. Keeping it under them could
        // show a quick result as a finished one; its arrival starts a new pass.
        if revision != self.runs.get(&node.id).filter(|r| r.key == key).map_or(0, |r| r.revision) {
            return Err(Cancelled);
        }
        let d = match latest {
            Some(d) => derive(&d, self.lv),
            None => {
                let Some(main) = def.main_input() else { return Ok(Err(Miss::Absent(Absent::NotRun))) };
                let Some(from) = self.req.wired(node, def, main) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
                match self.get(&from)? {
                    Ok(d) => d,
                    Err(m) => return Ok(Err(Miss::Absent(m.read_by(node.id, from.node)))),
                }
            }
        };
        self.sh.cache.lock().unwrap().put(at, d.clone(), node.id);
        Ok(Ok(d))
    }

    /// What each wire into each input of a box brings, or why the box has nothing to work on.
    /// With `series`, an image is brought as its frames, each worked out when the box asks.
    pub(super) fn inputs(&mut self, node: &Node, def: &Arc<dyn BoxDef>, series: bool) -> Result<Result<Vec<Vec<(Brought<'a>, Params)>>, Absent>, Cancelled> {
        let mut brought = Vec::new();
        for input in def.inputs() {
            let wires = self.req.graph.wires_into(InRef { node: node.id, input: input.key });
            if wires.is_empty() && !input.optional {
                return Ok(Err(Absent::NoInput { because: node.id }));
            }
            let mut each = Vec::new();
            for w in wires {
                if series && input.kind == DataKind::Image {
                    // A run behind it that makes every frame at once is made first, here, once:
                    // frames asked for from several threads at once would each start it.
                    let mut behind = Vec::new();
                    self.req.behind(&w.from, &mut behind);
                    for o in behind.iter().rev().filter(|o| self.req.whole_run(o).is_some()) {
                        let _ = self.get(o)?;
                    }
                    let shape = self.req.shape(&w.from).cloned().unwrap_or(Shape::Unknown(DataKind::Image));
                    let feeder = Feeder { sh: self.sh, req: self.req, lv: self.lv, stop: self.stop, runs: self.runs, wanted: self.wanted, inline: self.inline, told: self.told, channels: self.channels, from: w.from.clone(), reader: node.id, shape, missed: Mutex::new(None) };
                    each.push((Brought::Series(feeder), w.v.clone()));
                    continue;
                }
                match self.get(&w.from)? {
                    Ok(d) => each.push((Brought::One(d), w.v.clone())),
                    Err(m) => return Ok(Err(m.read_by(node.id, w.from.node))),
                }
            }
            brought.push(each);
        }
        Ok(Ok(brought))
    }

    /// The other channels of the file a box's image came from.
    pub(super) fn file_channels(&self, id: BoxId) -> Option<FileChannels> {
        Some(FileChannels { sh: self.sh.clone(), req: self.req.clone(), root: self.req.root(id)?, frame: self.frame, lv: self.lv })
    }

    /// Runs a box on what is wired into it. If it fails it passes its main input on, with the
    /// reason kept for it; with no main input its outputs are absent.
    pub(super) fn work(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let kind = self.req.kind(node.id);
        let all_at_once = kind == Frames::Series { all_at_once: true };
        let one_at_a_time = kind == Frames::Series { all_at_once: false };
        let brought = match self.inputs(node, def, all_at_once || one_at_a_time)? {
            Ok(b) => b,
            Err(a) => return Ok(Err(Miss::Absent(a))),
        };
        self.stop.check()?;
        let fed = |b: &Brought| match b {
            Brought::One(d) => shape_of(d),
            Brought::Series(f) => f.shape.clone(),
        };
        let feeds: Vec<Vec<Feed>> = brought.iter().map(|wires| wires.iter().map(|(b, v)| Feed { shape: fed(b), v: v.clone() }).collect()).collect();
        let outs = def.outputs(&node.v, &feeds);
        let Some(asked) = outs.iter().position(|d| d.key == o.output) else { return Ok(Err(Miss::Gone)) };
        // The frame of its outputs asked of a box that makes one at a time.
        let frames = self.req.frames_of(o);
        let frame = if one_at_a_time { self.frame.min(frames - 1) } else { 0 };
        // The outputs to make: the one asked for, and any other that is wanted and not kept. A
        // box asked for one frame makes it of the outputs that have as many frames.
        let refs: Vec<OutRef> = outs.iter().map(|d| OutRef { node: node.id, output: d.key.clone() }).collect();
        let wanted: Vec<bool> = refs.iter().enumerate().map(|(i, r)| i == asked || (self.wanted.contains(r) && !self.is_kept(r) && (!one_at_a_time || self.req.frames_of(r) == frames))).collect();
        // Each with its name at this level, its name at full size, and the name it is kept under.
        let named: Vec<(usize, u64, u64, u64)> = refs.iter().enumerate().filter(|(i, _)| wanted[*i]).map(|(i, r)| (i, self.names.name(r, self.lv), self.names.name(r, Level::Full), self.names.stored(r, self.lv))).collect();
        let keep_at = named.iter().find(|n| n.0 == asked).map_or(at, |n| n.3);
        let full = self.lv == Level::Full;
        let bar = full && !self.quiet;
        let unseen = AtomicU32::new(0);
        let progress = if self.quiet { &unseen } else { &self.sh.progress };
        progress.store(0, Ordering::Relaxed);
        if bar {
            self.sh.stack_at.store(self.ran, Ordering::Relaxed);
            self.sh.stack_of.store(self.to_run.max(1), Ordering::Relaxed);
        }
        self.ran += 1;
        let image_sizes: Vec<(usize, usize)> = feeds.iter().flatten().filter_map(|f| if let Shape::Image { info, .. } = &f.shape { Some((info.w, info.h)) } else { None }).collect();
        let megapixels = brought.iter().flatten().find_map(|(b, _)| if let Brought::One(Data::Image(i)) = b { Some((i.w * i.h) as f64 / 1e6) } else { None }).unwrap_or(0.0);
        let started = Instant::now();
        if bar {
            let expected = self.sh.rates.lock().unwrap().get(def.id()).map(|r| r * megapixels);
            *self.sh.timing.lock().unwrap() = Some((started, expected));
        }
        let note = Mutex::new(None);
        let on_run = def.runs(&node.v) != Runs::WithRequest;
        let result = {
            let wired: Vec<Vec<Wired>> = brought.iter().map(|wires| wires.iter().map(|(b, v)| Wired { data: b.handed(), v }).collect()).collect();
            let of_file = if self.channels.is_none() { self.file_channels(node.id) } else { None };
            let channels: &dyn Channels = match (self.channels, &of_file) {
                (Some(c), _) => c,
                (None, Some(c)) => c,
                (None, None) => &NoChannels,
            };
            let (sh, slot) = (self.sh, self.sh.slot(node.id));
            let room = |n: u64| sh.fits(n);
            let job = Job { inputs: &wired, v: &node.v, wanted: &wanted, pass: if full { Pass::Full } else { Pass::Quick }, frame, stop: self.stop, progress, note: &note, slow: None, channels, kept: &slot, room: &room };
            // A box that runs on Run, run here to its end, counts by a finished result only: a
            // quick one it handed over is never kept as its result.
            let mut finished: Made = vec![None; outs.len()];
            let mut handed = false;
            let ran = guarded(|| {
                def.run(&job, &mut |made, quality| {
                    handed = true;
                    if quality == Quality::Complete {
                        for (slot, d) in finished.iter_mut().zip(made) {
                            if d.is_some() {
                                *slot = d;
                            }
                        }
                    }
                })
            });
            let ran = ran.and_then(|made| match (on_run && handed, finished[asked].is_some()) {
                (false, _) => Ok(made),
                (true, true) => Ok(finished),
                (true, false) => Err(FilterError::Msg("it produced no final result".into())),
            });
            ran.and_then(|made| {
                // A box that says its result is another size must give that size. Only at full
                // size: a reduced copy's size depends on rounding.
                let shapes = if full { def.shapes(&node.v, &feeds) } else { Vec::new() };
                for (d, shape) in made.iter().zip(&shapes) {
                    if let (Some(Data::Image(i)), Shape::Image { info, .. }) = (d, shape) {
                        if (i.w, i.h) != (info.w, info.h) && !image_sizes.contains(&(info.w, info.h)) {
                            return Err(FilterError::Msg(format!("it gave a {} x {} image, not {} x {}", i.w, i.h, info.w, info.h)));
                        }
                    }
                }
                for d in made.iter().flatten() {
                    if let Data::Image(i) = d {
                        if i.data.len() != i.w * i.h * i.frames {
                            return Err(FilterError::Msg(format!("it gave {} values for {} frames of {} x {}", i.data.len(), i.frames, i.w, i.h)));
                        }
                    }
                }
                match made.get(asked) {
                    Some(Some(_)) => Ok(made),
                    _ => Err(FilterError::Msg("it gave no result".into())),
                }
            })
        };
        if bar {
            *self.sh.timing.lock().unwrap() = None;
            if result.is_ok() && megapixels > 0.0 {
                let rate = started.elapsed().as_secs_f64() / megapixels;
                let mut rates = self.sh.rates.lock().unwrap();
                let r = rates.entry(def.id()).or_insert(rate);
                *r = 0.5 * *r + 0.5 * rate;
            }
        }
        // A frame wired in wasn't there: the box has nothing to work on, as with any input.
        if let Err(FilterError::Msg(_)) = &result {
            let missed = brought.iter().flatten().find_map(|(b, _)| if let Brought::Series(f) = b { f.missed.lock().unwrap().clone() } else { None });
            if let Some(absent) = missed {
                return Ok(Err(Miss::Absent(absent)));
            }
        }
        match result {
            Ok(mut made) => {
                let note = note.into_inner().unwrap();
                for (_, _, full_name, _) in &named {
                    self.sh.errs.lock().unwrap().remove(full_name);
                    if let Some(n) = &note {
                        self.sh.notes.lock().unwrap().insert(*full_name, n.clone());
                    }
                }
                self.stop.check()?;
                let mut result = Err(Miss::Gone);
                for (i, at_i, _, keep_i) in &named {
                    let Some(d) = made.get_mut(*i).and_then(Option::take) else { continue };
                    self.sh.cache.lock().unwrap().put(*keep_i, d.clone(), node.id);
                    // Of every frame made in one run, the one asked for: a part of the run's result.
                    let d = if all_at_once { framed(d, self.frame.min(self.req.frames_of(&refs[*i]) - 1)) } else { d };
                    if *i == asked {
                        result = Ok(d);
                    } else {
                        self.got.insert(*at_i, Ok(d));
                    }
                }
                Ok(result)
            }
            Err(FilterError::Cancelled) => Err(Cancelled),
            Err(FilterError::Msg(m)) => {
                for (_, _, full_name, _) in &named {
                    self.sh.errs.lock().unwrap().insert(*full_name, m.clone());
                }
                self.stop.check()?;
                let passed = self.passes(node, def, m.clone())?;
                match &passed {
                    // Every frame of a run that failed is its main input's: nothing is kept in
                    // the run's place but the reason.
                    Ok(_) if all_at_once => {
                        self.sh.failed.lock().unwrap().insert(keep_at, m);
                    }
                    Ok(d) => {
                        for (i, at_i, _, keep_i) in &named {
                            self.sh.cache.lock().unwrap().put(*keep_i, d.clone(), node.id);
                            if *i != asked {
                                self.got.insert(*at_i, Ok(d.clone()));
                            }
                        }
                    }
                    Err(Miss::Absent(Absent::Failed(_))) => {
                        self.sh.failed.lock().unwrap().insert(keep_at, m);
                    }
                    Err(_) => {}
                }
                Ok(passed)
            }
        }
    }

    /// How many boxes getting `o` would run, for the bar: those between it and what is kept.
    pub(super) fn count(&mut self, o: &OutRef, seen: &mut Vec<BoxId>) {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else { return };
        if let Some(main) = req.passed(node, def) {
            if let Some(from) = main {
                self.count(&from, seen);
            }
            return;
        }
        // A box that picks frames is not run.
        if let Frames::Picked { .. } = req.kind(node.id) {
            if let Some(from) = req.picked_from(node, def) {
                self.count(&from, seen);
            }
            return;
        }
        if self.is_kept(o) {
            return;
        }
        if o.output == REMOVED {
            if let Some((input, first)) = req.removed(node, def) {
                if let Some(from) = input {
                    self.count(&from, seen);
                }
                self.count(&first, seen);
            }
            return;
        }
        let runs = def.runs(&node.v) == Runs::WithRequest;
        if runs {
            if seen.contains(&node.id) {
                return;
            }
            seen.push(node.id);
        }
        // The frames a box that works on a whole series asks for are worked out within its run.
        let series = runs && matches!(req.kind(node.id), Frames::Series { .. });
        for (k, i) in def.inputs().iter().enumerate() {
            // A box that runs on Run is not run here: only its main input is looked at.
            if (runs || def.main_input() == Some(k)) && !(series && i.kind == DataKind::Image) {
                for w in req.graph.wires_into(InRef { node: node.id, input: i.key }) {
                    self.count(&w.from, seen);
                }
            }
        }
    }

    /// Gets `o` with the bar counting the boxes it runs.
    pub(super) fn get_counted(&mut self, o: &OutRef) -> Result<Got, Cancelled> {
        if self.lv == Level::Full {
            let mut seen = Vec::new();
            self.count(o, &mut seen);
            (self.to_run, self.ran) = (seen.len() as u32, 0);
        }
        self.get(o)
    }

    /// The boxes among `outs` that are on, each once, with its outputs there.
    pub(super) fn boxes(&self, outs: &[OutRef]) -> Vec<(&'a Node, &'a Arc<dyn BoxDef>, Vec<OutRef>)> {
        let req: &'a Req = self.req;
        let mut found: Vec<(&Node, &Arc<dyn BoxDef>, Vec<OutRef>)> = Vec::new();
        for o in outs {
            let Some((node, def)) = req.boxed(o.node) else { continue };
            if req.passed(node, def).is_some() || o.output == REMOVED {
                continue;
            }
            match found.iter_mut().find(|f| f.0.id == node.id) {
                Some(f) => f.2.push(o.clone()),
                None => found.push((node, def, vec![o.clone()])),
            }
        }
        found
    }

    /// A box among `outs` can't work from a reduced image and has no full-size result yet: what
    /// reads it has no quick result until it does.
    pub(super) fn waits(&mut self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(node, def, its)| {
            def.full_only(&node.v) && its.iter().any(|o| {
                let full = self.names.stored(o, Level::Full);
                !self.sh.cache.lock().unwrap().has(full)
            })
        })
    }

    /// A box among `outs` makes a rougher result on the quick pass than on the full one.
    pub(super) fn differs(&self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(_, def, _)| def.quick_differs())
    }

    /// A box among `outs` that runs on Run has only a quick result so far.
    pub(super) fn interim(&mut self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(node, def, _)| match def.runs(&node.v) {
            Runs::OnRun => self.names.run_of(node, def).is_some_and(|r| !r.complete),
            Runs::Background => {
                let key = self.names.base(node, def, Level::Full);
                match self.runs.get(&node.id) {
                    Some(r) if r.key == key => !r.complete && (r.running || r.revision != 0),
                    _ => true,
                }
            }
            Runs::WithRequest => false,
        })
    }

    /// How many pixels around a pixel of `o` affect it, through everything behind it: the
    /// largest sum along any way back. None if the whole image does somewhere.
    pub(super) fn margin(&mut self, o: &OutRef) -> Option<usize> {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else { return Some(0) };
        if let Some(main) = req.passed(node, def) {
            return main.map_or(Some(0), |from| self.margin(&from));
        }
        if let Frames::Picked { .. } = req.kind(node.id) {
            if o.output != REMOVED {
                return req.picked_from(node, def).map_or(Some(0), |from| self.margin(&from));
            }
        }
        if o.output == REMOVED {
            let (input, first) = req.removed(node, def)?;
            let a = input.map_or(Some(0), |from| self.margin(&from))?;
            return Some(a.max(self.margin(&first)?));
        }
        let own = def.reach(&node.v, &req.feeds(node, def, &|o| req.shape(o).cloned()))?;
        let mut most = 0;
        for i in def.inputs() {
            for w in req.graph.wires_into(InRef { node: node.id, input: i.key }) {
                most = most.max(self.margin(&w.from)?);
            }
        }
        Some(own + most)
    }

    /// How the boxes among `outs` stand: those that failed, have something to say, or passed
    /// their input on.
    pub(super) fn states(&mut self, outs: &[OutRef]) -> Vec<BoxState> {
        let mut out = Vec::new();
        for (node, def, its) in self.boxes(outs) {
            let state = if def.runs(&node.v) == Runs::Background {
                let key = self.names.base(node, def, Level::Full);
                let bg = self.sh.bg.lock().unwrap();
                let run = bg.get(&node.id).filter(|j| j.key == key);
                let empty = run.is_some_and(|j| j.latest.is_empty());
                BoxState {
                    node: node.id,
                    error: run.and_then(|j| j.error.clone()),
                    note: run.filter(|j| j.stopped && !j.running).map(|_| "Stopped".to_string()),
                    passed: def.main_input().is_some() && run.is_some_and(|j| empty && (j.error.is_some() || (!j.running && j.last.is_none()))),
                }
            } else if def.runs(&node.v) == Runs::OnRun {
                let error = self.sh.jobs.lock().unwrap().get(&node.id).and_then(|j| j.error.clone());
                BoxState { node: node.id, error, note: None, passed: self.names.run_of(node, def).is_none() }
            } else {
                let names: Vec<u64> = its.iter().map(|o| self.names.name(o, Level::Full)).collect();
                let error = {
                    let errs = self.sh.errs.lock().unwrap();
                    names.iter().find_map(|n| errs.get(n).cloned())
                };
                let note = {
                    let notes = self.sh.notes.lock().unwrap();
                    names.iter().find_map(|n| notes.get(n).cloned())
                };
                BoxState { node: node.id, passed: error.is_some() && def.main_input().is_some(), error, note }
            };
            if state.error.is_some() || state.note.is_some() || state.passed {
                out.push(state);
            }
        }
        out
    }
}
