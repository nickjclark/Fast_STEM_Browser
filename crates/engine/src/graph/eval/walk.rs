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

}

mod runs;
mod making;
