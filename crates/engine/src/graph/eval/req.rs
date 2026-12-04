//! A request as the engine works on it (`Req`): the graph with what is asked of it and the file
//! it follows, each box's frames and inputs; the runs it was sent with (`Ran`); and how a result
//! is named from what produced it (`Names`).

use super::*;

pub(super) struct Req {
    pub(super) graph: Arc<Graph>,
    pub(super) files: Arc<dyn Files>,
    pub(super) pictures: Vec<Picture>,
    pub(super) small: Vec<(OutRef, usize, u32)>,
    /// Each file box's file and what it gives.
    pub(super) filed: HashMap<BoxId, (FileId, Vec<(OutputDef, Shape)>)>,
    /// What every output will be, worked out when first needed.
    pub(super) shapes: OnceLock<Vec<(OutRef, OutputDef, Shape)>>,
    /// How each box goes with frames, worked out when first needed.
    kinds: OnceLock<HashMap<BoxId, Frames>>,
    pub(super) following: Option<FileId>,
    /// What [`Results::content`] carries.
    pub(super) content: u64,
    /// Everything behind what is asked. While it stays the same, work in hand is still wanted.
    pub(super) work: u64,
    pub(super) at: Instant,
}

impl Req {
    pub(super) fn new(r: Request) -> Req {
        Req::with_small(r, Vec::new())
    }

    /// As [`Req::new`], with the small pictures it is asked for as well.
    pub(super) fn with_small(r: Request, small: Vec<(OutRef, usize, u32)>) -> Req {
        let mut filed = HashMap::new();
        for n in r.graph.nodes() {
            let file = match &n.what {
                What::File(FileSpec::Follow) => r.following.clone(),
                What::File(FileSpec::Fixed(f)) => Some(f.clone()),
                What::Box(_) => None,
            };
            if let Some(f) = file {
                let outs = r.files.outputs(&f);
                filed.insert(n.id, (f, outs));
            }
        }
        let mut req = Req { graph: r.graph, files: r.files, pictures: r.pictures, small, filed, shapes: OnceLock::new(), kinds: OnceLock::new(), following: r.following, content: 0, work: 0, at: Instant::now() };
        // Both from names as they are before anything has been run, so neither changes as a
        // box that runs on Run gets on.
        let (mut content, mut behind) = (Vec::new(), Vec::new());
        for p in &req.pictures {
            let mut names = Names::new(&req, p.frame, None);
            content.push((0u8, p.frame as u64, p.asks.len() as u64));
            for a in &p.asks {
                let (tag, outs) = match a {
                    Asked::Output(o) => (1u8, vec![o]),
                    Asked::Difference(a, b) => (2u8, vec![a, b]),
                };
                for o in outs {
                    content.push((tag, names.name(o, Level::Full), 0));
                    let mut seen = Vec::new();
                    req.behind(o, &mut seen);
                    behind.extend(seen.iter().map(|o| names.name(o, Level::Full)));
                }
            }
        }
        for (o, frame, px) in &req.small {
            let mut names = Names::new(&req, *frame, None);
            content.push((3u8, names.name(o, Level::Full), *px as u64));
            let mut seen = Vec::new();
            req.behind(o, &mut seen);
            behind.extend(seen.iter().map(|o| names.name(o, Level::Full)));
        }
        behind.sort_unstable();
        behind.dedup();
        (req.content, req.work) = (h(content), h(behind));
        req
    }

    pub(super) fn boxed(&self, id: BoxId) -> Option<(&Node, &Arc<dyn BoxDef>)> {
        let node = self.graph.node(id)?;
        match &node.what {
            What::Box(def) => Some((node, def)),
            What::File(_) => None,
        }
    }

    /// What the first wire into the `input`-th input of a box comes from.
    pub(super) fn wired(&self, node: &Node, def: &Arc<dyn BoxDef>, input: usize) -> Option<OutRef> {
        let key = def.inputs().get(input)?.key;
        self.graph.wires_into(InRef { node: node.id, input: key }).first().map(|w| w.from.clone())
    }

    /// What a box switched off passes on: what its main input reads, if that has a wire. None
    /// for a box that is on, or has no main input.
    pub(super) fn passed(&self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<Option<OutRef>> {
        if node.on {
            return None;
        }
        def.main_input().map(|m| self.wired(node, def, m))
    }

    /// What each wire into each input of a box brings, as far as `shape` knows.
    pub(super) fn feeds(&self, node: &Node, def: &Arc<dyn BoxDef>, shape: &dyn Fn(&OutRef) -> Option<Shape>) -> Vec<Vec<Feed>> {
        def.inputs().iter().map(|i| self.graph.wires_into(InRef { node: node.id, input: i.key }).into_iter().map(|w| Feed { shape: shape(&w.from).unwrap_or(Shape::Unknown(i.kind)), v: w.v.clone() }).collect()).collect()
    }

    /// What a box's Removed is made from: what its `removed_from` input reads, and its first
    /// output. None for a box that has no Removed.
    pub(super) fn removed(&self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<(Option<OutRef>, OutRef)> {
        let feeds = self.feeds(node, def, &|_| None);
        let from = def.removed_from(&node.v, &feeds)?;
        let first = def.outputs(&node.v, &feeds).into_iter().next()?;
        Some((self.wired(node, def, from), OutRef { node: node.id, output: first.key }))
    }

    /// Every output behind `start` into `seen`, itself first: what would be looked at to work
    /// it out.
    pub(super) fn behind(&self, start: &OutRef, seen: &mut Vec<OutRef>) {
        if seen.contains(start) {
            return;
        }
        seen.push(start.clone());
        let Some((node, def)) = self.boxed(start.node) else { return };
        if let Some(main) = self.passed(node, def) {
            if let Some(from) = main {
                self.behind(&from, seen);
            }
        } else if start.output == REMOVED {
            if let Some((input, first)) = self.removed(node, def) {
                if let Some(from) = input {
                    self.behind(&from, seen);
                }
                self.behind(&first, seen);
            }
        } else {
            for i in def.inputs() {
                for w in self.graph.wires_into(InRef { node: node.id, input: i.key }) {
                    self.behind(&w.from, seen);
                }
            }
        }
    }

    pub(super) fn shapes(&self) -> &[(OutRef, OutputDef, Shape)] {
        self.shapes.get_or_init(|| self.graph.shapes(&*self.files, self.following.as_ref()))
    }
    pub(super) fn shape(&self, o: &OutRef) -> Option<&Shape> {
        self.shapes().iter().find(|s| s.0 == *o).map(|s| &s.2)
    }

    /// How a box goes with frames.
    pub(super) fn kind(&self, id: BoxId) -> Frames {
        let all = || self.graph.nodes().iter().filter_map(|n| self.boxed(n.id)).map(|(node, def)| (node.id, def.frames(&node.v, &self.feeds(node, def, &|o| self.shape(o).cloned())))).collect();
        self.kinds.get_or_init(all).get(&id).copied().unwrap_or(Frames::Each)
    }

    /// How many frames an output has: a file's own, the most of what is wired into a box that
    /// works frame by frame, as many as a box picks, or what a box that works on a whole series
    /// says. Worked out once, with the shapes.
    pub(super) fn frames_of(&self, o: &OutRef) -> usize {
        match self.shape(o) {
            Some(Shape::Image { frames, .. }) => (*frames).max(1),
            _ => 1,
        }
    }

    /// What a box that picks frames picks them from: what its main input reads, or its first.
    pub(super) fn picked_from(&self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<OutRef> {
        self.wired(node, def, def.main_input().unwrap_or(0))
    }

    /// The box an output is of, if every frame of the output is made in one run of it.
    pub(super) fn whole_run(&self, o: &OutRef) -> Option<(&Node, &Arc<dyn BoxDef>)> {
        let (node, def) = self.boxed(o.node)?;
        (self.passed(node, def).is_none() && o.output != REMOVED && self.kind(node.id) == Frames::Series { all_at_once: true }).then_some((node, def))
    }

    /// A file's output: the file, what the output will be, and which frame of it `frame` is.
    pub(super) fn file_output(&self, o: &OutRef, frame: usize) -> Option<(&FileId, &Shape, Option<usize>)> {
        let (file, outs) = self.filed.get(&o.node)?;
        let shape = &outs.iter().find(|d| d.0.key == o.output)?.1;
        let frames = match shape {
            Shape::Image { frames, .. } => *frames,
            _ => 1,
        };
        Some((file, shape, (frames > 1).then(|| frame.min(frames - 1))))
    }

    /// Why a file's output isn't there: a file that gives nothing at all (not found, or not
    /// readable) is itself the cause; a file that lacks only this channel is a missing output.
    pub(super) fn file_miss(&self, o: &OutRef) -> Miss {
        match self.filed.get(&o.node) {
            Some((_, outs)) if outs.is_empty() => Miss::Absent(Absent::NoInput { because: o.node }),
            _ => Miss::Gone,
        }
    }

    /// The file outputs among `outs`, as the file's number, the output and the frame.
    pub(super) fn homes(&self, outs: &[OutRef], frame: usize) -> Vec<(u64, String, usize)> {
        outs.iter().filter_map(|o| self.file_output(o, frame).map(|(f, _, k)| (f.key, o.output.clone(), k.unwrap_or(0)))).collect()
    }

    /// The file output a box's image comes from, back along main inputs: the file whose other
    /// channels the box may read.
    pub(super) fn root(&self, id: BoxId) -> Option<OutRef> {
        let (mut node, mut def) = self.boxed(id)?;
        loop {
            let from = self.wired(node, def, def.main_input()?)?;
            match self.boxed(from.node) {
                Some(up) => (node, def) = up,
                None => return self.filed.contains_key(&from.node).then_some(from),
            }
        }
    }

    /// The frame a box is run on by Run: that of the first picture it is behind.
    pub(super) fn frame_of(&self, id: BoxId) -> usize {
        let behind = |p: &&Picture| {
            let mut seen = Vec::new();
            for a in &p.asks {
                match a {
                    Asked::Output(o) => self.behind(o, &mut seen),
                    Asked::Difference(a, b) => {
                        self.behind(a, &mut seen);
                        self.behind(b, &mut seen);
                    }
                }
            }
            seen.iter().any(|o| o.node == id)
        };
        self.pictures.iter().find(behind).or(self.pictures.first()).map_or(0, |p| p.frame)
    }
}

/// How far a box that runs on Run had got when a pass began.
#[derive(Clone, Copy)]
pub(super) struct Ran {
    pub(super) key: u64,
    pub(super) revision: u64,
    pub(super) complete: bool,
    /// For a box that runs in the background: the number of the result that stands in for a name
    /// with none, whether the run failed, and whether it is working.
    pub(super) stand: u64,
    pub(super) failed: bool,
    pub(super) running: bool,
}

/// What a box that runs in the background is named by while it has failed, or has ended with
/// nothing (the numbers of results begin at 1).
pub(super) const BG_FAILED: u64 = u64::MAX - 2;
pub(super) const BG_ENDED: u64 = u64::MAX - 1;

/// The places of the settings of a box that runs on Run that only change how its result is read out.
pub(super) fn readout_places(node: &Node, def: &Arc<dyn BoxDef>) -> &'static [usize] {
    if def.runs(&node.v) == Runs::OnRun { def.readout_settings(&node.v) } else { &[] }
}

/// A number for those settings as they stand.
pub(super) fn readout_hash(node: &Node, def: &Arc<dyn BoxDef>) -> u64 {
    let mut s = DefaultHasher::new();
    for i in readout_places(node, def) {
        if let Some(x) = node.v.get(*i) {
            x.hash_into(&mut s);
        }
    }
    s.finish()
}

pub(super) fn snapshot(jobs: &HashMap<BoxId, RunJob>) -> HashMap<BoxId, Ran> {
    jobs.iter().filter(|(_, j)| !j.latest.is_empty()).map(|(id, j)| (*id, Ran { key: j.key, revision: j.revision, complete: j.complete, stand: 0, failed: false, running: j.running })).collect()
}

/// The names of results: numbers made from what produces them.
///
/// A file's output is named by the file, its version, the output and, if it has more than one,
/// the frame. An output of a box by the box's kind, what it holds that isn't a setting, its
/// settings, the output, and for each input its key with the names of what is wired in and each
/// wire's settings. A box that runs on Run adds its own number and its run's. A box switched off
/// has the name of what its main input reads. A name at a level other than full size is made
/// from the files' names at that level.
///
/// A frame is in a name only where it matters: through the names of the files' frames. A box
/// that picks frames has the name of the frame it picks. A box that works on a whole series is
/// named from every frame of what is wired into it, and a frame of its output adds the frame's
/// number where the output has more than one.
pub(super) struct Names<'a> {
    pub(super) req: &'a Req,
    pub(super) frame: usize,
    /// How far the boxes that run on Run have got; None names things as before any run.
    pub(super) runs: Option<&'a HashMap<BoxId, Ran>>,
    /// Boxes that run on Run are run to their end where they are met ([`work_out`]): their
    /// results are named apart from those of any run in the background.
    pub(super) inline: bool,
    /// Each box's name without its output or its run, on a frame or (None) on whole series.
    memo: HashMap<(BoxId, Level, Option<usize>), u64>,
}

impl<'a> Names<'a> {
    pub(super) fn new(req: &'a Req, frame: usize, runs: Option<&'a HashMap<BoxId, Ran>>) -> Self {
        Names { req, frame, runs, inline: false, memo: HashMap::new() }
    }

    pub(super) fn name(&mut self, o: &OutRef, lv: Level) -> u64 {
        self.name_at(o, lv, self.frame)
    }

    /// The name of one frame of an output.
    fn name_at(&mut self, o: &OutRef, lv: Level, frame: usize) -> u64 {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else {
            return match req.file_output(o, frame) {
                Some((file, _, frame)) => level_name(file_name(file, &o.output, frame), lv),
                None => h(("nothing", o)),
            };
        };
        if let Some(main) = req.passed(node, def) {
            return main.map_or_else(|| h(("nothing", o.node)), |from| self.name_at(&from, lv, frame));
        }
        if o.output == REMOVED {
            return match req.removed(node, def) {
                Some((Some(input), first)) => h((self.name_at(&input, lv, frame), self.name_at(&first, lv, frame), "removed")),
                _ => h(("nothing", o)),
            };
        }
        match req.kind(node.id) {
            Frames::Each => {
                let k = self.base_at(node, def, lv, Some(frame));
                h((self.with_run(k, node, def, Some(frame)), &o.output))
            }
            Frames::Picked { first, count } => match req.picked_from(node, def) {
                Some(from) => self.name_at(&from, lv, first + frame.min(count.max(1) - 1)),
                None => h(("nothing", o)),
            },
            Frames::Series { .. } => {
                let run = self.run_name(node, def, o, lv);
                let frames = req.frames_of(o);
                if frames > 1 { h((run, frame.min(frames - 1))) } else { run }
            }
        }
    }

    /// The name of an output of a box that works on a whole series, without the frame.
    fn run_name(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, lv: Level) -> u64 {
        let k = self.base_at(node, def, lv, None);
        h((self.with_run(k, node, def, None), &o.output))
    }

    /// The name a result is kept under: its own, or for a frame of an output whose frames are
    /// all made in one run, the one name of that run.
    pub(super) fn stored(&mut self, o: &OutRef, lv: Level) -> u64 {
        let req = self.req;
        match req.whole_run(o) {
            Some((node, def)) => self.run_name(node, def, o, lv),
            None => self.name(o, lv),
        }
    }

    /// A box's name with, for a box that runs on Run, its own number and its run's.
    fn with_run(&mut self, k: u64, node: &Node, def: &Arc<dyn BoxDef>, frame: Option<usize>) -> u64 {
        let way = def.runs(&node.v);
        if way == Runs::WithRequest {
            return k;
        }
        let revision = match (self.inline, way, frame) {
            (true, _, _) => u64::MAX,
            (_, Runs::OnRun, f) => self.run_at(node, def, f.unwrap_or(self.frame)).map_or(0, |r| r.revision),
            (_, _, Some(f)) => self.bg_revision(node, def, f),
            (_, _, None) => 0,
        };
        h((k, node.id.0, revision, readout_hash(node, def)))
    }

    /// The number of the result a box that runs in the background answers with for its name now:
    /// its own latest, else what stands in from an earlier name, else 0.
    pub(super) fn bg_revision(&mut self, node: &Node, def: &Arc<dyn BoxDef>, frame: usize) -> u64 {
        let key = self.base_at(node, def, Level::Full, Some(frame));
        let Some(r) = self.runs.and_then(|m| m.get(&node.id)).copied() else { return 0 };
        if r.key != key {
            r.stand
        } else if r.revision != 0 {
            r.revision
        } else if r.failed {
            BG_FAILED
        } else if r.stand != 0 {
            r.stand
        } else if r.running {
            0
        } else {
            BG_ENDED
        }
    }

    /// A box's name without its output or its run: its kind, settings and what is wired in. A box
    /// that runs on Run leaves out the settings that only change how its result is read out.
    pub(super) fn base(&mut self, node: &Node, def: &Arc<dyn BoxDef>, lv: Level) -> u64 {
        self.base_at(node, def, lv, Some(self.frame))
    }

    /// As [`Names::base`] on one frame, or with no frame on every frame of what is wired in.
    fn base_at(&mut self, node: &Node, def: &Arc<dyn BoxDef>, lv: Level, frame: Option<usize>) -> u64 {
        if let Some(k) = self.memo.get(&(node.id, lv, frame)) {
            return *k;
        }
        let mut s = DefaultHasher::new();
        (def.id(), def.state_key(), def.quick_differs() && lv != Level::Full).hash(&mut s);
        let apart = readout_places(node, def);
        if apart.is_empty() {
            hash_params(&node.v, &mut s);
        } else {
            node.v.len().hash(&mut s);
            for (i, x) in node.v.iter().enumerate() {
                if !apart.contains(&i) {
                    x.hash_into(&mut s);
                }
            }
        }
        for input in def.inputs() {
            let wires = self.req.graph.wires_into(InRef { node: node.id, input: input.key });
            (input.key, wires.len()).hash(&mut s);
            for w in wires {
                let from = match frame {
                    Some(f) => self.name_at(&w.from, lv, f),
                    None => self.series_name(&w.from, lv),
                };
                from.hash(&mut s);
                hash_params(&w.v, &mut s);
            }
        }
        let k = s.finish();
        self.memo.insert((node.id, lv, frame), k);
        k
    }

    /// The name of every frame of an output together.
    fn series_name(&mut self, o: &OutRef, lv: Level) -> u64 {
        let frames = self.req.frames_of(o);
        if frames <= 1 {
            return self.name_at(o, lv, 0);
        }
        h(("series", (0..frames).map(|k| self.name_at(o, lv, k)).collect::<Vec<u64>>()))
    }

    /// The run of a box that goes with its settings and what is wired into it now, if it has
    /// handed over anything.
    pub(super) fn run_of(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<Ran> {
        self.run_at(node, def, self.frame)
    }

    pub(super) fn run_at(&mut self, node: &Node, def: &Arc<dyn BoxDef>, frame: usize) -> Option<Ran> {
        let key = self.base_at(node, def, Level::Full, Some(frame));
        self.runs?.get(&node.id).filter(|r| r.key == key).copied()
    }
}
