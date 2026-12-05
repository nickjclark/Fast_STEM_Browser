//! Boxes that run on Run or in the background: whether their kept run still fits, asking the
//! background for results, and what a whole-series run has made.

use super::*;

impl<'a> Walk<'a> {
    /// A file's scan or spectrum image: kept from before, or read in the background (on the
    /// caller's thread where the walk is for [`work_out`], or the store has no engine).
    pub(super) fn file_big(&mut self, o: &OutRef, at: u64) -> Got {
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
    pub(super) fn ran_whole(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef) -> Result<Got, Cancelled> {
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
    pub(super) fn unrun(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> Result<Got, Cancelled> {
        let Some(main) = def.main_input() else { return Ok(Err(Miss::Absent(Absent::NotRun))) };
        let Some(from) = self.req.wired(node, def, main) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
        Ok(self.get(&from)?.map_err(|m| Miss::Absent(m.read_by(node.id, from.node))))
    }

    /// Looks at the run of a box that runs in the background for its name now, and the answer it
    /// gives with that answer's number. A name with no run gets one, started once the run for an
    /// older name has stopped (that one is stopped here). The store must have a starter.
    pub(in super::super::super) fn bg_look(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> (BgAnswer, u64) {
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
    pub(super) fn background(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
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
    pub(super) fn of_run(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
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
    pub(in super::super::super) fn passes(&mut self, node: &Node, def: &Arc<dyn BoxDef>, m: String) -> Result<Got, Cancelled> {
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
    pub(in super::super::super) fn removed(&mut self, node: &Node, def: &Arc<dyn BoxDef>, at: u64) -> Result<Got, Cancelled> {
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
    pub(super) fn ran(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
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
}
