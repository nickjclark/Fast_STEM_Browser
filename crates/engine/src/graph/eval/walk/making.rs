//! Working out a box's result from its inputs, counting what is missing, and the states shown
//! on the boxes.

use super::*;

impl<'a> Walk<'a> {
    /// Runs a box on what is wired into it. If it fails it passes its main input on, with the
    /// reason kept for it; with no main input its outputs are absent.
    pub(in super::super::super) fn work(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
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
    pub(in super::super::super) fn count(&mut self, o: &OutRef, seen: &mut Vec<BoxId>) {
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
    pub(in super::super::super) fn get_counted(&mut self, o: &OutRef) -> Result<Got, Cancelled> {
        if self.lv == Level::Full {
            let mut seen = Vec::new();
            self.count(o, &mut seen);
            (self.to_run, self.ran) = (seen.len() as u32, 0);
        }
        self.get(o)
    }

    /// The boxes among `outs` that are on, each once, with its outputs there.
    pub(in super::super::super) fn boxes(&self, outs: &[OutRef]) -> Vec<(&'a Node, &'a Arc<dyn BoxDef>, Vec<OutRef>)> {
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
    pub(in super::super::super) fn waits(&mut self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(node, def, its)| {
            def.full_only(&node.v) && its.iter().any(|o| {
                let full = self.names.stored(o, Level::Full);
                !self.sh.cache.lock().unwrap().has(full)
            })
        })
    }

    /// A box among `outs` makes a rougher result on the quick pass than on the full one.
    pub(in super::super::super) fn differs(&self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(_, def, _)| def.quick_differs())
    }

    /// A box among `outs` that runs on Run has only a quick result so far.
    pub(in super::super::super) fn interim(&mut self, outs: &[OutRef]) -> bool {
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
    pub(in super::super::super) fn margin(&mut self, o: &OutRef) -> Option<usize> {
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
    pub(in super::super::super) fn states(&mut self, outs: &[OutRef]) -> Vec<BoxState> {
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
