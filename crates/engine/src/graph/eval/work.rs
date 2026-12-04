//! The engine's background work: a quick result first and then full size (`preview_level`,
//! `show`), results handed to the window (`publish`), boxes run on Run (`start_run`, `sync_runs`),
//! and the threads that do it (`run`, `worker`).

use super::*;

/// How far a box has got: what it reports, or for one that reports nothing, its time so far
/// against what its last runs at this size took (`timing`: seconds so far and expected), short
/// of the end until it is done.
pub(super) fn guessed(reported: f32, timing: Option<(f64, Option<f64>)>) -> f32 {
    match timing {
        Some((so_far, Some(expected))) if reported <= 0.0 && expected > 0.0 => (so_far / expected).min(0.95) as f32,
        _ => reported,
    }
}

/// One picture's walk back: every output behind each of its asks, and behind any of them.
pub(super) struct Plan {
    per_ask: Vec<Vec<OutRef>>,
    pub(super) all: Vec<OutRef>,
}

impl Plan {
    pub(super) fn of(req: &Req, p: &Picture) -> Plan {
        let mut per_ask = Vec::new();
        let mut all = Vec::new();
        for a in &p.asks {
            let mut seen = Vec::new();
            match a {
                Asked::Output(o) => req.behind(o, &mut seen),
                Asked::Difference(a, b) => {
                    req.behind(a, &mut seen);
                    req.behind(b, &mut seen);
                }
            }
            for o in &seen {
                if !all.contains(o) {
                    all.push(o.clone());
                }
            }
            per_ask.push(seen);
        }
        Plan { per_ask, all }
    }
}

/// What to work out first so that something appears at once; None if the full result is about
/// as quick. With it, the pixels to cut off around a part on screen, and the full size it is a
/// part of.
fn preview_level(req: &Req, p: &Picture, plan: &Plan, walk: &mut Walk) -> (Option<Level>, usize, (usize, usize)) {
    let found = reduced_level(req, p, plan, walk);
    // A box behind the first ask that makes a rougher result on the quick pass has one at full size.
    if found.0.is_none() && plan.per_ask.first().is_some_and(|outs| walk.differs(outs)) {
        return (Some(Level::Quick), 0, (0, 0));
    }
    found
}

/// What [`preview_level`] gives from the image's size alone.
fn reduced_level(req: &Req, p: &Picture, plan: &Plan, walk: &mut Walk) -> (Option<Level>, usize, (usize, usize)) {
    let none = (None, 0, (0, 0));
    let sizes: Vec<(usize, usize)> = plan.all.iter().filter_map(|o| req.file_output(o, p.frame)).filter_map(|f| if let Shape::Image { info, .. } = f.1 { Some((info.w, info.h)) } else { None }).collect();
    let Some(&(w, h)) = sizes.iter().max_by_key(|s| s.0 * s.1) else { return none };
    if w * h <= PREVIEW_ABOVE {
        return none;
    }
    // A box that needs the full image can only be previewed once its result exists.
    if plan.per_ask.first().is_none_or(|outs| walk.waits(outs)) {
        return none;
    }
    // The part on screen is the same part of everything behind the picture only if that is all
    // one size, with no crop, bin or rotation on the way.
    let one_size = || {
        let mut first: Option<(usize, usize, Option<f64>)> = None;
        plan.all.iter().all(|o| match req.shape(o) {
            Some(Shape::Image { info, .. } | Shape::Colour { info }) => *first.get_or_insert((info.w, info.h, info.scale)) == (info.w, info.h, info.scale),
            _ => false,
        })
    };
    // How many pixels around the part on screen are needed: the most for any ask.
    let margin = |walk: &mut Walk| {
        let mut most = 0;
        for a in &p.asks {
            let (a, b) = match a {
                Asked::Output(o) => (o, None),
                Asked::Difference(a, b) => (a, Some(b)),
            };
            most = most.max(walk.margin(a)?);
            if let Some(b) = b {
                most = most.max(walk.margin(b)?);
            }
        }
        Some(most)
    };
    if let Some(v) = p.on_screen {
        if let Some(m) = one_size().then(|| margin(walk)).flatten() {
            let x0 = v.x0.max(0.0).floor() as usize;
            let y0 = v.y0.max(0.0).floor() as usize;
            let x1 = (v.x1.ceil().max(0.0) as usize).min(w);
            let y1 = (v.y1.ceil().max(0.0) as usize).min(h);
            if x1 > x0 && y1 > y0 && m <= MARGIN_MAX && ((x1 - x0) * (y1 - y0)) as f64 <= REGION_MAX {
                // Snap to a grid, so small pans can reuse results.
                let gx0 = x0.saturating_sub(m) & !15;
                let gy0 = y0.saturating_sub(m) & !15;
                let gx1 = ((x1 + m + 15) & !15).min(w);
                let gy1 = ((y1 + m + 15) & !15).min(h);
                return (Some(Level::Crop { x0: gx0 as u32, y0: gy0 as u32, w: (gx1 - gx0) as u32, h: (gy1 - gy0) as u32 }), m, (w, h));
            }
        }
    }
    let k = ((w * h) as f64 / PREVIEW_PIXELS).sqrt().ceil().max(2.0) as u32;
    (Some(Level::Reduced(k)), 0, (w, h))
}

/// One thing ready to show, with its statistics as they are kept: they are copied once, into the
/// results that go out.
#[derive(Clone)]
pub(super) struct Ready {
    pub(super) shown: Shown,
    pub(super) stats: Option<Arc<SideStats>>,
}

/// One picture's asks worked out at a level, ready to show, with how its boxes stand. None for a
/// part on screen that is all margin. `from_cache`: the picture's first ask was kept already.
#[allow(clippy::too_many_arguments)]
pub(super) fn show(sh: &Arc<Shared>, req: &Arc<Req>, pi: usize, plan: &Plan, (lv, margin, whole): (Level, usize, (usize, usize)), runs: &HashMap<BoxId, Ran>, stop: &Stop, from_cache: bool) -> Result<Option<(Vec<Ready>, Vec<BoxState>)>, Cancelled> {
    let p = &req.pictures[pi];
    // The margin of a part on screen is cut off: its pixels did not see all their neighbours.
    // x, y, width and height within the part.
    let trim = match lv {
        Level::Crop { x0, y0, w: cw, h: ch } => {
            let (x0, y0, cw, ch) = (x0 as usize, y0 as usize, cw as usize, ch as usize);
            let tx0 = if x0 == 0 { 0 } else { margin };
            let ty0 = if y0 == 0 { 0 } else { margin };
            let tx1 = if x0 + cw == whole.0 { cw } else { cw.saturating_sub(margin) };
            let ty1 = if y0 + ch == whole.1 { ch } else { ch.saturating_sub(margin) };
            if tx1 <= tx0 || ty1 <= ty0 {
                return Ok(None);
            }
            Some([tx0, ty0, tx1 - tx0, ty1 - ty0])
        }
        _ => None,
    };
    let cut = |d: Data| match (d, trim) {
        (Data::Image(i), Some([x, y, w, h])) if x + w <= i.w && y + h <= i.h => {
            let data = dsp::crop(&i.data, i.w, x, y, w, h);
            let (px, py) = (i.part.rect[0] + x, i.part.rect[1] + y);
            Data::Image(Image { data: data.into(), w, h, part: Part { rect: [px, py, px + w, py + h], step: 1 }, ..i })
        }
        (Data::Colour(c), Some([x, y, w, h])) if x + w <= c.w && y + h <= c.h => Data::Colour(Arc::new(c.cropped(x, y, w, h))),
        (d, _) => d,
    };
    let full_level = lv == Level::Full;
    let keep = req.pictures.iter().map(|p| p.asks.len()).sum();
    let mut walk = Walk::new(&sh.kept, req, p.frame, lv, stop, runs, &plan.all);
    let mut shown = Vec::new();
    for (ai, ask) in p.asks.iter().enumerate() {
        // Another branch than the first ask's, with a box that needs the full image: left out.
        if !full_level && lv != Level::Quick && ai > 0 && walk.waits(&plan.per_ask[ai]) {
            continue;
        }
        let t = Instant::now();
        let (key, got) = match ask {
            Asked::Output(o) => (walk.names.name(o, Level::Full), walk.get_counted(o)?.map_err(|m| m.asked(o.node))),
            Asked::Difference(a, b) => {
                let key = h((walk.names.name(a, Level::Full), walk.names.name(b, Level::Full), "difference"));
                let x = walk.get_counted(a)?.map_err(|m| m.asked(a.node));
                let y = walk.get_counted(b)?.map_err(|m| m.asked(b.node));
                stop.check()?;
                (key, x.and_then(|x| y.and_then(|y| difference(&x, &y).map_err(Absent::Failed))))
            }
        };
        let work = t.elapsed();
        let interim = walk.interim(&plan.per_ask[ai]);
        let full = full_level && !interim;
        let data = got.map(|d| cut(d));
        // The first ask has its full statistics only when it is finished: a box's quick results
        // come one after another, and each would cost a shrunk copy.
        let stats = match &data {
            Ok(Data::Image(i)) => Some(stats_of(&sh.sides, i, if ai == 0 { full } else { full_level }, keep)),
            Ok(Data::Colour(c)) => Some(stats_of(&sh.sides, &c.as_image(), if ai == 0 { full } else { full_level }, keep)),
            _ => None,
        };
        // The first ask is what the window keeps as an image of its own: a result no box changed
        // is a frame of the file's series, copied here, off the window's thread.
        let data = if ai == 0 { data.map(own) } else { data };
        shown.push(Ready { shown: Shown { picture: pi, ask: ai, key, full, data, stats: None, cached: from_cache, work_ms: if from_cache { 0.0 } else { work.as_secs_f64() * 1e3 } }, stats });
    }
    let boxes = walk.states(&plan.all);
    Ok(Some((shown, boxes)))
}

/// What has gone out for a request so far: the latest for each ask, and how each box stands.
#[derive(Default, Clone)]
pub(super) struct Sent {
    pub(super) shown: Vec<Ready>,
    pub(super) boxes: Vec<BoxState>,
}

impl Sent {
    /// Takes one picture's part in, in place of what it had before.
    pub(super) fn take(&mut self, pi: usize, plan: &Plan, (shown, boxes): (Vec<Ready>, Vec<BoxState>)) {
        self.shown.retain(|s| s.shown.picture != pi || !shown.iter().any(|n| n.shown.ask == s.shown.ask));
        self.shown.extend(shown);
        self.shown.sort_by_key(|s| (s.shown.picture, s.shown.ask));
        self.boxes.retain(|b| !plan.all.iter().any(|o| o.node == b.node));
        self.boxes.extend(boxes);
    }
}

/// What is going out for a request: what was sent, and the files being read for it.
fn results_of(sh: &Shared, req: &Req, sent: &Sent) -> Results {
    let ms = req.at.elapsed().as_secs_f64() * 1e3;
    let shown = sent.shown.iter().map(|r| Shown { stats: r.stats.as_ref().map(|k| k.stats.clone()), ..r.shown.clone() }).collect();
    let reading = sh.kept.reads.lock().unwrap().values().filter(|j| j.running && req.graph.node(j.owner).is_some()).map(|j| {
        let (frac, what) = j.read.state();
        Reading { node: j.owner, file: j.file.clone(), output: j.output.clone(), frac, what, totals: j.totals.clone() }
    }).collect();
    Results { content: req.content, shown, boxes: sent.boxes.clone(), reading, ms, at: Instant::now() }
}

fn publish(sh: &Shared, req: &Arc<Req>, sent: &Sent, gen_id: u64) {
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    let results = results_of(sh, req, sent);
    // Checked again where it is written: new settings clear `out` after changing the generation.
    let mut out = sh.out.lock().unwrap();
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    *sh.last.lock().unwrap() = Some((req.clone(), sent.clone(), gen_id));
    *out = Some(results);
    drop(out);
    (sh.wake)();
}

/// What was last published goes out again with how far the files being read have got.
fn republish(sh: &Shared) {
    let mut out = sh.out.lock().unwrap();
    let Some((req, sent, gen_id)) = sh.last.lock().unwrap().clone() else { return };
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    *out = Some(results_of(sh, &req, &sent));
    drop(out);
    (sh.wake)();
}

/// Stop runs on this request's images whose settings or inputs no longer match, and forget
/// finished ones that are no longer wanted.
fn sync_runs(sh: &Shared, req: &Req) {
    let mut here: Vec<(u64, String, usize)> = Vec::new();
    for p in &req.pictures {
        here.extend(req.homes(&Plan::of(req, p).all, p.frame));
    }
    let on_these = |j: &RunJob| j.home.iter().any(|x| here.contains(x));
    let mut jobs = sh.kept.jobs.lock().unwrap();
    let runs = snapshot(&jobs);
    for (id, j) in jobs.iter() {
        if j.running && on_these(j) && !run_matches(req, *id, j, &runs) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }
    jobs.retain(|id, j| j.running || !on_these(j) || req.graph.node(*id).is_some());
    // Finished results for other images, the most recent few: going back to one shows it at once.
    // Each holds a full-size image (64 MB at 4k) outside the limit on results kept, and with Keep
    // filters every image's box has a new number, so without this they built up all session.
    let mut images: Vec<(Instant, Vec<(u64, String, usize)>)> = Vec::new();
    for j in jobs.values().filter(|j| !j.running && !on_these(j)) {
        match images.iter_mut().find(|(_, s)| *s == j.home) {
            Some((t, _)) => *t = (*t).max(j.started),
            None => images.push((j.started, j.home.clone())),
        }
    }
    if images.len() > OTHER_IMAGES_KEPT {
        images.sort_unstable_by_key(|(t, _)| *t);
        let dropped: Vec<_> = images[..images.len() - OTHER_IMAGES_KEPT].iter().map(|(_, s)| s.clone()).collect();
        jobs.retain(|_, j| j.running || !dropped.contains(&j.home));
    }
}

/// Start a box that runs on Run: work out what is wired into it at full size, then run it on a
/// thread of its own.
fn start_run(sh: &Arc<Shared>, req: &Arc<Req>, id: BoxId, stop: &Stop, again: bool) -> Result<(), Cancelled> {
    let Some((node, def)) = req.boxed(id) else {
        // A file: what it was reading and was stopped or failed is read again.
        sh.kept.restart_reads(id);
        return Ok(());
    };
    if node.on && def.runs(&node.v) == Runs::Background && req.kind(id) == Frames::Each {
        return restart_bg(sh, req, id);
    }
    if !node.on || def.runs(&node.v) != Runs::OnRun || !matches!(req.kind(id), Frames::Each | Frames::Series { all_at_once: true }) {
        return Ok(());
    }
    let frame = req.frame_of(id);
    let runs = sh.kept.ran();
    // Every output of the box that anything asked for has behind it.
    let mut behind = Vec::new();
    for p in &req.pictures {
        behind.extend(Plan::of(req, p).all);
    }
    for (o, _) in sh.small_wanted() {
        req.behind(&o, &mut behind);
    }
    let mut walk = Walk::new(&sh.kept, req, frame, Level::Full, stop, &runs, &behind);
    let Ok(brought) = walk.inputs(node, def, false)? else { return Ok(()) };
    let brought: Vec<Vec<(Data, Params)>> = brought.into_iter().map(|wires| wires.into_iter().filter_map(|(b, v)| if let Brought::One(d) = b { Some((d, v)) } else { None }).collect()).collect();
    let key = walk.names.base(node, def, Level::Full);
    let feeds: Vec<Vec<Feed>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Feed { shape: shape_of(d), v: v.clone() }).collect()).collect();
    let outs: Vec<String> = def.outputs(&node.v, &feeds).into_iter().map(|d| d.key).collect();
    let mut wanted: Vec<bool> = outs.iter().map(|k| behind.iter().any(|o| o.node == id && o.output == *k)).collect();
    if !wanted.contains(&true) {
        match wanted.get_mut(def.default_output(&node.v)) {
            Some(w) => *w = true,
            None => return Ok(()),
        }
    }
    let mut home = Vec::new();
    for i in def.inputs() {
        for w in req.graph.wires_into(InRef { node: id, input: i.key }) {
            req.behind(&w.from, &mut home);
        }
    }
    let home = req.homes(&home, frame);
    let home_file = home.first().map(|h| h.0);
    let channels = walk.file_channels(id);
    let flag = Arc::new(AtomicBool::new(false));
    let (report, progress, stage) = {
        let mut jobs = sh.kept.jobs.lock().unwrap();
        if let Some(old) = jobs.get(&id) {
            old.stop.store(true, Ordering::Relaxed);
        }
        // Keep the last plots on show until the new run has its own.
        let report = Arc::new(Mutex::new(jobs.get(&id).map_or_else(Default::default, |o| o.report.lock().unwrap().clone())));
        let (progress, stage) = (Arc::new(AtomicU32::new(0)), Arc::new(Mutex::new(None)));
        jobs.insert(id, RunJob {
            home,
            key,
            read: readout_hash(node, def),
            again,
            stop: flag.clone(),
            running: true,
            queued: true,
            iterations: 0,
            latest: Vec::new(),
            complete: false,
            revision: 0,
            report: report.clone(),
            progress: progress.clone(),
            stage: stage.clone(),
            error: None,
            started: Instant::now(),
            label: def.name().to_string(),
        });
        (report, progress, stage)
    };
    let (sh2, def, v) = (sh.clone(), def.clone(), node.v.clone());
    let (file, label) = (home_file, def.name().to_string());
    std::thread::Builder::new()
        .name("slow layer".into())
        .spawn(move || {
            crate::background_priority(1);
            let st = Stop::flag(flag.clone());
            // Its turn: one heavy job at a time. Stopped or replaced while it waits, it never runs.
            let turn = sh2.queue.enter(crate::lanes::Ticket { file, quick: false, bulk: false, beside: false, label, stop: st.clone() });
            let Ok(_turn) = turn else {
                if let Some(j) = sh2.kept.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                    j.running = false;
                    j.queued = false;
                }
                sh2.m.lock().unwrap().dirty = true;
                sh2.cv.notify_all();
                (sh2.wake)();
                return;
            };
            if let Some(j) = sh2.kept.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                j.queued = false;
            }
            (sh2.wake)();
            let wired: Vec<Vec<Wired>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Wired { data: In::One(d.clone()), v }).collect()).collect();
            let channels: &dyn Channels = channels.as_ref().map_or(&NoChannels, |c| c);
            let (slot, room) = (sh2.kept.slot(id), |n: u64| sh2.kept.fits(n));
            let job = Job { inputs: &wired, v: &v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &st, progress: &progress, note: &stage, slow: Some(&report), channels, kept: &slot, room: &room };
            // What the box hands over, into its run: unless a newer run of the box has replaced it.
            let take = |made: Made, complete: bool, only_new: bool| {
                if let Some(j) = sh2.kept.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                    let mut any = false;
                    for (k, d) in outs.iter().zip(made) {
                        let Some(d) = d else { continue };
                        match j.latest.iter_mut().find(|l| l.0 == *k) {
                            Some(l) if only_new && same_data(&l.1, &d) => continue,
                            Some(l) => l.1 = d,
                            None => j.latest.push((k.clone(), d)),
                        }
                        any = true;
                    }
                    if any {
                        j.iterations += 1;
                        j.complete = complete;
                        j.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
                    }
                }
                sh2.m.lock().unwrap().dirty = true;
                sh2.cv.notify_all();
            };
            let res = guarded(|| sh2.install_heavy(|| def.run(&job, &mut |made, quality| take(made, quality == Quality::Complete, false))));
            // What it returns is its result, if that is not what it last handed over.
            let res = res.map(|made| take(made, true, true));
            if let Some(j) = sh2.kept.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                j.running = false;
                // Stopped before it had anything to hand over is not an error.
                if let (Err(FilterError::Msg(m)), false) = (res, st.stale() && j.latest.is_empty()) {
                    j.error = Some(m);
                }
            }
            sh2.m.lock().unwrap().dirty = true;
            sh2.cv.notify_all();
            (sh2.wake)();
        })
        .unwrap();
    Ok(())
}

/// A box that runs on Run whose settings for how its result is read out have changed since its
/// last run is started again, to hand over its outputs from what it kept.
fn ensure_read(sh: &Arc<Shared>, req: &Arc<Req>, stop: &Stop) -> Result<(), Cancelled> {
    let runs = sh.kept.ran();
    let mut asked: Vec<(usize, Vec<OutRef>)> = req.pictures.iter().map(|p| (p.frame, Plan::of(req, p).all)).collect();
    for (o, frame) in sh.small_wanted() {
        let mut behind = Vec::new();
        req.behind(&o, &mut behind);
        asked.push((frame, behind));
    }
    let mut again: Vec<BoxId> = Vec::new();
    for (frame, outs) in &asked {
        let mut walk = Walk::new(&sh.kept, req, *frame, Level::Full, stop, &runs, outs);
        for (node, def, _) in walk.boxes(outs) {
            if !node.on || readout_places(node, def).is_empty() || again.contains(&node.id) || !matches!(req.kind(node.id), Frames::Each | Frames::Series { all_at_once: true }) {
                continue;
            }
            let key = walk.names.base(node, def, Level::Full);
            let stale = sh.kept.jobs.lock().unwrap().get(&node.id).is_some_and(|j| j.key == key && !j.running && !j.latest.is_empty() && j.read != readout_hash(node, def));
            if stale {
                again.push(node.id);
            }
        }
        stop.check()?;
    }
    for id in again {
        start_run(sh, req, id, stop, true)?;
    }
    Ok(())
}

/// Every box that runs in the background behind what the request asks for has a run for its
/// name, or is stopped for the new one: a result made from what stood in is kept under its own
/// name, so a walk may never reach the box.
fn ensure_bg(sh: &Arc<Shared>, req: &Arc<Req>, stop: &Stop) -> Result<(), Cancelled> {
    if sh.kept.starter.get().is_none() {
        return Ok(());
    }
    let runs = sh.kept.ran();
    let mut asked: Vec<(usize, Vec<OutRef>)> = req.pictures.iter().map(|p| (p.frame, Plan::of(req, p).all)).collect();
    for (o, frame) in sh.small_wanted() {
        let mut behind = Vec::new();
        req.behind(&o, &mut behind);
        asked.push((frame, behind));
    }
    for (frame, outs) in &asked {
        let mut walk = Walk::new(&sh.kept, req, *frame, Level::Full, stop, &runs, outs);
        for (node, def, _) in walk.boxes(outs) {
            if def.runs(&node.v) == Runs::Background && req.kind(node.id) == Frames::Each && def.inputs().iter().all(|i| i.optional || !req.graph.wires_into(InRef { node: node.id, input: i.key }).is_empty()) {
                walk.bg_look(node, def);
            }
        }
        stop.check()?;
    }
    Ok(())
}

/// Start the run of a box that runs in the background again, if none is running for it: for a
/// box the user stopped, or to run it afresh.
fn restart_bg(sh: &Arc<Shared>, req: &Arc<Req>, id: BoxId) -> Result<(), Cancelled> {
    let Some((node, def)) = req.boxed(id) else { return Ok(()) };
    if def.inputs().iter().any(|i| !i.optional && req.graph.wires_into(InRef { node: id, input: i.key }).is_empty()) {
        return Ok(());
    }
    let frame = req.frame_of(id);
    let runs = sh.kept.ran();
    let key = Names::new(req, frame, Some(&runs)).base(node, def, Level::Full);
    let start = {
        let mut bg = sh.kept.bg.lock().unwrap();
        if bg.get(&id).is_some_and(|e| e.running) {
            return Ok(());
        }
        let last = bg.get(&id).and_then(|e| e.stand());
        begin_bg(&mut bg, req, id, def.name().to_string(), frame, key, last)
    };
    start_bg(sh, start);
    Ok(())
}

/// What a run in the background has done, as a line in the list of work going on.
pub(super) fn bar_of(label: &str, queued: bool, progress: &AtomicU32, stage: &Mutex<Option<String>>, stop: &Arc<AtomicBool>) -> crate::task::Bar {
    let said = stage.lock().unwrap().clone();
    let (frac, what) = match (queued, said) {
        (true, _) => (-1.0, format!("{label}: Waiting")),
        (false, Some(s)) => (progress.load(Ordering::Relaxed) as f32 / 1000.0, format!("{label}: {s}")),
        (false, None) => (progress.load(Ordering::Relaxed) as f32 / 1000.0, label.to_string()),
    };
    crate::task::Bar { frac, what, stop: Some(stop.clone()) }
}

/// A run of a box in the background ends: it is no longer running, stopped by the user if its
/// stop was set and the box was not given a new name, and failed with `error` unless it was
/// stopped before it had anything.
fn end_bg(sh: &Shared, id: BoxId, flag: &Arc<AtomicBool>, error: Option<String>) {
    let stale = flag.load(Ordering::Relaxed);
    if let Some(j) = sh.kept.bg.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, flag)) {
        j.running = false;
        j.queued = false;
        j.stopped = stale && !j.replaced;
        if !(stale && j.latest.is_empty()) {
            j.error = error;
        }
    }
    sh.m.lock().unwrap().dirty = true;
    sh.cv.notify_all();
    (sh.wake)();
}

/// Run a box in the background on a thread of its own: its inputs at full size, then its turn,
/// then the box. Its results go into its entry in the table as it hands them over.
pub(super) fn start_bg(sh: &Arc<Shared>, s: BgStart) {
    let sh2 = sh.clone();
    std::thread::Builder::new()
        .name("background box".into())
        .spawn(move || {
            crate::background_priority(1);
            let BgStart { req, id, frame, flag, report, progress, stage, label } = s;
            let st = Stop::flag(flag.clone());
            let Some((node, def)) = req.boxed(id) else { return end_bg(&sh2, id, &flag, None) };
            let runs = sh2.kept.ran();
            let mut behind = Vec::new();
            for i in def.inputs() {
                for w in req.graph.wires_into(InRef { node: id, input: i.key }) {
                    req.behind(&w.from, &mut behind);
                }
            }
            let home_file = req.homes(&behind, frame).first().map(|h| h.0);
            // What is wired into it, at full size. Not there yet (an input that runs in the
            // background too): it ends, and starts again when its name has changed with that one.
            let (brought, channels) = {
                let mut walk = Walk::bare(&sh2.kept, &req, frame, Level::Full, &st, &runs, &behind);
                let got = walk.inputs(node, def, false);
                let channels = walk.file_channels(id);
                match got {
                    Ok(Ok(b)) => (b.into_iter().map(|wires| wires.into_iter().filter_map(|(b, v)| if let Brought::One(d) = b { Some((d, v)) } else { None }).collect()).collect::<Vec<Vec<(Data, Params)>>>(), channels),
                    _ => return end_bg(&sh2, id, &flag, None),
                }
            };
            let feeds: Vec<Vec<Feed>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Feed { shape: shape_of(d), v: v.clone() }).collect()).collect();
            let outs: Vec<String> = def.outputs(&node.v, &feeds).into_iter().map(|d| d.key).collect();
            let wanted = vec![true; outs.len()];
            // Its turn: one heavy job at a time. Stopped or replaced while it waits, it never runs.
            let turn = sh2.queue.enter(crate::lanes::Ticket { file: home_file, quick: false, bulk: false, beside: false, label, stop: st.clone() });
            let Ok(_turn) = turn else { return end_bg(&sh2, id, &flag, None) };
            if let Some(j) = sh2.kept.bg.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                j.queued = false;
            }
            (sh2.wake)();
            let wired: Vec<Vec<Wired>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Wired { data: In::One(d.clone()), v }).collect()).collect();
            let channels: &dyn Channels = channels.as_ref().map_or(&NoChannels, |c| c);
            let (slot, room) = (sh2.kept.slot(id), |n: u64| sh2.kept.fits(n));
            let job = Job { inputs: &wired, v: &node.v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &st, progress: &progress, note: &stage, slow: Some(&report), channels, kept: &slot, room: &room };
            // What the box hands over, into its entry: unless a newer run has replaced it.
            let take = |made: Made, complete: bool, only_new: bool| {
                if let Some(j) = sh2.kept.bg.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                    let mut any = false;
                    for (k, d) in outs.iter().zip(made) {
                        let Some(d) = d else { continue };
                        match j.latest.iter_mut().find(|l| l.0 == *k) {
                            Some(l) if only_new && same_data(&l.1, &d) => continue,
                            Some(l) => l.1 = d,
                            None => j.latest.push((k.clone(), d)),
                        }
                        any = true;
                    }
                    if any {
                        j.complete = complete;
                        j.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
                    }
                }
                sh2.m.lock().unwrap().dirty = true;
                sh2.cv.notify_all();
                (sh2.wake)();
            };
            let res = guarded(|| sh2.install_heavy(|| def.run(&job, &mut |made, quality| take(made, quality == Quality::Complete, false))));
            // What it returns is its result, if that is not what it last handed over.
            let res = res.map(|made| take(made, true, true));
            end_bg(&sh2, id, &flag, if let Err(FilterError::Msg(m)) = res { Some(m) } else { None });
        })
        .unwrap();
}

/// What a file's scan or spectrum image is as the file's own `Files` gives it.
pub(super) fn read_data(files: &dyn Files, file: &FileId, output: &str, kind: DataKind, read: &Read) -> Result<Data, String> {
    let run = std::panic::AssertUnwindSafe(|| match kind {
        DataKind::FourD => files.scan(file, output, read).map(Data::FourD),
        DataKind::SpectrumImage => files.spectrum_image(file, output, read).map(Data::SpectrumImage),
        _ => Err("Not a scan or a spectrum image".to_string()),
    });
    std::panic::catch_unwind(run).unwrap_or_else(|_| Err("The file could not be read".into()))
}

/// How often a scan's totals so far go out.
const TOTALS_EVERY: Duration = Duration::from_millis(250);

/// The totals of the patterns read so far, as an image of the scan.
fn totals_image(totals: Vec<f32>, scan: [usize; 2], step: &Option<(f64, String)>) -> Option<Image> {
    let (h, w) = (scan[0], scan[1]);
    (totals.len() == w * h && w * h > 0).then(|| {
        let info = ImageInfo { w, h, scale: step.as_ref().map(|s| s.0), unit: step.as_ref().map_or_else(String::new, |s| s.1.clone()), ..Default::default() };
        Image { data: totals.into(), w, h, frames: 1, part: Part::whole(w, h, 1), info: Arc::new(info), values: Values::counts() }
    })
}

/// Read a file's scan or spectrum image on a thread of its own, with its totals going out every
/// 250 ms. Its result goes into the second store for the file output, unless the output has left
/// the graph.
pub(super) fn start_read(sh: &Arc<Shared>, s: ReadStart) {
    let sh2 = sh.clone();
    std::thread::Builder::new()
        .name("reading file".into())
        .spawn(move || {
            crate::background_priority(1);
            let ReadStart { req, name, owner, file, output, kind, read, scan, step } = s;
            let done = Arc::new(AtomicBool::new(false));
            let ticker = {
                let (sh3, read, done, step) = (sh2.clone(), read.clone(), done.clone(), step.clone());
                std::thread::Builder::new().name("reading file totals".into()).spawn(move || {
                    let mut last = Instant::now();
                    while !done.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(10));
                        if last.elapsed() < TOTALS_EVERY {
                            continue;
                        }
                        last = Instant::now();
                        let totals = read.totals().and_then(|t| totals_image(t, scan, &step));
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(j) = sh3.kept.reads.lock().unwrap().get_mut(&name).filter(|j| Arc::ptr_eq(&j.read, &read)) {
                            j.totals = totals;
                        }
                        republish(&sh3);
                    }
                })
            };
            let res = sh2.install_heavy(|| read_data(&*req.files, &file, &output, kind, &read));
            done.store(true, Ordering::Relaxed);
            if let Ok(t) = ticker {
                let _ = t.join();
            }
            let stale = read.flag().load(Ordering::Relaxed);
            {
                let mut reads = sh2.kept.reads.lock().unwrap();
                if let Some(j) = reads.get_mut(&name).filter(|j| Arc::ptr_eq(&j.read, &read)) {
                    j.running = false;
                    j.totals = None;
                    match res {
                        Ok(d) if !stale => sh2.kept.cache.lock().unwrap().put(name, d, owner),
                        Ok(_) => j.stopped = true,
                        Err(_) if stale => j.stopped = true,
                        Err(m) => j.error = Some(m),
                    }
                }
            }
            sh2.m.lock().unwrap().dirty = true;
            sh2.cv.notify_all();
            (sh2.wake)();
        })
        .unwrap();
}

/// The small pictures of a request, one by one: each from a reduced copy where it can be. Between
/// pictures it waits while the picture's worker has anything in hand, and what is made so far goes
/// out after each.
fn small_pictures(sh: &Arc<Shared>, req: &Arc<Req>, runs: &HashMap<BoxId, Ran>, stop: &Stop, gen_id: u64) -> Result<(), Cancelled> {
    let mut made = Vec::new();
    let mut made_colour = Vec::new();
    for (o, frame, px) in &req.small {
        loop {
            stop.check()?;
            if !sh.picture_waits() {
                break;
            }
            let st = sh.small.lock().unwrap();
            drop(sh.small_cv.wait_timeout(st, Duration::from_millis(20)).unwrap());
        }
        let px = (*px).max(1) as usize;
        let mut behind = Vec::new();
        req.behind(o, &mut behind);
        let across = behind.iter().filter_map(|o| req.file_output(o, *frame)).filter_map(|f| if let Shape::Image { info, .. } = f.1 { Some(info.w.max(info.h)) } else { None }).max().unwrap_or(0);
        let k = across.div_ceil(px);
        let reduced = k >= 2 && !Walk::new(&sh.kept, req, *frame, Level::Full, stop, runs, &behind).waits(&behind);
        let lv = if reduced { Level::Reduced(k as u32) } else { Level::Full };
        let got = Walk::new(&sh.kept, req, *frame, lv, stop, runs, &behind).get(o)?;
        let name = Names::new(req, *frame, Some(runs)).name(o, Level::Full);
        match got {
            Ok(Data::Image(i)) => {
                let k = i.w.max(i.h).div_ceil(px);
                let Data::Image(i) = (if k >= 2 { derive(&Data::Image(i), Level::Reduced(k as u32)) } else { own(Data::Image(i)) }) else { continue };
                made.push((o.clone(), name, i));
            }
            Ok(Data::Colour(c)) => {
                let k = c.w.max(c.h).div_ceil(px);
                made_colour.push((o.clone(), name, if k >= 2 { Arc::new(c.reduced(k)) } else { c }));
            }
            _ => continue,
        }
        let mut out = sh.small_out.lock().unwrap();
        if sh.small_gen.load(Ordering::Relaxed) != gen_id {
            return Err(Cancelled);
        }
        *out = Some(made.clone());
        *sh.small_colour_out.lock().unwrap() = Some(made_colour.clone());
        drop(out);
        (sh.wake)();
    }
    Ok(())
}

/// The thread that makes small pictures, in the idle lane: it starts again whenever the small
/// request changes.
pub(super) fn small_worker(sh: Arc<Shared>) {
    crate::background_priority(2);
    loop {
        let (req, gen_id) = {
            let mut st = sh.small.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if st.dirty {
                    st.dirty = false;
                    break (st.req.clone(), sh.small_gen.load(Ordering::Relaxed));
                }
                st = sh.small_cv.wait(st).unwrap();
            }
        };
        let Some(req) = req else { continue };
        let stop = Stop::generation(sh.small_gen.clone(), gen_id);
        let (s2, r2) = (sh.clone(), req.clone());
        let work = std::panic::AssertUnwindSafe(|| {
            let runs = s2.kept.ran();
            let _ = s2.install_idle(|| small_pictures(&s2, &r2, &runs, &stop, gen_id));
        });
        // A crash in one box leaves its picture out: the full result shows it.
        let _ = std::panic::catch_unwind(work);
    }
}

pub(super) fn run(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64, starts: Vec<BoxId>) -> Result<(), Cancelled> {
    let stop = Stop::generation(sh.generation.clone(), gen_id);
    sync_runs(sh, req);
    sh.kept.sweep_bg(req);
    sh.kept.sweep(req);
    for (n, id) in starts.iter().enumerate() {
        if start_run(sh, req, *id, &stop, false).is_err() {
            // Overtaken by a newer request: start it from that one.
            let mut st = sh.m.lock().unwrap();
            st.start.extend_from_slice(&starts[n..]);
            st.dirty = true;
            return Err(Cancelled);
        }
    }
    ensure_read(sh, req, &stop)?;
    ensure_bg(sh, req, &stop)?;
    let runs = sh.kept.ran();
    let plans: Vec<Plan> = req.pictures.iter().map(|p| Plan::of(req, p)).collect();
    let mut sent = Sent::default();
    // The pictures still to work out at full size, and whether any had a quick result first.
    let mut left = Vec::new();
    let mut quick = false;
    let mut differing = false;
    for (pi, plan) in plans.iter().enumerate() {
        let p = &req.pictures[pi];
        let mut walk = Walk::new(&sh.kept, req, p.frame, Level::Full, &stop, &runs, &plan.all);
        // Already worked out: show it at once.
        let lead = match p.asks.first() {
            Some(Asked::Output(o)) | Some(Asked::Difference(o, _)) => o,
            None => continue,
        };
        let top = walk.names.stored(lead, Level::Full);
        if sh.kept.cache.lock().unwrap().has(top) {
            if let Some(part) = show(sh, req, pi, plan, (Level::Full, 0, (0, 0)), &runs, &stop, true)? {
                sent.take(pi, plan, part);
                publish(sh, req, &sent, gen_id);
            }
            continue;
        }
        left.push(pi);
        let (level, margin, whole) = preview_level(req, p, plan, &mut walk);
        if let Some(level) = level {
            quick = true;
            differing |= plan.per_ask.first().is_some_and(|outs| walk.differs(outs));
            if let Some(part) = show(sh, req, pi, plan, (level, margin, whole), &runs, &stop, false)? {
                sent.take(pi, plan, part);
                publish(sh, req, &sent, gen_id);
            }
        }
    }
    if quick {
        // Wait for the settings to stop changing before the full-size work.
        let t = Instant::now();
        let wait = if differing { SETTLE_DIFFERING } else { SETTLE };
        let mut st = sh.m.lock().unwrap();
        while !st.settled && !st.quit && t.elapsed() < wait && !stop.stale() {
            let left = wait.saturating_sub(t.elapsed());
            st = sh.cv.wait_timeout(st, left).unwrap().0;
        }
        drop(st);
        stop.check()?;
    }
    if !left.is_empty() {
        sh.kept.progress.store(0, Ordering::Relaxed);
        for pi in left {
            sh.busy_full.store(true, Ordering::Relaxed);
            // A quick result from a box that runs on Run goes out as a quick one, however much
            // of the image it covers.
            let part = show(sh, req, pi, &plans[pi], (Level::Full, 0, (0, 0)), &runs, &stop, false);
            sh.busy_full.store(false, Ordering::Relaxed);
            if let Some(part) = part? {
                sent.take(pi, &plans[pi], part);
                publish(sh, req, &sent, gen_id);
            }
        }
    }
    Ok(())
}

/// After a crash outside any one box: every ask is absent, with [`CRASHED`] as the reason, so
/// that the view doesn't stay on "working".
fn show_after_crash(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64) {
    sh.busy_full.store(false, Ordering::Relaxed);
    let runs = sh.kept.ran();
    let mut sent = Sent::default();
    for (pi, p) in req.pictures.iter().enumerate() {
        let mut names = Names::new(req, p.frame, Some(&runs));
        for (ai, a) in p.asks.iter().enumerate() {
            let key = match a {
                Asked::Output(o) => names.name(o, Level::Full),
                Asked::Difference(a, b) => h((names.name(a, Level::Full), names.name(b, Level::Full), "difference")),
            };
            sent.shown.push(Ready { shown: Shown { picture: pi, ask: ai, key, full: true, data: Err(Absent::Failed(CRASHED.into())), stats: None, cached: false, work_ms: 0.0 }, stats: None });
        }
    }
    publish(sh, req, &sent, gen_id);
}

pub(super) fn worker(sh: Arc<Shared>) {
    crate::background_priority(1);
    loop {
        let (req, gen_id, starts) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if st.dirty {
                    st.dirty = false;
                    sh.picture_busy.store(true, Ordering::Relaxed);
                    break (st.req.clone(), sh.generation.load(Ordering::Relaxed), std::mem::take(&mut st.start));
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let Some(req) = req else {
            sh.picture_busy.store(false, Ordering::Relaxed);
            continue;
        };
        let (s2, r2) = (sh.clone(), req.clone());
        let work = std::panic::AssertUnwindSafe(|| {
            let _ = sh.install(move || run(&s2, &r2, gen_id, starts));
        });
        if std::panic::catch_unwind(work).is_err() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| show_after_crash(&sh, &req, gen_id)));
        }
        sh.picture_busy.store(false, Ordering::Relaxed);
        sh.small_cv.notify_all();
    }
}

#[cfg(test)]
mod progress_tests {
    use super::guessed;

    #[test]
    fn a_box_that_reports_nothing_moves_on_from_its_last_time() {
        // It reports: that is what shows.
        assert_eq!(guessed(0.3, Some((5.0, Some(10.0)))), 0.3);
        // It doesn't: half its last time gone, half way; never the end until it is done.
        assert_eq!(guessed(0.0, Some((5.0, Some(10.0)))), 0.5);
        assert_eq!(guessed(0.0, Some((50.0, Some(10.0)))), 0.95);
        // Never run before: nothing to go on.
        assert_eq!(guessed(0.0, Some((5.0, None))), 0.0);
        assert_eq!(guessed(0.0, None), 0.0);
    }
}
