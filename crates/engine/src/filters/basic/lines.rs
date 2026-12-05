//! Scan line correction and mains interference removal.

use super::*;

impl ScanLines {
    pub(super) fn options(v: &Params) -> (bool, scanline::Options) {
        (v[0].choice() == 1, scanline::Options { brightness: v[1].choice() == 1, shift: v[2].choice() == 1, strength: v[3].num() as f32 })
    }

    pub(super) fn key(columns: bool, o: &scanline::Options) -> (bool, bool, bool, u32) {
        (columns, o.brightness, o.shift, o.strength.to_bits())
    }

    pub(super) fn keep(&self, p: &Plane, columns: bool, o: &scanline::Options, c: &scanline::Corrected) {
        // Not for a video or a save's frames, which would push out the window's.
        if crate::priority_level() >= 2 {
            return;
        }
        let key = Self::key(columns, o);
        let mut g = self.last.lock().unwrap();
        g.retain(|f| f.input.alive() && !(f.key == key && f.input.is(&p.data)));
        g.push(LineFit { input: p.data.downgrade(), key, offsets: Arc::new(c.offsets.clone()), shifts: Arc::new(c.shifts.clone()) });
        if g.len() > KEPT_LINE_FITS {
            g.remove(0);
        }
    }

    /// The brightness and shift of each line: from the last run if it was on this image with
    /// these settings, otherwise measured now.
    pub(super) fn measured(&self, p: &Plane, columns: bool, o: scanline::Options, stop: &Stop) -> Result<(Arc<Vec<f32>>, Arc<Vec<f32>>), FilterError> {
        let key = Self::key(columns, &o);
        if let Some(f) = self.last.lock().unwrap().iter().find(|f| f.key == key && f.input.is(&p.data)) {
            return Ok((f.offsets.clone(), f.shifts.clone()));
        }
        require_finite_for(p, "Scan-line correction")?;
        let c = self.correct(p, columns, o, stop)?;
        self.keep(p, columns, &o, &c);
        Ok((Arc::new(c.offsets), Arc::new(c.shifts)))
    }

    /// The correction, with each line's shift at full Strength kept for the image.
    pub(super) fn correct(&self, p: &Plane, columns: bool, o: scanline::Options, stop: &Stop) -> Result<scanline::Corrected, FilterError> {
        let full = match o.shift {
            true => self.shifts.get_for(p, columns as u64, 4 * p.w.max(p.h) as u64, || Ok(scanline::line_shifts(&p.data, p.w, p.h, columns, stop)?))?,
            false => None,
        };
        Ok(scanline::correct_with(&p.data, p.w, p.h, columns, o, full.as_deref().map(|v| v.as_slice()), stop)?)
    }
}

/// Largest and typical size of a per-line change, and how many lines it moves.
pub(super) fn line_stats(v: &[f32], least: f32) -> (f32, f32, usize) {
    let largest = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let rms = (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt() as f32;
    (largest, rms, v.iter().filter(|x| x.abs() > least).count())
}

/// A number for a table, with more decimals the smaller it is.
pub(super) fn short_number(v: f64) -> String {
    match v.abs() {
        a if a >= 100.0 => format!("{v:.0}"),
        a if a >= 1.0 => format!("{v:.2}"),
        _ => format!("{v:.3}"),
    }
}

/// What scan-line correction shows in the settings bar: each line's shift and brightness change.
pub(super) fn scan_data(offsets: &[f32], shifts: &[f32], columns: bool, o: &scanline::Options, info: &ImageInfo) -> ToolData {
    if !o.brightness && !o.shift {
        return ToolData::default();
    }
    let (scale, unit) = info.nm_per_px().map_or((1.0, "px"), |nm| (nm * 1000.0, "pm"));
    let along = if columns { "Column" } else { "Line" };
    let line = |v: &[f32], g: f64| v.iter().enumerate().map(|(i, x)| [i as f32, (*x as f64 * g) as f32]).collect::<Vec<_>>();
    let (mut charts, mut rows) = (Vec::new(), Vec::new());
    let count = |n: usize, of: usize| format!("{n} of {of}");
    if o.shift {
        charts.push(Chart {
            title: format!("Shift removed from each {}", along.to_lowercase()),
            x_label: along.into(),
            y_label: format!("Shift ({unit})"),
            series: vec![Series { name: "Shift".into(), points: line(shifts, scale) }],
        });
        let (most, rms, n) = line_stats(shifts, 1e-3);
        let size = |x: f32| format!("{} {unit}", short_number(x as f64 * scale));
        rows.push(vec!["Shift".to_string(), size(most), size(rms), count(n, shifts.len())]);
    }
    if o.brightness {
        charts.push(Chart {
            title: format!("Brightness removed from each {}", along.to_lowercase()),
            x_label: along.into(),
            y_label: "Brightness (image units)".into(),
            series: vec![Series { name: "Brightness".into(), points: line(offsets, 1.0) }],
        });
        let (most, rms, n) = line_stats(offsets, 0.0);
        rows.push(vec!["Brightness".to_string(), short_number(most as f64), short_number(rms as f64), count(n, offsets.len())]);
    }
    let columns_row = ["Removed", "Largest", "Typical (RMS)", if columns { "Columns changed" } else { "Lines changed" }].map(String::from).to_vec();
    ToolData { charts, table: Some(Table { columns: columns_row, rows }), ..Default::default() }
}

impl Filter for ScanLines {
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn leaves_by_removed(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn as_box_settings(&self, v: &mut Params) {
        if let Some(show) = v.get_mut(4) {
            *show = Value::Choice(0);
        }
    }
    fn main_settings(&self) -> &'static [usize] {
        &[1, 2, 3]
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Lines")
    }
    /// From the layer's last full-size run, if it matches.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let (columns, o) = Self::options(v);
        if !o.brightness && !o.shift {
            return Ok(scan_data(&[], &[], columns, &o, info));
        }
        let (offsets, shifts) = self.measured(p, columns, o, stop)?;
        Ok(scan_data(&offsets, &shifts, columns, &o, info))
    }
    fn id(&self) -> &'static str {
        "scanlines"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Scan-line correction"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            choice("Fast scan", SCAN_DIR, 0),
            choice("Brightness", OFF_ON, 1),
            // Off by default: on real atomic images it helps on some and harms others.
            choice("Shift", OFF_ON, 0),
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            choice("Show", SCAN_VIEW, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let parts = match (v[1].choice() == 1, v[2].choice() == 1) {
            (true, true) => "brightness + shift",
            (true, false) => "brightness",
            (false, true) => "shift",
            _ => "nothing",
        };
        let tail = if v[4].choice() == 1 { ", showing what was removed" } else { "" };
        format!("{parts}, {:.0} %{tail}", v[3].num() * 100.0)
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Scan-line correction")?;
        let (columns, o) = Self::options(v);
        let c = self.correct(p, columns, o, cx.stop)?;
        // A reduced preview's lines aren't the image's lines.
        if cx.step == 1.0 {
            self.keep(p, columns, &o, &c);
        }
        if v[4].choice() == 1 {
            return Ok(p.data.par_iter().zip(c.image.par_iter()).map(|(a, b)| a - b).collect());
        }
        Ok(c.image)
    }
}

impl Drop for MainsWait {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Mains {
    /// The job for this input and timing, started if needed, with this request counted as
    /// waiting for it.
    pub(super) fn join(&self, p: &Plane, t: mains::Timing, orders: &[u32]) -> (MainsJob, MainsWait) {
        let mut jobs = self.jobs.lock().unwrap();
        let wait = |j: &MainsJob| {
            j.waiting.fetch_add(1, Ordering::SeqCst);
            MainsWait(j.waiting.clone())
        };
        if let Some(i) = jobs.iter().position(|j| j.input.data.same(&p.data) && j.timing == t && j.orders == orders) {
            let j = jobs.remove(i);
            let w = wait(&j);
            jobs.push(j.clone());
            return (j, w);
        }
        // Drop what nobody is waiting for, except the latest few finished results.
        let mut kept = 0;
        for i in (0..jobs.len()).rev() {
            if jobs[i].waiting.load(Ordering::SeqCst) > 0 {
                continue;
            }
            if jobs[i].done.lock().unwrap().is_some() && kept < MAINS_KEPT {
                kept += 1;
                continue;
            }
            jobs.remove(i).cancel.store(true, Ordering::Relaxed);
        }
        let j = MainsJob {
            input: p.clone(),
            timing: t,
            orders: orders.to_vec(),
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(AtomicU32::new(0)),
            done: Arc::new(Mutex::new(None)),
            waiting: Arc::new(AtomicUsize::new(0)),
        };
        let w = wait(&j);
        let r = j.clone();
        // Never on the caller's thread pool. A pool thread waiting inside the measurement can pick
        // up the next request, which would then wait for the measurement beneath it on its own
        // stack, for ever.
        let started = std::thread::Builder::new().name("mains measure".into()).spawn(move || {
            crate::background_priority(1);
            // A crash here would otherwise end the whole program.
            let end = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let stop = Stop::flag(r.cancel.clone());
                let report = |f: f64| r.progress.store((f * 1000.0) as u32, Ordering::Relaxed);
                let measure = || mains::measure(&r.input.data, r.input.w, r.input.h, r.timing, &r.orders, &stop, &report);
                // One pool kept for every measurement: a new one each time made and ended about 30
                // threads for every frame of a video.
                static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
                let pool = POOL.get_or_init(|| {
                    let threads = crate::lanes::threads(crate::lanes::Lane::Picture);
                    rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("mains-{i}")).start_handler(|_| crate::background_priority(1)).build().ok()
                });
                match pool {
                    Some(pool) => pool.install(measure),
                    None => measure(),
                }
            }));
            *r.done.lock().unwrap() = Some(match end {
                Ok(Ok(m)) => MainsEnd::Measured(Arc::new(m)),
                Ok(Err(_)) => MainsEnd::Stopped,
                Err(_) => MainsEnd::Crashed,
            });
        });
        if started.is_err() {
            *j.done.lock().unwrap() = Some(MainsEnd::Crashed);
        }
        jobs.push(j.clone());
        (j, w)
    }

    /// The measurement for this input and timing, starting it if needed.
    pub(super) fn measured(&self, p: &Plane, t: mains::Timing, orders: &[u32], cx: &Cx) -> Result<Arc<mains::Measured>, FilterError> {
        self.wait_for(p, t, orders, cx.stop, &|f| cx.report(f * 0.8))
    }

    /// Wait for the measurement, which runs on its own thread and pool. `report` gets its progress.
    pub(super) fn wait_for(&self, p: &Plane, t: mains::Timing, orders: &[u32], stop: &Stop, report: &dyn Fn(f64)) -> Result<Arc<mains::Measured>, FilterError> {
        let (job, _waiting) = self.join(p, t, orders);
        loop {
            if let Some(end) = job.done.lock().unwrap().clone() {
                return match end {
                    MainsEnd::Measured(m) => Ok(m),
                    MainsEnd::Stopped => Err(FilterError::Cancelled),
                    MainsEnd::Crashed => Err(FilterError::Msg("Measurement failed".into())),
                };
            }
            stop.check()?;
            report(job.progress.load(Ordering::Relaxed) as f64 / 1000.0);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The timing and harmonics these settings ask for.
pub(super) fn mains_request(width: usize, v: &Params) -> Result<(mains::Timing, Vec<u32>), FilterError> {
    let dwell = v[5].num() * 1e-6;
    if dwell <= 0.0 {
        return Err(FilterError::Msg("No dwell time in file".into()));
    }
    let orders: Vec<u32> = (0..3).filter(|k| v[1].choice() >> k & 1 == 1).map(|k| k + 1).collect();
    if orders.is_empty() {
        return Err(FilterError::Msg("No harmonic chosen".into()));
    }
    let mains_hz = if v[0].choice() == 1 { 60.0 } else { 50.0 };
    let sync = v[7].choice() == 1;
    let free = width as f64 * dwell + v[6].num() * 1e-6;
    // With line sync, each line starts on the next mains cycle.
    let line_s = if sync { (free * mains_hz).ceil() / mains_hz } else { free };
    Ok((mains::Timing { dwell_s: dwell, line_s, sync, mains_hz }, orders))
}

/// What mains correction shows in the settings bar: the wobble, its size along the scan, and the harmonics.
pub(super) fn mains_data(m: &mains::Measured, info: &ImageInfo) -> ToolData {
    let (scale, unit) = info.nm_per_px().map_or((1.0, "px"), |nm| (nm * 1000.0, "pm"));
    let len = |px: f64| if unit == "pm" { format!("{:.1} pm", px * scale) } else { format!("{px:.2} px") };
    let mut charts = Vec::new();
    if let Some(c) = m.wobble_curve(WOBBLE_POINTS) {
        let line = |y: &[f32]| c.ms.iter().zip(y).map(|(t, v)| [*t, (*v as f64 * scale) as f32]).collect::<Vec<_>>();
        // Harmonics first, so that each has the same colour on both plots.
        let mut series: Vec<Series> = c.parts.iter().map(|(hz, y)| Series { name: format!("{hz:.0} Hz"), points: line(y) }).collect();
        if c.parts.len() > 1 {
            series.push(Series { name: "Total".into(), points: line(&c.total) });
        }
        let x_label = if m.timing.sync { "Time along a line (ms)" } else { "Time from the middle line (ms)" };
        charts.push(Chart { title: "Measured wobble against time".into(), x_label: x_label.into(), y_label: format!("Sideways shift ({unit})"), series });
    }
    if !m.timing.sync {
        let series: Vec<Series> = m
            .size_along_scan(SCAN_POINTS)
            .into_iter()
            .map(|(hz, q)| Series { name: format!("{hz:.0} Hz"), points: q.into_iter().map(|p| [p[0], (p[1] as f64 * scale) as f32]).collect() })
            .collect();
        if !series.is_empty() {
            charts.push(Chart { title: "Size of the wobble along the scan".into(), x_label: "Line".into(), y_label: format!("Size ({unit})"), series });
        }
    }
    let rows = m
        .harmonics
        .iter()
        .map(|g| {
            vec![
                format!("{:.0} Hz", g.hz),
                if g.usable { "Yes".into() } else { "No".into() },
                len(g.amp_px),
                g.measured_hz.map_or("–".into(), |f| format!("{f:.2} Hz")),
                format!("{:.1} ×", g.score),
                if m.timing.sync { "–".into() } else if g.usable_v { len(g.amp_v_px) } else { "None found".into() },
            ]
        })
        .collect();
    let columns = ["Harmonic", "Corrected", "Sideways size", "Measured at", "Above nearby frequencies", "Vertical size"].map(String::from).to_vec();
    let why: Vec<String> = m.harmonics.iter().filter(|g| !g.usable).map(|g| format!("{:.0} Hz: {}", g.hz, g.why.as_deref().unwrap_or("not measurable"))).collect();
    ToolData { note: (!why.is_empty()).then(|| why.join("\n")), charts, table: Some(Table { columns, rows }), ..Default::default() }
}

pub(super) fn mains_defaults(info: &ImageInfo) -> (f64, f64, usize) {
    let t = &info.timing;
    let dwell = t.dwell_s.unwrap_or(0.0);
    // With a line time on record, take what is left of it after this image's pixels.
    let fly = match t.line_s {
        Some(l) if dwell > 0.0 => (l - info.w as f64 * dwell).max(0.0),
        _ => t.flyback_s.unwrap_or(0.0),
    };
    (dwell * 1e6, fly * 1e6, t.line_sync.unwrap_or(false) as usize)
}

impl Filter for Mains {
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn leaves_by_removed(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn as_box_settings(&self, v: &mut Params) {
        if let Some(show) = v.get_mut(4) {
            *show = Value::Choice(0);
        }
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2]
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Wobble")
    }
    /// Uses the layer's finished measurement. Waits if it is still running.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let (t, orders) = mains_request(p.w, v)?;
        let m = self.wait_for(p, t, &orders, stop, &|_| {})?;
        Ok(mains_data(&m, info))
    }
    fn id(&self) -> &'static str {
        "mains"
    }
    /// What the new image's file recorded of its scan timing wins over anything typed for another
    /// file.
    fn carry(&self, _from: &Params, to: &mut Params, info: &ImageInfo) -> bool {
        let defs = self.params(info);
        if to.len() == defs.len() {
            for i in MAINS_TIMES {
                if defs[i].default.num() > 0.0 {
                    to[i] = defs[i].default.clone();
                }
            }
            if info.timing.line_sync.is_some() {
                to[MAINS_SYNC] = defs[MAINS_SYNC].default.clone();
            }
        }
        false
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Mains noise"
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn full_only(&self, _: &Params) -> bool {
        true
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let (dwell, fly, sync) = mains_defaults(info);
        let typed = |label, max, suffix, default| ParamDef { label, kind: Kind::Typed { min: 0.0, max, suffix }, default: Value::Num(default), show_if: None };
        vec![
            choice("Mains", MAINS_HZ, 0),
            ParamDef { label: "Harmonics", kind: Kind::Flags(&["× 1", "× 2", "× 3"]), default: Value::Choice(0b111), show_if: None },
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            choice("Direction", MAINS_DIR, 0),
            choice("Show", &["Corrected", "What was removed"], 0),
            typed("Dwell time", 10000.0, " µs", dwell),
            typed("Flyback", 100000.0, " µs", fly),
            choice("Line sync", &["Off", "On"], sync),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let hz = if v[0].choice() == 1 { 60 } else { 50 };
        let list: Vec<String> = (0..3).filter(|k| v[1].choice() >> k & 1 == 1).map(|k| format!("{}", hz * (k + 1))).collect();
        let tail = if v[4].choice() == 1 { ", showing what was removed" } else { "" };
        format!("{} Hz, {:.0} %{tail}", list.join(", "), v[2].num() * 100.0)
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let (t, orders) = mains_request(p.w, v)?;
        let m = self.measured(p, t, &orders, cx)?;
        let vertical = v[3].choice() == 1;
        let fixed = mains::resample(&p.data, &m, v[2].num(), vertical, cx.stop)?;
        cx.report(0.9);
        let left = mains::residual(&fixed, &m, cx.stop)?;
        cx.say(mains_note(&m, &left, cx.info, vertical, v[2].num()));
        if v[4].choice() == 1 {
            return Ok(p.data.par_iter().zip(fixed.par_iter()).map(|(a, b)| a - b).collect());
        }
        Ok(fixed)
    }
}

/// What was measured, in words.
pub(super) fn mains_note(m: &mains::Measured, left: &[f64], info: &ImageInfo, vertical: bool, strength: f64) -> String {
    let len = |px: f64| match info.nm_per_px() {
        Some(nm) => format!("{:.1} pm", px * nm * 1000.0),
        None => format!("{px:.2} px"),
    };
    let t = &m.timing;
    let mut out = if t.sync {
        format!("Line sync · {:.2} ms/line", t.line_s * 1e3)
    } else {
        format!("{:.3} ms/line · {:.3} cycles/line", t.line_s * 1e3, t.line_s * t.mains_hz)
    };
    for (g, l) in m.harmonics.iter().zip(left) {
        out += &format!("\n{:.0} Hz: ", g.hz);
        if g.usable {
            out += &len(g.amp_px);
            if let Some(f) = g.measured_hz {
                out += &format!(" at {f:.2} Hz");
            }
            if strength > 0.0 {
                out += &format!(", {} left", len(*l));
            }
        } else {
            out += &format!("off, {}", g.why.as_deref().unwrap_or("not measurable"));
        }
    }
    if !t.sync {
        let found: Vec<String> = m.harmonics.iter().filter(|g| g.usable_v).map(|g| format!("{:.0} Hz {}", g.hz, len(g.amp_v_px))).collect();
        let most = m.harmonics.iter().map(|g| g.amp_v_px).fold(0.0, f64::max);
        out += &if found.is_empty() {
            format!("\nVertical: none (≤ {})", len(most))
        } else if vertical {
            format!("\nVertical: {}", found.join(", "))
        } else {
            format!("\nVertical, off: {}", found.join(", "))
        };
    }
    out
}
