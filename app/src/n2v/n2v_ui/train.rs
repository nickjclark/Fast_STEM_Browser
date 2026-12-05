//! Starting and stopping training, and saving and loading trained models.

use super::*;

pub(super) fn save_presets(mine: &[Preset]) -> Option<(String, bool)> {
    let Some(path) = presets_file() else { return Some(("No settings folder for presets".into(), true)) };
    match n2v::write_presets(&path, mine) {
        Ok(()) => None,
        Err(e) => Some((e, true)),
    }
}

impl N2vUi {
    /// Ask the trainer to stop, from a thread: the frames for the run may still be on their way,
    /// and the message waits behind them.
    pub(super) fn stop(&self) {
        if let Some(s) = self.session.clone() {
            std::thread::spawn(move || {
                let _ = s.stop();
            });
        }
    }

    pub(super) fn train(&mut self, a: &Around, from: From) {
        let Some((s, f)) = self.shown(a) else { return };
        let session = match self.session(a.ctx) {
            Ok(x) => x,
            Err(e) => {
                self.problem = Some(e);
                return;
            }
        };
        self.problem = None;
        self.message = None;
        let files = a.ticked.clone();
        if self.train_on == TrainOn::Ticked && !files.is_empty() {
            // The ticked files' own images, whatever is wired into the filter.
            let Some((file, _)) = a.shown_file.clone() else { return };
            self.train_set(file, files, session, from, a);
            return;
        }
        let (w, h) = (s.meta.w, s.meta.h);
        let nm = ImageInfo::of(&s).nm_per_px();
        let list: Vec<usize> = match self.frames {
            _ if s.nframes == 1 => vec![0],
            Frames::This => vec![f],
            Frames::All => (0..s.nframes).collect(),
            Frames::Range => (self.range[0].min(s.nframes - 1)..=self.range[1].min(s.nframes - 1)).collect(),
        };
        let show = list.iter().position(|&i| i == f).unwrap_or(0);
        let shown_frame = list[show];
        let region = (w * h > WHOLE_LIVE).then(|| self.region_sent).flatten();
        let name = s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let of = Of { key: s.key, channel: s.channel, version: s.version, shown: shown_frame, w };
        if self.of.as_ref() != Some(&of) || self.live.len() != w * h {
            self.live = Arc::new(vec![f32::NAN; w * h]);
            self.tex_live = None;
        }
        self.of = Some(of);
        self.live_done = false;
        self.run_frames = list.clone();
        // The frames go from a thread: a long series takes a while to pass to the trainer.
        let settings = self.settings.clone();
        let t = Task::spawn(crate::repaint(a.ctx), move |_| {
            let frames: Vec<Frame> = list.iter().map(|&i| Frame { w, h, nm, data: &s.data[i * w * h..(i + 1) * w * h] }).collect();
            Some(Done::Sent(session.train(&settings, &frames, show, region, from, &name).map(|_| None)))
        });
        self.busy = Some(("Starting…", t, Instant::now()));
    }

    /// Train once on the ticked files together: a few frames of each (`queue::set_frames`). The
    /// live image is of the image shown when it is one of them.
    pub(super) fn train_set(&mut self, s: Arc<Loaded>, files: Vec<PathBuf>, session: Arc<Session>, from: From, a: &Around) {
        let (w, h) = (s.meta.w, s.meta.h);
        let in_set = files.contains(&s.path);
        if in_set {
            let of = Of { key: s.key, channel: s.channel, version: s.version, shown: 0, w };
            if self.of.as_ref() != Some(&of) || self.live.len() != w * h {
                self.live = Arc::new(vec![f32::NAN; w * h]);
                self.tex_live = None;
            }
            self.of = Some(of);
        } else {
            self.forget_live();
        }
        self.live_done = false;
        self.run_frames.clear();
        let settings = self.settings.clone();
        let name = a.channel_name();
        let shown_path = s.path.clone();
        let t = Task::spawn(crate::repaint(a.ctx), move |_| {
            let sent = fsb_engine::n2v::queue::set_frames(&files, &|p| fsb_engine::loader::channel_named(p, name.as_deref()), &settings).and_then(|(set, left_out)| {
                let show = set.iter().position(|f| f.file == shown_path).map_or(0, |i| set[..i].iter().map(|f| f.n).sum());
                let frames: Vec<Frame> = set.iter().flat_map(|f| f.frames()).collect();
                let source = format!("{} files", set.len());
                session.train(&settings, &frames, show, None, from, &source)?;
                Ok((!left_out.is_empty()).then(|| format!("Left out: {}", left_out.iter().map(|(n, e)| format!("{n} ({e})")).collect::<Vec<_>>().join(", "))))
            });
            Some(Done::Sent(sent))
        });
        self.busy = Some(("Reading the ticked files…", t, Instant::now()));
    }

    pub(super) fn save_model(&mut self, a: &Around) {
        let Some(session) = self.session.clone() else { return };
        let stem = a.shown.as_ref().and_then(|s| s.path.file_stem().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "model".into());
        let dir = a.shown.as_ref().and_then(|s| s.path.parent().map(|d| d.to_path_buf()));
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_n2v.safetensors")).add_filter("Noise2Void model", &["safetensors"]);
        if let Some(dir) = dir {
            d = d.set_directory(dir);
        }
        let t = crate::jobs::ask_then(a.ctx, d.save_file(), move |path, _| {
            let path = path?;
            // Written beside it and moved into place, so a full disk or a lost connection never
            // leaves part of a model where a good one was. The dialog asked about replacing.
            let saved = session.save(None).and_then(|b| b.ok_or_else(|| "The trainer sent no model".to_string())).and_then(|b| {
                fsb_save::safe::write_atomic(&path, fsb_save::IfExists::Replace, |w| {
                    w.write_all(&b)?;
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
                Ok((path.clone(), n2v::filter::number_of(&b)))
            });
            Some(Done::Saved(saved))
        });
        self.busy = Some(("Saving the model…", t, Instant::now()));
    }

    pub(super) fn load_model(&mut self, a: &Around) {
        let session = match self.session(a.ctx) {
            Ok(x) => x,
            Err(e) => {
                self.problem = Some(e);
                return;
            }
        };
        let dialog = rfd::AsyncFileDialog::new().add_filter("Noise2Void model", &["safetensors"]).pick_file();
        let shown = self.shown(a);
        let cancel = self.cancel.clone();
        let t = crate::jobs::ask_then(a.ctx, dialog, move |path, cx| {
            let path = path?;
            let got = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display())).and_then(|bytes| session.load(Err(&bytes)).map(|meta| (path.clone(), bytes, meta)));
            // Show what it does to the image on screen straight away.
            let preview = match (&got, shown) {
                (Ok(_), Some((s, f))) => Some(Task::spawn(cx.waker(), move |_| {
                    let (w, h) = (s.meta.w, s.meta.h);
                    let nm = ImageInfo::of(&s).nm_per_px();
                    let frame = Frame { w, h, nm, data: &s.data[f * w * h..(f + 1) * w * h] };
                    let of = Of { key: s.key, channel: s.channel, version: s.version, shown: f, w };
                    Some(Done::Preview(of, session.denoise(&frame, None, None, &|| cancel.load(Ordering::Relaxed))))
                })),
                _ => None,
            };
            Some(Done::Loaded(got, preview))
        });
        self.busy = Some(("Loading the model…", t, Instant::now()));
    }

    pub(super) fn done(&mut self, d: Done, a: &Around) -> Vec<Event> {
        let u = &mut *self;
        match d {
            Done::Loaded(Ok((path, bytes, meta)), _) => {
                n2v::filter::set_file(n2v::filter::number_of(&bytes), path.clone());
                if let Ok(s) = serde_json::from_value::<Settings>(meta["settings"].clone()) {
                    u.settings = s;
                }
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                u.loaded = Some((name, meta));
                u.trained = false;
                u.message = None;
            }
            Done::Loaded(Err(e), _) | Done::Saved(Err(e)) | Done::ForFilter(Err(e)) => u.message = Some((e, true)),
            Done::Saved(Ok((path, number))) => {
                n2v::filter::set_file(number, path.clone());
                u.message = Some((format!("Saved {}", path.display()), false));
            }
            Done::Preview(of, Ok(v)) => {
                u.of = Some(of);
                u.live = Arc::new(v);
                u.live_step = u.loaded.as_ref().and_then(|l| l.1["steps_done"].as_u64()).unwrap_or(0) as u32;
                u.live_done = true;
                u.live_dirty = None;
                u.tex_live = None;
            }
            Done::Preview(_, Err(e)) => u.message = Some((e, true)),
            Done::Sent(Ok(None)) => {}
            Done::Sent(Ok(Some(note))) => u.message = Some((note, false)),
            Done::Sent(Err(e)) => u.problem = Some(e),
            Done::ForFilter(Ok((bytes, meta))) => {
                let name = match &u.loaded {
                    Some((n, _)) if !u.trained => n.clone(),
                    _ => meta["source"].as_str().map(|s| format!("trained on {s}")).unwrap_or_else(|| "model".into()),
                };
                let model = Model::new(name, bytes, meta);
                // As the view showed it: its Average flips and Output.
                let set = [
                    (n2v::filter::FLIPS, fsb_engine::filters::Value::Choice(usize::from(u.settings.average_flips))),
                    (n2v::filter::OUTPUT, fsb_engine::filters::Value::Choice(usize::from(u.settings.output == "deconvolved"))),
                ];
                // The glue puts it there, and says through `added` whether it could.
                return vec![Event::UseModel { on: self.box_here(a).map(|(file, id)| (file, id.0)), filter: Arc::new(Noise2Void::with(model)), set: set.to_vec() }];
            }
        }
        Vec::new()
    }
}
