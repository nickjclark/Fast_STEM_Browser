//! `--save-to` (dev build): save once through the real path when the image is ready, then quit.
//! Kept here because it reads the save's own state; the test waits in `App::dev`.

use super::*;

pub(crate) struct SaveTest {
    path: PathBuf,
    kind: Kind,
    what: What,
    all_channels: bool,
    t: Instant,
}

impl SaveTest {
    pub(crate) fn new(args: &crate::dev::args::DevArgs) -> Option<SaveTest> {
        args.save_to.as_ref().map(|p| {
            let e = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let kind = match e.as_str() {
                "tif" | "tiff" => Kind::Tiff,
                "png" => Kind::Png,
                _ => Kind::Hspy,
            };
            let what = if args.save_original { What::Original } else { What::Processed };
            SaveTest { path: p.clone(), kind, what, all_channels: args.save_all, t: Instant::now() }
        })
    }
}

impl App {
    /// Once a frame, while the test waits: save once the image is ready, or after 40 s anyway.
    pub(crate) fn save_test_step(&mut self, ctx: &egui::Context) {
        if self.dev.save.is_some() && self.save.task.is_none() {
            let colour_ready = !self.layers.colour_picture() || self.layers.colour.finished().is_some();
            let ready = self.shown_for_save().is_some() && self.layers.settled(&self.pic.cmp) && colour_ready;
            let late = self.dev.save.as_ref().is_some_and(|t| t.t.elapsed() > Duration::from_secs(40));
            if ready || late {
                let t = self.dev.save.take().unwrap();
                self.save.quit_after = true;
                if let Some(pic) = self.layers.colour.finished().filter(|_| self.layers.colour_picture()).cloned() {
                    self.start_colour(pic, t.kind, t.path, IfExists::Refuse);
                } else if let Some(c) = self.capture() {
                    self.begin_at(&c, t.kind, t.what, t.all_channels, TiffType::Own, true, false, t.path, IfExists::Refuse);
                }
                if self.save.task.is_none() {
                    eprintln!("save test: nothing to save");
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            } else {
                ctx.request_repaint_after(Duration::from_millis(30));
            }
        }
    }
}
