//! `--save-to` (dev build): save once through the real path when the image is ready, then quit.
//! Kept here because it reads the save's own state; the test waits in `App::dev`.

use super::*;

pub(crate) struct SaveTest {
    pub(crate) path: PathBuf,
    pub(crate) kind: Kind,
    pub(crate) what: What,
    pub(crate) all_channels: bool,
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

    /// How long the test has waited for the image.
    pub(crate) fn waited(&self) -> Duration {
        self.t.elapsed()
    }
}
