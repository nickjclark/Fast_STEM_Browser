//! Filters > Keep filters when changing image. On by default, for the session, and nothing is
//! written to disk. With it on, moving to another file gives that file the filters of the file
//! you were just using, fitted to it ([`fsb_engine::graph::Recipe::carried`]): every channel whose
//! name it has. Moving to another channel of the same file copies the line of filters onto the
//! new channel. A file with filters of its own keeps them. Slow boxes that arrive with a copy
//! start once the image has stayed on screen for a second, and stop if you move away first.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use fsb_engine::graph::{BoxId, Recipe, What};
use fsb_engine::filters::{ImageInfo, Layer};

/// How long an image has to stay on screen before its layers start. A held key changes image
/// faster than this, so it never starts work that would only be thrown away.
pub const QUIET: Duration = Duration::from_millis(70);

/// How long a video has to stay on screen before its whole run starts. The frame on screen is
/// processed long before this, and flicking past a video never starts a run only to stop it.
pub const VIDEO_QUIET: Duration = Duration::from_millis(500);

/// How long an image has to stay on screen before slow layers that came with it start by themselves.
pub const SLOW_QUIET: Duration = Duration::from_secs(1);


/// An image: its file key and channel.
type ImageId = (u64, usize);

/// What a file was looked at as: None for its images, else the key of the 4D scan or spectrum
/// image its picture is made from.
pub type Seen = Option<String>;

/// A file reached while looking at a scan or spectrum image: it opens on the same one if it has it.
#[derive(Clone, Debug, PartialEq)]
pub struct Opening {
    pub to: ImageId,
    /// The key of the scan or spectrum image left.
    pub key: String,
    /// Whether the file is given a graph carried from where it was left (it has none of its own).
    pub carry: bool,
}

#[derive(Default)]
pub struct Follow {
    /// The menu item.
    pub on: bool,
    /// The image the layers were last on.
    last: Option<(ImageId, ImageInfo)>,
    /// Images whose file has filters, as the window has told it ([`Follow::mark_filters`]).
    filtered: HashSet<ImageId>,
    /// The file whose graph is carried on, for each kind of thing looked at, with how its image was.
    sources: HashMap<Seen, (ImageId, ImageInfo)>,
    /// The scan or spectrum image the file reached opens on, once its own are known.
    opening: Option<Opening>,
    /// How each file's graph looked when it was carried to it. One that has changed since is the
    /// file's own.
    graph_copies: HashMap<u64, u64>,
    /// Lines copied onto a channel of the file on screen, and how each looked then. One that has
    /// changed or run since is the channel's own.
    copies: HashMap<ImageId, u64>,
    /// Boxes switched off on arrival because this image can't run them.
    parked: HashSet<u64>,
    /// Slow boxes that arrived with a copy and haven't been started.
    not_run: HashSet<u64>,
    /// Slow boxes that started by themselves, and their image. They stop when you move away.
    auto: HashMap<u64, ImageId>,
    /// Boxes to stop, because you moved away from the image they started on by themselves.
    leaving: Vec<u64>,
    /// When the image last changed.
    moved: Option<Instant>,
}

impl Follow {
    /// On, as the program starts.
    pub fn new() -> Self {
        Follow { on: true, ..Default::default() }
    }

    /// The image `arrive` was last told of.
    pub fn last_image(&self) -> Option<ImageId> {
        self.last.as_ref().map(|x| x.0)
    }

    /// What `arrive` was last told of that image.
    pub fn last_info(&self) -> Option<&ImageInfo> {
        self.last.as_ref().map(|x| &x.1)
    }

    /// Says whether an image's file has filters, before an arrival that leaves or reaches it.
    pub fn mark_filters(&mut self, image: ImageId, has: bool) {
        if has {
            self.filtered.insert(image);
        } else {
            self.filtered.remove(&image);
        }
    }

    /// The file `image` is left, looked at as `seen`: if it has filters, they are the ones
    /// carried to the next file looked at as the same. Told before `arrive` moves on.
    pub fn left_as(&mut self, image: ImageId, seen: Seen) {
        match self.last_info().cloned().filter(|_| self.filtered.contains(&image)) {
            Some(info) => self.sources.insert(seen, (image, info)),
            None => self.sources.remove(&seen),
        };
    }

    /// The filters arriving at `to` carry, if any: with the option on, those of the last file left
    /// with filters while looked at as `seen`, if it is another file. Its image and how it was.
    pub fn source(&self, seen: &Seen, to: ImageId) -> Option<(ImageId, ImageInfo)> {
        self.sources.get(seen).filter(|(from, _)| self.on && from.0 != to.0 && self.filtered.contains(from)).cloned()
    }

    /// The file reached opens on this scan or spectrum image, once it is known to have it.
    pub fn open_on(&mut self, opening: Opening) {
        self.opening = Some(opening);
    }

    /// What the file reached is waiting to open on.
    pub fn opening(&self) -> Option<&Opening> {
        self.opening.as_ref()
    }

    /// Done with, or no longer wanted.
    pub fn opened(&mut self) {
        self.opening = None;
    }

    /// Whether an arrival keeps the filters `to`'s file has: ones it has made or changed, but not
    /// a copy made on an arrival and left as it was. `recipe` is its file's.
    pub fn keeps_own(&self, to: ImageId, recipe: Option<&Recipe>) -> bool {
        let Some(r) = recipe.filter(|r| r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_)))) else { return false };
        self.graph_copies.get(&to.0) != Some(&r.fingerprint())
    }

    /// Whether the line on a channel of the file on screen is its own: one that was copied onto it
    /// (`print` is how it looks now) and is as it was, with nothing run, is replaced by the next copy.
    pub fn keeps_line(&self, to: ImageId, print: u64, ran: bool) -> bool {
        ran || self.copies.get(&to) != Some(&print)
    }

    /// The boxes that are off only because the file left couldn't run them.
    pub fn parked_boxes(&self) -> HashSet<BoxId> {
        self.parked.iter().map(|id| BoxId(*id)).collect()
    }

    /// A line was copied onto a channel (`to`) of a file whose recipe looked as `before` and now
    /// looks as `after`: how the line looks, and the slow boxes in it, which wait. A file that had
    /// been given filters and left them as they were still has a copy.
    pub fn took_line(&mut self, to: ImageId, line: u64, before: u64, after: u64, slow: &[BoxId]) {
        self.copies.insert(to, line);
        if self.graph_copies.get(&to.0) == Some(&before) {
            self.graph_copies.insert(to.0, after);
        }
        self.not_run.extend(slow.iter().map(|b| b.0));
    }

    /// A file was given a graph carried to it: how it looked, the boxes switched off because it
    /// can't run them, and the slow ones, which wait.
    pub fn took_graph(&mut self, file: u64, print: u64, parked: &[BoxId], slow: &[BoxId]) {
        self.graph_copies.insert(file, print);
        self.parked.extend(parked.iter().map(|b| b.0));
        self.not_run.extend(slow.iter().map(|b| b.0));
    }

    /// Filters were loaded on a file by the user: the boxes switched off because it can't run them.
    /// The filters are the file's own, not a copy that a later arrival may replace.
    pub fn loaded_graph(&mut self, file: u64, parked: &[BoxId]) {
        self.graph_copies.remove(&file);
        self.parked.extend(parked.iter().map(|b| b.0));
    }

    /// The image on screen has changed. Slow boxes that started by themselves on the image left
    /// behind stop, and start again if you come back.
    pub fn arrive(&mut self, to: ImageId, info: &ImageInfo, now: Instant) {
        let last = self.last.replace((to, info.clone()));
        self.moved = Some(now);
        if let Some((from, _)) = last.as_ref().filter(|x| x.0 != to) {
            let gone: Vec<u64> = self.auto.iter().filter(|(_, im)| *im == from).map(|(id, _)| *id).collect();
            for id in gone {
                self.auto.remove(&id);
                self.not_run.insert(id);
                self.leaving.push(id);
            }
        }
    }

    /// The image has only just changed, or a held key is still changing it: its layers wait.
    pub fn passing(&self, now: Instant, key_held: bool) -> bool {
        self.on && (key_held || self.moved.is_some_and(|t| now.duration_since(t) < QUIET))
    }

    /// Slow layers on this image to start now: they came with its copy, haven't finished, and the
    /// image has stayed on screen for `SLOW_QUIET`.
    pub fn slow_due(&mut self, here: ImageId, layers: &[Layer], now: Instant, finished: &dyn Fn(u64) -> bool) -> Vec<u64> {
        if !self.on || self.moved.is_some_and(|t| now.duration_since(t) < SLOW_QUIET) {
            return Vec::new();
        }
        let due: Vec<u64> = layers.iter().filter(|l| l.on && l.filter.slow() && self.not_run.contains(&l.id) && !finished(l.id)).map(|l| l.id).collect();
        for id in &due {
            self.not_run.remove(id);
            self.auto.insert(*id, here);
        }
        due
    }

    /// How long until a slow layer here is due to start, if one is waiting.
    pub fn slow_wait(&self, layers: &[Layer], now: Instant) -> Option<Duration> {
        let waiting = self.on && layers.iter().any(|l| l.on && l.filter.slow() && self.not_run.contains(&l.id));
        waiting.then(|| SLOW_QUIET.saturating_sub(self.moved.map_or(SLOW_QUIET, |t| now.duration_since(t))))
    }

    /// Slow layers to stop now, because you moved away from the image they started on by themselves.
    pub fn take_leaving(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.leaving)
    }

    /// A video has only just come on screen: its whole run waits.
    pub fn video_waits(&self, now: Instant) -> bool {
        self.on && self.moved.is_some_and(|t| now.duration_since(t) < VIDEO_QUIET)
    }

    /// What a layer's row should say instead of its settings, if anything.
    pub fn row_note(&self, id: u64, on: bool, slow: bool, has_run: bool, wanted: bool) -> Option<&'static str> {
        if !on && self.parked.contains(&id) {
            return Some("off: can't run here");
        }
        (slow && !has_run && !wanted && self.not_run.contains(&id)).then_some("waiting")
    }
}

#[cfg(test)]
#[path = "follow_tests.rs"]
mod tests;
