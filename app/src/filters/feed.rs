//! What is wired into a filter's box, for a view that works on that image (Noise2Void's Train…):
//! its size, pixel size and frames, a name that follows its content, and its frames worked out.

use std::sync::Arc;

use fsb_engine::graph::{self, BoxId, FileId, Files, Graph, OutRef, Shape};
use fsb_engine::filters::ImageInfo;
use fsb_engine::filters::video::process_output;
use fsb_engine::task::Stop;

use super::LayerPanel;

/// What a filter's main input is wired to.
pub(crate) enum Feed {
    /// Nothing is wired in, or what is wired in is not an image.
    Nothing,
    /// The file's own channel on screen.
    Own,
    /// The result of another box.
    Wired(Wired),
}

/// The result of a box, to be worked out frame by frame.
pub(crate) struct Wired {
    graph: Arc<Graph>,
    files: Arc<dyn Files>,
    file: FileId,
    from: OutRef,
    pub info: ImageInfo,
    pub frames: usize,
    /// Follows what the image is made of: the boxes behind it and the file.
    pub name: u64,
}

impl Wired {
    /// One frame, at full size, worked out on this thread; boxes that run on Run are run.
    pub(crate) fn frame(&self, k: usize, stop: &Stop) -> Result<Arc<Vec<f32>>, String> {
        let (got, failed) = process_output(&self.graph, &self.files, Some(&self.file), &self.from, k, None, stop, true, true).map_err(|_| "Cancelled".to_string())?;
        if let Some(f) = failed {
            return Err(format!("{}: {}", f.layer, f.message));
        }
        match got {
            Ok(image) if (image.w, image.h) == (self.info.w, self.info.h) => Ok(image.data.to_arc()),
            Ok(_) => Err("Not the whole image".into()),
            Err(graph::Absent::Failed(m)) => Err(m),
            Err(_) => Err("No image".into()),
        }
    }
}

impl LayerPanel {
    /// What is wired into the main input of the box `id` of the file `file`, when that file is the
    /// one on screen.
    pub(crate) fn feed_of(&self, file: u64, id: BoxId) -> Feed {
        let Some(src) = self.source.as_ref().filter(|s| s.id.0 == file) else { return Feed::Nothing };
        let Some(a) = self.asking(src) else { return Feed::Nothing };
        let Some(from) = a.input_of(id.0) else { return Feed::Nothing };
        if a.is_own(&from) {
            return Feed::Own;
        }
        let shapes = a.shapes();
        let Some((info, frames)) = shapes.iter().find(|s| s.0 == from).and_then(|s| match &s.2 {
            Shape::Image { info, frames, .. } => Some((info.clone(), *frames)),
            _ => None,
        }) else {
            return Feed::Nothing;
        };
        let name = self.engine.name_of(&a.graph, &a.files, Some(&a.file), &from, 0);
        Feed::Wired(Wired { graph: a.graph.clone(), files: a.files.clone(), file: a.file.clone(), from, info, frames: frames.max(1), name })
    }
}
