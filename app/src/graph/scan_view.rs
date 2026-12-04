//! What the picture area's 4D pane asks of the panel: the scan it is of, what the engine has sent
//! of it, and the virtual detectors that read it.

use fsb_engine::graph::{BoxId, DataKind, OutRef, Shape, What};
use fsb_engine::filters::Params;

use super::asking::ScanNow;
use super::LayerPanel;
use crate::picture::viewer::Viewer;

/// The scan the 4D pane is of, and the box that reads it for the picture.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScanView {
    pub scan: OutRef,
    pub tool: Option<BoxId>,
}

/// The spectrum image the spectrum pane is of, and the box that reads it for the picture.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpectrumView {
    pub si: OutRef,
    pub tool: Option<BoxId>,
}

impl LayerPanel {
    /// What a box is set to, in a few words: the picture's name.
    pub(crate) fn tool_summary(&self, file: u64, id: BoxId) -> Option<String> {
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        Some(self.box_summary(file, id, &a.shapes()))
    }

    /// Adds the box with this id as the Add menu does.
    #[cfg(feature = "dev")]
    pub(crate) fn add_box_named(&mut self, id: &str) -> bool {
        let Some(def) = self.boxes.defs.iter().find(|d| d.id() == id).cloned() else { return false };
        self.add_box(def)
    }

    /// Adds the box with this id wired from `from`, as a wire let go on empty canvas does.
    #[cfg(feature = "dev")]
    pub(crate) fn add_box_wired(&mut self, id: &str, from: fsb_engine::graph::OutRef) -> bool {
        let Some(def) = self.boxes.defs.iter().find(|d| d.id() == id).cloned() else { return false };
        let Some(src) = self.source.clone() else { return false };
        let Some(input) = super::recipes::takes_in(&def) else { return false };
        let node = fsb_engine::graph::Node::new(What::Box(def.clone()), def.params(&vec![Vec::new(); def.inputs().len()]).into_iter().map(|p| p.default).collect());
        self.add_box_at((src.id.0, src.id.1), node, Some((from, input.kind)))
    }

    /// The boxes the Add menu lets be chosen now, each as "group/name".
    #[cfg(feature = "dev")]
    pub(crate) fn menu_boxes(&self) -> Vec<String> {
        let Some(src) = self.source.clone() else { return Vec::new() };
        let Some(a) = self.asking(&src) else { return Vec::new() };
        self.menu_entries(&a.shapes(), None, true).into_iter().filter(|e| e.1).map(|e| format!("{}/{}", e.0.group(), e.0.name())).collect()
    }
}

impl LayerPanel {
    /// The scan the picture area draws a pane of: the one the picture is of, or the one the box
    /// whose Edit was pressed reads when the picture is of something else.
    pub(crate) fn scan_view(&self) -> Option<ScanView> {
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        match a.viewer() {
            Viewer::FourD { scan, tool } => Some(ScanView { scan, tool }),
            Viewer::Image => {
                let scan = a.view_data().filter(|d| a.kind_of(d) == Some(DataKind::FourD))?;
                Some(ScanView { scan, tool: self.edit.map(BoxId) })
            }
            _ => None,
        }
    }

    /// The spectrum image the picture area draws a pane of: the one the picture is of, or the one
    /// the box whose Edit was pressed reads when the picture is of something else.
    pub(crate) fn spectrum_view(&self) -> Option<SpectrumView> {
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        match a.viewer() {
            Viewer::Spectrum { si, tool } => Some(SpectrumView { si, tool }),
            Viewer::Image => {
                let si = a.view_data().filter(|d| a.kind_of(d) == Some(DataKind::SpectrumImage))?;
                Some(SpectrumView { si, tool: self.edit.map(BoxId) })
            }
            _ => None,
        }
    }

    /// The energy windows of the file's graph that read `si`, with their settings.
    pub(crate) fn windows_of(&self, file: u64, si: &OutRef) -> Vec<(BoxId, Params)> {
        let Some(r) = self.recipes.get(&file) else { return Vec::new() };
        let g = r.graph();
        g.nodes()
            .iter()
            .filter_map(|n| {
                let What::Box(def) = &n.what else { return None };
                if def.image_of() != Some(DataKind::SpectrumImage) {
                    return None;
                }
                let into = g.main_in(n.id)?;
                g.wires_into(into).first().is_some_and(|w| w.from == *si).then(|| (n.id, n.v.clone()))
            })
            .collect()
    }

    /// The energy window the pane draws and drags: the one whose Edit was pressed, else the one
    /// selected, else the one that makes the picture; each if it reads the spectrum image.
    pub(crate) fn window_in_hand(&self, file: u64, view: &SpectrumView) -> Option<(BoxId, Params)> {
        let all = self.windows_of(file, &view.si);
        let wanted = [self.edit, self.solo(), view.tool.map(|t| t.0)];
        wanted.into_iter().flatten().find_map(|id| all.iter().find(|d| d.0 == BoxId(id)).cloned())
    }

    /// What the box in hand has the spectrum pane mark, if it has marks.
    pub(crate) fn marks_in_hand(&self, file: u64) -> fsb_engine::graph::SpectrumMarks {
        let node = self.in_hand().zip(self.recipes.get(&file)).and_then(|(id, r)| r.graph().node(BoxId(id)));
        match node {
            Some(n) => match &n.what {
                What::Box(def) => def.spectrum_marks(&n.v),
                _ => Default::default(),
            },
            None => Default::default(),
        }
    }

    /// What the box said of its last result ("≈ 104–107 eV" for a rough one).
    pub(crate) fn note_of(&self, id: BoxId) -> Option<&String> {
        self.notes.get(&id.0)
    }

    /// What the engine last sent of the scan, for the file on screen.
    pub(crate) fn scan_now(&self) -> Option<&ScanNow> {
        let file = self.source.as_ref()?.id.0;
        self.scan_now.as_ref().filter(|n| n.file == file)
    }

    /// The curves the engine last sent for the picture area's plot, for the file on screen.
    pub(crate) fn plot_now(&self) -> Option<&std::sync::Arc<fsb_engine::graph::Curves>> {
        let file = self.source.as_ref()?.id.0;
        self.plot_now.as_ref().filter(|n| n.0 == file).map(|n| &n.1)
    }

    /// The virtual detectors of the file's graph that read `scan`, with their settings.
    pub(crate) fn detectors_of(&self, file: u64, scan: &OutRef) -> Vec<(BoxId, Params)> {
        let Some(r) = self.recipes.get(&file) else { return Vec::new() };
        let g = r.graph();
        g.nodes()
            .iter()
            .filter_map(|n| {
                let What::Box(def) = &n.what else { return None };
                if def.image_of() != Some(DataKind::FourD) {
                    return None;
                }
                let into = g.main_in(n.id)?;
                g.wires_into(into).first().is_some_and(|w| w.from == *scan).then(|| (n.id, n.v.clone()))
            })
            .collect()
    }

    /// The detector the pane draws and drags: the one whose Edit was pressed, else the one
    /// selected, else the one that makes the picture; each if it reads the scan.
    /// With the scan shown by itself, the live detector.
    pub(crate) fn detector_in_hand(&self, file: u64, view: &ScanView) -> Option<(BoxId, Params)> {
        let all = self.detectors_of(file, &view.scan);
        let wanted = [self.edit, self.solo(), view.tool.map(|t| t.0)];
        let box_in_hand = wanted.into_iter().flatten().find_map(|id| all.iter().find(|d| d.0 == BoxId(id)).cloned());
        box_in_hand.or_else(|| self.view_detector().filter(|d| d.0 == file && view.tool.is_none()).map(|d| (d.1, d.2)))
    }

    /// A virtual detector added to the list, set as the live detector is.
    pub(crate) fn add_live_detector(&mut self) -> bool {
        let Some(def) = self.boxes.defs.iter().find(|d| d.image_of() == Some(DataKind::FourD)).cloned() else { return false };
        self.add_box(def)
    }

    /// The live detector of the scan shown by itself: the file, the box that makes the picture
    /// (in no file's graph) and its settings. None when the picture is of anything else.
    pub(crate) fn view_detector(&self) -> Option<(u64, BoxId, Params)> {
        let src = self.source.as_ref()?;
        let a = self.asking(src)?;
        if !matches!(a.viewer(), Viewer::FourD { tool: None, .. }) {
            return None;
        }
        let out = a.view_out.as_ref()?;
        Some((src.id.0, out.node, a.graph.node(out.node)?.v.clone()))
    }

    /// The convergence semi-angle of the file on screen's scan, typed in: the scan is made afresh
    /// with it, and nothing is read again.
    pub(crate) fn set_convergence(&mut self, mrad: f64) {
        let Some(path) = self.source.as_ref().map(|s| s.path.clone()) else { return };
        self.convergence.insert(path, mrad);
        self.seconds.version += 1;
        self.dirty = true;
    }

    /// The box the settings bar is for when it is one that is not a filter and draws its own bar.
    pub(crate) fn bar_box(&self) -> Option<(u64, BoxId)> {
        let file = self.source.as_ref()?.id.0;
        let id = BoxId(self.in_hand()?);
        let What::Box(def) = &self.recipes.get(&file)?.graph().node(id)?.what else { return None };
        def.bar().then_some((file, id))
    }

    /// The settings of the box with this id, and the id of the box the bar is for, for the checks.
    #[cfg(feature = "dev")]
    pub(crate) fn bar_id(&self) -> Option<BoxId> {
        self.bar_box().map(|b| b.1)
    }

    /// The box the bar is for is a virtual detector, whose bar is the choice of detector.
    pub(crate) fn bar_is_detector(&self, file: u64, id: BoxId) -> bool {
        let Some(r) = self.recipes.get(&file) else { return false };
        matches!(r.graph().node(id).map(|n| &n.what), Some(What::Box(def)) if def.image_of() == Some(DataKind::FourD))
    }

    /// The finished picture on screen, once the engine has made it.
    #[cfg(feature = "dev")]
    pub(crate) fn result_pixels(&self) -> Option<std::sync::Arc<fsb_engine::loader::Loaded>> {
        self.full.clone()
    }

    /// Why the picture is not final, for a check that waits for it.
    #[cfg(feature = "dev")]
    pub(crate) fn why_unsettled(&self) -> String {
        format!("dragging {} waiting_full {} dirty {} pending {} preview {} full {} released {} slow {}", self.dragging_slider, self.waiting_full, self.dirty, self.pending.is_some(), self.preview.is_some(), self.full.is_some(), self.released, self.slow_pending())
    }

    /// What the last request sent to the engine was identified by.
    #[cfg(feature = "dev")]
    pub(crate) fn last_asked(&self) -> u64 {
        self.last_asked
    }

    /// A setting was changed from a pane of the picture area, through `set_box`: the picture is
    /// asked for again. `dragging` while a drag goes on (only quick results are asked for);
    /// `released` when it ends, or the change is a click.
    pub(crate) fn pane_changed(&mut self, dragging: bool, released: bool) {
        self.dirty = true;
        self.dragging_slider |= dragging;
        self.released |= released;
    }

    /// A box's settings as the graph has them now.
    pub(crate) fn box_params(&self, file: u64, id: BoxId) -> Option<Params> {
        if let Some(n) = self.recipes.get(&file).and_then(|r| r.graph().node(id)) {
            return Some(n.v.clone());
        }
        self.view_detector().filter(|d| d.0 == file && d.1 == id).map(|d| d.2)
    }

    /// The file on screen: its key and its path.
    pub(crate) fn file_on_screen(&self) -> Option<(u64, std::path::PathBuf)> {
        self.source.as_ref().map(|s| (s.id.0, s.path.clone()))
    }

    /// The scan's rows and columns of positions, from what the file will give.
    pub(crate) fn scan_dims(&self) -> Option<[usize; 2]> {
        let view = self.scan_view()?;
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        a.shapes().iter().find_map(|s| match &s.2 {
            Shape::FourD { scan, .. } if s.0 == view.scan => Some(*scan),
            _ => None,
        })
    }

    /// The output of a box that makes the picture: its first.
    pub(crate) fn output_of(&self, file: u64, id: BoxId) -> Option<OutRef> {
        let node = self.recipes.get(&file)?.graph().node(id)?;
        let What::Box(def) = &node.what else { return None };
        Some(OutRef { node: id, output: def.outputs(&node.v, &[]).first()?.key.clone() })
    }
}
