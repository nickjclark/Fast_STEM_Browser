//! Which view the picture area is in, from what the output shown is: an image, a 4D scan's
//! picture, a spectrum image's picture, or a plot. The line that leads to the output is followed
//! back to the 4D scan or the spectrum image it was made from, if there is one; the box that
//! reads it is the view's tool.

use fsb_engine::graph::{BoxId, DataKind, Graph, OutRef, OutputDef, Shape};

/// What the picture area shows the output on screen as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Viewer {
    /// An image, or a picture made of images: no view of its own.
    Image,
    /// The picture of a 4D scan: the scan the line leads back to, and the box on the line that
    /// reads it (the first after it that does not make another scan; none when the scan itself is
    /// shown).
    FourD { scan: OutRef, tool: Option<BoxId> },
    /// The picture of a spectrum image, in the same way.
    Spectrum { si: OutRef, tool: Option<BoxId> },
    /// A spectrum, drawn as a plot.
    Plot,
}

impl Viewer {
    /// The view for `shown`, from `shapes` ([`Graph::shapes`]).
    pub(crate) fn of(shown: &OutRef, graph: &Graph, shapes: &[(OutRef, OutputDef, Shape)]) -> Viewer {
        let kind = |o: &OutRef| shapes.iter().find(|s| s.0 == *o).map(|s| s.1.kind);
        match kind(shown) {
            Some(DataKind::Spectrum) => return Viewer::Plot,
            Some(DataKind::FourD) => return Viewer::FourD { scan: shown.clone(), tool: None },
            Some(DataKind::SpectrumImage) => return Viewer::Spectrum { si: shown.clone(), tool: None },
            _ => {}
        }
        if let Some(scan) = graph.nearest(shown, DataKind::FourD, shapes) {
            let tool = tool_after(graph, shown, &scan, DataKind::FourD, &kind);
            return Viewer::FourD { scan, tool };
        }
        if let Some(si) = graph.nearest(shown, DataKind::SpectrumImage, shapes) {
            let tool = tool_after(graph, shown, &si, DataKind::SpectrumImage, &kind);
            return Viewer::Spectrum { si, tool };
        }
        Viewer::Image
    }

    /// The scan or spectrum image the view is of, if it is of one.
    pub(crate) fn data(&self) -> Option<&OutRef> {
        match self {
            Viewer::FourD { scan: o, .. } | Viewer::Spectrum { si: o, .. } => Some(o),
            _ => None,
        }
    }

    /// The box that reads the scan or spectrum image, if one does: what the view's own tools act on.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tool(&self) -> Option<BoxId> {
        match self {
            Viewer::FourD { tool, .. } | Viewer::Spectrum { tool, .. } => *tool,
            _ => None,
        }
    }
}

/// The first box on the line to `shown` after `data` whose output is not of `kind` again.
fn tool_after(graph: &Graph, shown: &OutRef, data: &OutRef, kind: DataKind, kind_of: &dyn Fn(&OutRef) -> Option<DataKind>) -> Option<BoxId> {
    let route = graph.route(shown);
    let after = if route.start.as_ref() == Some(data) { 0 } else { route.rows.iter().position(|r| r.node == data.node && r.leaves_by == data.output).map_or(0, |k| k + 1) };
    route.rows.iter().skip(after).find(|r| kind_of(&OutRef { node: r.node, output: r.leaves_by.clone() }) != Some(kind)).map(|r| r.node)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use fsb_engine::graph::{BoxDef, Boxes, FileId, FileSpec, Files, InRef, Node, OnDisk, OutputDef, Shape, What};

    use super::*;

    const SCAN: &str = "4D scan";
    const SI: &str = "EELS low-loss";

    /// A file with an image, a scan and a spectrum image, as the window tells the engine.
    fn rig() -> (Graph, BoxId, OnDisk, FileId) {
        let (g, file) = Graph::of_file(FileSpec::Follow);
        let id = FileId { key: 1, path: "x.emd".into(), version: 0 };
        let mut disk = OnDisk::new();
        let info = fsb_engine::filters::ImageInfo { w: 8, h: 8, ..Default::default() };
        disk.tell_like(&id, &["HAADF".to_string()], &info, 1);
        let extra = |key: &str, kind| (OutputDef { key: key.into(), name: key.into(), kind }, Shape::Unknown(kind));
        disk.tell_also(&id, &[extra(SCAN, DataKind::FourD), extra(SI, DataKind::SpectrumImage)]);
        (g, file, disk, id)
    }

    fn def(boxes: &Boxes, pick: impl Fn(&Arc<dyn BoxDef>) -> bool) -> Arc<dyn BoxDef> {
        boxes.defs.iter().find(|d| pick(d)).cloned().unwrap()
    }

    /// Adds a box of `def` reading `from` by the input its line follows, and gives its first output.
    fn add(g: &mut Graph, def: &Arc<dyn BoxDef>, from: &OutRef) -> OutRef {
        let node = Node::new(What::Box(def.clone()), def.params(&vec![Vec::new(); def.inputs().len()]).into_iter().map(|d| d.default).collect());
        let id = node.id;
        let inputs = def.inputs();
        let input = &inputs[def.follows().unwrap_or(0)];
        g.add(node);
        g.connect(from.clone(), input.kind, InRef { node: id, input: input.key }).unwrap();
        OutRef { node: id, output: def.outputs(&g.node(id).unwrap().v, &[]).first().unwrap().key.clone() }
    }

    fn view(g: &Graph, disk: &OnDisk, id: &FileId, shown: &OutRef) -> Viewer {
        Viewer::of(shown, g, &g.shapes(disk, Some(id)))
    }

    #[test]
    fn a_line_from_a_scan_is_the_4d_view_with_the_box_that_reads_the_scan_as_its_tool() {
        let (mut g, file, disk, id) = rig();
        let boxes = Boxes::builtin();
        let detector = def(&boxes, |d| d.first_row_of() == Some(DataKind::FourD));
        let blur = def(&boxes, |d| d.as_filter().is_some_and(|f| f.id() == "gaussian"));
        let scan = OutRef::new(file, SCAN);
        let image = add(&mut g, &detector, &scan);
        let blurred = add(&mut g, &blur, &image);
        assert_eq!(view(&g, &disk, &id, &blurred), Viewer::FourD { scan: scan.clone(), tool: Some(image.node) });
        assert_eq!(view(&g, &disk, &id, &image), Viewer::FourD { scan: scan.clone(), tool: Some(image.node) });
        // The scan itself has no tool.
        assert_eq!(view(&g, &disk, &id, &scan), Viewer::FourD { scan: scan.clone(), tool: None });
        assert_eq!(view(&g, &disk, &id, &scan).data(), Some(&scan));
        // The file's own image is an image.
        assert_eq!(view(&g, &disk, &id, &OutRef::new(file, "HAADF")), Viewer::Image);
    }

    #[test]
    fn a_line_from_a_spectrum_image_is_the_spectrum_view_and_a_sum_spectrum_is_a_plot() {
        let (mut g, file, disk, id) = rig();
        let boxes = Boxes::builtin();
        let window = def(&boxes, |d| d.first_row_of() == Some(DataKind::SpectrumImage));
        let sum = def(&boxes, |d| d.outputs(&d.params(&vec![Vec::new(); d.inputs().len()]).into_iter().map(|p| p.default).collect::<Vec<_>>(), &[]).first().is_some_and(|o| o.kind == DataKind::Spectrum));
        let si = OutRef::new(file, SI);
        let image = add(&mut g, &window, &si);
        assert_eq!(view(&g, &disk, &id, &image), Viewer::Spectrum { si: si.clone(), tool: Some(image.node) });
        assert_eq!(view(&g, &disk, &id, &si), Viewer::Spectrum { si: si.clone(), tool: None });
        let spectrum = add(&mut g, &sum, &si);
        assert_eq!(view(&g, &disk, &id, &spectrum), Viewer::Plot);
    }

    #[test]
    fn what_a_mix_makes_is_an_image_even_when_its_inputs_came_from_a_scan() {
        let (mut g, file, disk, id) = rig();
        let boxes = Boxes::builtin();
        let detector = def(&boxes, |d| d.first_row_of() == Some(DataKind::FourD));
        let mix = def(&boxes, |d| d.id() == "mix");
        let image = add(&mut g, &detector, &OutRef::new(file, SCAN));
        let mixed = add(&mut g, &mix, &image);
        assert_eq!(view(&g, &disk, &id, &mixed), Viewer::Image);
        assert_eq!(view(&g, &disk, &id, &image).tool(), Some(image.node));
    }

    #[test]
    fn a_file_box_told_its_extra_outputs_lists_them_after_its_images() {
        let (g, file, disk, id) = rig();
        let keys: Vec<String> = disk.outputs(&id).into_iter().map(|o| o.0.key).collect();
        assert_eq!(keys, ["HAADF", SCAN, SI]);
        let shapes = g.shapes(&disk, Some(&id));
        assert_eq!(shapes.iter().filter(|s| s.0.node == file).count(), 3);
    }
}
