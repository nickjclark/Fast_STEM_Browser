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

}

/// The first box on the line to `shown` after `data` whose output is not of `kind` again.
fn tool_after(graph: &Graph, shown: &OutRef, data: &OutRef, kind: DataKind, kind_of: &dyn Fn(&OutRef) -> Option<DataKind>) -> Option<BoxId> {
    let route = graph.route(shown);
    let after = if route.start.as_ref() == Some(data) { 0 } else { route.rows.iter().position(|r| r.node == data.node && r.leaves_by == data.output).map_or(0, |k| k + 1) };
    route.rows.iter().skip(after).find(|r| kind_of(&OutRef { node: r.node, output: r.leaves_by.clone() }) != Some(kind)).map(|r| r.node)
}

