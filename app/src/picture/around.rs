//! What the picture is given of the rest of the window each time it draws: read only, built from
//! the window's fields where it is used (`around!`), so that nothing is copied.

use std::sync::Arc;

use fsb_engine::loader::Loaded;

use crate::graph::LayerPanel;

/// The window as the picture reads it.
pub(crate) struct Around<'a> {
    /// The file's graph: its results, the comparison's notes, the colour picture.
    pub layers: &'a LayerPanel,
    /// The image on screen, whole or not yet.
    pub shown: Option<&'a Arc<Loaded>>,
}

/// Builds an [`Around`] from the window's fields, so that the picture's own fields stay free to be
/// changed meanwhile.
macro_rules! around {
    ($s:expr) => {
        $crate::picture::around::Around { layers: &$s.layers, shown: $s.shown.as_ref() }
    };
}
pub(crate) use around;
