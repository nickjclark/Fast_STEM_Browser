//! What a filter hands its optional window: charts, a table, small images and an FFT mask. A
//! filter fills in the parts it has, through [`super::Filter::tool_data`].

use std::sync::Arc;

use crate::ResultId;

#[derive(Clone, Default)]
pub struct ToolData {
    /// A sentence for the user, such as why there is nothing to show yet.
    pub note: Option<String>,
    pub tiles: Vec<TileGroup>,
    pub charts: Vec<Chart>,
    pub table: Option<Table>,
    pub fft_mask: Option<FftMask>,
    /// Points to mark on the layer's input, such as the atom columns Patch-PCA found.
    pub marks: Option<Marks>,
    /// How much of each component each patch has, for the component maps.
    pub maps: Option<ComponentMaps>,
    /// Values Auto chose for these settings, as (setting index, value), worked out without
    /// waiting for a slow layer's run.
    pub values: Vec<(usize, f64)>,
}

/// Points on an image, in pixels: x along a row, y down, a pixel's centre at its index plus 0.5.
#[derive(Clone, Debug, PartialEq)]
pub struct Marks {
    /// A new number whenever the points are found again: pictures of them are kept under it.
    pub id: ResultId,
    pub points: Arc<Vec<[f32; 2]>>,
    /// Radius to draw each one at, in image pixels.
    pub radius: f32,
    /// The side of a square to draw round the mark under the pointer, in image pixels: what one
    /// Patch-PCA patch covers.
    pub square: Option<f32>,
    /// The patch is round: a circle of that diameter is drawn instead of the square.
    pub round: bool,
    /// What they are and how they were found, in a sentence.
    pub text: String,
}

/// Where each patch sits and how much of each component it has.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentMaps {
    /// A new number whenever the maps are made again: pictures of them are kept under it.
    pub id: ResultId,
    /// Patch centres, as in [`Marks`]. The first `n_peaks` are peaks, the rest fill gaps.
    pub centres: Arc<Vec<[f32; 2]>>,
    pub n_peaks: usize,
    /// One value per centre, for each component in turn from the first.
    pub weights: Vec<Vec<f32>>,
    /// Patch width in image pixels.
    pub patch: usize,
    /// A radius for each patch's dot that keeps neighbours apart, in image pixels.
    pub dot: f32,
    /// Each component's share of the variance.
    pub share: Vec<f64>,
}

impl ToolData {
    /// Nothing to show, and why.
    pub fn with_note(text: impl Into<String>) -> Self {
        ToolData { note: Some(text.into()), ..Default::default() }
    }
}

/// One named line on a chart.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    pub name: String,
    /// (x, y), in order of x.
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<Series>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// A small image.
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub label: String,
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
    /// Black and white levels. `None` centres the grey scale on zero, for values with a sign.
    pub range: Option<[f32; 2]>,
    /// Clicking it keeps this many components.
    pub keep: Option<usize>,
    /// The component it shows is left out of the result.
    pub left_out: bool,
    /// Its own colours, RGBA, in place of grey from `data` and `range`.
    pub rgba: Option<Vec<u8>>,
}

/// Small images under one heading, in rows of `columns`.
#[derive(Clone, Debug, PartialEq)]
pub struct TileGroup {
    pub title: String,
    pub columns: usize,
    pub tiles: Vec<Tile>,
}

/// A filter's gain over the 2D FFT. It depends only on the distance from the centre.
#[derive(Clone)]
pub struct FftMask {
    /// Gain at a spatial frequency in cycles per pixel.
    pub gain: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    /// Cut-off frequencies to mark, in cycles per pixel.
    pub rings: Vec<f64>,
}
