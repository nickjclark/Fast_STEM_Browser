//! Saving and exporting: images, panes, figures, videos, File › Batch and tables as CSV.

pub(crate) mod batch;
pub(crate) mod csv_out;
pub(crate) mod figure;
pub(crate) mod glue;
pub(crate) mod pane_export;
pub(crate) mod save_ui;
pub(crate) mod video_out;

/// The out panel: one struct for each thing the File menu saves.
#[derive(Default)]
pub(crate) struct Out {
    pub(crate) save: save_ui::SavePanel,
    pub(crate) batch: batch::Batch,
    pub(crate) figure: figure::Figure,
    pub(crate) video: video_out::VideoOut,
    pub(crate) csv: csv_out::Csv,
}
