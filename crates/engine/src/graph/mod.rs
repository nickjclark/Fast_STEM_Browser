//! Boxes joined by wires: the data a graph of filters and tools is made of.
//!
//! A box ([`BoxDef`]) has named inputs and outputs. A wire joins an output to an input of the
//! same kind ([`DataKind`]). A [`Graph`] holds boxes and wires and is changed only through its
//! methods; a [`Recipe`] is a graph with what is looked at in it. Every filter is a box through
//! [`FilterBox`], and a list of layers becomes a line of boxes ([`Graph::add_chain`]). Files are
//! read through [`Files`]; [`OnDisk`] reads them from disk, with what the caller holds handed over.

mod ask;
#[cfg(test)]
mod bg_tests;
mod boxes;
mod carry;
mod data;
mod def;
mod disk;
mod eval;
#[cfg(test)]
mod eval_tests;
#[cfg(test)]
mod files_tests;
#[allow(clippy::module_inception)]
mod filters_file;
mod graph;
mod json;
mod list;
mod read;
mod saving;
#[cfg(test)]
mod tests;

pub use ask::{Absent, Asked, BoxState, OnScreen, Picture, Reading, Request, Results, RunStatus, Shown, SmallRequest, Stats};
pub use boxes::{Compare, FramesBox, Maths, Mix, Overlay, Save};
pub use carry::{Carried, carried_params};
pub use data::{Coloured, Curves, Data, DataKind, Feed, Image, Part, Rgba, Scan, Shape, Values};
pub use crate::filters::graph_box::FilterBox;
pub use def::{BoxDef, Boxes, Frames, In, InputDef, Job, Made, OutputDef, Pass, Runs, SaveAs, Series, Slot, SpectrumMarks, Wired};
pub use disk::{OnDisk, keys_for};
pub use read::Read;
pub use eval::{CRASHED, DEFAULT_BUDGET, Engine, Kept, Now, Worked, content_of, output_content, work_out};
pub use filters_file::{FORMAT, FileKind, Load, MadeOn, MadeOnOutput};
pub use json::{Hooks, OldList, recipe_value, value_from, value_json, value_of_kind, value_of_recipe};
pub use graph::{Added, BoxId, Clip, End, FileId, FileSpec, Files, Graph, InRef, Node, OutRef, REMOVED, Recipe, Refused, Route, Row, What, Wire, channel_keys};
