//! Boxes joined by wires: the data a graph of filters and tools is made of.
//!
//! A box ([`BoxDef`]) has named inputs and outputs. A wire joins an output to an input of the
//! same kind ([`DataKind`]). Every filter is a box through [`FilterBox`].

mod data;
mod def;

pub use data::{Curves, Data, DataKind, Feed, Image, Part, Rgba, Scan, Shape, Values};
pub use def::{BoxDef, Boxes, FilterBox, Frames, In, InputDef, Job, Made, OutputDef, Pass, Runs, Series, Wired};
