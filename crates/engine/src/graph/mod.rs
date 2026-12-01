//! Boxes joined by wires: the data a graph of filters and tools is made of.
//!
//! A box ([`BoxDef`]) has named inputs and outputs. A wire joins an output to an input of the
//! same kind ([`DataKind`]). A [`Graph`] holds boxes and wires and is changed only through its
//! methods; a [`Recipe`] is a graph with what is looked at in it. Every filter is a box through
//! [`FilterBox`], and a list of layers becomes a line of boxes ([`Graph::add_chain`]).

mod data;
mod def;
#[allow(clippy::module_inception)]
mod graph;
#[cfg(test)]
mod tests;

pub use data::{Curves, Data, DataKind, Feed, Image, Part, Rgba, Scan, Shape, Values};
pub use def::{BoxDef, Boxes, FilterBox, Frames, In, InputDef, Job, Made, OutputDef, Pass, Runs, Series, Wired};
pub use graph::{BoxId, End, FileId, FileSpec, Files, Graph, InRef, Node, OutRef, REMOVED, Recipe, Refused, Route, Row, What, Wire};
