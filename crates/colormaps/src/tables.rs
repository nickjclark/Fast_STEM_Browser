// Written by scripts/make_colormaps.py. Don't edit by hand.
// CMasher 1.9.2, matplotlib 3.11.1. Licences: THIRD_PARTY_NOTICES.md.

use crate::{Entry, Family};

pub(crate) static DATA: &[u8] = include_bytes!("tables.bin");

pub(crate) static ENTRIES: [Entry; 52] = [
    Entry { name: "Grey", family: Family::Sequential, group: "Standard", offset: 0, len: 256 },
    Entry { name: "Inferno", family: Family::Sequential, group: "Standard", offset: 768, len: 256 },
    Entry { name: "Viridis", family: Family::Sequential, group: "Standard", offset: 1536, len: 256 },
    Entry { name: "Amber", family: Family::Sequential, group: "Warm", offset: 2304, len: 256 },
    Entry { name: "Amethyst", family: Family::Sequential, group: "Pink and purple", offset: 3072, len: 256 },
    Entry { name: "Apple", family: Family::Sequential, group: "Warm", offset: 3840, len: 256 },
    Entry { name: "Arctic", family: Family::Sequential, group: "Blue", offset: 4608, len: 256 },
    Entry { name: "Bubblegum", family: Family::Sequential, group: "Pink and purple", offset: 5376, len: 256 },
    Entry { name: "Chroma", family: Family::Sequential, group: "Multicolour", offset: 6144, len: 256 },
    Entry { name: "Cosmic", family: Family::Sequential, group: "Blue", offset: 6912, len: 256 },
    Entry { name: "Dusk", family: Family::Sequential, group: "Multicolour", offset: 7680, len: 256 },
    Entry { name: "Eclipse", family: Family::Sequential, group: "Multicolour", offset: 8448, len: 256 },
    Entry { name: "Ember", family: Family::Sequential, group: "Warm", offset: 9216, len: 256 },
    Entry { name: "Emerald", family: Family::Sequential, group: "Green", offset: 9984, len: 256 },
    Entry { name: "Fall", family: Family::Sequential, group: "Warm", offset: 10752, len: 256 },
    Entry { name: "Flamingo", family: Family::Sequential, group: "Warm", offset: 11520, len: 256 },
    Entry { name: "Freeze", family: Family::Sequential, group: "Blue", offset: 12288, len: 256 },
    Entry { name: "Gem", family: Family::Sequential, group: "Multicolour", offset: 13056, len: 256 },
    Entry { name: "Ghostlight", family: Family::Sequential, group: "Multicolour", offset: 13824, len: 256 },
    Entry { name: "Gothic", family: Family::Sequential, group: "Pink and purple", offset: 14592, len: 256 },
    Entry { name: "Horizon", family: Family::Sequential, group: "Blue", offset: 15360, len: 256 },
    Entry { name: "Jungle", family: Family::Sequential, group: "Green", offset: 16128, len: 256 },
    Entry { name: "Lavender", family: Family::Sequential, group: "Multicolour", offset: 16896, len: 256 },
    Entry { name: "Lilac", family: Family::Sequential, group: "Multicolour", offset: 17664, len: 256 },
    Entry { name: "Neon", family: Family::Sequential, group: "Multicolour", offset: 18432, len: 256 },
    Entry { name: "Neutral", family: Family::Sequential, group: "Standard", offset: 19200, len: 256 },
    Entry { name: "Nuclear", family: Family::Sequential, group: "Green", offset: 19968, len: 256 },
    Entry { name: "Ocean", family: Family::Sequential, group: "Blue", offset: 20736, len: 256 },
    Entry { name: "Pepper", family: Family::Sequential, group: "Multicolour", offset: 21504, len: 256 },
    Entry { name: "Rainforest", family: Family::Sequential, group: "Multicolour", offset: 22272, len: 256 },
    Entry { name: "Sapphire", family: Family::Sequential, group: "Blue", offset: 23040, len: 256 },
    Entry { name: "Savanna", family: Family::Sequential, group: "Multicolour", offset: 23808, len: 256 },
    Entry { name: "Sepia", family: Family::Sequential, group: "Warm", offset: 24576, len: 256 },
    Entry { name: "Sunburst", family: Family::Sequential, group: "Warm", offset: 25344, len: 256 },
    Entry { name: "Swamp", family: Family::Sequential, group: "Green", offset: 26112, len: 256 },
    Entry { name: "Torch", family: Family::Sequential, group: "Multicolour", offset: 26880, len: 256 },
    Entry { name: "Toxic", family: Family::Sequential, group: "Green", offset: 27648, len: 256 },
    Entry { name: "Tree", family: Family::Sequential, group: "Green", offset: 28416, len: 256 },
    Entry { name: "Tropical", family: Family::Sequential, group: "Multicolour", offset: 29184, len: 256 },
    Entry { name: "Voltage", family: Family::Sequential, group: "Pink and purple", offset: 29952, len: 256 },
    Entry { name: "Fusion", family: Family::Diverging, group: "Diverging", offset: 30720, len: 511 },
    Entry { name: "Guppy", family: Family::Diverging, group: "Diverging", offset: 32253, len: 511 },
    Entry { name: "Holly", family: Family::Diverging, group: "Diverging", offset: 33786, len: 511 },
    Entry { name: "Iceburn", family: Family::Diverging, group: "Diverging", offset: 35319, len: 511 },
    Entry { name: "Pride", family: Family::Diverging, group: "Diverging", offset: 36852, len: 511 },
    Entry { name: "Prinsenvlag", family: Family::Diverging, group: "Diverging", offset: 38385, len: 511 },
    Entry { name: "Redshift", family: Family::Diverging, group: "Diverging", offset: 39918, len: 511 },
    Entry { name: "Seaweed", family: Family::Diverging, group: "Diverging", offset: 41451, len: 511 },
    Entry { name: "Viola", family: Family::Diverging, group: "Diverging", offset: 42984, len: 511 },
    Entry { name: "Waterlily", family: Family::Diverging, group: "Diverging", offset: 44517, len: 511 },
    Entry { name: "Watermelon", family: Family::Diverging, group: "Diverging", offset: 46050, len: 511 },
    Entry { name: "Wildfire", family: Family::Diverging, group: "Diverging", offset: 47583, len: 511 },
];

pub(crate) static GROUPS: [&str; 7] = ["Standard", "Warm", "Pink and purple", "Blue", "Green", "Multicolour", "Diverging"];

pub(crate) const GREY: u16 = 0;
pub(crate) const INFERNO: u16 = 1;
pub(crate) const VIRIDIS: u16 = 2;
pub(crate) const TORCH: u16 = 35;
pub(crate) const ICEBURN: u16 = 43;
pub(crate) const WATERMELON: u16 = 50;
