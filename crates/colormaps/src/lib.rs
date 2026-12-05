//! Every colour map in the program: the window, the GPU table, PNG files and the clipboard all read
//! them from here. How a value picks its colour from a map is here too, in `look.rs`.
//!
//! The colours are in `tables.bin`, written by `scripts/make_colormaps.py` from CMasher and
//! matplotlib. Their licences are in `THIRD_PARTY_NOTICES.md` at the top of the project.

mod look;
mod tables;

pub use look::{Look, Mode};

use tables::{DATA, ENTRIES, GROUPS};

/// What a map is for. Sequential maps have 256 entries. Diverging maps have 511, so that zero falls
/// exactly on the middle one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Sequential,
    Diverging,
}

pub(crate) struct Entry {
    name: &'static str,
    family: Family,
    group: &'static str,
    offset: u32,
    len: u16,
}

/// A colour map, forwards or reversed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Colormap {
    index: u16,
    reversed: bool,
}

/// Width of the GPU's colour-map texture: room for the longest map.
pub const GPU_WIDTH: u32 = 512;

impl Colormap {
    pub const GREY: Colormap = Colormap { index: tables::GREY, reversed: false };
    pub const INFERNO: Colormap = Colormap { index: tables::INFERNO, reversed: false };
    pub const VIRIDIS: Colormap = Colormap { index: tables::VIRIDIS, reversed: false };
    /// The default for images and FFTs.
    pub const TORCH: Colormap = Colormap { index: tables::TORCH, reversed: false };
    /// The default for residuals.
    pub const ICEBURN: Colormap = Colormap { index: tables::ICEBURN, reversed: false };
    /// Strain (GPA) rotation.
    pub const WATERMELON: Colormap = Colormap { index: tables::WATERMELON, reversed: false };

    /// Every map, forwards, in the order of their saved numbers.
    pub fn all() -> impl Iterator<Item = Colormap> {
        (0..ENTRIES.len() as u16).map(|index| Colormap { index, reversed: false })
    }

    /// The maps of a family in their groups, in the order the picker shows them.
    pub fn grouped(family: Family) -> Vec<(&'static str, Vec<Colormap>)> {
        GROUPS
            .iter()
            .map(|&g| (g, Colormap::all().filter(|m| m.family() == family && m.group() == g).collect::<Vec<_>>()))
            .filter(|(_, maps)| !maps.is_empty())
            .collect()
    }

    /// The map's permanent number. Reversing doesn't change it.
    pub fn index(self) -> u32 {
        self.index as u32
    }

    pub fn from_index(index: u32) -> Option<Colormap> {
        ((index as usize) < ENTRIES.len()).then_some(Colormap { index: index as u16, reversed: false })
    }

    fn entry(self) -> &'static Entry {
        &ENTRIES[self.index as usize]
    }

    pub fn name(self) -> &'static str {
        self.entry().name
    }

    pub fn family(self) -> Family {
        self.entry().family
    }

    pub fn group(self) -> &'static str {
        self.entry().group
    }

    pub fn is_reversed(self) -> bool {
        self.reversed
    }

    /// The same map, forwards or reversed.
    pub fn with_reversed(self, reversed: bool) -> Colormap {
        Colormap { reversed, ..self }
    }

    /// The name used in settings and on the command line, such as `Torch` or `Torch_r`.
    pub fn key(self) -> String {
        if self.reversed { format!("{}_r", self.name()) } else { self.name().to_string() }
    }

    /// The map with this key, in any mix of capitals.
    pub fn from_key(key: &str) -> Option<Colormap> {
        let lower = key.trim().to_ascii_lowercase();
        let (name, reversed) = match lower.strip_suffix("_r") {
            Some(n) => (n, true),
            None => (lower.as_str(), false),
        };
        Colormap::all().find(|m| m.name().eq_ignore_ascii_case(name)).map(|m| m.with_reversed(reversed))
    }

    /// Number of entries: 256, or 511 for a diverging map.
    pub fn len(self) -> usize {
        self.entry().len as usize
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Entry `i` of the map as shown, so entry 0 of a reversed map is the last colour of the forward one.
    pub fn rgb(self, i: usize) -> [u8; 3] {
        let e = self.entry();
        let k = if self.reversed { e.len as usize - 1 - i } else { i };
        let at = e.offset as usize + k * 3;
        [DATA[at], DATA[at + 1], DATA[at + 2]]
    }

    /// The whole map, as shown. Every map's table is made once, the first time one is asked for,
    /// and kept: the same map always gives the same table.
    pub fn lut(self) -> &'static [[u8; 3]] {
        static TABLES: std::sync::OnceLock<Vec<Vec<[u8; 3]>>> = std::sync::OnceLock::new();
        let all = TABLES.get_or_init(|| {
            Colormap::all().flat_map(|m| [m, m.with_reversed(true)]).map(|m| (0..m.len()).map(|i| m.rgb(i)).collect()).collect()
        });
        &all[self.gpu_row() as usize]
    }

    /// This map's row in `gpu_table`.
    pub fn gpu_row(self) -> u32 {
        self.index as u32 * 2 + self.reversed as u32
    }

    /// Rows in `gpu_table`: each map forwards, then reversed.
    pub fn gpu_rows() -> u32 {
        ENTRIES.len() as u32 * 2
    }

    /// The RGBA texture for the GPU, `GPU_WIDTH` wide and `gpu_rows` high.
    pub fn gpu_table() -> Vec<u8> {
        let mut out = Vec::with_capacity((GPU_WIDTH * Colormap::gpu_rows() * 4) as usize);
        for m in Colormap::all() {
            for m in [m, m.with_reversed(true)] {
                for i in 0..m.len() {
                    let c = m.rgb(i);
                    out.extend_from_slice(&[c[0], c[1], c[2], 255]);
                }
                out.resize(out.len() + (GPU_WIDTH as usize - m.len()) * 4, 0);
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
