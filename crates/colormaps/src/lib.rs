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
mod tests {
    use super::*;

    #[test]
    fn the_positions_of_the_cmasher_maps_never_move() {
        // Adding a map must add it at the end. This list is the order the first table was written in.
        let first: [&str; 52] = [
            "Grey", "Inferno", "Viridis", "Amber", "Amethyst", "Apple", "Arctic", "Bubblegum", "Chroma", "Cosmic", "Dusk", "Eclipse", "Ember",
            "Emerald", "Fall", "Flamingo", "Freeze", "Gem", "Ghostlight", "Gothic", "Horizon", "Jungle", "Lavender", "Lilac", "Neon", "Neutral",
            "Nuclear", "Ocean", "Pepper", "Rainforest", "Sapphire", "Savanna", "Sepia", "Sunburst", "Swamp", "Torch", "Toxic", "Tree", "Tropical",
            "Voltage", "Fusion", "Guppy", "Holly", "Iceburn", "Pride", "Prinsenvlag", "Redshift", "Seaweed", "Viola", "Waterlily", "Watermelon",
            "Wildfire",
        ];
        for (i, name) in first.iter().enumerate() {
            assert_eq!(Colormap::from_index(i as u32).unwrap().name(), *name);
        }
            // Old numbers and names still mean the same maps.
        {
            for (i, name, m) in [(0, "Grey", Colormap::GREY), (1, "Inferno", Colormap::INFERNO), (2, "Viridis", Colormap::VIRIDIS)] {
                assert_eq!(m.index(), i);
                assert_eq!(m.name(), name);
                assert_eq!(Colormap::from_index(i), Some(m));
                assert_eq!(Colormap::from_key(name), Some(m));
            }
            assert_eq!(Colormap::from_index(Colormap::all().count() as u32), None);
    
        }
    }

    #[test]
    fn the_families_are_complete() {
        let count = |f| Colormap::all().filter(|m| m.family() == f).count();
        assert_eq!(count(Family::Sequential), 40);
        assert_eq!(count(Family::Diverging), 12);
        for m in Colormap::all() {
            assert_eq!(m.len(), if m.family() == Family::Sequential { 256 } else { 511 }, "{}", m.name());
        }
        let shown: usize = Colormap::grouped(Family::Sequential).iter().map(|g| g.1.len()).sum();
        assert_eq!(shown, 40);
        assert_eq!(Colormap::TORCH.name(), "Torch");
        assert_eq!(Colormap::ICEBURN.family(), Family::Diverging);
        assert_eq!(Colormap::WATERMELON.name(), "Watermelon");
        assert_eq!(Colormap::WATERMELON.family(), Family::Diverging);
    }

    #[test]
    fn reversed_is_exactly_the_map_backwards() {
        for m in Colormap::all() {
            let mut forward = m.lut().to_vec();
            forward.reverse();
            assert_eq!(m.with_reversed(true).lut(), forward, "{}", m.name());
            assert_eq!(m.with_reversed(true).with_reversed(false), m);
        }
    }

    #[test]
    fn each_map_and_direction_has_its_own_row_and_table() {
        // Pictures coloured by a map are kept under its row, so no two may share one.
        let mut rows = std::collections::HashSet::new();
        for m in Colormap::all() {
            for m in [m, m.with_reversed(true)] {
                assert!(rows.insert(m.gpu_row()), "{}", m.key());
                let t = m.lut();
                assert_eq!(t.len(), m.len());
                assert!(t.iter().enumerate().all(|(i, c)| *c == m.rgb(i)), "{}", m.key());
                // The same table every time, not a new one each frame.
                assert!(std::ptr::eq(t, m.lut()));
            }
        }
        assert_eq!(rows.len() as u32, Colormap::gpu_rows());
    }

    #[test]
    fn keys_come_back_as_the_same_map() {
        for m in Colormap::all() {
            for m in [m, m.with_reversed(true)] {
                assert_eq!(Colormap::from_key(&m.key()), Some(m));
                assert_eq!(Colormap::from_key(&m.key().to_lowercase()), Some(m));
            }
        }
        assert_eq!(Colormap::from_key("not a map"), None);
    }

    #[test]
    fn the_gpu_table_holds_exactly_what_the_map_gives() {
        let t = Colormap::gpu_table();
        assert_eq!(t.len(), (GPU_WIDTH * Colormap::gpu_rows() * 4) as usize);
        for m in Colormap::all() {
            for m in [m, m.with_reversed(true)] {
                let row = &t[(m.gpu_row() * GPU_WIDTH * 4) as usize..][..(GPU_WIDTH * 4) as usize];
                for i in 0..m.len() {
                    let c = m.rgb(i);
                    assert_eq!(&row[i * 4..i * 4 + 4], &[c[0], c[1], c[2], 255], "{} entry {i}", m.key());
                }
            }
        }
    }
}
