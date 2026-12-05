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
