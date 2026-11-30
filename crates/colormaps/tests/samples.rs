//! The tables against colours worked out separately from the CMasher and matplotlib packages.
//! `samples.txt` is written by `scripts/make_colormaps.py`.

use fsb_colormaps::Colormap;

#[test]
fn the_tables_match_the_packages_at_sample_points() {
    let mut checked = 0;
    let mut maps = std::collections::HashSet::new();
    for line in include_str!("samples.txt").lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let m = Colormap::from_key(f[0]).unwrap_or_else(|| panic!("no map called {}", f[0]));
        let i: usize = f[1].parse().unwrap();
        let want: [u8; 3] = [f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap()];
        assert_eq!(m.rgb(i), want, "{} entry {i}", f[0]);
        maps.insert(m);
        checked += 1;
    }
    assert_eq!(maps.len(), Colormap::all().count());
    assert!(checked >= maps.len() * 7);
}
