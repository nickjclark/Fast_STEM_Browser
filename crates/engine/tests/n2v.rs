//! Noise2Void's saved presets: what is written reads back the same.

use std::path::Path;

use fsb_engine::n2v::{Preset, Settings, read_presets, write_presets};

#[test]
fn user_presets_save_and_load() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("n2v_presets");
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("n2v_presets.json");
    assert!(read_presets(&path).unwrap().is_empty());
    let mine = vec![Preset { name: "Mine".into(), settings: Settings { steps: 300, ..Default::default() } }];
    write_presets(&path, &mine).unwrap();
    assert_eq!(read_presets(&path).unwrap(), mine);
    let _ = std::fs::remove_dir_all(&dir);
}
