use super::*;

#[test]
fn the_ninth_filters_file_pushes_out_the_first_and_a_file_that_has_gone_leaves() {
    let dir = std::env::temp_dir().join(format!("fsb_recent_filters_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<PathBuf> = (0..9).map(|i| dir.join(format!("f{i}.json"))).collect();
    for f in &files {
        std::fs::write(f, "{}").unwrap();
    }
    let mut list = vec![];
    for f in &files {
        add_recent_filters(&mut list, f);
    }
    assert_eq!(list.len(), MAX_RECENT_FILTERS);
    assert_eq!(list[0], files[8]);
    assert!(!list.contains(&files[0]));
    // One loaded again is the newest, once.
    add_recent_filters(&mut list, &files[3]);
    assert_eq!(list[0], files[3]);
    assert_eq!(list.iter().filter(|p| **p == files[3]).count(), 1);
    // A file that has gone leaves at the next one saved.
    std::fs::remove_file(&files[5]).unwrap();
    add_recent_filters(&mut list, &files[1]);
    assert!(!list.contains(&files[5]));
    assert_eq!(list.len(), MAX_RECENT_FILTERS - 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_folder_keeps_one_look_and_the_oldest_go_first() {
    let mut looks = vec![];
    for i in 0..MAX_LOOKS + 5 {
        keep_look(&mut looks, Path::new(&format!("/f{i}")), json!(i));
    }
    assert_eq!(looks.len(), MAX_LOOKS);
    assert_eq!(looks[0].0, PathBuf::from("/f5"));
    keep_look(&mut looks, Path::new("/f5"), json!("again"));
    assert_eq!(looks.len(), MAX_LOOKS);
    assert_eq!(looks.last().unwrap(), &(PathBuf::from("/f5"), json!("again")));
}

#[test]
fn the_settings_folder_follows_the_operating_system() {
    let env = |pairs: &'static [(&'static str, &'static str)]| move |n: &str| pairs.iter().find(|p| p.0 == n).map(|p| PathBuf::from(p.1));
    let all: &[(&str, &str)] = &[("LOCALAPPDATA", "/lad"), ("HOME", "/home/a"), ("XDG_CONFIG_HOME", "/xdg")];
    assert_eq!(settings_base("windows", env(all)), Some(PathBuf::from("/lad")));
    assert_eq!(settings_base("macos", env(all)), Some(PathBuf::from("/home/a").join("Library/Application Support")));
    assert_eq!(settings_base("linux", env(all)), Some(PathBuf::from("/xdg")));
    // A relative path would put settings wherever the program was started from.
    assert_eq!(settings_base("linux", env(&[("HOME", "/home/a"), ("XDG_CONFIG_HOME", "relative")])), Some(PathBuf::from("/home/a").join(".config")));
    assert_eq!(settings_base("linux", env(&[("XDG_CONFIG_HOME", "relative")])), None);
}

#[test]
fn moving_takes_the_files_along_and_moving_back_forgets_the_choice() {
    let root = std::env::temp_dir().join(format!("stem_prefs_move_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let usual = root.join("usual").join(crate::identity::folder_name(std::env::consts::OS));
    let usual_thumbs = usual.join("thumbs");
    let chosen = root.join("chosen");
    fs::create_dir_all(&usual_thumbs).unwrap();
    fs::create_dir_all(&chosen).unwrap();
    fs::write(usual.join("settings.json"), "{}").unwrap();
    fs::write(usual_thumbs.join(MARKER), "").unwrap();
    let thumb = "0123456789abcdef.thumb";
    fs::write(usual_thumbs.join(thumb), "x").unwrap();
    let cache = Cache::in_memory(64);
    let mut dir = usual_thumbs.clone();

    move_store(&cache, &mut dir, Some(chosen.clone()), &usual, usual_thumbs.clone()).unwrap();
    assert_eq!(chosen_in(&usual), Some(chosen.clone()));
    assert_eq!(dir, chosen.join("thumbs"));
    assert!(chosen.join("settings.json").is_file() && chosen.join("thumbs").join(thumb).is_file());
    assert!(thumbs_on(&dir));
    assert!(!usual.join("settings.json").exists() && !usual_thumbs.exists(), "nothing left at the usual place");

    move_store(&cache, &mut dir, None, &usual, usual_thumbs.clone()).unwrap();
    assert_eq!(chosen_in(&usual), None);
    assert!(!usual.join(POINTER).exists());
    assert!(usual.join("settings.json").is_file() && usual_thumbs.join(thumb).is_file());
    assert!(!chosen.join("settings.json").exists() && !chosen.join("thumbs").exists());
    let _ = fs::remove_dir_all(&root);
}
