use super::*;

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fsb_places_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_path_from_one_folder_to_another() {
    let d = folder("rel");
    assert_eq!(relative(&d, &d.join("a").join("b.emd")).as_deref(), Some("a/b.emd"));
    assert_eq!(relative(&d.join("x"), &d.join("a").join("b.emd")).as_deref(), Some("../a/b.emd"));
    assert_eq!(relative(&d, Path::new("relative.emd")), None);
    #[cfg(windows)]
    assert_eq!(relative(Path::new("C:\\a"), Path::new("D:\\a\\b.emd")), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// A record with a second file and a model, as the filters file has them.
fn record(file: &Path, model: &Path) -> Json {
    json!({ "boxes": [
        { "file": "follow" },
        { "file": { "path": file.to_string_lossy(), "key": 5, "version": 0 } },
        { "id": "noise2void", "model": { "name": "m", "id": 3, "path": model.to_string_lossy() } },
    ] })
}

fn paths(j: &Json) -> (String, String) {
    (j["boxes"][1]["file"]["path"].as_str().unwrap().to_string(), j["boxes"][2]["model"]["path"].as_str().unwrap().to_string())
}

#[test]
fn files_are_found_beside_the_filters_file_then_by_path_then_beside_the_image() {
    let d = folder("find");
    let (old, new, image) = (d.join("old"), d.join("new"), d.join("image"));
    for p in [&old, &new, &image] {
        std::fs::create_dir_all(p).unwrap();
    }
    let (file, model) = (old.join("b.emd"), old.join("m.safetensors"));
    std::fs::write(&file, "x").unwrap();
    std::fs::write(&model, "y").unwrap();
    let mut j = record(&file, &model);
    add_beside(&mut j, &old);
    assert_eq!(j["boxes"][1]["file"]["beside"], json!("b.emd"));
    // The filters file and the files moved together: found by `beside`.
    for n in ["b.emd", "m.safetensors"] {
        std::fs::copy(old.join(n), new.join(n)).unwrap();
    }
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_file(&model).unwrap();
    let mut moved = j.clone();
    found(&mut moved, Some(&new), None);
    assert_eq!(paths(&moved), (new.join("b.emd").to_string_lossy().into_owned(), new.join("m.safetensors").to_string_lossy().into_owned()));
    // Only the filters file moved: found by the path.
    std::fs::write(&file, "x").unwrap();
    std::fs::write(&model, "y").unwrap();
    let mut by_path = j.clone();
    found(&mut by_path, Some(&image), None);
    assert_eq!(paths(&by_path), (file.to_string_lossy().into_owned(), model.to_string_lossy().into_owned()));
    // Neither: a file of that name beside the image on screen.
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_file(&model).unwrap();
    std::fs::write(image.join("b.emd"), "x").unwrap();
    let mut by_name = j.clone();
    found(&mut by_name, Some(&d), Some(&image));
    assert_eq!(by_name["boxes"][1]["file"]["path"], json!(image.join("b.emd").to_string_lossy()));
    // Not found: the path is left as it was.
    assert_eq!(by_name["boxes"][2]["model"]["path"], json!(model.to_string_lossy()));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn two_boxes_with_one_model_share_one_file_and_a_file_there_is_not_written_again() {
    let d = folder("models");
    let meta = json!({"steps_done": 3});
    let a = Model::new("a".into(), fsb_engine::n2v::stand_in::model_file(&meta), meta.clone());
    let meta2 = json!({"steps_done": 4});
    let b = Model::new("b".into(), fsb_engine::n2v::stand_in::model_file(&meta2), meta2);
    let mut j = json!({ "boxes": [
        { "file": "follow" },
        { "id": "noise2void", "model": { "name": "a", "id": a.uid } },
        { "id": "noise2void", "model": { "name": "a", "id": a.uid } },
        { "id": "noise2void", "model": { "name": "b", "id": b.uid } },
    ] });
    let filters = d.join("HAADF filters.json");
    let models = [(1, a.clone()), (2, a.clone()), (3, b.clone())];
    assert_eq!(write_models(&mut j, &filters, &models).unwrap(), 2);
    let first = d.join("HAADF filters model 1.safetensors");
    assert_eq!(j["boxes"][1]["model"]["path"], json!(first.to_string_lossy()));
    assert_eq!(j["boxes"][2]["model"]["path"], j["boxes"][1]["model"]["path"]);
    assert_eq!(j["boxes"][3]["model"]["path"], json!(d.join("HAADF filters model 2.safetensors").to_string_lossy()));
    assert_eq!(std::fs::read(&first).unwrap(), *a.bytes);
    assert_eq!(fsb_engine::n2v::filter::file_of(a.uid), Some(first.clone()));
    // Saved again: the same files, not new ones.
    let mut again = json!({ "boxes": [{ "file": "follow" }, { "id": "noise2void", "model": { "name": "a", "id": a.uid } }] });
    assert_eq!(write_models(&mut again, &filters, &[(1, a.clone())]).unwrap(), 1);
    assert_eq!(again["boxes"][1]["model"]["path"], json!(first.to_string_lossy()));
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2);
    let _ = std::fs::remove_dir_all(&d);
}
