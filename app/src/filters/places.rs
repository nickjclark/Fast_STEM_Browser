//! Where a filters file's second files and models are: written with the full path and the path from
//! the filters file's folder (`beside`), and looked for beside the filters file, then at the full
//! path, then by name beside the image on screen. A model that has no file is written beside the
//! filters file when the user saves filters.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use fsb_engine::n2v::filter::{Model, set_file};
use serde_json::{Value as Json, json};

/// The path to `to` from the folder `from`, with `/` between its parts so that it reads on any
/// machine; None when they are on different drives.
pub(crate) fn relative(from: &Path, to: &Path) -> Option<String> {
    if !from.has_root() || !to.has_root() {
        return None;
    }
    let (a, b): (Vec<Component>, Vec<Component>) = (from.components().collect(), to.components().collect());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    if same == 0 {
        return None;
    }
    let mut parts: Vec<String> = vec!["..".to_string(); a.len() - same];
    parts.extend(b[same..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
    Some(parts.join("/"))
}

/// The last part of a path as written on any machine.
fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Where a file is: beside the filters file, at its full path, or of the same name in `image_dir`.
pub(crate) fn find(path: &str, beside: Option<&str>, filters_dir: Option<&Path>, image_dir: Option<&Path>) -> Option<PathBuf> {
    let there = beside.zip(filters_dir).map(|(b, d)| b.split('/').fold(d.to_path_buf(), |p, part| p.join(part))).filter(|p| p.is_file());
    there
        .or_else(|| Some(PathBuf::from(path)).filter(|p| p.is_file()))
        .or_else(|| image_dir.map(|d| d.join(file_name(path))).filter(|p| p.is_file()))
}

/// Does `f` to each second file and model a graph's record names: a box's `file` or `model`.
fn each(j: &mut Json, mut f: impl FnMut(&mut Json)) {
    for b in j.get_mut("boxes").and_then(Json::as_array_mut).into_iter().flatten() {
        for key in ["file", "model"] {
            if let Some(e) = b.get_mut(key).filter(|e| e.is_object()) {
                f(e);
            }
        }
    }
}

/// A record read from a filters file: every file and model it names is put where it was found
/// (`filters_dir` is the filters file's folder, `image_dir` the image on screen's). What is not
/// found keeps the path it has.
pub(crate) fn found(j: &mut Json, filters_dir: Option<&Path>, image_dir: Option<&Path>) {
    each(j, |e| {
        let Some(path) = e["path"].as_str().map(str::to_string).or_else(|| e["beside"].as_str().map(file_name).map(str::to_string)) else { return };
        let Some(at) = find(&path, e["beside"].as_str(), filters_dir, image_dir) else { return };
        if e["path"].as_str().is_some_and(|p| Path::new(p) != at) && e.get("key").is_some() {
            e["key"] = json!(fsb_engine::listing::key_of(&at).unwrap_or(0));
        }
        e["path"] = json!(at.to_string_lossy());
    });
}

/// Adds `beside` to every file and model of a record that has a path, from the filters file's folder.
pub(crate) fn add_beside(j: &mut Json, filters_dir: &Path) {
    each(j, |e| {
        if let Some(b) = e["path"].as_str().and_then(|p| relative(filters_dir, Path::new(p))) {
            e["beside"] = json!(b);
        }
    });
}

/// Writes the models that have no file beside the filters file (`filters_path`), as `<its name>
/// model 1.safetensors` and on; boxes holding the same model share one file, and a file there
/// already with the same bytes is used as it is. `models` are the boxes' places in the record's
/// `boxes` with their models. Each model is then in that file for the session, and the record
/// names it. How many files the models are in.
pub(crate) fn write_models(j: &mut Json, filters_path: &Path, models: &[(usize, Arc<Model>)]) -> Result<usize, String> {
    let dir = filters_path.parent().unwrap_or(Path::new("."));
    let stem = filters_path.file_stem().map_or_else(|| "filters".to_string(), |s| s.to_string_lossy().into_owned());
    let mut files: Vec<(u64, PathBuf)> = Vec::new();
    let mut next = 1;
    for (at, model) in models {
        let path = match files.iter().find(|f| f.0 == model.uid) {
            Some(f) => f.1.clone(),
            None => {
                let path = loop {
                    let p = dir.join(format!("{stem} model {next}.safetensors"));
                    next += 1;
                    match std::fs::read(&p) {
                        Ok(there) if there == *model.bytes => break p,
                        Ok(_) => continue,
                        Err(_) => {
                            fsb_save::safe::write_atomic(&p, fsb_save::IfExists::Replace, |w| {
                                use std::io::Write;
                                w.write_all(&model.bytes)?;
                                Ok(())
                            })
                            .map_err(|e| e.to_string())?;
                            break p;
                        }
                    }
                };
                set_file(model.uid, path.clone());
                files.push((model.uid, path.clone()));
                path
            }
        };
        if let Some(m) = j["boxes"].get_mut(*at).and_then(|b| b.get_mut("model")).filter(|m| m.is_object()) {
            m["path"] = json!(path.to_string_lossy());
            m["name"] = json!(path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned()));
        }
    }
    Ok(files.len())
}

#[cfg(test)]
mod tests {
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
}
