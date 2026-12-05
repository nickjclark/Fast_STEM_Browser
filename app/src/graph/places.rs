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
#[path = "places_tests.rs"]
mod tests;
