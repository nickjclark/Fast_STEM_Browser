//! The program's name, ids and the name of its settings folder, in one place.

use std::path::{Path, PathBuf};

pub const NAME: &str = "Fast STEM Browser";
/// The window's app id (Linux uses it to match the window to its menu entry).
pub const APP_ID: &str = "fast-stem-browser";
/// The settings and thumbnail folder's name before the program had its name.
const OLD_FOLDER: &str = "stem_browser_proto";

/// The settings and thumbnail folder's name on this system: Linux keeps to lower case without
/// spaces, as its other programs do.
pub fn folder_name(os: &str) -> &'static str {
    match os {
        "windows" | "macos" => NAME,
        _ => APP_ID,
    }
}

/// `base` joined with this program's folder. The first time, a folder left by an earlier
/// version under its old name is renamed, so its settings and thumbnails carry over.
pub fn folder_in(base: &Path, os: &str) -> PathBuf {
    let dir = base.join(folder_name(os));
    let old = base.join(OLD_FOLDER);
    if !dir.exists() && old.is_dir() {
        let _ = std::fs::rename(&old, &dir);
    }
    dir
}

/// The window's icon (the taskbar and the title bar). The program file's own icon, on Windows, is
/// built in by `build.rs`.
pub fn window_icon() -> eframe::egui::IconData {
    let decode = || -> Option<eframe::egui::IconData> {
        let mut dec = png::Decoder::new(std::io::Cursor::new(&include_bytes!("../../assets/icon/icon_256.png")[..]));
        dec.set_transformations(png::Transformations::EXPAND);
        let mut reader = dec.read_info().ok()?;
        let mut buf = vec![0; reader.output_buffer_size()?];
        let info = reader.next_frame(&mut buf).ok()?;
        (info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight).then(|| {
            buf.truncate(info.buffer_size());
            eframe::egui::IconData { rgba: buf, width: info.width, height: info.height }
        })
    };
    decode().unwrap_or_default()
}

/// The logo for the start screen, made once and kept for the session.
pub fn logo_texture(ctx: &eframe::egui::Context) -> Option<eframe::egui::TextureHandle> {
    let id = eframe::egui::Id::unique("start screen logo");
    if let Some(t) = ctx.data(|d| d.get_temp::<eframe::egui::TextureHandle>(id)) {
        return Some(t);
    }
    let icon = window_icon();
    if icon.width == 0 {
        return None;
    }
    let image = eframe::egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    let t = ctx.load_texture("logo", image, eframe::egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, t.clone()));
    Some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_icon_decodes() {
        let icon = window_icon();
        assert_eq!((icon.width, icon.height), (256, 256));
        assert_eq!(icon.rgba.len(), 256 * 256 * 4);
    }

    #[test]
    fn an_old_folder_is_taken_over_once() {
        let base = std::env::temp_dir().join(format!("fsb_identity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join(OLD_FOLDER)).unwrap();
        std::fs::write(base.join(OLD_FOLDER).join("settings.json"), "{}").unwrap();
        let dir = folder_in(&base, "windows");
        assert_eq!(dir, base.join("Fast STEM Browser"));
        assert!(dir.join("settings.json").is_file());
        assert!(!base.join(OLD_FOLDER).exists());
        // An old folder that turns up later is left alone: the new one wins.
        std::fs::create_dir_all(base.join(OLD_FOLDER)).unwrap();
        folder_in(&base, "windows");
        assert!(base.join(OLD_FOLDER).exists());
        assert_eq!(folder_in(&base, "linux"), base.join("fast-stem-browser"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
