//! Tables saved as CSV files (Nick, 28 Nov): measurements, line profiles, the FFT's radial and
//! angle profiles, Bragg's lattices. The save dialog runs on a thread of its own, and the file is
//! written whole beside its place and then moved in, as every save is.

use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};

use crate::App;

/// A table as CSV: a header row, then the rows; fields with a comma or quote are quoted.
pub(crate) fn csv(header: &[&str], rows: &[Vec<String>]) -> String {
    let field = |f: &str| if f.contains([',', '"', '\n']) { format!("\"{}\"", f.replace('"', "\"\"")) } else { f.to_string() };
    let mut out = header.iter().map(|h| field(h)).collect::<Vec<_>>().join(",");
    out.push('\n');
    for r in rows {
        out += &r.iter().map(|f| field(f)).collect::<Vec<_>>().join(",");
        out.push('\n');
    }
    out
}

/// A save in progress: what it will say when done.
pub(crate) type CsvJob = Receiver<Result<PathBuf, String>>;

impl App {
    /// Ask where to save `text`, offering `<image name>_<what>.csv` beside the image, and save it
    /// there in the background.
    pub(crate) fn save_csv(&mut self, what: &str, text: String) {
        let stem = self.shown.as_ref().and_then(|s| s.path.file_stem().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "table".into());
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_{what}.csv")).add_filter("CSV", &["csv"]);
        if let Some(dir) = self.shown.as_ref().and_then(|s| s.path.parent().map(|p| p.to_path_buf())) {
            d = d.set_directory(dir);
        }
        let future = d.save_file();
        let (tx, rx) = channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            if let Some(path) = pollster::block_on(future).map(|h| h.path().to_path_buf()) {
                // The dialog asked about replacing.
                let r = save_core::safe::write_atomic(&path, save_core::IfExists::Replace, |w| {
                    w.write_all(text.as_bytes())?;
                    Ok(())
                })
                .map_err(|e| e.to_string());
                let _ = tx.send(r);
            }
            ctx.request_repaint();
        });
        self.csv_job = Some(rx);
    }

    /// Once a frame: say how a CSV save went.
    pub(crate) fn csv_step(&mut self) {
        let Some(rx) = &self.csv_job else { return };
        match rx.try_recv() {
            Ok(r) => {
                let text = match r {
                    Ok(p) => format!("Saved {}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()),
                    Err(e) => e,
                };
                self.save.message = Some((text, false, std::time::Instant::now()));
                self.csv_job = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.csv_job = None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_with_commas_or_quotes_are_quoted() {
        let t = csv(&["a", "b"], &[vec!["1".into(), "x, y".into()], vec!["say \"hi\"".into(), "2".into()]]);
        assert_eq!(t, "a,b\n1,\"x, y\"\n\"say \"\"hi\"\"\",2\n");
    }
}
