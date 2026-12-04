//! Tables saved as CSV files (Nick, 28 Nov): measurements, line profiles, the FFT's radial and
//! angle profiles, Bragg's lattices. The save dialog runs on a thread of its own, and the file is
//! written whole beside its place and then moved in, as every save is.

use std::io::Write;
use std::path::PathBuf;

use fsb_engine::task::{Poll, Task};

use crate::App;

/// A table as CSV: a header row, then the rows; fields with a comma or quote are quoted. It
/// starts with the UTF-8 mark, without which Excel shows "°" as "Â°".
pub(crate) fn csv(header: &[&str], rows: &[Vec<String>]) -> String {
    let field = |f: &str| if f.contains([',', '"', '\n']) { format!("\"{}\"", f.replace('"', "\"\"")) } else { f.to_string() };
    let mut out = String::from('\u{feff}');
    out += &header.iter().map(|h| field(h)).collect::<Vec<_>>().join(",");
    out.push('\n');
    for r in rows {
        out += &r.iter().map(|f| field(f)).collect::<Vec<_>>().join(",");
        out.push('\n');
    }
    out
}

/// A save in progress: what it will say when done. Several can be in progress at once.
/// `None` when no file was chosen.
pub(crate) type CsvJob = Task<Option<Result<PathBuf, String>>>;

impl App {
    /// Ask where to save `text`, offering `<image name>_<what>.csv` beside the image, and save it
    /// there in the background.
    pub(crate) fn save_csv(&mut self, what: &str, text: String) {
        let stem = self.shown.as_ref().and_then(|s| s.path.file_stem().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "table".into());
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_{what}.csv")).add_filter("CSV", &["csv"]);
        if let Some(dir) = self.shown.as_ref().and_then(|s| s.path.parent().map(|p| p.to_path_buf())) {
            d = d.set_directory(dir);
        }
        let task = crate::jobs::ask_then(&self.ctx, d.save_file(), move |path, _| {
            let path = path?;
            // The dialog asked about replacing.
            let r = fsb_save::safe::write_atomic(&path, fsb_save::IfExists::Replace, |w| {
                w.write_all(text.as_bytes())?;
                Ok(())
            })
            .map_err(|e| e.to_string());
            Some(r)
        });
        self.csv_jobs.push(task);
    }

    /// Once a frame: say how each CSV save went, a failure as an error.
    pub(crate) fn csv_step(&mut self) {
        for (text, failed) in finished(&mut self.csv_jobs) {
            self.save.message = Some((text, failed, std::time::Instant::now()));
        }
    }
}

/// What the saves that have ended say, and whether each failed; those ended are taken off `jobs`.
fn finished(jobs: &mut Vec<CsvJob>) -> Vec<(String, bool)> {
    let mut said = Vec::new();
    jobs.retain_mut(|t| match t.poll() {
        Poll::Done(Some(Ok(p))) => {
            said.push((format!("Saved {}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()), false));
            false
        }
        Poll::Done(Some(Err(e))) => {
            said.push((format!("Could not save: {e}"), true));
            false
        }
        Poll::Done(None) | Poll::Lost => false,
        Poll::Running => true,
    });
    said
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_with_commas_or_quotes_are_quoted() {
        let t = csv(&["a", "b"], &[vec!["1".into(), "x, y".into()], vec!["say \"hi\"".into(), "2".into()]]);
        assert_eq!(t, "\u{feff}a,b\n1,\"x, y\"\n\"say \"\"hi\"\"\",2\n");
    }

    #[test]
    fn each_save_says_how_it_went_and_a_failure_is_an_error() {
        use std::sync::mpsc::channel;
        // Each save waits for its answer on a channel, to end when told.
        let gated = |rx: std::sync::mpsc::Receiver<Result<PathBuf, String>>| Task::spawn(|| {}, move |_| rx.recv().ok());
        let (a, ra) = channel();
        let (b, rb) = channel();
        let mut jobs = vec![gated(ra), gated(rb)];
        assert!(finished(&mut jobs).is_empty());
        // The second ends first; the first still gets its say.
        b.send(Err("disk full".into())).unwrap();
        assert_eq!(until_said(&mut jobs), [("Could not save: disk full".to_string(), true)]);
        a.send(Ok(PathBuf::from("x/t.csv"))).unwrap();
        assert_eq!(until_said(&mut jobs), [("Saved t.csv".to_string(), false)]);
        assert!(jobs.is_empty());
    }

    /// What the saves say once one has ended (each runs on its own thread).
    fn until_said(jobs: &mut Vec<CsvJob>) -> Vec<(String, bool)> {
        let t = std::time::Instant::now();
        while t.elapsed() < std::time::Duration::from_secs(120) {
            let said = finished(jobs);
            if !said.is_empty() {
                return said;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Vec::new()
    }
}
