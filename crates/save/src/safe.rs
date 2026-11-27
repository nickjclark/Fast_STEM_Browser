//! Write to a temporary file beside the destination, then move it into place.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::SaveError;

/// What to do when the destination already exists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IfExists {
    /// Stop with [`SaveError::Exists`].
    #[default]
    Refuse,
    /// Replace it, in one step, once the new file is complete.
    Replace,
    /// Keep both: save as `name (1).ext`, `name (2).ext`, ...
    KeepBoth,
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A temporary file that becomes the destination on [`TempFile::commit`] and is deleted
/// otherwise, including on errors and cancelling.
pub struct TempFile {
    tmp: PathBuf,
    dest: PathBuf,
    if_exists: IfExists,
    armed: bool,
}

impl TempFile {
    pub fn begin(dest: &Path, if_exists: IfExists) -> Result<Self, SaveError> {
        if dest.file_name().is_none() {
            return Err(SaveError::Invalid(format!("{} is not a file name", dest.display())));
        }
        if dest.is_dir() {
            return Err(SaveError::Invalid(format!("{} is a folder", dest.display())));
        }
        if if_exists == IfExists::Refuse && fs::symlink_metadata(dest).is_ok() {
            return Err(SaveError::Exists(dest.to_path_buf()));
        }
        let dir = match dest.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        // The ".~" start makes Dropbox and similar tools skip the file while it is being written.
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let tmp = dir.join(format!(".~save-{}-{n}.partial", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(_) => return Ok(TempFile { tmp, dest: dest.to_path_buf(), if_exists, armed: true }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.tmp
    }

    /// Move the finished file into place and return where it ended up.
    pub fn commit(mut self) -> Result<PathBuf, SaveError> {
        let done = match self.if_exists {
            IfExists::Refuse => match move_no_replace(&self.tmp, &self.dest) {
                Ok(()) => self.dest.clone(),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(SaveError::Exists(self.dest.clone()));
                }
                Err(e) => return Err(e.into()),
            },
            IfExists::Replace => {
                fs::rename(&self.tmp, &self.dest)?;
                self.dest.clone()
            }
            IfExists::KeepBoth => {
                let mut n = 0;
                loop {
                    let candidate = numbered(&self.dest, n);
                    match move_no_replace(&self.tmp, &candidate) {
                        Ok(()) => break candidate,
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 100_000 => n += 1,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
        };
        self.armed = false;
        Ok(done)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// `name.ext` for 0, `name (n).ext` after that.
fn numbered(p: &Path, n: u32) -> PathBuf {
    if n == 0 {
        return p.to_path_buf();
    }
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let name = match p.extension() {
        Some(e) => format!("{stem} ({n}).{}", e.to_string_lossy()),
        None => format!("{stem} ({n})"),
    };
    p.with_file_name(name)
}

#[cfg(windows)]
fn move_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    // Long paths need the \\?\ form, which must be absolute.
    let wide = |p: &Path| -> std::io::Result<Vec<u16>> {
        let abs = std::path::absolute(p)?;
        let s = abs.as_os_str().to_string_lossy();
        let full = if s.starts_with(r"\\?\") {
            s.into_owned()
        } else if let Some(unc) = s.strip_prefix(r"\\") {
            format!(r"\\?\UNC\{unc}")
        } else {
            format!(r"\\?\{s}")
        };
        Ok(std::ffi::OsStr::new(&full).encode_wide().chain(Some(0)).collect())
    };
    let (a, b) = (wide(from)?, wide(to)?);
    // Without MOVEFILE_REPLACE_EXISTING this fails if the destination exists.
    if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
fn move_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    match fs::hard_link(from, to) {
        Ok(()) => fs::remove_file(from),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(e),
        // File systems without hard links: claim the name first, then move onto the claim.
        Err(_) => {
            OpenOptions::new().write(true).create_new(true).open(to)?;
            fs::rename(from, to)
        }
    }
}

/// Run `write` on a buffered temporary file, flush it to disk and move it into place.
pub fn write_atomic(
    dest: &Path,
    if_exists: IfExists,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), SaveError>,
) -> Result<PathBuf, SaveError> {
    let tmp = TempFile::begin(dest, if_exists)?;
    {
        let file = OpenOptions::new().write(true).truncate(true).open(tmp.path())?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write(&mut w)?;
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    tmp.commit()
}
