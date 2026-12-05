//! A 4D file's bytes: mapped where that is safe, else read through the file.

use super::*;

impl Data {
    /// The file read through handles, to be mapped later where that is safe.
    pub(super) fn open(path: &Path) -> Result<Data, String> {
        let n = if cfg!(windows) { crate::lanes::cores().min(64) } else { 1 };
        let first = crate::reader::open_pixels(path).map_err(err)?;
        let len = first.metadata().map_err(err)?.len();
        let map = (!HANDLES_ONLY.load(std::sync::atomic::Ordering::Relaxed) && mapped_safely(path)).then(std::sync::OnceLock::new);
        Ok(Data { first, more: (1..n).map(|_| std::sync::OnceLock::new()).collect(), path: path.to_path_buf(), len, map })
    }

    /// Map the file now, where that is safe: it is about to be read over and over.
    pub(super) fn map_now(&self) {
        if let Some(m) = &self.map {
            m.get_or_init(|| {
                let f = std::fs::File::open(&self.path).ok()?;
                // Safe while nothing else writes to the file; a microscope file isn't changed once
                // written.
                unsafe { memmap2::Mmap::map(&f) }.ok().filter(|m| m.len() as u64 == self.len)
            });
        }
    }

    pub(super) fn mapped(&self) -> Option<&memmap2::Mmap> {
        self.map.as_ref().and_then(|m| m.get()).and_then(|m| m.as_ref())
    }

    /// `size` bytes of the file from `at`: from the map, or read into `buf`.
    pub(super) fn bytes<'a>(&'a self, at: u64, size: u64, buf: &'a mut Vec<u8>) -> Result<&'a [u8], String> {
        let end = at.checked_add(size).filter(|e| *e <= self.len).ok_or("the file is shorter than its header says")?;
        if let Some(m) = self.mapped() {
            return Ok(&m[at as usize..end as usize]);
        }
        let k = rayon::current_thread_index().unwrap_or(0) % (self.more.len() + 1);
        let f = match k {
            0 => &self.first,
            k => self.more[k - 1].get_or_init(|| crate::reader::open_pixels(&self.path).ok()).as_ref().unwrap_or(&self.first),
        };
        buf.resize(size as usize, 0);
        crate::reader::read_at(f, at, buf).map_err(|e| format!("can't read the file: {e}"))?;
        Ok(buf)
    }
}

/// Whether the file can be mapped into memory with no risk of a read that can't be answered: on
/// Windows, a file all there on an internal disk (not a share, a USB or other removable drive,
/// or a cloud placeholder that would be downloaded on reading). Links are followed first: a
/// folder on C: can lead to a share.
#[cfg(windows)]
pub(super) fn mapped_safely(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    const DRIVE_FIXED: u32 = 3;
    let Ok(real) = std::fs::canonicalize(path) else { return false };
    let Some(Component::Prefix(p)) = real.components().next() else { return false };
    // A share (\\server\share) is never an internal disk.
    let (Prefix::Disk(d) | Prefix::VerbatimDisk(d)) = p.kind() else { return false };
    if std::fs::metadata(path).is_ok_and(|m| crate::listing::online_only(&m)) {
        return false;
    }
    let root: Vec<u16> = std::ffi::OsString::from(format!("{}:\\", d as char)).encode_wide().chain(Some(0)).collect();
    // USB disks and SSDs count as fixed: their bus says what they are.
    unsafe { windows_sys::Win32::Storage::FileSystem::GetDriveTypeW(root.as_ptr()) == DRIVE_FIXED && internal_disk(d as char) }
}

/// Whether drive `letter` is a disk that can't go away while a file on it is mapped, asked of the
/// drive itself: on an internal bus (SATA, ATA, NVMe, SAS, SCSI, RAID, Storage Spaces), with
/// neither removable media nor a device that can be hot-plugged. Everything else is read through
/// file handles: USB, FireWire, memory cards, iSCSI, Fibre Channel, a virtual disk (its file may be
/// on a share or a stick), and a Thunderbolt or USB4 enclosure, which reports NVMe but is
/// hot-plugged. Only USB and the like were ruled out before, and the viewer ended when such a disk
/// went away. False when it can't be told.
#[cfg(windows)]
pub(super) fn internal_disk(letter: char) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{BusTypeAta, BusTypeNvme, BusTypeRAID, BusTypeSas, BusTypeSata, BusTypeScsi, BusTypeSpaces, CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{IOCTL_STORAGE_GET_HOTPLUG_INFO, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery, STORAGE_HOTPLUG_INFO, STORAGE_PROPERTY_QUERY, StorageDeviceProperty};
    let name: Vec<u16> = format!("\\\\.\\{letter}:").encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain calls on a handle opened and closed here, into buffers sized here.
    unsafe {
        let h = CreateFileW(name.as_ptr(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
        if h == INVALID_HANDLE_VALUE {
            return false;
        }
        let query = STORAGE_PROPERTY_QUERY { PropertyId: StorageDeviceProperty, QueryType: PropertyStandardQuery, AdditionalParameters: [0] };
        let mut buf = [0u8; 512];
        let mut got = 0u32;
        let ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, (&query as *const STORAGE_PROPERTY_QUERY).cast(), std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32, buf.as_mut_ptr().cast(), buf.len() as u32, &mut got, std::ptr::null_mut());
        let mut hot: STORAGE_HOTPLUG_INFO = std::mem::zeroed();
        let mut got_hot = 0u32;
        let ok_hot = DeviceIoControl(h, IOCTL_STORAGE_GET_HOTPLUG_INFO, std::ptr::null(), 0, (&mut hot as *mut STORAGE_HOTPLUG_INFO).cast(), std::mem::size_of::<STORAGE_HOTPLUG_INFO>() as u32, &mut got_hot, std::ptr::null_mut());
        CloseHandle(h);
        // STORAGE_DEVICE_DESCRIPTOR: RemovableMedia at byte 10, BusType at bytes 28 to 31.
        if ok == 0 || got < 32 {
            return false;
        }
        let bus = i32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]);
        let internal_bus = [BusTypeSata, BusTypeAta, BusTypeNvme, BusTypeSas, BusTypeScsi, BusTypeRAID, BusTypeSpaces].contains(&bus);
        // A device that can't say whether it can be unplugged counts as one that can.
        let stays = ok_hot != 0 && !hot.MediaRemovable && !hot.MediaHotplug && !hot.DeviceHotplug;
        buf[10] == 0 && internal_bus && stays
    }
}

#[cfg(not(windows))]
pub(super) fn mapped_safely(_: &Path) -> bool {
    false
}
