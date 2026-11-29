//! A damaged TIFF must not make the reader ask for more memory than any computer has. This test
//! program refuses every memory request over 4 GB, as a computer with less memory would: a
//! refused request ends the program, which is what a 16 GB laptop did with such a file.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;

use browse_core::reader;

/// The most one memory request may ask for here.
const CAP: usize = 4 << 30;

struct Capped;

unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > CAP { std::ptr::null_mut() } else { unsafe { System.alloc(l) } }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if l.size() > CAP { std::ptr::null_mut() } else { unsafe { System.alloc_zeroed(l) } }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if new > CAP { std::ptr::null_mut() } else { unsafe { System.realloc(p, l, new) } }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static MEMORY: Capped = Capped;

/// A 4 x 4 8-bit TIFF whose last tag claims 0xFFFFFFF0 values: 17 GB if believed.
fn tiff_with_a_huge_tag(path: &Path) {
    let entry = |tag: u16, kind: u16, count: u32, value: u32| -> Vec<u8> { [tag.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), count.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()].concat() };
    let (n, short, long) = (9u16, 3u16, 4u16);
    let data_at = 8 + 2 + 12 * n as u32 + 4;
    let mut b: Vec<u8> = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    b.extend(n.to_le_bytes());
    for e in [
        entry(256, short, 1, 4),
        entry(257, short, 1, 4),
        entry(258, short, 1, 8),
        entry(259, short, 1, 1),
        entry(262, short, 1, 1),
        entry(273, long, 1, data_at),
        entry(278, short, 1, 4),
        entry(279, long, 1, 16),
        entry(65000, long, 0xFFFF_FFF0, 0),
    ] {
        b.extend(e);
    }
    b.extend(0u32.to_le_bytes());
    b.extend((0u8..16).collect::<Vec<u8>>());
    std::fs::write(path, b).unwrap();
}

#[test]
fn a_tiff_tag_claiming_billions_of_values_is_skipped_not_believed() {
    let dir = std::env::temp_dir().join(format!("stem_tiff_limits_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("huge_tag.tif");
    tiff_with_a_huge_tag(&p);
    let im = reader::open(&p, 0).unwrap();
    assert_eq!((im.w, im.h), (4, 4));
    assert_eq!(im.frame().unwrap(), (0..16).map(|v| v as f32).collect::<Vec<f32>>());
    assert!(browse_core::metadata::read(&p).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}
