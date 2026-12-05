use super::*;

#[test]
fn only_the_rough_picture_of_a_4d_scan_is_the_scan_s_channel() {
    let names = |n: &[&str]| n.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    assert_eq!(scan_channel(Path::new("a.mib"), &names(&[SCAN_PICTURE])), Some(0));
    assert_eq!(scan_channel(Path::new("a.mib"), &names(&["HAADF", SCAN_PICTURE])), None);
    // An image file with a channel of that name is an image file.
    assert_eq!(scan_channel(Path::new("a.tif"), &names(&[SCAN_PICTURE])), None);
}

#[test]
fn channels_never_share_a_name() {
    let s = |x: &str| Some(x.to_string());
    let names = channel_names(vec![(s("C"), s("Zebra")), (s("C"), s("UltraX")), (s("HAADF"), s("HAADF")), (None, s("DF-S")), (None, s("DF-S")), (None, None)]);
    assert_eq!(names, ["C (Zebra)", "C (UltraX)", "HAADF", "DF-S 1", "DF-S 2", "Image 6"]);
    // Same label and same detector: numbered.
    let names = channel_names(vec![(s("A"), s("D")), (s("A"), s("D"))]);
    assert_eq!(names, ["A (D) 1", "A (D) 2"]);
}

#[test]
fn impossible_image_sizes_are_refused() {
    assert_eq!(image_bytes(4, 3, 2, Px::U16), Ok(48));
    for (w, h, f) in [(0, 8, 1), (8, 0, 1), (8, 8, 0)] {
        assert!(image_bytes(w, h, f, Px::U16).unwrap_err().contains("empty"));
    }
    for (w, h, f) in [(1 << 33, 1 << 33, 1), (usize::MAX, 2, 1), (1 << 40, 1 << 20, 1 << 10), (1 << 31, 1 << 31, 1 << 3)] {
        assert!(image_bytes(w, h, f, Px::F64).unwrap_err().contains("damaged"), "{w} {h} {f}");
    }
}

#[test]
fn big_endian_pixels_are_not_read_as_little_endian() {
    use hdf5_pure::{Datatype, DatatypeByteOrder as O, FixedPointType};
    let int = |size: u32, order| Datatype::FixedPoint(FixedPointType::builder().size(size).byte_order(order).signed(false).bit_offset(0).bit_precision(size as u16 * 8).build().unwrap());
    assert!(little_endian(&int(2, O::LittleEndian)));
    assert!(!little_endian(&int(2, O::BigEndian)));
    // A single byte has no order.
    assert!(little_endian(&int(1, O::BigEndian)));
}

#[test]
fn only_small_entries_are_read_as_text() {
    assert!(small_text(&[]) && small_text(&[60_000]) && small_text(&[1000, 1]));
    assert!(!small_text(&[1 << 40]) && !small_text(&[u64::MAX, u64::MAX]));
}

#[test]
fn a_save_too_large_for_memory_is_refused() {
    assert_eq!(buffer(Some(16), Some(1 << 40)).unwrap(), vec![0u8; 16]);
    assert_eq!(buffer(Some(16), None).unwrap().len(), 16);
    let e = buffer(Some(4 << 30), Some(2 << 30)).unwrap_err();
    assert_eq!(e, "it needs 4.0 GB of memory and 2.0 GB is available");
    // The margin stays free.
    assert!(buffer(Some(1024), Some(MEMORY_MARGIN)).is_err());
    // Sizes no allocator can give, and sizes that overflow.
    assert!(buffer(Some(1 << 62), None).is_err());
    assert!(buffer(None, None).is_err());
}
