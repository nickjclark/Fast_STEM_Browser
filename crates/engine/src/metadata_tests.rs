use super::*;

#[test]
fn calendar_round_trip() {
    for z in (-3000..40000).step_by(13) {
        let (y, m, d) = civil_from_days(z);
        assert_eq!(days_from_civil(y, m, d), z);
    }
    assert_eq!(civil_from_days(0), (1970, 1, 1));
    assert_eq!(days_from_civil(2024, 3, 1) - days_from_civil(2024, 2, 28), 2);
    assert_eq!(clock_text(1782138674, 0), ("2026-06-22".to_string(), "14:31:14".to_string()));
    assert_eq!(clock_text(86399, 3600), ("1970-01-02".to_string(), "00:59:59".to_string()));
}

#[test]
fn only_a_certain_date_is_read() {
    assert_eq!(parse_date("2025-04-05"), Ok((2025, 4, 5)));
    assert_eq!(parse_date("25/04/2025"), Ok((2025, 4, 25)));
    assert_eq!(parse_date("04/25/2025"), Ok((2025, 4, 25)));
    assert_eq!(parse_date("05.04.2025"), Ok((2025, 4, 5)));
    assert_eq!(parse_date("05/05/2025"), Ok((2025, 5, 5)));
    assert_eq!(parse_date("05/04/2025"), Err(vec![(2025, 4, 5), (2025, 5, 4)]));
    assert_eq!(parse_date("05/04/25"), Err(vec![]));
    assert_eq!(parse_date("31/02/2025"), Err(vec![]));
    assert_eq!(parse_date("rubbish"), Err(vec![]));
}

#[test]
fn clock_times() {
    assert_eq!(parse_time("17:19:19"), Some(17 * 3600 + 19 * 60 + 19));
    assert_eq!(parse_time("5:19:19 PM"), Some(17 * 3600 + 19 * 60 + 19));
    assert_eq!(parse_time("12:00:01 am"), Some(1));
    assert_eq!(parse_time("12:30 PM"), Some(12 * 3600 + 30 * 60));
    assert_eq!(parse_time("25:00:00"), None);
    assert_eq!(parse_time("13:00:00 PM"), None);
    assert_eq!(parse_time(""), None);
}

#[test]
fn dm_date_uses_the_exact_clock() {
    // The tags of HAADF_0306.dm4: taken on 5 April 2025 at 17:19:19 British Summer Time.
    let a = dm_acquired(Some(1.3388343559619586e17), Some("05/04/2025"), Some("17:19:19"), Some("Sat Apr  5 17:19:04 2025\u{2028}")).unwrap();
    assert_eq!((a.date.as_deref(), a.time.as_deref(), a.clock), (Some("2025-04-05"), Some("17:19:19"), Clock::Local));
    assert_eq!(a.epoch_s, Some(1743869959));
    // Without the exact clock, the other record settles the ambiguous text.
    let a = dm_acquired(None, Some("05/04/2025"), Some("17:19:19"), Some("Sat Apr  5 17:19:04 2025\u{2028}")).unwrap();
    assert_eq!((a.date.as_deref(), a.unclear_date), (Some("2025-04-05"), None));
    assert_eq!(a.epoch_s, None);
    // With nothing to settle it, the date is left empty and the text is kept.
    let a = dm_acquired(None, Some("05/04/2025"), Some("17:19:19"), None).unwrap();
    assert_eq!((a.date, a.unclear_date.as_deref(), a.time.as_deref()), (None, Some("05/04/2025"), Some("17:19:19")));
    // A record that agrees with neither reading settles nothing.
    let a = dm_acquired(None, Some("05/04/2025"), None, Some("Sat Apr  6 01:00:00 2025")).unwrap();
    assert_eq!(a.date, None);
    assert_eq!(dm_acquired(None, None, None, None), None);
    // An impossible clock value is ignored.
    let a = dm_acquired(Some(5.0), Some("25/04/2025"), None, None).unwrap();
    assert_eq!((a.date.as_deref(), a.epoch_s), (Some("2025-04-25"), None));
}

#[test]
fn everything_in_a_file_is_listed_by_its_place_in_the_tree() {
    let v = serde_json::json!({
        "Optics": {"AccelerationVoltage": "80000", "Empty": "", "Nothing": null},
        "Scan": {"DwellTime": 2.5, "Size": [512, 512]},
        "Lut": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "Detectors": [{"Name": "HAADF"}, {"Name": "BF"}],
        "ImageData": {"Data": {"array_of": "f32", "count": 4194304, "offset": 1000, "bytes": 16777216}},
        "On": true,
    });
    let mut out = Vec::new();
    flatten(&v, String::new(), &mut out);
    let find = |k: &str| out.iter().find(|t| t.0 == k).map(|t| t.1.as_str());
    assert_eq!(find("Optics.AccelerationVoltage"), Some("80000"));
    assert_eq!(find("Scan.DwellTime"), Some("2.5"));
    assert_eq!(find("Scan.Size"), Some("512, 512"));
    assert_eq!(find("Lut"), Some("(9 values)"));
    assert_eq!(find("Detectors.1.Name"), Some("BF"));
    assert_eq!(find("ImageData.Data"), Some("(4194304 values)"));
    assert_eq!(find("On"), Some("yes"));
    // Empty values are left out.
    assert_eq!(find("Optics.Empty"), None);
    assert_eq!(find("Optics.Nothing"), None);
}

#[test]
fn info_opens_a_file_once() {
    use rust_hdf5::H5File;
    let dir = std::env::temp_dir().join(format!("metadata_once_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("one.emd");
    let f = H5File::create(&p).unwrap();
    let g = f.create_group("Data").unwrap().create_group("Image").unwrap().create_group("a").unwrap();
    g.new_dataset::<u16>().shape([2, 3]).create("Data").unwrap().write_raw(&[1u16, 2, 3, 4, 5, 6]).unwrap();
    let text = br#"{"Optics":{"AccelerationVoltage":"200000"},"BinaryResult":{"Detector":"HAADF"}}"#;
    g.new_dataset::<u8>().shape([text.len(), 1]).create("Metadata").unwrap().write_raw(text).unwrap();
    f.close().unwrap();
    let opens = || crate::reader::HDF5_OPENS.with(|n| n.get());
    let before = opens();
    let a = about(&p);
    assert_eq!(opens() - before, 1);
    // The same as the three reads Info made before, which opened it three times.
    let before = opens();
    let (m, t, s) = (read(&p).unwrap(), all_tags(&p).unwrap(), crate::spectrum::open(&p).err());
    assert_eq!(opens() - before, 3);
    assert_eq!((a.meta.as_ref(), &a.tags), (Some(&m), &t));
    assert_eq!(m.voltage_v, Some(200000.0));
    assert_eq!(t[0].len(), 2);
    assert_eq!(s, Some(crate::spectrum::SpectrumError::NoSpectrumImage));
    assert!(a.spectra.is_empty());
    // A file that isn't read gives nothing, and isn't opened.
    let before = opens();
    assert!(about(&dir.join("a.txt")).meta.is_none());
    assert!(about(&dir.join("absent.dm4")).meta.is_none());
    assert_eq!(opens(), before);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn files_that_cannot_be_read_are_errors() {
    assert_eq!(read(Path::new("a.txt")), Err(MetaError::NotAnImageFile));
    assert!(matches!(read(Path::new("no such file.dm4")), Err(MetaError::Unreadable(_))));
    let dir = std::env::temp_dir().join(format!("metadata_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["junk.dm4", "junk.dm3", "junk.emd"] {
        let p = dir.join(name);
        std::fs::write(&p, b"this is not an image file at all").unwrap();
        assert!(matches!(read(&p), Err(MetaError::Unreadable(_))), "{name}");
        std::fs::write(&p, b"").unwrap();
        assert!(matches!(read(&p), Err(MetaError::Unreadable(_))), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
