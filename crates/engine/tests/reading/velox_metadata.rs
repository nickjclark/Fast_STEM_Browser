//! A Velox file's metadata gives the same values everywhere it is read: opening the image, the
//! thumbnail's facts, the Info section's facts and list, and what a save carries.

use std::path::{Path, PathBuf};

use fsb_engine::{export, metadata, reader, thumb::ThumbMeta};
use rust_hdf5::{H5File, H5Group};

/// JSON stored as Velox does: a column of bytes per frame.
fn json(g: &H5Group, name: &str, text: &str, columns: usize) {
    let mut b = text.as_bytes().to_vec();
    b.resize(b.len() + 16, 0);
    let rows = b.len();
    let mut arranged = vec![0u8; rows * columns];
    for c in 0..columns {
        for r in 0..rows {
            arranged[r * columns + c] = b[r];
        }
    }
    g.new_dataset::<u8>().shape([rows, columns]).create(name).unwrap().write_raw(&arranged).unwrap();
}

const FIRST: &str = r#"{"BinaryResult":{"Detector":"HAADF","PixelUnitX":"m","PixelSize":{"width":"2e-10","height":"2.5e-10"},"Offset":{"x":"1e-9","y":"-1e-9"}},
"Scan":{"DwellTime":"2e-6","LineTime":"0.0001","ScanSize":{"width":"6"},"MainsLockOn":"true"},
"Optics":{"AccelerationVoltage":"300000","NominalMagnification":"1000000"},
"CustomProperties":{"StemMagnification":{"value":"2000000"}},
"Acquisition":{"AcquisitionStartDatetime":{"DateTime":"1700000000.5"}}}"#;
const SECOND: &str = r#"{"BinaryResult":{"Detector":" DF-S "},"Scan":{"DwellTime":"4e-6"},"Optics":{"AccelerationVoltage":200000}}"#;

fn write(path: &Path) {
    let f = H5File::create(path).unwrap();
    let images = f.create_group("Data").unwrap().create_group("Image").unwrap();
    let a = images.create_group("a1").unwrap();
    a.new_dataset::<u16>().shape([4, 6]).create("Data").unwrap().write_raw(&(0..24u16).collect::<Vec<_>>()).unwrap();
    json(&a, "Metadata", &FIRST.replace('\n', ""), 1);
    let b = images.create_group("b2").unwrap();
    b.new_dataset::<f32>().shape([4, 6, 2]).create("Data").unwrap().write_raw(&vec![1.5f32; 48]).unwrap();
    json(&b, "Metadata", SECOND, 2);
    f.close().unwrap();
}

fn file() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("velox_metadata");
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("two images.emd");
    write(&p);
    p
}

#[test]
fn every_reader_of_velox_metadata_gives_the_same_values() {
    let p = file();

    let a = reader::open(&p, 0).unwrap();
    assert_eq!(a.channels, ["HAADF", " DF-S "]);
    assert_eq!((a.scale, a.unit.as_str()), (Some(2e-10), "m"));
    assert_eq!(a.timing.dwell_s, Some(2e-6));
    assert_eq!(a.timing.line_s, Some(1e-4));
    assert!((a.timing.flyback_s.unwrap() - (1e-4 - 6.0 * 2e-6)).abs() < 1e-15);
    assert_eq!(a.timing.line_sync, Some(true));
    let b = reader::open(&p, 1).unwrap();
    assert_eq!((b.scale, b.unit.as_str(), b.frames), (None, "", 2));
    assert_eq!(b.timing.dwell_s, Some(4e-6));
    let facts = ThumbMeta::of(&a).with_facts_of(&a, &p);
    assert_eq!(facts.voltage_v, Some(300000.0));
    assert_eq!(facts.detectors, ["DF-S", "HAADF"]);

    let m = metadata::read(&p).unwrap();
    assert_eq!(m.images.len(), 2);
    let pixel = m.images[0].pixel_size.unwrap();
    assert!((pixel[0] - 0.2).abs() < 1e-12 && (pixel[1] - 0.25).abs() < 1e-12);
    assert_eq!(m.images[0].unit.as_deref(), Some("nm"));
    assert_eq!(m.images[0].detector.as_deref(), Some("HAADF"));
    assert_eq!(m.images[0].dwell_s, Some(2e-6));
    assert_eq!((m.images[1].detector.as_deref(), m.images[1].dwell_s, m.images[1].pixel_size), (Some("DF-S"), Some(4e-6), None));
    assert_eq!((m.images[1].width, m.images[1].height, m.images[1].frames), (6, 4, 2));
    assert_eq!(m.magnification, Some(2e6));
    assert_eq!(m.voltage_v, Some(300000.0));
    let when = m.acquired.unwrap();
    assert_eq!((when.epoch_s, when.date.as_deref(), when.time.as_deref()), (Some(1700000000), Some("2023-11-14"), Some("22:13:20")));

    let tags = metadata::all_tags(&p).unwrap();
    assert_eq!(tags.len(), 2);
    let find = |k: usize, name: &str| tags[k].iter().find(|t| t.0 == name).map(|t| t.1.clone());
    assert_eq!(find(0, "Optics.AccelerationVoltage").as_deref(), Some("300000"));
    assert_eq!(find(0, "BinaryResult.PixelSize.height").as_deref(), Some("2.5e-10"));
    assert_eq!(find(1, "Optics.AccelerationVoltage").as_deref(), Some("200000"));

    let s = export::source_info(&p, 0).unwrap();
    assert_eq!(s.title, "HAADF");
    assert!((s.x.scale - 0.2).abs() < 1e-12 && (s.y.scale - 0.25).abs() < 1e-12);
    assert!((s.x.offset - 1.0).abs() < 1e-12 && (s.y.offset + 1.0).abs() < 1e-12);
    assert_eq!((s.x.unit.as_str(), s.beam_kv), ("nm", Some(300.0)));
    assert_eq!(s.original["Scan"]["DwellTime"], "2e-6");
    let s = export::source_info(&p, 1).unwrap();
    assert_eq!((s.title.as_str(), s.x.unit.as_str(), s.beam_kv), (" DF-S ", "", Some(200.0)));
}
