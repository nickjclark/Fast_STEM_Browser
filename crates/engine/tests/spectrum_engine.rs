//! Spectrum-image engine on small synthetic Velox-style files.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fsb_engine::spectrum::*;
use fsb_pca::Setting;
use fsb_pca::spectrum::CubeSlice;
use rust_hdf5::{H5File, H5Group};

const NX: usize = 12;
const NY: usize = 7;
const NE: usize = 64;
const GB: usize = 1 << 30;

fn tmp(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("spectrum_engine");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// A repeatable pattern of counts: a position-dependent mix of two spectral shapes.
fn value(x: usize, y: usize, e: usize, seed: usize) -> u16 {
    let a = 1.0 + (x as f64 / NX as f64) * 3.0;
    let b = 1.0 + (y as f64 / NY as f64) * 2.0;
    let p1 = (-((e as f64 - 16.0) / 6.0).powi(2)).exp();
    let p2 = (-((e as f64 - 44.0) / 9.0).powi(2)).exp();
    let noise = (x * 31 + y * 17 + e * 7 + seed) % 5;
    (100.0 + 500.0 * a * p1 + 300.0 * b * p2) as u16 + noise as u16
}

fn cube(seed: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(NX * NY * NE);
    for y in 0..NY {
        for x in 0..NX {
            for e in 0..NE {
                v.push(value(x, y, e, seed));
            }
        }
    }
    v
}

fn json(g: &H5Group, name: &str, text: &str, columns: usize) {
    let mut b = text.as_bytes().to_vec();
    b.resize(b.len() + 16, 0);
    let rows = b.len();
    let all: Vec<u8> = (0..columns).flat_map(|_| b.iter().copied()).collect();
    // Stored (rows, columns), each column one JSON text.
    let mut arranged = vec![0u8; rows * columns];
    for c in 0..columns {
        for r in 0..rows {
            arranged[r * columns + c] = all[c * rows + r];
        }
    }
    g.new_dataset::<u8>().shape([rows, columns]).create(name).unwrap().write_raw(&arranged).unwrap();
}

struct CubeSpec {
    id: &'static str,
    offset: f64,
    dispersion: f64,
    exposure: f64,
    seed: usize,
    skip_row: Option<usize>,
}

fn write_cube(eels: &H5Group, c: &CubeSpec) {
    let g = eels.create_group(c.id).unwrap();
    let ds = g.new_dataset::<u16>().shape([NX, NE, NY]).chunk(&[NX, NE, 1]).create("Data").unwrap();
    for y in 0..NY {
        if c.skip_row == Some(y) {
            continue;
        }
        let bytes: Vec<u8> = (0..NX).flat_map(|x| (0..NE).flat_map(move |e| value(x, y, e, c.seed).to_le_bytes())).collect();
        ds.write_chunk_at(&[0, 0, y], &bytes).unwrap();
    }
    let acq = format!(
        r#"{{"Type":"x","Data":{{"offset":{},"dispersion":{},"exposureTime":{},"intensityScale":0.5,"intensityOffset":-50.0}}}}"#,
        c.offset, c.dispersion, c.exposure
    );
    json(&g, "AcquisitionMetadata", &acq, NY);
    let meta = r#"{"Optics":{"AccelerationVoltage":"80000","FullScanFieldOfView":{"x":"12.8e-9","y":"12.8e-9"}},
"Scan":{"DwellTime":"0.02","ScanArea":{"left":"0.25","top":"0.25","right":"0.625","bottom":"0.46875"}},
"BinaryResult":{"Detector":"EELS Strip Detector"},
"CustomProperties":{"EnergyFilter.CollectionAngleRange.End":{"value":"0.05"},"AnalyticalDetector[EELS].EnergyRangeCount":{"value":"2"}}}"#
        .replace('\n', "");
    json(&g, "Metadata", &meta, 1);
}

fn df_image(data: &H5Group) {
    let images = data.create_group("Image").unwrap();
    let g = images.create_group("df0").unwrap();
    let d: Vec<u16> = (0..NY * NX).map(|i| i as u16).collect();
    g.new_dataset::<u16>().shape([NY, NX, 1]).create("Data").unwrap().write_raw(&d).unwrap();
    let meta = r#"{"BinaryResult":{"Detector":"DF-S","PixelUnitX":"m","PixelSize":{"width":"0.4e-9","height":"0.4e-9"}},"Scan":{"DwellTime":"0.02"}}"#;
    json(&g, "Metadata", meta, 1);
    // An overview of the same size, scanned much faster, with a different pixel size.
    let g = images.create_group("overview").unwrap();
    g.new_dataset::<u16>().shape([NY, NX, 1]).create("Data").unwrap().write_raw(&d).unwrap();
    let meta = r#"{"BinaryResult":{"Detector":"DF-S","PixelUnitX":"m","PixelSize":{"width":"1e-9","height":"1e-9"}},"Scan":{"DwellTime":"1e-6"}}"#;
    json(&g, "Metadata", meta, 1);
}

fn write_dual(path: &Path, skip_row: Option<usize>) {
    let f = H5File::create(path).unwrap();
    let data = f.create_group("Data").unwrap();
    let eels = data.create_group("EelsSpectrumImage").unwrap();
    // Core-loss first, so the sort by energy has work to do.
    write_cube(&eels, &CubeSpec { id: "core", offset: 400.0, dispersion: 0.5, exposure: 0.019, seed: 1, skip_row });
    write_cube(&eels, &CubeSpec { id: "low", offset: -5.0, dispersion: 0.5, exposure: 0.001, seed: 0, skip_row: None });
    df_image(&data);
    f.close().unwrap();
}

fn dual(name: &str) -> SpectrumFile {
    let p = tmp(name);
    write_dual(&p, None);
    open(&p).unwrap()
}

#[test]
fn opens_every_signal_with_its_calibration() {
    let f = dual("open.emd");
    assert_eq!(f.signals.len(), 2);
    let (low, core) = (&f.signals[0], &f.signals[1]);
    assert_eq!(low.kind, LossKind::LowLoss);
    assert_eq!(core.kind, LossKind::CoreLoss);
    assert_eq!((low.nx, low.ny, low.ne), (NX, NY, NE));
    assert_eq!(low.energy.offset, -5.0);
    assert_eq!(low.energy.dispersion, 0.5);
    assert_eq!(low.energy.unit, "eV");
    assert_eq!(low.title, "open EELS LowLoss [-5,27]eV");
    assert_eq!(core.title, "open EELS CoreLoss [400,432]eV");
    assert_eq!(low.acquisition.beam_kv, Some(80.0));
    assert_eq!(low.acquisition.intensity_scale, Some(0.5));
    assert!((low.acquisition.collection_mrad.unwrap() - 50.0).abs() < 1e-9);

    // The scan covers part of the field: 12.8 nm x 0.375 / 12 pixels = 0.4 nm.
    assert_eq!(low.spatial.source, SpatialSource::ScanArea);
    assert!((low.spatial.dx - 0.4).abs() < 1e-9, "{}", low.spatial.dx);
    assert!((low.spatial.dy - 0.4).abs() < 1e-9, "{}", low.spatial.dy);
    let wide = low.spatial.field_over_size.unwrap();
    assert!((wide[0] - 12.8 / 12.0).abs() < 1e-9);
    assert!(low.notes.is_empty(), "{:?}", low.notes);

    assert_eq!(f.images.len(), 2);
    let scan = f.images.iter().position(|m| m.simultaneous).unwrap();
    assert_eq!(f.images[scan].id, "df0");
    assert_eq!(f.images.iter().filter(|m| m.simultaneous).count(), 1);
    let df = f.read_image(scan).unwrap();
    assert_eq!(df.len(), NX * NY);
    assert_eq!(df[NX + 2], (NX + 2) as f32);
    assert!(!f.eds.any());
}

#[test]
fn spectra_sums_and_windows_match_the_cube() {
    let f = dual("access.emd");
    let s = &f.signals[1]; // core-loss, seed 1
    let c = cube(1);
    let at = |x: usize, y: usize, e: usize| c[(y * NX + x) * NE + e] as f64;
    let sp = s.spectrum(5, 3).unwrap();
    assert!((0..NE).all(|e| sp[e] == at(5, 3, e)));
    assert!(s.spectrum(NX, 0).is_err());

    let r = Rect { x: 2, y: 1, w: 7, h: 4 };
    let sum = s.sum_spectrum(r, GB, &Control::none()).unwrap();
    for e in 0..NE {
        let want: f64 = (r.y..r.y + r.h).flat_map(|y| (r.x..r.x + r.w).map(move |x| (x, y))).map(|(x, y)| at(x, y, e)).sum();
        assert_eq!(sum[e], want);
    }
    // A limit of one row buffer still gets the same answer, one row at a time.
    let tight = NX * NE * 2 + NE * 8;
    assert_eq!(s.sum_spectrum(r, tight, &Control::none()).unwrap(), sum);

    let w = s.window_image(r, 10..33, GB, &Control::none()).unwrap();
    for j in 0..r.h {
        for i in 0..r.w {
            let want: f64 = (10..33).map(|e| at(r.x + i, r.y + j, e)).sum();
            assert_eq!(w[j * r.w + i], want);
        }
    }
    assert!(s.window_image(r, 5..5, GB, &Control::none()).is_err());
    assert!(s.window_image(r, 0..NE + 1, GB, &Control::none()).is_err());
    assert!(matches!(s.sum_spectrum(r, 100, &Control::none()), Err(SpectrumError::OverMemory { .. })));
}

#[test]
fn energy_axis_channels() {
    let a = EnergyAxis { offset: -5.0, dispersion: 0.5, unit: "eV".into(), channels: 64, calibrated: true };
    assert_eq!(a.energy(10), 0.0);
    assert_eq!(a.channel_at(0.0), 10);
    assert_eq!(a.channel_at(-100.0), 0);
    assert_eq!(a.channel_at(1000.0), 63);
    assert_eq!(a.channels_between(0.0, 1.0), 10..13);
    assert_eq!(a.channels_between(1.0, 0.0), 10..13);
    assert_eq!(a.channels_between(0.1, 0.2), 10..11);
    assert_eq!(a.channels_between(-100.0, 1000.0), 0..64);
    assert_eq!(a.crop(&(10..20)).offset, 0.0);
}

#[test]
fn energy_index_is_exact_with_room_for_every_channel() {
    let f = dual("index.emd");
    let s = &f.signals[0];
    let index = EnergyIndex::build(s, GB, &Control::none()).unwrap();
    assert_eq!(index.step(), 1);
    assert_eq!(index.total_spectrum(), s.sum_spectrum(Rect::full(NX, NY), GB, &Control::none()).unwrap());
    for ch in [0..NE, 3..4, 17..41, NE - 1..NE] {
        let (w, info) = index.window(ch.clone()).unwrap();
        assert!(info.exact);
        assert_eq!(info.channels, ch);
        assert_eq!(w, s.window_image(Rect::full(NX, NY), ch.clone(), GB, &Control::none()).unwrap());
    }
    assert!(index.window(5..5).is_err());
    assert!(index.window(0..NE + 1).is_err());
}

#[test]
fn energy_index_in_tight_memory_says_when_it_moved_the_window() {
    let f = dual("index_tight.emd");
    let s = &f.signals[1];
    // Room for 9 stored planes and a read buffer.
    let limit = NX * NY * 4 * 9 + NX * NE * 2 + NE * 8;
    let index = EnergyIndex::build(s, limit, &Control::none()).unwrap();
    assert_eq!(index.step(), 8);
    assert!(index.memory_bytes() <= limit);

    let (w, info) = index.window(16..40).unwrap();
    assert!(info.exact);
    assert_eq!(w, s.window_image(Rect::full(NX, NY), 16..40, GB, &Control::none()).unwrap());

    let (w, info) = index.window(17..43).unwrap();
    assert!(!info.exact);
    assert_eq!(info.channels, 16..40);
    assert_eq!(w, s.window_image(Rect::full(NX, NY), 16..40, GB, &Control::none()).unwrap());

    // A window narrower than the spacing still gives one stored step.
    let (_, info) = index.window(9..10).unwrap();
    assert!(!info.exact);
    assert_eq!(info.channels.len(), 8);

    for ch in [17..43, 1..3, 9..15, 8..24, 7..57, 60..64] {
        let exact = index.exact_window(s, ch.clone(), GB, &Control::none()).unwrap();
        assert_eq!(exact, s.window_image(Rect::full(NX, NY), ch.clone(), GB, &Control::none()).unwrap(), "{ch:?}");
    }
    assert!(matches!(EnergyIndex::build(s, 1000, &Control::none()), Err(SpectrumError::OverMemory { .. })));
}

#[test]
fn long_calls_report_progress_and_stop() {
    let f = dual("control.emd");
    let s = &f.signals[0];
    let calls = AtomicUsize::new(0);
    let never = || false;
    let count = |_: &'static str, p: f64| {
        assert!((0.0..=1.0).contains(&p));
        calls.fetch_add(1, Ordering::Relaxed);
    };
    let ctl = Control::new(&never, &count);
    s.sum_spectrum(Rect::full(NX, NY), GB, &ctl).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), NY);

    let stopped = AtomicBool::new(true);
    let is_stopped = || stopped.load(Ordering::Relaxed);
    let quiet = |_: &'static str, _: f64| {};
    let ctl = Control::new(&is_stopped, &quiet);
    assert_eq!(s.sum_spectrum(Rect::full(NX, NY), GB, &ctl).unwrap_err(), SpectrumError::Cancelled);
    assert_eq!(s.window_image(Rect::full(NX, NY), 0..4, GB, &ctl).unwrap_err(), SpectrumError::Cancelled);
    assert!(matches!(EnergyIndex::build(s, GB, &ctl), Err(SpectrumError::Cancelled)));
    let settings = SpectrumSettings::default();
    assert!(matches!(decompose(s, &PcaRegion::full(s), &settings, &ctl), Err(SpectrumError::Cancelled)));
}

#[test]
fn pca_of_a_region_matches_the_same_data_in_memory() {
    let f = dual("pca.emd");
    let s = &f.signals[0];
    let region = PcaRegion { rect: Rect { x: 1, y: 2, w: 9, h: 5 }, channels: 6..58 };
    let settings = SpectrumSettings { keep: Setting::Value(10), ..Default::default() };
    let d = decompose(s, &region, &settings, &Control::none()).unwrap();

    let c = cube(0);
    let mut crop = Vec::new();
    for y in 2..7 {
        for x in 1..10 {
            crop.extend(region.channels.clone().map(|e| c[(y * NX + x) * NE + e]));
        }
    }
    let mem = CubeSlice { data: &crop, nx: 9, ny: 5, ne: 52 };
    let want = fsb_pca::spectrum::fit(&mem, 9, 5, &settings, &fsb_pca::Control::none()).unwrap();
    assert_eq!(d.scree(), want.singular_values());
    assert_eq!(d.kept(), 10);
    assert_eq!(d.component(0).unwrap(), want.spectrum(0));
    assert_eq!(d.loading(1).unwrap(), want.map(1));
    assert_eq!(d.energy.offset, s.energy.energy(6));
    assert_eq!(d.energy.channels, 52);
    assert!(d.component(10).is_err());

    // A rebuild from every kept component stays close to the data.
    let sp = d.rebuild_spectrum(3, 2, 10).unwrap();
    let orig: Vec<f32> = (6..58).map(|e| c[((2 + 2) * NX + (1 + 3)) * NE + e] as f32).collect();
    let err = sp.iter().zip(&orig).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err < 4.0, "{err}");
    assert!(d.rebuild_spectrum(0, 0, 0).is_err());
    assert!(d.rebuild_spectrum(0, 0, 11).is_err());
    assert!(d.rebuild_spectrum(9, 0, 1).is_err());

    // The fast window image equals summing the rebuilt spectra.
    let mut block = vec![0.0f32; 45 * 52];
    d.rebuild_block(0, 4, &mut block).unwrap();
    let w = d.rebuild_window(5..30, 4).unwrap();
    for (i, sp) in block.chunks(52).enumerate() {
        let want: f64 = sp[5..30].iter().map(|&v| v as f64).sum();
        assert!((w[i] - want).abs() <= 1e-4 * want.abs().max(1.0), "{} {want}", w[i]);
    }
    assert!(d.rebuild_window(0..53, 4).is_err());
}

#[test]
fn the_automatic_count_is_never_presented_as_certain() {
    let f = dual("advice.emd");
    let s = &f.signals[0];
    let d = decompose(s, &PcaRegion::full(s), &SpectrumSettings::default(), &Control::none()).unwrap();
    let a = &d.advice;
    assert_eq!(a.fell_back, a.source == CountSource::ElbowFallback);
    assert!(a.note.contains("validated"), "{}", a.note);
    if a.fell_back {
        assert!(a.note.contains("fallback"), "{}", a.note);
    }
    assert_eq!(a.count, d.pca.suggestion.k);
    assert!(d.notes.is_empty(), "{:?}", d.notes);
}

#[test]
fn pca_works_within_a_small_memory_limit() {
    let f = dual("pca_small.emd");
    let s = &f.signals[0];
    let exact = decompose(s, &PcaRegion::full(s), &SpectrumSettings { keep: Setting::Value(4), ..Default::default() }, &Control::none()).unwrap();
    assert!(exact.pca.decomposition.exact);
    // Too small for the exact solver's three NE x NE matrices.
    let settings = SpectrumSettings { keep: Setting::Value(4), memory_limit: 24 * NE * NE, ..Default::default() };
    let d = decompose(s, &PcaRegion::full(s), &settings, &Control::none()).unwrap();
    assert!(!d.pca.decomposition.exact);
    assert!(d.notes.iter().any(|n| n.contains("approximate")), "{:?}", d.notes);
    let top = (d.scree()[0] - exact.scree()[0]).abs() / exact.scree()[0];
    assert!(top < 0.01, "{top}");
}

#[test]
fn a_stopped_acquisition_reads_as_zero_and_says_so() {
    let p = tmp("missing.emd");
    write_dual(&p, Some(3));
    let f = open(&p).unwrap();
    let core = &f.signals[1];
    assert_eq!(core.missing_rows, 1);
    assert!(core.notes.iter().any(|n| n.contains("never recorded")), "{:?}", core.notes);
    assert!(core.spectrum(2, 3).unwrap().iter().all(|&v| v == 0.0));
    assert!(core.spectrum(2, 2).unwrap().iter().any(|&v| v > 0.0));
    let d = decompose(core, &PcaRegion::full(core), &SpectrumSettings { keep: Setting::Value(3), ..Default::default() }, &Control::none()).unwrap();
    assert!(d.notes.iter().any(|n| n.contains("never recorded")));
}

#[test]
fn a_truncated_file_gives_a_clear_message() {
    let p = tmp("whole.emd");
    write_dual(&p, None);
    let bytes = std::fs::read(&p).unwrap();
    let cut = tmp("cut.emd");
    std::fs::write(&cut, &bytes[..bytes.len() * 3 / 4]).unwrap();
    let e = open(&cut).err().unwrap();
    assert_eq!(e, SpectrumError::Truncated { have: (bytes.len() * 3 / 4) as u64, need: bytes.len() as u64 });
    let msg = e.to_string();
    assert!(msg.contains("incomplete") && msg.contains("KB"), "{msg}");
}

#[test]
fn files_that_are_not_eels_are_named() {
    // EDS only.
    let p = tmp("eds.emd");
    let f = H5File::create(&p).unwrap();
    let data = f.create_group("Data").unwrap();
    let si = data.create_group("SpectrumImage").unwrap().create_group("a").unwrap();
    si.new_dataset::<u8>().shape([4usize, 1]).create("Data").unwrap().write_raw(&[0u8; 4]).unwrap();
    let st = data.create_group("SpectrumStream").unwrap();
    for id in ["a", "b"] {
        st.create_group(id).unwrap().new_dataset::<u16>().shape([4usize, 1]).create("Data").unwrap().write_raw(&[0u16; 4]).unwrap();
    }
    f.close().unwrap();
    let e = open(&p).err().unwrap();
    assert!(matches!(e, SpectrumError::EdsOnly(_)), "{e:?}");
    let msg = e.to_string();
    assert!(msg.contains("EDS") && msg.contains("1 spectrum image") && msg.contains("2 detector streams"), "{msg}");

    // Images only.
    let p = tmp("images.emd");
    let f = H5File::create(&p).unwrap();
    let data = f.create_group("Data").unwrap();
    df_image(&data);
    f.close().unwrap();
    assert_eq!(open(&p).err().unwrap(), SpectrumError::NoSpectrumImage);

    // Not HDF5, empty, wrong extension, absent.
    let p = tmp("junk.emd");
    std::fs::write(&p, vec![7u8; 5000]).unwrap();
    assert!(matches!(open(&p), Err(SpectrumError::Damaged(_))));
    let p = tmp("empty.emd");
    std::fs::write(&p, b"").unwrap();
    assert!(matches!(open(&p), Err(SpectrumError::Damaged(_))));
    let p = tmp("note.txt");
    std::fs::write(&p, b"x").unwrap();
    assert_eq!(open(&p).err().unwrap(), SpectrumError::NotEmd);
    assert!(matches!(open(&tmp("absent.emd")), Err(SpectrumError::Unreadable(_))));
}

#[test]
fn declared_sizes_are_not_trusted() {
    // A cube that claims far more than the file holds, with nothing written.
    let p = tmp("huge.emd");
    let f = H5File::create(&p).unwrap();
    let eels = f.create_group("Data").unwrap().create_group("EelsSpectrumImage").unwrap();
    let g = eels.create_group("big").unwrap();
    g.new_dataset::<u16>().shape([60000usize, 4096, 60000]).chunk(&[60000, 4096, 1]).create("Data").unwrap();
    f.close().unwrap();
    let e = open(&p).err().unwrap();
    assert!(matches!(e, SpectrumError::Damaged(_)), "{e:?}");
    assert!(e.to_string().contains("declares"), "{e}");
}

#[test]
fn storage_it_cannot_read_is_named() {
    // Compressed.
    let p = tmp("gz.emd");
    let f = H5File::create(&p).unwrap();
    let eels = f.create_group("Data").unwrap().create_group("EelsSpectrumImage").unwrap();
    let g = eels.create_group("c").unwrap();
    let ds = g.new_dataset::<u16>().shape([4usize, 8, 2]).chunk(&[4, 8, 1]).shuffle_deflate(2).create("Data").unwrap();
    ds.write_raw(&[1u16; 64]).unwrap();
    f.close().unwrap();
    let e = open(&p).err().unwrap();
    assert!(matches!(&e, SpectrumError::Unsupported(m) if m.contains("compressed")), "{e:?}");

    // Chunked some other way.
    let p = tmp("chunks.emd");
    let f = H5File::create(&p).unwrap();
    let eels = f.create_group("Data").unwrap().create_group("EelsSpectrumImage").unwrap();
    let g = eels.create_group("c").unwrap();
    let ds = g.new_dataset::<u16>().shape([4usize, 8, 2]).chunk(&[2, 8, 2]).create("Data").unwrap();
    ds.write_raw(&[1u16; 64]).unwrap();
    f.close().unwrap();
    let e = open(&p).err().unwrap();
    assert!(matches!(&e, SpectrumError::Unsupported(m) if m.contains("chunk")), "{e:?}");
}

#[test]
fn info_describes_spectrum_images_as_open_does() {
    // The Info section's lines come from the file opened once for its metadata too.
    let lines = |p: &Path| fsb_engine::metadata::about(p).spectra;
    let p = tmp("info.emd");
    write_dual(&p, Some(2));
    assert_eq!(lines(&p), open(&p).unwrap().summary());
    assert_eq!(lines(&p).len(), 2);
    let bytes = std::fs::read(&p).unwrap();
    let cut = tmp("info cut.emd");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    assert_eq!(lines(&cut), [format!("Spectrum data: {}", open(&cut).err().unwrap())]);
    let junk = tmp("info junk.emd");
    std::fs::write(&junk, vec![7u8; 5000]).unwrap();
    assert_eq!(lines(&junk), [format!("Spectrum data: {}", open(&junk).err().unwrap())]);
    assert!(lines(&tmp("absent.emd"))[0].starts_with("Spectrum data: Unreadable"));
    let images = tmp("info images.emd");
    let f = H5File::create(&images).unwrap();
    df_image(&f.create_group("Data").unwrap());
    f.close().unwrap();
    assert!(lines(&images).is_empty());
}

#[test]
fn a_file_with_two_eels_cubes_gives_each_as_an_output_and_reads_it_by_its_key() {
    use fsb_engine::graph::{DataKind, FileId, Files, OnDisk, Read, Shape};
    let p = tmp("as_outputs.emd");
    write_dual(&p, None);
    let disk = OnDisk::new();
    let file = FileId { key: 1, path: p.clone(), version: 0 };
    let outs = disk.outputs(&file);
    let spectra: Vec<_> = outs.iter().filter(|o| o.0.kind == DataKind::SpectrumImage).collect();
    // The file's images come first, then its spectrum images by kind, lowest energy first.
    assert!(outs.iter().take_while(|o| o.0.kind == DataKind::Image).count() >= 1);
    assert_eq!(spectra.iter().map(|o| o.0.key.as_str()).collect::<Vec<_>>(), ["EELS low-loss", "EELS core-loss"]);
    assert_eq!(spectra.iter().map(|o| o.0.name.as_str()).collect::<Vec<_>>(), ["EELS low-loss (-5–27 eV)", "EELS core-loss (400–432 eV)"]);
    let Shape::SpectrumImage { nx, ny, energy, step } = &spectra[1].1 else { panic!("not a spectrum image") };
    assert_eq!((*nx, *ny, energy.offset, energy.channels), (NX, NY, 400.0, NE));
    assert!(step.is_some());
    // Read by key: the core-loss cube, and the same one again while it is held.
    let read = Read::new(std::sync::Arc::new(AtomicBool::new(false)), 0);
    let core = disk.spectrum_image(&file, "EELS core-loss", &read).unwrap();
    assert_eq!((core.kind, core.nx, core.ny, core.ne), (LossKind::CoreLoss, NX, NY, NE));
    let again = disk.spectrum_image(&FileId { version: 1, ..file.clone() }, "EELS core-loss", &read).unwrap();
    assert!(std::sync::Arc::ptr_eq(&core, &again));
    let low = disk.spectrum_image(&file, "EELS low-loss", &read).unwrap();
    assert_eq!(low.kind, LossKind::LowLoss);
    assert!(disk.spectrum_image(&file, "nothing", &read).is_err());
}
